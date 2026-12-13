"""
Short smoke tests on a REAL checkpoint (Qwen2.5-0.5B-Instruct by default).

Same family, tokenizer, GQA design and chat template as the Qwen2.5-3B target, but
small enough to run on a CPU.  Differences from the target that matter: 24 layers
(vs 36) and head_dim 64 (vs 128).  Passing here does NOT validate 3B numbers.

These tests are SKIPPED, not failed, when the checkpoint is not in the local
Hugging Face cache.  To enable them:

    python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-0.5B-Instruct')"

Override the model with  KVQ_SMOKE_MODEL=<hf id>  (it must already be cached).

What is and is not asserted
---------------------------
Asserted: finite logits, valid ids, reproducibility, cache bookkeeping, byte
accounting, exactness where the design promises it (prefill; unquantized regime).

NOT asserted: that a 0.5B model retrieves the passkey, or that any compressed
scheme matches FP generation token for token.  Whether FP recall is strong is an
empirical question for the shared harness (spec: "do not claim 100% baseline
without evidence"); the numbers are printed with `pytest -s` and reported in the
README, never hard-coded into a pass/fail gate.
"""

from __future__ import annotations

import os

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.memory import fp16_kv_payload_bytes, storage_bytes  # noqa: E402
from kv_quantization.smoke import SCHEMES, build_passkey_example, make_cache  # noqa: E402

MODEL_ID = os.environ.get("KVQ_SMOKE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
CONTEXT_TOKENS = 300   # prompt ends up ~350 tokens: > 2 residual windows, so flushes happen
NEW_TOKENS = 12


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{MODEL_ID} tokenizer is not in the local cache ({type(exc).__name__})")


@pytest.fixture(scope="module")
def model(tok):
    try:
        m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{MODEL_ID} weights are not in the local cache ({type(exc).__name__})")
    return m.eval()


@pytest.fixture(scope="module")
def example(tok):
    return build_passkey_example(tok, CONTEXT_TOKENS, depth=0.5, seed=0)


def _assert_scores_sane(scores, model) -> None:
    """
    No NaN, no +inf, and -inf only at EOS ids.

    ``min_new_tokens`` deliberately sets the EOS logits to -inf, on the FP path
    just as much as the compressed one (verified), so a plain ``isfinite`` check
    would fail for a reason unrelated to the cache.  Everything else must be finite.
    """
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    s = torch.stack(list(scores)).float()
    assert not torch.isnan(s).any(), "NaN in scores"
    assert not torch.isposinf(s).any(), "+inf in scores"
    neginf_ids = set(torch.isneginf(s).nonzero()[:, -1].tolist())
    assert neginf_ids <= eos, f"-inf at non-EOS token ids {sorted(neginf_ids - eos)}"
    keep = [i for i in range(s.shape[-1]) if i not in eos]
    assert torch.isfinite(s[..., keep]).all()


def _generate(model, tok, ids, cache):
    with torch.inference_mode():
        return model.generate(
            input_ids=ids, cache=cache, max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS,
            do_sample=False, output_scores=True, return_dict_in_generate=True,
            pad_token_id=tok.eos_token_id,
        )


# --------------------------------------------------------------------------- #
# the prompt builder (tokenizer only)
# --------------------------------------------------------------------------- #
def test_needle_depth_is_measured_in_tokens_and_is_query_blind(tok) -> None:
    starts = []
    for depth in (0.1, 0.25, 0.5, 0.75, 0.9):
        ex = build_passkey_example(tok, 400, depth, seed=3)
        assert ex.input_ids.shape == (1, ex.total_tokens)
        assert "pass key" in tok.decode(ex.input_ids[0, ex.needle_start : ex.needle_start + 12])
        assert ex.passkey in tok.decode(ex.input_ids[0, ex.needle_start : ex.needle_start + 24]).replace(" ", "")
        starts.append(ex.needle_start)
        # the passkey is a function of the seed only, never of depth / context length
        assert ex.passkey == build_passkey_example(tok, 800, 0.9 - depth, seed=3).passkey
    assert starts == sorted(starts) and len(set(starts)) == 5


def test_builder_rejects_bad_depth(tok) -> None:
    with pytest.raises(ValueError):
        build_passkey_example(tok, 100, 1.5)


# --------------------------------------------------------------------------- #
# facts about the real checkpoint
# --------------------------------------------------------------------------- #
def test_real_cache_layout_and_theoretical_size(model, example) -> None:
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    ref = DynamicCache()
    with torch.inference_mode():
        model(input_ids=example.input_ids, cache=ref, use_cache=True)
    t = example.total_tokens
    for layer in ref.layers:
        assert tuple(layer.keys.shape) == (1, cfg.num_key_value_heads, t, head_dim)
    assert cfg.num_key_value_heads < cfg.num_attention_heads  # genuinely GQA
    actual = storage_bytes([x for l in ref.layers for x in (l.keys, l.values)])
    assert actual == fp16_kv_payload_bytes(1, cfg.num_hidden_layers, cfg.num_key_value_heads, t, head_dim)


def test_real_model_unquantized_regime_is_bit_identical_to_dynamic_cache(model, tok, example) -> None:
    """On real weights: if no flush happens, the adapter must change nothing at all."""
    never = KVQuantConfig.kivi(bits=4, group_size=32, residual_length=4096)
    ref = _generate(model, tok, example.input_ids, DynamicCache())
    got = _generate(model, tok, example.input_ids, QuantizedHFCache(model.config, never))
    assert torch.equal(ref.sequences, got.sequences)
    for a, b in zip(ref.scores, got.scores):
        assert torch.equal(a, b)


# --------------------------------------------------------------------------- #
# compressed schemes on the real model
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scheme", ["int8", "kivi4", "kivi2"])
def test_real_model_compressed_generation_is_valid_and_reproducible(model, tok, example, scheme, capsys) -> None:
    runs = []
    for _ in range(2):
        cache = make_cache(scheme, model.config)
        out = _generate(model, tok, example.input_ids, cache)
        runs.append(out)

        gen = out.sequences[0, example.total_tokens :]
        assert gen.shape == (NEW_TOKENS,)
        assert int(gen.min()) >= 0 and int(gen.max()) < model.config.vocab_size
        _assert_scores_sane(out.scores, model)
        assert cache.get_seq_length() == example.total_tokens + NEW_TOKENS - 1
        eng = cache.layers[0].engine
        assert eng.quantized_len > 0, "prompt must be long enough to trigger flushes"

        r = cache.memory_report()
        assert r.total_bytes == storage_bytes(cache.persistent_tensors())
        assert r.reduction_fraction > 0.3

    assert torch.equal(runs[0].sequences, runs[1].sequences)
    for a, b in zip(runs[0].scores, runs[1].scores):
        assert torch.equal(a, b)

    with capsys.disabled():
        text = tok.decode(runs[0].sequences[0, example.total_tokens :], skip_special_tokens=True)
        print(f"\n[{scheme}] saved {r.reduction_fraction:.1%} | generated {text!r} | passkey {example.passkey}")


def test_real_model_prefill_logits_are_exact_for_every_scheme(model, example) -> None:
    ref = None
    for scheme in SCHEMES:
        cache = make_cache(scheme, model.config)
        with torch.inference_mode():
            logits = model(input_ids=example.input_ids, cache=cache, use_cache=True).logits[:, -1]
        if ref is None:
            ref = logits
        assert torch.equal(ref, logits), scheme
