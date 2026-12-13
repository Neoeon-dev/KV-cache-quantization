"""
The attention hook and document prefill, against real Transformers machinery.

The key test (``test_hook_scores_match_eager_full_attention``) validates the scoring
end to end: it runs the tiny model with HF's *eager* attention and
``output_attentions=True`` (which materialises full T x T attention -- exactly what
the hook is designed to avoid), takes the trailing window rows, and requires the
hook's scores to match for every layer.  Everything between the model's q_proj and
our scores (RoPE, GQA head mapping, scaling, causal/padding masks) is covered by it.
"""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.hf_saliency import SaliencyRecorder, prefill_document, saliency_scoring  # noqa: E402

VOCAB, LAYERS, HQ, HKV, HIDDEN = 512, 3, 4, 2, 128
G, R, W = 32, 64, 16


@pytest.fixture(scope="module")
def cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=256, num_hidden_layers=LAYERS,
        num_attention_heads=HQ, num_key_value_heads=HKV, max_position_embeddings=1024,
        pad_token_id=0, eos_token_id=None,
    )


@pytest.fixture(scope="module")
def model(cfg):
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def eager_model(cfg, model):
    """
    Same weights, eager attention: the independent full-T x T reference.

    The config is deep-copied on purpose: ``_from_config`` writes the attention
    implementation into the config object it is given, so sharing ``cfg`` would
    silently flip the main (sdpa) model to eager as well.
    """
    m = Qwen2ForCausalLM._from_config(copy.deepcopy(cfg), attn_implementation="eager").eval()
    m.load_state_dict(model.state_dict())
    return m


def _qc(p=0.1, method="attention_sum", **kw) -> KVQuantConfig:
    return KVQuantConfig.kivi(bits=4, group_size=G, residual_length=R, protected_fraction=p,
                              saliency_method=method, score_window=kw.pop("window", W), **kw)


def _ids(n, seed=1, batch=1):
    return torch.randint(1, VOCAB, (batch, n), generator=torch.Generator().manual_seed(seed))


def _spy_scores(cache) -> dict[int, torch.Tensor]:
    """Record whatever scores each layer receives, then pass them through unchanged."""
    seen: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(cache.layers):
        orig = layer.engine.receive_scores

        def spy(scores, _orig=orig, _i=i):
            seen[_i] = scores.clone()
            _orig(scores)

        layer.engine.receive_scores = spy
    return seen


def _eager_reference(eager_model, ids, mask, window, method):
    with torch.inference_mode():
        out = eager_model(input_ids=ids, attention_mask=mask, output_attentions=True, use_cache=False)
    ref = []
    for a in out.attentions:                       # [B, H_q, T, T], full attention
        head_mean = a[:, :, -window:, :].float().mean(dim=1)   # [B, W, T]
        agg = head_mean.sum(1) if method == "attention_sum" else head_mean.amax(1)
        ref.append(agg.mean(0))
    return ref


# --------------------------------------------------------------------------- #
# the end-to-end scoring check
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["attention_sum", "attention_max"])
@pytest.mark.parametrize("window", [W, 5])
def test_hook_scores_match_eager_full_attention(model, eager_model, cfg, method, window) -> None:
    ids = _ids(200)
    cache = QuantizedHFCache(cfg, _qc(method=method, window=window))
    seen = _spy_scores(cache)
    prefill_document(model, cache, ids)

    ref = _eager_reference(eager_model, ids, None, window, method)
    assert sorted(seen) == list(range(LAYERS)), "every layer must receive scores"
    for layer in range(LAYERS):
        assert seen[layer].shape == (200,)
        assert torch.allclose(seen[layer], ref[layer], atol=1e-5, rtol=1e-4), f"layer {layer}"


def test_hook_scores_match_eager_with_a_left_padded_batch(model, eager_model, cfg) -> None:
    """Exercises the boolean padding-mask path through the real model."""
    ids = _ids(200, batch=2, seed=3)
    mask = torch.ones_like(ids)
    ids[1, :9], mask[1, :9] = 0, 0
    cache = QuantizedHFCache(cfg, _qc())
    seen = _spy_scores(cache)
    prefill_document(model, cache, ids, attention_mask=mask)

    ref = _eager_reference(eager_model, ids, mask, W, "attention_sum")
    for layer in range(LAYERS):
        assert torch.allclose(seen[layer], ref[layer], atol=1e-5, rtol=1e-4), f"layer {layer}"
    assert all((seen[l][:9] >= 0).all() for l in range(LAYERS))


def test_scores_differ_across_layers_so_the_hook_is_not_replaying_one_layer(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, _qc())
    seen = _spy_scores(cache)
    prefill_document(model, cache, _ids(200))
    assert not torch.allclose(seen[0], seen[1], atol=1e-4)
    assert not torch.allclose(seen[1], seen[2], atol=1e-4)


# --------------------------------------------------------------------------- #
# prefill stays exact; the wrapper is installed and removed cleanly
# --------------------------------------------------------------------------- #
def test_hooked_prefill_produces_bit_identical_logits(model, cfg) -> None:
    from transformers import DynamicCache

    ids = _ids(200)
    with torch.inference_mode():
        ref = model(input_ids=ids, cache=DynamicCache(), use_cache=True).logits[:, -1]
        cache = QuantizedHFCache(cfg, _qc())
        with saliency_scoring(model, SaliencyRecorder(cache, "attention_sum", W)):
            got = model(input_ids=ids, cache=cache, use_cache=True).logits[:, -1]
    assert torch.equal(ref, got), "scoring must not perturb the model's own computation"


def test_sdpa_is_restored_after_the_context_even_on_error(model, cfg) -> None:
    original = AttentionInterface._global_mapping["sdpa"]
    cache = QuantizedHFCache(cfg, _qc())
    with saliency_scoring(model, SaliencyRecorder(cache, "attention_sum", W)):
        assert AttentionInterface._global_mapping["sdpa"] is not original
    assert AttentionInterface._global_mapping["sdpa"] is original

    with pytest.raises(RuntimeError, match="boom"):
        with saliency_scoring(model, SaliencyRecorder(cache, "attention_sum", W)):
            raise RuntimeError("boom")
    assert AttentionInterface._global_mapping["sdpa"] is original


def test_non_sdpa_models_are_rejected_instead_of_silently_unscored(eager_model, cfg) -> None:
    cache = QuantizedHFCache(cfg, _qc())
    with pytest.raises(ValueError, match="sdpa"):
        with saliency_scoring(eager_model, SaliencyRecorder(cache, "attention_sum", W)):
            pass


# --------------------------------------------------------------------------- #
# document prefill, then question + generation
# --------------------------------------------------------------------------- #
def test_prefill_document_compresses_every_layer_and_reports_cost(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, _qc(p=0.1))
    stats = prefill_document(model, cache, _ids(200))

    assert stats.layers_scored == LAYERS and stats.mode == "query_blind"
    assert 0 < stats.score_seconds < stats.prefill_seconds
    hist = (200 // R) * R
    for layer in cache.layers:
        e = layer.engine
        assert not e.is_staged
        assert e.quantized_len == hist and e.residual_len == 200 - hist
        assert e.protected_count > 0 and e.protected_count % G == 0
    assert cache.get_seq_length() == 200
    r = cache.memory_report()
    assert r.protected_fp16_bytes > 0 and r.index_bytes > 0 and r.other_bytes == 0


def test_prefill_document_records_a_declared_query_aware_run(model, cfg) -> None:
    stats = prefill_document(model, QuantizedHFCache(cfg, _qc()), _ids(150), includes_question=True)
    assert stats.mode == "query_aware"


def test_generate_continues_from_a_prefilled_cache(model, cfg) -> None:
    """The query-blind protocol: doc first (scored), then question + answer via generate."""
    doc, question = _ids(200, seed=4), _ids(12, seed=5)
    cache = QuantizedHFCache(cfg, _qc())
    prefill_document(model, cache, doc)
    protected_before = [l.engine.protected_positions().clone() for l in cache.layers]

    full = torch.cat([doc, question], dim=1)
    with torch.inference_mode():
        out = model.generate(input_ids=full, cache=cache, max_new_tokens=20, min_new_tokens=20,
                             do_sample=False, pad_token_id=0)
    assert out.shape == (1, full.shape[1] + 20)
    assert int(out.min()) >= 0 and int(out.max()) < VOCAB
    assert cache.get_seq_length() == full.shape[1] + 20 - 1
    for before, layer in zip(protected_before, cache.layers):
        assert torch.equal(before, layer.engine.protected_positions()), "selection must stay fixed"


def test_protected_set_is_independent_of_the_question(model, cfg) -> None:
    """Query-blindness end to end: the question arrives after compression, so it cannot matter."""
    doc = _ids(200, seed=6)
    sets = []
    for q_seed in (10, 11):
        cache = QuantizedHFCache(cfg, _qc())
        prefill_document(model, cache, doc)
        with torch.inference_mode():
            model.generate(input_ids=torch.cat([doc, _ids(12, seed=q_seed)], 1), cache=cache,
                           max_new_tokens=5, do_sample=False, pad_token_id=0)
        sets.append([l.engine.protected_positions() for l in cache.layers])
    for a, b in zip(*sets):
        assert torch.equal(a, b)


def test_generation_after_scored_prefill_is_reproducible(model, cfg) -> None:
    doc, question = _ids(200, seed=7), _ids(8, seed=8)
    outs = []
    for _ in range(2):
        cache = QuantizedHFCache(cfg, _qc())
        prefill_document(model, cache, doc)
        with torch.inference_mode():
            outs.append(model.generate(input_ids=torch.cat([doc, question], 1), cache=cache,
                                       max_new_tokens=15, min_new_tokens=15, do_sample=False, pad_token_id=0))
    assert torch.equal(outs[0], outs[1])


# --------------------------------------------------------------------------- #
# methods that need no hook, and the failure mode when the hook is missing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["random", "key_l2"])
def test_hookless_methods_work_with_plain_generate(model, cfg, method) -> None:
    cache = QuantizedHFCache(cfg, _qc(method=method))
    ids = _ids(200)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, cache=cache, max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert out.shape == (1, 210)
    assert all(l.engine.protected_count > 0 for l in cache.layers)


def test_attention_method_without_the_hook_fails_loudly(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, _qc(method="attention_sum"))
    with pytest.raises(RuntimeError, match="waiting for saliency scores"):
        with torch.inference_mode():
            model.generate(input_ids=_ids(200), cache=cache, max_new_tokens=3, do_sample=False, pad_token_id=0)


def test_random_control_matches_the_saliency_budget_exactly(model, cfg) -> None:
    doc = _ids(200, seed=9)
    sizes, counts = {}, {}
    for method in ("attention_sum", "random", "key_l2"):
        cache = QuantizedHFCache(cfg, _qc(method=method))
        prefill_document(model, cache, doc)
        sizes[method] = cache.memory_report().total_bytes
        counts[method] = [l.engine.protected_count for l in cache.layers]
    assert len(set(sizes.values())) == 1, sizes
    assert counts["attention_sum"] == counts["random"] == counts["key_l2"]


def test_zero_protection_prefill_matches_plain_phase1_cache(model, cfg) -> None:
    ids = _ids(200)
    a = QuantizedHFCache(cfg, KVQuantConfig.kivi(bits=4, group_size=G, residual_length=R))
    prefill_document(model, a, ids)
    b = QuantizedHFCache(cfg, _qc(p=0.0))
    prefill_document(model, b, ids)
    for la, lb in zip(a.layers, b.layers):
        for t1, t2 in zip(la.engine.materialize(), lb.engine.materialize()):
            assert torch.equal(t1, t2)
