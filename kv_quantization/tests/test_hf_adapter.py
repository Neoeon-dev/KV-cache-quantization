"""
Integration tests: the cache against the *real* Transformers v5 generation and
masking machinery.

The model here is a tiny random-weight Qwen2 built from a config, so no download
is needed and the tests run in seconds.  Random weights mean the generated text
is meaningless -- these tests establish that the *plumbing* is right (shapes,
masks, positions, cache protocol, determinism) and that the numerical deviation
from the FP cache behaves as quantization theory predicts.  They say nothing
about recall on a real model; see test_real_model_smoke.py for that.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.hf_adapter import HFQuantizedLayer, QuantizedHFCache  # noqa: E402
from kv_quantization.memory import fp16_kv_payload_bytes, storage_bytes  # noqa: E402

VOCAB = 512
LAYERS, Q_HEADS, KV_HEADS, HIDDEN = 3, 4, 2, 128
HEAD_DIM = HIDDEN // Q_HEADS  # 32

# R=32 / G=32 so that flushes happen within a few dozen tokens
KIVI4 = KVQuantConfig.kivi(bits=4, group_size=32, residual_length=32)
KIVI2 = KVQuantConfig.kivi(bits=2, group_size=32, residual_length=32)
INT8 = KVQuantConfig.int8()
NEVER_QUANTIZES = KVQuantConfig.kivi(bits=4, group_size=32, residual_length=512)


@pytest.fixture(scope="module")
def cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=256,
        num_hidden_layers=LAYERS, num_attention_heads=Q_HEADS, num_key_value_heads=KV_HEADS,
        max_position_embeddings=1024, pad_token_id=0, eos_token_id=None,
    )


@pytest.fixture(scope="module")
def model(cfg) -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


def _ids(n: int, seed: int = 1, batch: int = 1) -> torch.Tensor:
    return torch.randint(1, VOCAB, (batch, n), generator=torch.Generator().manual_seed(seed))


def _generate(model, ids, cache, n_new, **kw):
    with torch.inference_mode():
        return model.generate(
            input_ids=ids, cache=cache, max_new_tokens=n_new, min_new_tokens=n_new,
            do_sample=False, output_scores=True, return_dict_in_generate=True, use_cache=True, **kw,
        )


def _teacher_forced_logits(model, ids, cache, steps=60, seed=2) -> torch.Tensor:
    """Logits at the last prompt position, then after each of ``steps`` fixed tokens."""
    stream = torch.randint(1, VOCAB, (ids.shape[0], steps), generator=torch.Generator().manual_seed(seed))
    out = []
    with torch.inference_mode():
        out.append(model(input_ids=ids, cache=cache, use_cache=True).logits[:, -1])
        for t in range(steps):
            out.append(model(input_ids=stream[:, t : t + 1], cache=cache, use_cache=True).logits[:, -1])
    return torch.stack(out)


# --------------------------------------------------------------------------- #
# facts about the model that the design assumed
# --------------------------------------------------------------------------- #
def test_hf_cache_has_the_assumed_layout_and_gqa_shape(model, cfg) -> None:
    """[B, H_kv, T, D] with H_kv < H_q -- verified on the real cache, not assumed."""
    ref = DynamicCache()
    with torch.inference_mode():
        model(input_ids=_ids(70), cache=ref, use_cache=True)
    assert len(ref.layers) == LAYERS
    for layer in ref.layers:
        assert tuple(layer.keys.shape) == (1, KV_HEADS, 70, HEAD_DIM)
        assert tuple(layer.values.shape) == (1, KV_HEADS, 70, HEAD_DIM)
    assert KV_HEADS < cfg.num_attention_heads  # i.e. this really is grouped-query attention


def test_theoretical_fp_payload_matches_actually_allocated_storage(model) -> None:
    """The closed-form size and the real allocation must agree (spec: count both)."""
    ref = DynamicCache()
    with torch.inference_mode():
        model(input_ids=_ids(70), cache=ref, use_cache=True)
    actual = storage_bytes([t for l in ref.layers for t in (l.keys, l.values)])
    theory = fp16_kv_payload_bytes(1, LAYERS, KV_HEADS, 70, HEAD_DIM, bytes_per_element=4)  # model is fp32
    assert actual == theory


# --------------------------------------------------------------------------- #
# adapter correctness
# --------------------------------------------------------------------------- #
def test_when_nothing_is_quantized_the_cache_is_bit_identical_to_dynamic_cache(model, cfg) -> None:
    """
    With residual_length larger than the whole sequence nothing is ever flushed,
    so any difference from DynamicCache would be an adapter bug (masks, positions,
    ordering, protocol), not quantization error.
    """
    ids = _ids(20)
    ref = _generate(model, ids, DynamicCache(), 16)
    got = _generate(model, ids, QuantizedHFCache(cfg, NEVER_QUANTIZES), 16)
    assert torch.equal(ref.sequences, got.sequences)
    for a, b in zip(ref.scores, got.scores):
        assert torch.equal(a, b)


def test_left_padded_batch_is_bit_identical_when_nothing_is_quantized(model, cfg) -> None:
    """Batch of 2 with left padding: exercises attention_mask and per-row positions."""
    ids = _ids(24, batch=2, seed=5)
    mask = torch.ones_like(ids)
    ids[1, :6], mask[1, :6] = 0, 0  # second row is left-padded by 6
    ref = _generate(model, ids, DynamicCache(), 10, attention_mask=mask)
    got = _generate(model, ids, QuantizedHFCache(cfg, NEVER_QUANTIZES), 10, attention_mask=mask)
    assert torch.equal(ref.sequences, got.sequences)
    for a, b in zip(ref.scores, got.scores):
        assert torch.equal(a, b)


@pytest.mark.parametrize("qc", [INT8, KIVI4, KIVI2], ids=lambda c: c.name)
def test_generation_with_quantization_active_is_valid_and_reproducible(model, cfg, qc) -> None:
    ids, n_new = _ids(70), 50
    runs = []
    for _ in range(2):
        cache = QuantizedHFCache(cfg, qc)
        out = _generate(model, ids, cache, n_new)
        runs.append(out)

        assert out.sequences.shape == (1, 70 + n_new)
        assert int(out.sequences.min()) >= 0 and int(out.sequences.max()) < VOCAB
        assert all(torch.isfinite(s).all() for s in out.scores)
        # the last generated token is never fed back, so the cache holds prompt + n_new - 1
        total = 70 + n_new - 1
        assert cache.get_seq_length() == total
        eng = cache.layers[0].engine
        assert eng.quantized_len + eng.residual_len == total
        if qc.residual_length:
            assert eng.quantized_len == (total // qc.residual_length) * qc.residual_length
            assert eng.quantized_len > 0, "this test is meant to exercise flushes"

    assert torch.equal(runs[0].sequences, runs[1].sequences)
    for a, b in zip(runs[0].scores, runs[1].scores):
        assert torch.equal(a, b)


def test_prefill_logits_are_exact_for_every_scheme(model, cfg) -> None:
    """Prefill attention uses the un-quantized K/V, so step 0 must match exactly."""
    ids = _ids(70)
    ref = _teacher_forced_logits(model, ids, DynamicCache(), steps=0)
    for qc in (INT8, KIVI4, KIVI2):
        got = _teacher_forced_logits(model, ids, QuantizedHFCache(cfg, qc), steps=0)
        assert torch.equal(ref, got), qc.name


def test_decode_error_grows_as_bits_shrink(model, cfg) -> None:
    ids = _ids(70)
    ref = _teacher_forced_logits(model, ids, DynamicCache())
    err, agree = {}, {}
    for name, qc in (("int8", INT8), ("int4", KIVI4), ("int2", KIVI2)):
        got = _teacher_forced_logits(model, ids, QuantizedHFCache(cfg, qc))
        err[name] = (got[1:] - ref[1:]).abs().mean().item()
        agree[name] = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
        assert torch.isfinite(got).all()

    assert 0 < err["int8"] < err["int4"] < err["int2"], err
    # measured on this fixture: 1.00 / 0.98 / 0.79 -- thresholds leave real margin
    assert agree["int8"] >= 0.95 and agree["int4"] >= 0.85 and agree["int2"] >= 0.5, agree


def test_chunked_prefill_reaches_the_same_storage_layout_as_one_shot(model, cfg) -> None:
    """
    Feeding the prompt in pieces must land in the same (history, residual) split
    as one shot.  Only the *layout* is asserted: the stored values legitimately
    differ, because later chunks attend to already-quantized earlier chunks.
    """
    ids = _ids(70)
    one = QuantizedHFCache(cfg, KIVI4)
    chunked = QuantizedHFCache(cfg, KIVI4)
    with torch.inference_mode():
        model(input_ids=ids, cache=one, use_cache=True)
        for a, b in ((0, 33), (33, 34), (34, 70)):
            model(input_ids=ids[:, a:b], cache=chunked, use_cache=True)
    for l1, l2 in zip(one.layers, chunked.layers):
        e1, e2 = l1.engine, l2.engine
        assert (e1.quantized_len, e1.residual_len) == (e2.quantized_len, e2.residual_len)
        # Chunked prefill attends to quantized history in later chunks, so the *keys the
        # model produced* for later tokens differ slightly; the stored layout must still agree.
        k1, _ = e1.materialize()
        k2, _ = e2.materialize()
        assert k1.shape == k2.shape


# --------------------------------------------------------------------------- #
# protocol: masks, lengths, accounting, refusals
# --------------------------------------------------------------------------- #
def test_mask_sizes_and_lengths_follow_the_cache_protocol(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, KIVI4)
    ref = DynamicCache()
    assert cache.get_seq_length() == 0
    assert cache.get_mask_sizes(5, 0) == ref.get_mask_sizes(5, 0) == (5, 0)

    with torch.inference_mode():
        model(input_ids=_ids(70), cache=cache, use_cache=True)
        model(input_ids=_ids(70), cache=ref, use_cache=True)
    for layer_idx in range(LAYERS):
        assert cache.get_seq_length(layer_idx) == ref.get_seq_length(layer_idx) == 70
        # kv_length = cached + new query tokens, offset 0: matches what update() will return
        assert cache.get_mask_sizes(1, layer_idx) == ref.get_mask_sizes(1, layer_idx) == (71, 0)
    assert cache.get_max_length(0) == ref.get_max_length(0) == -1
    assert not any(cache.is_sliding)


def test_memory_report_matches_measured_storage_and_shows_savings(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, KIVI4)
    _generate(model, _ids(70), cache, 40)
    r = cache.memory_report()
    assert r.total_bytes == storage_bytes(cache.persistent_tensors())
    # random fp32 model: reference is 4 bytes/element, so savings must be well above 50%
    assert r.reduction_fraction > 0.5
    assert r.fp16_reference_bytes == fp16_kv_payload_bytes(
        1, LAYERS, KV_HEADS, cache.get_seq_length(), HEAD_DIM, bytes_per_element=4
    )


def test_reset_allows_reuse(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, KIVI4)
    ids = _ids(70)
    a = _generate(model, ids, cache, 12)
    cache.reset()
    assert cache.get_seq_length() == 0
    b = _generate(model, ids, cache, 12)
    assert torch.equal(a.sequences, b.sequences)


def test_unsupported_operations_raise_instead_of_silently_misbehaving(model, cfg) -> None:
    cache = QuantizedHFCache(cfg, KIVI4)
    _generate(model, _ids(40), cache, 4)
    with pytest.raises(NotImplementedError, match="beam"):
        cache.reorder_cache(torch.tensor([0]))
    with pytest.raises(NotImplementedError, match="crop"):
        cache.crop(-1)
    assert not cache.is_croppable


def test_sliding_window_models_are_rejected_at_construction() -> None:
    sw = Qwen2Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=Q_HEADS, num_key_value_heads=KV_HEADS,
        use_sliding_window=True, sliding_window=16, max_window_layers=0,
    )
    with pytest.raises(ValueError, match="full-attention"):
        QuantizedHFCache(sw, KIVI4)


def test_layer_count_comes_from_the_model_config(cfg) -> None:
    cache = QuantizedHFCache(cfg, INT8)
    assert len(cache) == LAYERS and all(isinstance(l, HFQuantizedLayer) for l in cache.layers)
