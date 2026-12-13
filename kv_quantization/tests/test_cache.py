"""
Tests for the quantized KV cache engine (INT8 and KIVI-style INT4/INT2).

Strategy: rather than only checking "looks reasonable", most tests build the
*expected* cache independently -- by running the already-tested quantizer
directly on the original tokens -- and require the incrementally-built cache to
match it bit for bit.  That one check catches dropped, duplicated, and
re-ordered tokens, wrong grouping axes, and flush-boundary bugs all at once.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.config import KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVCache, QuantizedKVLayer
from kv_quantization.memory import fp16_kv_payload_bytes, storage_bytes
from kv_quantization.quantization import (
    dequantize_asymmetric,
    dequantize_symmetric,
    quantize_asymmetric,
    quantize_symmetric,
)

B, H, D = 1, 2, 128


def _kv(t: int, *, b: int = B, h: int = H, d: int = D, seed: int = 0, dtype=torch.float16):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(b, h, t, d, generator=g).to(dtype)
    v = torch.randn(b, h, t, d, generator=g).to(dtype)
    return k, v


def _expected_history(cfg: KVQuantConfig, k: torch.Tensor, v: torch.Tensor, n: int):
    """Quantize the first ``n`` original tokens directly, with no cache involved."""
    kk, vv = k[:, :, :n], v[:, :, :n]
    g = D if cfg.group_size is None else cfg.group_size
    if cfg.symmetric:
        ek = dequantize_symmetric(quantize_symmetric(kk, 3, g, scale_dtype=cfg.scale_dtype))
        ev = dequantize_symmetric(quantize_symmetric(vv, 3, g, scale_dtype=cfg.scale_dtype))
    else:
        ek = dequantize_asymmetric(
            quantize_asymmetric(kk, 2 if cfg.key_grouping == "channel" else 3, g, cfg.key_bits, cfg.scale_dtype)
        )
        ev = dequantize_asymmetric(
            quantize_asymmetric(vv, 2 if cfg.value_grouping == "channel" else 3, g, cfg.value_bits, cfg.scale_dtype)
        )
    return ek, ev


KIVI4 = KVQuantConfig.kivi(bits=4, group_size=32, residual_length=128)
KIVI2 = KVQuantConfig.kivi(bits=2, group_size=32, residual_length=128)
INT8 = KVQuantConfig.int8()


# --------------------------------------------------------------------------- #
# config validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(key_bits=3), "key_bits"),
        (dict(value_bits=16), "value_bits"),
        (dict(group_size=0), "positive"),
        (dict(group_size=33), "multiple of"),                       # 4-bit needs even groups
        (dict(residual_length=100), "multiple of group_size"),      # 100 % 32 != 0
        (dict(residual_length=0), "positive multiple"),             # channel grouping needs a window
        (dict(group_size=None), "group_size=None"),                 # channel grouping needs a count
        (dict(key_grouping="row"), "key_grouping"),
        (dict(symmetric=True), "only implemented for 8 bits"),
        (dict(residual_length=-1), "residual_length"),
    ],
)
def test_invalid_configs_are_rejected(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        KVQuantConfig(**kwargs)


def test_config_names_and_dict_are_serialisable() -> None:
    import json

    assert INT8.name == "int8-sym-head"
    assert KIVI4.name == "kivi-int4-g32-r128"
    assert KIVI2.name == "kivi-int2-g32-r128"
    assert "Kchannel" not in KIVI4.name  # the default (KIVI) axes are not spelled out
    json.dumps(KIVI4.as_dict())  # must not raise
    ablation = KVQuantConfig(key_grouping="token", residual_length=128)
    assert "Ktoken" in ablation.name  # non-KIVI axes ARE spelled out


# --------------------------------------------------------------------------- #
# prefill
# --------------------------------------------------------------------------- #
def test_prefill_returns_exact_input_and_splits_history_and_residual() -> None:
    layer = QuantizedKVLayer(KIVI4)
    k, v = _kv(300)
    out_k, out_v = layer.update(k, v)

    # Prefill attention is exact: only the *stored* cache is lossy.
    assert torch.equal(out_k, k) and torch.equal(out_v, v)
    assert layer.seq_len == 300
    assert layer.quantized_len == 256  # (300 // 128) * 128
    assert layer.residual_len == 44


def test_short_prefill_stays_entirely_in_fp16_residual() -> None:
    layer = QuantizedKVLayer(KIVI4)
    k, v = _kv(50)
    layer.update(k, v)
    assert layer.quantized_len == 0 and layer.residual_len == 50
    assert torch.equal(layer.materialize()[0], k)


# --------------------------------------------------------------------------- #
# the central correctness test
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cfg", [KIVI4, KIVI2, INT8], ids=lambda c: c.name)
@pytest.mark.parametrize("prefill", [0, 1, 127, 128, 200, 1000])
def test_incremental_cache_matches_direct_quantization_bit_for_bit(cfg, prefill) -> None:
    decode_steps = 300
    total = max(prefill, 1) + decode_steps if prefill == 0 else prefill + decode_steps
    k, v = _kv(total, seed=prefill + 1)
    layer = QuantizedKVLayer(cfg)

    t = 0
    if prefill:
        layer.update(k[:, :, :prefill], v[:, :, :prefill])
        t = prefill
    while t < total:
        out_k, out_v = layer.update(k[:, :, t : t + 1], v[:, :, t : t + 1])
        t += 1
        assert out_k.shape == (B, H, t, D) and out_v.shape == (B, H, t, D)
        assert layer.seq_len == t
        assert layer.quantized_len + layer.residual_len == t
        if cfg.residual_length:
            assert layer.residual_len < cfg.residual_length
            assert layer.quantized_len == (t // cfg.residual_length) * cfg.residual_length

    q = layer.quantized_len
    mat_k, mat_v = layer.materialize()
    assert mat_k.shape == (B, H, total, D)

    if q:
        exp_k, exp_v = _expected_history(cfg, k, v, q)
        assert torch.equal(mat_k[:, :, :q], exp_k), "quantized keys differ from direct quantization"
        assert torch.equal(mat_v[:, :, :q], exp_v), "quantized values differ from direct quantization"
    # the residual tail is the original tokens, untouched and in order
    assert torch.equal(mat_k[:, :, q:], k[:, :, q:])
    assert torch.equal(mat_v[:, :, q:], v[:, :, q:])


def test_chunked_prefill_reaches_the_same_state_as_one_shot() -> None:
    k, v = _kv(347, seed=5)
    one = QuantizedKVLayer(KIVI4)
    one.update(k, v)

    chunked = QuantizedKVLayer(KIVI4)
    start = 0
    for n in (100, 37, 1, 1, 200, 8):
        chunked.update(k[:, :, start : start + n], v[:, :, start : start + n])
        start += n
    assert start == 347

    assert (chunked.quantized_len, chunked.residual_len) == (one.quantized_len, one.residual_len)
    for a, b in zip(one.materialize(), chunked.materialize()):
        assert torch.equal(a, b)


def test_update_output_is_history_dequantized_plus_exact_recent_tokens() -> None:
    k, v = _kv(400, seed=9)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k[:, :, :300], v[:, :, :300])  # q=256, residual 44
    out_k, _ = layer.update(k[:, :, 300:301], v[:, :, 300:301])

    exp_k, _ = _expected_history(KIVI4, k, v, 256)
    assert torch.equal(out_k[:, :, :256], exp_k)
    assert torch.equal(out_k[:, :, 256:], k[:, :, 256:301])  # residual + new token: exact


def test_decode_is_deterministic() -> None:
    k, v = _kv(500, seed=3)

    def run():
        layer = QuantizedKVLayer(KIVI4)
        layer.update(k[:, :, :200], v[:, :, :200])
        for t in range(200, 500):
            layer.update(k[:, :, t : t + 1], v[:, :, t : t + 1])
        return layer.materialize()

    (a1, a2), (b1, b2) = run(), run()
    assert torch.equal(a1, b1) and torch.equal(a2, b2)


# --------------------------------------------------------------------------- #
# reconstruction quality
# --------------------------------------------------------------------------- #
def test_error_decreases_with_bits() -> None:
    k, v = _kv(512, seed=11)
    errs = {}
    for name, cfg in {"int8": INT8, "int4": KIVI4, "int2": KIVI2}.items():
        layer = QuantizedKVLayer(cfg)
        layer.update(k, v)
        mk, mv = layer.materialize()
        q = layer.quantized_len
        errs[name] = ((mk[:, :, :q] - k[:, :, :q]).float().abs().mean().item(),
                      (mv[:, :, :q] - v[:, :, :q]).float().abs().mean().item())
    for i in (0, 1):
        assert errs["int8"][i] < errs["int4"][i] < errs["int2"][i], errs


def test_per_channel_keys_beat_per_token_keys_for_channel_outliers_in_the_cache() -> None:
    """The KIVI claim, checked through the whole cache rather than the bare quantizer."""
    g = torch.Generator().manual_seed(21)
    k = torch.randn(B, H, 512, D, generator=g)
    k[..., 7] *= 50
    k[..., 90] *= 50
    k = k.half()
    v = torch.randn(B, H, 512, D, generator=g).half()

    def key_err(cfg):
        layer = QuantizedKVLayer(cfg)
        layer.update(k, v)
        mk, _ = layer.materialize()
        ordinary = torch.ones(D, dtype=torch.bool)
        ordinary[[7, 90]] = False
        return (mk - k)[..., ordinary].float().abs().mean().item()

    kivi = KVQuantConfig.kivi(bits=4, group_size=32, residual_length=128)
    naive = KVQuantConfig(key_grouping="token", value_grouping="token", group_size=32, residual_length=128)
    assert key_err(kivi) < key_err(naive) / 4


# --------------------------------------------------------------------------- #
# memory: measured, not estimated
# --------------------------------------------------------------------------- #
def _bits_per_element(cfg_bits: int, group: int, with_zero: bool) -> float:
    return cfg_bits + (16 * (2 if with_zero else 1)) / group


def test_kivi_int4_real_bytes_match_hand_computation() -> None:
    t = 2048  # multiple of R: nothing left in the residual
    k, v = _kv(t)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    r = layer.memory_report()

    elements = B * H * t * D
    assert r.residual_fp16_bytes == 0
    assert r.packed_payload_bytes == 2 * elements // 2            # K and V at 4 bits
    assert r.scale_bytes == 2 * (elements // 32) * 2              # one fp16 scale per group of 32
    assert r.zero_bytes == 2 * (elements // 32) * 2               # one fp16 zero per group of 32
    assert r.fp16_reference_bytes == fp16_kv_payload_bytes(B, 1, H, t, D)
    # 4 bits payload + 32 bits metadata per 32 elements = 5 bits  ->  68.75% saved
    assert abs(r.reduction_fraction - (1 - _bits_per_element(4, 32, True) / 16)) < 1e-12
    assert abs(r.reduction_fraction - 0.6875) < 1e-12
    assert r.padded_code_slots == 0


def test_int2_payload_is_a_quarter_of_the_uint8_form() -> None:
    k, v = _kv(1024)
    layer = QuantizedKVLayer(KIVI2)
    layer.update(k, v)
    r = layer.memory_report()
    assert r.packed_payload_bytes == 2 * (B * H * 1024 * D) // 4
    assert abs(r.reduction_fraction - (1 - _bits_per_element(2, 32, True) / 16)) < 1e-12  # 81.25%


def test_int8_real_bytes_match_hand_computation() -> None:
    t = 100  # no alignment requirement for per-token INT8
    k, v = _kv(t)
    layer = QuantizedKVLayer(INT8)
    layer.update(k, v)
    r = layer.memory_report()

    elements = B * H * t * D
    assert layer.residual_len == 0
    assert r.packed_payload_bytes == 2 * elements                 # 1 byte per element
    assert r.scale_bytes == 2 * (B * H * t) * 2                   # one fp16 scale per head vector
    assert r.zero_bytes == 0                                      # symmetric: no zero-point
    assert abs(r.reduction_fraction - (1 - (8 + 16 / D) / 16)) < 1e-12  # 49.22%


def test_report_total_equals_measured_storage_of_everything_held() -> None:
    """The breakdown must account for every persistent byte: no hidden copies."""
    k, v = _kv(1000, seed=2)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    for t in range(5):
        layer.update(*_kv(1, seed=100 + t))
    assert layer.memory_report().total_bytes == storage_bytes(layer.persistent_tensors())


def test_residual_does_not_pin_the_prefill_tensor() -> None:
    """
    A slice of the prefill K/V would keep the *entire* prefill tensor allocated.
    The residual must be an owned copy of just the tail tokens.
    """
    k, v = _kv(1000)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    assert layer.residual_len == 104
    expect = 2 * B * H * 104 * D * 2
    assert layer.memory_report().residual_fp16_bytes == expect

    held = {t.untyped_storage().data_ptr() for t in layer.persistent_tensors()}
    assert k.untyped_storage().data_ptr() not in held
    assert v.untyped_storage().data_ptr() not in held


def test_unflushed_prefill_is_copied_not_aliased() -> None:
    k, v = _kv(50)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    held = {t.untyped_storage().data_ptr() for t in layer.persistent_tensors()}
    assert k.untyped_storage().data_ptr() not in held
    k.zero_()  # mutating the caller's tensor must not corrupt the cache
    assert layer.materialize()[0].abs().sum() > 0


def test_non_contiguous_input_is_handled() -> None:
    # Built as [B, T, H, D] then transposed, exactly the memory layout a model's
    # projection produces: logically [B, H, T, D] but not contiguous.
    k = torch.randn(B, 300, H, D, generator=torch.Generator().manual_seed(1)).half().transpose(1, 2)
    v = torch.randn(B, 300, H, D, generator=torch.Generator().manual_seed(2)).half().transpose(1, 2)
    assert not k.is_contiguous()
    layer = QuantizedKVLayer(KIVI4)
    out_k, _ = layer.update(k, v)
    assert torch.equal(out_k, k)
    exp_k, _ = _expected_history(KIVI4, k, v, 256)
    assert torch.equal(layer.materialize()[0][:, :, :256], exp_k)
    assert layer.memory_report().residual_fp16_bytes == 2 * B * H * 44 * D * 2


def test_padding_from_non_divisible_head_dim_is_counted() -> None:
    """head_dim=48 with group 32 pads each token's feature axis to 64: 16 wasted slots."""
    cfg = KVQuantConfig(
        key_bits=4, value_bits=4, group_size=32, residual_length=0,
        key_grouping="token", value_grouping="token",
    )
    k, v = _kv(10, d=48)
    layer = QuantizedKVLayer(cfg)
    layer.update(k, v)
    assert layer.memory_report().padded_code_slots == 16 * (B * H * 10) * 2
    mk, mv = layer.materialize()
    assert mk.shape == k.shape and torch.isfinite(mk).all()


def test_savings_ordering_is_int2_gt_int4_gt_int8() -> None:
    k, v = _kv(2048)
    red = {}
    for name, cfg in {"int8": INT8, "int4": KIVI4, "int2": KIVI2}.items():
        layer = QuantizedKVLayer(cfg)
        layer.update(k, v)
        red[name] = layer.memory_report().reduction_fraction
    assert red["int2"] > red["int4"] > red["int8"] > 0.4


# --------------------------------------------------------------------------- #
# robustness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dtypes_are_preserved(dtype) -> None:
    k, v = _kv(300, dtype=dtype)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    out_k, out_v = layer.update(*_kv(1, dtype=dtype, seed=7))
    assert out_k.dtype == dtype and out_v.dtype == dtype
    assert torch.isfinite(out_k.float()).all()


def test_batch_dimension_is_supported() -> None:
    k, v = _kv(300, b=3, seed=4)
    layer = QuantizedKVLayer(KIVI4)
    layer.update(k, v)
    exp_k, _ = _expected_history(KIVI4, k, v, 256)
    assert torch.equal(layer.materialize()[0][:, :, :256], exp_k)


def test_constant_and_zero_inputs_do_not_produce_nan() -> None:
    layer = QuantizedKVLayer(KIVI4)
    z = torch.zeros(B, H, 256, D, dtype=torch.float16)
    layer.update(z, z.clone())
    c = torch.full((B, H, 128, D), 3.0, dtype=torch.float16)
    layer.update(c, c.clone())
    mk, mv = layer.materialize()
    assert torch.isfinite(mk).all() and torch.isfinite(mv).all()
    assert torch.equal(mk[:, :, :256], z)


def test_reset_empties_the_cache() -> None:
    layer = QuantizedKVLayer(KIVI4)
    layer.update(*_kv(300))
    layer.reset()
    assert layer.seq_len == 0 and layer.persistent_tensors() == []
    layer.update(*_kv(20, d=64))  # reset forgets the old head_dim, so a new one is accepted
    assert layer.seq_len == 20


@pytest.mark.parametrize("bad", ["kv_shape", "dtype", "head_dim", "ndim", "token_group_too_big"])
def test_invalid_updates_raise(bad) -> None:
    layer = QuantizedKVLayer(KIVI4)
    k, v = _kv(40)
    if bad == "kv_shape":
        with pytest.raises(ValueError, match="shapes differ"):
            layer.update(k, v[:, :, :-1])
    elif bad == "dtype":
        with pytest.raises(ValueError, match="dtypes differ"):
            layer.update(k, v.float())
    elif bad == "ndim":
        with pytest.raises(ValueError, match=r"\[B, H_kv, T, D\]"):
            layer.update(k[0], v[0])
    elif bad == "head_dim":
        layer.update(k, v)
        with pytest.raises(ValueError, match="does not match"):
            layer.update(*_kv(1, d=64))
    elif bad == "token_group_too_big":
        small = QuantizedKVLayer(KVQuantConfig.int8(group_size=64))
        with pytest.raises(ValueError, match="exceeds head_dim"):
            small.update(*_kv(4, d=32))


# --------------------------------------------------------------------------- #
# multi-layer container
# --------------------------------------------------------------------------- #
def test_multilayer_cache_keeps_layers_independent_and_aggregates_memory() -> None:
    cache = QuantizedKVCache(KIVI4)
    assert cache.get_seq_length(0) == 0
    data = {i: _kv(300 + 10 * i, seed=i) for i in range(3)}
    for i, (k, v) in data.items():
        out_k, _ = cache.update(k, v, layer_idx=i)
        assert torch.equal(out_k, k)

    assert [cache.get_seq_length(i) for i in range(3)] == [300, 310, 320]
    per_layer = [layer.memory_report() for layer in cache.layers]
    agg = cache.memory_report()
    assert agg.total_bytes == sum(r.total_bytes for r in per_layer)
    assert agg.fp16_reference_bytes == sum(
        fp16_kv_payload_bytes(B, 1, H, t, D) for t in (300, 310, 320)
    )
    assert agg.total_bytes == storage_bytes(cache.persistent_tensors())

    with pytest.raises(IndexError):
        cache.update(*_kv(1), layer_idx=-1)
    cache.reset()
    assert cache.get_seq_length(0) == 0 and cache.layers == []
