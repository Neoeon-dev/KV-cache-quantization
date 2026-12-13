"""
Tests for the grouped quantization primitives.

The important properties are:
  * shape and layout are preserved exactly (nothing is dropped or reordered),
  * degenerate inputs (zeros, constants) cannot produce NaN/inf,
  * the reconstruction error respects the theoretical bound scale/2,
  * grouping happens on the axis we claim it happens on.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.quantization import (
    dequantize_asymmetric,
    dequantize_symmetric,
    num_groups,
    quantize_asymmetric,
    quantize_symmetric,
)

# KV layout used throughout: [B, H_kv, T, D]
KEY_TOKEN_AXIS = 2      # per-channel keys group along tokens
VALUE_FEATURE_AXIS = 3  # per-token values group along features


def _kv(shape=(2, 3, 40, 16), seed: int = 0, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float32).to(dtype)


# --------------------------------------------------------------------------- #
# shape / layout preservation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("axis", [0, 1, 2, 3, -1, -2])
@pytest.mark.parametrize("group_size", [1, 3, 8, 16, 1000])
def test_symmetric_preserves_shape(axis: int, group_size: int) -> None:
    x = _kv()
    out = dequantize_symmetric(quantize_symmetric(x, axis, group_size))
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("axis", [KEY_TOKEN_AXIS, VALUE_FEATURE_AXIS])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("group_size", [1, 5, 16, 32, 64])
def test_asymmetric_preserves_shape(axis: int, bits: int, group_size: int) -> None:
    x = _kv()
    out = dequantize_asymmetric(quantize_asymmetric(x, axis, group_size, bits))
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_group_count_matches_ceil_division() -> None:
    x = _kv(shape=(1, 1, 33, 8))
    q = quantize_asymmetric(x, KEY_TOKEN_AXIS, group_size=8, bits=4)
    assert q.codes.shape[-2] == num_groups(33, 8) == 5
    assert q.orig_len == 33
    # 5 groups * 8 = 40 slots for 33 real tokens -> 7 replication-padded slots
    assert q.codes.shape[-2] * q.codes.shape[-1] - 33 == 7


def test_non_contiguous_input_round_trips() -> None:
    """Quantizing a transposed view must give the same answer as a contiguous copy."""
    base = _kv(shape=(2, 40, 3, 16), seed=7)
    x = base.transpose(1, 2)  # -> [2, 3, 40, 16], non-contiguous
    assert not x.is_contiguous()

    a = dequantize_asymmetric(quantize_asymmetric(x, KEY_TOKEN_AXIS, 16, 4))
    b = dequantize_asymmetric(quantize_asymmetric(x.contiguous(), KEY_TOKEN_AXIS, 16, 4))
    assert torch.equal(a, b)


# --------------------------------------------------------------------------- #
# degenerate groups
# --------------------------------------------------------------------------- #
def test_all_zero_tensor_symmetric_is_exact_and_finite() -> None:
    x = torch.zeros(1, 2, 32, 8)
    q = quantize_symmetric(x, KEY_TOKEN_AXIS, 16)
    out = dequantize_symmetric(q)
    assert torch.isfinite(q.scale).all()
    assert torch.equal(out, x)


def test_all_zero_tensor_asymmetric_is_exact_and_finite() -> None:
    x = torch.zeros(1, 2, 32, 8)
    out = dequantize_asymmetric(quantize_asymmetric(x, VALUE_FEATURE_AXIS, 8, 4))
    assert torch.isfinite(out).all()
    assert torch.equal(out, x)


@pytest.mark.parametrize("const", [-3.5, 0.0, 1.0, 2.25])
def test_constant_group_reconstructs_exactly(const: float) -> None:
    """A constant group has zero range; affine quantization should be lossless."""
    x = torch.full((1, 1, 16, 4), const)
    q = quantize_asymmetric(
        x, KEY_TOKEN_AXIS, group_size=16, bits=4, scale_dtype=torch.float32
    )
    assert (q.codes == 0).all()
    assert torch.equal(dequantize_asymmetric(q), x)


def test_mixed_signs_keep_zero_representable_symmetric() -> None:
    """Symmetric quantization maps exact zeros to exact zeros."""
    x = torch.tensor([[[[-2.0, 0.0, 1.0, 2.0]]]])
    out = dequantize_symmetric(
        quantize_symmetric(x, VALUE_FEATURE_AXIS, 4, scale_dtype=torch.float32)
    )
    assert out[0, 0, 0, 1].item() == 0.0


def test_single_element_group_is_lossless_in_fp32_metadata() -> None:
    """group_size=1 means one scale per element: reconstruction must be exact."""
    x = _kv(shape=(1, 1, 8, 4), seed=3)
    q = quantize_asymmetric(x, VALUE_FEATURE_AXIS, 1, 4, scale_dtype=torch.float32)
    # Each group is a single value -> constant group -> stored exactly in `zero`.
    assert torch.allclose(dequantize_asymmetric(q), x, atol=0, rtol=0)


# --------------------------------------------------------------------------- #
# error bounds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_asymmetric_error_within_half_scale(bits: int) -> None:
    """Affine rounding error must never exceed scale/2 for any element."""
    x = _kv(shape=(2, 2, 64, 32), seed=11)
    group_size = 32
    q = quantize_asymmetric(
        x, VALUE_FEATURE_AXIS, group_size, bits, scale_dtype=torch.float32
    )
    out = dequantize_asymmetric(q)

    # Per-group scale, broadcast back over the feature axis.
    scale = q.scale.squeeze(-1).repeat_interleave(group_size, dim=-1)
    scale = scale[..., : x.shape[VALUE_FEATURE_AXIS]]
    assert ((x - out).abs() <= scale / 2 + 1e-6).all()


def test_symmetric_int8_error_within_half_scale() -> None:
    x = _kv(shape=(2, 2, 64, 32), seed=13)
    group_size = 32
    q = quantize_symmetric(
        x, VALUE_FEATURE_AXIS, group_size, bits=8, scale_dtype=torch.float32
    )
    out = dequantize_symmetric(q)
    scale = q.scale.squeeze(-1).repeat_interleave(group_size, dim=-1)
    scale = scale[..., : x.shape[VALUE_FEATURE_AXIS]]
    assert ((x - out).abs() <= scale / 2 + 1e-6).all()


def test_more_bits_never_hurts() -> None:
    x = _kv(shape=(1, 2, 64, 32), seed=17)
    errs = []
    for bits in (2, 4, 8):
        out = dequantize_asymmetric(
            quantize_asymmetric(x, VALUE_FEATURE_AXIS, 32, bits, scale_dtype=torch.float32)
        )
        errs.append((x - out).abs().mean().item())
    assert errs[0] > errs[1] > errs[2]


def test_smaller_groups_never_hurt() -> None:
    x = _kv(shape=(1, 2, 128, 64), seed=19)
    err_big = (
        x - dequantize_asymmetric(quantize_asymmetric(x, VALUE_FEATURE_AXIS, 64, 4))
    ).abs().mean().item()
    err_small = (
        x - dequantize_asymmetric(quantize_asymmetric(x, VALUE_FEATURE_AXIS, 16, 4))
    ).abs().mean().item()
    assert err_small < err_big


# --------------------------------------------------------------------------- #
# the KIVI grouping argument: axis choice actually matters
# --------------------------------------------------------------------------- #
OUTLIER_CHANNELS = (5, 37)


def _key_like_with_channel_outliers(seed: int) -> torch.Tensor:
    """A key-shaped tensor with a couple of persistently huge feature channels."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, 2, 128, 64, generator=g)
    for c in OUTLIER_CHANNELS:
        k[..., c] *= 50.0
    return k


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_per_channel_beats_per_token_for_channel_outlier_keys(seed: int) -> None:
    """
    The empirical claim KIVI rests on, reproduced on synthetic data.

    Keys have a few *feature channels* that are persistently large across all
    tokens.  Grouping along the token axis (per-channel) gives those channels
    their own scales, quarantining them.  Grouping along the feature axis
    (per-token) forces every group to span both the huge and the ordinary
    channels, so one outlier inflates the step size for 31 innocent neighbours.

    Measured ratios on this fixture across seeds 0-4 are 4.2-4.7x overall and
    11.3-11.8x on the non-outlier channels; the thresholds below sit well under
    those so the test checks the mechanism rather than a lucky seed.
    """
    k = _key_like_with_channel_outliers(seed)

    per_channel = dequantize_asymmetric(quantize_asymmetric(k, KEY_TOKEN_AXIS, 32, 4))
    per_token = dequantize_asymmetric(quantize_asymmetric(k, VALUE_FEATURE_AXIS, 32, 4))

    err_channel = (k - per_channel).abs().mean().item()
    err_token = (k - per_token).abs().mean().item()
    assert err_channel < err_token / 3, (err_channel, err_token)

    # The mechanism is specifically that outliers crush their *neighbours*, so
    # the gap should be far larger once the outlier channels' own (legitimately
    # large) error is excluded.
    ordinary = torch.ones(k.shape[-1], dtype=torch.bool)
    for c in OUTLIER_CHANNELS:
        ordinary[c] = False
    err_channel_ord = (k - per_channel)[..., ordinary].abs().mean().item()
    err_token_ord = (k - per_token)[..., ordinary].abs().mean().item()
    assert err_channel_ord < err_token_ord / 6, (err_channel_ord, err_token_ord)


def test_per_token_beats_per_channel_for_unstructured_values() -> None:
    """
    The converse, so the previous test is not just "axis=2 is always better".

    Value tensors have no persistent channel structure but do have occasional
    large *tokens*.  There, per-token grouping is the one that quarantines the
    outlier, and per-channel grouping is the one that spreads the damage.
    """
    g = torch.Generator().manual_seed(53)
    v = torch.randn(1, 2, 128, 64, generator=g)
    v[:, :, 17, :] *= 50.0   # a few outlier tokens, all channels
    v[:, :, 96, :] *= 50.0

    per_token = dequantize_asymmetric(quantize_asymmetric(v, VALUE_FEATURE_AXIS, 32, 4))
    per_channel = dequantize_asymmetric(quantize_asymmetric(v, KEY_TOKEN_AXIS, 32, 4))

    ordinary = torch.ones(v.shape[2], dtype=torch.bool)
    ordinary[17] = ordinary[96] = False
    err_token_ord = (v - per_token)[:, :, ordinary].abs().mean().item()
    err_channel_ord = (v - per_channel)[:, :, ordinary].abs().mean().item()
    assert err_token_ord < err_channel_ord / 3, (err_token_ord, err_channel_ord)


def test_quantization_axis_is_the_one_we_claim() -> None:
    """
    Changing a single token must only perturb that token's group.

    With per-channel keys (grouping along tokens), editing token t changes the
    scale of the group containing t, for every channel -- but leaves tokens in
    other groups bit-identical.
    """
    x = _kv(shape=(1, 1, 64, 8), seed=29)
    group_size = 16
    base = dequantize_asymmetric(quantize_asymmetric(x, KEY_TOKEN_AXIS, group_size, 4))

    y = x.clone()
    y[0, 0, 3, :] += 100.0  # token 3 lives in group 0
    pert = dequantize_asymmetric(quantize_asymmetric(y, KEY_TOKEN_AXIS, group_size, 4))

    assert not torch.equal(base[0, 0, :group_size], pert[0, 0, :group_size])
    assert torch.equal(base[0, 0, group_size:], pert[0, 0, group_size:])


# --------------------------------------------------------------------------- #
# code range / dtype contracts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_asymmetric_codes_stay_in_unsigned_range(bits: int) -> None:
    x = _kv(shape=(2, 2, 50, 24), seed=31)
    q = quantize_asymmetric(x, KEY_TOKEN_AXIS, 16, bits)
    assert q.codes.dtype == torch.uint8
    assert int(q.codes.min()) >= 0
    assert int(q.codes.max()) <= (1 << bits) - 1


def test_symmetric_codes_stay_in_signed_range() -> None:
    x = _kv(shape=(2, 2, 50, 24), seed=37)
    q = quantize_symmetric(x, KEY_TOKEN_AXIS, 16, bits=8)
    assert q.codes.dtype == torch.int8
    assert int(q.codes.min()) >= -127
    assert int(q.codes.max()) <= 127


def test_fp16_input_round_trips_as_fp16() -> None:
    x = _kv(shape=(1, 2, 32, 16), seed=41, dtype=torch.float16)
    out = dequantize_asymmetric(quantize_asymmetric(x, KEY_TOKEN_AXIS, 16, 4))
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()


def test_large_magnitude_input_does_not_overflow_fp16_stats() -> None:
    """fp16 maxes out near 65504; statistics are computed in fp32 to avoid inf."""
    x = torch.full((1, 1, 16, 4), 60000.0, dtype=torch.float16)
    x[0, 0, 0, 0] = -60000.0
    out = dequantize_asymmetric(quantize_asymmetric(x, KEY_TOKEN_AXIS, 16, 4))
    assert torch.isfinite(out).all()


def test_tiny_range_group_does_not_underflow_scale_to_zero() -> None:
    """
    Regression: range 1e-9 -> scale ~7e-11, which underflows to 0 in fp16.
    The stored scale must stay positive so the codes are well-defined integers
    rather than the result of casting inf/NaN.
    """
    x = torch.zeros(1, 1, 32, 4)
    x[..., 0, :] = 1e-9

    qa = quantize_asymmetric(x, KEY_TOKEN_AXIS, 32, 4)
    assert (qa.scale > 0).all()
    assert (qa.codes == 0).all()
    out = dequantize_asymmetric(qa)
    assert torch.isfinite(out).all()
    assert (x - out).abs().max().item() <= 1e-9 + 1e-12  # error bounded by the group range

    qs = quantize_symmetric(x, KEY_TOKEN_AXIS, 32, 8)
    assert (qs.scale > 0).all()
    assert torch.isfinite(dequantize_symmetric(qs)).all()


@pytest.mark.parametrize("bits", [0, 9])
def test_invalid_bit_width_raises(bits: int) -> None:
    with pytest.raises(ValueError):
        quantize_asymmetric(_kv(shape=(1, 1, 8, 4)), KEY_TOKEN_AXIS, 4, bits)


def test_invalid_group_size_raises() -> None:
    with pytest.raises(ValueError):
        quantize_asymmetric(_kv(shape=(1, 1, 8, 4)), KEY_TOKEN_AXIS, 0, 4)
