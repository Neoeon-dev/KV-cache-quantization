"""
Grouped quantization primitives for KV-cache compression.

All KV tensors in this project use the decoder-only attention layout

    [B, H_kv, T, D]
      B    : batch size
      H_kv : number of *key/value* heads (with GQA this is <= number of query heads)
      T    : sequence length (tokens cached so far)
      D    : head dimension

Two quantization families are provided:

1. ``quantize_symmetric``  -- signed symmetric, used for the INT8 baseline.
       scale = max(|x|) / qmax                 (qmax = 2**(bits-1) - 1 = 127 for INT8)
       q     = clamp(round(x / scale), -qmax, qmax)
       x_hat = q * scale

2. ``quantize_asymmetric`` -- unsigned affine / min-max, used for KIVI-style INT4/INT2.
       scale = (max - min) / (2**bits - 1)
       q     = clamp(round((x - min) / scale), 0, 2**bits - 1)
       x_hat = q * scale + min

Both operate on *groups*: the tensor is split along one axis into contiguous
chunks of ``group_size`` elements, and every chunk gets its own scale (and, for
the asymmetric case, its own zero-point/min).  Which axis you pick is the whole
point of KIVI:

    Keys   -> quantize along the TOKEN axis (axis=2) => a scale per feature
              channel, per group of tokens.  This is "per-channel" quantization
              and it exists because key tensors have a few feature channels with
              persistently large magnitude; grouping along tokens keeps those
              outlier channels from inflating the scale of everything else.
    Values -> quantize along the FEATURE axis (axis=3) => a scale per token, per
              group of features.  This is "per-token" quantization; value
              outliers are not channel-structured, and per-token grouping is what
              keeps the attention output accurate.

Numerical policy (documented on purpose -- these choices are measurable):

* Statistics (min/max/absmax) are computed in float32 regardless of input dtype,
  so that an fp16 cache does not overflow or lose precision while reducing.
* Scales and zero-points are *stored* in ``scale_dtype`` (fp16 by default) and
  the forward quantization uses the **stored** (already-rounded) values, so the
  encoder and the decoder agree exactly.  Storing metadata in fp16 is what KIVI
  does and it halves metadata overhead versus fp32; the cost shows up as a small
  extra reconstruction error, which the tests measure rather than hide.
* Degenerate groups are handled explicitly:
    - symmetric, all-zero group  -> scale forced to 1, codes 0, x_hat = 0 (exact)
    - asymmetric, constant group -> scale forced to 1, codes 0, x_hat = min
  Neither path can produce a NaN or an inf.
* Incomplete groups are padded by *replicating the last real element* rather
  than with zeros.  Zero-padding would drag the group min/max toward zero and
  corrupt the scale of the real elements; edge replication cannot, because the
  replicated value is already inside the group range.  Padded slots are real
  wasted storage and are counted as such by ``memory.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "SymmetricGroups",
    "AsymmetricGroups",
    "quantize_symmetric",
    "dequantize_symmetric",
    "quantize_asymmetric",
    "dequantize_asymmetric",
    "num_groups",
]


# --------------------------------------------------------------------------- #
# grouping helpers
# --------------------------------------------------------------------------- #
def num_groups(length: int, group_size: int) -> int:
    """Number of groups needed to cover ``length`` elements (ceil division)."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    return (length + group_size - 1) // group_size


def _storable_scale(scale: Tensor, scale_dtype: torch.dtype) -> Tensor:
    """
    Cast a positive fp32 scale to its storage dtype without ever producing 0.

    A group with a tiny non-zero range has a tiny positive scale that can
    underflow to exactly 0 in fp16 (smallest subnormal ~6e-8).  Dividing by that
    gives inf/NaN, and NaN -> uint8 is platform-defined.  Replacing the
    underflowed scale by 1 makes every code 0 and the reconstruction equal to the
    group minimum / zero, an error no larger than the (tiny) group range.

    Not handled: a scale that *overflows* the storage dtype (needs bf16 input
    with range > 65504 * qmax while storing fp16 scales).  Use
    ``scale_dtype=torch.float32`` or ``torch.bfloat16`` for such data.
    """
    stored = scale.to(scale_dtype)
    return torch.where(stored > 0, stored, torch.ones_like(stored))


def _to_groups(x: Tensor, axis: int, group_size: int) -> tuple[Tensor, torch.Size, int]:
    """
    Move ``axis`` to the end, pad it up to a multiple of ``group_size`` by
    replicating the last element, and split it into groups.

    Returns ``(grouped, moved_shape, orig_len)`` where ``grouped`` has shape
    ``(*moved_shape[:-1], n_groups, group_size)``.  ``moved_shape`` and
    ``orig_len`` are what ``_from_groups`` needs to undo this exactly.
    """
    axis = axis % x.ndim
    xm = x.movedim(axis, -1)
    moved_shape = xm.shape
    orig_len = moved_shape[-1]
    if orig_len == 0:
        raise ValueError("cannot group a zero-length axis")

    n_groups = num_groups(orig_len, group_size)
    padded_len = n_groups * group_size
    if padded_len != orig_len:
        tail = xm[..., -1:].expand(*xm.shape[:-1], padded_len - orig_len)
        xm = torch.cat([xm, tail], dim=-1)

    grouped = xm.reshape(*moved_shape[:-1], n_groups, group_size)
    return grouped, moved_shape, orig_len


def _from_groups(
    grouped: Tensor, moved_shape: torch.Size, orig_len: int, axis: int, ndim: int
) -> Tensor:
    """Exact inverse of ``_to_groups`` (drops the replication padding)."""
    axis = axis % ndim
    flat = grouped.reshape(*moved_shape[:-1], -1)[..., :orig_len]
    return flat.movedim(-1, axis)


# --------------------------------------------------------------------------- #
# symmetric signed quantization (INT8 baseline)
# --------------------------------------------------------------------------- #
@dataclass
class SymmetricGroups:
    """Symmetrically quantized data plus everything needed to invert it."""

    codes: Tensor        # int8, shape (*moved_shape[:-1], n_groups, group_size)
    scale: Tensor        # scale_dtype, shape (*moved_shape[:-1], n_groups, 1)
    axis: int
    group_size: int
    bits: int
    orig_len: int        # length along `axis` before padding
    moved_shape: torch.Size
    ndim: int
    out_dtype: torch.dtype


def quantize_symmetric(
    x: Tensor,
    axis: int,
    group_size: int,
    bits: int = 8,
    scale_dtype: torch.dtype = torch.float16,
) -> SymmetricGroups:
    """Symmetric signed group quantization along ``axis``."""
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    qmax = 2 ** (bits - 1) - 1

    grouped, moved_shape, orig_len = _to_groups(x, axis, group_size)
    gf = grouped.to(torch.float32)

    amax = gf.abs().amax(dim=-1, keepdim=True)
    scale = amax / qmax
    # All-zero group -> scale 0 -> division by zero. Force 1; codes become 0 and
    # the reconstruction is exactly 0, which is the right answer.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))

    scale_stored = _storable_scale(scale, scale_dtype)
    codes = torch.clamp(torch.round(gf / scale_stored.to(torch.float32)), -qmax, qmax)

    return SymmetricGroups(
        codes=codes.to(torch.int8),
        scale=scale_stored,
        axis=axis % x.ndim,
        group_size=group_size,
        bits=bits,
        orig_len=orig_len,
        moved_shape=moved_shape,
        ndim=x.ndim,
        out_dtype=x.dtype,
    )


def dequantize_symmetric(g: SymmetricGroups, dtype: torch.dtype | None = None) -> Tensor:
    """Reconstruct ``x_hat = codes * scale`` in the original layout."""
    recon = g.codes.to(torch.float32) * g.scale.to(torch.float32)
    out = _from_groups(recon, g.moved_shape, g.orig_len, g.axis, g.ndim)
    return out.to(dtype or g.out_dtype)


# --------------------------------------------------------------------------- #
# asymmetric affine quantization (KIVI-style INT4 / INT2)
# --------------------------------------------------------------------------- #
@dataclass
class AsymmetricGroups:
    """Affine-quantized data. ``codes`` are *unsigned* in [0, 2**bits - 1]."""

    codes: Tensor        # uint8, shape (*moved_shape[:-1], n_groups, group_size)
    scale: Tensor        # scale_dtype, shape (*moved_shape[:-1], n_groups, 1)
    zero: Tensor         # scale_dtype, the group minimum ("min" in min-max affine)
    axis: int
    group_size: int
    bits: int
    orig_len: int
    moved_shape: torch.Size
    ndim: int
    out_dtype: torch.dtype


def quantize_asymmetric(
    x: Tensor,
    axis: int,
    group_size: int,
    bits: int,
    scale_dtype: torch.dtype = torch.float16,
) -> AsymmetricGroups:
    """Asymmetric (affine / min-max) unsigned group quantization along ``axis``."""
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    qmax = 2**bits - 1

    grouped, moved_shape, orig_len = _to_groups(x, axis, group_size)
    gf = grouped.to(torch.float32)

    gmin = gf.amin(dim=-1, keepdim=True)
    gmax = gf.amax(dim=-1, keepdim=True)
    scale = (gmax - gmin) / qmax
    # Constant group (max == min) -> scale 0. Force 1; codes become 0 and the
    # reconstruction is exactly `gmin`, i.e. the constant itself.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))

    scale_stored = _storable_scale(scale, scale_dtype)
    zero_stored = gmin.to(scale_dtype)
    codes = torch.clamp(
        torch.round((gf - zero_stored.to(torch.float32)) / scale_stored.to(torch.float32)),
        0,
        qmax,
    )

    return AsymmetricGroups(
        codes=codes.to(torch.uint8),
        scale=scale_stored,
        zero=zero_stored,
        axis=axis % x.ndim,
        group_size=group_size,
        bits=bits,
        orig_len=orig_len,
        moved_shape=moved_shape,
        ndim=x.ndim,
        out_dtype=x.dtype,
    )


def dequantize_asymmetric(g: AsymmetricGroups, dtype: torch.dtype | None = None) -> Tensor:
    """Reconstruct ``x_hat = codes * scale + zero`` in the original layout."""
    recon = g.codes.to(torch.float32) * g.scale.to(torch.float32) + g.zero.to(torch.float32)
    out = _from_groups(recon, g.moved_shape, g.orig_len, g.axis, g.ndim)
    return out.to(dtype or g.out_dtype)
