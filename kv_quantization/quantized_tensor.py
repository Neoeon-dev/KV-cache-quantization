"""
``QuantizedTensor``: one K or V tensor in its stored (compressed) form.

It owns the packed integer payload plus the scale / zero metadata, can be
dequantized on demand, and can be *appended to along the token axis* -- which is
what a growing KV cache needs.

Stored layout
-------------
Quantizing ``x : [B, H, T, D]`` along ``axis`` moves that axis last, splits it
into groups, and gives (see ``quantization._to_groups``)

    axis = 2  (channel grouping, Keys):   data  [B, H, D, T/G, G']
                                          scale [B, H, D, T/G, 1]
    axis = 3  (token grouping,  Values):  data  [B, H, T, D/G, G']
                                          scale [B, H, T, D/G, 1]

where ``G' = G`` for INT8 and ``G / values_per_byte`` for packed INT4/INT2.
Appending tokens therefore concatenates along dim 3 (keys) or dim 2 (values).

What is *not* stored: any full-precision copy.  ``dequantize`` returns a fresh
temporary, and the caller decides whether it lives past one attention call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from kv_quantization.memory import storage_bytes
from kv_quantization.packing import PackedCodes, pack_low_bits, unpack_low_bits, values_per_byte
from kv_quantization.quantization import (
    AsymmetricGroups,
    SymmetricGroups,
    dequantize_asymmetric,
    dequantize_symmetric,
    quantize_asymmetric,
    quantize_symmetric,
)

__all__ = ["QuantizedTensor"]


@dataclass
class QuantizedTensor:
    data: Tensor                 # int8 codes (symmetric) or packed uint8 (asymmetric)
    scale: Tensor
    zero: Tensor | None          # None <=> symmetric
    bits: int
    axis: int                    # 2 (groups along tokens) or 3 (groups along features)
    group_size: int
    axis_len: int                # real (unpadded) length along `axis`
    out_dtype: torch.dtype       # dtype the original tensor had

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def quantize(
        cls,
        x: Tensor,
        *,
        axis: int,
        group_size: int,
        bits: int,
        symmetric: bool,
        scale_dtype: torch.dtype = torch.float16,
    ) -> "QuantizedTensor":
        if x.ndim != 4:
            raise ValueError(f"expected a [B, H_kv, T, D] tensor, got shape {tuple(x.shape)}")
        if axis not in (2, 3):
            raise ValueError(f"axis must be 2 (tokens) or 3 (features), got {axis}")

        if symmetric:
            if bits != 8:
                raise ValueError("symmetric quantization is implemented for 8 bits only")
            g = quantize_symmetric(x, axis, group_size, bits=8, scale_dtype=scale_dtype)
            return cls(g.codes, g.scale, None, 8, axis, group_size, g.orig_len, x.dtype)

        a = quantize_asymmetric(x, axis, group_size, bits, scale_dtype=scale_dtype)
        packed = pack_low_bits(a.codes, bits)
        return cls(packed.data, a.scale, a.zero, bits, axis, group_size, a.orig_len, x.dtype)

    # ------------------------------------------------------------------ #
    # shape facts
    # ------------------------------------------------------------------ #
    @property
    def symmetric(self) -> bool:
        return self.zero is None

    @property
    def _token_dim(self) -> int:
        """Dimension of ``data``/``scale`` that indexes tokens (groups for keys)."""
        return 3 if self.axis == 2 else 2

    @property
    def seq_len(self) -> int:
        """Number of tokens held."""
        return self.axis_len if self.axis == 2 else int(self.data.shape[2])

    # ------------------------------------------------------------------ #
    # reconstruction
    # ------------------------------------------------------------------ #
    def dequantize(self, dtype: torch.dtype | None = None) -> Tensor:
        """Reconstruct ``[B, H, T, D]``. Returns a fresh temporary tensor."""
        out_dtype = dtype or self.out_dtype
        # leading dims of the grouped layout == moved shape without its last axis
        moved_shape = torch.Size((*self.data.shape[:-2], self.axis_len))

        if self.symmetric:
            sg = SymmetricGroups(
                codes=self.data, scale=self.scale, axis=self.axis,
                group_size=self.group_size, bits=8, orig_len=self.axis_len,
                moved_shape=moved_shape, ndim=4, out_dtype=self.out_dtype,
            )
            return dequantize_symmetric(sg, out_dtype)

        codes = unpack_low_bits(PackedCodes(self.data, self.bits, self.group_size))
        ag = AsymmetricGroups(
            codes=codes, scale=self.scale, zero=self.zero, axis=self.axis,
            group_size=self.group_size, bits=self.bits, orig_len=self.axis_len,
            moved_shape=moved_shape, ndim=4, out_dtype=self.out_dtype,
        )
        return dequantize_asymmetric(ag, out_dtype)

    # ------------------------------------------------------------------ #
    # growth
    # ------------------------------------------------------------------ #
    def append(self, other: "QuantizedTensor") -> "QuantizedTensor":
        """
        Return a new ``QuantizedTensor`` holding ``self`` followed by ``other``.

        For channel-grouped (key) tensors the existing length must be a multiple
        of ``group_size`` -- otherwise the last stored group is partially padded
        and gluing more tokens after it would put padding in the middle of the
        sequence.  The cache never does this (its flushes are group-aligned).
        """
        mismatches = [
            n for n in ("bits", "axis", "group_size", "out_dtype")
            if getattr(self, n) != getattr(other, n)
        ]
        if self.symmetric != other.symmetric:
            mismatches.append("symmetric")
        if mismatches:
            raise ValueError(f"cannot append QuantizedTensors that differ in: {mismatches}")
        if self.axis == 3 and self.axis_len != other.axis_len:
            raise ValueError("value tensors must share head_dim to be appended")
        if self.axis == 2 and self.axis_len % self.group_size != 0:
            raise ValueError(
                f"cannot append after a partial group (length {self.axis_len}, "
                f"group_size {self.group_size})"
            )

        d = self._token_dim
        return QuantizedTensor(
            data=torch.cat([self.data, other.data], dim=d),
            scale=torch.cat([self.scale, other.scale], dim=d),
            zero=None if self.zero is None else torch.cat([self.zero, other.zero], dim=d),
            bits=self.bits,
            axis=self.axis,
            group_size=self.group_size,
            axis_len=self.axis_len + other.axis_len if self.axis == 2 else self.axis_len,
            out_dtype=self.out_dtype,
        )

    # ------------------------------------------------------------------ #
    # accounting (real storage, not estimates)
    # ------------------------------------------------------------------ #
    def tensors(self) -> list[Tensor]:
        return [t for t in (self.data, self.scale, self.zero) if t is not None]

    @property
    def payload_bytes(self) -> int:
        return storage_bytes([self.data])

    @property
    def scale_bytes(self) -> int:
        return storage_bytes([self.scale])

    @property
    def zero_bytes(self) -> int:
        return storage_bytes([self.zero]) if self.zero is not None else 0

    @property
    def padded_code_slots(self) -> int:
        """
        Code slots that hold no real element: replication padding of an
        incomplete final group (and any sub-byte tail).  They are real storage.
        """
        vpb = 1 if self.symmetric else values_per_byte(self.bits)
        slots = self.data.numel() * vpb
        real = math.prod(self.data.shape[:-2]) * self.axis_len
        return slots - real
