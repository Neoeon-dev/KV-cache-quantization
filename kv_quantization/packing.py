"""
True sub-byte bit packing for INT4 and INT2 codes.

This module is what makes the memory savings *real*.  A ``uint8`` tensor whose
values happen to lie in ``[0, 15]`` still occupies one byte per element, so it
is not INT4 compression -- it is INT8 storage of INT4 values.  Here we pack

    INT4 : 2 values per byte   (nibbles at bit offsets 0, 4)
    INT2 : 4 values per byte   (crumbs at bit offsets 0, 2, 4, 6)

Packing happens along the **last** dimension only.  Leading dimensions are kept
intact, which matters downstream: it lets the mixed-precision cache slice out
individual tokens/groups without unpacking the whole tensor.

Layout convention (little-endian within the byte): element ``i`` of a packed
run lands at bit offset ``(i % vpb) * bits``.  So for INT4,

    byte = low_nibble(codes[0]) | (codes[1] << 4)

If the packed axis is not a multiple of ``values_per_byte`` the tail is
zero-padded; ``PackedCodes.orig_len`` records the true length so that
``unpack_low_bits`` can trim it.  Zero padding is safe here (unlike in
quantization) because padded slots are discarded on unpack and never
participate in a scale computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["PackedCodes", "pack_low_bits", "unpack_low_bits", "values_per_byte"]

_SUPPORTED_BITS = (1, 2, 4, 8)


def values_per_byte(bits: int) -> int:
    """How many ``bits``-wide codes fit in one byte."""
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {_SUPPORTED_BITS}, got {bits}")
    return 8 // bits


@dataclass
class PackedCodes:
    """A packed uint8 buffer plus the metadata needed to unpack it exactly."""

    data: Tensor          # uint8, shape (*leading, ceil(orig_len / values_per_byte))
    bits: int
    orig_len: int         # true length of the packed (last) axis before padding

    @property
    def padded_slots(self) -> int:
        """Number of wasted code slots in the final byte (per leading index)."""
        vpb = values_per_byte(self.bits)
        rem = self.orig_len % vpb
        return 0 if rem == 0 else vpb - rem

    @property
    def nbytes(self) -> int:
        """Bytes actually occupied by the packed payload."""
        return self.data.numel() * self.data.element_size()


def pack_low_bits(codes: Tensor, bits: int, validate: bool = False) -> PackedCodes:
    """
    Pack unsigned ``bits``-wide codes along the last dimension into uint8 bytes.

    ``codes`` must be ``uint8`` with values in ``[0, 2**bits - 1]``.  Values are
    masked to the low ``bits`` bits; the quantizers in ``quantization.py``
    already clamp to that range, so the mask is a no-op for well-formed input.
    Pass ``validate=True`` (used by the tests) to raise instead of masking --
    it costs a device synchronisation, so it is off by default.
    """
    if codes.dtype != torch.uint8:
        raise TypeError(f"codes must be uint8, got {codes.dtype}")
    vpb = values_per_byte(bits)
    qmax = (1 << bits) - 1

    if validate and codes.numel() and int(codes.max().item()) > qmax:
        raise ValueError(f"code out of range for {bits}-bit packing (max allowed {qmax})")

    orig_len = codes.shape[-1]
    if bits == 8:
        return PackedCodes(data=codes.contiguous(), bits=8, orig_len=orig_len)

    n_bytes = (orig_len + vpb - 1) // vpb
    pad = n_bytes * vpb - orig_len
    if pad:
        codes = torch.cat(
            [codes, codes.new_zeros(*codes.shape[:-1], pad)], dim=-1
        )

    # (*leading, n_bytes, vpb) -> OR the vpb slices together at their bit offsets
    view = codes.reshape(*codes.shape[:-1], n_bytes, vpb)
    out = torch.zeros(
        *view.shape[:-1], dtype=torch.uint8, device=codes.device
    )
    for i in range(vpb):
        nibble = view[..., i] & qmax
        out |= nibble << (i * bits)

    return PackedCodes(data=out, bits=bits, orig_len=orig_len)


def unpack_low_bits(packed: PackedCodes) -> Tensor:
    """Exact inverse of :func:`pack_low_bits`. Returns uint8 codes."""
    bits = packed.bits
    if bits == 8:
        return packed.data

    vpb = values_per_byte(bits)
    qmax = (1 << bits) - 1
    data = packed.data

    # (*leading, n_bytes) -> (*leading, n_bytes, vpb)
    shifts = torch.arange(vpb, device=data.device, dtype=torch.uint8) * bits
    expanded = (data.unsqueeze(-1) >> shifts) & qmax
    flat = expanded.reshape(*data.shape[:-1], -1)
    return flat[..., : packed.orig_len].contiguous()
