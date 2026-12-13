"""Exactness tests for sub-byte packing. Packing must be lossless, full stop."""

from __future__ import annotations

import pytest
import torch

from kv_quantization.packing import (
    PackedCodes,
    pack_low_bits,
    unpack_low_bits,
    values_per_byte,
)


@pytest.mark.parametrize("bits", [2, 4])
def test_all_representable_codes_round_trip(bits: int) -> None:
    """Every code in [0, 2**bits - 1] must survive pack -> unpack unchanged."""
    qmax = (1 << bits) - 1
    # Repeat the full alphabet enough times to cross byte boundaries in every phase.
    codes = torch.arange(0, qmax + 1, dtype=torch.uint8).repeat(7)
    packed = pack_low_bits(codes, bits, validate=True)
    assert torch.equal(unpack_low_bits(packed), codes)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 64, 127])
def test_odd_and_incomplete_lengths(bits: int, length: int) -> None:
    """Lengths that do not divide evenly into bytes must still round-trip exactly."""
    qmax = (1 << bits) - 1
    g = torch.Generator().manual_seed(length * 100 + bits)
    codes = torch.randint(0, qmax + 1, (length,), generator=g, dtype=torch.uint8)

    packed = pack_low_bits(codes, bits, validate=True)
    vpb = values_per_byte(bits)

    assert packed.data.shape[-1] == (length + vpb - 1) // vpb
    assert packed.padded_slots == (vpb - length % vpb) % vpb
    assert torch.equal(unpack_low_bits(packed), codes)


@pytest.mark.parametrize("bits", [2, 4])
def test_packed_size_is_truly_sub_byte(bits: int) -> None:
    """The packed buffer must be smaller than one byte per code -- that is the point."""
    n = 1024
    qmax = (1 << bits) - 1
    codes = torch.randint(0, qmax + 1, (n,), dtype=torch.uint8)
    packed = pack_low_bits(codes, bits)

    expected_bytes = n * bits // 8
    assert packed.nbytes == expected_bytes
    assert packed.nbytes == codes.numel() * codes.element_size() * bits // 8


def test_int4_byte_layout_is_little_endian_within_byte() -> None:
    """Element 0 goes in the low nibble, element 1 in the high nibble."""
    codes = torch.tensor([0x3, 0xA, 0xF, 0x0], dtype=torch.uint8)
    packed = pack_low_bits(codes, 4, validate=True)
    # 0x3 | (0xA << 4) = 0xA3 ; 0xF | (0x0 << 4) = 0x0F
    assert packed.data.tolist() == [0xA3, 0x0F]


def test_int2_byte_layout() -> None:
    codes = torch.tensor([0b01, 0b10, 0b11, 0b00], dtype=torch.uint8)
    packed = pack_low_bits(codes, 2, validate=True)
    # 0b01 | 0b10<<2 | 0b11<<4 | 0b00<<6 = 0b00111001 = 0x39
    assert packed.data.tolist() == [0x39]


@pytest.mark.parametrize("bits", [2, 4])
def test_multidimensional_packing_preserves_leading_dims(bits: int) -> None:
    """Only the last axis is packed; leading axes must be untouched."""
    qmax = (1 << bits) - 1
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, qmax + 1, (2, 3, 5, 33), generator=g, dtype=torch.uint8)

    packed = pack_low_bits(codes, bits, validate=True)
    vpb = values_per_byte(bits)

    assert packed.data.shape[:-1] == codes.shape[:-1]
    assert packed.data.shape[-1] == (33 + vpb - 1) // vpb
    assert torch.equal(unpack_low_bits(packed), codes)


def test_validate_rejects_out_of_range_codes() -> None:
    codes = torch.tensor([0, 7, 16], dtype=torch.uint8)  # 16 does not fit in 4 bits
    with pytest.raises(ValueError, match="out of range"):
        pack_low_bits(codes, 4, validate=True)


def test_pack_rejects_non_uint8() -> None:
    with pytest.raises(TypeError):
        pack_low_bits(torch.zeros(4, dtype=torch.int8), 4)


def test_bits_8_is_passthrough() -> None:
    codes = torch.randint(0, 256, (17,), dtype=torch.uint8)
    packed = pack_low_bits(codes, 8, validate=True)
    assert packed.nbytes == 17
    assert torch.equal(unpack_low_bits(packed), codes)


def test_unsupported_bit_width_raises() -> None:
    with pytest.raises(ValueError):
        values_per_byte(3)


def test_padded_slots_are_zero_filled_not_garbage() -> None:
    """The tail padding must not leak nonzero bits into the last byte."""
    codes = torch.tensor([0xF], dtype=torch.uint8)
    packed = pack_low_bits(codes, 4, validate=True)
    assert packed.data.tolist() == [0x0F]  # high nibble is the zero pad
    assert packed.padded_slots == 1
    assert torch.equal(unpack_low_bits(packed), codes)


def test_packed_codes_dataclass_reports_nbytes() -> None:
    data = torch.zeros(10, dtype=torch.uint8)
    pc = PackedCodes(data=data, bits=4, orig_len=20)
    assert pc.nbytes == 10
    assert pc.padded_slots == 0
