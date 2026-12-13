"""
Tests for byte accounting.

The headline claim of this project is a memory number, so the thing that
computes that number needs to be at least as trustworthy as the thing that
saves the memory.
"""

from __future__ import annotations

import torch

from kv_quantization.memory import (
    KVMemoryReport,
    fp16_kv_payload_bytes,
    logical_bytes,
    storage_bytes,
)
from kv_quantization.packing import pack_low_bits
from kv_quantization.quantization import quantize_asymmetric


def test_fp16_payload_formula() -> None:
    """2 * B * L * H_kv * T * D * 2 bytes."""
    b = fp16_kv_payload_bytes(
        batch=1, num_layers=28, num_kv_heads=8, seq_len=32768, head_dim=128
    )
    assert b == 2 * 1 * 28 * 8 * 32768 * 128 * 2
    assert b == 3_758_096_384  # ~3.5 GiB, Llama-3.2-3B shape at 32K


def test_logical_bytes_matches_dtype_sizes() -> None:
    assert logical_bytes(torch.zeros(10, dtype=torch.float16)) == 20
    assert logical_bytes(torch.zeros(10, dtype=torch.uint8)) == 10
    assert logical_bytes(torch.zeros(4, dtype=torch.float32), None) == 16


def test_storage_bytes_deduplicates_views() -> None:
    """Two views of one buffer must be counted once, not twice."""
    base = torch.zeros(100, dtype=torch.float16)  # 200 bytes
    a, b = base[:50], base[50:]
    assert logical_bytes(a, b) == 200
    assert storage_bytes([a, b]) == 200
    assert storage_bytes([base, a, b]) == 200


def test_storage_bytes_counts_whole_backing_allocation() -> None:
    """
    A narrow view of a big buffer keeps the big buffer alive, and we report it.

    This is deliberate: a cache that slices a preallocated arena is really
    holding the arena, and pretending otherwise would overstate the savings.
    """
    base = torch.zeros(1000, dtype=torch.float16)  # 2000 bytes
    view = base[:10]
    assert logical_bytes(view) == 20
    assert storage_bytes([view]) == 2000
    # ...whereas a copy owns only what it needs.
    assert storage_bytes([view.clone()]) == 20


def test_storage_bytes_separates_distinct_allocations() -> None:
    a = torch.zeros(10, dtype=torch.float16)   # 20
    b = torch.zeros(10, dtype=torch.uint8)     # 10
    assert storage_bytes([a, b]) == 30


def test_int4_packing_halves_a_uint8_buffer() -> None:
    """End-to-end: quantize -> pack -> the payload really is 4 bits/element."""
    x = torch.randn(1, 2, 128, 64, dtype=torch.float32)
    q = quantize_asymmetric(x, axis=2, group_size=32, bits=4)
    packed = pack_low_bits(q.codes, 4)

    n_elements = x.numel()
    assert packed.nbytes == n_elements // 2            # 4 bits each
    assert packed.nbytes == logical_bytes(q.codes) // 2  # half the uint8 form


def test_report_arithmetic_is_consistent() -> None:
    r = KVMemoryReport(
        packed_payload_bytes=1000,
        scale_bytes=100,
        zero_bytes=100,
        protected_fp16_bytes=200,
        residual_fp16_bytes=50,
        index_bytes=50,
        fp16_reference_bytes=4000,
    )
    assert r.total_bytes == 1500
    assert r.metadata_bytes == 500
    assert r.compression_ratio == 4000 / 1500
    assert abs(r.reduction_fraction - (1 - 1500 / 4000)) < 1e-12
    assert abs(r.as_dict()["reduction_percent"] - 62.5) < 1e-9


def test_reports_add_fieldwise() -> None:
    a = KVMemoryReport(packed_payload_bytes=10, scale_bytes=2, fp16_reference_bytes=100, notes=["x"])
    b = KVMemoryReport(packed_payload_bytes=5, zero_bytes=3, fp16_reference_bytes=50,
                       padded_code_slots=7, notes=["x", "y"])
    s = a + b
    assert (s.packed_payload_bytes, s.scale_bytes, s.zero_bytes) == (15, 2, 3)
    assert s.fp16_reference_bytes == 150 and s.padded_code_slots == 7
    assert s.total_bytes == a.total_bytes + b.total_bytes
    assert s.notes == ["x", "y"]


def test_report_handles_empty_state_without_dividing_by_zero() -> None:
    r = KVMemoryReport()
    assert r.total_bytes == 0
    assert r.compression_ratio == 0.0
    assert r.reduction_fraction == 0.0
    assert "0.00 MiB" in r.summary()


def test_ideal_mixed_precision_payload_matches_spec_table() -> None:
    """
    Sanity-check the spec's ideal-saving table: bits/element = 16p + b(1-p).

    These are *ideal payload* numbers that ignore metadata and residuals. The
    real implementation must never report these as measured savings; this test
    just pins the arithmetic we compare against.
    """

    def saved(p: float, b: int) -> float:
        return 1.0 - (16.0 * p + b * (1.0 - p)) / 16.0

    assert abs(saved(0.00, 8) - 0.50) < 1e-9
    assert abs(saved(0.00, 4) - 0.75) < 1e-9
    assert abs(saved(0.02, 4) - 0.735) < 1e-9
    assert abs(saved(0.05, 4) - 0.7125) < 1e-9
    assert abs(saved(0.00, 2) - 0.875) < 1e-9
    assert abs(saved(0.02, 2) - 0.8575) < 1e-9
    assert abs(saved(0.05, 2) - 0.83125) < 1e-9
