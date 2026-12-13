"""
Honest byte accounting for compressed KV caches.

Two different numbers get confused constantly in quantization papers, so this
module keeps them strictly separate:

* **logical bytes** -- ``numel * element_size`` of a tensor.  This is what you
  would compute on paper.  It ignores the fact that a view can be backed by a
  much larger allocation.
* **storage bytes** -- the size of the *underlying allocations*, de-duplicated
  by storage pointer.  This is what actually occupies memory.  If two tensors
  are views of one buffer, it is counted once.  If a tensor is a narrow view of
  a buffer ten times its size, the whole buffer is counted, because the whole
  buffer is resident.

``storage_bytes`` is the number to quote for "persistent KV cache memory".
``logical_bytes`` is useful for sanity-checking against the closed-form
formulas, and the two are compared in the tests.

Neither of these is peak VRAM.  Peak VRAM must come from
``torch.cuda.max_memory_allocated()`` around a real forward pass; see
``profiling.py`` once it exists.  A byte estimate is not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Iterable

import torch
from torch import Tensor

__all__ = [
    "logical_bytes",
    "storage_bytes",
    "fp16_kv_payload_bytes",
    "KVMemoryReport",
]


def logical_bytes(*tensors: Tensor | None) -> int:
    """Sum of ``numel * element_size`` over the given tensors (``None`` ignored)."""
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def storage_bytes(tensors: Iterable[Tensor | None]) -> int:
    """
    Sum of distinct underlying allocation sizes.

    De-duplicates by ``untyped_storage().data_ptr()`` so that views sharing one
    buffer are counted exactly once.  This is the number that corresponds to
    real resident memory.
    """
    seen: dict[int, int] = {}
    for t in tensors:
        if t is None:
            continue
        store = t.untyped_storage()
        seen[store.data_ptr()] = store.nbytes()
    return sum(seen.values())


def fp16_kv_payload_bytes(
    batch: int,
    num_layers: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> int:
    """
    Closed-form size of an uncompressed KV cache:

        bytes = 2 * B * L * H_kv * T * D * bytes_per_element

    The leading 2 is K and V; ``bytes_per_element`` is 2 for fp16/bf16.
    Note ``H_kv`` -- with grouped-query attention this is the number of *KV*
    heads, which is usually far smaller than the number of query heads.
    """
    return 2 * batch * num_layers * num_kv_heads * seq_len * head_dim * bytes_per_element


@dataclass
class KVMemoryReport:
    """
    A breakdown of where the bytes of one compressed cache actually go.

    Every field is measured storage, not an estimate.  ``fp16_reference_bytes``
    is the closed-form uncompressed size for the same (B, L, H_kv, T, D), which
    is what the reduction percentage is taken against.
    """

    packed_payload_bytes: int = 0      # the sub-byte quantized codes
    scale_bytes: int = 0               # per-group scales
    zero_bytes: int = 0                # per-group zero-points / minima (affine only)
    protected_fp16_bytes: int = 0      # saliency-protected full-precision K/V
    residual_fp16_bytes: int = 0       # recent-token fp16 residual window
    index_bytes: int = 0               # protected-position indices, group bookkeeping
    other_bytes: int = 0               # anything else held persistently

    fp16_reference_bytes: int = 0
    padded_code_slots: int = 0         # wasted sub-byte slots from incomplete groups
    notes: list[str] = field(default_factory=list)

    def __add__(self, other: "KVMemoryReport") -> "KVMemoryReport":
        """Field-wise sum, used to aggregate per-layer reports into a whole-cache report."""
        if not isinstance(other, KVMemoryReport):
            return NotImplemented
        out = KVMemoryReport()
        for f in fields(KVMemoryReport):
            if f.name == "notes":
                continue
            setattr(out, f.name, getattr(self, f.name) + getattr(other, f.name))
        out.notes = list(dict.fromkeys(self.notes + other.notes))  # de-duplicated, ordered
        return out

    @property
    def total_bytes(self) -> int:
        return (
            self.packed_payload_bytes
            + self.scale_bytes
            + self.zero_bytes
            + self.protected_fp16_bytes
            + self.residual_fp16_bytes
            + self.index_bytes
            + self.other_bytes
        )

    @property
    def metadata_bytes(self) -> int:
        """Everything that is not the packed payload itself."""
        return self.total_bytes - self.packed_payload_bytes

    @property
    def compression_ratio(self) -> float:
        """fp16 bytes / compressed bytes (higher is better). 0.0 if undefined."""
        return self.fp16_reference_bytes / self.total_bytes if self.total_bytes else 0.0

    @property
    def reduction_fraction(self) -> float:
        """Fraction of the fp16 cache saved, in [0, 1]. 0.0 if undefined."""
        if not self.fp16_reference_bytes:
            return 0.0
        return 1.0 - self.total_bytes / self.fp16_reference_bytes

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "packed_payload_bytes": self.packed_payload_bytes,
            "scale_bytes": self.scale_bytes,
            "zero_bytes": self.zero_bytes,
            "protected_fp16_bytes": self.protected_fp16_bytes,
            "residual_fp16_bytes": self.residual_fp16_bytes,
            "index_bytes": self.index_bytes,
            "other_bytes": self.other_bytes,
            "metadata_bytes": self.metadata_bytes,
            "total_bytes": self.total_bytes,
            "total_mib": self.total_bytes / (1024**2),
            "fp16_reference_bytes": self.fp16_reference_bytes,
            "fp16_reference_mib": self.fp16_reference_bytes / (1024**2),
            "compression_ratio": self.compression_ratio,
            "reduction_percent": 100.0 * self.reduction_fraction,
            "padded_code_slots": self.padded_code_slots,
            "notes": "; ".join(self.notes),
        }

    def summary(self) -> str:
        d = self.as_dict()
        return (
            f"KV cache: {d['total_mib']:.2f} MiB vs fp16 {d['fp16_reference_mib']:.2f} MiB "
            f"({d['reduction_percent']:.2f}% saved, {d['compression_ratio']:.2f}x) | "
            f"payload {self.packed_payload_bytes / 1024**2:.2f} MiB, "
            f"metadata {self.metadata_bytes / 1024**2:.2f} MiB"
        )
