"""
kv_quantization -- Member 2 track: KV cache quantization.

Project: "Squeezing Long-Context Inference into Less Memory".

Phase 1 (baselines):      symmetric INT8, KIVI-style asymmetric INT4 (and INT2).
Phase 2 (modification):   Saliency-Protected Mixed Precision -- keep the top
                          2-5% highest-saliency tokens in FP16, pack the rest.

The package is deliberately layered so each piece can be tested without a GPU
or a model checkout:

    quantization.py  grouped symmetric / asymmetric quantization math
    packing.py       true sub-byte INT4 / INT2 bit packing
    memory.py        logical vs. real storage byte accounting
"""

from __future__ import annotations

__version__ = "0.1.0"

from kv_quantization.config import KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVCache, QuantizedKVLayer
from kv_quantization.quantized_tensor import QuantizedTensor
from kv_quantization.memory import (
    KVMemoryReport,
    fp16_kv_payload_bytes,
    logical_bytes,
    storage_bytes,
)
from kv_quantization.packing import (
    PackedCodes,
    pack_low_bits,
    unpack_low_bits,
    values_per_byte,
)
from kv_quantization.quantization import (
    AsymmetricGroups,
    SymmetricGroups,
    dequantize_asymmetric,
    dequantize_symmetric,
    num_groups,
    quantize_asymmetric,
    quantize_symmetric,
)

__all__ = [
    "__version__",
    # cache engine
    "KVQuantConfig",
    "QuantizedKVCache",
    "QuantizedKVLayer",
    "QuantizedTensor",
    # quantization
    "AsymmetricGroups",
    "SymmetricGroups",
    "quantize_symmetric",
    "dequantize_symmetric",
    "quantize_asymmetric",
    "dequantize_asymmetric",
    "num_groups",
    # packing
    "PackedCodes",
    "pack_low_bits",
    "unpack_low_bits",
    "values_per_byte",
    # memory
    "KVMemoryReport",
    "fp16_kv_payload_bytes",
    "logical_bytes",
    "storage_bytes",
]
