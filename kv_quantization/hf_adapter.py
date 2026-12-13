"""
Transformers (v5) adapter for the quantized KV cache.

Why this is thin: all compression logic lives in ``kivi_cache.QuantizedKVLayer``
and knows nothing about Hugging Face.  This module only translates between that
engine and the ``Cache`` / ``CacheLayerMixin`` protocol that
``model.generate`` and the attention-mask code actually call.

What the model calls, and what we answer
----------------------------------------
``layer.update(k, v, ...)``        -> engine.update; returns the full chronological
                                      [B, H_kv, T_total, D] K, V for attention.
``layer.get_seq_length()``         -> tokens stored (quantized history + residual).
``layer.get_mask_sizes(q_len)``    -> (seq_len + q_len, 0).  The causal mask is built
                                      for exactly the K/V length ``update`` returns,
                                      with offset 0 because nothing is evicted and
                                      the output is always chronological from token 0.
                                      This is the hook that keeps RoPE positions,
                                      cache positions and masks consistent.
``layer.get_max_length()``         -> -1 (unbounded, like DynamicLayer).

RoPE needs no handling here: keys are cached *after* rotary embedding is applied
by the model, at their true absolute positions, and quantization preserves token
order, so a dequantized key is a slightly noisy copy of the rotated key at the
same position.

Transformers v5 API note (verified on 5.27.0): pass the cache as ``cache=``, not
``past_key_values=``.  The old keyword still works but emits a deprecation warning
and is scheduled for removal (5.40.0 for ``forward``, 6.0.0 for ``generate``).

Unsupported on purpose (each raises a clear error rather than silently doing the
wrong thing): beam search (``reorder_cache``), ``crop`` / speculative-decoding
rollback, sliding-window or hybrid-attention models, CPU/disk offloading.

This module imports ``transformers`` at import time and is therefore *not*
imported by ``kv_quantization/__init__``: the core package stays usable without it.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    from transformers.cache_utils import Cache, CacheLayerMixin, get_layer_types_and_kwargs
except ImportError as exc:  # pragma: no cover - depends on the installed version
    raise ImportError(
        "kv_quantization.hf_adapter targets the Transformers v5 cache API "
        "(Cache / CacheLayerMixin / get_layer_types_and_kwargs). "
        f"Installed version does not provide it: {exc}"
    ) from exc

from kv_quantization.config import KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVLayer
from kv_quantization.memory import KVMemoryReport
from kv_quantization.mixed_precision import MixedPrecisionLayer
from kv_quantization.snaphedge_layer import SnapHedgeLayer

__all__ = ["HFQuantizedLayer", "QuantizedHFCache"]


class HFQuantizedLayer(CacheLayerMixin):
    """One transformer layer's cache, speaking the Transformers layer protocol."""

    is_sliding = False
    is_croppable = False
    is_compileable = False  # python-side state machine; not torch.compile-friendly

    def __init__(self, config: KVQuantConfig, layer_idx: int = 0) -> None:
        super().__init__()
        # Hybrid layer when token eviction is requested; Phase 2 layer when only protection is; else Phase 1
        self.engine: QuantizedKVLayer
        if config.eviction != "none":
            self.engine = SnapHedgeLayer(config, layer_idx)
        elif config.protected_fraction > 0:
            self.engine = MixedPrecisionLayer(config, layer_idx)
        else:
            self.engine = QuantizedKVLayer(config)

    # -- protocol ---------------------------------------------------------- #
    def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
        self.engine.initialize_like(key_states)
        self.device = key_states.device
        self.is_initialized = True

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs) -> tuple[Tensor, Tensor]:
        # *args/**kwargs carry cache_position etc.; the engine needs neither: RoPE is already baked into
        # the keys, and the logical length it keeps supplies the positions of future tokens.
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        return self.engine.update(key_states, value_states)

    def get_seq_length(self) -> int:
        # LOGICAL length (tokens processed). The model derives cache_position / RoPE positions of the next
        # token from this, so it must not shrink when tokens are evicted.
        return self.engine.seq_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # (keys returned by update, offset mapping stored slots to logical positions); offset is 0 unless
        # tokens were evicted.  See SnapHedgeLayer / test_snaphedge_hf for the derivation and the oracle.
        return self.engine.mask_sizes(query_length)

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.engine.reset()
        self.is_initialized = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError(
            "QuantizedHFCache does not support beam search / batch reordering; use num_beams=1."
        )

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove == 0:
            return
        raise NotImplementedError(
            "QuantizedHFCache cannot crop: quantization groups are not invertible per token."
        )

    def offload(self) -> None:
        raise NotImplementedError("offloading is not supported by QuantizedHFCache")

    def prefetch(self) -> None:
        raise NotImplementedError("offloading is not supported by QuantizedHFCache")


class QuantizedHFCache(Cache):
    """
    Drop-in cache for ``model.generate(cache=...)`` / ``model(..., cache=...)``.

        cache = QuantizedHFCache(model.config, KVQuantConfig.kivi(bits=4))
        out = model.generate(**inputs, cache=cache, do_sample=False)
        print(cache.memory_report().summary())
    """

    def __init__(self, model_config, quant_config: KVQuantConfig) -> None:
        text_config = model_config.get_text_config(decoder=True)
        layer_types, _ = get_layer_types_and_kwargs(text_config)
        unsupported = set(layer_types) - {"full_attention"}
        if unsupported:
            raise ValueError(
                "QuantizedHFCache supports full-attention models only; found layer types "
                f"{sorted(unsupported)}"
            )
        self.quant_config = quant_config
        super().__init__(
            layers=[HFQuantizedLayer(quant_config, i) for i in range(text_config.num_hidden_layers)]
        )

    # -- accounting (aggregates the engine's measured storage) -------------- #
    def memory_report(self) -> KVMemoryReport:
        total = KVMemoryReport()
        for layer in self.layers:
            total = total + layer.engine.memory_report()
        return total

    def persistent_tensors(self) -> list[Tensor]:
        return [t for layer in self.layers for t in layer.engine.persistent_tensors()]
