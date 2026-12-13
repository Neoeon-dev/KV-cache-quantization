"""
The quantized KV cache engine (framework-independent).

One engine, two baselines:

    KVQuantConfig.int8()   -> symmetric INT8, per-token K and V, no residual
    KVQuantConfig.kivi()   -> KIVI-style asymmetric INT4/INT2, per-channel K,
                              per-token V, FP16 residual window

This module has no dependency on Hugging Face.  ``QuantizedKVLayer`` is the
per-layer state machine; ``QuantizedKVCache`` is the multi-layer container with
the same ``update(k, v, layer_idx)`` shape as Transformers' cache, so the
Transformers adapter (next milestone) is a thin wrapper around it.

Lifecycle of one layer
----------------------
State = ( quantized history  ||  FP16 residual ), chronological, where
``||`` is concatenation along the token axis.

    update(k_new, v_new):
        1. output   = dequant(history) || residual || k_new      <- what attention sees
        2. pending  = residual || k_new
        3. if len(pending) >= R:  flush the leading floor(len/R)*R tokens into
           quantized history; the remainder (< R tokens) becomes the new residual
        4. return output

Consequences worth knowing:

* Step 1 means tokens that are *about to be flushed* are attended to at full
  precision on the step they arrive, and at quantized precision on every later
  step.  This matches the HF ``QuantizedLayer`` and the KIVI reference.
* On the very first call (prefill) history and residual are empty, so the output
  *is* the input: prefill attention is exact; only the stored cache is lossy.
* After every update the residual holds < R tokens, so the (history, residual)
  split is a pure function of the total length T:  history = (T // R) * R.
  That makes chunked prefill and one-shot prefill land in the same state.

What is deliberately NOT done: nothing here caches the dequantized tensors.  The
output of ``update`` is a fresh temporary per call.  This is a dequantize-then-
attend reference implementation: persistent storage is compressed, but each
attention call materialises one layer's full-precision K and V.  See the README
section on peak vs. persistent memory.
"""

from __future__ import annotations

import torch
from torch import Tensor

from kv_quantization.config import GROUP_AXIS, KVQuantConfig
from kv_quantization.memory import KVMemoryReport, storage_bytes
from kv_quantization.quantized_tensor import QuantizedTensor

__all__ = ["QuantizedKVLayer", "QuantizedKVCache"]


def _cat(parts: list[Tensor]) -> Tensor:
    """torch.cat that returns the sole element un-copied (aliasing is the caller's concern)."""
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)


class QuantizedKVLayer:
    """Compressed K/V storage for a single transformer layer."""

    def __init__(self, config: KVQuantConfig) -> None:
        self.config = config
        self._qk: QuantizedTensor | None = None
        self._qv: QuantizedTensor | None = None
        self._res_k: Tensor | None = None
        self._res_v: Tensor | None = None
        self._seq_len = 0          # LOGICAL length: tokens processed so far (what positions are counted in)
        self._n_evicted = 0        # tokens deleted by an eviction policy (0 unless a subclass evicts)

        # fixed by the first update
        self._group_size: int | None = None
        self._shape_bhd: tuple[int, int, int] | None = None
        self._dtype: torch.dtype | None = None
        self._device: torch.device | None = None

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def seq_len(self) -> int:
        """Logical length: how many tokens the model has processed.  RoPE positions of the next token."""
        return self._seq_len

    @property
    def physical_len(self) -> int:
        """Tokens actually stored (= seq_len unless tokens were evicted)."""
        return self._seq_len - self._n_evicted

    def mask_sizes(self, query_length: int) -> tuple[int, int]:
        """
        ``(kv_length, kv_offset)`` for the attention mask of the next ``query_length`` tokens.

        kv_length is the number of keys ``update`` will return; kv_offset maps physical key slots to
        logical positions (slot s sits at position s + kv_offset).  With no eviction the offset is 0.
        With eviction every stored token precedes every new token, so offset = evicted count makes
        stored tokens visible and keeps the new chunk causal -- see hf_adapter / test_snaphedge_hf.
        """
        return self.physical_len + query_length, self._n_evicted

    @property
    def quantized_len(self) -> int:
        return 0 if self._qk is None else self._qk.seq_len

    @property
    def residual_len(self) -> int:
        return 0 if self._res_k is None else int(self._res_k.shape[2])

    @property
    def effective_group_size(self) -> int | None:
        return self._group_size

    def persistent_tensors(self) -> list[Tensor]:
        """Every tensor this layer keeps alive between calls (for storage accounting)."""
        out: list[Tensor] = []
        for qt in (self._qk, self._qv):
            if qt is not None:
                out += qt.tensors()
        out += [t for t in (self._res_k, self._res_v) if t is not None]
        return out

    # ------------------------------------------------------------------ #
    # core
    # ------------------------------------------------------------------ #
    def _resolve_on_first_update(self, k: Tensor) -> None:
        b, h, _, d = k.shape
        cfg = self.config
        group = d if cfg.group_size is None else cfg.group_size
        for name, grouping in (("key", cfg.key_grouping), ("value", cfg.value_grouping)):
            if grouping == "token" and group > d and not cfg.fp16_survivors:
                raise ValueError(
                    f"{name} group_size={group} exceeds head_dim={d}; a token-grouped "
                    "group spans features, so it cannot be larger than head_dim"
                )
        self._group_size = group
        self._shape_bhd = (b, h, d)
        self._dtype = k.dtype
        self._device = k.device

    def _history(self) -> tuple[Tensor, Tensor] | None:
        """
        Dequantized history ``([B,H,Th,D], [B,H,Th,D])`` in chronological order, or
        ``None`` if nothing has been flushed.  A fresh temporary each call.

        The single point a subclass overrides when history is stored differently
        (the mixed-precision layer merges protected FP16 tokens back in here).
        """
        if self._qk is None:
            return None
        return self._qk.dequantize(), self._qv.dequantize()  # type: ignore[union-attr]

    def initialize_like(self, k: Tensor) -> None:
        """
        Fix batch / heads / head_dim / dtype / device from a (possibly 0-length)
        ``[B, H_kv, T, D]`` tensor without storing anything.  Idempotent.
        Lets a wrapper pre-initialise the layer, as Transformers' ``early_initialization`` does.
        """
        if self._shape_bhd is None:
            self._resolve_on_first_update(k)

    def _validate(self, k: Tensor, v: Tensor) -> None:
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"expected [B, H_kv, T, D] tensors, got {tuple(k.shape)} / {tuple(v.shape)}")
        if k.shape != v.shape:
            raise ValueError(
                f"key/value shapes differ: {tuple(k.shape)} vs {tuple(v.shape)} "
                "(this cache assumes equal K and V head_dim)"
            )
        if k.dtype != v.dtype:
            raise ValueError(f"key/value dtypes differ: {k.dtype} vs {v.dtype}")
        if self._shape_bhd is not None:
            b, h, _, d = k.shape
            if (b, h, d) != self._shape_bhd or k.dtype != self._dtype or k.device != self._device:
                raise ValueError(
                    f"update does not match the established cache: got (B,H,D)={(b, h, d)}, "
                    f"{k.dtype}, {k.device}; expected {self._shape_bhd}, {self._dtype}, {self._device}"
                )

    def _flush_count(self, pending_len: int) -> int:
        if self.config.fp16_survivors:
            return 0               # nothing is ever quantized: new tokens simply accumulate in FP16
        r = self.config.residual_length
        if r == 0:
            return pending_len
        return (pending_len // r) * r if pending_len >= r else 0

    def _quantize_block(self, x: Tensor, grouping: str, bits: int) -> QuantizedTensor:
        assert self._group_size is not None
        return QuantizedTensor.quantize(
            x,
            axis=GROUP_AXIS[grouping],
            group_size=self._group_size,
            bits=bits,
            symmetric=self.config.symmetric,
            scale_dtype=self.config.scale_dtype,
        )

    @torch.inference_mode()
    def update(self, key_states: Tensor, value_states: Tensor) -> tuple[Tensor, Tensor]:
        """
        Append ``[B, H_kv, T_new, D]`` keys/values; return the full chronological
        ``[B, H_kv, T_total, D]`` K and V that attention should consume.

        The returned tensors are temporaries: not retained by this object.
        """
        self._validate(key_states, value_states)
        if self._shape_bhd is None:
            self._resolve_on_first_update(key_states)
        cfg = self.config

        # 1. what attention sees: dequantized history || residual || new tokens
        parts_k: list[Tensor] = []
        parts_v: list[Tensor] = []
        hist = self._history()
        if hist is not None:
            parts_k.append(hist[0])
            parts_v.append(hist[1])
        if self._res_k is not None:
            parts_k.append(self._res_k)
            parts_v.append(self._res_v)  # type: ignore[arg-type]
        parts_k.append(key_states)
        parts_v.append(value_states)
        out_k, out_v = _cat(parts_k), _cat(parts_v)

        # 2. residual || new tokens
        if self._res_k is None:
            pending_k, pending_v, owned = key_states, value_states, False
        else:
            pending_k = torch.cat([self._res_k, key_states], dim=2)
            pending_v = torch.cat([self._res_v, value_states], dim=2)  # type: ignore[list-item]
            owned = True

        # 3. flush whole multiples of R into quantized history
        n_flush = self._flush_count(int(pending_k.shape[2]))
        if n_flush:
            blk_k = self._quantize_block(pending_k[:, :, :n_flush], cfg.key_grouping, cfg.key_bits)
            blk_v = self._quantize_block(pending_v[:, :, :n_flush], cfg.value_grouping, cfg.value_bits)
            self._qk = blk_k if self._qk is None else self._qk.append(blk_k)
            self._qv = blk_v if self._qv is None else self._qv.append(blk_v)
            rest_k, rest_v = pending_k[:, :, n_flush:], pending_v[:, :, n_flush:]
            # clone: a slice would keep the whole pending tensor (e.g. an entire
            # prefill) alive through its storage, silently erasing the savings.
            self._res_k = rest_k.clone() if rest_k.shape[2] else None
            self._res_v = rest_v.clone() if rest_v.shape[2] else None
        else:
            # `pending` aliases the caller's tensor on the first call -> must copy.
            self._res_k = pending_k if owned else pending_k.clone()
            self._res_v = pending_v if owned else pending_v.clone()

        self._seq_len += int(key_states.shape[2])
        assert self.quantized_len + self.residual_len == self.physical_len
        return out_k, out_v

    @torch.inference_mode()
    def materialize(self) -> tuple[Tensor, Tensor]:
        """Full chronological K, V as the model would see them now (a fresh temporary)."""
        if self._seq_len == 0:
            raise RuntimeError("cache is empty")
        parts_k: list[Tensor] = []
        parts_v: list[Tensor] = []
        hist = self._history()
        if hist is not None:
            parts_k.append(hist[0])
            parts_v.append(hist[1])
        if self._res_k is not None:
            parts_k.append(self._res_k)
            parts_v.append(self._res_v)  # type: ignore[arg-type]
        return _cat(parts_k), _cat(parts_v)

    def reset(self) -> None:
        self.__init__(self.config)  # type: ignore[misc]

    # ------------------------------------------------------------------ #
    # accounting
    # ------------------------------------------------------------------ #
    def memory_report(self) -> KVMemoryReport:
        """Measured storage of this layer, broken down by where the bytes live."""
        r = KVMemoryReport()
        if self._shape_bhd is None:
            return r
        b, h, d = self._shape_bhd
        for qt in (self._qk, self._qv):
            if qt is None:
                continue
            r.packed_payload_bytes += qt.payload_bytes
            r.scale_bytes += qt.scale_bytes
            r.zero_bytes += qt.zero_bytes
            r.padded_code_slots += qt.padded_code_slots
        r.residual_fp16_bytes = storage_bytes([self._res_k, self._res_v])
        elt = torch.empty(0, dtype=self._dtype).element_size()
        r.fp16_reference_bytes = 2 * b * h * self._seq_len * d * elt
        return r


class QuantizedKVCache:
    """Multi-layer container; ``update`` mirrors the Transformers cache signature."""

    def __init__(self, config: KVQuantConfig) -> None:
        self.config = config
        self.layers: list[QuantizedKVLayer] = []

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int) -> tuple[Tensor, Tensor]:
        if layer_idx < 0:
            raise IndexError(f"layer_idx must be >= 0, got {layer_idx}")
        while len(self.layers) <= layer_idx:
            self.layers.append(QuantizedKVLayer(self.config))
        return self.layers[layer_idx].update(key_states, value_states)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.layers[layer_idx].seq_len if layer_idx < len(self.layers) else 0

    def persistent_tensors(self) -> list[Tensor]:
        return [t for layer in self.layers for t in layer.persistent_tensors()]

    def memory_report(self) -> KVMemoryReport:
        total = KVMemoryReport()
        for layer in self.layers:
            total = total + layer.memory_report()
        return total

    def reset(self) -> None:
        self.layers = []
