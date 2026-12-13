"""
Saliency-Protected Mixed Precision: the Phase 2 cache layer.

A small, fixed set of high-saliency prefill tokens is kept in FP16; every other
history token is stored in packed INT4/INT2 exactly as in Phase 1.

Storage layout (per layer, per K and V)
---------------------------------------
Positions ``[0, T)`` of the prefill split into three disjoint sets:

    residual   [hist, T)        FP16, the tail (< residual_length tokens), as in Phase 1
    protected  P  subset of [0, hist)   FP16, ``n_p`` tokens chosen by saliency
    compressed C = [0, hist) \\ P        packed low-bit, in chronological order

where ``hist = (T // R) * R``.  Only the *eligible* region ``[0, hist)`` is ever
scored or protected, so the residual is never double counted.

How protected positions interact with per-channel Key grouping.  Keys are grouped
along the token axis in blocks of ``G`` tokens.  Removing protected tokens leaves
holes in absolute position, but quantization groups are formed over the compact
stream ``C`` -- consecutive *non-protected* tokens -- so a group may straddle a
hole.  That is harmless: a channel's min/max over those ``G`` tokens does not care
whether they were adjacent in the original sequence.  (If protected tokens are
the outlier-heavy ones, removing them also narrows the groups' ranges, which
helps the rest.  That is a real effect of this design, separable from "the
protected tokens are stored exactly"; the random-protection control is what
tells the two apart.)

To keep the stream a whole number of groups, ``protected_count`` is rounded to a
multiple of ``G``.  Consequences, all measured not assumed:
    * wasted packed slots / padding in the compressed stream: **0**
    * later flush blocks append to the stream without ever crossing a partial group
    * the achieved protected fraction deviates from the request by <= G/2 tokens

Metadata cost: positions of protected tokens, ``int32``, ``n_p`` entries per layer
(shared across KV heads and across K/V).  The complement is recomputed from them on
demand and is *not* persisted.

Cache lifecycle
---------------
1. First ``update`` with ``T >= R``: the exact FP16 K/V are staged and returned
   (prefill attention is exact).  For ``key_l2`` / ``random`` selection happens
   immediately.  For attention-based methods the layer waits for
   ``receive_scores(scores)`` -- delivered by the attention hook right after this
   layer's attention -- and then splits staged K/V into protected / compressed /
   residual and drops the staged tensors.
2. Later ``update`` calls behave exactly as in Phase 1: new tokens go to the
   residual and flush into the compressed stream in blocks.  **The selection is
   fixed at prefill** (dynamic protection is out of scope); later tokens are never
   protected.
3. ``update`` returns ``dequant(history) ++ residual ++ new`` with protected tokens
   merged back at their original positions -- chronological order is preserved.

Because compression happens layer by layer inside the prefill forward, the full
FP16 cache of *all* layers is never resident at once: peak extra memory during
prefill is one layer's staged K/V.
"""

from __future__ import annotations

import torch
from torch import Tensor

from kv_quantization.config import ATTENTION_METHODS, KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVLayer
from kv_quantization.memory import KVMemoryReport, storage_bytes
from kv_quantization.saliency import compute_scores, protected_count, select_protected

__all__ = ["MixedPrecisionLayer"]


class MixedPrecisionLayer(QuantizedKVLayer):
    """``QuantizedKVLayer`` plus a protected-FP16 set chosen at prefill."""

    def __init__(self, config: KVQuantConfig, layer_idx: int = 0) -> None:
        super().__init__(config)
        self.layer_idx = layer_idx
        self._pk: Tensor | None = None       # [B, H, n_p, D] protected keys, FP16/bf16
        self._pv: Tensor | None = None
        self._p_idx: Tensor | None = None    # [n_p] int32, ascending absolute positions
        self._staged: tuple[Tensor, Tensor] | None = None
        self._hist_len = 0                   # eligible region length of the scored prefill
        self._prefill_hist = 0               # same, kept for reporting after finalize

    def reset(self) -> None:
        self.__init__(self.config, self.layer_idx)  # type: ignore[misc]

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def is_staged(self) -> bool:
        """True between the prefill ``update`` and the arrival of saliency scores."""
        return self._staged is not None

    @property
    def protected_count(self) -> int:
        return 0 if self._pk is None else int(self._pk.shape[2])

    @property
    def effective_protected_fraction(self) -> float:
        """Achieved protected fraction of the eligible prefill region (0 if none)."""
        return self.protected_count / self._prefill_hist if self._prefill_hist else 0.0

    @property
    def quantized_len(self) -> int:
        """History length = compressed tokens + protected tokens."""
        n_c = 0 if self._qk is None else self._qk.seq_len
        return n_c + self.protected_count

    def protected_positions(self) -> Tensor:
        """Absolute positions of the protected tokens (CPU int64 copy, ascending)."""
        if self._p_idx is None:
            return torch.empty(0, dtype=torch.long)
        return self._p_idx.long().cpu()

    def persistent_tensors(self) -> list[Tensor]:
        out = super().persistent_tensors()
        out += [t for t in (self._pk, self._pv, self._p_idx) if t is not None]
        if self._staged is not None:
            out += list(self._staged)
        return out

    # ------------------------------------------------------------------ #
    # update
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def update(self, key_states: Tensor, value_states: Tensor) -> tuple[Tensor, Tensor]:
        if self._staged is not None:
            raise RuntimeError(
                "this layer's prefill is waiting for saliency scores "
                f"(method={self.config.saliency_method!r}) but update() was called again. "
                "Attention-based saliency needs the prefill to run inside "
                "`kv_quantization.hf_saliency.prefill_document(...)` (or any code that calls "
                "receive_scores after each layer's attention). Use saliency_method='key_l2' or "
                "'random' if you do not want the attention hook."
            )

        cfg = self.config
        if self._seq_len == 0 and cfg.protected_fraction > 0:
            t = int(key_states.shape[2])
            hist = t if cfg.residual_length == 0 else (t // cfg.residual_length) * cfg.residual_length
            if hist > 0:
                return self._scored_prefill(key_states, value_states, hist)
        return super().update(key_states, value_states)

    def _scored_prefill(self, k: Tensor, v: Tensor, hist: int) -> tuple[Tensor, Tensor]:
        self._validate(k, v)
        self._resolve_on_first_update(k)
        self._staged = (k, v)        # references only: the model holds these alive anyway
        self._hist_len = hist
        self._seq_len = int(k.shape[2])
        if self.config.saliency_method not in ATTENTION_METHODS:
            self._finalize(None)
        return k, v                  # prefill attention is exact

    def receive_scores(self, scores: Tensor) -> None:
        """Deliver ``[T]`` saliency scores for the staged prefill and compress it."""
        if self._staged is None:
            raise RuntimeError("no prefill is waiting for saliency scores")
        t = int(self._staged[0].shape[2])
        scores = scores.reshape(-1)
        if scores.shape[0] != t:
            raise ValueError(f"expected {t} scores (one per prefill token), got {scores.shape[0]}")
        self._finalize(scores)

    # ------------------------------------------------------------------ #
    # the split into protected / compressed / residual
    # ------------------------------------------------------------------ #
    def _finalize(self, scores: Tensor | None) -> None:
        assert self._staged is not None
        k, v = self._staged
        self._staged = None
        cfg = self.config
        t, hist = int(k.shape[2]), self._hist_len
        assert self._group_size is not None

        align = self._group_size if cfg.key_grouping == "channel" else 1
        n_prot = protected_count(hist, cfg.protected_fraction, align)

        gen = None
        if cfg.saliency_method == "random":
            gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + self.layer_idx)
        if cfg.saliency_method == "key_l2":
            scores = compute_scores("key_l2", k)
        pin = cfg.sink_tokens if cfg.sink_policy == "pin" else 0
        exclude = cfg.sink_tokens if cfg.sink_policy == "exclude" else 0
        idx = select_protected(
            scores, hist, n_prot, cfg.saliency_method, gen, device=k.device, pin=pin, exclude=exclude
        )

        prot = torch.zeros(hist, dtype=torch.bool, device=k.device)
        prot[idx] = True
        comp_idx = (~prot).nonzero().squeeze(1)

        if n_prot:
            self._pk = k.index_select(2, idx)        # index_select copies: owns its storage
            self._pv = v.index_select(2, idx)
            self._p_idx = idx.to(torch.int32)
        if comp_idx.numel():
            self._qk = self._quantize_block(k.index_select(2, comp_idx), cfg.key_grouping, cfg.key_bits)
            self._qv = self._quantize_block(v.index_select(2, comp_idx), cfg.value_grouping, cfg.value_bits)
        if t > hist:
            self._res_k = k[:, :, hist:].clone()
            self._res_v = v[:, :, hist:].clone()

        self._prefill_hist = hist
        assert self.quantized_len + self.residual_len == self._seq_len

    # ------------------------------------------------------------------ #
    # reconstruction: merge protected tokens back at their original positions
    # ------------------------------------------------------------------ #
    def _history(self) -> tuple[Tensor, Tensor] | None:
        if self._pk is None:
            return super()._history()
        assert self._shape_bhd is not None and self._p_idx is not None and self._pv is not None
        b, h, d = self._shape_bhd
        n_c = 0 if self._qk is None else self._qk.seq_len
        n = n_c + self.protected_count

        pidx = self._p_idx.long()
        out_k = self._pk.new_empty(b, h, n, d)
        out_v = self._pv.new_empty(b, h, n, d)
        out_k.index_copy_(2, pidx, self._pk)
        out_v.index_copy_(2, pidx, self._pv)
        if n_c:
            pm = torch.zeros(n, dtype=torch.bool, device=pidx.device)
            pm[pidx] = True
            cidx = (~pm).nonzero().squeeze(1)       # recomputed, never persisted
            out_k.index_copy_(2, cidx, self._qk.dequantize())   # type: ignore[union-attr]
            out_v.index_copy_(2, cidx, self._qv.dequantize())   # type: ignore[union-attr]
        return out_k, out_v

    # ------------------------------------------------------------------ #
    # accounting
    # ------------------------------------------------------------------ #
    def memory_report(self) -> KVMemoryReport:
        r = super().memory_report()
        r.protected_fp16_bytes = storage_bytes([self._pk, self._pv])
        r.index_bytes = storage_bytes([self._p_idx])
        if self._staged is not None:
            r.other_bytes = storage_bytes(list(self._staged))
            r.notes.append("prefill staged: scores not yet delivered")
        if self._pk is not None:
            r.notes.append("protected positions: per layer, shared across KV heads and K/V; int32")
        return r
