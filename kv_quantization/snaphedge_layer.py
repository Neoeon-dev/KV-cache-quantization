"""
SnapHedge / SnapKV token eviction in front of our mixed-precision storage: the hybrid layer.

What it does, per layer, once after the prompt has been read
------------------------------------------------------------
1. ``snaphedge_nh_global_keep`` (the team's selection function, vendored unchanged) chooses ``B`` tokens
   to KEEP **per KV head**: the last ``evict_window`` tokens plus a question part, a novelty part and a
   history part.  Every other token is deleted.  Different heads keep different tokens.
2. The survivors are stored with the storage we built in Phases 1-2:

       window (last w tokens)      FP16, in the residual                      (exactly the SnapKV window)
       protected survivors  n_p    FP16, chosen per head by saliency          (optional, Phase 2 idea)
       packed survivors     n_c    INT4/INT2 stream, per-channel Keys / per-token Values   (KIVI-style)

   or, with 16 bits, every survivor stays FP16 (eviction only, no quantization).

Why per-head sets fit our storage
---------------------------------
Quantization never mixes heads: Key groups run along the token axis *within one head*, so each head's
``n_c`` survivors form their own stream and ``[B, H, n_c, D]`` is a perfectly ordinary tensor.  The
token at stream slot j of head h simply came from a different original position than slot j of head h'.

Why no position bytes are stored
--------------------------------
Keys are cached AFTER RoPE, so each carries its own position phase, and attention is a softmax over a
set of keys: it does not care what order they are stored in.  The only thing a position is needed for
is the mask and the RoPE phase of NEW tokens, and both come from counters:

    logical length  L      tokens processed so far     -> RoPE position and ``cache_position`` of the next token
    physical length P      tokens actually stored      -> how many keys attention sees
    kv_offset = L - P      tells the mask where stored slots sit: every stored token precedes every new
                           token, so all stored slots must be visible and the new chunk must stay causal.

(The mask arithmetic is verified against an independent oracle in test_snaphedge_hf.py.)

Budget alignment (stated, measured)
-----------------------------------
Per-channel Keys need the packed stream to be a whole number of groups, so the survivor count is rounded:
``n_c`` to a multiple of ``group_size`` and ``n_p`` as in Phase 2.  The kept count therefore differs from the
requested ``keep_budget`` by at most half a group; ``plan_eviction`` is the single place that decides it and
the achieved count is reported (``kept_tokens``).  FP16 survivors need no rounding.

Limits: batch size 1; the prompt must be prefilled in ONE forward pass (the scores need every query and
every key together); the selection is fixed at prefill.  If the budget is not smaller than the prompt there
is nothing to evict and the layer behaves like the Phase 2 layer.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from kv_quantization.config import ATTENTION_EVICTIONS, KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVLayer, _cat
from kv_quantization.memory import KVMemoryReport
from kv_quantization.mixed_precision import MixedPrecisionLayer
from kv_quantization.saliency import protected_count, select_protected_per_head
from kv_quantization.snaphedge_nh_global import snaphedge_nh_global_keep

__all__ = ["SnapHedgeLayer", "plan_eviction"]


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


def plan_eviction(
    t: int,
    window: int,
    keep_budget: float,
    protected_fraction: float,
    align: int,
    quantized: bool,
) -> tuple[int, int] | None:
    """
    Decide how many survivors (besides the always-kept window) each head stores.

    Returns ``(b_hist, n_protected)`` -- ``b_hist`` survivors per head outside the window, of which
    ``n_protected`` are stored in FP16 -- or ``None`` when the budget is not smaller than the prompt
    (nothing to evict).

    ``keep_budget`` <= 1 is a fraction (count = round(fraction * t)), > 1 an absolute count; either way
    at least ``window + 8`` tokens are kept (the team spec's floor).  With quantized survivors the
    quantized stream is rounded to a multiple of ``align`` (the Key group size) so no group is padded.
    """
    w = min(window, t)
    target = _round_half_up(keep_budget * t) if keep_budget <= 1.0 else int(keep_budget)
    target = max(target, w + 8)
    if target >= t:
        return None
    h_target = target - w
    if not quantized:
        return h_target, 0

    n_p = protected_count(h_target, protected_fraction, align)
    rest = h_target - n_p
    if align > 1:
        rest = max(1, _round_half_up(rest / align)) * align
    b_hist = n_p + rest
    if w + b_hist >= t:
        return None
    return b_hist, n_p


class SnapHedgeLayer(MixedPrecisionLayer):
    """Eviction (SnapHedge-NH-global or SnapKV) + mixed-precision storage for one layer."""

    scoring = "snaphedge"      # tells the attention hook which scores to compute for this layer

    def __init__(self, config: KVQuantConfig, layer_idx: int = 0) -> None:
        super().__init__(config, layer_idx)
        self._evicting = False                 # True once a real eviction happened (selects the history layout)
        self.kept_positions: Tensor | None = None   # diagnostics only (config.debug_positions), CPU, NOT counted

    # ------------------------------------------------------------------ #
    # what the hook must compute for us
    # ------------------------------------------------------------------ #
    @property
    def needs_scores(self) -> bool:
        """SnapHedge / SnapKV need the attention hook; our own selectors (random, keynorm, sinkkey, ...) do not."""
        return self.config.eviction in ATTENTION_EVICTIONS

    @property
    def needs_total_scores(self) -> bool:
        """SnapHedge's history part needs attention from ALL queries; SnapKV (and share=1) does not."""
        c = self.config
        return c.eviction == "snaphedge" and c.evict_share < 1.0 and c.evict_history_share > 0.0

    @property
    def needs_rope(self) -> bool:
        """The novelty part compares keys with RoPE removed; only needed if that part has slots."""
        c = self.config
        return c.eviction == "snaphedge" and c.evict_share < 1.0

    @property
    def kept_tokens(self) -> int:
        """Tokens stored per head (window and any tokens added since included)."""
        return self.physical_len

    @property
    def evicted_fraction(self) -> float:
        return self._n_evicted / self._seq_len if self._seq_len else 0.0

    # ------------------------------------------------------------------ #
    # update
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def update(self, key_states: Tensor, value_states: Tensor) -> tuple[Tensor, Tensor]:
        if self._staged is not None:
            raise RuntimeError(
                "this layer is waiting for the SnapHedge attention scores of its prefill but update() was "
                "called again. Eviction needs the prompt prefilled in ONE forward pass inside "
                "`kv_quantization.hf_saliency.prefill_document(...)`, which delivers the scores."
            )
        if self._seq_len == 0:
            self._validate(key_states, value_states)
            if key_states.shape[0] != 1:
                raise ValueError("token eviction supports batch size 1 (each sequence keeps its own token set)")
            self._resolve_on_first_update(key_states)
            self._staged = (key_states, value_states)      # references; the model holds them alive anyway
            self._seq_len = int(key_states.shape[2])
            if not self.needs_scores:                      # our selectors need no attention: decide right now
                self.receive_snaphedge(None, None)
            return key_states, value_states                # prefill attention is exact
        return super().update(key_states, value_states)

    def receive_scores(self, scores: Tensor) -> None:       # the Phase 2 entry point does not apply here
        raise RuntimeError("SnapHedgeLayer takes receive_snaphedge(window_scores, total_scores, cos, sin)")

    # ------------------------------------------------------------------ #
    # the eviction + storage split
    # ------------------------------------------------------------------ #
    def receive_snaphedge(
        self,
        window_scores: Tensor | None,
        total_scores: Tensor | None,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
    ) -> None:
        """
        Deliver the per-KV-head attention sums (``[H, T]`` each) for the staged prefill and compress it.
        ``cos``/``sin`` are the RoPE tables ``[H, T, D]`` used to undo RoPE for the novelty part.
        """
        if self._staged is None:
            raise RuntimeError("no prefill is waiting for SnapHedge scores")
        k, v = self._staged
        self._staged = None
        cfg = self.config
        _, h, t, d = k.shape
        if self.needs_scores and (window_scores is None or window_scores.shape != (h, t)):
            got = None if window_scores is None else tuple(window_scores.shape)
            raise ValueError(f"window_scores must be [H={h}, T={t}], got {got}")
        if self.needs_total_scores and total_scores is None:
            raise ValueError("this configuration needs total_scores (SnapHedge history part)")

        w = min(cfg.evict_window, t)
        quant = not cfg.fp16_survivors
        assert self._group_size is not None
        align = self._group_size if (quant and cfg.key_grouping == "channel") else 1
        plan = plan_eviction(t, cfg.evict_window, cfg.keep_budget, cfg.protected_fraction, align, quant)

        if plan is None:
            self._store_without_eviction(k, v, window_scores)
            return
        b_hist, n_p = plan

        if self.needs_scores:
            keep = snaphedge_nh_global_keep(
                k[0], window_scores, total_scores if self.needs_total_scores else None, b_hist + w,
                positions=None, cos=cos, sin=sin, window=w, kernel=cfg.evict_kernel,
                share=1.0 if cfg.eviction == "snapkv" else cfg.evict_share,
                history_share=cfg.evict_history_share, lam=cfg.evict_lam,
            )
        else:
            keep = self._select_our_survivors(k, b_hist, w)
        assert keep.shape == (h, b_hist + w), (keep.shape, (h, b_hist + w))
        hist_idx = keep[:, :b_hist]                                   # [H, b_hist] ascending ORIGINAL positions
        gi = hist_idx.unsqueeze(-1).expand(-1, -1, d)
        kh, vh = k[0].gather(1, gi), v[0].gather(1, gi)               # [H, b_hist, D] survivors

        if not quant:
            self._pk, self._pv = kh.unsqueeze(0), vh.unsqueeze(0)     # all survivors FP16
        else:
            self._store_quantized(kh, vh, hist_idx, window_scores, n_p)

        self._res_k = k[:, :, t - w :].clone()                        # the observation window, FP16
        self._res_v = v[:, :, t - w :].clone()
        self._n_evicted = t - (b_hist + w)
        self._prefill_hist = b_hist
        self._evicting = True
        if cfg.debug_positions:
            self.kept_positions = keep.detach().cpu()
        assert self.quantized_len + self.residual_len == self.physical_len

    def _select_our_survivors(self, k: Tensor, b_hist: int, w: int) -> Tensor:
        """
        Our own selectors as EVICTION policies: ``[H, b_hist + w]`` ascending positions, the last ``w`` being the
        window, exactly like ``snaphedge_nh_global_keep``'s output so everything downstream is shared.

            random / randsink   seeded random survivors per head   (randsink: first ``sink_tokens`` always kept)
            keynorm / sinkkey   largest key L2 norm per head       (sinkkey:  first ``sink_tokens`` always kept)
        """
        cfg = self.config
        h, t = int(k.shape[1]), int(k.shape[2])
        p = t - w                                                   # candidates: everything before the window
        positions = torch.arange(p, device=k.device).unsqueeze(0).expand(h, -1)
        by_norm = cfg.eviction in ("keynorm", "sinkkey")
        scores = k[0, :, :p].float().norm(dim=-1) if by_norm else None
        gen = None if by_norm else torch.Generator().manual_seed(cfg.seed * 1_000_003 + self.layer_idx + 7_777_777)
        pin = cfg.sink_tokens if cfg.eviction in ("randsink", "sinkkey") else 0
        idx = select_protected_per_head(scores, positions, b_hist, "key_l2" if by_norm else "random", gen, pin=pin)
        tail = torch.arange(p, t, device=k.device).unsqueeze(0).expand(h, -1)
        return torch.cat([idx, tail], dim=1)

    def _store_quantized(self, kh: Tensor, vh: Tensor, hist_idx: Tensor, window_scores: Tensor, n_p: int) -> None:
        """Split ``[H, b_hist, D]`` survivors into a protected FP16 tier and the packed stream."""
        cfg = self.config
        h, b_hist, d = kh.shape
        if n_p:
            if cfg.saliency_method == "attention_sum":
                scores = window_scores.gather(1, hist_idx)
            elif cfg.saliency_method == "key_l2":
                scores = kh.float().norm(dim=-1)
            else:
                scores = None
            gen = None
            if cfg.saliency_method == "random":
                gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + self.layer_idx)
            pidx = select_protected_per_head(
                scores, hist_idx, n_p, cfg.saliency_method, gen,
                pin=cfg.sink_tokens if cfg.sink_policy == "pin" else 0,
                exclude=cfg.sink_tokens if cfg.sink_policy == "exclude" else 0,
            )
            pg = pidx.unsqueeze(-1).expand(-1, -1, d)
            self._pk, self._pv = kh.gather(1, pg).unsqueeze(0), vh.gather(1, pg).unsqueeze(0)
            keep_c = torch.ones(h, b_hist, dtype=torch.bool, device=kh.device)
            keep_c.scatter_(1, pidx, False)
            kc, vc = kh[keep_c].view(h, b_hist - n_p, d), vh[keep_c].view(h, b_hist - n_p, d)
        else:
            kc, vc = kh, vh
        if kc.shape[1]:
            self._qk = self._quantize_block(kc.unsqueeze(0), cfg.key_grouping, cfg.key_bits)
            self._qv = self._quantize_block(vc.unsqueeze(0), cfg.value_grouping, cfg.value_bits)

    def _store_without_eviction(self, k: Tensor, v: Tensor, window_scores: Tensor) -> None:
        """The budget is not smaller than the prompt: nothing to delete, so behave like the Phase 2 layer."""
        cfg = self.config
        t = int(k.shape[2])
        if cfg.debug_positions:                                       # nothing is deleted: every token "survives"
            self.kept_positions = torch.arange(t).expand(int(k.shape[1]), -1).clone()
        if cfg.fp16_survivors:
            self._res_k, self._res_v = k.clone(), v.clone()           # everything stays FP16
            return
        hist = t if cfg.residual_length == 0 else (t // cfg.residual_length) * cfg.residual_length
        if hist == 0:
            self._seq_len = 0
            QuantizedKVLayer.update(self, k, v)                       # short prompt: all FP16 residual
            return
        self._staged = (k, v)
        self._hist_len = hist
        scores = window_scores.mean(dim=0) if (cfg.saliency_method == "attention_sum" and window_scores is not None) else None
        self._finalize(scores)                                        # Phase 2 split, shared across heads

    # ------------------------------------------------------------------ #
    # reconstruction
    # ------------------------------------------------------------------ #
    def _history(self) -> tuple[Tensor, Tensor] | None:
        if not self._evicting:
            return super()._history()                                 # Phase 2 layout (position merge)
        parts_k = [t for t in (self._pk,) if t is not None]
        parts_v = [t for t in (self._pv,) if t is not None]
        if self._qk is not None:
            parts_k.append(self._qk.dequantize())
            parts_v.append(self._qv.dequantize())                     # type: ignore[union-attr]
        if not parts_k:
            return None
        # Order is irrelevant for attention: keys already carry their RoPE phase.
        return (_cat(parts_k), _cat(parts_v))

    # ------------------------------------------------------------------ #
    # accounting
    # ------------------------------------------------------------------ #
    def memory_report(self) -> KVMemoryReport:
        r = super().memory_report()
        if self._evicting:
            r.notes.append(
                f"eviction: {self._n_evicted} of {self._seq_len} tokens deleted per head; "
                "no position metadata stored (RoPE is baked into the keys)"
            )
            if self.config.fp16_survivors:
                r.notes.append("survivors stored in FP16 (reported under protected_fp16_bytes)")
        return r
