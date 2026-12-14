"""
Attention hook and document-prefill driver for attention-based saliency.

The problem this solves: saliency needs the *queries* of the last few prefill tokens,
but a cache only ever sees keys and values.  In Transformers v5 every attention layer
calls ``attention_interface(module, query, key, value, mask, scaling=..., ...)`` with
the post-RoPE query and the cache's returned (full) key right after ``cache.update``.
We wrap the ``sdpa`` entry of that interface for the duration of one prefill, and for
each layer that is waiting for scores we:

    1. slice the trailing ``W`` queries,
    2. compute window attention against all keys (``saliency.compute_scores``:
       O(W*T*D), chunked, never T x T),
    3. hand the per-token scores to that layer's cache (``receive_scores``), which
       immediately splits its staged K/V into protected / compressed / residual,
    4. call the original attention so the model's output is unchanged.

Step 4 is why prefill stays exact; step 3 is why only one layer's FP16 K/V is staged
at a time.  Only the ``sdpa`` implementation is supported (the default); eager and
flash variants raise instead of silently scoring nothing.

Query-blind vs query-aware is decided by *what you prefill here*:

    prefill_document(model, cache, doc_ids)        # document only -> query-blind
    model.generate(full_ids, cache=cache, ...)     # question + answer arrive afterwards

If you prefill document+question in one call the window overlaps the question
tokens: that is a query-aware experiment and must be reported separately.
Nothing in this module sees the needle location or the answer.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import Tensor

from transformers.modeling_utils import AttentionInterface

from kv_quantization.config import ATTENTION_EVICTIONS, ATTENTION_METHODS
from kv_quantization.saliency import compute_scores, snaphedge_scores

__all__ = ["PrefillStats", "SaliencyRecorder", "saliency_scoring", "prefill_document"]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class PrefillStats:
    """Timings of one document prefill (seconds).  ``score_seconds`` is the saliency cost."""

    prefill_seconds: float = 0.0     # whole forward, including scoring and compression
    score_seconds: float = 0.0       # time inside the scoring hook (window attention + selection split)
    layers_scored: int = 0
    window: int = 0
    mode: str = "query_blind"        # 'query_blind' when the prefilled ids are the document only
    notes: list[str] = field(default_factory=list)


class SaliencyRecorder:
    """Computes window scores for staged layers and delivers them to the cache."""

    def __init__(self, cache, method: str, window: int) -> None:
        self.cache = cache
        self.method = method          # used by Phase 2 layers; eviction layers carry their own settings
        self.window = window
        self.model = None             # set by saliency_scoring(); needed for the RoPE tables
        self.score_seconds = 0.0
        self.layers_scored: list[int] = []
        self._rope: tuple[int, Tensor, Tensor] | None = None

    def _rope_tables(self, key: Tensor) -> tuple[Tensor, Tensor]:
        """The model's own RoPE cos/sin for positions 0..T-1, expanded to [H_kv, T, D] (used to undo RoPE)."""
        t, h = int(key.shape[2]), int(key.shape[1])
        if self._rope is None or self._rope[0] != t:
            inner = getattr(self.model, "model", self.model)
            rot = getattr(inner, "rotary_emb", None)
            if rot is None:
                raise RuntimeError("cannot find the model's rotary_emb: SnapHedge's novelty part needs it to undo RoPE")
            cos, sin = rot(key, torch.arange(t, device=key.device).unsqueeze(0))
            self._rope = (t, cos[0], sin[0])
        return self._rope[1].unsqueeze(0).expand(h, -1, -1), self._rope[2].unsqueeze(0).expand(h, -1, -1)

    def _observe_snaphedge(self, engine, query: Tensor, key: Tensor, mask: Tensor | None, scaling: float) -> None:
        win, tot = snaphedge_scores(
            query, key, scaling, window=engine.config.evict_window, need_total=engine.needs_total_scores, mask=mask,
        )
        cos = sin = None
        if engine.needs_rope:
            cos, sin = self._rope_tables(key)
        engine.receive_snaphedge(win, tot, cos, sin)

    def observe(self, layer_idx: int, query: Tensor, key: Tensor, mask: Tensor | None, scaling: float) -> None:
        engine = self.cache.layers[layer_idx].engine
        if not getattr(engine, "is_staged", False):
            return  # this layer is not waiting for scores (e.g. a decode step): do nothing, cost nothing
        _sync(query.device)
        t0 = time.perf_counter()

        if getattr(engine, "scoring", "window") == "snaphedge":
            self._observe_snaphedge(engine, query, key, mask, scaling)
        else:
            if self.method not in ATTENTION_METHODS:
                raise ValueError(f"window scoring is for {ATTENTION_METHODS}, got {self.method!r}")
            w = min(self.window, int(query.shape[2]))
            q_win = query[:, :, -w:, :]
            mask_win = None if mask is None else mask[:, :, -w:, : key.shape[2]]
            scores = compute_scores(self.method, key, q_win, scaling, mask_win)
            engine.receive_scores(scores)

        _sync(query.device)
        self.score_seconds += time.perf_counter() - t0
        self.layers_scored.append(layer_idx)


@contextmanager
def saliency_scoring(model, recorder: SaliencyRecorder):
    """Temporarily wrap the ``sdpa`` attention function so the recorder sees every layer."""
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "sdpa":
        raise ValueError(
            f"attention-based saliency supports attn_implementation='sdpa' only (model uses {impl!r}). "
            "Load the model with attn_implementation='sdpa', or use saliency_method='key_l2'/'random'."
        )
    original = AttentionInterface._global_mapping["sdpa"]
    recorder.model = model

    def wrapper(module, query, key, value, attention_mask, *args, **kwargs):
        scaling = kwargs.get("scaling")
        if scaling is None:
            scaling = query.shape[-1] ** -0.5
        recorder.observe(module.layer_idx, query, key, attention_mask, scaling)
        return original(module, query, key, value, attention_mask, *args, **kwargs)

    AttentionInterface._global_mapping["sdpa"] = wrapper
    try:
        yield recorder
    finally:
        AttentionInterface._global_mapping["sdpa"] = original


@torch.inference_mode()
def prefill_document(
    model,
    cache,
    doc_ids: Tensor,
    attention_mask: Tensor | None = None,
    includes_question: bool = False,
) -> PrefillStats:
    """
    Prefill ``doc_ids`` into ``cache`` (a ``QuantizedHFCache``), scoring saliency from
    the document's own trailing queries.  Logits are computed only for the last
    position (``logits_to_keep=1``): at 32K tokens x a ~150K vocabulary, full logits
    would be ~20 GB of fp32.

    After this returns, call ``model.generate(full_ids, cache=cache, ...)`` where
    ``full_ids`` = ``doc_ids`` followed by the question.

    ``includes_question`` is a *declaration by the caller*, recorded in the returned
    stats as ``mode``: pass True only if ``doc_ids`` already contains the retrieval
    question, which makes the scoring window query-aware.  This function cannot tell.
    """
    qc = cache.quant_config
    device = doc_ids.device
    stats = PrefillStats(window=qc.score_window, mode="query_aware" if includes_question else "query_blind")
    needs_hook = qc.eviction in ATTENTION_EVICTIONS or (
        qc.protected_fraction > 0 and qc.saliency_method in ATTENTION_METHODS)

    kwargs = dict(input_ids=doc_ids, cache=cache, use_cache=True, logits_to_keep=1)
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask

    _sync(device)
    t0 = time.perf_counter()
    if needs_hook:
        rec = SaliencyRecorder(cache, qc.saliency_method, qc.score_window)
        with saliency_scoring(model, rec):
            model(**kwargs)
        stats.score_seconds = rec.score_seconds
        stats.layers_scored = len(rec.layers_scored)
        waiting = [i for i, l in enumerate(cache.layers) if getattr(l.engine, "is_staged", False)]
        if waiting:
            raise RuntimeError(f"layers {waiting} never received saliency scores from the attention hook")
    else:
        model(**kwargs)
    _sync(device)
    stats.prefill_seconds = time.perf_counter() - t0
    return stats
