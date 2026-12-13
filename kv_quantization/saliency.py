"""
Saliency scoring and protected-token selection (Phase 2).

Pure PyTorch, no Transformers dependency: everything here is a function of tensors,
so it can be checked against a naive full-attention reference (see tests).

What "saliency" means here
--------------------------
For a prefill of T tokens we look at the *last W queries* (the observation window)
and ask how much attention they pay to each cached key.  With post-RoPE queries
``q`` of shape ``[B, H_q, W, D]`` and keys ``[B, H_kv, T, D]``:

    A[b, h, i, j] = softmax_j( q[b,h,i] . k[b, h // G, j] * scaling   (+ mask) )
    G = H_q // H_kv          # grouped-query attention: G query heads share a KV head

The per-token score, shared across all heads and batch rows (one mask per layer,
the simplest granularity -- see the README for the trade-off), is

    attention_sum:  score[j] = sum_i  mean_h  A[h, i, j]
    attention_max:  score[j] = max_i  mean_h  A[h, i, j]
    key_l2:         score[j] = mean_{kv head} || k[j] ||_2          (no queries needed)

Cost: the window computation is O(W * T * D) per layer and never builds a T x T
matrix.  It is processed in query chunks, so transient memory is
``B * H_q * chunk * T * 4`` bytes (a few MiB), independent of W.

Causality: window query ``i`` sits at absolute position ``T - W + i`` and may only
attend to keys ``j <= T - W + i``.  When the model passes a padding mask it is used
instead (it already encodes causality and padding).

Selection
---------
``select_protected`` takes the top-n scores among the *eligible* tokens only.  Ties
break toward the earlier token (stable sort), so selection is a deterministic
function of the scores.  ``random`` ignores scores and draws a seeded permutation:
it is the budget-matched control, not a method.

Query-blindness is a property of *what was prefilled*, not of this module: scoring
uses whatever queries are in the prefill.  Prefill the document alone and the
selection cannot depend on the question; prefill document+question and the window
overlaps the question tokens, which is query-aware and must be labelled as such.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from kv_quantization.config import ATTENTION_METHODS, SALIENCY_METHODS

__all__ = [
    "window_attention_probs",
    "compute_scores",
    "protected_count",
    "select_protected",
    "snaphedge_scores",
    "select_protected_per_head",
]


# --------------------------------------------------------------------------- #
# window attention
# --------------------------------------------------------------------------- #
def _window_probs(
    q: Tensor, key_f32: Tensor, scaling: float, abs_pos: Tensor, mask: Tensor | None
) -> Tensor:
    """
    Attention probabilities for ``w`` queries.

    q        [B, H_q, w, D]      post-RoPE queries
    key_f32  [B, H_kv, T, D]     float32 keys
    abs_pos  [w]                 absolute positions of these queries (for causality)
    mask     [B, 1, w, T] or None  bool (True = may attend) or additive float

    returns  [B, H_kv, G, w, T]  float32, rows sum to 1
    """
    b, hq, w, d = q.shape
    hkv, t = key_f32.shape[1], key_f32.shape[2]
    if hq % hkv != 0:
        raise ValueError(f"query heads ({hq}) must be a multiple of KV heads ({hkv})")
    g = hq // hkv

    # head h = kv * G + g  <->  HF's repeat_kv (repeat_interleave along heads)
    qg = q.reshape(b, hkv, g, w, d).float()
    logits = torch.matmul(qg, key_f32.unsqueeze(2).transpose(-1, -2)) * scaling  # [B,Hkv,G,w,T]

    if mask is None:
        allowed = torch.arange(t, device=q.device)[None, :] <= abs_pos[:, None]     # [w, T]
        logits = logits.masked_fill(~allowed, float("-inf"))
    elif mask.dtype == torch.bool:
        logits = logits.masked_fill(~mask.unsqueeze(2), float("-inf"))              # [B,1,1,w,T]
    else:
        logits = logits + mask.unsqueeze(2).float()
    return torch.softmax(logits, dim=-1)


def window_attention_probs(
    q_window: Tensor, key: Tensor, scaling: float, mask_window: Tensor | None = None
) -> Tensor:
    """
    Full window attention ``[B, H_kv, G, W, T]`` for the trailing ``W`` queries.

    Materialises the whole thing; intended for tests and small windows.  Use
    ``compute_scores`` (chunked) in the cache path.
    """
    w, t = q_window.shape[2], key.shape[2]
    abs_pos = torch.arange(t - w, t, device=q_window.device)
    return _window_probs(q_window, key.float(), scaling, abs_pos, mask_window)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def compute_scores(
    method: str,
    key: Tensor,
    q_window: Tensor | None = None,
    scaling: float | None = None,
    mask_window: Tensor | None = None,
    query_chunk: int = 16,
) -> Tensor:
    """
    Per-token saliency ``[T]`` (float32), shared across heads and batch rows.

    ``key`` is the layer's full prefill keys ``[B, H_kv, T, D]``.  ``q_window`` is
    the trailing window of post-RoPE queries ``[B, H_q, W, D]``; required for the
    attention methods, ignored by ``key_l2``.
    """
    if method not in SALIENCY_METHODS or method == "random":
        raise ValueError(f"compute_scores handles {[m for m in SALIENCY_METHODS if m != 'random']}, got {method!r}")

    if method == "key_l2":
        return key.float().norm(dim=-1).mean(dim=(0, 1))

    if q_window is None or scaling is None:
        raise ValueError(f"{method} needs q_window and scaling")
    b, _, w, _ = q_window.shape
    t = key.shape[2]
    if w > t:
        raise ValueError(f"window ({w}) longer than the sequence ({t})")

    key_f32 = key.float()
    acc = torch.zeros(b, t, dtype=torch.float32, device=key.device)
    for s in range(0, w, query_chunk):
        e = min(s + query_chunk, w)
        abs_pos = torch.arange(t - w + s, t - w + e, device=key.device)
        m = None if mask_window is None else mask_window[:, :, s:e, :]
        # [B, Hkv, G, c, T] -> mean over heads -> [B, c, T]
        p = _window_probs(q_window[:, :, s:e], key_f32, scaling, abs_pos, m).mean(dim=(1, 2))
        if method == "attention_sum":
            acc += p.sum(dim=1)
        else:  # attention_max
            acc = torch.maximum(acc, p.amax(dim=1))
    return acc.mean(dim=0)


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def protected_count(eligible_len: int, fraction: float, align: int = 1) -> int:
    """
    How many tokens to protect out of ``eligible_len``.

    ``round(fraction * eligible_len)``, then, when per-channel Keys need the
    compressed stream to be a whole number of groups, rounded to the nearest
    multiple of ``align`` (= group_size).  Never silently zero: a positive fraction
    protects at least ``align`` tokens.  Capped at ``eligible_len``.

    The achieved fraction therefore deviates from the request by at most
    ``align / 2`` tokens (plus the minimum-one-group rule at tiny contexts); the
    cache reports the achieved number, and the random control uses the same count.
    """
    if fraction <= 0.0 or eligible_len <= 0:
        return 0
    n = math.floor(fraction * eligible_len + 0.5)
    if align > 1:
        n = align * math.floor(n / align + 0.5)
    n = max(n, align)
    return min(n, eligible_len)


def select_protected(
    scores: Tensor | None,
    eligible_len: int,
    n_protect: int,
    method: str,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
    pin: int = 0,
    exclude: int = 0,
) -> Tensor:
    """
    Indices (int64, ascending) of the ``n_protect`` tokens to keep in FP16, chosen
    among positions ``[0, eligible_len)``.

    * attention / key_l2 methods: top ``n_protect`` by score, ties -> earlier token.
    * ``random``: a seeded permutation prefix (``generator`` is required).

    Sink controls (mutually exclusive; both leave the protected COUNT unchanged):

    * ``pin=k``      the first ``k`` tokens are always protected and count inside
                     ``n_protect``; the method fills the remaining slots from tokens ``>= k``.
    * ``exclude=k``  the first ``k`` tokens can never be chosen; the method fills all
                     ``n_protect`` slots from tokens ``>= k``.

    ``k`` is clamped to ``n_protect`` for ``pin``.  With the defaults (0) behaviour is
    identical to before.
    """
    if not 0 <= n_protect <= eligible_len:
        raise ValueError(f"n_protect={n_protect} outside [0, {eligible_len}]")
    if pin < 0 or exclude < 0:
        raise ValueError("pin and exclude must be >= 0")
    if pin and exclude:
        raise ValueError("pin and exclude are mutually exclusive")
    dev = device if device is not None else (scores.device if scores is not None else torch.device("cpu"))
    if n_protect == 0:
        return torch.empty(0, dtype=torch.long, device=dev)

    n_pin = min(pin, n_protect, eligible_len)
    lo = n_pin if pin else min(exclude, eligible_len)       # first position the method may choose
    cand_len = eligible_len - lo
    n_pick = n_protect - n_pin
    if n_pick > cand_len:
        raise ValueError(
            f"cannot choose {n_pick} tokens from {cand_len} candidates "
            f"(eligible_len={eligible_len}, pin={pin}, exclude={exclude})"
        )

    pinned = torch.arange(n_pin, dtype=torch.long, device=dev)
    if n_pick == 0:
        return pinned

    if method == "random":
        if generator is None:
            raise ValueError("method='random' needs a seeded torch.Generator")
        picked = torch.randperm(cand_len, generator=generator)[:n_pick].to(dev) + lo
    else:
        if method not in ATTENTION_METHODS and method != "key_l2":
            raise ValueError(f"unknown saliency method {method!r}")
        if scores is None:
            raise ValueError(f"method {method!r} needs scores")
        if scores.shape[-1] < eligible_len:
            raise ValueError(f"scores length {scores.shape[-1]} < eligible_len {eligible_len}")
        s = scores[lo:eligible_len].float()
        if torch.isnan(s).any():
            raise ValueError("NaN in saliency scores")
        # stable descending sort: equal scores keep ascending index order
        picked = torch.argsort(s, descending=True, stable=True)[:n_pick] + lo
    return torch.sort(torch.cat([pinned, picked])).values


# --------------------------------------------------------------------------- #
# SnapHedge / SnapKV scoring: per-KV-head attention sums
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def snaphedge_scores(
    query: Tensor,
    key: Tensor,
    scaling: float,
    window: int = 32,
    need_total: bool = True,
    query_chunk: int = 64,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """
    The two attention sums SnapHedge-NH-global (and SnapKV) select tokens from, **per KV head**.

        query  [1, H_q, T, D]    post-RoPE queries of the whole prefill
        key    [1, H_kv, T, D]   post-RoPE keys of the whole prefill

        window_scores[h, j] = attention paid to token j by the LAST ``window`` queries,
                              summed over those queries and over the ``G = H_q / H_kv``
                              query heads that share KV head h
        total_scores[h, j]  = the same sum over ALL T queries (H2O's accumulated attention)

    ``total_scores`` is None when ``need_total`` is False (SnapKV does not use it).

    Never builds a T x T matrix: the all-queries sum is accumulated over ``query_chunk``-row
    blocks, so transient memory is ``H_q * query_chunk * T * 4`` bytes.  Compute is still
    O(T^2 * D) per layer -- the same order as the attention itself -- which is the price of the
    history score (SnapHedge's write-up reports roughly 2x slower prefill).

    Only batch size 1 without a padding mask is supported: eviction keeps a different token set
    per sequence, so a batch would need one set per row.
    """
    b, hq, t, d = query.shape
    if b != 1:
        raise ValueError(f"snaphedge_scores supports batch size 1 only (got {b})")
    hkv = key.shape[1]
    w = min(window, t)
    kf = key.float()

    pos_w = torch.arange(t - w, t, device=query.device)
    m_w = None if mask is None else mask[:, :, t - w : t, :t]
    win = _window_probs(query[:, :, t - w :], kf, scaling, pos_w, m_w).sum(dim=(2, 3))[0]    # [H_kv, T]
    if not need_total:
        return win, None

    total = torch.zeros(hkv, t, dtype=torch.float32, device=query.device)
    for s0 in range(0, t, query_chunk):
        e0 = min(s0 + query_chunk, t)
        m = None if mask is None else mask[:, :, s0:e0, :t]
        pos = torch.arange(s0, e0, device=query.device)
        total += _window_probs(query[:, :, s0:e0], kf, scaling, pos, m).sum(dim=(2, 3))[0]
    return win, total


def select_protected_per_head(
    scores: Tensor | None,
    positions: Tensor,
    n_protect: int,
    method: str,
    generator: torch.Generator | None = None,
    pin: int = 0,
    exclude: int = 0,
) -> Tensor:
    """
    Per-head version of :func:`select_protected`, for caches where each KV head keeps a
    different token set (token eviction).

        scores     [H, E]  one score per surviving token and head (ignored for ``random``)
        positions  [H, E]  the ORIGINAL position of each survivor (used by the sink controls)

    Returns ``[H, n_protect]`` int64 indices INTO the E survivors, ascending per head, with the
    same count for every head (the cache stores one dense tensor).  ``pin=k`` always protects
    survivors whose original position is ``< k`` (inside the budget); ``exclude=k`` never does.
    Ties break toward the earlier survivor.
    """
    h, e = positions.shape
    if not 0 <= n_protect <= e:
        raise ValueError(f"n_protect={n_protect} outside [0, {e}]")
    if pin and exclude:
        raise ValueError("pin and exclude are mutually exclusive")
    dev = positions.device
    if n_protect == 0:
        return torch.empty(h, 0, dtype=torch.long, device=dev)

    if method == "random":
        if generator is None:
            raise ValueError("method='random' needs a seeded torch.Generator")
        s = torch.rand(h, e, generator=generator).to(dev)
    else:
        if method not in ATTENTION_METHODS and method != "key_l2":
            raise ValueError(f"unknown saliency method {method!r}")
        if scores is None:
            raise ValueError(f"method {method!r} needs scores")
        if scores.shape != (h, e):
            raise ValueError(f"scores shape {tuple(scores.shape)} != positions shape {(h, e)}")
        s = scores.float().clone()
        if torch.isnan(s).any():
            raise ValueError("NaN in saliency scores")

    if pin:
        s = s.masked_fill(positions < pin, float("inf"))
    if exclude:
        eligible = (positions >= exclude).sum(dim=1)
        if int(eligible.min()) < n_protect:
            raise ValueError(f"cannot protect {n_protect} survivors excluding positions < {exclude}: "
                             f"a head has only {int(eligible.min())} eligible")
        s = s.masked_fill(positions < exclude, float("-inf"))
    idx = torch.argsort(s, dim=1, descending=True, stable=True)[:, :n_protect]
    return torch.sort(idx, dim=1).values
