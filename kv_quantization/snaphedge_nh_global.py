"""
snaphedge_nh_global.py - SnapHedge-NH-global: which KV-cache tokens to keep after reading a long prompt.

No quantization here (no KIVI): kept tokens stay in their original precision.
Two ways to use it:
  1. Standalone (any PyTorch code):  keep = snaphedge_nh_global_keep(keys, window_scores, total_scores, budget, ...)
     then keep only those token slots in that layer's K and V.
  2. With our kvbench kit (if installed): method string "snaphedge_nh_global:budget=0.1"
     (registered at the bottom of this file; import this file once after kvbench).

Budget split (default share=0.75, history_share=0.5), after always keeping the last `window` tokens:
  75%   question part : tokens the last `window` prompt tokens (the question) attend to most      (SnapKV)
  12.5% novelty part  : tokens whose keys are least like the average key of the whole prompt    (global anchor)
  12.5% history part  : tokens the rest of the prompt kept attending to, + half of each neighbour's score
                        (accumulated attention, minus the question's own share)                  (neighbour H2O)
Each part only picks tokens the earlier parts did not already pick.
"""
import torch
import torch.nn.functional as F


def _maxpool(x, k):
    """Smooth a [H, T] score so neighbours of a high-scoring token also score high."""
    if k <= 1:
        return x
    k = k if k % 2 == 1 else k + 1
    return F.max_pool1d(x.unsqueeze(1), k, stride=1, padding=k // 2).squeeze(1)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def undo_rope(keys, cos, sin):
    """Remove rotary position encoding from keys (keys stored after RoPE). cos, sin: [H, T, D]."""
    return keys * cos - _rotate_half(keys) * sin


def neighbour_rank(scores, positions, lam=0.5):
    """score_i + lam * (score_{i-1} + score_{i+1}); a neighbour only counts if its position is really adjacent."""
    rank = scores.float().clone()
    adjacent = (positions[:, 1:].long() - positions[:, :-1].long()) == 1
    rank[:, 1:] += lam * scores[:, :-1] * adjacent
    rank[:, :-1] += lam * scores[:, 1:] * adjacent
    return rank


@torch.no_grad()
def snaphedge_nh_global_keep(keys, window_scores, total_scores, budget, positions=None, cos=None, sin=None,
                             window=32, kernel=7, share=0.75, history_share=0.5, lam=0.5):
    """
    Which tokens to keep, for ONE layer.

    keys          [H, T, D]  the layer's keys for the whole prompt (H = number of KV heads)
    window_scores [H, T]     attention each token gets from the LAST `window` prompt tokens, summed over those
                             queries and over the query heads that share the KV head
    total_scores  [H, T]     attention each token gets from ALL prompt tokens (same sums), i.e. H2O's score.
                             None -> no history part (it falls back to plain SnapHedge-global)
    budget        float in (0, 1] = share of prompt tokens to keep, or int = number of tokens (at least window+8)
    positions     [H, T]     original positions (default 0..T-1), used for the neighbour check
    cos, sin      [H, T, D]  RoPE tables for those positions. Give them if keys are stored WITH RoPE, so RoPE is
                             undone before comparing keys (we always did this). None = use keys as they are.
    returns       [H, B]     sorted indices of the tokens to keep (same count B for every head)
    """
    H, T, D = keys.shape
    dev = keys.device
    B = int(round(float(budget) * T)) if float(budget) <= 1 else int(budget)
    B = max(B, window + 8)
    if T <= B:
        return torch.arange(T, device=dev).unsqueeze(0).expand(H, -1).contiguous()
    if positions is None:
        positions = torch.arange(T, device=dev).unsqueeze(0).expand(H, -1)

    w = min(window, T)
    P = T - w                                   # tokens before the question window
    n = B - w                                   # slots to fill
    n_q = int(round(n * share))
    n_hist = int(round((n - n_q) * history_share)) if total_scores is not None else 0
    n_nov = n - n_q - n_hist

    ws = window_scores.float()
    q_score = _maxpool(ws[:, :P], kernel)                                   # 1) question part

    k = keys[:, :P].float()
    if cos is not None and sin is not None:
        k = undo_rope(k, cos[:, :P].float(), sin[:, :P].float())
    kn = F.normalize(k, dim=-1)
    anchor = kn.mean(1, keepdim=True).expand_as(kn)                        # average key of the whole prompt
    nov = _maxpool(1 - F.cosine_similarity(kn, anchor, dim=-1), kernel)    # 2) novelty part

    hist = None
    if n_hist > 0:
        history = (total_scores.float() - ws).clamp_min(0)[:, :P]          # attention from everything except the question
        hist = neighbour_rank(history, positions[:, :P], lam)              # 3) history part

    keep = torch.zeros(H, P, dtype=torch.bool, device=dev)

    def take(score, count):
        if count > 0:
            idx = score.masked_fill(keep, float("-inf")).topk(count, dim=-1).indices
            keep.scatter_(1, idx, True)

    take(q_score, n_q)
    take(nov, n_nov)
    if hist is not None:
        take(hist, n_hist)
    idx = keep.nonzero()[:, 1].view(H, n)
    tail = torch.arange(P, T, device=dev).unsqueeze(0).expand(H, -1)   # the question window is always kept
    return torch.cat([idx, tail], 1).contiguous()


# ---------------------------------------------------------------- optional: plug into our kvbench kit
try:
    from kvbench.policies import register, SnapKV

    @register("snaphedge_nh_global")
    class SnapHedgeNHGlobal(SnapKV):
        """kvbench method: "snaphedge_nh_global:budget=0.1" (add "+kivi:bits=4" only if you want 4-bit storage)."""
        needs_scores = True          # engine adds up attention per token while reading (no deleting)

        def __init__(self, budget=0.1, window=32, kernel=7, share=0.75, history_share=0.5, lam=0.5, **kw):
            self.share, self.history_share, self.lam = float(share), float(history_share), float(lam)
            super().__init__(budget, window=window, kernel=kernel, **kw)

        @torch.no_grad()
        def on_prefill_end(self, l, cache, ctx, win):
            T, B = cache.dense_len, self.layer_target(l)
            if T <= B:
                return
            H, D = cache.k.shape[0], cache.k.shape[-1]
            cos, sin = ctx.rope(cache.pos.reshape(-1))
            keep = snaphedge_nh_global_keep(
                cache.k, win["scores"][:, -T:], cache.score, B, positions=cache.pos,
                cos=cos.view(H, T, D), sin=sin.view(H, T, D), window=self.window, kernel=self.kernel,
                share=self.share, history_share=self.history_share, lam=self.lam)
            cache.keep(keep)
except ImportError:      # kvbench not installed: the standalone function above still works
    pass
