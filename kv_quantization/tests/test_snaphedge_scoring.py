"""
Layers 1 and 2 of the SnapHedge hybrid:

  1. the selection function (``snaphedge_nh_global_keep``, vendored UNCHANGED from the team's file):
     we test its contract on our tensors, not its internals;
  2. the per-KV-head attention sums it consumes (``snaphedge_scores``), checked against a naive full
     T x T reference, plus the per-head protected-tier selection used by the hybrid cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kv_quantization.saliency import select_protected_per_head, snaphedge_scores
from kv_quantization.snaphedge_nh_global import (
    neighbour_rank, snaphedge_nh_global_keep, undo_rope,
)

ROOT = Path(__file__).resolve().parents[2]


def _g(seed=0):
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- #
# the vendored selection function
# --------------------------------------------------------------------------- #
def test_vendored_copy_is_byte_identical_to_the_teams_file() -> None:
    original = ROOT / "snaphedge_nh_global.py"
    if not original.exists():
        pytest.skip("the team's original file is not next to this checkout (e.g. extracted bundle)")
    vendored = ROOT / "kv_quantization" / "snaphedge_nh_global.py"
    assert vendored.read_bytes() == original.read_bytes(), (
        "kv_quantization/snaphedge_nh_global.py must stay an unmodified copy of snaphedge_nh_global.py")


H, T, D, W = 3, 400, 16, 32


def _inputs(seed=0, t=T, h=H):
    g = _g(seed)
    keys = torch.randn(h, t, D, generator=g)
    win = torch.rand(h, t, generator=g)
    total = torch.rand(h, t, generator=g) * 5 + win
    return keys, win, total


def test_selection_contract_shape_order_uniqueness_and_window_tail() -> None:
    keys, win, total = _inputs(1)
    keep = snaphedge_nh_global_keep(keys, win, total, budget=100, window=W)
    assert keep.shape == (H, 100) and keep.dtype == torch.long
    for row in keep:
        assert row.tolist() == sorted(set(row.tolist())), "ascending and duplicate-free"
        assert row[-W:].tolist() == list(range(T - W, T)), "the observation window is always kept"
    assert 0 <= int(keep.min()) and int(keep.max()) < T


def test_budget_is_a_fraction_or_a_count_with_a_floor_of_window_plus_8() -> None:
    keys, win, total = _inputs(2)
    assert snaphedge_nh_global_keep(keys, win, total, budget=0.25, window=W).shape[1] == 100
    assert snaphedge_nh_global_keep(keys, win, total, budget=60, window=W).shape[1] == 60
    assert snaphedge_nh_global_keep(keys, win, total, budget=0.01, window=W).shape[1] == W + 8
    full = snaphedge_nh_global_keep(keys, win, total, budget=1.0, window=W)
    assert full.tolist() == [list(range(T))] * H, "budget >= T keeps everything"


def test_selection_is_independent_per_kv_head() -> None:
    keys, win, total = _inputs(3)
    win = torch.zeros(H, T)
    win[0, 50], win[1, 120], win[2, 300] = 1e3, 1e3, 1e3
    keep = snaphedge_nh_global_keep(keys, win, None, budget=60, window=W, kernel=1)
    sets = [set(r.tolist()) for r in keep]
    assert 50 in sets[0] and 120 in sets[1] and 300 in sets[2]
    assert 50 not in sets[1] and 120 not in sets[0], "a spike in one head must not leak into another"


def test_snapkv_special_case_equals_an_independent_maxpooled_topk() -> None:
    """share=1.0 means question part only == SnapKV.  Oracle: max-pool + top-k, computed here."""
    keys, win, total = _inputs(4)
    b = 90
    keep = snaphedge_nh_global_keep(keys, win, None, budget=b, window=W, kernel=7, share=1.0)
    p = T - W
    pooled = F.max_pool1d(win[:, :p].unsqueeze(1), 7, stride=1, padding=3).squeeze(1)
    expect = torch.sort(pooled.topk(b - W, dim=-1).indices, dim=-1).values
    assert torch.equal(keep[:, : b - W], expect)


def test_history_part_keeps_tokens_the_rest_of_the_prompt_attended_to() -> None:
    keys, _, _ = _inputs(5)
    win = torch.zeros(H, T)
    total = torch.zeros(H, T)
    hot = [20, 140, 260]
    total[:, hot] = 100.0                         # attention from the WHOLE prompt, none from the window
    with_hist = snaphedge_nh_global_keep(keys, win, total, budget=60, window=W, kernel=1, share=0.0, history_share=1.0)
    without = snaphedge_nh_global_keep(keys, win, None, budget=60, window=W, kernel=1, share=0.0, history_share=1.0)
    for h in range(H):
        assert set(hot) <= set(with_hist[h].tolist())
    assert not all(set(hot) <= set(without[h].tolist()) for h in range(H)), "None must disable the history part"


def test_novelty_part_keeps_tokens_whose_keys_differ_from_the_average() -> None:
    keys, _, _ = _inputs(6)
    keys = keys + 5.0                              # all keys share a big common direction -> a strong "average key"
    odd = [33, 210]
    keys[:, odd, :] = -5.0 * torch.ones(D)         # opposite direction: maximally unlike the average
    win = torch.zeros(H, T)
    keep = snaphedge_nh_global_keep(keys, win, None, budget=60, window=W, kernel=1, share=0.0)
    for h in range(H):
        assert set(odd) <= set(keep[h].tolist())


def test_undo_rope_inverts_rotary_embedding() -> None:
    """The write-up's undo_rope is the inverse of the HF rotation (we rely on that for novelty)."""
    t, d = 50, 16
    k = torch.randn(2, t, d, generator=_g(7))
    freqs = torch.outer(torch.arange(t).float(), 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d)))
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos().expand(2, -1, -1), emb.sin().expand(2, -1, -1)
    rot = torch.cat([-k[..., d // 2:], k[..., : d // 2]], dim=-1)
    k_rope = k * cos + rot * sin                   # transformers' apply_rotary_pos_emb
    assert torch.allclose(undo_rope(k_rope, cos, sin), k, atol=1e-5)


def test_neighbour_rank_only_counts_really_adjacent_positions() -> None:
    s = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    contiguous = neighbour_rank(s, torch.tensor([[0, 1, 2, 3]]), lam=0.5)
    gapped = neighbour_rank(s, torch.tensor([[0, 1, 5, 6]]), lam=0.5)
    assert contiguous.tolist() == [[1 + 1.0, 2 + 0.5 + 2.0, 4 + 1.0 + 4.0, 8 + 2.0]]
    assert gapped.tolist()[0][1] == 2 + 0.5 * 1.0          # 1 and 2 adjacent, but 2 and 5 are not


# --------------------------------------------------------------------------- #
# the attention sums: snaphedge_scores vs a naive full-attention reference
# --------------------------------------------------------------------------- #
HQ, HKV, TT, DD, WW = 6, 2, 50, 16, 12        # G = 3 query heads per KV head
SCALING = DD ** -0.5


def _qk(seed=0, t=TT):
    g = _g(seed)
    return torch.randn(1, HQ, t, DD, generator=g), torch.randn(1, HKV, t, DD, generator=g)


def _reference(q, k, scaling):
    """[H_kv, T] window sums and total sums, from the explicit [1, H_q, T, T] attention matrix."""
    g = q.shape[1] // k.shape[1]
    t = q.shape[2]
    logits = (q @ k.repeat_interleave(g, dim=1).transpose(-1, -2)) * scaling
    logits = logits.masked_fill(~torch.tril(torch.ones(t, t, dtype=torch.bool)), float("-inf"))
    a = torch.softmax(logits, dim=-1)[0]                                  # [H_q, T, T]
    a = a.reshape(k.shape[1], g, t, t)                                    # head = kv * G + g
    return a[:, :, -WW:, :].sum(dim=(1, 2)), a.sum(dim=(1, 2))


def test_scores_match_the_naive_full_attention_reference() -> None:
    q, k = _qk(1)
    ref_win, ref_tot = _reference(q, k, SCALING)
    win, tot = snaphedge_scores(q, k, SCALING, window=WW)
    assert win.shape == tot.shape == (HKV, TT)
    assert torch.allclose(win, ref_win, atol=1e-5, rtol=1e-4)
    assert torch.allclose(tot, ref_tot, atol=1e-5, rtol=1e-4)


def test_each_attention_row_sums_to_one_so_the_totals_are_known_in_advance() -> None:
    """Oracle independent of the implementation: sum_j total[h, j] = T * G and sum_j window[h, j] = W * G."""
    q, k = _qk(2)
    win, tot = snaphedge_scores(q, k, SCALING, window=WW)
    g = HQ // HKV
    assert torch.allclose(tot.sum(dim=1), torch.full((HKV,), float(TT * g)), atol=1e-3)
    assert torch.allclose(win.sum(dim=1), torch.full((HKV,), float(WW * g)), atol=1e-4)


def test_gqa_head_grouping_is_interleaved_not_tiled() -> None:
    q, k = _qk(3)
    win, tot = snaphedge_scores(q, k, SCALING, window=WW)
    tiled = k.repeat(1, HQ // HKV, 1, 1)                                   # WRONG: head h -> KV head h % H_kv
    logits = (q @ tiled.transpose(-1, -2)) * SCALING
    logits = logits.masked_fill(~torch.tril(torch.ones(TT, TT, dtype=torch.bool)), float("-inf"))
    wrong = torch.softmax(logits, dim=-1)[0].reshape(HQ // HKV, HKV, TT, TT).sum(dim=(0, 2))
    assert not torch.allclose(tot, wrong, atol=1e-2), "the test must be able to tell the mappings apart"
    assert torch.allclose(tot, _reference(q, k, SCALING)[1], atol=1e-4)


@pytest.mark.parametrize("chunk", [1, 7, 16, 50, 500])
def test_chunking_does_not_change_the_scores(chunk) -> None:
    q, k = _qk(4)
    w0, t0 = snaphedge_scores(q, k, SCALING, window=WW, query_chunk=TT)
    w1, t1 = snaphedge_scores(q, k, SCALING, window=WW, query_chunk=chunk)
    assert torch.allclose(w0, w1, atol=1e-6) and torch.allclose(t0, t1, atol=1e-4)


def test_snapkv_mode_skips_the_total_and_gives_the_same_window_scores() -> None:
    q, k = _qk(5)
    w_full, _ = snaphedge_scores(q, k, SCALING, window=WW, need_total=True)
    w_only, tot = snaphedge_scores(q, k, SCALING, window=WW, need_total=False)
    assert tot is None and torch.equal(w_full, w_only)


def test_window_longer_than_the_sequence_is_clamped_and_a_causal_mask_is_a_no_op() -> None:
    q, k = _qk(6, t=10)
    win, tot = snaphedge_scores(q, k, SCALING, window=64)
    assert torch.allclose(win, tot, atol=1e-5), "window covers every query"
    causal = torch.tril(torch.ones(10, 10, dtype=torch.bool))[None, None]
    w2, t2 = snaphedge_scores(q, k, SCALING, window=64, mask=causal)
    assert torch.allclose(win, w2, atol=1e-6) and torch.allclose(tot, t2, atol=1e-5)


def test_batches_are_rejected() -> None:
    q, k = torch.randn(2, HQ, 10, DD), torch.randn(2, HKV, 10, DD)
    with pytest.raises(ValueError, match="batch size 1"):
        snaphedge_scores(q, k, SCALING)


def test_planted_attention_sink_dominates_the_total_score() -> None:
    q, k = _qk(7)
    u = torch.zeros(DD)
    u[2] = 1.0
    q = q + 3.0 * u
    k[:, :, 0, :] = 4.0 * u                       # token 0 is what every query points at
    _, tot = snaphedge_scores(q, k, SCALING, window=WW)
    assert (tot.argmax(dim=1) == 0).all()


# --------------------------------------------------------------------------- #
# per-head protected-tier selection
# --------------------------------------------------------------------------- #
def _pos(h=3, e=40, seed=0):
    """Survivor positions: sorted, distinct per head, different across heads."""
    g = _g(seed)
    return torch.stack([torch.sort(torch.randperm(500, generator=g)[:e]).values for _ in range(h)])


def test_per_head_selection_is_top_n_per_head_ascending_and_equal_count() -> None:
    pos = _pos()
    s = torch.rand(3, 40, generator=_g(1))
    idx = select_protected_per_head(s, pos, 8, "attention_sum")
    assert idx.shape == (3, 8)
    for h in range(3):
        expect = sorted(torch.argsort(s[h], descending=True, stable=True)[:8].tolist())
        assert idx[h].tolist() == expect


def test_per_head_ties_break_toward_the_earlier_survivor() -> None:
    idx = select_protected_per_head(torch.ones(2, 10), _pos(2, 10), 4, "key_l2")
    assert idx.tolist() == [[0, 1, 2, 3]] * 2


def test_per_head_pin_and_exclude_use_original_positions() -> None:
    pos = torch.tensor([[0, 5, 9, 14, 20, 31], [3, 4, 8, 15, 22, 40]])          # head 1 has no survivor at position 0
    s = torch.tensor([[0.0, 9.0, 1.0, 8.0, 2.0, 3.0], [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    pinned = select_protected_per_head(s, pos, 2, "attention_sum", pin=1)
    assert pinned[0].tolist() == [0, 1]                                         # sink (pos 0) + best of the rest
    assert pinned[1].tolist() == [0, 1], "a head without the sink just fills its budget by score"
    excl = select_protected_per_head(s, pos, 2, "attention_sum", exclude=1)
    assert 0 not in excl[0].tolist() and excl.shape == (2, 2)
    with pytest.raises(ValueError, match="cannot protect"):
        select_protected_per_head(s, pos, 6, "attention_sum", exclude=1)


def test_per_head_random_is_seeded_and_ignores_scores() -> None:
    pos = _pos(3, 50, seed=2)
    a = select_protected_per_head(None, pos, 10, "random", torch.Generator().manual_seed(4))
    b = select_protected_per_head(torch.zeros(3, 50), pos, 10, "random", torch.Generator().manual_seed(4))
    c = select_protected_per_head(None, pos, 10, "random", torch.Generator().manual_seed(5))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert not torch.equal(a[0], a[1]), "heads draw independently"
    assert all(len(set(r.tolist())) == 10 for r in a)


def test_per_head_validation() -> None:
    pos, s = _pos(2, 10), torch.rand(2, 10)
    with pytest.raises(ValueError, match="outside"):
        select_protected_per_head(s, pos, 11, "key_l2")
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_protected_per_head(s, pos, 2, "key_l2", pin=1, exclude=1)
    with pytest.raises(ValueError, match="seeded"):
        select_protected_per_head(None, pos, 2, "random")
    with pytest.raises(ValueError, match="needs scores"):
        select_protected_per_head(None, pos, 2, "key_l2")
    with pytest.raises(ValueError, match="shape"):
        select_protected_per_head(torch.rand(3, 10), pos, 2, "key_l2")
    assert select_protected_per_head(s, pos, 0, "key_l2").shape == (2, 0)
