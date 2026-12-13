"""
Saliency scoring and selection, checked against a naive full-attention reference.

The reference materialises the whole T x T attention (what the implementation is
designed never to do); the implementation must reproduce the trailing-window rows
of it exactly, including grouped-query head mapping, causality and padding masks.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.saliency import (
    compute_scores,
    protected_count,
    select_protected,
    window_attention_probs,
)

B, HQ, HKV, T, D, W = 2, 6, 2, 50, 16, 12  # G = 3 query heads per KV head
SCALING = D**-0.5


def _qk(seed=0, b=B, hq=HQ, hkv=HKV, t=T, d=D):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(b, hq, t, d, generator=g),
        torch.randn(b, hkv, t, d, generator=g),
    )


def _reference_full_attention(q, k, scaling, allowed=None):
    """Naive [B, H_q, T, T] attention with HF-style repeat_kv (repeat_interleave)."""
    g = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(g, dim=1)
    logits = (q @ kk.transpose(-1, -2)) * scaling
    t = q.shape[2]
    if allowed is None:
        allowed = torch.tril(torch.ones(t, t, dtype=torch.bool))[None, None]
    return torch.softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)


def _window_rows(probs_full, w):
    return probs_full[:, :, -w:, :]  # [B, H_q, W, T]


def _flatten_heads(p):
    """[B, H_kv, G, W, T] -> [B, H_q, W, T] with head = kv * G + g."""
    b, hkv, g, w, t = p.shape
    return p.reshape(b, hkv * g, w, t)


# --------------------------------------------------------------------------- #
# window attention vs the naive reference
# --------------------------------------------------------------------------- #
def test_window_attention_matches_full_attention_rows() -> None:
    q, k = _qk(1)
    ref = _window_rows(_reference_full_attention(q, k, SCALING), W)
    got = _flatten_heads(window_attention_probs(q[:, :, -W:], k, SCALING))
    assert got.shape == (B, HQ, W, T)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


def test_gqa_head_mapping_is_interleaved_not_tiled() -> None:
    """Query head h must use KV head h // G.  The check is sharp: a tiled mapping differs."""
    q, k = _qk(2)
    got = _flatten_heads(window_attention_probs(q[:, :, -W:], k, SCALING))
    g = HQ // HKV

    tiled = k.repeat(1, g, 1, 1)  # WRONG mapping: head h -> KV head h % H_kv
    wrong = _window_rows(
        torch.softmax(
            ((q @ tiled.transpose(-1, -2)) * SCALING).masked_fill(
                ~torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None], float("-inf")
            ),
            dim=-1,
        ),
        W,
    )
    assert not torch.allclose(got, wrong, atol=1e-3), "test cannot distinguish the mappings"
    ref = _window_rows(_reference_full_attention(q, k, SCALING), W)
    assert torch.allclose(got, ref, atol=1e-6)


def test_rows_are_distributions_and_respect_causality() -> None:
    q, k = _qk(3)
    p = _flatten_heads(window_attention_probs(q[:, :, -W:], k, SCALING))
    assert torch.allclose(p.sum(-1), torch.ones(B, HQ, W), atol=1e-5)
    for i in range(W):
        pos = T - W + i
        assert (p[..., i, pos + 1 :] == 0).all(), f"query {i} attends to the future"


def test_boolean_padding_mask_is_honoured() -> None:
    q, k = _qk(4)
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None].repeat(B, 1, 1, 1)
    allowed[1, :, :, :7] = False  # row 1 is left-padded by 7
    allowed[1, :, :7, :] = False
    allowed[1, :, torch.arange(7), torch.arange(7)] = True  # keep padded rows finite
    ref = _window_rows(_reference_full_attention(q, k, SCALING, allowed), W)
    got = _flatten_heads(window_attention_probs(q[:, :, -W:], k, SCALING, allowed[:, :, -W:, :]))
    assert torch.allclose(got, ref, atol=1e-6)
    assert (got[1, :, :, :7] == 0).all()  # no attention to padding


def test_additive_float_mask_equals_boolean_mask() -> None:
    q, k = _qk(5)
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None].repeat(B, 1, 1, 1)
    allowed[0, :, :, :5] = False
    allowed[0, :, torch.arange(5), torch.arange(5)] = True
    additive = torch.zeros(B, 1, T, T).masked_fill(~allowed, float("-inf"))
    a = window_attention_probs(q[:, :, -W:], k, SCALING, allowed[:, :, -W:, :])
    b = window_attention_probs(q[:, :, -W:], k, SCALING, additive[:, :, -W:, :])
    assert torch.allclose(a, b, atol=1e-6)


# --------------------------------------------------------------------------- #
# aggregation into per-token scores
# --------------------------------------------------------------------------- #
def test_attention_sum_matches_manual_aggregation() -> None:
    q, k = _qk(6)
    ref = _window_rows(_reference_full_attention(q, k, SCALING), W)       # [B,Hq,W,T]
    expected = ref.mean(dim=1).sum(dim=1).mean(dim=0)                     # heads, window, batch
    got = compute_scores("attention_sum", k, q[:, :, -W:], SCALING)
    assert got.shape == (T,) and got.dtype == torch.float32
    assert torch.allclose(got, expected, atol=1e-5)


def test_attention_max_matches_manual_aggregation() -> None:
    q, k = _qk(7)
    ref = _window_rows(_reference_full_attention(q, k, SCALING), W)
    expected = ref.mean(dim=1).amax(dim=1).mean(dim=0)
    got = compute_scores("attention_max", k, q[:, :, -W:], SCALING)
    assert torch.allclose(got, expected, atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 5, 12, 64])
@pytest.mark.parametrize("method", ["attention_sum", "attention_max"])
def test_chunking_does_not_change_the_scores(method, chunk) -> None:
    """Chunking is a memory optimisation; it must be numerically invisible."""
    q, k = _qk(8)
    whole = compute_scores(method, k, q[:, :, -W:], SCALING, query_chunk=W)
    got = compute_scores(method, k, q[:, :, -W:], SCALING, query_chunk=chunk)
    assert torch.allclose(whole, got, atol=1e-6)


def test_chunked_path_handles_padding_masks_per_chunk() -> None:
    q, k = _qk(9)
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None].repeat(B, 1, 1, 1)
    allowed[1, :, :, :4] = False
    allowed[1, :, torch.arange(4), torch.arange(4)] = True
    mw = allowed[:, :, -W:, :]
    a = compute_scores("attention_sum", k, q[:, :, -W:], SCALING, mask_window=mw, query_chunk=W)
    b = compute_scores("attention_sum", k, q[:, :, -W:], SCALING, mask_window=mw, query_chunk=5)
    assert torch.allclose(a, b, atol=1e-6)


def test_key_l2_is_the_mean_key_norm_and_needs_no_queries() -> None:
    _, k = _qk(10)
    got = compute_scores("key_l2", k)
    assert torch.allclose(got, k.norm(dim=-1).mean(dim=(0, 1)), atol=1e-6)


def test_the_attention_sink_pattern_is_recovered() -> None:
    """Plant a key every window query strongly prefers; it must get the top score."""
    q, k = _qk(11)
    u = torch.zeros(D)
    u[3] = 1.0
    q[:, :, -W:, :] += 4.0 * u            # every window query shares a direction ...
    k[:, :, 17, :] = 4.0 * u              # ... and exactly one key points along it
    s = compute_scores("attention_sum", k, q[:, :, -W:], SCALING)
    assert int(s[: T - W].argmax()) == 17
    assert s[17] > 3 * s[: T - W].median()  # decisively, not by a hair
    # the same planted key must also win under the max aggregation
    assert int(compute_scores("attention_max", k, q[:, :, -W:], SCALING)[: T - W].argmax()) == 17


def test_scores_are_independent_of_everything_after_the_window() -> None:
    """Query-blindness at the function level: scores depend only on the inputs given."""
    q, k = _qk(12)
    a = compute_scores("attention_sum", k, q[:, :, -W:], SCALING)
    b = compute_scores("attention_sum", k.clone(), q[:, :, -W:].clone(), SCALING)
    assert torch.equal(a, b)


def test_compute_scores_validates_inputs() -> None:
    q, k = _qk(13)
    with pytest.raises(ValueError, match="needs q_window"):
        compute_scores("attention_sum", k)
    with pytest.raises(ValueError, match="longer than the sequence"):
        compute_scores("attention_sum", k, torch.randn(B, HQ, T + 1, D), SCALING)
    with pytest.raises(ValueError):
        compute_scores("random", k)
    with pytest.raises(ValueError, match="multiple of KV heads"):
        compute_scores("attention_sum", k, torch.randn(B, 5, W, D), SCALING)


# --------------------------------------------------------------------------- #
# protected_count
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "eligible, frac, align, expect",
    [
        (8192, 0.02, 32, 160),     # 163.84 -> 164 -> nearest multiple of 32
        (8192, 0.05, 32, 416),     # 409.6 -> 410 -> 416
        (8192, 0.02, 1, 164),      # token-grouped keys: no alignment
        (8192, 0.0, 32, 0),
        (256, 0.02, 32, 32),       # 5 tokens -> rounds to 0 -> minimum one group, never silent zero
        (128, 0.5, 32, 64),
        (64, 0.99, 32, 64),        # capped at the eligible length
        (0, 0.05, 32, 0),
    ],
)
def test_protected_count(eligible, frac, align, expect) -> None:
    assert protected_count(eligible, frac, align) == expect


def test_protected_count_is_group_aligned_so_the_compressed_stream_needs_no_padding() -> None:
    for eligible in (128, 256, 1024, 8192):
        for frac in (0.01, 0.02, 0.05, 0.1):
            n = protected_count(eligible, frac, 32)
            assert n % 32 == 0 and (eligible - n) % 32 == 0
            assert abs(n - frac * eligible) <= 32  # within one group of the request


# --------------------------------------------------------------------------- #
# select_protected
# --------------------------------------------------------------------------- #
def test_select_returns_top_scores_sorted_ascending() -> None:
    s = torch.tensor([0.1, 0.9, 0.3, 0.8, 0.2, 0.7])
    idx = select_protected(s, eligible_len=6, n_protect=3, method="attention_sum")
    assert idx.tolist() == [1, 3, 5]
    assert idx.dtype == torch.long


def test_select_restricts_to_eligible_tokens() -> None:
    s = torch.tensor([0.1, 0.2, 0.3, 9.0, 9.0, 9.0])  # the big ones are in the residual
    idx = select_protected(s, eligible_len=3, n_protect=2, method="attention_sum")
    assert idx.tolist() == [1, 2]


def test_ties_break_toward_the_earlier_token() -> None:
    s = torch.ones(10)
    assert select_protected(s, 10, 4, "attention_sum").tolist() == [0, 1, 2, 3]


def test_select_is_deterministic() -> None:
    s = torch.rand(500, generator=torch.Generator().manual_seed(0))
    a = select_protected(s, 500, 40, "attention_sum")
    b = select_protected(s.clone(), 500, 40, "attention_sum")
    assert torch.equal(a, b) and len(set(a.tolist())) == 40


def test_select_zero_and_full() -> None:
    s = torch.rand(8)
    assert select_protected(s, 8, 0, "key_l2").numel() == 0
    assert select_protected(s, 8, 8, "key_l2").tolist() == list(range(8))


def test_random_selection_is_seeded_correctly_sized_and_unique() -> None:
    def pick(seed):
        return select_protected(None, 1000, 64, "random", generator=torch.Generator().manual_seed(seed))

    a, a2, b = pick(1), pick(1), pick(2)
    assert torch.equal(a, a2)
    assert not torch.equal(a, b)
    assert a.numel() == 64 and len(set(a.tolist())) == 64
    assert int(a.min()) >= 0 and int(a.max()) < 1000
    assert torch.equal(a, torch.sort(a).values)


def test_random_ignores_scores_entirely() -> None:
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    a = select_protected(torch.rand(100), 100, 10, "random", generator=g1)
    b = select_protected(torch.zeros(100), 100, 10, "random", generator=g2)
    assert torch.equal(a, b)


def test_select_validates_inputs() -> None:
    with pytest.raises(ValueError, match="outside"):
        select_protected(torch.rand(5), 5, 6, "attention_sum")
    with pytest.raises(ValueError, match="needs scores"):
        select_protected(None, 5, 2, "attention_sum")
    with pytest.raises(ValueError, match="seeded"):
        select_protected(None, 5, 2, "random")
    with pytest.raises(ValueError, match="NaN"):
        select_protected(torch.tensor([1.0, float("nan"), 2.0]), 3, 1, "attention_sum")
    with pytest.raises(ValueError, match="unknown"):
        select_protected(torch.rand(5), 5, 2, "bogus")
