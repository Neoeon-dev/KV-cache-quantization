"""
The hybrid layer on its own (no Hugging Face): per-head SnapHedge eviction + mixed-precision storage.

The central tests rebuild the EXPECTED cache independently -- gather each head's survivors with the team's
selection function, then quantize directly -- and demand bit-for-bit equality with the layer.  That catches a
wrong per-head gather, a mis-split protected/stream tier, wrong ordering, flush-boundary bugs and budget
rounding mistakes in one go.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from kv_quantization.config import KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVLayer
from kv_quantization.memory import storage_bytes
from kv_quantization.quantization import dequantize_asymmetric, quantize_asymmetric
from kv_quantization.saliency import select_protected_per_head
from kv_quantization.snaphedge_layer import SnapHedgeLayer, plan_eviction
from kv_quantization.snaphedge_nh_global import snaphedge_nh_global_keep

H, D, T, W, G, R = 2, 64, 400, 32, 32, 64


def _g(seed=0):
    return torch.Generator().manual_seed(seed)


def _kv(t=T, seed=0, dtype=torch.float16):
    g = _g(seed)
    return (torch.randn(1, H, t, D, generator=g).to(dtype), torch.randn(1, H, t, D, generator=g).to(dtype))


def _scores(t=T, seed=1):
    g = _g(seed)
    win = torch.rand(H, t, generator=g)
    tot = torch.rand(H, t, generator=g) * 5 + win
    pos = torch.arange(t).float()
    freqs = torch.outer(pos, 1.0 / (10000 ** (torch.arange(0, D, 2).float() / D)))
    emb = torch.cat([freqs, freqs], dim=-1)
    return win, tot, emb.cos().expand(H, -1, -1), emb.sin().expand(H, -1, -1)


def _cfg(budget=0.25, bits=4, p=0.0, method="attention_sum", kind="snaphedge", **kw) -> KVQuantConfig:
    c = KVQuantConfig.snaphedge(budget=budget, bits=bits, group_size=G, residual_length=R, kind=kind,
                                protected_fraction=p, saliency_method=method, **kw)
    return dataclasses.replace(c, debug_positions=True)


def _run(cfg, seed=0, t=T):
    k, v = _kv(t, seed)
    win, tot, cos, sin = _scores(t, seed + 1)
    layer = SnapHedgeLayer(cfg)
    out = layer.update(k, v)
    layer.receive_snaphedge(win, tot, cos, sin)
    return layer, k, v, win, tot, cos, sin, out


def _expected_keep(cfg, k, win, tot, cos, sin, b_hist):
    share = 1.0 if cfg.eviction == "snapkv" else cfg.evict_share
    needs_total = cfg.eviction == "snaphedge" and share < 1.0 and cfg.evict_history_share > 0
    return snaphedge_nh_global_keep(
        k[0], win, tot if needs_total else None, b_hist + W, window=W, kernel=cfg.evict_kernel, share=share,
        history_share=cfg.evict_history_share, lam=cfg.evict_lam, cos=cos, sin=sin)


# --------------------------------------------------------------------------- #
# budget planning
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "t, budget, p, align, quant, expect",
    [
        (400, 0.25, 0.0, 32, True, (64, 0)),       # target 100 -> 68 outside the window -> stream rounded to 64
        (400, 0.25, 0.25, 32, True, (64, 32)),     # 17 -> one group protected; stream 36 -> 32
        (400, 0.25, 0.0, 32, False, (68, 0)),      # FP16 survivors: exact, no rounding
        (400, 0.90, 0.0, 32, True, (320, 0)),
        (400, 120, 0.0, 32, True, (96, 0)),        # absolute count: 120 - 32 = 88 -> 96
        (400, 0.01, 0.0, 32, True, (32, 0)),       # floor window+8 = 40 -> 8 -> at least one group
        (400, 0.25, 0.0, 1, True, (68, 0)),        # token-grouped keys need no alignment
        (400, 1.0, 0.0, 32, True, None),           # budget == prompt: nothing to evict
        (50, 0.5, 0.0, 32, True, None),            # short prompt: the aligned survivors would not be fewer than T
        (400, 0.5, 0.0, 32, False, (168, 0)),
    ],
)
def test_plan_eviction(t, budget, p, align, quant, expect) -> None:
    assert plan_eviction(t, W, budget, p, align, quant) == expect


def test_plan_is_aligned_and_close_to_the_request() -> None:
    for t in (300, 1000, 4096):
        for b in (0.05, 0.1, 0.2):
            for p in (0.0, 0.05, 0.25):
                plan = plan_eviction(t, W, b, p, G, True)
                if plan is None:
                    continue
                b_hist, n_p = plan
                # what must be aligned is the PACKED stream; the protected tier is FP16 and needs no alignment
                assert (b_hist - n_p) % G == 0 and b_hist - n_p >= G, "no padded group in the packed stream"
                target = max(round(b * t), W + 8)
                h_target = target - W
                if h_target >= G:
                    assert n_p % G == 0, "with room for a whole group, the protected tier is group-aligned too"
                    assert abs((b_hist + W) - target) <= G, "within one group of the requested budget"
                else:
                    # tiny budgets: the stream still needs one whole group, so the kept count is inflated
                    assert b_hist + W == target - h_target + b_hist and b_hist >= G


# --------------------------------------------------------------------------- #
# the central equality tests
# --------------------------------------------------------------------------- #
def test_fp16_survivors_equal_the_per_head_gather_bit_for_bit() -> None:
    cfg = _cfg(bits=16)
    layer, k, v, win, tot, cos, sin, out = _run(cfg)
    assert torch.equal(out[0], k) and torch.equal(out[1], v), "prefill attention is exact"

    b_hist, n_p = plan_eviction(T, W, 0.25, 0.0, 1, False)
    keep = _expected_keep(cfg, k, win, tot, cos, sin, b_hist)
    gi = keep[:, :b_hist].unsqueeze(-1).expand(-1, -1, D)
    exp_k = torch.cat([k[0].gather(1, gi).unsqueeze(0), k[:, :, T - W:]], dim=2)
    exp_v = torch.cat([v[0].gather(1, gi).unsqueeze(0), v[:, :, T - W:]], dim=2)
    mk, mv = layer.materialize()
    assert mk.shape == (1, H, b_hist + W, D)
    assert torch.equal(mk, exp_k) and torch.equal(mv, exp_v)
    assert layer.seq_len == T and layer.physical_len == b_hist + W
    assert not torch.equal(keep[0], keep[1]), "the heads must actually keep different tokens for this test to mean anything"


@pytest.mark.parametrize("bits", [4, 2])
def test_quantized_survivors_equal_direct_quantization_of_the_per_head_gather(bits) -> None:
    cfg = _cfg(bits=bits)
    layer, k, v, win, tot, cos, sin, _ = _run(cfg, seed=3)
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, G, True)
    keep = _expected_keep(cfg, k, win, tot, cos, sin, b_hist)
    gi = keep[:, :b_hist].unsqueeze(-1).expand(-1, -1, D)
    kh, vh = k[0].gather(1, gi).unsqueeze(0), v[0].gather(1, gi).unsqueeze(0)
    exp_k = dequantize_asymmetric(quantize_asymmetric(kh, 2, G, bits))
    exp_v = dequantize_asymmetric(quantize_asymmetric(vh, 3, G, bits))
    mk, mv = layer.materialize()
    assert torch.equal(mk[:, :, :b_hist], exp_k) and torch.equal(mv[:, :, :b_hist], exp_v)
    assert torch.equal(mk[:, :, b_hist:], k[:, :, T - W:]), "the observation window stays exact FP16"


@pytest.mark.parametrize("method", ["attention_sum", "key_l2", "random"])
@pytest.mark.parametrize("policy", ["none", "pin"])
def test_protected_tier_is_exact_fp16_and_the_stream_is_the_rest(method, policy) -> None:
    cfg = _cfg(p=0.5, method=method, sink_policy=policy, seed=4)
    layer, k, v, win, tot, cos, sin, _ = _run(cfg, seed=5)
    b_hist, n_p = plan_eviction(T, W, 0.25, 0.5, G, True)
    assert n_p > 0
    keep = _expected_keep(cfg, k, win, tot, cos, sin, b_hist)
    hist_idx = keep[:, :b_hist]
    gi = hist_idx.unsqueeze(-1).expand(-1, -1, D)
    kh, vh = k[0].gather(1, gi), v[0].gather(1, gi)

    scores = {"attention_sum": win.gather(1, hist_idx), "key_l2": kh.float().norm(dim=-1), "random": None}[method]
    gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + layer.layer_idx) if method == "random" else None
    pidx = select_protected_per_head(scores, hist_idx, n_p, method, gen, pin=1 if policy == "pin" else 0)
    pg = pidx.unsqueeze(-1).expand(-1, -1, D)
    exp_pk, exp_pv = kh.gather(1, pg), vh.gather(1, pg)
    comp = torch.ones(H, b_hist, dtype=torch.bool)
    comp.scatter_(1, pidx, False)
    kc, vc = kh[comp].view(H, b_hist - n_p, D), vh[comp].view(H, b_hist - n_p, D)
    exp_ks = dequantize_asymmetric(quantize_asymmetric(kc.unsqueeze(0), 2, G, 4))
    exp_vs = dequantize_asymmetric(quantize_asymmetric(vc.unsqueeze(0), 3, G, 4))

    mk, mv = layer.materialize()
    assert torch.equal(mk[:, :, :n_p], exp_pk.unsqueeze(0)) and torch.equal(mv[:, :, :n_p], exp_pv.unsqueeze(0))
    assert torch.equal(mk[:, :, n_p:b_hist], exp_ks) and torch.equal(mv[:, :, n_p:b_hist], exp_vs)
    assert torch.equal(mk[:, :, b_hist:], k[:, :, T - W:])
    assert layer.protected_count == n_p and layer.quantized_len == b_hist
    if policy == "pin":
        # the sink is pinned in every head that kept it among its survivors
        for h in range(H):
            if (hist_idx[h] == 0).any():
                assert (hist_idx[h][pidx[h]] == 0).any()


def test_snapkv_mode_needs_no_total_scores_and_matches_a_maxpooled_topk_oracle() -> None:
    import torch.nn.functional as F

    cfg = _cfg(bits=16, kind="snapkv")
    assert not SnapHedgeLayer(cfg).needs_total_scores and not SnapHedgeLayer(cfg).needs_rope
    k, v = _kv(T, 6)
    win, _, _, _ = _scores(T, 7)
    layer = SnapHedgeLayer(cfg)
    layer.update(k, v)
    layer.receive_snaphedge(win, None)                                  # no totals, no RoPE tables
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, 1, False)
    pooled = F.max_pool1d(win[:, : T - W].unsqueeze(1), 7, stride=1, padding=3).squeeze(1)
    expect_pos = torch.sort(pooled.topk(b_hist, dim=-1).indices, dim=-1).values
    assert torch.equal(layer.kept_positions[:, :b_hist], expect_pos)
    assert torch.equal(layer.kept_positions[:, b_hist:], torch.arange(T - W, T).expand(H, -1))


def test_different_heads_keep_different_tokens_and_the_window_is_shared() -> None:
    layer, *_ = _run(_cfg(bits=16))
    kp = layer.kept_positions
    assert not torch.equal(kp[0], kp[1])
    assert torch.equal(kp[0, -W:], kp[1, -W:]) and kp[0, -W:].tolist() == list(range(T - W, T))


# --------------------------------------------------------------------------- #
# lengths, masks and bookkeeping
# --------------------------------------------------------------------------- #
def test_logical_physical_lengths_and_mask_sizes_through_decode() -> None:
    cfg = _cfg(bits=4)
    layer, k, v, *_ = _run(cfg)
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, G, True)
    phys, evicted = b_hist + W, T - (b_hist + W)
    assert (layer.seq_len, layer.physical_len) == (T, phys)
    assert layer.mask_sizes(1) == (phys + 1, evicted) and layer.mask_sizes(11) == (phys + 11, evicted)

    g = _g(9)
    for step in range(1, 1 + 3 * R):
        layer.update(torch.randn(1, H, 1, D, generator=g).half(), torch.randn(1, H, 1, D, generator=g).half())
        assert layer.seq_len == T + step and layer.physical_len == phys + step
        assert layer.quantized_len + layer.residual_len == layer.physical_len
        assert layer.mask_sizes(1) == (phys + step + 1, evicted), "the offset (evicted count) never changes"
        assert layer.residual_len < R


def test_decode_flushes_append_to_the_per_head_stream_bit_for_bit() -> None:
    cfg = _cfg(bits=4)
    layer, k, v, win, tot, cos, sin, _ = _run(cfg)
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, G, True)
    keep = _expected_keep(cfg, k, win, tot, cos, sin, b_hist)
    gi = keep[:, :b_hist].unsqueeze(-1).expand(-1, -1, D)
    surv_k, surv_v = k[0].gather(1, gi).unsqueeze(0), v[0].gather(1, gi).unsqueeze(0)

    g = _g(10)
    new_k = torch.randn(1, H, R - W, D, generator=g).half()               # R - W new tokens complete one residual window
    new_v = torch.randn(1, H, R - W, D, generator=g).half()
    for i in range(R - W):
        layer.update(new_k[:, :, i : i + 1], new_v[:, :, i : i + 1])
    # the flush quantized (window ++ new tokens) = R tokens and appended them to the survivors' stream
    flushed_k = torch.cat([k[:, :, T - W:], new_k], dim=2)
    flushed_v = torch.cat([v[:, :, T - W:], new_v], dim=2)
    exp_k = dequantize_asymmetric(quantize_asymmetric(torch.cat([surv_k, flushed_k], dim=2), 2, G, 4))
    exp_v = dequantize_asymmetric(quantize_asymmetric(torch.cat([surv_v, flushed_v], dim=2), 3, G, 4))
    assert layer.residual_len == 0 and layer.quantized_len == b_hist + R
    mk, mv = layer.materialize()
    assert torch.equal(mk, exp_k) and torch.equal(mv, exp_v)


def test_fp16_survivors_never_quantize_even_through_a_long_decode() -> None:
    layer, k, v, *_ = _run(_cfg(bits=16))
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, 1, False)
    g = _g(11)
    news = torch.randn(1, H, 3 * R, D, generator=g).half()
    for i in range(3 * R):
        layer.update(news[:, :, i : i + 1], news[:, :, i : i + 1])
    mk, _ = layer.materialize()
    assert layer.quantized_len == b_hist and layer.residual_len == W + 3 * R
    assert torch.equal(mk[:, :, -3 * R:], news), "decoded tokens stay exact and in order"
    assert layer._qk is None


# --------------------------------------------------------------------------- #
# memory: measured, hand-checked
# --------------------------------------------------------------------------- #
def test_bytes_match_hand_computation_and_no_position_metadata_is_stored() -> None:
    layer, *_ = _run(_cfg(p=0.25, method="key_l2"))
    b_hist, n_p = plan_eviction(T, W, 0.25, 0.25, G, True)
    n_c = b_hist - n_p
    r = layer.memory_report()
    elt = 2
    assert r.protected_fp16_bytes == 2 * H * n_p * D * elt
    assert r.residual_fp16_bytes == 2 * H * W * D * elt
    assert r.packed_payload_bytes == 2 * (H * n_c * D) // 2
    assert r.scale_bytes == 2 * (H * n_c * D // G) * 2 and r.zero_bytes == r.scale_bytes
    assert r.index_bytes == 0 and r.padded_code_slots == 0
    assert r.fp16_reference_bytes == 2 * H * T * D * elt, "the reference is the FULL logical cache"
    assert r.total_bytes == storage_bytes(layer.persistent_tensors()), "no hidden persistent copies"
    assert all(t.dtype.is_floating_point or t.dtype == torch.uint8 for t in layer.persistent_tensors()), \
        "no integer position tensor may be persisted"
    expected_total = (2 * H * n_p * D * elt) + (2 * H * W * D * elt) + (H * n_c * D) + 2 * 2 * (H * n_c * D // G) * 2
    assert r.total_bytes == expected_total
    assert r.reduction_fraction == pytest.approx(1 - expected_total / (2 * H * T * D * elt))


def test_debug_positions_are_not_counted_and_do_not_change_the_cache() -> None:
    a, *_ = _run(dataclasses.replace(_cfg(), debug_positions=True))
    b, *_ = _run(dataclasses.replace(_cfg(), debug_positions=False))
    assert a.kept_positions is not None and a.kept_positions.device.type == "cpu" and b.kept_positions is None
    assert a.memory_report().total_bytes == b.memory_report().total_bytes
    assert not any(t.untyped_storage().data_ptr() == a.kept_positions.untyped_storage().data_ptr()
                   for t in a.persistent_tensors())


def test_more_eviction_means_fewer_bytes_and_fp16_survivors_cost_more_than_quantized() -> None:
    sizes = {b: _run(_cfg(budget=b))[0].memory_report().total_bytes for b in (0.1, 0.25, 0.5)}
    assert sizes[0.1] < sizes[0.25] < sizes[0.5]
    q = _run(_cfg(bits=4))[0].memory_report().total_bytes
    f = _run(_cfg(bits=16))[0].memory_report().total_bytes
    assert q < f


def test_inputs_are_never_aliased_or_pinned() -> None:
    layer, k, v, *_ = _run(_cfg(p=0.25, method="key_l2"))
    held = {t.untyped_storage().data_ptr() for t in layer.persistent_tensors()}
    assert k.untyped_storage().data_ptr() not in held and v.untyped_storage().data_ptr() not in held


# --------------------------------------------------------------------------- #
# no eviction needed, errors, reset
# --------------------------------------------------------------------------- #
def test_budget_not_smaller_than_the_prompt_behaves_like_the_phase1_and_phase2_layers() -> None:
    k, v = _kv(300, 12)
    win, tot, cos, sin = _scores(300, 13)
    # quantized, no protection: identical to the Phase 1 layer
    layer = SnapHedgeLayer(_cfg(budget=1.0, bits=4))
    layer.update(k, v)
    layer.receive_snaphedge(win, tot, cos, sin)
    ref = QuantizedKVLayer(KVQuantConfig.kivi(bits=4, group_size=G, residual_length=R))
    ref.update(k, v)
    assert layer.physical_len == layer.seq_len == 300 and layer.mask_sizes(1) == (301, 0)
    for a, b in zip(layer.materialize(), ref.materialize()):
        assert torch.equal(a, b)
    # FP16 survivors: the cache IS the prompt
    f = SnapHedgeLayer(_cfg(budget=1.0, bits=16))
    f.update(k, v)
    f.receive_snaphedge(win, tot, cos, sin)
    assert torch.equal(f.materialize()[0], k) and f.memory_report().reduction_fraction == pytest.approx(0.0)
    # prompt shorter than one residual window: everything is residual
    s = SnapHedgeLayer(_cfg(budget=0.5, bits=4))
    ks, vs = _kv(40, 14)
    s.update(ks, vs)
    s.receive_snaphedge(*_scores(40, 15))
    assert s.residual_len == 40 and torch.equal(s.materialize()[0], ks)


def test_errors_are_loud() -> None:
    cfg = _cfg()
    layer = SnapHedgeLayer(cfg)
    with pytest.raises(RuntimeError, match="no prefill"):
        layer.receive_snaphedge(*_scores()[:2])
    k, v = _kv()
    layer.update(k, v)
    with pytest.raises(RuntimeError, match="waiting for the SnapHedge attention scores"):
        layer.update(*_kv(1))
    with pytest.raises(ValueError, match="window_scores must be"):
        layer.receive_snaphedge(torch.zeros(H, T - 1), torch.zeros(H, T - 1))
    # the failed call consumed the staging; start over for the next checks
    layer = SnapHedgeLayer(cfg)
    layer.update(k, v)
    with pytest.raises(ValueError, match="needs total_scores"):
        layer.receive_snaphedge(torch.rand(H, T), None)
    with pytest.raises(RuntimeError, match="receive_snaphedge"):
        SnapHedgeLayer(cfg).receive_scores(torch.zeros(T))
    with pytest.raises(ValueError, match="batch size 1"):
        SnapHedgeLayer(cfg).update(torch.randn(2, H, 10, D).half(), torch.randn(2, H, 10, D).half())


def test_reset_allows_an_identical_second_run() -> None:
    layer, k, v, win, tot, cos, sin, _ = _run(_cfg(p=0.25, method="key_l2"))
    a = layer.materialize()
    layer.reset()
    assert layer.seq_len == 0 and layer.physical_len == 0 and layer.persistent_tensors() == [] and not layer._evicting
    layer.update(k, v)
    layer.receive_snaphedge(win, tot, cos, sin)
    for x, y in zip(a, layer.materialize()):
        assert torch.equal(x, y)


def test_no_eviction_records_that_every_token_survived() -> None:
    k, v = _kv(300, 20)
    layer = SnapHedgeLayer(_cfg(budget=1.0, bits=4))
    layer.update(k, v)
    layer.receive_snaphedge(*_scores(300, 21))
    assert layer.kept_positions is not None and layer.kept_positions.shape == (H, 300)
    assert torch.equal(layer.kept_positions[0], torch.arange(300))
