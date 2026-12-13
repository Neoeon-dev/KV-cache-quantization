"""
Tests for the Saliency-Protected Mixed Precision layer.

As with the Phase 1 engine, the central tests build the *expected* state
independently (direct quantization of the non-protected tokens, original FP16 for
the protected ones) and demand bit-for-bit equality with the cache.  That catches
mis-indexed scatter/gather, wrong chronological order, dropped or duplicated
tokens, and flush-boundary bugs all at once.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.config import KVQuantConfig
from kv_quantization.kivi_cache import QuantizedKVLayer
from kv_quantization.memory import storage_bytes
from kv_quantization.mixed_precision import MixedPrecisionLayer
from kv_quantization.quantization import dequantize_asymmetric, quantize_asymmetric

B, H, D = 1, 2, 64
G, R = 32, 128


def _cfg(p=0.05, method="key_l2", bits=4, seed=0, **kw) -> KVQuantConfig:
    return KVQuantConfig.kivi(
        bits=bits, group_size=G, residual_length=R,
        protected_fraction=p, saliency_method=method, seed=seed, **kw,
    )


def _kv(t, *, b=B, seed=0, dtype=torch.float16):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(b, H, t, D, generator=g).to(dtype),
        torch.randn(b, H, t, D, generator=g).to(dtype),
    )


def _expected_compressed(cfg, k, v, comp_idx):
    """Direct quantization of the compact (non-protected) stream."""
    kc, vc = k[:, :, comp_idx], v[:, :, comp_idx]
    ek = dequantize_asymmetric(quantize_asymmetric(kc, 2, G, cfg.key_bits, cfg.scale_dtype))
    ev = dequantize_asymmetric(quantize_asymmetric(vc, 3, G, cfg.value_bits, cfg.scale_dtype))
    return ek, ev


def _complement(n, protected):
    m = torch.ones(n, dtype=torch.bool)
    m[protected] = False
    return m.nonzero().squeeze(1)


# --------------------------------------------------------------------------- #
# p = 0 is exactly Phase 1
# --------------------------------------------------------------------------- #
def test_zero_protection_is_bit_identical_to_the_phase1_layer() -> None:
    k, v = _kv(1024 + 37, seed=1)
    a = MixedPrecisionLayer(_cfg(p=0.0))
    b = QuantizedKVLayer(KVQuantConfig.kivi(bits=4, group_size=G, residual_length=R))
    for x in (a, b):
        x.update(k[:, :, :1024], v[:, :, :1024])
        x.update(k[:, :, 1024:], v[:, :, 1024:])
    for t1, t2 in zip(a.materialize(), b.materialize()):
        assert torch.equal(t1, t2)
    assert a.protected_count == 0 and a.memory_report().protected_fp16_bytes == 0


# --------------------------------------------------------------------------- #
# the central correctness tests
# --------------------------------------------------------------------------- #
def test_protected_exact_compressed_matches_direct_quantization_residual_exact() -> None:
    t = 1024 + 37
    k, v = _kv(t, seed=2)
    planted = [5, 200, 333, 700, 900]
    k[:, :, planted, :] *= 30.0                     # make key_l2 pick these for certain
    cfg = _cfg(p=0.05, method="key_l2")

    layer = MixedPrecisionLayer(cfg)
    out_k, out_v = layer.update(k, v)
    assert torch.equal(out_k, k) and torch.equal(out_v, v)   # prefill attention is exact

    hist = 1024
    prot = layer.protected_positions()
    assert prot.numel() == 64                                  # 51 -> nearest multiple of 32
    assert set(planted) <= set(prot.tolist())
    assert torch.equal(prot, torch.sort(prot).values) and int(prot.max()) < hist

    mk, mv = layer.materialize()
    assert mk.shape == (B, H, t, D)
    comp = _complement(hist, prot)
    ek, ev = _expected_compressed(cfg, k, v, comp)

    assert torch.equal(mk[:, :, prot], k[:, :, prot]), "protected keys must be unchanged FP16"
    assert torch.equal(mv[:, :, prot], v[:, :, prot]), "protected values must be unchanged FP16"
    assert torch.equal(mk[:, :, comp], ek), "compressed keys differ from direct quantization"
    assert torch.equal(mv[:, :, comp], ev), "compressed values differ from direct quantization"
    assert torch.equal(mk[:, :, hist:], k[:, :, hist:]), "residual must be exact"
    assert torch.equal(mv[:, :, hist:], v[:, :, hist:])


def test_protected_compressed_and_residual_positions_partition_the_sequence() -> None:
    t = 1024 + 90
    k, v = _kv(t, seed=3)
    layer = MixedPrecisionLayer(_cfg(p=0.05))
    layer.update(k, v)

    hist = 1024
    prot = set(layer.protected_positions().tolist())
    comp = set(_complement(hist, layer.protected_positions()).tolist())
    resid = set(range(hist, t))
    assert prot.isdisjoint(comp) and prot.isdisjoint(resid) and comp.isdisjoint(resid)
    assert prot | comp | resid == set(range(t))
    assert len(prot) + layer._qk.seq_len == hist and layer.residual_len == t - hist
    assert layer.quantized_len == hist and layer.seq_len == t


def test_decode_after_scored_prefill_preserves_order_and_the_fixed_selection() -> None:
    t0, steps = 1024 + 37, 300
    k, v = _kv(t0 + steps, seed=4)
    cfg = _cfg(p=0.05)
    layer = MixedPrecisionLayer(cfg)
    layer.update(k[:, :, :t0], v[:, :, :t0])
    prot0 = layer.protected_positions().clone()

    for t in range(t0, t0 + steps):
        out_k, out_v = layer.update(k[:, :, t : t + 1], v[:, :, t : t + 1])
        assert out_k.shape == (B, H, t + 1, D)
        assert layer.quantized_len + layer.residual_len == t + 1
        assert layer.residual_len < R
    assert torch.equal(layer.protected_positions(), prot0), "selection is fixed at prefill"

    total = t0 + steps
    hist = layer.quantized_len
    assert hist == (total // R) * R
    mk, mv = layer.materialize()
    assert mk.shape == (B, H, total, D)

    # compressed stream = prefill's compact stream followed by the tokens flushed later
    comp = _complement(hist, prot0)
    assert comp.numel() % G == 0
    ek, ev = _expected_compressed(cfg, k, v, comp)
    assert torch.equal(mk[:, :, comp], ek)
    assert torch.equal(mv[:, :, comp], ev)
    assert torch.equal(mk[:, :, prot0], k[:, :, prot0])
    assert torch.equal(mk[:, :, hist:], k[:, :, hist:])
    assert (comp > int(prot0.max())).sum() > 0   # tokens after the last protected one exist (decode flushes)


def test_update_output_equals_materialize_plus_new_token() -> None:
    k, v = _kv(1024 + 50 + 1, seed=5)
    layer = MixedPrecisionLayer(_cfg())
    layer.update(k[:, :, :-1], v[:, :, :-1])
    before = layer.materialize()[0]
    out_k, _ = layer.update(k[:, :, -1:], v[:, :, -1:])
    assert torch.equal(out_k[:, :, :-1], before)
    assert torch.equal(out_k[:, :, -1:], k[:, :, -1:])


# --------------------------------------------------------------------------- #
# alignment and padding
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("p", [0.01, 0.02, 0.05, 0.10])
def test_channel_grouped_protection_is_group_aligned_with_zero_padding(p) -> None:
    k, v = _kv(2048 + 11, seed=6)
    layer = MixedPrecisionLayer(_cfg(p=p))
    layer.update(k, v)
    n_p = layer.protected_count
    assert n_p % G == 0 and (2048 - n_p) % G == 0
    assert layer.memory_report().padded_code_slots == 0
    assert abs(n_p - p * 2048) <= G
    assert abs(layer.effective_protected_fraction - n_p / 2048) < 1e-12


def test_token_grouped_keys_need_no_alignment() -> None:
    cfg = KVQuantConfig(
        key_bits=4, value_bits=4, group_size=G, residual_length=R,
        key_grouping="token", value_grouping="token",
        protected_fraction=0.02, saliency_method="key_l2",
    )
    k, v = _kv(1024, seed=7)
    layer = MixedPrecisionLayer(cfg)
    layer.update(k, v)
    assert layer.protected_count == 20          # round(0.02 * 1024), no multiple-of-G rounding
    ek, ev = (
        dequantize_asymmetric(quantize_asymmetric(k[:, :, _complement(1024, layer.protected_positions())], 3, G, 4)),
        dequantize_asymmetric(quantize_asymmetric(v[:, :, _complement(1024, layer.protected_positions())], 3, G, 4)),
    )
    mk, mv = layer.materialize()
    comp = _complement(1024, layer.protected_positions())
    assert torch.equal(mk[:, :, comp], ek) and torch.equal(mv[:, :, comp], ev)


def test_all_tokens_protected_edge_case_then_decode() -> None:
    """p so large that every eligible token is protected: the compressed stream starts empty."""
    k, v = _kv(R + R, seed=8)
    layer = MixedPrecisionLayer(_cfg(p=0.95))
    layer.update(k[:, :, :R], v[:, :, :R])
    assert layer.protected_count == R and layer._qk is None
    assert torch.equal(layer.materialize()[0], k[:, :, :R])

    layer.update(k[:, :, R:], v[:, :, R:])        # a full flush into the (previously empty) stream
    assert layer._qk is not None and layer._qk.seq_len == R
    mk, _ = layer.materialize()
    assert torch.equal(mk[:, :, :R], k[:, :, :R])               # protected prefix still exact
    ek, _ = _expected_compressed(_cfg(p=0.95), k, v, torch.arange(R, 2 * R))
    assert torch.equal(mk[:, :, R:], ek)


def test_short_prefill_below_one_residual_window_protects_nothing() -> None:
    k, v = _kv(R - 1, seed=9)
    layer = MixedPrecisionLayer(_cfg())
    layer.update(k, v)
    assert layer.protected_count == 0 and layer.residual_len == R - 1 and not layer.is_staged


# --------------------------------------------------------------------------- #
# memory: measured, hand-checked
# --------------------------------------------------------------------------- #
def test_real_bytes_match_hand_computation_including_protected_and_index() -> None:
    t = 2048
    k, v = _kv(t, seed=10)
    layer = MixedPrecisionLayer(_cfg(p=0.05))
    layer.update(k, v)
    r = layer.memory_report()

    n_p = layer.protected_count
    n_c = t - n_p
    assert n_p == 96 and n_c == 1952
    assert r.protected_fp16_bytes == 2 * B * H * n_p * D * 2
    assert r.index_bytes == 4 * n_p
    assert r.packed_payload_bytes == 2 * (B * H * n_c * D) // 2
    assert r.scale_bytes == 2 * (B * H * n_c * D // G) * 2
    assert r.zero_bytes == 2 * (B * H * n_c * D // G) * 2
    assert r.residual_fp16_bytes == 0 and r.padded_code_slots == 0
    assert r.total_bytes == storage_bytes(layer.persistent_tensors()), "no hidden persistent copies"


def test_protection_costs_the_predicted_extra_bytes_over_uniform() -> None:
    t = 2048
    k, v = _kv(t, seed=11)
    uni = MixedPrecisionLayer(_cfg(p=0.0))
    mix = MixedPrecisionLayer(_cfg(p=0.05))
    uni.update(k, v)
    mix.update(k, v)
    n_p = mix.protected_count

    ru, rm = uni.memory_report(), mix.memory_report()
    # protecting n_p tokens swaps their packed bytes + metadata for FP16 K/V + an index
    per_token_fp16 = 2 * B * H * D * 2
    per_token_comp = (2 * B * H * D // 2) + 2 * 2 * (B * H * D // G) * 2
    expected_extra = n_p * (per_token_fp16 - per_token_comp) + 4 * n_p
    assert rm.total_bytes - ru.total_bytes == expected_extra
    assert rm.reduction_fraction < ru.reduction_fraction


def test_inputs_are_never_aliased_or_pinned() -> None:
    k, v = _kv(1024 + 40, seed=12)
    layer = MixedPrecisionLayer(_cfg())
    layer.update(k, v)
    held = {t.untyped_storage().data_ptr() for t in layer.persistent_tensors()}
    assert k.untyped_storage().data_ptr() not in held
    assert v.untyped_storage().data_ptr() not in held
    k.zero_()   # mutating the caller's tensor must not corrupt the cache
    assert layer.materialize()[0].abs().sum() > 0


# --------------------------------------------------------------------------- #
# attention-based flow: staging and receive_scores
# --------------------------------------------------------------------------- #
def test_attention_methods_stage_the_prefill_until_scores_arrive() -> None:
    t = 1024 + 40
    k, v = _kv(t, seed=13)
    layer = MixedPrecisionLayer(_cfg(method="attention_sum"))
    out_k, _ = layer.update(k, v)
    assert torch.equal(out_k, k) and layer.is_staged and layer.seq_len == t
    assert layer.memory_report().other_bytes > 0

    with pytest.raises(RuntimeError, match="waiting for saliency scores"):
        layer.update(*_kv(1, seed=99))
    with pytest.raises(ValueError, match="expected 1064 scores"):
        layer.receive_scores(torch.zeros(t - 1))

    scores = torch.zeros(t)
    wanted = [3, 77, 500, 1000]
    scores[wanted] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    scores[1030] = 99.0                          # in the residual region: not eligible
    layer.receive_scores(scores)
    assert not layer.is_staged
    prot = layer.protected_positions().tolist()
    assert set(wanted) <= set(prot) and 1030 not in prot and len(prot) == 64
    assert prot == sorted(prot)

    held = {x.untyped_storage().data_ptr() for x in layer.persistent_tensors()}
    assert k.untyped_storage().data_ptr() not in held, "staged tensors must be released after finalize"
    with pytest.raises(RuntimeError, match="no prefill"):
        layer.receive_scores(scores)


def test_selection_depends_only_on_the_prefill_not_on_what_follows() -> None:
    """Query-blindness: the protected set is fixed before any later token exists."""
    t = 1024 + 20
    k, v = _kv(t + 200, seed=14)
    sets = []
    for tail_seed in (1, 2):
        layer = MixedPrecisionLayer(_cfg(method="key_l2"))
        layer.update(k[:, :, :t], v[:, :, :t])
        kt, vt = _kv(200, seed=tail_seed)
        for i in range(200):
            layer.update(kt[:, :, i : i + 1], vt[:, :, i : i + 1])
        sets.append(layer.protected_positions())
    assert torch.equal(sets[0], sets[1])


# --------------------------------------------------------------------------- #
# the random control
# --------------------------------------------------------------------------- #
def test_random_control_has_the_same_budget_as_saliency_and_is_seeded() -> None:
    k, v = _kv(1024 + 10, seed=15)

    def layer_for(method, seed=0, idx=0):
        l = MixedPrecisionLayer(_cfg(p=0.05, method=method, seed=seed), layer_idx=idx)
        l.update(k, v)
        return l

    sal, rnd, rnd2 = layer_for("key_l2"), layer_for("random"), layer_for("random")
    assert sal.protected_count == rnd.protected_count == 64
    assert sal.memory_report().total_bytes == rnd.memory_report().total_bytes   # budget-matched
    assert torch.equal(rnd.protected_positions(), rnd2.protected_positions())    # reproducible
    assert not torch.equal(rnd.protected_positions(), sal.protected_positions())
    assert not torch.equal(layer_for("random", seed=1).protected_positions(), rnd.protected_positions())
    assert not torch.equal(layer_for("random", idx=1).protected_positions(), rnd.protected_positions())
    assert int(rnd.protected_positions().max()) < 1024


# --------------------------------------------------------------------------- #
# robustness
# --------------------------------------------------------------------------- #
def test_batch_and_dtypes_and_int2_and_noncontiguous_inputs() -> None:
    kb, vb = _kv(1024 + 5, b=2, seed=16, dtype=torch.bfloat16)
    layer = MixedPrecisionLayer(_cfg(p=0.05, bits=2))
    layer.update(kb, vb)
    prot = layer.protected_positions()
    mk, _ = layer.materialize()
    assert mk.dtype == torch.bfloat16 and mk.shape == (2, H, 1029, D)
    assert torch.equal(mk[:, :, prot], kb[:, :, prot])           # both batch rows exact

    base = torch.randn(1, 1024 + 5, H, D, generator=torch.Generator().manual_seed(3)).half()
    kn, vn = base.transpose(1, 2), base.flip(1).transpose(1, 2)
    assert not kn.is_contiguous()
    l2 = MixedPrecisionLayer(_cfg())
    out, _ = l2.update(kn, vn)
    assert torch.equal(out, kn)
    p2 = l2.protected_positions()
    assert torch.equal(l2.materialize()[0][:, :, p2], kn[:, :, p2])


def test_reset_allows_an_identical_second_run() -> None:
    k, v = _kv(1024 + 33, seed=17)
    layer = MixedPrecisionLayer(_cfg())
    layer.update(k, v)
    a = layer.materialize()
    layer.reset()
    assert layer.seq_len == 0 and layer.persistent_tensors() == [] and layer.protected_count == 0
    layer.update(k, v)
    for x, y in zip(a, layer.materialize()):
        assert torch.equal(x, y)


def test_saliency_protection_changes_which_tokens_are_exact_not_the_budget() -> None:
    """Two different score vectors -> different exact tokens, identical bytes."""
    k, v = _kv(1024, seed=18)
    sizes, sets = [], []
    # The 63 non-spike slots are all ties and break toward the earliest tokens
    # (positions 0..62), so the spikes must sit outside that prefix to be informative.
    for hot in (300, 600):
        layer = MixedPrecisionLayer(_cfg(method="attention_sum"))
        layer.update(k, v)
        s = torch.zeros(1024)
        s[hot] = 5.0
        layer.receive_scores(s)
        sizes.append(layer.memory_report().total_bytes)
        sets.append(layer.protected_positions().tolist())
    assert sizes[0] == sizes[1]
    assert 300 in sets[0] and 600 not in sets[0] and 600 in sets[1] and 300 not in sets[1]
    assert sets[0] == list(range(63)) + [300]    # ties -> the earliest tokens fill the rest
    assert sets[1] == list(range(63)) + [600]
