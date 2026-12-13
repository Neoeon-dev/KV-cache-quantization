"""
Sink controls: pin or exclude the leading (attention-sink) tokens when choosing
protected tokens.

These exist to answer one question: when attention-based protection beats random
protection, is it because it finds the *needle*, or just because it protects the
attention sink, which random almost never does?  A fair answer needs the three
policies to protect the same number of tokens at the same byte cost, so the
budget-invariance tests below are the important ones.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.config import KVQuantConfig
from kv_quantization.mixed_precision import MixedPrecisionLayer
from kv_quantization.saliency import select_protected

B, H, D, G, R = 1, 2, 64, 32, 128
E, N = 640, 32


def _scores(sink_high: bool, seed: int = 0) -> torch.Tensor:
    s = torch.rand(E, generator=torch.Generator().manual_seed(seed))
    s[0] = 100.0 if sink_high else -1.0
    return s


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def test_pin_always_includes_the_sink_even_when_it_scores_lowest() -> None:
    s = _scores(sink_high=False)
    plain = select_protected(s, E, N, "attention_sum")
    pinned = select_protected(s, E, N, "attention_sum", pin=1)
    assert 0 not in plain.tolist() and 0 in pinned.tolist()
    # the other N-1 are the top scorers among tokens >= 1
    rest = [i for i in pinned.tolist() if i != 0]
    expected = torch.argsort(s[1:], descending=True, stable=True)[: N - 1] + 1
    assert rest == sorted(expected.tolist())


def test_exclude_never_selects_the_sink_even_when_it_scores_highest() -> None:
    s = _scores(sink_high=True)
    assert 0 in select_protected(s, E, N, "attention_sum").tolist()
    excl = select_protected(s, E, N, "attention_sum", exclude=1)
    assert 0 not in excl.tolist()
    expected = torch.argsort(s[1:], descending=True, stable=True)[:N] + 1
    assert excl.tolist() == sorted(expected.tolist())


@pytest.mark.parametrize("method", ["attention_sum", "key_l2", "random"])
@pytest.mark.parametrize("sink_high", [True, False])
def test_all_policies_protect_exactly_the_same_number_of_tokens(method, sink_high) -> None:
    s = _scores(sink_high)
    counts = []
    for kw in ({}, {"pin": 1}, {"exclude": 1}, {"pin": 3}, {"exclude": 3}):
        idx = select_protected(s, E, N, method, _gen(), **kw)
        assert idx.numel() == N and len(set(idx.tolist())) == N
        assert idx.tolist() == sorted(idx.tolist()) and int(idx.max()) < E
        counts.append(idx.numel())
    assert len(set(counts)) == 1


def test_pin_k_protects_the_first_k_tokens() -> None:
    idx = select_protected(_scores(False), E, N, "attention_sum", pin=3)
    assert idx.tolist()[:3] == [0, 1, 2] and idx.numel() == N


def test_pin_is_clamped_to_the_budget_and_can_fill_it_entirely() -> None:
    idx = select_protected(_scores(False), E, 4, "attention_sum", pin=10)
    assert idx.tolist() == [0, 1, 2, 3]


def test_random_with_exclude_never_picks_the_sink_but_plain_random_sometimes_does() -> None:
    hit_plain = hit_excl = 0
    for seed in range(300):
        hit_plain += 0 in select_protected(None, E, N, "random", _gen(seed)).tolist()
        hit_excl += 0 in select_protected(None, E, N, "random", _gen(seed), exclude=1).tolist()
    assert hit_excl == 0
    assert hit_plain > 0, "test has no power if plain random never selects token 0"


def test_random_with_pin_always_includes_the_sink_and_is_reproducible() -> None:
    a = select_protected(None, E, N, "random", _gen(5), pin=1)
    b = select_protected(None, E, N, "random", _gen(5), pin=1)
    assert 0 in a.tolist() and torch.equal(a, b) and a.numel() == N
    assert not torch.equal(a, select_protected(None, E, N, "random", _gen(6), pin=1))


def test_default_arguments_reproduce_the_original_behaviour() -> None:
    s = _scores(True, seed=3)
    manual = sorted((torch.argsort(s, descending=True, stable=True)[:N]).tolist())
    assert select_protected(s, E, N, "attention_sum").tolist() == manual
    assert select_protected(s, E, N, "attention_sum", pin=0, exclude=0).tolist() == manual


def test_invalid_sink_arguments_are_rejected() -> None:
    s = _scores(True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        select_protected(s, E, N, "attention_sum", pin=1, exclude=1)
    with pytest.raises(ValueError, match=">= 0"):
        select_protected(s, E, N, "attention_sum", pin=-1)
    with pytest.raises(ValueError, match="cannot choose"):
        select_protected(s, 10, 10, "attention_sum", exclude=1)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def test_config_validation_names_and_serialisation() -> None:
    base = KVQuantConfig.kivi(bits=2, group_size=G, residual_length=R, protected_fraction=0.05,
                              saliency_method="random")
    pin = KVQuantConfig.kivi(bits=2, group_size=G, residual_length=R, protected_fraction=0.05,
                             saliency_method="random", sink_policy="pin", sink_tokens=1)
    exc = KVQuantConfig.kivi(bits=2, group_size=G, residual_length=R, protected_fraction=0.05,
                             saliency_method="attention_sum", sink_policy="exclude", sink_tokens=2)
    assert base.name == "kivi-int2-g32-r128+p5-random"
    assert pin.name == "kivi-int2-g32-r128+p5-random+sink1"
    assert exc.name == "kivi-int2-g32-r128+p5-attention_sum-nosink2"
    assert pin.as_dict()["sink_policy"] == "pin" and pin.as_dict()["sink_tokens"] == 1
    assert base.as_dict()["sink_tokens"] is None

    with pytest.raises(ValueError, match="sink_policy must be"):
        KVQuantConfig.kivi(protected_fraction=0.05, sink_policy="bogus")
    with pytest.raises(ValueError, match="sink_tokens"):
        KVQuantConfig.kivi(protected_fraction=0.05, sink_policy="pin", sink_tokens=0)
    with pytest.raises(ValueError, match="only applies when protected_fraction"):
        KVQuantConfig.kivi(protected_fraction=0.0, sink_policy="pin")


# --------------------------------------------------------------------------- #
# the cache layer: same budget, same bytes, different tokens
# --------------------------------------------------------------------------- #
def _layer(method, policy, tokens=1):
    cfg = KVQuantConfig.kivi(bits=2, group_size=G, residual_length=R, protected_fraction=0.05,
                             saliency_method=method, sink_policy=policy, sink_tokens=tokens, seed=1)
    return MixedPrecisionLayer(cfg)


def _kv(t=E, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, H, t, D, generator=g).half(), torch.randn(B, H, t, D, generator=g).half()


def test_policies_cost_identical_bytes_and_keep_group_alignment() -> None:
    k, v = _kv()
    sizes, counts = [], []
    for policy in ("none", "pin", "exclude"):
        layer = _layer("attention_sum", policy)
        layer.update(k, v)
        layer.receive_scores(_scores(sink_high=(policy != "pin")))
        sizes.append(layer.memory_report().total_bytes)
        counts.append(layer.protected_count)
        assert layer.protected_count % G == 0 and layer.memory_report().padded_code_slots == 0
    assert len(set(sizes)) == 1 and len(set(counts)) == 1 and counts[0] == N


def test_layer_pin_and_exclude_change_only_whether_the_sink_is_exact() -> None:
    k, v = _kv(seed=4)
    results = {}
    for policy, sink_high in (("none", True), ("pin", False), ("exclude", True)):
        layer = _layer("attention_sum", policy)
        layer.update(k, v)
        layer.receive_scores(_scores(sink_high))
        results[policy] = layer
    assert 0 in results["none"].protected_positions().tolist()          # sink scored highest
    assert 0 in results["pin"].protected_positions().tolist()           # pinned despite lowest score
    assert 0 not in results["exclude"].protected_positions().tolist()   # excluded despite highest score

    for layer in results.values():                                      # protected tokens stay exact
        prot = layer.protected_positions()
        mk, mv = layer.materialize()
        assert torch.equal(mk[:, :, prot], k[:, :, prot]) and torch.equal(mv[:, :, prot], v[:, :, prot])


def test_random_control_with_pinned_sink_has_the_same_budget_as_plain_random() -> None:
    k, v = _kv(seed=5)
    plain, pinned = _layer("random", "none"), _layer("random", "pin")
    plain.update(k, v)
    pinned.update(k, v)   # hookless method: selection already happened inside update
    assert plain.protected_count == pinned.protected_count == N
    assert 0 in pinned.protected_positions().tolist()
    assert plain.memory_report().total_bytes == pinned.memory_report().total_bytes
