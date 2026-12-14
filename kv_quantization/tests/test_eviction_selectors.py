"""
Our own selectors (random, randsink, keynorm, sinkkey) as EVICTION policies, next to SnapKV and SnapHedge.

They exist so the hybrid can be compared against exact budget-matched controls: same budget, same storage, same
byte count, a different rule for choosing the survivors.  The tests therefore check (1) each rule against an
independent computation, (2) that every rule costs identical bytes at the same budget, and (3) that they work
inside a real model, including plain ``generate`` with no attention hook.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from kv_quantization.config import OUR_EVICTIONS, KVQuantConfig
from kv_quantization.snaphedge_layer import SnapHedgeLayer, plan_eviction

H, D, T, W, G, R = 2, 64, 400, 32, 32, 64
OURS = ["random", "randsink", "keynorm", "sinkkey"]
ALL = ["snaphedge", "snapkv"] + OURS


def _kv(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, H, T, D, generator=g).half(), torch.randn(1, H, T, D, generator=g).half()


def _cfg(kind, bits=4, budget=0.25, p=0.0, method="key_l2", **kw):
    c = KVQuantConfig.snaphedge(budget=budget, bits=bits, group_size=G, residual_length=R, kind=kind,
                                protected_fraction=p, saliency_method=method, **kw)
    return dataclasses.replace(c, debug_positions=True)


def _layer(kind, seed=0, layer_idx=0, **kw):
    """Prefill one layer.  Attention-based kinds get synthetic scores; ours decide inside update()."""
    cfg = _cfg(kind, **kw)
    k, v = _kv(seed)
    layer = SnapHedgeLayer(cfg, layer_idx)
    layer.update(k, v)
    if layer.is_staged:
        g = torch.Generator().manual_seed(seed + 1)
        win = torch.rand(H, T, generator=g)
        pos = torch.arange(T).float()
        freqs = torch.outer(pos, 1.0 / (10000 ** (torch.arange(0, D, 2).float() / D)))
        emb = torch.cat([freqs, freqs], dim=-1)
        layer.receive_snaphedge(win, win * 3, emb.cos().expand(H, -1, -1), emb.sin().expand(H, -1, -1))
    return layer, k, v


def _hist(layer):
    return layer.kept_positions[:, :-W]


# --------------------------------------------------------------------------- #
# each rule against an independent computation
# --------------------------------------------------------------------------- #
def _expected_by_norm(k, b_hist, pin):
    norms = k[0, :, : T - W].float().norm(dim=-1)
    rows = []
    for h in range(H):
        s = norms[h].clone()
        if pin:
            s[:pin] = float("inf")
        rows.append(torch.sort(torch.argsort(s, descending=True, stable=True)[:b_hist]).values)
    return torch.stack(rows)


@pytest.mark.parametrize("kind, pin", [("keynorm", 0), ("sinkkey", 1)])
def test_key_norm_policies_keep_the_largest_norm_keys_per_head(kind, pin) -> None:
    layer, k, v = _layer(kind)
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, G, True)
    assert torch.equal(_hist(layer), _expected_by_norm(k, b_hist, pin))
    assert torch.equal(layer.kept_positions[:, -W:], torch.arange(T - W, T).expand(H, -1)), "the window is always kept"
    if pin:
        assert (_hist(layer)[:, 0] == 0).all(), "the sink is pinned in every head"
    assert not torch.equal(_hist(layer)[0], _hist(layer)[1]), "heads choose independently"


def test_sinkkey_equals_keynorm_plus_a_pinned_sink() -> None:
    plain = _hist(_layer("keynorm")[0])
    pinned = _hist(_layer("sinkkey")[0])
    for h in range(H):
        assert 0 in pinned[h].tolist()
        # pinning swaps in the sink for at most one token; everything else is the same top-norm set
        assert len(set(plain[h].tolist()) ^ set(pinned[h].tolist())) <= 2


@pytest.mark.parametrize("kind, pin", [("random", False), ("randsink", True)])
def test_random_policies_are_seeded_per_head_and_per_layer(kind, pin) -> None:
    a = _hist(_layer(kind, seed=0)[0])
    assert torch.equal(a, _hist(_layer(kind, seed=0)[0])), "reproducible"
    b, _ = plan_eviction(T, W, 0.25, 0.0, G, True)
    for h in range(H):
        row = a[h].tolist()
        assert row == sorted(set(row)) and len(row) == b and max(row) < T - W, "distinct, ascending, never inside the window"
    assert not torch.equal(a[0], a[1]), "heads draw independently"
    assert not torch.equal(a, _hist(_layer(kind, seed=0, layer_idx=1)[0])), "layers draw independently"
    assert not torch.equal(a, _hist(_layer(kind, seed=0, layer_idx=2)[0])), "layer 2 differs too, not just layer 1"
    other_seed = dataclasses.replace(_cfg(kind), seed=7)
    k, v = _kv(0)
    lay = SnapHedgeLayer(other_seed)
    lay.update(k, v)
    assert not torch.equal(a, _hist(lay)), "the config seed changes the draw"
    if pin:
        assert (a[:, 0] == 0).all()


def test_random_policy_ignores_the_content_of_the_keys() -> None:
    """Same seed, different K/V -> same survivors: the control must not secretly depend on the data."""
    a = _hist(_layer("random", seed=0)[0])
    b = _hist(_layer("random", seed=1)[0])
    assert torch.equal(a, b)


# --------------------------------------------------------------------------- #
# budget matching: the whole point of a control
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bits, p", [(16, 0.0), (4, 0.0), (2, 0.0), (4, 0.25)])
def test_every_policy_keeps_the_same_count_and_costs_the_same_bytes(bits, p) -> None:
    sizes, kept = {}, {}
    for kind in ALL:
        layer, *_ = _layer(kind, bits=bits, p=p, method="key_l2")
        sizes[kind] = layer.memory_report().total_bytes
        kept[kind] = (layer.physical_len, layer.protected_count)
    assert len(set(sizes.values())) == 1, sizes
    assert len(set(kept.values())) == 1, kept


@pytest.mark.parametrize("kind", OURS)
def test_our_policies_compose_with_the_protected_tier_and_the_storage(kind) -> None:
    layer, k, v = _layer(kind, bits=4, p=0.5, method="key_l2")
    assert layer.protected_count > 0 and layer.memory_report().index_bytes == 0
    mk, mv = layer.materialize()
    assert mk.shape[2] == layer.physical_len and torch.isfinite(mk).all()
    assert torch.equal(mk[:, :, -W:], k[:, :, T - W:]), "the observation window stays exact FP16"
    # protected tokens are exact copies of survivors
    pk = layer._pk
    assert pk is not None and pk.shape[2] == layer.protected_count


def test_fp16_survivors_under_our_policy_equal_the_per_head_gather_bit_for_bit() -> None:
    layer, k, v = _layer("sinkkey", bits=16)
    b_hist, _ = plan_eviction(T, W, 0.25, 0.0, 1, False)
    keep = _expected_by_norm(k, b_hist, 1)
    gi = keep.unsqueeze(-1).expand(-1, -1, D)
    exp = torch.cat([k[0].gather(1, gi).unsqueeze(0), k[:, :, T - W:]], dim=2)
    assert torch.equal(layer.materialize()[0], exp)


def test_our_policies_never_stage_and_need_no_scores() -> None:
    for kind in OURS:
        layer, *_ = _layer(kind)
        assert not layer.needs_scores and not layer.is_staged and layer.physical_len < layer.seq_len
    for kind in ("snaphedge", "snapkv"):
        assert SnapHedgeLayer(_cfg(kind)).needs_scores


def test_protected_tier_with_an_attention_score_is_rejected_for_hook_free_policies() -> None:
    for kind in OURS:
        with pytest.raises(ValueError, match="runs without the attention hook"):
            KVQuantConfig.snaphedge(kind=kind, protected_fraction=0.05, saliency_method="attention_sum")
    KVQuantConfig.snaphedge(kind="snaphedge", protected_fraction=0.05, saliency_method="attention_sum")   # fine


def test_config_names_and_exports() -> None:
    assert set(OUR_EVICTIONS) == set(OURS)
    assert KVQuantConfig.snaphedge(kind="sinkkey", budget=0.1).name == "sinkkey-b10+kivi-int4-g32-r64"
    assert KVQuantConfig.snaphedge(kind="random", budget=0.2, bits=16).name == "random-b20+fp16"
    assert KVQuantConfig.snaphedge(kind="keynorm").as_dict()["eviction"] == "keynorm"
    with pytest.raises(ValueError, match="eviction must be one of"):
        KVQuantConfig.snaphedge(kind="oracle")


# --------------------------------------------------------------------------- #
# inside a real model
# --------------------------------------------------------------------------- #
transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.hf_saliency import prefill_document  # noqa: E402
from kv_quantization.tests.test_snaphedge_hf import (  # noqa: E402
    CHUNKS, _keep_sets, _oracle_logits, ATOL, RTOL,
)

VOCAB, LAYERS = 512, 3


@pytest.fixture(scope="module")
def tiny():
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=128, intermediate_size=256, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      pad_token_id=0, eos_token_id=None)
    torch.manual_seed(0)
    return cfg, Qwen2ForCausalLM(cfg).eval()


def _ids(n, seed):
    return torch.randint(1, VOCAB, (1, n), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("kind", OURS)
def test_our_policies_match_the_per_head_mask_oracle_through_a_real_model(tiny, kind) -> None:
    cfg, model = tiny
    doc, qa = _ids(200, 3), _ids(sum(CHUNKS), 4)
    qc = dataclasses.replace(KVQuantConfig.snaphedge(budget=0.3, bits=16, group_size=32, residual_length=64, kind=kind),
                             debug_positions=True)
    cache = QuantizedHFCache(cfg, qc)
    prefill_document(model, cache, doc)                    # no attention hook runs for these policies
    assert all(l.engine.physical_len < 200 for l in cache.layers)

    oracle = _oracle_logits(model, torch.cat([doc, qa], 1), _keep_sets(cache), 200)[200:]
    got, i = [], 0
    with torch.inference_mode():
        for n in CHUNKS:
            got.append(model(input_ids=qa[:, i:i + n], cache=cache, use_cache=True).logits[0])
            i += n
    assert torch.allclose(torch.cat(got), oracle, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("kind", ["random", "sinkkey"])
def test_plain_generate_works_with_no_hook_and_equals_the_oracles_greedy_decoding(tiny, kind) -> None:
    """The point of hook-free policies: model.generate(prompt) alone compresses the prompt and decodes correctly."""
    cfg, model = tiny
    prompt = _ids(220, 5)
    qc = dataclasses.replace(KVQuantConfig.snaphedge(budget=0.3, bits=16, group_size=32, residual_length=64, kind=kind),
                             debug_positions=True)
    cache = QuantizedHFCache(cfg, qc)
    with torch.inference_mode():
        out = model.generate(input_ids=prompt, cache=cache, max_new_tokens=10, min_new_tokens=10,
                             do_sample=False, pad_token_id=0)
    assert all(not l.engine.is_staged and l.engine.physical_len < 220 for l in cache.layers)

    keep, seq, expect = _keep_sets(cache), prompt, []
    for _ in range(10):
        nxt = int(_oracle_logits(model, seq, keep, 220)[-1].argmax())
        expect.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]])], 1)
    assert out[0, 220:].tolist() == expect
