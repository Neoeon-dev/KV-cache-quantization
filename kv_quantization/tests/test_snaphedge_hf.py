"""
The SnapHedge hybrid cache inside a real Transformers model.

The decisive test is the ORACLE comparison.  It uses none of the cache or mask code under test:

    one ordinary forward pass over  doc + question + answer, with attention wrapped so that, in every layer
    and for every query head, tokens AFTER the document may attend only to the document tokens that head's KV
    head kept (plus all later tokens, causally).

If positions (RoPE), the causal mask (``kv_offset``), the logical-vs-physical length bookkeeping and the
per-head gather are all right, feeding the same tokens through the evicted cache -- in a multi-token chunk, then
token by token, then as a second "turn" -- must give the same logits.
"""

from __future__ import annotations

import copy
import dataclasses
from contextlib import contextmanager

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.hf_saliency import prefill_document  # noqa: E402
from kv_quantization.snaphedge_nh_global import undo_rope  # noqa: E402

VOCAB, LAYERS, HQ, HKV, HIDDEN = 512, 3, 4, 2, 128
D = HIDDEN // HQ            # 32
GQA = HQ // HKV
T, W = 200, 32
ATOL, RTOL = 2e-4, 1e-3


@pytest.fixture(scope="module")
def cfg() -> Qwen2Config:
    return Qwen2Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=256, num_hidden_layers=LAYERS,
                       num_attention_heads=HQ, num_key_value_heads=HKV, max_position_embeddings=1024,
                       pad_token_id=0, eos_token_id=None)


@pytest.fixture(scope="module")
def model(cfg):
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def eager_model(cfg, model):
    m = Qwen2ForCausalLM._from_config(copy.deepcopy(cfg), attn_implementation="eager").eval()
    m.load_state_dict(model.state_dict())
    return m


def _ids(n, seed=1):
    return torch.randint(1, VOCAB, (1, n), generator=torch.Generator().manual_seed(seed))


def _qc(budget=0.3, bits=16, kind="snaphedge", **kw) -> KVQuantConfig:
    c = KVQuantConfig.snaphedge(budget=budget, bits=bits, group_size=32, residual_length=64, kind=kind, **kw)
    return dataclasses.replace(c, debug_positions=True)


def _prefilled(model, cfg, qc, doc):
    cache = QuantizedHFCache(cfg, qc)
    prefill_document(model, cache, doc)
    return cache


@contextmanager
def _oracle_attention(keep_sets: list[torch.Tensor], doc_len: int):
    """Replace sdpa by an explicit per-layer, per-head mask: later tokens see only each head's kept doc tokens."""
    original = AttentionInterface._global_mapping["sdpa"]

    def wrapper(module, query, key, value, attention_mask, *args, **kwargs):
        q_len, k_len = query.shape[2], key.shape[2]
        mask = torch.tril(torch.ones(q_len, k_len, dtype=torch.bool)).unsqueeze(0).repeat(HQ, 1, 1).unsqueeze(0)
        kept = keep_sets[module.layer_idx]                                  # [H_kv, B] original positions
        for hq in range(HQ):
            visible = torch.zeros(doc_len, dtype=torch.bool)
            visible[kept[hq // GQA]] = True
            mask[0, hq, doc_len:, :doc_len] &= visible[None, :]
        return original(module, query, key, value, mask, *args, **kwargs)

    AttentionInterface._global_mapping["sdpa"] = wrapper
    try:
        yield
    finally:
        AttentionInterface._global_mapping["sdpa"] = original


def _oracle_logits(model, ids_full, keep_sets, doc_len):
    with _oracle_attention(keep_sets, doc_len), torch.inference_mode():
        return model(input_ids=ids_full, use_cache=False).logits[0]


def _keep_sets(cache):
    return [layer.engine.kept_positions for layer in cache.layers]


# --------------------------------------------------------------------------- #
# the scores computed through the real model
# --------------------------------------------------------------------------- #
def _spy(cache):
    seen: dict[int, dict] = {}
    for i, layer in enumerate(cache.layers):
        orig = layer.engine.receive_snaphedge

        def spy(win, tot, cos, sin, _orig=orig, _i=i, _eng=layer.engine):
            seen[_i] = dict(win=win.clone(), tot=None if tot is None else tot.clone(),
                            cos=None if cos is None else cos.clone(), sin=None if sin is None else sin.clone(),
                            keys=_eng._staged[0].clone())
            _orig(win, tot, cos, sin)

        layer.engine.receive_snaphedge = spy
    return seen


def test_scores_match_eager_full_attention_for_every_layer_and_kv_head(model, eager_model, cfg) -> None:
    doc = _ids(T)
    cache = QuantizedHFCache(cfg, _qc())
    seen = _spy(cache)
    prefill_document(model, cache, doc)

    with torch.inference_mode():
        att = eager_model(input_ids=doc, output_attentions=True, use_cache=False).attentions
    assert sorted(seen) == list(range(LAYERS))
    for l in range(LAYERS):
        a = att[l][0].reshape(HKV, GQA, T, T)                    # head = kv * G + g
        assert torch.allclose(seen[l]["tot"], a.sum(dim=(1, 2)), atol=1e-4, rtol=1e-4), f"total, layer {l}"
        assert torch.allclose(seen[l]["win"], a[:, :, T - W:, :].sum(dim=(1, 2)), atol=1e-4, rtol=1e-4), f"window, layer {l}"


def test_the_rope_tables_undo_the_models_own_rotation_exactly(model, cfg) -> None:
    """Novelty compares keys with RoPE removed; the tables must be the model's own."""
    doc = _ids(T, seed=2)
    cache = QuantizedHFCache(cfg, _qc())
    seen = _spy(cache)
    prefill_document(model, cache, doc)

    layer0 = model.model.layers[0]
    with torch.inference_mode():
        h = layer0.input_layernorm(model.model.embed_tokens(doc))
        k_pre = layer0.self_attn.k_proj(h).view(1, T, HKV, D).transpose(1, 2)[0]     # [H_kv, T, D], before RoPE
    s = seen[0]
    assert s["cos"].shape == (HKV, T, D)
    assert torch.allclose(undo_rope(s["keys"][0], s["cos"], s["sin"]), k_pre, atol=1e-5)


# --------------------------------------------------------------------------- #
# the oracle
# --------------------------------------------------------------------------- #
CHUNKS = [11, 1, 1, 1, 1, 1, 9, 1, 1, 1, 4, 1, 1]          # question, decode steps, a second turn, ...


@pytest.mark.parametrize("kind", ["snaphedge", "snapkv"])
def test_evicted_cache_matches_the_explicit_per_head_mask_oracle_in_chunks_and_decode_steps(model, cfg, kind) -> None:
    doc, qa = _ids(T, seed=3), _ids(sum(CHUNKS), seed=4)
    cache = _prefilled(model, cfg, _qc(kind=kind), doc)
    assert all(l.engine.physical_len < T for l in cache.layers), "this test needs real eviction"
    assert len({l.engine.physical_len for l in cache.layers}) == 1, "one mask serves all layers only if they keep equally many"

    oracle = _oracle_logits(model, torch.cat([doc, qa], dim=1), _keep_sets(cache), T)[T:]

    got, i = [], 0
    with torch.inference_mode():
        for n in CHUNKS:
            got.append(model(input_ids=qa[:, i : i + n], cache=cache, use_cache=True).logits[0])
            i += n
            assert cache.get_seq_length() == T + i, "the logical length must keep counting from the ORIGINAL prompt"
    got = torch.cat(got)
    assert got.shape == oracle.shape
    worst = (got - oracle).abs().max().item()
    assert torch.allclose(got, oracle, atol=ATOL, rtol=RTOL), f"max |diff| = {worst:.3e}"


def test_a_cache_that_forgets_the_offset_or_the_logical_length_fails_the_oracle(model, cfg, monkeypatch) -> None:
    """The oracle must be able to fail: break each of the two mechanisms and require a mismatch."""
    from kv_quantization.kivi_cache import QuantizedKVLayer

    doc, qa = _ids(T, seed=3), _ids(11, seed=4)
    ref_cache = _prefilled(model, cfg, _qc(), doc)
    oracle = _oracle_logits(model, torch.cat([doc, qa], dim=1), _keep_sets(ref_cache), T)[T:]

    def run(patch=None):
        c = _prefilled(model, cfg, _qc(), doc)
        if patch:
            patch()
        with torch.inference_mode():
            return model(input_ids=qa, cache=c, use_cache=True).logits[0]

    assert torch.allclose(run(), oracle, atol=ATOL, rtol=RTOL)                       # sanity: unbroken passes

    monkeypatch.setattr(QuantizedKVLayer, "mask_sizes", lambda self, q: (self.physical_len + q, 0))
    assert not torch.allclose(run(), oracle, atol=ATOL, rtol=RTOL), "offset 0 must break the in-chunk causal mask"
    monkeypatch.undo()

    monkeypatch.setattr(QuantizedKVLayer, "seq_len", property(lambda self: self.physical_len))
    assert not torch.allclose(run(), oracle, atol=ATOL, rtol=RTOL), "physical length as the position must break RoPE"


def test_greedy_generation_from_the_evicted_cache_equals_greedy_decoding_under_the_oracle(model, cfg) -> None:
    doc, question = _ids(T, seed=5), _ids(11, seed=6)
    cache = _prefilled(model, cfg, _qc(), doc)
    keep = _keep_sets(cache)
    n_new = 12

    with torch.inference_mode():
        out = model.generate(input_ids=torch.cat([doc, question], 1), cache=cache, max_new_tokens=n_new,
                             min_new_tokens=n_new, do_sample=False, pad_token_id=0)
    generated = out[0, T + 11:].tolist()

    seq = torch.cat([doc, question], 1)
    expect = []
    for _ in range(n_new):
        nxt = int(_oracle_logits(model, seq, keep, T)[-1].argmax())
        expect.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]])], 1)
    assert generated == expect
    assert cache.get_seq_length() == T + 11 + n_new - 1


# --------------------------------------------------------------------------- #
# storage precision, protection, query-blindness
# --------------------------------------------------------------------------- #
def _chunked_logits(model, cache, qa):
    out, i = [], 0
    with torch.inference_mode():
        for n in CHUNKS:
            out.append(model(input_ids=qa[:, i : i + n], cache=cache, use_cache=True).logits[0])
            i += n
    return torch.cat(out)


def test_quantizing_the_survivors_adds_error_that_grows_as_bits_shrink(model, cfg) -> None:
    doc, qa = _ids(T, seed=7), _ids(sum(CHUNKS), seed=8)
    ref = _chunked_logits(model, _prefilled(model, cfg, _qc(bits=16), doc), qa)
    err = {}
    for bits in (8, 4, 2):
        qc = _qc(bits=bits) if bits != 8 else dataclasses.replace(
            KVQuantConfig.int8(group_size=D), eviction="snaphedge", keep_budget=0.3, debug_positions=True)
        got = _chunked_logits(model, _prefilled(model, cfg, qc, doc), qa)
        assert torch.isfinite(got).all()
        err[bits] = (got - ref).abs().mean().item()
    assert 0 < err[8] < err[4] < err[2], err


def test_selection_depends_on_the_survivor_count_but_not_on_the_bit_width_or_the_question(model, cfg) -> None:
    """
    Which tokens survive is a function of the prefill and of HOW MANY are kept.  The count itself depends on
    the storage only through group alignment (FP16: 28 survivors; INT stream rounded to whole groups: 32), so
    INT4 and INT2 -- same plan -- must keep exactly the same tokens, while FP16 legitimately keeps fewer.
    """
    doc = _ids(T, seed=9)
    kept = {}
    for name, qc in (("fp16", _qc(bits=16)), ("int4", _qc(bits=4)), ("int2", _qc(bits=2))):
        cache = _prefilled(model, cfg, qc, doc)
        before = _keep_sets(cache)
        with torch.inference_mode():                                  # a question arrives AFTER compression
            model(input_ids=_ids(11, seed=int(torch.randint(0, 99, (1,)))), cache=cache, use_cache=True)
        assert all(torch.equal(a, b) for a, b in zip(before, _keep_sets(cache))), "the question must not change the selection"
        kept[name] = before
    for a, b in zip(kept["int4"], kept["int2"]):
        assert torch.equal(a, b), "same survivor count -> same survivors, whatever the bit width"
    assert kept["fp16"][0].shape[1] < kept["int4"][0].shape[1], "alignment rounds the INT stream up, so FP16 keeps fewer"


def test_protected_tier_inside_the_hybrid_runs_and_costs_the_predicted_bytes(model, cfg) -> None:
    doc, qa = _ids(T, seed=10), _ids(sum(CHUNKS), seed=11)
    plain = _prefilled(model, cfg, _qc(bits=4), doc)
    prot = _prefilled(model, cfg, _qc(bits=4, protected_fraction=0.5, saliency_method="attention_sum"), doc)
    assert prot.memory_report().protected_fp16_bytes > 0 and plain.memory_report().protected_fp16_bytes == 0
    for c in (plain, prot):
        got = _chunked_logits(model, c, qa)
        assert torch.isfinite(got).all()
        r = c.memory_report()
        assert r.index_bytes == 0 and r.padded_code_slots == 0
        assert r.total_bytes == sum(l.engine.memory_report().total_bytes for l in c.layers)


def test_cache_bytes_reflect_the_eviction(model, cfg) -> None:
    doc = _ids(T, seed=12)
    full = _prefilled(model, cfg, KVQuantConfig.kivi(bits=16 if False else 4, group_size=32, residual_length=64), doc)
    ev = _prefilled(model, cfg, _qc(bits=4), doc)
    rf, re_ = full.memory_report(), ev.memory_report()
    assert rf.fp16_reference_bytes == re_.fp16_reference_bytes, "same prompt -> same FP16 reference"
    assert re_.total_bytes < rf.total_bytes
    assert re_.reduction_fraction > rf.reduction_fraction
