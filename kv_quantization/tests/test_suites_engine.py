"""
The shard engine against the model's own behaviour (tiny random Qwen2, no downloads).

The properties that make results trustworthy:
  * query-blocked attention is the SAME computation as plain SDPA (only the memory profile changes);
  * a cache compressed AFTER a dense prefill is bit-identical to compressing the dense K/V directly;
  * the greedy loop equals ``model.generate`` token for token;
  * ``copy.deepcopy`` of a compressed cache gives an independent, equal cache (LoCoMo answers every question of a
    conversation from a private copy of one prefilled history).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402

from kv_quantization.benchmark import parse_method  # noqa: E402
from kv_quantization.kivi_cache import QuantizedKVLayer  # noqa: E402
from kv_quantization.suites.engine import (  # noqa: E402
    block_prefill_attention, build_cache, forward, greedy, prefill_then_compress,
)

VOCAB, T = 512, 300


@pytest.fixture(scope="module")
def model():
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      pad_token_id=0, eos_token_id=None)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


def _ids(n=T, seed=1, batch=1):
    return torch.randint(1, VOCAB, (batch, n), generator=torch.Generator().manual_seed(seed))


class _Tok:
    eos_token_id = None

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


# --------------------------------------------------------------------------- #
# query-blocked attention
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query_chunk", [16, 50, 128])
def test_blocked_attention_equals_plain_attention(model, query_chunk) -> None:
    ids = _ids()
    with torch.inference_mode():
        ref = model(input_ids=ids).logits
        with block_prefill_attention(query_chunk):
            got = model(input_ids=ids).logits
    assert torch.allclose(got, ref, atol=2e-5, rtol=1e-4), (got - ref).abs().max().item()


def test_blocked_attention_also_matches_with_a_padding_mask(model) -> None:
    """A left-padded batch makes HF pass an explicit boolean mask: the mask-slicing branch must agree too."""
    ids = _ids(120, batch=2)
    mask = torch.ones_like(ids)
    ids[1, :9], mask[1, :9] = 0, 0
    with torch.inference_mode():
        ref = model(input_ids=ids, attention_mask=mask).logits
        with block_prefill_attention(32):
            got = model(input_ids=ids, attention_mask=mask).logits
    assert torch.allclose(got[0], ref[0], atol=2e-5, rtol=1e-4)
    assert torch.allclose(got[1, 9:], ref[1, 9:], atol=2e-5, rtol=1e-4)      # real tokens only; padded rows are undefined


def test_blocking_leaves_single_token_decode_alone_and_restores_sdpa_even_on_error(model) -> None:
    original = AttentionInterface._global_mapping["sdpa"]
    ids = _ids(80)
    with torch.inference_mode():
        cache_a, cache_b = DynamicCache(), DynamicCache()
        model(input_ids=ids, cache=cache_a)
        model(input_ids=ids, cache=cache_b)
        step = _ids(1, seed=9)
        ref = model(input_ids=step, cache=cache_a).logits
        with block_prefill_attention(16):
            got = model(input_ids=step, cache=cache_b).logits           # length 1 != key length: not blocked
    assert torch.equal(ref, got)
    assert AttentionInterface._global_mapping["sdpa"] is original

    with pytest.raises(RuntimeError, match="boom"):
        with block_prefill_attention(16):
            assert AttentionInterface._global_mapping["sdpa"] is not original
            raise RuntimeError("boom")
    assert AttentionInterface._global_mapping["sdpa"] is original


def test_eviction_built_under_blocked_attention_keeps_the_same_tokens_as_unblocked(model) -> None:
    import dataclasses

    from kv_quantization.hf_adapter import QuantizedHFCache
    from kv_quantization.hf_saliency import prefill_document

    spec = parse_method("snaphedge-b10-kivi4")
    cfg = dataclasses.replace(spec.config, debug_positions=True)
    ids = _ids()
    kept = []
    for blocked in (False, True):
        cache = QuantizedHFCache(model.config, cfg)
        if blocked:
            with block_prefill_attention(32):
                prefill_document(model, cache, ids, includes_question=True)
        else:
            prefill_document(model, cache, ids, includes_question=True)
        kept.append([l.engine.kept_positions for l in cache.layers])
    for a, b in zip(*kept):
        overlap = torch.isin(a, b).float().mean().item()
        assert overlap > 0.97, f"blocking changed which tokens survive ({overlap:.3f} overlap)"


# --------------------------------------------------------------------------- #
# dense prefill, then compress
# --------------------------------------------------------------------------- #
def _dense(model, ids, chunk=64):
    """
    The exact FP cache ``prefill_then_compress`` reads: chunks of ``chunk`` over everything but the last ``chunk``
    tokens, then ONE final chunk.  The boundaries must match, because different chunking changes floating-point
    accumulation slightly and so (rarely) which quantization code a value falls into.
    """
    cache = DynamicCache()
    split = max(0, ids.shape[1] - chunk)
    with torch.inference_mode():
        for piece in ids[:, :split].split(chunk, dim=1):
            forward(model, cache, piece)
        forward(model, cache, ids[:, split:])
    return cache


def test_post_prefill_compression_equals_compressing_the_dense_kv_directly(model) -> None:
    cfg = parse_method("kivi2").config
    ids = _ids(300)
    dense = _dense(model, ids, chunk=64)
    with torch.inference_mode():
        compact = prefill_then_compress(model, ids, cfg, chunk=64)
    for i, layer in enumerate(dense.layers):
        ref = QuantizedKVLayer(cfg)
        ref.update(layer.keys, layer.values)
        for a, b in zip(compact.layers[i].engine.materialize(), ref.materialize()):
            assert torch.equal(a, b), f"layer {i}"
    assert compact.get_seq_length() == 300


@pytest.mark.parametrize("name", ["kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random"])
def test_protected_tier_built_after_prefill_holds_exact_dense_kv(model, name) -> None:
    cfg = parse_method(name).config
    ids = _ids(300, seed=3)
    dense = _dense(model, ids, chunk=64)
    with torch.inference_mode():
        compact = prefill_then_compress(model, ids, cfg, chunk=64)
    for i, layer in enumerate(compact.layers):
        e = layer.engine
        assert not e.is_staged and e.protected_count > 0
        prot = e.protected_positions()
        mk, mv = e.materialize()
        assert torch.equal(mk[:, :, prot], dense.layers[i].keys[:, :, prot]), "protected keys must be the exact dense keys"
        assert torch.equal(mv[:, :, prot], dense.layers[i].values[:, :, prot])
        if "sinkkey" in name:
            assert 0 in prot.tolist(), "the sink is pinned"


def test_attention_scored_protection_is_deterministic_and_selects_by_the_final_chunk(model) -> None:
    cfg = parse_method("kivi2-p5-attention_sum").config
    ids = _ids(300, seed=4)
    with torch.inference_mode():
        a = prefill_then_compress(model, ids, cfg, chunk=64)
        b = prefill_then_compress(model, ids, cfg, chunk=64)
    for la, lb in zip(a.layers, b.layers):
        assert torch.equal(la.engine.protected_positions(), lb.engine.protected_positions())


# --------------------------------------------------------------------------- #
# build_cache: every route yields a usable cache of the right logical length
# --------------------------------------------------------------------------- #
ALL = ["fp", "kivi2-postprefill", "kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random", "int8", "kivi4",
       "kivi2", "snapkv-b10-kivi4", "snaphedge-b10-kivi4", "random-b10-kivi4", "sinkkey-b10-kivi4"]


@pytest.mark.parametrize("method", ALL)
def test_every_method_builds_a_cache_of_the_right_logical_length_and_decodes(model, method) -> None:
    ids = _ids(300, seed=5)
    with torch.inference_mode():
        cache, mode = build_cache(model, ids[:, :-1], method, seed=0, chunk=64, query_chunk=64)
        assert cache.get_seq_length() == 299
        text, _ = greedy(model, _Tok, cache, ids[:, -1:], 6)
    assert len(text.split()) == 6
    if method.startswith(("snapkv", "snaphedge", "random", "sinkkey")):
        assert mode == "single_pass_eviction_blocked_sdpa"
        assert cache.layers[0].engine.physical_len < 299, "eviction must delete tokens"
    elif method == "fp":
        assert mode == "chunk512" and isinstance(cache, DynamicCache)
    elif "postprefill" in method or "-p5-" in method:
        assert mode == "dense_chunk512_then_compress"
    else:
        assert mode == "chunk512"


def test_fp_route_is_exactly_a_normal_forward_pass(model) -> None:
    ids = _ids(200, seed=6)
    with torch.inference_mode():
        cache, _ = build_cache(model, ids[:, :-1], "fp", seed=0, chunk=64)
        got = forward(model, cache, ids[:, -1:])[:, -1]
        ref = model(input_ids=ids, use_cache=False).logits[:, -1]
    assert torch.allclose(got, ref, atol=2e-5, rtol=1e-4)


def test_streaming_and_post_prefill_quantization_are_different_computations(model) -> None:
    """They are not interchangeable labels: attention while reading is quantized vs exact."""
    ids = _ids(300, seed=7)
    with torch.inference_mode():
        stream, m1 = build_cache(model, ids[:, :-1], "kivi2", seed=0, chunk=64)
        post, m2 = build_cache(model, ids[:, :-1], "kivi2-postprefill", seed=0, chunk=64)
    assert (m1, m2) == ("chunk512", "dense_chunk512_then_compress")
    a, b = stream.layers[-1].engine.materialize()[0], post.layers[-1].engine.materialize()[0]
    assert a.shape == b.shape and not torch.equal(a, b)


# --------------------------------------------------------------------------- #
# greedy decoding
# --------------------------------------------------------------------------- #
def test_greedy_equals_model_generate_token_for_token(model) -> None:
    ids = _ids(150, seed=8)
    n = 12
    with torch.inference_mode():
        cache, _ = build_cache(model, ids[:, :-1], "fp", seed=0, chunk=64)
        text, tail = greedy(model, _Tok, cache, ids[:, -1:], n)
        out = model.generate(input_ids=ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    assert [int(t) for t in text.split()] == out[0, ids.shape[1]:].tolist()
    assert tail.shape == (1, 1) and int(tail) == int(text.split()[-1]), "the last sampled token stays pending"


def test_greedy_stops_at_eos_and_leaves_nothing_pending(model) -> None:
    ids = _ids(100, seed=9)
    with torch.inference_mode():
        cache, _ = build_cache(model, ids[:, :-1], "fp", seed=0, chunk=64)
        first = int(forward(model, copy.deepcopy(cache), ids[:, -1:])[:, -1].argmax())
    tok = SimpleNamespace(eos_token_id=first, decode=_Tok.decode)
    with torch.inference_mode():
        text, tail = greedy(model, tok, cache, ids[:, -1:], 8)
    assert text == "" and tail.shape == (1, 0)


# --------------------------------------------------------------------------- #
# copying a compressed cache (LoCoMo answers many questions from one prefilled history)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["fp", "kivi4", "kivi2-p5-sinkkey", "snaphedge-b10-kivi4", "sinkkey-b10-kivi4"])
def test_deepcopy_gives_an_independent_equal_cache(model, method) -> None:
    ids = _ids(300, seed=10)
    q1, q2 = _ids(9, seed=11), _ids(9, seed=12)
    with torch.inference_mode():
        base, _ = build_cache(model, ids, method, seed=0, question_visible=False, chunk=64, query_chunk=64)
        length = base.get_seq_length()
        snapshot = [t.clone() for t in (base.layers[0].keys, base.layers[0].values)] if method == "fp" else \
            [t.clone() for t in base.layers[0].engine.persistent_tensors()]

        ans1 = greedy(model, _Tok, copy.deepcopy(base), q1, 6)[0]
        ans2 = greedy(model, _Tok, copy.deepcopy(base), q2, 6)[0]
        again = greedy(model, _Tok, copy.deepcopy(base), q1, 6)[0]

    assert ans1 == again, "a fresh copy of the same cache gives the same answer"
    assert base.get_seq_length() == length, "answering must not grow the original"
    now = [base.layers[0].keys, base.layers[0].values] if method == "fp" else base.layers[0].engine.persistent_tensors()
    assert all(torch.equal(a, b) for a, b in zip(snapshot, now)), "the original cache's tensors were modified"
    assert ans1 or ans2
