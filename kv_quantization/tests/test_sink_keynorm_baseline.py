"""
The hook-free baseline: pin the sink, fill the rest of the budget by key norm.

It must (1) protect the sink plus the largest-norm keys, (2) cost exactly the same
bytes as every other protected variant at the same fraction, so it is a fair baseline,
and (3) need no attention hook: it works with a plain ``model.generate``.
"""

from __future__ import annotations

import pytest
import torch

from kv_quantization.config import KVQuantConfig
from kv_quantization.mixed_precision import MixedPrecisionLayer
from kv_quantization.smoke import SCHEMES

B, H, D, G, R = 1, 2, 64, 32, 128
T = 640


def _kv(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, H, T, D, generator=g).half(), torch.randn(B, H, T, D, generator=g).half()


def test_preset_is_exactly_key_l2_with_the_sink_pinned() -> None:
    c = KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05)
    explicit = KVQuantConfig.kivi(bits=2, protected_fraction=0.05, saliency_method="key_l2",
                                  sink_policy="pin", sink_tokens=1)
    assert c == explicit
    assert c.name == "kivi-int2-g32-r128+p5-key_l2+sink1"
    assert c.saliency_method == "key_l2" and c.sink_policy == "pin" and c.sink_tokens == 1


def test_protects_the_sink_and_the_largest_norm_keys_and_nothing_else_needs_scores() -> None:
    k, v = _kv(1)
    planted = [37, 100, 222, 301, 450, 599]
    k[:, :, planted, :] *= 25.0                       # unmistakably the largest-norm keys

    layer = MixedPrecisionLayer(KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05))
    layer.update(k, v)

    assert not layer.is_staged, "key-norm selection must not wait for attention scores"
    prot = layer.protected_positions().tolist()
    assert 0 in prot and set(planted) <= set(prot)
    assert len(prot) == 32 and prot == sorted(prot)

    mk, mv = layer.materialize()                       # all protected tokens are exact FP16
    idx = torch.tensor(prot)
    assert torch.equal(mk[:, :, idx], k[:, :, idx]) and torch.equal(mv[:, :, idx], v[:, :, idx])


def test_it_is_byte_matched_to_every_other_protected_variant() -> None:
    k, v = _kv(2)
    sizes, counts = {}, {}
    variants = {
        "sink+keynorm": KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05),
        "keynorm": KVQuantConfig.kivi(bits=2, protected_fraction=0.05, saliency_method="key_l2"),
        "random": KVQuantConfig.kivi(bits=2, protected_fraction=0.05, saliency_method="random"),
        "random+sink": KVQuantConfig.kivi(bits=2, protected_fraction=0.05, saliency_method="random",
                                          sink_policy="pin"),
    }
    for name, cfg in variants.items():
        layer = MixedPrecisionLayer(cfg)
        layer.update(k, v)
        sizes[name] = layer.memory_report().total_bytes
        counts[name] = layer.protected_count
    assert len(set(sizes.values())) == 1, sizes
    assert set(counts.values()) == {32}


def test_selection_depends_only_on_the_prefill_keys() -> None:
    """Query-blind by construction: the same keys give the same set, whatever follows."""
    k, v = _kv(3)
    sets = []
    for tail_seed in (1, 2):
        layer = MixedPrecisionLayer(KVQuantConfig.sink_keynorm())
        layer.update(k, v)
        g = torch.Generator().manual_seed(tail_seed)
        for _ in range(40):
            layer.update(torch.randn(B, H, 1, D, generator=g).half(), torch.randn(B, H, 1, D, generator=g).half())
        sets.append(layer.protected_positions())
    assert torch.equal(sets[0], sets[1])


def test_registered_as_hookless_smoke_schemes() -> None:
    assert SCHEMES["kivi2-sinkkey5"] == KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05)
    cfg = SCHEMES["kivi2-random5"]
    assert cfg.saliency_method == "random" and cfg.protected_fraction == 0.05
    # every protected scheme offered to the plain-generate CLI must be hook-free
    from kv_quantization.config import ATTENTION_METHODS

    assert all(c is None or c.saliency_method not in ATTENTION_METHODS or c.protected_fraction == 0
               for c in SCHEMES.values())


def test_works_through_plain_generate_on_a_real_transformers_model() -> None:
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from kv_quantization.hf_adapter import QuantizedHFCache

    cfg = Qwen2Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      pad_token_id=0, eos_token_id=None)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).eval()
    qc = KVQuantConfig.sink_keynorm(bits=2, group_size=32, residual_length=64, protected_fraction=0.1)

    ids = torch.randint(1, 512, (1, 200), generator=torch.Generator().manual_seed(1))
    outs = []
    for _ in range(2):
        cache = QuantizedHFCache(cfg, qc)
        with torch.inference_mode():            # plain generate: no hook, no prefill_document
            outs.append(model.generate(input_ids=ids, cache=cache, max_new_tokens=12, min_new_tokens=12,
                                       do_sample=False, pad_token_id=0))
        for layer in cache.layers:
            e = layer.engine
            assert not e.is_staged and e.protected_count > 0
            assert 0 in e.protected_positions().tolist(), "the sink must be protected in every layer"
    assert torch.equal(outs[0], outs[1]) and outs[0].shape == (1, 212)
