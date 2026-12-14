"""
Prefill a prompt into a cache and decode from it, for every method the shard runner compares.

Three prefill routes (chosen by ``methods.resolve_method``):

``chunk512``
    The prompt is fed 512 tokens at a time into the final cache (``DynamicCache`` for FP, a streaming
    ``QuantizedHFCache`` otherwise).  Attention over earlier chunks reads the cache, so quantized methods attend to
    already-quantized keys while the prompt is still being read.

``dense_chunk512_then_compress``
    The prompt is read into an exact FP16 cache in 512-token chunks; only afterwards is it compressed.  Attention while
    reading is therefore exact.  Protected-tier methods use this route: the protected tokens are chosen from the
    finished prompt, scored by the final chunk's attention (the last ``score_window`` queries).

``single_pass_eviction_blocked_sdpa``
    Eviction (SnapKV / SnapHedge and our selectors) needs the whole prompt in ONE forward pass, so the attention
    function is wrapped to compute the SDPA output in query blocks (the score matrix stays ``block x T``, not
    ``T x T``) while the saliency hook still sees the full queries and keys.

``greedy`` decodes without sampling; the last sampled token is returned as ``pending`` semantics from the team's code.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import torch
from transformers import DynamicCache
from transformers.modeling_utils import AttentionInterface

from kv_quantization.config import ATTENTION_METHODS
from kv_quantization.hf_adapter import QuantizedHFCache
from kv_quantization.hf_saliency import prefill_document, saliency_scoring
from kv_quantization.saliency import compute_scores
from kv_quantization.suites.methods import resolve_method

__all__ = [
    "CHUNK", "ATTENTION_QUERY_CHUNK", "FinalWindowScores", "forward", "prefill_then_compress",
    "block_prefill_attention", "build_cache", "greedy",
]

CHUNK = 512
ATTENTION_QUERY_CHUNK = 256


class FinalWindowScores:
    """Recorder that scores each layer from the LAST ``score_window`` queries of the chunk it is shown."""

    def __init__(self, config) -> None:
        self.config = config
        self.scores: dict[int, torch.Tensor] = {}
        self.model = None                      # filled in by saliency_scoring()

    def observe(self, layer_idx, query, key, mask, scaling) -> None:
        query = query[:, :, -self.config.score_window:, :]
        if mask is not None:
            mask = mask[..., -query.shape[-2]:, : key.shape[-2]]
        self.scores[layer_idx] = compute_scores(self.config.saliency_method, key, query, scaling, mask)


def forward(model, cache, ids):
    """One forward pass that only materialises the last position's logits."""
    return model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1).logits


def prefill_then_compress(model, prefix, config, chunk: int = CHUNK):
    """Read ``prefix`` into an exact FP cache in ``chunk``-token pieces, then compress it into a ``QuantizedHFCache``."""
    dense = DynamicCache()
    split = max(0, prefix.shape[1] - chunk)
    if split:
        for piece in prefix[:, :split].split(chunk, dim=1):
            forward(model, dense, piece)

    scores: dict[int, torch.Tensor] = {}
    if config.protected_fraction > 0 and config.saliency_method in ATTENTION_METHODS:
        recorder = FinalWindowScores(config)
        with saliency_scoring(model, recorder):
            forward(model, dense, prefix[:, split:])
        scores = recorder.scores
        if len(scores) != len(dense.layers):
            raise RuntimeError("The final prefill chunk did not yield scores for every layer.")
    else:
        forward(model, dense, prefix[:, split:])

    compact = QuantizedHFCache(model.config, config)
    for i, layer in enumerate(dense.layers):
        compact.update(layer.keys, layer.values, i)
        if i in scores:
            compact.layers[i].engine.receive_scores(scores[i])
    return compact


@contextmanager
def block_prefill_attention(query_chunk: int = ATTENTION_QUERY_CHUNK):
    """
    Compute square causal self-attention in query blocks: the score matrix stays ``query_chunk x T`` instead of
    ``T x T``.  The wrapped function still receives the full query and key tensors from the model, so a saliency hook
    installed INSIDE this context (``prefill_document``) scores from the whole prompt.  Output is mathematically the
    same as unblocked SDPA (tested).
    """
    mapping = AttentionInterface._global_mapping
    original = mapping["sdpa"]

    def blocked(module, query, key, value, attention_mask, **kwargs):
        length = query.shape[2]
        if length <= query_chunk or length != key.shape[2]:
            return original(module, query, key, value, attention_mask, **kwargs)

        outputs = []
        kwargs["is_causal"] = False                       # each block supplies a mask in absolute positions
        for start in range(0, length, query_chunk):
            end = min(start + query_chunk, length)
            if attention_mask is None:
                q_positions = torch.arange(start, end, device=query.device)
                k_positions = torch.arange(end, device=query.device)
                mask = k_positions[None, :] <= q_positions[:, None]
            else:
                # square causal self-attention: keep the model's mask, drop the keys beyond this block
                mask = attention_mask[..., start:end, :end]
            output, _ = original(module, query[:, :, start:end], key[:, :, :end], value[:, :, :end], mask, **kwargs)
            outputs.append(output)
        return torch.cat(outputs, dim=1), None

    mapping["sdpa"] = blocked
    try:
        yield
    finally:
        mapping["sdpa"] = original


def build_cache(model, prefix, method: str, seed: int, *, question_visible: bool = True,
                chunk: int = CHUNK, query_chunk: int = ATTENTION_QUERY_CHUNK):
    """
    Prefill ``prefix`` (``[1, T]`` token ids) into the cache for ``method`` and return ``(cache, mode)``.

    ``question_visible`` is only a LABEL passed to the saliency bookkeeping: True when the prefix already contains the
    question (LongBench), False when the question will arrive after compression (LoCoMo).
    """
    resolved = resolve_method(method)
    config = None if resolved.config is None else replace(resolved.config, seed=seed)

    if resolved.mode == "single_pass_eviction_blocked_sdpa":
        cache = QuantizedHFCache(model.config, config)
        with block_prefill_attention(query_chunk):
            prefill_document(model, cache, prefix, includes_question=question_visible)
        return cache, resolved.mode
    if resolved.mode == "dense_chunk512_then_compress":
        return prefill_then_compress(model, prefix, config, chunk), resolved.mode

    cache = DynamicCache() if config is None else QuantizedHFCache(model.config, config)
    for piece in prefix.split(chunk, dim=1):
        forward(model, cache, piece)
    return cache, resolved.mode


def greedy(model, tokenizer, cache, pending, max_new: int):
    """
    Greedy decoding from ``pending`` (``[1, n]`` tokens not yet in the cache).  Returns ``(text, tail)``;
    ``tail`` is the last sampled token (not yet in the cache) so a follow-up turn could process it first.
    """
    stop = model.generation_config.eos_token_id
    stop = {stop} if isinstance(stop, int) else set(stop or [])
    if tokenizer.eos_token_id is not None:
        stop.add(tokenizer.eos_token_id)
    ids: list[int] = []
    tail = pending[:, :0]
    for _ in range(max_new):
        nxt = forward(model, cache, pending)[:, -1].argmax(dim=-1, keepdim=True)
        token = int(nxt.item())
        if token in stop:
            tail = pending[:, :0]
            break
        ids.append(token)
        pending = tail = nxt
    return tokenizer.decode(ids, skip_special_tokens=True), tail
