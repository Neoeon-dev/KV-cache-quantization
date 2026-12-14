"""
Which cache methods a shard compares, and how each one is prefilled.

``TEAM_METHODS`` is exactly the ten the team's Colab kit compared, so shard results stay comparable with theirs.
``MERGED_METHODS`` is a different, eviction-focused comparison: FP, KIVI-4, the two attention-based evictions and this
repo's own selectors (random / randsink / key-norm / sink+key-norm) as budget-matched controls, plus the hybrid with a
protected tier.  It is NOT a superset of the team's ten, so run it as a second pass if you want both.

``kivi2-postprefill`` is INT2 quantization applied AFTER a dense prefill (the model attends to exact K/V while
reading the prompt, and only the stored cache is compressed).  The others that quantize while reading are the
streaming, chunk-by-chunk KIVI; protected-tier variants always use the post-prefill route because the protected
tokens are chosen from the finished prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

from kv_quantization.benchmark import parse_method
from kv_quantization.config import KVQuantConfig

__all__ = ["TEAM_METHODS", "MERGED_METHODS", "QUICK_METHODS", "METHOD_SETS", "ResolvedMethod", "resolve_method"]

TEAM_METHODS: list[str] = [
    "fp", "kivi2-postprefill", "kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random",
    "int8", "kivi4", "kivi2", "snapkv-b10-kivi4", "snaphedge-b10-kivi4",
]

MERGED_METHODS: list[str] = [
    "fp", "kivi4",
    "snapkv-b10-kivi4", "snaphedge-b10-kivi4",
    "random-b10-kivi4", "randsink-b10-kivi4", "keynorm-b10-kivi4", "sinkkey-b10-kivi4",
    "snaphedge-b10-kivi4-p5-random", "snaphedge-b10-kivi4-p5-sinkkey",
]

QUICK_METHODS: list[str] = ["fp", "kivi4", "snaphedge-b10-kivi4"]

METHOD_SETS: dict[str, list[str]] = {"team10": TEAM_METHODS, "merged": MERGED_METHODS, "quick": QUICK_METHODS}

PREFILL_MODES = ("chunk512", "dense_chunk512_then_compress", "single_pass_eviction_blocked_sdpa")


@dataclass(frozen=True)
class ResolvedMethod:
    label: str
    config: KVQuantConfig | None      # None = uncompressed reference cache
    mode: str                         # one of PREFILL_MODES (the cache type for ``fp`` is chunk512 on a DynamicCache)


def resolve_method(label: str) -> ResolvedMethod:
    """Parse a method label and decide how its cache is built from the prompt."""
    postprefill = label == "kivi2-postprefill"
    config = parse_method("kivi2" if postprefill else label).config
    if config is None:
        return ResolvedMethod(label, None, "chunk512")
    if config.eviction != "none":
        return ResolvedMethod(label, config, "single_pass_eviction_blocked_sdpa")
    if postprefill or config.protected_fraction > 0:
        return ResolvedMethod(label, config, "dense_chunk512_then_compress")
    return ResolvedMethod(label, config, "chunk512")
