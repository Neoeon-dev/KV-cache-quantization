"""
Print the exact KV-cache arithmetic for candidate checkpoints.

This downloads only ``config.json`` (a few kB) -- no model weights -- so it is
safe to run before anyone commits to a checkpoint or to a GPU rental.

Usage:
    python scripts/model_kv_profile.py
    python scripts/model_kv_profile.py --models Qwen/Qwen2.5-3B-Instruct
    python scripts/model_kv_profile.py --vram-gib 16

Why this exists: the team plan says "pick a 1-3B instruct model", but the KV
cache size depends on ``num_key_value_heads``, not on parameter count.  Two 3B
models can differ by 4x in cache size because of grouped-query attention, which
changes both what is runnable and how much there is to save.  Decide with
numbers, not with parameter counts.
"""

from __future__ import annotations

import argparse
import sys

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]

CONTEXTS = [8192, 16384, 32768]

GIB = 1024**3
MIB = 1024**2


def kv_bytes(
    batch: int,
    num_layers: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> int:
    """2 * B * L * H_kv * T * D * bytes_per_element."""
    return 2 * batch * num_layers * num_kv_heads * seq_len * head_dim * bytes_per_element


def describe(model_id: str, batch: int, vram_gib: float | None) -> None:
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(model_id)
    except Exception as exc:  # noqa: BLE001 - we want the reason, not a traceback
        print(f"\n### {model_id}\n  SKIPPED: {type(exc).__name__}: {exc}")
        print("  (gated checkpoints need `huggingface-cli login` and an accepted licence)")
        return

    num_layers = getattr(cfg, "num_hidden_layers", None)
    num_q_heads = getattr(cfg, "num_attention_heads", None)
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) or num_q_heads
    hidden = getattr(cfg, "hidden_size", None)
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None and hidden and num_q_heads:
        head_dim = hidden // num_q_heads
    max_pos = getattr(cfg, "max_position_embeddings", None)

    print(f"\n### {model_id}")
    print(f"  architecture          : {getattr(cfg, 'model_type', '?')}")
    print(f"  num_hidden_layers     : {num_layers}")
    print(f"  num_attention_heads   : {num_q_heads}  (query heads)")
    print(f"  num_key_value_heads   : {num_kv_heads}  (KV heads)")
    gqa = (num_q_heads // num_kv_heads) if (num_q_heads and num_kv_heads) else "?"
    print(f"  GQA group size        : {gqa} query heads share one KV head")
    print(f"  head_dim              : {head_dim}")
    print(f"  max_position_embeddings: {max_pos}")

    if not all([num_layers, num_kv_heads, head_dim]):
        print("  cannot compute KV size: missing config fields")
        return

    print(f"\n  FP16 KV cache, batch={batch}:")
    for t in CONTEXTS:
        b = kv_bytes(batch, num_layers, num_kv_heads, t, head_dim)
        per_tok = b / t
        flag = ""
        if max_pos and t > max_pos:
            flag = "  [EXCEEDS max_position_embeddings]"
        print(
            f"    {t:>6} tokens : {b / MIB:8.1f} MiB  ({b / GIB:5.3f} GiB)"
            f"  = {per_tok / 1024:6.1f} KiB/token{flag}"
        )

    print("    ideal compressed payload at 32K (metadata ignored):")
    b32 = kv_bytes(batch, num_layers, num_kv_heads, 32768, head_dim)
    for label, bits in (("INT8", 8), ("INT4", 4), ("INT2", 2)):
        print(f"      {label}: {b32 * bits / 16 / MIB:8.1f} MiB")

    if vram_gib is not None:
        # Rough weight estimate: parameter count is not in the config, so use
        # the common 2 bytes/param and the model's own name as a hint only.
        print(f"\n  Feasibility on {vram_gib:.1f} GiB of VRAM:")
        print("    (weights are NOT included below -- add ~2 bytes per parameter,")
        print("     i.e. ~6.2 GiB for a 3B model, ~2.5 GiB for a 1.2B model,")
        print("     plus activations and a CUDA context of a few hundred MiB)")
        for t in CONTEXTS:
            b = kv_bytes(batch, num_layers, num_kv_heads, t, head_dim)
            print(f"    {t:>6} tokens : KV alone is {100 * b / (vram_gib * GIB):5.1f}% of VRAM")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument(
        "--vram-gib",
        type=float,
        default=None,
        help="if given, print what fraction of this VRAM the KV cache alone would take",
    )
    args = ap.parse_args()

    print("KV cache arithmetic: bytes = 2 * B * L * H_kv * T * D * 2")
    print("  (leading 2 = K and V; trailing 2 = fp16 bytes per element)")

    for m in args.models:
        describe(m, args.batch, args.vram_gib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
