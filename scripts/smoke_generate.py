"""
Run ONE passkey example through one cache scheme and report what happened.

This is a smoke test, not a benchmark.  One example says nothing about recall
rates; it shows that a scheme runs end to end on a real checkpoint and what it
stores.  Timings on CPU are not representative of GPU behaviour.

Usage (each baseline and the compressed schemes):
    python scripts/smoke_generate.py --scheme fp
    python scripts/smoke_generate.py --scheme int8
    python scripts/smoke_generate.py --scheme kivi4
    python scripts/smoke_generate.py --scheme kivi2
    python scripts/smoke_generate.py --scheme kivi4 --context-tokens 2000 --depth 0.25

    # the target checkpoint (needs a GPU with enough memory; downloads ~6 GB):
    python scripts/smoke_generate.py --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --device cuda

Note: ``--dtype float16`` on CPU is unsupported/slow in PyTorch; CPU runs use bfloat16.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_quantization.smoke import SCHEMES, build_passkey_example, exact_match, make_cache  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--scheme", choices=sorted(SCHEMES), default="kivi4")
    ap.add_argument("--context-tokens", type=int, default=600)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-tokens", type=int, default=12)
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--local-files-only", action="store_true", help="never touch the network")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), local_files_only=args.local_files_only
    ).to(args.device).eval()

    ex = build_passkey_example(tok, args.context_tokens, args.depth, seed=args.seed)
    ids = ex.input_ids.to(args.device)
    cache = make_cache(args.scheme, model.config)

    print(f"model={args.model} dtype={args.dtype} device={args.device} scheme={args.scheme}")
    print(f"prompt tokens={ex.total_tokens} (filler {ex.context_tokens}, needle at token {ex.needle_start}, "
          f"depth {ex.depth:.0%}) passkey={ex.passkey}")

    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model.generate(
            input_ids=ids, cache=cache, max_new_tokens=args.new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
        dt = time.perf_counter() - t0

    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"generated: {text!r}")
    print(f"exact match (this ONE example): {exact_match(text, ex.passkey)}")
    print(f"wall time: {dt:.1f}s (CPU; includes prefill; not a latency measurement)")

    if hasattr(cache, "memory_report"):
        print(cache.memory_report().summary())
    else:
        from kv_quantization.memory import storage_bytes

        b = storage_bytes([t for l in cache.layers for t in (l.keys, l.values)])
        print(f"uncompressed cache: {b / 1024**2:.2f} MiB (measured allocation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
