"""
Run the recall / memory / latency benchmark matrix and export CSV, JSON, a summary and
Pareto data.  Query-blind protocol: the document is compressed before the question.

Typical uses
------------
    # 1. size the run and check it fits BEFORE renting a GPU (downloads config.json only)
    python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --dry-run

    # 2. a CPU plumbing check (minutes; says nothing about recall at scale)
    python scripts/run_benchmark.py --preset smoke --out results/bench_smoke

    # 3. the real runs, on a GPU (resumable: re-run the same command after an interruption)
    python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct \\
        --device cuda --dtype float16 --out results/bench_3b_priority --resume
    python scripts/run_benchmark.py --preset full ...      # the full spec matrix

    # 4. re-aggregate an existing results.jsonl (e.g. after merging runs) without running anything
    python scripts/run_benchmark.py --summarise-only --out results/bench_3b_priority

Methods are named: fp | int8 | kivi{2,4} | kivi{b}[-g<G>]-p<PCT>-<kind>, where kind is one of
attention_sum, attention_max, key_l2, random, sinkkey (pin sink + key norm; hook-free),
random+sink, key_l2+sink, attention_sum-nosink, attention_max-nosink.  Example:
kivi2-p5-attention_sum = INT2 with 5% saliency-protected FP16 tokens.

Outputs (in --out):  results.jsonl (written live) | results.csv | summary.json | summary.md |
pareto.csv | env.json | run_config.json | pareto.png (only if matplotlib is installed)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_report import collect as collect_env  # noqa: E402
from kv_quantization.benchmark import (  # noqa: E402
    PRESETS, parse_method, run_matrix, summarise, write_outputs,
)
from kv_quantization.memory import fp16_kv_payload_bytes  # noqa: E402

GIB = 1024**3


def dry_run(args, contexts, depths, seeds, methods) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=args.local_files_only)
    tc = cfg.get_text_config(decoder=True)
    head_dim = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
    elt = torch.empty(0, dtype=getattr(torch, args.dtype)).element_size()
    with torch.device("meta"):                                  # exact parameter count, zero memory
        n_params = sum(p.numel() for p in AutoModelForCausalLM.from_config(cfg).parameters())
    weights = n_params * elt

    n_rows = len(contexts) * len(depths) * seeds * len(methods)
    print(f"model {args.model}: {n_params / 1e9:.2f}B params -> weights {weights / GIB:.2f} GiB at {args.dtype}")
    print(f"layers={tc.num_hidden_layers} q_heads={tc.num_attention_heads} kv_heads={tc.num_key_value_heads} "
          f"head_dim={head_dim} max_position_embeddings={tc.max_position_embeddings}")
    print(f"matrix: {len(contexts)} contexts x {len(depths)} depths x {seeds} seeds x {len(methods)} methods "
          f"= {n_rows} runs")
    print(f"methods: {', '.join(m.label for m in methods)}")

    vram = None
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory
        print(f"local GPU: {torch.cuda.get_device_name(0)} with {vram / GIB:.1f} GiB")
    else:
        print("local GPU: none detected (torch has no CUDA device) -- this machine cannot do the GPU runs")

    print("\nper context (batch 1):  FP KV size | weights + FP KV | verdict vs local GPU")
    for ctx in contexts:
        kv = fp16_kv_payload_bytes(1, tc.num_hidden_layers, tc.num_key_value_heads, ctx + 40, head_dim, elt)
        need = weights + kv
        verdict = "n/a (no GPU)" if vram is None else ("fits" if need * 1.15 < vram else "DOES NOT FIT")
        over = "  [exceeds max_position_embeddings: rows will be SKIPPED]" if ctx + 40 > tc.max_position_embeddings else ""
        print(f"  {ctx:>6} tokens: {kv / GIB:6.2f} GiB | {need / GIB:6.2f} GiB | {verdict}{over}")
    print("\nlower bound only: excludes prefill activations, the CUDA context and allocator overhead "
          "(budget at least ~15% extra, more at 32K). Per-run time is NOT estimated: it is unmeasured "
          "until you run a small slice, e.g. --preset priority --seeds 1 --context-tokens 8192.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    ap.add_argument("--methods", nargs="+", help="override the preset's methods")
    ap.add_argument("--context-tokens", type=int, nargs="+", help="document length(s) in tokens (override)")
    ap.add_argument("--depths", type=float, nargs="+", help="needle depths in [0,1] (override)")
    ap.add_argument("--seeds", type=int, help="number of seeds per cell (override)")
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--protocol", choices=["query_blind", "query_aware"], default="query_blind",
                    help="query_blind: compress the document, THEN ask (default); query_aware: the question is part "
                         "of the compressed prompt (the team spec's needle setting). Never pool the two.")
    ap.add_argument("--needle-copies", type=int, default=1, choices=[1, 2])
    ap.add_argument("--residual-length", type=int, default=None,
                    help="FP16 residual window; default 128 (64 for snaphedge/snapkv methods, as in the team spec)")
    ap.add_argument("--score-window", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None,
                    help="default: float16 on CUDA, bfloat16 on CPU")
    ap.add_argument("--out", type=Path, default=Path("results/benchmark"))
    ap.add_argument("--resume", action="store_true", help="skip rows already recorded ok/skipped in results.jsonl")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--fail-fast", action="store_true", help="raise on the first failed run (debugging)")
    ap.add_argument("--dry-run", action="store_true", help="size the matrix and check feasibility; run nothing")
    ap.add_argument("--summarise-only", action="store_true", help="re-aggregate --out/results.jsonl; run nothing")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    args.dtype = args.dtype or ("float16" if args.device.startswith("cuda") else "bfloat16")

    preset = PRESETS[args.preset]
    names = args.methods or preset["methods"]
    contexts = args.context_tokens or preset["context_tokens"]
    depths = args.depths or preset["depths"]
    seeds = args.seeds if args.seeds is not None else preset["seeds"]
    methods = [parse_method(n, args.residual_length, args.score_window) for n in names]

    args.out.mkdir(parents=True, exist_ok=True)
    jsonl = args.out / "results.jsonl"

    if args.summarise_only:
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        env_path = args.out / "env.json"
        env = json.loads(env_path.read_text()) if env_path.exists() else None
        paths = write_outputs(rows, args.out, env)
        print(paths["summary_md"].read_text(encoding="utf-8"))
        return 0

    if args.dry_run:
        dry_run(args, contexts, depths, seeds, methods)
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    ).to(args.device).eval()

    env = collect_env()
    env["benchmark"] = {"model": args.model, "dtype": args.dtype, "device": args.device,
                        "attn_implementation": "sdpa", "protocol": args.protocol}
    (args.out / "run_config.json").write_text(json.dumps(
        {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
         "methods_resolved": [m.label for m in methods], "contexts": contexts, "depths": depths,
         "seeds_n": seeds}, indent=2), encoding="utf-8")
    if args.device.startswith("cpu"):
        print("NOTE: CPU run -- peak GPU memory is recorded as null; timings are not representative of a GPU.")

    rows = run_matrix(
        model, tok, args.model, methods, contexts, depths, range(seeds), jsonl,
        max_new_tokens=args.max_new_tokens, needle_copies=args.needle_copies, protocol=args.protocol,
        resume=args.resume, warmup=not args.no_warmup, fail_fast=args.fail_fast,
    )
    paths = write_outputs(rows, args.out, env)
    print("\n" + paths["summary_md"].read_text(encoding="utf-8"))
    print("wrote:", ", ".join(p.name for p in paths.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
