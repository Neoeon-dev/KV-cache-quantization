"""Command-line entry points: ``run_shard`` (one shard) and ``merge_shards`` (combine five)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kv_quantization.suites import SHARDS, SUITES, manifest_cases
from kv_quantization.suites import locomo as lc
from kv_quantization.suites import longbench as lb
from kv_quantization.suites.engine import ATTENTION_QUERY_CHUNK, CHUNK
from kv_quantization.suites.methods import METHOD_SETS, resolve_method

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"       # what the team's Colab kit used


def default_out_dir() -> Path:
    """Kaggle keeps ``/kaggle/working`` as the downloadable output; elsewhere use a local folder."""
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/kv_shards")
    if Path("/content").exists():
        return Path("/content/kv_shards")
    return Path("shard_results")


def environment() -> str:
    if Path("/kaggle/working").exists():
        return "kaggle"
    if Path("/content").exists() and Path("/content/sample_data").exists():
        return "colab"
    return "local"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run one shard of the team's LongBench / LoCoMo tests through our caches (resumable).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python scripts/run_shard.py --suite longbench --shard 1 --case-limit 1     # 1-case smoke test
  python scripts/run_shard.py --suite longbench --shard 1                    # the whole shard (re-run to resume)
  python scripts/run_shard.py --suite locomo --shard 3 --method-set merged   # our selectors as eviction controls
  python scripts/run_shard.py --suite locomo --shard 1 --dry-run             # plan only: no GPU, model or data needed""",
    )
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--shard", type=int, choices=SHARDS, required=True, help="1-5; run each shard in its own session")
    ap.add_argument("--case-limit", type=int, default=None, help="run only the first N cases of the shard (smoke test)")
    ap.add_argument("--method-set", choices=sorted(METHOD_SETS), default="team10",
                    help="team10 = the team's ten methods (default); merged = adds our selectors as controls; quick = 3 methods")
    ap.add_argument("--methods", nargs="+", default=None, help="explicit method labels (override --method-set)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--model-revision", default=None, help="Hugging Face revision; default = whatever is current, recorded in the results")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                    help="auto = float16 on CUDA, float32 on CPU")
    ap.add_argument("--out", type=Path, default=None, help="folder for the JSONL checkpoint (default depends on Kaggle/Colab/local)")
    ap.add_argument("--drive", action="store_true", help="Colab only: mount Google Drive and write there (survives disconnects)")
    ap.add_argument("--max-len", type=int, default=lb.MAX_LEN, help="LongBench prompt cap in tokens (default 16384; changing it makes results unmergeable with the default)")
    ap.add_argument("--history-cap", type=int, default=lc.HISTORY_CAP, help="LoCoMo history cap in tokens (default 16384; same caveat)")
    ap.add_argument("--locomo-data", type=Path, default=None, help="path to locomo10.json (downloaded and checksummed if absent)")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--attention-query-chunk", type=int, default=ATTENTION_QUERY_CHUNK)
    ap.add_argument("--fail-fast", action="store_true", help="raise on the first failed evaluation instead of logging it and continuing")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no GPU, model or dataset needed)")
    return ap


def run_main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    methods = args.methods or METHOD_SETS[args.method_set]
    modes = {m: resolve_method(m).mode for m in methods}          # validates every label up front
    selected = manifest_cases(args.suite, args.shard)[: args.case_limit]

    out = args.out
    if args.drive:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")
        out = Path("/content/drive/MyDrive/kv_colab_benchmarks")
    out = Path(out) if out else default_out_dir()

    from kv_quantization.suites.runner import read_rows, shard_path

    path = shard_path(out, args.suite, args.shard)
    done = len(read_rows(path)) if path.exists() else 0
    print(f"environment: {environment()} | suite {args.suite} shard {args.shard} | model {args.model}")
    print(f"cases: {len(selected)} of {len(manifest_cases(args.suite, args.shard))} in this shard | methods: {len(methods)}")
    for m in methods:
        print(f"  {m:<34} {modes[m]}")
    print(f"evaluations: {len(selected) * len(methods)} ({done} already saved) -> {path}")
    if args.dry_run:
        return 0

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from kv_quantization.suites.runner import run_shard

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available: pick a GPU runtime (Colab: Runtime > Change runtime type; Kaggle: Accelerator).")
    dtype = args.dtype if args.dtype != "auto" else ("float16" if device.startswith("cuda") else "float32")
    if transformers.__version__ != "5.27.0":
        print(f"WARNING: tested on transformers 5.27.0, found {transformers.__version__}")

    commit = getattr(AutoConfig.from_pretrained(args.model, revision=args.model_revision), "_commit_hash", None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=commit)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=commit, dtype=getattr(torch, dtype),
                                                 attn_implementation="sdpa").to(device).eval()
    run_shard(args.suite, args.shard, model=model, tokenizer=tokenizer, model_name=args.model, model_commit=commit,
              methods=methods, out_dir=out, case_limit=args.case_limit, max_len=args.max_len,
              history_cap=args.history_cap, locomo_data=args.locomo_data, chunk=args.chunk,
              query_chunk=args.attention_query_chunk, fail_fast=args.fail_fast)
    err = Path(out) / f"{args.suite}_shard_{args.shard}.errors.jsonl"
    return 1 if err.exists() and err.stat().st_size and _has_unresolved(out, args, methods) else 0


def _has_unresolved(out: Path, args, methods: list[str]) -> bool:
    """True if some selected evaluation is still missing after the run (i.e. a failure was not fixed by a retry)."""
    from kv_quantization.suites.runner import read_rows, shard_path

    rows = read_rows(shard_path(out, args.suite, args.shard))
    selected = manifest_cases(args.suite, args.shard)[: args.case_limit]
    return any((c, m) not in rows for c in selected for m in methods)


def merge_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge the five shards of a suite into validated tables.")
    ap.add_argument("--inputs", nargs="+", required=True, type=Path, help="folders and/or .jsonl files holding <suite>_shard_<n>.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-partial", action="store_true", help="merge what exists (labelled PARTIAL); default is strict")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the paired-vs-FP intervals (0 = skip)")
    args = ap.parse_args(argv)

    from kv_quantization.suites.merge import MergeError, merge

    try:
        merge(args.inputs, args.out, allow_partial=args.allow_partial, bootstrap=args.bootstrap)
    except MergeError as exc:
        print(f"MERGE FAILED: {exc}", file=sys.stderr)
        return 2
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    print(f"wrote tables to {args.out}")
    return 0
