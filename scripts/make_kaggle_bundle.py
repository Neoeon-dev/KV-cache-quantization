"""
Build everything needed to run this project on Kaggle:

    dist/kv_quantization_kaggle.zip   the code (no .venv, no results, no caches) -> upload as a Kaggle Dataset
    dist/kv_cache_kaggle.ipynb        the notebook -> File > Import Notebook on kaggle.com

    python scripts/make_kaggle_bundle.py

The notebook is generated from this file so tests can check every command and flag in it
against the real CLIs; a hand-edited notebook would silently go stale when a flag is renamed.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ["kv_quantization", "scripts", "notebooks"]
INCLUDE_FILES = ["requirements.txt", "pytest.ini"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", "results", "dist", ".git", ".ipynb_checkpoints"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}
ZIP_NAME = "kv_quantization_kaggle.zip"
NB_NAME = "kv_cache_kaggle.ipynb"

WORK = "/kaggle/working"
RES = f"{WORK}/results"


# --------------------------------------------------------------------------- #
# the zip
# --------------------------------------------------------------------------- #
def collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for d in INCLUDE_DIRS:
        for p in sorted((root / d).rglob("*")):
            if p.is_file() and not (set(p.relative_to(root).parts) & EXCLUDE_PARTS) and p.suffix not in EXCLUDE_SUFFIXES:
                files.append(p)
    for f in INCLUDE_FILES:
        if (root / f).exists():
            files.append(root / f)
    return files


def build_zip(root: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ZIP_NAME
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in collect_files(root):
            z.write(f, f.relative_to(root).as_posix())
    return path


# --------------------------------------------------------------------------- #
# the notebook
# --------------------------------------------------------------------------- #
def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook_cells() -> list[dict]:
    return [
        _md("""
# KV-cache quantization on Kaggle

**Before you run anything** (right-hand *Session options* panel):

1. **Accelerator:** `GPU T4 x2` (or `GPU P100`). One GPU is enough; the runner uses `cuda:0`.
2. **Internet:** ON (needs a phone-verified account). It is required to upgrade `transformers` and to download models from Hugging Face.
3. **Add Input -> Upload / your datasets:** add the dataset made from `kv_quantization_kaggle.zip`.

Run the cells **in order and stop at the first red one** -- each step checks the assumptions the next one needs.
Nothing here is a result until you have read the summary it produces; the first cells are about finding problems cheaply.

**Hardware parity.** The team plan compares methods on identical hardware. Latency and peak memory measured on a Kaggle T4 are
only comparable to other numbers measured on a Kaggle T4. If teammates ran elsewhere, re-run the FP baseline here.
"""),
        _md("## 1. Is there a GPU?"),
        _code("""
!nvidia-smi
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: set Session options -> Accelerator to a GPU and re-run."
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i}  {p.name}  {p.total_memory / 2**30:.1f} GiB  capability {p.major}.{p.minor}")
"""),
        _md("""
## 2. Put the project in `/kaggle/working`
Finds the dataset you added (extracted or still zipped) and copies it next to your outputs.
"""),
        _code("""
import glob, os, shutil, sys, zipfile
DEST = "/kaggle/working/kvcache"
hits = glob.glob("/kaggle/input/**/kv_quantization/__init__.py", recursive=True)
if hits:
    src = os.path.dirname(os.path.dirname(hits[0]))
else:
    zips = glob.glob("/kaggle/input/**/kv_quantization_kaggle.zip", recursive=True)
    assert zips, "Project not found: add the dataset built from kv_quantization_kaggle.zip (Add Input)."
    src = "/kaggle/working/_unzipped"
    shutil.rmtree(src, ignore_errors=True)
    zipfile.ZipFile(zips[0]).extractall(src)
shutil.rmtree(DEST, ignore_errors=True)
shutil.copytree(src, DEST)
os.chdir(DEST)
sys.path.insert(0, DEST)
print("project at", DEST, "->", sorted(os.listdir(DEST)))
"""),
        _md("""
## 3. Upgrade `transformers` (the code needs the v5 cache API)
Kaggle's preinstalled `transformers` may be v4. **Do not reinstall torch** -- Kaggle's CUDA build is what you want.
If the assertion below fails, use *Run -> Restart session*, then re-run from cell 2 (the old version is still imported in memory).
"""),
        _code("""
!pip install -q -U "transformers>=5.0" accelerate
import transformers
print("transformers", transformers.__version__)
assert int(transformers.__version__.split(".")[0]) >= 5, "Restart the session so the upgraded transformers is imported, then re-run from cell 2."
"""),
        _code("""
!python scripts/env_report.py
"""),
        _md("""
## 4. Unit tests
Downloads the 0.5B model first (about 1 GB) so the real-model tests run instead of being skipped. These tests execute on CPU, so
they do **not** prove the CUDA path works -- that is what step 5 is for. Expect everything to pass; any failure here is a version problem,
so read it before spending GPU time.
"""),
        _code("""
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", allow_patterns=["*.json", "*.txt", "model.safetensors"])
!python -m pytest -q -p no:cacheprovider
"""),
        _md("""
## 5. GPU smoke test on the 0.5B model (the code has never run on CUDA before this)
42 runs, a few minutes. `--fail-fast` stops at the first error so a CUDA-specific bug is loud. Peak GPU memory is recorded for the first time here.

Afterwards read the **FP row** in the next cell: if fp16 overflowed on this model, FP accuracy will be ~0% or the text will be garbage.
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset smoke --device cuda --dtype float16 --fail-fast --out {RES}/gpu_smoke_0.5b
"""),
        _code(f"""
import json
s = json.load(open("{RES}/gpu_smoke_0.5b/summary.json"))
fp = s["by_method"]["fp"]
print(f"FP accuracy on the GPU smoke run: {{fp['n_correct']}}/{{fp['n_ok']}}")
print("peak GPU MiB (max over rows):", {{m: round(v['peak_allocated_bytes_max'] / 2**20) for m, v in s['by_method'].items() if v['peak_allocated_bytes_max']}})
for w in s["warnings"]: print("WARNING:", w)
assert fp["n_ok"] > 0 and fp["accuracy"] >= 0.8, (
    "FP recall is weak on the GPU. If generated text is garbled, fp16 likely overflowed: "
    "re-run the previous cell with --dtype bfloat16 (slower on T4) before trusting anything else.")
"""),
        _md("""
## 6. Size the 3B run (downloads `config.json` only)
Prints the exact weight size and whether weights + KV fit this GPU. Lower bound: activations and allocator overhead are extra.
"""),
        _code("""
!python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --dry-run
"""),
        _md("""
## 7. Measure the real time per run (a small slice of the 3B)
One seed, one depth, 10 methods at 8192 tokens = 10 runs (+10 untimed warm-ups). This **downloads the 3B weights (about 6 GB)**, which can take a few minutes.
The next cell turns the measured seconds-per-run into an estimate for the rest. Nothing is guessed in advance.
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --seeds 1 --depths 0.5 --out {RES}/3b_slice
"""),
        _code(f"""
import json, statistics
rows = [json.loads(l) for l in open("{RES}/3b_slice/results.jsonl")]
bad = [r for r in rows if r["status"] != "ok"]
print(f"{{len(rows)}} rows, {{len(bad)}} not ok:", [(r["method"], r["status"], r["reason"]) for r in bad])
w = [r["wall_seconds"] for r in rows if r["status"] == "ok"]
m = statistics.mean(w)
print(f"measured at 8192-token documents: mean {{m:.1f}} s/run  (min {{min(w):.1f}}, max {{max(w):.1f}})")
print(f"  priority preset, 150 runs          ~ {{150 * m / 3600:.1f}} h")
print(f"  full preset, 8K part only (400)    ~ {{400 * m / 3600:.1f}} h")
print(f"  full preset, all 3 contexts (1200) >= {{400 * m * (1 + 2 + 4) / 3600:.1f}} h  (LOWER bound: assumes cost grows only linearly with length)")
print("Excludes model download/load and per-method warm-up. Compare with your remaining weekly GPU quota before launching.")
peak = max(r["peak_allocated_bytes"] for r in rows if r["status"] == "ok" and r.get("peak_allocated_bytes"))
print(f"peak GPU memory in this slice: {{peak / 2**30:.2f}} GiB")
"""),
        _md("""
## 8. The priority run (150 runs: baselines + 5% protection against both controls)
**Resumable:** if the session dies or you stop it, re-run this same cell and it continues from `results.jsonl`.
Outputs live in `/kaggle/working/results` and are lost when an *interactive* session ends -- use *Save Version -> Save & Run All*
for an unattended run (outputs are kept), or run cell 10 and download the zip before the session ends.
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --out {RES}/3b_priority --resume
"""),
        _md("## 9. Read the summary\nRead the **warnings first**, then the confidence intervals. Small n gives wide intervals."),
        _code(f"""
!python scripts/run_benchmark.py --summarise-only --out {RES}/3b_priority
"""),
        _md("""
## 10. Save the results
Zips every results folder so you can download it from the *Output* tab (or it is kept automatically by *Save & Run All*).
"""),
        _code(f"""
import shutil
shutil.make_archive("{WORK}/kv_results", "zip", "{RES}")
print("wrote {WORK}/kv_results.zip")
"""),
        _md("""
---
# Optional
### A. Use both T4s (two processes, merged afterwards)
Splits the methods across the two GPUs. `fp` runs on both so you can check the GPUs perform alike. The merge keeps one row per
(method, context, depth, seed) and prints every conflict. Paired timing ratios assume the two GPUs are equivalent -- check the two FP medians.
"""),
        _code(f"""
import os, subprocess, sys
common = ["--model", "Qwen/Qwen2.5-3B-Instruct", "--device", "cuda", "--dtype", "float16", "--resume"]
groups = {{
    "gpu0": ["fp", "int8", "kivi4", "kivi2", "kivi4-p5-attention_sum"],
    "gpu1": ["fp", "kivi4-p5-sinkkey", "kivi4-p5-random", "kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random"],
}}
procs = []
for i, (name, methods) in enumerate(groups.items()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
    cmd = [sys.executable, "scripts/run_benchmark.py", "--preset", "priority", "--methods", *methods,
           "--out", f"{RES}/{{name}}", *common]
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"{WORK}/{{name}}.log", "w"), stderr=subprocess.STDOUT))
print("started; tail the logs:", [f"{WORK}/{{n}}.log" for n in groups])
for p in procs: p.wait()
print("exit codes:", [p.returncode for p in procs])
"""),
        _code(f"""
!python scripts/merge_results.py --inputs {RES}/gpu0 {RES}/gpu1 --out {RES}/3b_priority_merged
!cat {RES}/3b_priority_merged/summary.md
"""),
        _md("""
### B. The full spec matrix (1,200 runs, up to 32K tokens)
Only after step 7's estimate says it fits your quota. It is resumable; run it in pieces with `--context-tokens` (for example `--context-tokens 8192` first).
`32256` is the largest 128-multiple that leaves room for the question and answer under Qwen2.5's 32,768 limit.
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset full --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --context-tokens 8192 --out {RES}/3b_full_8k --resume
"""),
        _md("""
### C. The SnapHedge / SnapKV hybrid (token eviction + quantization)
Keeps 10% of the prompt per layer and KV head (SnapKV or SnapHedge-NH-global selection) and stores the survivors FP16, INT4, or INT4 with a 5%
FP16-protected tier. Two protocols, **kept in separate folders and never pooled**:

* `query_blind` -- the document is compressed first, the question arrives afterwards (the team spec's hard follow-up situation);
* `query_aware` -- the question is inside the compressed prompt, so the observation window sees it (the team spec's needle tests).

SnapHedge scores every token by attention from **all** queries (computed in chunks, never a stored T x T matrix) so prefill does extra work; look at the
`score_ms` and `ttft_ms` columns rather than assuming a cost. The `hybrid` preset uses 8192-token documents; check the step-7 time estimate before running it.
The team's own spec used Qwen2.5-1.5B-Instruct on a T4: swap `--model` to compare like for like.
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset hybrid --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --protocol query_blind --out {RES}/3b_hybrid_blind --resume
"""),
        _code(f"""
!python scripts/run_benchmark.py --preset hybrid --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --protocol query_aware --out {RES}/3b_hybrid_aware --resume
"""),
    ]


def build_notebook(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": notebook_cells(),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    path = out_dir / NB_NAME
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    args = ap.parse_args()
    z = build_zip(ROOT, args.out)
    n = build_notebook(args.out)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    print(f"{z}  ({z.stat().st_size / 1024:.0f} KiB, {len(names)} files)")
    print(f"{n}  ({len(notebook_cells())} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
