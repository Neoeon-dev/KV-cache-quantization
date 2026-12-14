"""
Generate ``notebooks/kv_shards.ipynb``: ONE notebook that runs a LongBench / LoCoMo shard on Colab or Kaggle.

    python scripts/make_shard_notebook.py

The notebook clones this repository, so the code it runs is exactly what you pushed -- nothing is embedded in it and
nothing is pinned to somebody else's commit.  It is generated from this file so tests can check every command and flag
in it against the real command-line parsers; a hand-edited notebook would silently go stale when a flag is renamed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "kv_shards.ipynb"

REPO_URL = "https://github.com/Neoeon-dev/KV-cache-quantization.git"
BRANCH = "feature/merge_snap"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS: list[dict] = [
    _md("""
# KV-cache shards: LongBench and LoCoMo through our caches

Runs **one shard** of one suite (5 shards per suite; run each in its own session), checkpointing after every
evaluation so a disconnect costs at most one evaluation.  Re-running a cell resumes.

1. Set the options in the next cell.  `SUITE` and `SHARD` are the only things you normally change.
2. **Runtime > Run all** (Colab: choose a GPU runtime first; Kaggle: Accelerator = GPU and *Internet = On*).
3. When all five shards of a suite are done, put their `.jsonl` files into one folder and run the **merge** cell.

Full guide: `kv_quantization/SHARDS.md`.
"""),
    _code(f"""
# ---- options -------------------------------------------------------------------------------------------------
SUITE      = "longbench"          # "longbench" (120 cases) or "locomo" (1,986 questions)
SHARD      = 1                    # 1 .. 5   (use a fresh session for each shard)
METHOD_SET = "team10"             # team10 = the team's ten methods | merged = our eviction controls | quick = 3 methods
MODEL      = "Qwen/Qwen2.5-1.5B-Instruct"
SMOKE      = True                 # True: first run 1 case of every method to catch problems in a minute or two
USE_DRIVE  = False                # Colab only: write results to Google Drive so they survive a disconnect

REPO_URL   = "{REPO_URL}"
BRANCH     = "{BRANCH}"           # the branch you pushed; the notebook runs exactly that code
"""),
    _code("""
# ---- environment + code ----------------------------------------------------------------------------------------
import os, subprocess, sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
ON_COLAB = (not ON_KAGGLE) and Path("/content").exists()
HOME = Path("/kaggle/working") if ON_KAGGLE else Path("/content") if ON_COLAB else Path.cwd()
CODE = HOME / "KV-cache-quantization"

if not CODE.exists():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(CODE)], check=True)
else:                                                       # re-running after a disconnect: pick up pushed fixes
    subprocess.run(["git", "-C", str(CODE), "pull", "--ff-only"], check=False)
os.chdir(CODE)
REV = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("environment:", "kaggle" if ON_KAGGLE else "colab" if ON_COLAB else "local", "| code revision:", REV)
print("WRITE DOWN THIS REVISION: every shard that you merge must report the same one.")
"""),
    _code("""
# ---- dependencies (torch comes with the runtime; transformers is pinned because the cache API changed in v5) ----
!pip install -q "transformers==5.27.0" accelerate nltk
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "No GPU: pick a GPU runtime (Colab: Runtime > Change runtime type; Kaggle: Accelerator)."
"""),
    _code("""
# ---- dry run: shows the plan (cases, methods, how each is prefilled) without loading anything ---------------------
!python scripts/run_shard.py --suite $SUITE --shard $SHARD --method-set $METHOD_SET --model $MODEL --dry-run
"""),
    _code("""
# ---- smoke test: one case, every method.  Fix anything that fails here BEFORE spending hours on a full shard. ----
# (it writes to a separate folder so it never mixes with the real results)
if SMOKE:
    !python scripts/run_shard.py --suite $SUITE --shard $SHARD --method-set $METHOD_SET --model $MODEL --case-limit 1 --out smoke_results
"""),
    _code("""
# ---- the shard (resumable: run this cell again after any interruption) ------------------------------------------------
DRIVE = "--drive" if (USE_DRIVE and ON_COLAB) else ""
!python scripts/run_shard.py --suite $SUITE --shard $SHARD --method-set $METHOD_SET --model $MODEL $DRIVE
"""),
    _code("""
# ---- progress ------------------------------------------------------------------------------------------------------
import glob, json
default_out = "/kaggle/working/kv_shards" if ON_KAGGLE else "/content/kv_shards" if ON_COLAB else "shard_results"
out = "/content/drive/MyDrive/kv_colab_benchmarks" if (USE_DRIVE and ON_COLAB) else default_out
for f in sorted(glob.glob(f"{out}/*.jsonl")):
    n = sum(1 for _ in open(f, encoding="utf-8"))
    print(f"{os.path.basename(f)}: {n} lines")
print("results folder:", out, "(Kaggle: it appears under the notebook's Output tab after 'Save Version')")
"""),
    _md("""
## Merge (after all five shards of a suite are done)

Collect `longbench_shard_1.jsonl` ... `longbench_shard_5.jsonl` (and/or the five LoCoMo files) into one folder, then run
the cell below.  The merge refuses incomplete, duplicate, or differently-configured shards.  Use `--allow-partial` only to
peek at unfinished work: it labels the output PARTIAL.
"""),
    _code("""
MERGE_INPUT = out                                  # change to the folder holding all shard files
!python scripts/merge_shards.py --inputs $MERGE_INPUT --out merged_results
"""),
]


def build_notebook() -> dict:
    return {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    ap.add_argument("--out", type=Path, default=NB_PATH)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
