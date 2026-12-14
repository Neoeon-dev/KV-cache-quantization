# Sharded LongBench / LoCoMo runs (Colab or Kaggle)

The team's two test suites, run through **this repo's** caches, split into five shards each so every shard fits in one
GPU session. Clone the repo, open one notebook, run a shard, merge the five results.

| suite | cases | per shard | what is scored |
|---|---|---|---|
| `longbench` | 120 (6 tasks x first 20 examples) | 24 (4 per task) | official LongBench metric per task; prompts truncated in the middle to 16,384 tokens; question-aware |
| `locomo` | 1,986 questions in 10 conversations | 365 / 400 / 429 / 397 / 395 (two whole conversations each) | stemmed token-F1 with the category rules; question-blind (history compressed first, question appended after); history capped at 16,384 tokens |

The case lists are in `kv_quantization/suites/manifests/` (copied byte for byte from the team's archive). The
LongBench scoring/prompt code is the team's file, vendored unchanged (`suites/_kvbench_longbench.py`; a test pins its
SHA-256). LoCoMo data is downloaded from the pinned upstream revision and verified against a SHA-256 before use.

## Quick start

1. **Push your branch** (the notebook runs whatever is on GitHub; uncommitted local edits are not seen).
2. Open `notebooks/kv_shards.ipynb`
   - Colab: *File > Open notebook > GitHub*, or upload it. Runtime > Change runtime type > **GPU**.
   - Kaggle: *File > Import Notebook*. Settings: **Accelerator = GPU**, **Internet = On** (needed to clone, to download the
     model and, for LoCoMo, the dataset).
3. In the options cell set `SUITE` (`longbench` or `locomo`) and `SHARD` (1-5). Check `REPO_URL` / `BRANCH`.
4. Run all. The notebook clones the repo, installs `transformers==5.27.0 accelerate nltk`, shows the plan (`--dry-run`),
   runs a **1-case smoke test** (set `SMOKE = False` to skip), then the shard.
5. Repeat in a fresh session for shards 2-5 (several accounts/sessions can work in parallel).
6. Put the five `<suite>_shard_<n>.jsonl` files in one folder and run the merge cell.

No notebook? The same thing from any terminal:

```powershell
git clone --branch feature/merge_snap https://github.com/Neoeon-dev/KV-cache-quantization.git
cd KV-cache-quantization
pip install "transformers==5.27.0" accelerate nltk
python scripts/run_shard.py --suite longbench --shard 1 --case-limit 1     # smoke test
python scripts/run_shard.py --suite longbench --shard 1                    # the shard (re-run to resume)
python scripts/merge_shards.py --inputs shard_results --out merged_results
```

## Where results go and how resuming works

- Default folder: `/kaggle/working/kv_shards` (Kaggle: appears under the notebook's *Output* after "Save Version"),
  `/content/kv_shards` (Colab), else `./shard_results`. Override with `--out`.
- Colab: `USE_DRIVE = True` (or `--drive`) writes to `MyDrive/kv_colab_benchmarks`, which survives a disconnect.
- One line is written after every (case, method) evaluation. Re-running the same command **resumes**: finished pairs are
  skipped and a half-written last line from a crash is trimmed.
- Each row stores the full configuration ("recipe": model + commit, code revision, transformers version, dtype, method
  list, protocol, dataset hash, chunk sizes). Re-running with a different configuration into the same file is refused.
- A failed evaluation (typically CUDA out-of-memory on a very long prompt) is logged to
  `<suite>_shard_<n>.errors.jsonl`, the rest continues, and the next run retries it. The command exits non-zero if
  something is still missing. `--fail-fast` raises instead.

## Merging

`python scripts/merge_shards.py --inputs <folder> --out merged_results` is **strict**: all five files for a suite, no
missing/duplicate/unexpected evaluations, one identical recipe (so all shards must come from the **same code revision**,
model, dtype and method list), valid scores, positive cache sizes. It writes per suite `overall.csv`, `by_group.csv`,
`paired_vs_fp.csv` (bootstrap 95% CI of the mean difference to FP, paired by case), `predictions.jsonl`,
`configuration.json`, and `summary.md`. Cache size is each method's stored bytes divided by FP's bytes on the same case.

`--allow-partial` merges what exists for a progress check; the report is labelled PARTIAL and counts only cases for
which every method has a result. Do not quote partial numbers as suite scores.

## Methods

`--method-set team10` (default) is the team's ten: `fp`, `kivi2-postprefill`, `kivi2-p5-attention_sum`,
`kivi2-p5-sinkkey`, `kivi2-p5-random`, `int8`, `kivi4`, `kivi2`, `snapkv-b10-kivi4`, `snaphedge-b10-kivi4`.
`--method-set merged` is a second, eviction-focused pass (FP, KIVI-4, SnapKV, SnapHedge, plus this repo's random /
randsink / key-norm / sink+key-norm eviction as budget-matched controls and the hybrid with a protected tier).
`--methods a b c` picks any labels. A shard run with a different method list cannot be merged with one run with another.

Prefill modes (printed by `--dry-run` and stored in every row): ordinary methods prefill in 512-token chunks;
post-prefill and protected-tier methods prefill densely and compress afterwards; eviction methods prefill in one pass
with query-blocked attention (so memory stays linear in the prompt).

## What differs from the team's standalone notebooks

Code comes from this repo (no base64 payload, no pinned remote commit); added: `--allow-partial`, bootstrap intervals,
an errors file and automatic retry, method sets, a dry run, and a smoke-test step. The case lists, prompts, truncation,
scorers, data revision and the ten methods are the same.

## What has and has not been verified

Verified offline: manifests (counts, disjointness, whole conversations), the LoCoMo data checksum and that its 1,986
question ids equal the manifests, that all 120 LongBench cases build within the 16,384-token cap with the real Qwen
tokenizer, scorers against hand-computed cases, the runner/merge/CLI/notebook plumbing on a tiny random model
(including crash-resume, deep-copy isolation between LoCoMo questions, and strict merge refusals; the key checks were
mutation-tested), and the engine's equivalences (blocked attention == plain SDPA, post-prefill compression == compressing
the dense K/V).

**Not verified:** a full shard on a real GPU with Qwen2.5-1.5B; how long a shard takes or whether any prompt runs out of
GPU memory on a T4 (the smoke-test step is there to find out); and that results reproduce the team's reported numbers.
Run shard 1 of LongBench first and read its `.errors.jsonl` before launching the rest. Set
`KVQ_ONLINE=1` when running the tests to also re-check the real dataset downloads.
