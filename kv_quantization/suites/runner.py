"""
Run one shard of one suite: every (case, method) -> one line in ``<suite>_shard_<n>.jsonl``.

Resumable and safe to interrupt: a line is written (and flushed) after each evaluation; on restart finished
(case, method) pairs are skipped, a half-written last line is trimmed, and results recorded under a different
configuration ("recipe") are refused rather than silently mixed.

Failures do not stop the shard: an exception on one (case, method) -- typically CUDA out-of-memory on a very long
prompt -- is logged to ``<suite>_shard_<n>.errors.jsonl`` and the run moves on; the missing evaluation is retried the
next time the shard runs and is reported by the merge.  Use ``fail_fast=True`` to raise instead.
"""

from __future__ import annotations

import copy
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch

from kv_quantization.benchmark import _cache_bytes
from kv_quantization.suites import locomo as lc
from kv_quantization.suites import longbench as lb
from kv_quantization.suites import manifest_cases
from kv_quantization.suites.engine import ATTENTION_QUERY_CHUNK, CHUNK, build_cache, greedy
from kv_quantization.suites.methods import TEAM_METHODS

__all__ = [
    "RUNNER_VERSION", "git_revision", "make_recipe", "read_rows", "run_shard", "shard_path", "errors_path",
]

RUNNER_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]


def git_revision(root: Path = REPO_ROOT) -> str:
    """Commit of the checkout this code runs from (``-dirty`` if it has uncommitted changes), else ``unknown``."""
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - not a git checkout, or git missing
        return "unknown"


def shard_path(out_dir: Path, suite: str, shard: int) -> Path:
    return Path(out_dir) / f"{suite}_shard_{shard}.jsonl"


def errors_path(out_dir: Path, suite: str, shard: int) -> Path:
    return Path(out_dir) / f"{suite}_shard_{shard}.errors.jsonl"


def make_recipe(suite: str, *, model: str, model_commit: str | None, methods: list[str], dtype: str, transformers_version: str,
                max_len: int, history_cap: int, chunk: int, query_chunk: int, cache_revision: str | None = None) -> dict[str, Any]:
    """Everything that changes a result.  Shards may only be merged if their recipes are identical."""
    if suite == "longbench":
        protocol, dataset = lb.PROTOCOL, lb.DATA_ID
        if max_len != lb.MAX_LEN:
            protocol += f" [max_len={max_len}]"
    else:
        protocol, dataset = lc.PROTOCOL, lc.DATA_SHA256
        if history_cap != lc.HISTORY_CAP:
            protocol += f" [history_cap={history_cap}]"
    return dict(suite=suite, model=model, model_commit=model_commit, cache_revision=cache_revision or git_revision(),
                transformers=transformers_version, dtype=dtype, methods=list(methods), protocol=protocol,
                dataset=dataset, runner_version=RUNNER_VERSION, chunk=chunk, attention_query_chunk=query_chunk)


def read_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """
    Load a checkpoint.  A truncated final line (the process died mid-write) is cut off; corruption anywhere else raises.
    A file that does not end in a newline gets one, so the next append starts on its own line.
    """
    path = Path(path)
    if not path.exists():
        return {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    lines = path.read_bytes().splitlines(keepends=True)
    offset = 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise
            with path.open("r+b") as handle:
                handle.truncate(offset)
            return rows
        rows[row["case"], row["method"]] = row
        offset += len(line)
    if lines and not lines[-1].endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
    return rows


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def run_shard(
    suite: str,
    shard: int,
    *,
    model,
    tokenizer,
    model_name: str,
    model_commit: str | None,
    methods: list[str] | None = None,
    out_dir: str | Path,
    case_limit: int | None = None,
    max_len: int = lb.MAX_LEN,
    history_cap: int = lc.HISTORY_CAP,
    locomo_data: str | Path | None = None,
    locomo_sha256: str | None = lc.DATA_SHA256,
    chunk: int = CHUNK,
    query_chunk: int = ATTENTION_QUERY_CHUNK,
    fail_fast: bool = False,
    progress: Callable[[str], None] = print,
    cache_revision: str | None = None,
) -> Path:
    """Run (or resume) one shard and return the path of its JSONL checkpoint."""
    import transformers

    if case_limit is not None and case_limit < 1:
        raise ValueError("case_limit must be positive or None")
    methods = list(methods or TEAM_METHODS)
    device = next(model.parameters()).device
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, err_path = shard_path(out_dir, suite, shard), errors_path(out_dir, suite, shard)

    selected = manifest_cases(suite, shard)[:case_limit]
    recipe = make_recipe(suite, model=model_name, model_commit=model_commit, methods=methods, dtype=dtype,
                         transformers_version=transformers.__version__, max_len=max_len, history_cap=history_cap,
                         chunk=chunk, query_chunk=query_chunk, cache_revision=cache_revision)

    rows = read_rows(path)
    for row in rows.values():
        if row["recipe"] != recipe or row["shard"] != shard:
            diff = sorted(k for k in set(recipe) | set(row["recipe"]) if recipe.get(k) != row["recipe"].get(k))
            raise RuntimeError(f"Existing results at {path} use a different configuration (differs in: {diff}). "
                               "Use a fresh output folder or delete the file.")
    progress(f"{suite} shard {shard}: {len(selected)} cases x {len(methods)} methods "
             f"({len(rows)} evaluations already saved)")

    failures: list[dict[str, Any]] = []
    gpu = _device_name(device)

    def save(handle, case, method, prediction, score_value, seconds, **metrics) -> None:
        item = dict(case=case, method=method, shard=shard, recipe=recipe, prediction=prediction, score=score_value,
                    runtime=dict(torch=torch.__version__, gpu=gpu), seconds=round(seconds, 3), **metrics)
        handle.write(json.dumps(item) + "\n")
        handle.flush()
        rows[case, method] = item
        progress(f"{case} | {method} | {score_value:.3f} | {seconds:.1f}s")

    def attempt(case, method, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - recorded, retried on resume
            if fail_fast:
                raise
            oom = type(exc).__name__ == "OutOfMemoryError"
            failures.append(dict(case=case, method=method, error="CUDA out of memory" if oom else f"{type(exc).__name__}: {exc}"[:500]))
            progress(f"FAILED {case} | {method}: {failures[-1]['error']}")
            with err_path.open("a", encoding="utf-8") as eh:
                eh.write(json.dumps(failures[-1]) + "\n")
        finally:
            _cleanup()

    with torch.inference_mode(), path.open("a", encoding="utf-8") as handle:
        if suite == "longbench":
            cases = lb.build_cases(tokenizer, selected, max_len=max_len)
            for case in selected:
                row = cases[case]
                ids = torch.tensor([row["ids"]], device=device)
                for method in methods:
                    if (case, method) in rows:
                        continue

                    def one(case=case, method=method, row=row, ids=ids):
                        t0 = time.perf_counter()
                        cache, mode = build_cache(model, ids[:, :-1], method, row["seed"], question_visible=True,
                                                  chunk=chunk, query_chunk=query_chunk)
                        stored = _cache_bytes(cache)
                        text, _ = greedy(model, tokenizer, cache, ids[:, -1:], row["max_new"])
                        save(handle, case, method, text, lb.score(row, text), time.perf_counter() - t0,
                             group=row["group"], kv_bytes=stored, prefill_mode=mode, prompt_tokens=int(ids.shape[1]))
                        del cache

                    attempt(case, method, one)
        else:
            if locomo_data is None:
                locomo_data = Path.home() / ".cache" / "kv_quantization" / "locomo10.json"
            cases, histories = lc.build_cases(tokenizer, selected, locomo_data, history_cap=history_cap,
                                              expected_sha256=locomo_sha256)
            for conversation in dict.fromkeys(cases[c]["conversation"] for c in selected):
                history = torch.tensor([histories[conversation]], device=device)
                conv_cases = [c for c in selected if cases[c]["conversation"] == conversation]
                for method in methods:
                    pending = [c for c in conv_cases if (c, method) not in rows]
                    if not pending:
                        continue
                    state: dict[str, Any] = {}

                    def build(conversation=conversation, history=history, method=method, state=state):
                        t0 = time.perf_counter()
                        base, mode = build_cache(model, history, method, 0, question_visible=False,
                                                 chunk=chunk, query_chunk=query_chunk)
                        state.update(base=base, mode=mode, stored=_cache_bytes(base), prefill_s=time.perf_counter() - t0)

                    attempt(f"{conversation}:*", method, build)
                    if "base" not in state:
                        continue                                   # the whole (conversation, method) failed; retried next run
                    for case in pending:
                        row = cases[case]

                        def answer(case=case, row=row, state=state, history=history, method=method):
                            t0 = time.perf_counter()
                            cache = copy.deepcopy(state["base"])
                            question = torch.tensor([lc.question_ids(tokenizer, row)], device=device)
                            text, _ = greedy(model, tokenizer, cache, question, lc.MAX_NEW)
                            save(handle, case, method, text, lc.locomo_score(row, text), time.perf_counter() - t0,
                                 group=row["group"], kv_bytes=state["stored"], prefill_mode=state["mode"],
                                 context_tokens=row["original_context_tokens"], retained_context_tokens=int(history.shape[1]),
                                 history_prefill_seconds=round(state["prefill_s"], 3))
                            del cache

                        attempt(case, method, answer)
                    del state["base"]
                    _cleanup()

    done = sum((c, m) in rows for c in selected for m in methods)
    progress(f"saved {done}/{len(selected) * len(methods)} evaluations to {path}"
             + (f"; {len(failures)} FAILED (see {err_path.name}) -- rerun to retry them" if failures else ""))
    return path
