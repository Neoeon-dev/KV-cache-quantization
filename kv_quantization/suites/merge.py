"""
Merge the five shards of a suite into validated tables.

Strict by default, as in the team's merge notebook: all five files must be present and complete, every (case, method)
must appear exactly once and belong to its shard's manifest, all rows must share one recipe, and every metric must be
valid.  Anything else raises with a message that names the problem.

``allow_partial=True`` merges whatever exists (for example while shards are still running, or after smoke tests with a
case limit).  Only cases for which EVERY method has a row are aggregated, so comparisons stay paired, and the report
states exactly how much of the suite it covers.

Outputs per suite (``<out>/<suite>/``): ``overall.csv``, ``by_group.csv``, ``paired_vs_fp.csv``, ``predictions.jsonl``,
``configuration.json``; plus ``<out>/summary.md``.  Cache size is each method's stored bytes divided by the FP cache's
bytes on the SAME case.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from kv_quantization.suites import SHARDS, SUITES, all_cases

__all__ = ["merge", "find_shard_files", "MergeError"]


class MergeError(ValueError):
    """The shard files cannot be combined (missing, duplicate, unexpected, incompatible or invalid)."""


def find_shard_files(inputs: list[Path]) -> dict[str, dict[int, Path]]:
    """Locate ``<suite>_shard_<n>.jsonl`` among the given files and (non-recursive) folders."""
    found: dict[str, dict[int, Path]] = {s: {} for s in SUITES}
    candidates: list[Path] = []
    for item in map(Path, inputs):
        candidates += sorted(item.glob("*.jsonl")) if item.is_dir() else [item]
    for path in candidates:
        for suite in SUITES:
            for shard in SHARDS:
                if path.name == f"{suite}_shard_{shard}.jsonl":
                    if shard in found[suite] and found[suite][shard].resolve() != path.resolve():
                        raise MergeError(f"{suite} shard {shard} appears twice: {found[suite][shard]} and {path}")
                    found[suite][shard] = path
    return found


def _read(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise MergeError(f"{path.name}: line {n} is not valid JSON ({exc})") from exc
    return rows


def _validate(suite: str, files: dict[int, Path], manifests: dict[int, list[str]], allow_partial: bool):
    rows: list[dict[str, Any]] = []
    recipe: dict[str, Any] | None = None
    seen: set[tuple[str, str]] = set()
    missing_files = [s for s in SHARDS if s not in files]
    if missing_files and not allow_partial:
        raise MergeError(f"{suite}: missing files: " + ", ".join(f"{suite}_shard_{s}.jsonl" for s in missing_files))
    if not files:
        raise MergeError(f"{suite}: no shard files found")

    for shard, path in sorted(files.items()):
        shard_rows = _read(path)
        for row in shard_rows:
            r = row["recipe"]
            if recipe is None:
                recipe = r
            elif r != recipe:
                diff = sorted(k for k in set(r) | set(recipe) if r.get(k) != recipe.get(k))
                raise MergeError(f"{path.name}: incompatible benchmark configuration (differs in: {diff})")
        if recipe is None:
            continue
        methods = recipe["methods"]
        if recipe["suite"] != suite:
            raise MergeError(f"{path.name}: recipe says suite {recipe['suite']!r}")
        expected = {(c, m) for c in manifests[shard] for m in methods}
        found: set[tuple[str, str]] = set()
        for row in shard_rows:
            key = (row["case"], row["method"])
            if row["shard"] != shard or key not in expected or key in seen:
                raise MergeError(f"{path.name}: unexpected or duplicate evaluation {key}")
            if not isinstance(row["score"], (int, float)) or not math.isfinite(row["score"]) or not 0 <= row["score"] <= 1 \
                    or not row["kv_bytes"] > 0:
                raise MergeError(f"{path.name}: invalid metrics for {key}")
            seen.add(key)
            found.add(key)
            rows.append(row)
        if found != expected and not allow_partial:
            raise MergeError(f"{path.name}: {len(expected - found)} evaluations missing. Finish this shard and re-upload it.")
    if recipe is None:
        raise MergeError(f"{suite}: the shard files contain no evaluations")
    return rows, recipe


def _round(x: float | None, nd: int = 2):
    return None if x is None else round(float(x), nd)


def _aggregate(rows: list[dict[str, Any]], methods: list[str], bootstrap: int, seed: int):
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_case[r["case"]][r["method"]] = r
    complete = {c: m for c, m in by_case.items() if all(x in m for x in methods)}
    n_total = len(by_case)
    if "fp" not in methods:
        raise MergeError("the 'fp' reference method is required to normalise cache sizes")
    cases = sorted(complete)
    for c in cases:
        for m, r in complete[c].items():
            r["_fp_bytes"] = complete[c]["fp"]["kv_bytes"]
            r["_stored_pct"] = 100.0 * r["kv_bytes"] / r["_fp_bytes"]

    def stats(selected: list[dict[str, Any]]) -> dict[str, Any]:
        s = [r["score"] for r in selected]
        se = statistics.stdev(s) / math.sqrt(len(s)) if len(s) > 1 else None
        return dict(cases=len(s), score_pct=_round(100 * statistics.fmean(s)), se_pct=_round(None if se is None else 100 * se),
                    mean_stored_kv_pct=_round(statistics.fmean(r["_stored_pct"] for r in selected)))

    overall = {m: stats([complete[c][m] for c in cases]) for m in methods}
    fp_score = overall["fp"]["score_pct"]
    for m in methods:
        overall[m]["pct_of_fp_score"] = _round(100 * overall[m]["score_pct"] / fp_score) if fp_score else None

    groups = sorted({complete[c]["fp"]["group"] for c in cases}, key=str)
    by_group = {(g, m): stats([complete[c][m] for c in cases if complete[c]["fp"]["group"] == g]) for g in groups for m in methods}

    rng = np.random.default_rng(seed)
    paired = {}
    fp_scores = np.array([complete[c]["fp"]["score"] for c in cases])
    for m in methods:
        if m == "fp" or not cases:
            continue
        diff = 100 * (np.array([complete[c][m]["score"] for c in cases]) - fp_scores)
        lo, hi = (np.percentile(diff[rng.integers(0, len(diff), (bootstrap, len(diff)))].mean(axis=1), [2.5, 97.5])
                  if bootstrap and len(diff) > 1 else (float("nan"), float("nan")))
        paired[m] = dict(cases=len(diff), mean_diff_pct=_round(diff.mean()), ci95_low=_round(lo), ci95_high=_round(hi),
                         better_than_fp=int((diff > 1e-9).sum()), worse_than_fp=int((diff < -1e-9).sum()),
                         same_as_fp=int((np.abs(diff) <= 1e-9).sum()))
    return overall, by_group, paired, len(cases), n_total


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def merge(inputs: list[str | Path], out_dir: str | Path, *, allow_partial: bool = False, bootstrap: int = 2000,
          seed: int = 0, manifests: dict[str, dict[int, list[str]]] | None = None) -> dict[str, dict[str, Any]]:
    """Validate and aggregate; write tables to ``out_dir``; return ``{suite: {...}}`` for programmatic use."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    found = find_shard_files([Path(i) for i in inputs])
    results: dict[str, dict[str, Any]] = {}
    for suite in SUITES:
        if not found[suite]:
            continue
        man = (manifests or {}).get(suite) or all_cases(suite)
        rows, recipe = _validate(suite, found[suite], man, allow_partial)
        methods = recipe["methods"]
        overall, by_group, paired, n_complete, n_cases = _aggregate(rows, methods, bootstrap, seed)
        total_cases = sum(len(v) for v in man.values())
        folder = out_dir / suite
        folder.mkdir(exist_ok=True)
        _write_csv(folder / "overall.csv", ["method", "cases", "score_pct", "se_pct", "mean_stored_kv_pct", "pct_of_fp_score"],
                   [[m, *(overall[m][k] for k in ("cases", "score_pct", "se_pct", "mean_stored_kv_pct", "pct_of_fp_score"))] for m in methods])
        _write_csv(folder / "by_group.csv", ["group", "method", "cases", "score_pct", "se_pct", "mean_stored_kv_pct"],
                   [[g, m, *(v[k] for k in ("cases", "score_pct", "se_pct", "mean_stored_kv_pct"))] for (g, m), v in by_group.items()])
        _write_csv(folder / "paired_vs_fp.csv", ["method", "cases", "mean_diff_pct", "ci95_low", "ci95_high", "better_than_fp", "worse_than_fp", "same_as_fp"],
                   [[m, *(v[k] for k in ("cases", "mean_diff_pct", "ci95_low", "ci95_high", "better_than_fp", "worse_than_fp", "same_as_fp"))] for m, v in paired.items()])
        clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
        (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in clean), encoding="utf-8")
        (folder / "configuration.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        results[suite] = dict(overall=overall, by_group=by_group, paired=paired, recipe=recipe,
                              cases_complete=n_complete, cases_seen=n_cases, cases_in_suite=total_cases,
                              partial=allow_partial and n_complete < total_cases, shards=sorted(found[suite]))
    if not results:
        raise MergeError("no <suite>_shard_<n>.jsonl files found in the inputs")
    (out_dir / "summary.md").write_text(_summary(results), encoding="utf-8")
    return results


def _summary(results: dict[str, dict[str, Any]]) -> str:
    L = ["# Merged shard results", ""]
    for suite, r in results.items():
        L.append(f"## {suite}")
        L.append(f"model {r['recipe']['model']} | cache revision {r['recipe']['cache_revision']} | {r['recipe']['protocol']}")
        if r["partial"]:
            L.append(f"\n> **PARTIAL**: {r['cases_complete']} of {r['cases_in_suite']} cases have every method "
                     f"(shards present: {r['shards']}). Do not quote these as suite scores.")
        L += ["", "| method | cases | score % | +- SE | stored KV % of FP | % of FP score | vs FP, mean diff [95% CI] |", "|---|---:|---:|---:|---:|---:|---|"]
        for m, o in r["overall"].items():
            p = r["paired"].get(m)
            diff = "-" if p is None else f"{p['mean_diff_pct']:+.2f} [{p['ci95_low']:+.2f}, {p['ci95_high']:+.2f}]"
            L.append(f"| {m} | {o['cases']} | {o['score_pct']} | {o['se_pct']} | {o['mean_stored_kv_pct']} | {o['pct_of_fp_score']} | {diff} |")
        L.append("")
    L.append("Scores are the suite's own metric (0-100). Intervals are percentile bootstrap over cases, paired with FP. "
             "With a few hundred cases at most, differences of a point or two are noise.")
    return "\n".join(L) + "\n"
