"""
Benchmark logic that needs no model: method parsing, statistics, aggregation, output
files, and the matrix loop's handling of skips, failures and resume (stub runner).

The statistics are where a silent mistake does the most damage -- a wrong interval or a
mis-paired comparison would make a weak result look strong -- so they are pinned to
hand-computed values.
"""

from __future__ import annotations

import csv
import json
import math

import pytest
import torch

from kv_quantization.benchmark import (
    PRESETS, SPEC_FIELDS, parse_method, pareto_frontier, row_key, run_matrix, summarise,
    wilson_interval, write_outputs,
)
from kv_quantization.config import KVQuantConfig


# --------------------------------------------------------------------------- #
# method names
# --------------------------------------------------------------------------- #
def test_parse_reference_and_plain_methods() -> None:
    assert parse_method("fp").config is None and parse_method("fp").bits == 16
    assert parse_method("int8").config == KVQuantConfig.int8()
    assert parse_method("kivi4").config == KVQuantConfig.kivi(bits=4)
    assert parse_method("kivi2-g16").config == KVQuantConfig.kivi(bits=2, group_size=16)


@pytest.mark.parametrize(
    "name, method, policy, frac",
    [
        ("kivi2-p5-attention_sum", "attention_sum", "none", 0.05),
        ("kivi4-p2-random", "random", "none", 0.02),
        ("kivi2-p5-key_l2", "key_l2", "none", 0.05),
        ("kivi2-p5-sinkkey", "key_l2", "pin", 0.05),
        ("kivi2-p5-key_l2+sink", "key_l2", "pin", 0.05),
        ("kivi2-p5-random+sink", "random", "pin", 0.05),
        ("kivi2-p5-attention_sum-nosink", "attention_sum", "exclude", 0.05),
        ("kivi4-p2.5-attention_max", "attention_max", "none", 0.025),
    ],
)
def test_parse_protected_methods(name, method, policy, frac) -> None:
    spec = parse_method(name)
    c = spec.config
    assert (c.saliency_method, c.sink_policy) == (method, policy)
    assert c.protected_fraction == pytest.approx(frac)
    assert spec.label == name and spec.bits == int(name[4])


def test_sinkkey_alias_equals_the_named_baseline_preset() -> None:
    assert parse_method("kivi2-p5-sinkkey").config == KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05)


def test_needs_hook_only_for_attention_methods() -> None:
    assert parse_method("kivi2-p5-attention_sum").needs_hook
    assert not parse_method("kivi2-p5-sinkkey").needs_hook
    assert not parse_method("kivi2-p5-random").needs_hook
    assert not parse_method("kivi4").needs_hook and not parse_method("fp").needs_hook


@pytest.mark.parametrize("bad", ["", "fp16", "kivi3", "kivi2-p5", "kivi2-p5-bogus", "kivi2-px-random", "int4"])
def test_parse_rejects_unknown_names(bad) -> None:
    with pytest.raises(ValueError):
        parse_method(bad)


def test_every_preset_method_parses_and_presets_match_the_spec_matrix() -> None:
    for name, p in PRESETS.items():
        for m in p["methods"]:
            parse_method(m)
    full = PRESETS["full"]
    assert full["context_tokens"] == [8192, 16384, 32256]      # 32,256 = 252 x 128: fits under 32,768
    assert full["depths"] == [0.1, 0.25, 0.5, 0.75, 0.9]
    assert len(full["methods"]) == 4 + 2 * 2 * 3               # fp,int8,kivi4,kivi2 + {4,2}bit x {2,5}% x 3 selectors
    assert all(c % 128 == 0 for c in full["context_tokens"])   # empty residual: every needle gets compressed


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
# (1, 20) derived by hand: p=.05, z^2=3.8416, denom=1.19208, centre=.14604/1.19208=.12251,
# half=1.96*sqrt(.002375+.002401)/1.19208=.11363  ->  [0.0089, 0.2361]
@pytest.mark.parametrize(
    "k, n, lo, hi",
    [(0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0), (5, 10, 0.2366, 0.7634), (1, 20, 0.0089, 0.2361)],
)
def test_wilson_interval_matches_reference_values(k, n, lo, hi) -> None:
    got_lo, got_hi = wilson_interval(k, n)
    assert got_lo == pytest.approx(lo, abs=1e-3) and got_hi == pytest.approx(hi, abs=1e-3)


def test_wilson_interval_is_sane_and_handles_empty() -> None:
    assert all(math.isnan(x) for x in wilson_interval(0, 0))
    for k in range(0, 31):
        lo, hi = wilson_interval(k, 30)
        assert 0.0 <= lo <= k / 30 <= hi <= 1.0
    assert (wilson_interval(50, 100)[1] - wilson_interval(50, 100)[0]) < (wilson_interval(5, 10)[1] - wilson_interval(5, 10)[0])


def test_pareto_frontier_flags_dominated_points() -> None:
    pts = [
        {"method": "a", "memory_saved_percent": 0, "accuracy": 1.0},
        {"method": "b", "memory_saved_percent": 50, "accuracy": 0.9},
        {"method": "c", "memory_saved_percent": 50, "accuracy": 0.7},    # dominated by b
        {"method": "d", "memory_saved_percent": 75, "accuracy": 0.5},
        {"method": "e", "memory_saved_percent": 40, "accuracy": 0.5},    # dominated by b, d
        {"method": "f", "memory_saved_percent": 75, "accuracy": 0.5},    # ties with d: neither dominates
    ]
    on = {p["method"]: p["on_frontier"] for p in pareto_frontier(pts)}
    assert on == {"a": True, "b": True, "c": False, "d": True, "e": False, "f": True}


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _row(method, ctx, depth, seed, em, status="ok", reduction=0.0, reason=None, **kw):
    r = {"model": "m", "method": method, "bits": 16, "group_size": None, "residual_length": None,
         "protected_fraction": 0.0, "saliency_method": None, "context_tokens": ctx, "needle_depth": depth,
         "seed": seed, "exact_match": em if status == "ok" else None, "kv_bytes": 1000 if status == "ok" else None,
         "peak_allocated_bytes": None, "ttft_ms": 10.0 if status == "ok" else None,
         "decode_ms_per_token": 2.0 if status == "ok" else None, "status": status, "reason": reason,
         "kv_reduction_percent": reduction if status == "ok" else None, "score_ms": 0.0}
    r.update(kw)
    return r


def _grid(method, correct_mask, reduction):
    """One row per (ctx 100/200, depth .1/.5, seed 0/1/2) = 12 examples in a fixed order."""
    keys = [(c, d, s) for c in (100, 200) for d in (0.1, 0.5) for s in (0, 1, 2)]
    return [_row(method, c, d, s, bool(correct_mask[i]), reduction=reduction) for i, (c, d, s) in enumerate(keys)]


def test_summary_accuracy_ci_and_paired_loss() -> None:
    fp = _grid("fp", [1] * 12, 0.0)                         # 12/12
    a = _grid("A", [1] * 9 + [0] * 3, 75.0)                 # 9/12; fails examples 10,11,12
    b = _grid("B", [0, 1] + [1] * 10, 50.0)                 # 11/12; fails example 1
    s = summarise(fp + a + b)

    assert s["by_method"]["fp"]["accuracy"] == 1.0 and s["by_method"]["A"]["n_correct"] == 9
    assert s["by_method"]["A"]["ci95"] == pytest.approx(list(wilson_interval(9, 12)))
    assert s["paired_vs_fp"]["A"]["accuracy_loss_pp"] == pytest.approx(25.0)
    assert s["paired_vs_fp"]["A"]["fp_right_method_wrong"] == 3 and s["paired_vs_fp"]["A"]["fp_wrong_method_right"] == 0
    assert s["paired_vs_fp"]["B"]["accuracy_loss_pp"] == pytest.approx(100 / 12)
    assert s["by_method"]["A"]["memory_saved_percent"] == 75.0
    assert not s["warnings"]
    assert s["by_context"]["A"]["100"]["n"] == 6 and s["by_depth"]["A"]["0.5"]["n"] == 6
    pareto = {p["method"]: p for p in s["pareto"]}
    assert pareto["fp"]["on_frontier"] and pareto["A"]["on_frontier"] and pareto["B"]["on_frontier"]


def test_paired_comparison_uses_only_examples_both_methods_completed() -> None:
    fp = _grid("fp", [1] * 12, 0.0)
    a = _grid("A", [1] * 12, 50.0)
    a[0] = _row("A", 100, 0.1, 0, None, status="failed", reason="CUDA out of memory")
    s = summarise(fp + a)
    assert s["by_method"]["A"]["n_ok"] == 11 and s["by_method"]["A"]["n_failed"] == 1
    assert s["paired_vs_fp"]["A"]["n_paired"] == 11
    assert any("failed" in w for w in s["warnings"])


def test_weak_fp_baseline_and_residual_needles_raise_warnings() -> None:
    fp = _grid("fp", [1] * 6 + [0] * 6, 0.0)                # 50% FP recall
    s = summarise(fp)
    assert any("FP baseline recall is only 50%" in w for w in s["warnings"])
    rows = _grid("fp", [1] * 12, 0.0) + [dict(r, needle_in_residual=True) for r in _grid("X", [1] * 12, 50.0)]
    assert any("residual" in w for w in summarise(rows)["warnings"])
    assert any("no FP reference" in w for w in summarise(_grid("A", [1] * 12, 50.0))["warnings"])


def test_skipped_rows_are_counted_but_not_scored() -> None:
    rows = _grid("fp", [1] * 12, 0.0) + [_row("fp", 999999, 0.5, 0, None, status="skipped", reason="too long")]
    s = summarise(rows)
    assert s["counts"] == {"rows": 13, "ok": 12, "failed": 0, "skipped": 1}
    assert s["by_method"]["fp"]["n_skipped"] == 1 and s["by_method"]["fp"]["accuracy"] == 1.0


# --------------------------------------------------------------------------- #
# output files
# --------------------------------------------------------------------------- #
def test_outputs_have_spec_columns_first_and_keep_failures_with_reasons(tmp_path) -> None:
    rows = _grid("fp", [1] * 12, 0.0) + _grid("A", [1] * 12, 70.0)
    rows.append(_row("A", 100, 0.9, 5, None, status="failed", reason="CUDA out of memory"))
    rows.append(_row("A", 99999, 0.5, 0, None, status="skipped", reason="needs more tokens than the model allows"))
    paths = write_outputs(rows, tmp_path, env={"torch": "x", "gpu_name": None})

    with paths["csv"].open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames[: len(SPEC_FIELDS)] == SPEC_FIELDS
        out = list(reader)
    assert len(out) == len(rows)
    bad = [r for r in out if r["status"] != "ok"]
    assert {r["status"] for r in bad} == {"failed", "skipped"} and all(r["reason"] for r in bad)
    assert all(r["exact_match"] == "" for r in bad)             # None -> empty, never "False"

    pareto = list(csv.DictReader(paths["pareto_csv"].open(newline="", encoding="utf-8")))
    assert {r["method"] for r in pareto} == {"fp", "A"}
    assert set(pareto[0]) == {"method", "memory_saved_percent", "accuracy", "ci95_low", "ci95_high", "n", "on_frontier"}
    md = paths["summary_md"].read_text(encoding="utf-8")
    assert "Per method" in md and "failed 1" in md
    assert json.loads(paths["summary_json"].read_text())["counts"]["failed"] == 1
    assert json.loads(paths["env"].read_text())["torch"] == "x"


# --------------------------------------------------------------------------- #
# the matrix loop (stub model + stub runner)
# --------------------------------------------------------------------------- #
class _Cfg:
    max_position_embeddings = 1000

    def get_text_config(self, decoder=True):
        return self


class _StubModel:
    config = _Cfg()

    def parameters(self):
        return iter([torch.zeros(1)])


def _stub_runner(log, fail_on=None):
    def runner(model, tok, model_id, spec, ctx, depth, seed, max_new, copies, example=None, protocol="query_blind"):
        log.append((spec.label, ctx, depth, seed))
        if fail_on and fail_on(spec.label, ctx, depth, seed):
            raise fail_on.exc
        return _row(spec.label, ctx, depth, seed, True, reduction=10.0, protocol=protocol)
    return runner


def _factory(*a, **k):
    return None


def _run(tmp_path, log, methods=("fp", "kivi4"), contexts=(100, 200), depths=(0.1,), seeds=2, **kw):
    return run_matrix(
        _StubModel(), None, "stub", [parse_method(m) for m in methods], list(contexts), list(depths),
        range(seeds), tmp_path / "results.jsonl", runner=_stub_runner(log, kw.pop("fail_on", None)),
        example_factory=_factory, progress=lambda s: None, **kw,
    )


def test_matrix_covers_every_cell_and_streams_to_jsonl(tmp_path) -> None:
    log: list = []
    rows = _run(tmp_path, log, warmup=False)
    assert len(rows) == 2 * 1 * 2 * 2 == len({row_key(r) for r in rows})
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    assert len(lines) == len(rows) and all(json.loads(l)["status"] == "ok" for l in lines)


def test_warmup_runs_once_per_method_at_the_smallest_context_and_is_not_recorded(tmp_path) -> None:
    log: list = []
    rows = _run(tmp_path, log, warmup=True)
    warm = log[:2]
    assert [w[0] for w in warm] == ["fp", "kivi4"] and all(w[1] == 100 for w in warm)
    assert len(rows) == 8 and len(log) == 8 + 2          # 2 warm-ups were run but never recorded


def test_oversized_contexts_are_skipped_with_a_reason_not_run(tmp_path) -> None:
    log: list = []
    rows = _run(tmp_path, log, contexts=(100, 990), warmup=False)
    skipped = [r for r in rows if r["status"] == "skipped"]
    assert len(skipped) == 4 and all(r["context_tokens"] == 990 and "max_position_embeddings" in r["reason"] for r in skipped)
    assert all(c[1] != 990 for c in log), "a skipped row must never reach the runner"


def test_failures_are_recorded_and_the_matrix_continues(tmp_path) -> None:
    log: list = []

    class OutOfMemoryError(RuntimeError):
        pass

    def fail_on(label, ctx, depth, seed):
        return label == "kivi4" and ctx == 100 and seed == 0

    fail_on.exc = OutOfMemoryError("CUDA out of memory. Tried to allocate 20 GiB")
    rows = _run(tmp_path, log, fail_on=fail_on, warmup=False)
    failed = [r for r in rows if r["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["reason"] == "CUDA out of memory"
    assert sum(r["status"] == "ok" for r in rows) == 7                       # everything else still ran

    def other(label, ctx, depth, seed):
        return label == "fp" and ctx == 200

    other.exc = ValueError("boom")
    rows = _run(tmp_path / "b", [], fail_on=other, warmup=False)
    assert any(r["status"] == "failed" and r["reason"] == "ValueError: boom" for r in rows)


def test_fail_fast_raises(tmp_path) -> None:
    def always(label, ctx, depth, seed):
        return True

    always.exc = ValueError("stop")
    with pytest.raises(ValueError, match="stop"):
        _run(tmp_path, [], fail_on=always, warmup=False, fail_fast=True)


def test_resume_skips_finished_rows_and_retries_failed_ones(tmp_path) -> None:
    class OOM(RuntimeError):
        pass

    def fail_on(label, ctx, depth, seed):
        return label == "kivi4" and seed == 1

    fail_on.exc = OOM("boom")
    first: list = []
    r1 = _run(tmp_path, first, fail_on=fail_on, warmup=False)
    assert sum(r["status"] == "failed" for r in r1) == 2 and len(first) == 8

    second: list = []
    r2 = _run(tmp_path, second, warmup=False, resume=True)                   # no failure injected this time
    assert len(second) == 2, "only the 2 previously failed cells should be re-run"
    assert {(l[0], l[3]) for l in second} == {("kivi4", 1)}
    assert len(r2) == 8 and all(r["status"] == "ok" for r in r2)
    assert len({row_key(r) for r in r2}) == 8                                 # no duplicates after resume


# --------------------------------------------------------------------------- #
# timing noise: paired ratios and the spread warning
# --------------------------------------------------------------------------- #
def _timed(method, ctx, depth, seed, decode, ttft=None, **kw):
    return _row(method, ctx, depth, seed, True, decode_ms_per_token=decode,
                ttft_ms=ttft if ttft is not None else decode * 10, **kw)


def test_paired_timing_ratio_cancels_contention_that_absolute_medians_absorb() -> None:
    # examples 3 and 4 hit a contention burst (3x slower for EVERY method); A only survived those two
    fp = [_timed("fp", 100, 0.5, s, d) for s, d in enumerate([100, 100, 300, 300])]
    a = [_row("A", 100, 0.5, s, None, status="failed", reason="oom") for s in (0, 1)]
    a += [_timed("A", 100, 0.5, s, d) for s, d in ((2, 450), (3, 450))]
    s = summarise(fp + a)

    assert s["by_method"]["A"]["decode_ms_per_token_median"] == 450          # absolute: 2.25x the FP median (200)
    assert s["by_method"]["fp"]["decode_ms_per_token_median"] == 200
    t = s["timing_vs_fp"]["A"]
    assert t["n_paired"] == 2
    assert t["decode_ratio_median"] == pytest.approx(1.5)                    # the true relative cost
    assert t["ttft_ratio_median"] == pytest.approx(1.5)


def test_timing_ratio_uses_only_examples_with_both_rows_and_skips_fp() -> None:
    rows = [_timed("fp", 100, 0.5, s, 100) for s in range(3)] + [_timed("A", 100, 0.5, s, 200) for s in range(5)]
    t = summarise(rows)["timing_vs_fp"]
    assert "fp" not in t and t["A"]["n_paired"] == 3 and t["A"]["decode_ratio_median"] == pytest.approx(2.0)
    assert summarise([_timed("A", 100, 0.5, 0, 50)])["timing_vs_fp"] == {}      # no FP rows -> no ratios


def test_noisy_timings_trigger_a_warning_and_steady_ones_do_not() -> None:
    noisy = [_timed("A", 100, 0.5, s, d) for s, d in enumerate([100, 120, 400])]
    steady = [_timed("B", 100, 0.5, s, d) for s, d in enumerate([100, 110, 120])]
    s = summarise(noisy + steady)
    assert any(w.startswith("A: decode time varies 4.0x") for w in s["warnings"])
    assert not any(w.startswith("B:") for w in s["warnings"])
    assert s["by_method"]["A"]["decode_spread_max_over_min"] == pytest.approx(4.0)
    # fewer than 3 rows: a spread is not meaningful, so no warning
    two = summarise([_timed("C", 100, 0.5, 0, 10), _timed("C", 100, 0.5, 1, 1000)])
    assert not any("decode time varies" in w for w in two["warnings"])
    assert two["by_method"]["C"]["decode_spread_max_over_min"] is None


def test_markdown_shows_the_ratio_columns_and_the_frontier_caveat(tmp_path) -> None:
    rows = [_timed("fp", 100, 0.5, s, 100) for s in range(3)] + [_timed("A", 100, 0.5, s, 150, reduction=60.0) for s in range(3)]
    md = write_outputs(rows, tmp_path)["summary_md"].read_text(encoding="utf-8")
    assert "decode x FP" in md and "TTFT x FP" in md and "| 1.50 |" in md
    assert "POINT ESTIMATES only" in md


def test_matrix_records_wall_seconds_for_runs_that_executed_only(tmp_path) -> None:
    log: list = []

    def fail_on(label, ctx, depth, seed):
        return label == "kivi4" and ctx == 100

    fail_on.exc = ValueError("x")
    rows = _run(tmp_path, log, contexts=(100, 990), fail_on=fail_on, warmup=False)
    ok = [r for r in rows if r["status"] == "ok"]
    assert ok and all(isinstance(r["wall_seconds"], float) and r["wall_seconds"] >= 0 for r in ok)
    assert all("wall_seconds" not in r for r in rows if r["status"] != "ok")       # never invented
    assert {r["status"] for r in rows} == {"ok", "failed", "skipped"}


# --------------------------------------------------------------------------- #
# eviction hybrids: names and presets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, kind, budget, bits, frac, method, policy",
    [
        ("snaphedge-b10", "snaphedge", 0.10, 16, 0.0, "attention_sum", "none"),
        ("snaphedge-b10-fp16", "snaphedge", 0.10, 16, 0.0, "attention_sum", "none"),
        ("snapkv-b20", "snapkv", 0.20, 16, 0.0, "attention_sum", "none"),
        ("snapkv-b10-kivi4", "snapkv", 0.10, 4, 0.0, "attention_sum", "none"),
        ("snaphedge-b10-kivi2", "snaphedge", 0.10, 2, 0.0, "attention_sum", "none"),
        ("snaphedge-b10-kivi4-p5-sinkkey", "snaphedge", 0.10, 4, 0.05, "key_l2", "pin"),
        ("snaphedge-b10-kivi4-p5-attention_sum", "snaphedge", 0.10, 4, 0.05, "attention_sum", "none"),
        ("snaphedge-b10-kivi4-p5-random+sink", "snaphedge", 0.10, 4, 0.05, "random", "pin"),
        ("snaphedge-b7.5-kivi4", "snaphedge", 0.075, 4, 0.0, "attention_sum", "none"),
    ],
)
def test_parse_eviction_methods(name, kind, budget, bits, frac, method, policy) -> None:
    spec = parse_method(name)
    c = spec.config
    assert (c.eviction, c.key_bits, c.value_bits) == (kind, bits, bits) and spec.bits == bits
    assert c.keep_budget == pytest.approx(budget) and c.protected_fraction == pytest.approx(frac)
    assert (c.saliency_method, c.sink_policy) == (method, policy)
    assert spec.needs_hook, "every eviction method needs the attention hook"
    assert c.residual_length == 64, "team spec: the last 64 tokens stay FP16"
    assert c.fp16_survivors == (bits == 16)


def test_eviction_residual_default_is_64_but_an_explicit_value_wins_and_plain_methods_keep_128() -> None:
    assert parse_method("snaphedge-b10-kivi4").config.residual_length == 64
    assert parse_method("snaphedge-b10-kivi4", residual_length=128).config.residual_length == 128
    assert parse_method("kivi4").config.residual_length == 128
    assert parse_method("kivi4", residual_length=64).config.residual_length == 64


@pytest.mark.parametrize("bad", ["snaphedge-10", "snaphedge-b", "snaphedge-b10-kivi3", "snaphedge-b10-fp16-p5-random",
                                 "snaphedge-b10-kivi4-p5-bogus", "snaphedge-b10-kivi4-p5-attention_max", "snapkv-b0",
                                 "snapkv-b10-int8", "hedge-b10"])
def test_eviction_names_that_make_no_sense_are_rejected(bad) -> None:
    with pytest.raises(ValueError):
        parse_method(bad)


def test_hybrid_preset_compares_eviction_against_plain_quantization_at_the_team_budget() -> None:
    p = PRESETS["hybrid"]
    names = set(p["methods"])
    assert {"fp", "kivi4", "snapkv-b10-kivi4", "snaphedge-b10-kivi4", "snaphedge-b10"} <= names
    assert any("-p5-sinkkey" in m for m in names) and any("-p5-attention_sum" in m for m in names)
    assert all(c % 128 == 0 for c in p["context_tokens"])
    for m in p["methods"]:
        parse_method(m)


def test_summary_reports_needle_survival_for_eviction_methods_only() -> None:
    fp = _grid("fp", [1] * 12, 0.0)
    ev = [dict(r, needle_kept_fraction=0.5, evicted_fraction=0.9) for r in _grid("snaphedge-b10", [1] * 12, 85.0)]
    s = summarise(fp + ev)
    assert s["by_method"]["snaphedge-b10"]["needle_kept_fraction_mean"] == pytest.approx(0.5)
    assert s["by_method"]["snaphedge-b10"]["evicted_fraction_mean"] == pytest.approx(0.9)
    assert s["by_method"]["fp"]["needle_kept_fraction_mean"] is None
    md = write_outputs(fp + ev, __import__("pathlib").Path(__import__("tempfile").mkdtemp()))["summary_md"].read_text(encoding="utf-8")
    assert "Eviction diagnostics" in md and "never influences it" in md
    assert "Eviction diagnostics" not in write_outputs(fp, __import__("pathlib").Path(__import__("tempfile").mkdtemp()))["summary_md"].read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# protocols are different experiments and must never be mixed
# --------------------------------------------------------------------------- #
def test_row_key_includes_the_protocol_so_the_two_never_collide_or_resume_into_each_other(tmp_path) -> None:
    blind = _row("fp", 100, 0.5, 0, True)
    aware = dict(blind, protocol="query_aware")
    assert row_key(blind) != row_key(aware)
    assert row_key({k: v for k, v in blind.items() if k != "protocol"}) == row_key(dict(blind, protocol="query_blind")), \
        "rows written before the protocol existed count as query_blind"

    log: list = []
    _run(tmp_path, log, warmup=False)                                           # a complete query_blind run
    log2: list = []
    rows = _run(tmp_path, log2, warmup=False, resume=True, protocol="query_aware")
    assert len(log2) == 8, "resuming under another protocol must redo everything, not skip the blind rows"
    assert {r["protocol"] for r in rows} == {"query_blind", "query_aware"}


def test_summary_pairs_only_within_a_protocol_and_warns_when_rows_are_pooled() -> None:
    fp_blind = [_row("fp", 100, 0.5, s, True) for s in range(3)]
    a_blind = [_row("A", 100, 0.5, s, True) for s in range(3)]
    fp_aware = [_row("fp", 100, 0.5, s, False, protocol="query_aware") for s in range(3)]     # FP fails here
    a_aware = [_row("A", 100, 0.5, s, True, protocol="query_aware") for s in range(3)]
    s = summarise(fp_blind + a_blind + fp_aware + a_aware)
    assert s["paired_vs_fp"]["A"]["n_paired"] == 6
    # blind: both right; aware: FP wrong, A right -> loss must be (6 - 6)/6 = 0 only if pairing stayed inside protocols
    assert s["paired_vs_fp"]["A"]["fp_wrong_method_right"] == 3 and s["paired_vs_fp"]["A"]["fp_right_method_wrong"] == 0
    assert any("protocols" in w and "separately" in w for w in s["warnings"])
    assert not any("protocols" in w for w in summarise(fp_blind + a_blind)["warnings"])


def test_a_bad_protocol_is_rejected_by_the_runner() -> None:
    from kv_quantization.benchmark import run_one

    with pytest.raises(ValueError, match="protocol must be one of"):
        run_one(None, None, "m", parse_method("fp"), 100, 0.5, 0, protocol="blindfolded")


def test_eviction_summary_shows_the_joint_survival_column() -> None:
    fp = _grid("fp", [1] * 12, 0.0)
    ev = [dict(r, needle_kept_fraction=0.9, needle_fully_kept_fraction=0.2, evicted_fraction=0.8)
          for r in _grid("snapkv-b20", [0] * 12, 80.0)]
    s = summarise(fp + ev)
    assert s["by_method"]["snapkv-b20"]["needle_fully_kept_fraction_mean"] == pytest.approx(0.2)
    md = write_outputs(fp + ev, __import__("pathlib").Path(__import__("tempfile").mkdtemp()))["summary_md"].read_text(encoding="utf-8")
    assert "IN FULL, same head" in md and "| 20% |" in md and "ALL its tokens in the same head" in md


# --------------------------------------------------------------------------- #
# our selectors as eviction policies: names and the merged preset
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, kind, hook",
    [
        ("random-b10-kivi4", "random", False), ("randsink-b10-kivi4", "randsink", False),
        ("keynorm-b10-kivi4", "keynorm", False), ("sinkkey-b10-kivi4", "sinkkey", False),
        ("sinkkey-b10", "sinkkey", False), ("random-b20-fp16", "random", False),
        ("snaphedge-b10-kivi4", "snaphedge", True), ("snapkv-b10-kivi4", "snapkv", True),
    ],
)
def test_parse_our_selectors_as_eviction_policies(name, kind, hook) -> None:
    spec = parse_method(name)
    assert spec.config.eviction == kind and spec.needs_hook is hook
    assert spec.config.residual_length == 64


@pytest.mark.parametrize("bad", ["random-b10-kivi4-p5-attention_sum", "sinkkey-b10-kivi4-p5-attention_sum",
                                 "oracle-b10", "random-10"])
def test_our_selectors_reject_an_attention_scored_protected_tier_and_unknown_names(bad) -> None:
    with pytest.raises(ValueError):
        parse_method(bad)


def test_hybrid_preset_pairs_every_attention_method_with_a_budget_matched_control_in_both_stages() -> None:
    names = set(PRESETS["hybrid"]["methods"])
    # stage 1 (which tokens exist): attention-based vs our selectors, same budget and storage
    assert {"snapkv-b10-kivi4", "snaphedge-b10-kivi4", "random-b10-kivi4", "sinkkey-b10-kivi4"} <= names
    # stage 2 (which survivors stay FP16): attention vs ours, including the random control
    assert {"snaphedge-b10-kivi4-p5-attention_sum", "snaphedge-b10-kivi4-p5-sinkkey",
            "snaphedge-b10-kivi4-p5-random"} <= names
    assert "fp" in names and "kivi4" in names and "snaphedge-b10" in names
    for m in names:
        parse_method(m)


# --------------------------------------------------------------------------- #
# timing is only paired within a session (a --resume appends rows measured under different load)
# --------------------------------------------------------------------------- #
def test_matrix_stamps_every_executed_row_with_its_session_and_resume_starts_a_new_one(tmp_path) -> None:
    rows1 = _run(tmp_path, [], warmup=False)
    s1 = {r["session"] for r in rows1}
    assert len(s1) == 1 and next(iter(s1))
    rows2 = _run(tmp_path, [], warmup=False, resume=True, contexts=(100, 200, 300))
    new = [r for r in rows2 if r["context_tokens"] == 300]
    old = [r for r in rows2 if r["context_tokens"] != 300]
    assert {r["session"] for r in old} == s1, "resumed rows keep the session that measured them"
    assert len({r["session"] for r in new}) == 1 and {r["session"] for r in new}.isdisjoint(s1)


def test_timing_is_not_paired_across_sessions_and_the_summary_says_so() -> None:
    fp = [_timed("fp", 100, 0.5, s, 300, session="A") for s in range(3)]                # a loaded machine
    same = [_timed("X", 100, 0.5, s, 450, session="A") for s in range(3)]               # same session: ratio 1.5
    later = [_timed("Y", 100, 0.5, s, 150, session="B") for s in range(3)]              # quiet machine, later session
    s = summarise(fp + same + later)
    assert s["timing_vs_fp"]["X"]["decode_ratio_median"] == pytest.approx(1.5)
    assert s["timing_vs_fp"]["Y"]["n_paired"] == 0 and s["timing_vs_fp"]["Y"]["decode_ratio_median"] is None, \
        "0.5x would be a load artefact, not a speedup"
    assert any("DIFFERENT session" in w and "3 row(s)" in w for w in s["warnings"])
    # accuracy pairing is deterministic and is NOT affected by sessions
    assert s["paired_vs_fp"]["Y"]["n_paired"] == 3


def test_rows_from_before_sessions_existed_still_pair_with_each_other() -> None:
    fp = [_timed("fp", 100, 0.5, s, 100) for s in range(3)]
    a = [_timed("A", 100, 0.5, s, 200) for s in range(3)]
    s = summarise(fp + a)
    assert s["timing_vs_fp"]["A"]["decode_ratio_median"] == pytest.approx(2.0)
    assert not any("DIFFERENT session" in w for w in s["warnings"])


# --------------------------------------------------------------------------- #
# needle survival: per head, never the union (regression for a real mistake)
# --------------------------------------------------------------------------- #
def test_needle_survival_is_counted_per_head_not_as_the_union_of_the_heads() -> None:
    from kv_quantization.benchmark import needle_survival

    span = torch.tensor([1, 2, 3, 9])
    layer = torch.tensor([[0, 1, 2, 7], [2, 3, 4, 8]])          # head 0 keeps {1,2}; head 1 keeps {2,3}
    r = needle_survival(span, [layer])
    assert r["per_head"] == pytest.approx(0.5)                   # 2 of 4 in each head
    assert r["any_head"] == pytest.approx(0.75)                  # {1,2,3} in the union: the number that misled
    assert r["full"] == 0.0
    assert r["per_head"] < r["any_head"]

    # independent random heads: the union is ~1-(1-p)^2, far above the per-head rate
    g = torch.Generator().manual_seed(0)
    n, keep = 740, 128
    span = torch.arange(300, 315)
    layers = [torch.stack([torch.sort(torch.randperm(n, generator=g)[:keep]).values for _ in range(2)]) for _ in range(200)]
    r = needle_survival(span, layers)
    p = keep / n
    assert r["per_head"] == pytest.approx(p, abs=0.01)
    assert r["any_head"] == pytest.approx(1 - (1 - p) ** 2, abs=0.01) and r["any_head"] > 1.7 * r["per_head"]
    assert r["full"] == 0.0


def test_needle_survival_full_requires_every_token_in_the_same_head() -> None:
    from kv_quantization.benchmark import needle_survival

    span = torch.tensor([5, 6, 7])
    layer = torch.tensor([[5, 6, 7, 20], [5, 6, 30, 40]])        # head 0 keeps all three; head 1 loses token 7
    r = needle_survival(span, [layer, layer])
    assert r["full"] == pytest.approx(0.5) and r["per_head"] == pytest.approx((1 + 2 / 3) / 2)
    assert r["any_head"] == pytest.approx(1.0)
    assert r["full"] <= r["per_head"] <= r["any_head"]
    assert needle_survival(span, []) == {"per_head": None, "any_head": None, "full": None}


def test_summary_and_markdown_keep_the_three_survival_measures_apart() -> None:
    fp = _grid("fp", [1] * 12, 0.0)
    ev = [dict(r, needle_kept_fraction=0.30, needle_kept_any_head_fraction=0.50, needle_fully_kept_fraction=0.10,
               evicted_fraction=0.8) for r in _grid("snapkv-b20", [0] * 12, 80.0)]
    s = summarise(fp + ev)["by_method"]["snapkv-b20"]
    assert (s["needle_kept_fraction_mean"], s["needle_kept_any_head_fraction_mean"], s["needle_fully_kept_fraction_mean"]) \
        == (pytest.approx(0.30), pytest.approx(0.50), pytest.approx(0.10))
    md = write_outputs(fp + ev, __import__("pathlib").Path(__import__("tempfile").mkdtemp()))["summary_md"].read_text(encoding="utf-8")
    assert "per head" in md and "at least one KV head" in md and "| 30% | 50% | 10% |" in md
