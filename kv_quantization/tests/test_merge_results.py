"""scripts/merge_results.py: combine results from several processes or sessions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "merge_results.py"


@pytest.fixture(scope="module")
def mr():
    spec = importlib.util.spec_from_file_location("merge_results", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(method, seed, status="ok", em=True, **kw):
    r = {"model": "m", "method": method, "bits": 2, "group_size": 32, "residual_length": 128,
         "protected_fraction": 0.0, "saliency_method": None, "context_tokens": 640, "needle_depth": 0.5,
         "seed": seed, "exact_match": em if status == "ok" else None,
         "kv_bytes": 100 if status == "ok" else None, "peak_allocated_bytes": None,
         "ttft_ms": 5.0 if status == "ok" else None, "decode_ms_per_token": 1.0 if status == "ok" else None,
         "status": status, "reason": None if status == "ok" else "r", "kv_reduction_percent": 50.0 if status == "ok" else None}
    r.update(kw)
    return r


def _write(d: Path, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d


def test_disjoint_inputs_are_concatenated(mr, tmp_path) -> None:
    a = _write(tmp_path / "a", [_row("fp", 0), _row("fp", 1)])
    b = _write(tmp_path / "b", [_row("kivi2", 0), _row("kivi2", 1)])
    rows, notes = mr.merge([a, b])
    assert len(rows) == 4 and notes == []


def test_ok_beats_failed_beats_skipped_regardless_of_input_order(mr, tmp_path) -> None:
    ok, failed, skipped = _row("A", 0, em=True), _row("A", 0, status="failed"), _row("A", 0, status="skipped")
    for order in ([ok, failed, skipped], [skipped, failed, ok], [failed, ok, skipped]):
        dirs = [_write(tmp_path / f"{'-'.join(r['status'] for r in order)}-{i}", [r]) for i, r in enumerate(order)]
        rows, notes = mr.merge(dirs)
        assert len(rows) == 1 and rows[0]["status"] == "ok"
        assert len(notes) == 2, "every conflict must be reported, not silently resolved"


def test_between_equal_statuses_the_later_input_wins(mr, tmp_path) -> None:
    a = _write(tmp_path / "a", [_row("A", 0, em=False)])
    b = _write(tmp_path / "b", [_row("A", 0, em=True)])
    rows, _ = mr.merge([a, b])
    assert rows[0]["exact_match"] is True
    rows, _ = mr.merge([b, a])
    assert rows[0]["exact_match"] is False


def test_missing_input_is_an_error_not_a_silent_skip(mr, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        mr.merge([tmp_path / "nope"])


def test_cli_writes_a_full_output_set(mr, tmp_path, monkeypatch) -> None:
    a = _write(tmp_path / "a", [_row("fp", s) for s in range(3)])
    (a / "env.json").write_text(json.dumps({"torch": "x"}), encoding="utf-8")
    b = _write(tmp_path / "b", [_row("kivi2", s) for s in range(3)])
    out = tmp_path / "merged"
    monkeypatch.setattr("sys.argv", ["merge_results.py", "--inputs", str(a), str(b), "--out", str(out)])
    assert mr.main() == 0
    for name in ("results.jsonl", "results.csv", "summary.json", "summary.md", "pareto.csv", "env.json"):
        assert (out / name).exists(), name
    assert len((out / "results.jsonl").read_text().splitlines()) == 6
    assert json.loads((out / "summary.json").read_text())["counts"]["ok"] == 6
