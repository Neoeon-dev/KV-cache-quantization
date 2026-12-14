"""
The Kaggle bundle must work on a machine that has none of this repository's files except the zip.

Checks, in order of how expensive a failure would be to discover on a paid GPU session:
  * the zip is self-contained (extract it elsewhere and run it there, with this repo off the path),
  * it contains nothing it should not (venv, results, caches),
  * the notebook is valid, every code cell parses, and every script, flag, preset and method
    name it mentions exists in the real CLIs (a renamed flag must break THIS test, not a run).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "make_kaggle_bundle.py"


@pytest.fixture(scope="module")
def mk():
    spec = importlib.util.spec_from_file_location("make_kaggle_bundle", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(mk, tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    return mk.build_zip(ROOT, out), mk.build_notebook(out)


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# --------------------------------------------------------------------------- #
# the zip
# --------------------------------------------------------------------------- #
def test_zip_contains_what_a_run_needs_and_nothing_it_should_not(built) -> None:
    zpath, _ = built
    names = zipfile.ZipFile(zpath).namelist()
    for need in ("kv_quantization/__init__.py", "kv_quantization/benchmark.py", "kv_quantization/hf_adapter.py",
                 "kv_quantization/hf_saliency.py", "kv_quantization/mixed_precision.py", "kv_quantization/smoke.py",
                 "scripts/run_benchmark.py", "scripts/merge_results.py", "scripts/env_report.py",
                 "requirements.txt", "pytest.ini", "kv_quantization/tests/test_cache.py",
                 "kv_quantization/suites/runner.py", "kv_quantization/suites/manifests/longbench_shard_1.json",
                 "kv_quantization/suites/manifests/locomo_shard_5.json", "scripts/run_shard.py", "scripts/merge_shards.py",
                 "notebooks/kv_shards.ipynb"):
        assert need in names, need
    forbidden = {"__pycache__", ".pytest_cache", ".venv", "results", "dist", ".git"}
    for n in names:
        parts = set(Path(n).parts)
        assert not (parts & forbidden), n                      # exact path components, not substrings
        assert not n.endswith((".pyc", ".pyo", ".safetensors", ".bin", ".pt")), n
    assert zpath.stat().st_size < 2 * 1024 * 1024, "the bundle should stay tiny (code only)"
    assert not any(n.startswith("member_2") for n in names)


def test_extracted_copy_is_self_contained_and_runs_without_this_repo(built, tmp_path) -> None:
    zpath, _ = built
    dest = tmp_path / "kvcache"
    zipfile.ZipFile(zpath).extractall(dest)

    probe = ("import kv_quantization, kv_quantization.benchmark as b; "
             "print(kv_quantization.__file__); print(sorted(b.PRESETS))")
    r = subprocess.run([sys.executable, "-c", probe], cwd=dest, env=_clean_env(), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert str(dest) in r.stdout.splitlines()[0], "must import the EXTRACTED copy, not this repository"

    for script in ("run_benchmark.py", "merge_results.py", "env_report.py"):
        r = subprocess.run([sys.executable, f"scripts/{script}", "--help"], cwd=dest, env=_clean_env(),
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "usage" in r.stdout.lower(), (script, r.stderr[-400:])

    # model-free tests, executed FROM the extracted copy
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "kv_quantization/tests/test_packing.py", "kv_quantization/tests/test_quantization.py",
                        "kv_quantization/tests/test_benchmark_core.py"],
                       cwd=dest, env=_clean_env(), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    assert " passed" in r.stdout


# --------------------------------------------------------------------------- #
# the notebook
# --------------------------------------------------------------------------- #
def _nb(built) -> dict:
    return json.loads(built[1].read_text(encoding="utf-8"))


def _code_cells(nb) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_a_valid_nbformat4_document(built) -> None:
    nb = _nb(built)
    assert nb["nbformat"] == 4 and "kernelspec" in nb["metadata"]
    assert len(nb["cells"]) >= 20
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code")
        assert isinstance(c["source"], list) and all(isinstance(s, str) for s in c["source"])
        assert "metadata" in c
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


def test_every_code_cell_is_valid_python_once_shell_lines_are_removed(built) -> None:
    for i, src in enumerate(_code_cells(_nb(built))):
        py = "\n".join("pass" if line.lstrip().startswith(("!", "%")) else line for line in src.splitlines())
        try:
            compile(py, f"<cell {i}>", "exec")
        except SyntaxError as exc:                         # pragma: no cover - the failure message is the point
            pytest.fail(f"code cell {i} does not parse: {exc}\n{src}")


def test_every_script_flag_preset_and_method_in_the_notebook_exists(built, mk) -> None:
    from kv_quantization.benchmark import PRESETS, parse_method

    text = "\n".join(_code_cells(_nb(built)))

    scripts = sorted(set(re.findall(r"scripts/(\w+)\.py", text)))
    assert {"run_benchmark", "merge_results", "env_report"} <= set(scripts)
    helps = []
    for s in scripts:
        p = ROOT / "scripts" / f"{s}.py"
        assert p.exists(), s
        r = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (s, r.stderr[-300:])
        # ONLY the generated "usage:" block (up to the first blank line): the description prose below it
        # contains example commands, which would make a renamed flag look like it still exists.
        usage = r.stdout.split("\n\n", 1)[0]
        assert usage.lstrip().lower().startswith("usage:"), s
        helps.append(usage)
    known = set(re.findall(r"--[a-z][a-z0-9-]+", "\n".join(helps)))
    used = set(re.findall(r'(?<![\w-])--[a-z][a-z0-9-]+', text))
    assert used, "the notebook should pass flags to the scripts"
    assert used <= known, f"flags in the notebook that no script accepts: {sorted(used - known)}"

    for preset in re.findall(r'--preset"?,? "?(\w+)', text):
        assert preset in PRESETS, preset
    for m in re.findall(r'"((?:fp|int8|kivi[24])[\w.+\-]*)"', text):
        parse_method(m)                                     # raises on a stale or misspelt method name


def test_notebook_covers_the_safety_steps_in_order(built) -> None:
    """GPU check -> upgrade transformers -> tests -> GPU smoke -> dry-run -> timing slice -> real run."""
    cells = _code_cells(_nb(built))
    text = "\n".join(cells)
    # one marker unique to each step's cell (the dry-run line also contains "--preset priority",
    # so the real run is identified by its own output folder instead)
    order = ["torch.cuda.is_available()", 'pip install -q -U "transformers>=5.0"', "pytest", "--preset smoke",
             "--dry-run", "--seeds 1 --depths 0.5", "3b_priority --resume", "--summarise-only", "make_archive"]
    idx = [next((i for i, c in enumerate(cells) if s in c), -1) for s in order]
    assert all(i >= 0 for i in idx), dict(zip(order, idx))
    assert idx == sorted(idx) and len(set(idx)) == len(idx), f"steps out of order or sharing a cell: {dict(zip(order, idx))}"
    assert "--fail-fast" in text and "--resume" in text
    assert "bfloat16" in "\n".join("".join(c["source"]) for c in _nb(built)["cells"]), "fp16-overflow fallback advice missing"
