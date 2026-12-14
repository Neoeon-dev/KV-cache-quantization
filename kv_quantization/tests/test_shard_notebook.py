"""The Colab/Kaggle shard notebook is generated; these tests keep it runnable (every command parses with the real CLIs)."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("make_shard_notebook", ROOT / "scripts" / "make_shard_notebook.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

from kv_quantization.suites import cli  # noqa: E402


def _code_cells(nb) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _options(nb) -> dict:
    ns: dict = {}
    exec(_code_cells(nb)[0], ns)                      # the options cell is plain assignments
    return ns


def test_notebook_is_valid_json_with_parsable_code() -> None:
    nb = gen.build_notebook()
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 8
    for src in _code_cells(nb):
        plain = "\n".join(line[: len(line) - len(line.lstrip())] + "pass" if line.lstrip().startswith(("!", "%")) else line
                          for line in src.splitlines())
        ast.parse(plain)                              # every cell is valid Python once shell escapes are blanked
    json.dumps(nb)


def test_committed_notebook_is_up_to_date_with_the_generator() -> None:
    path = ROOT / "notebooks" / "kv_shards.ipynb"
    assert path.exists(), "run: python scripts/make_shard_notebook.py"
    assert json.loads(path.read_text(encoding="utf-8")) == gen.build_notebook(), "stale notebook: re-run scripts/make_shard_notebook.py"


def test_defaults_are_a_real_suite_shard_and_method_set() -> None:
    o = _options(gen.build_notebook())
    from kv_quantization.suites import SHARDS, SUITES
    from kv_quantization.suites.methods import METHOD_SETS
    assert o["SUITE"] in SUITES and o["SHARD"] in SHARDS and o["METHOD_SET"] in METHOD_SETS
    assert o["REPO_URL"].startswith("https://github.com/") and o["BRANCH"] and o["MODEL"] == cli.DEFAULT_MODEL


def _shell_commands(nb) -> list[list[str]]:
    cmds = []
    for src in _code_cells(nb):
        for line in src.splitlines():
            if line.lstrip().startswith("!python "):
                cmds.append(line.lstrip()[1:])
    return cmds


def _expand(cmd: str, env: dict) -> list[str]:
    text = re.sub(r"\$([A-Z_]+)", lambda m: str(env[m.group(1)]), cmd)
    return shlex.split(text)[2:] if shlex.split(text)[0] == "python" else shlex.split(text)


def test_every_shell_command_in_the_notebook_parses_with_the_real_clis(capsys) -> None:
    nb = gen.build_notebook()
    env = dict(_options(nb), DRIVE="", MERGE_INPUT="somewhere")
    cmds = _shell_commands(nb)
    assert len(cmds) == 4
    ran_run = ran_merge = 0
    for cmd in cmds:
        argv = shlex.split(re.sub(r"\$([A-Z_]+)", lambda m: str(env[m.group(1)]), cmd))
        assert argv[0] == "python"
        script, args = argv[1], argv[2:]
        if script == "scripts/run_shard.py":
            ns = cli._parser().parse_args(args)                         # unknown flag or bad value -> SystemExit
            assert ns.suite == env["SUITE"] and ns.shard == env["SHARD"] and ns.method_set == env["METHOD_SET"]
            ran_run += 1
        else:
            assert script == "scripts/merge_shards.py"
            assert cli.merge_main(args + ["--allow-partial"]) == 2     # reaches the merge (no such folder) rather than failing on flags
            ran_merge += 1
    assert (ran_run, ran_merge) == (3, 1)


def test_the_dry_run_cell_actually_works(capsys) -> None:
    nb = gen.build_notebook()
    env = dict(_options(nb))
    line = next(c for c in _shell_commands(nb) if "--dry-run" in c)
    argv = shlex.split(re.sub(r"\$([A-Z_]+)", lambda m: str(env[m.group(1)]), line))[2:]
    assert cli.run_main(argv) == 0
    assert "evaluations: 240" in capsys.readouterr().out            # 24 LongBench cases x 10 methods


def test_the_notebook_installs_the_tested_transformers_and_asks_for_a_gpu() -> None:
    src = "\n".join(_code_cells(gen.build_notebook()))
    assert 'transformers==5.27.0' in src and "nltk" in src
    assert "cuda.is_available()" in src and '"clone"' in src and "--branch" in src
    assert "base64" not in src, "no embedded payloads: the code comes from the repository"
