"""
Sharded benchmark suites: the team's LongBench and LoCoMo tests, run through OUR caches.

    python scripts/run_shard.py --suite longbench --shard 1        # one shard, resumable
    python scripts/merge_shards.py --inputs <dir with the 10 jsonl files> --out <dir>

Everything needed is in this repository: clone it on Colab or Kaggle and run (see ``SHARDS.md``).

* ``manifests/``       the five shard assignments per suite, copied byte-for-byte from the team's Colab kit
                       (LongBench: 24 cases per shard = 4 per task; LoCoMo: two whole conversations per shard)
* ``_kvbench_longbench.py``  the team's LongBench prompt builder and scorers, vendored UNCHANGED (hash-pinned by a test)
* ``longbench.py`` / ``locomo.py``   case construction and scoring for each suite
* ``methods.py``       which cache methods are compared
* ``engine.py``        how a prompt is prefilled into each kind of cache and decoded
* ``runner.py``        one shard -> one resumable JSONL file
* ``merge.py``         five shards -> validated tables
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["SUITES", "SHARDS", "MANIFEST_DIR", "load_manifest", "manifest_cases", "all_cases"]

SUITES: tuple[str, ...] = ("longbench", "locomo")
SHARDS: tuple[int, ...] = (1, 2, 3, 4, 5)
MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"


def load_manifest(suite: str, shard: int) -> dict:
    """The raw manifest ``{"suite", "shard", "case_ids"}`` for one shard."""
    if suite not in SUITES:
        raise ValueError(f"suite must be one of {SUITES}, got {suite!r}")
    if shard not in SHARDS:
        raise ValueError(f"shard must be one of {SHARDS}, got {shard!r}")
    m = json.loads((MANIFEST_DIR / f"{suite}_shard_{shard}.json").read_text(encoding="utf-8"))
    if m["suite"] != suite or m["shard"] != shard:
        raise ValueError(f"manifest {suite}_shard_{shard}.json describes {m['suite']} shard {m['shard']}")
    return m


def manifest_cases(suite: str, shard: int) -> list[str]:
    """Case ids of one shard, in the order they are run."""
    return list(load_manifest(suite, shard)["case_ids"])


def all_cases(suite: str) -> dict[int, list[str]]:
    return {s: manifest_cases(suite, s) for s in SHARDS}
