"""
Merge several results.jsonl files (e.g. from two GPU processes, or from separate sessions)
into one directory and re-aggregate.

    python scripts/merge_results.py --inputs results/gpu0 results/gpu1 --out results/merged

Rows are keyed by (method, context_tokens, needle_depth, seed).  If the same key appears
more than once, an ``ok`` row beats a ``failed`` row, which beats a ``skipped`` one; between
equals the LATER input wins.  Nothing is dropped silently: every conflict is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kv_quantization.benchmark import row_key, write_outputs  # noqa: E402

_RANK = {"ok": 2, "failed": 1, "skipped": 0}


def merge(inputs: list[Path]) -> tuple[list[dict], list[str]]:
    best: dict[tuple, dict] = {}
    notes: list[str] = []
    for src in inputs:
        f = src / "results.jsonl" if src.is_dir() else src
        if not f.exists():
            raise FileNotFoundError(f"no results.jsonl at {src}")
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = row_key(r)
            if k in best:
                old = best[k]
                if _RANK[r["status"]] >= _RANK[old["status"]]:
                    notes.append(f"conflict {k}: {old['status']} -> {r['status']} (from {src})")
                    best[k] = r
                else:
                    notes.append(f"conflict {k}: kept {old['status']}, ignored {r['status']} (from {src})")
            else:
                best[k] = r
    return list(best.values()), notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="directories (or .jsonl files)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows, notes = merge(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    env = None
    for src in args.inputs:                                   # keep the first env.json found
        e = (src if src.is_dir() else src.parent) / "env.json"
        if e.exists():
            env = json.loads(e.read_text(encoding="utf-8"))
            break
    write_outputs(rows, args.out, env)
    print(f"merged {len(rows)} rows from {len(args.inputs)} inputs into {args.out}")
    for n in notes:
        print("  " + n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
