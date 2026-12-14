"""
Merge the five shard files of LongBench and/or LoCoMo into validated tables.

    python scripts/merge_shards.py --inputs <folder with the .jsonl files> --out merged
    python scripts/merge_shards.py --inputs <folder> --out merged --allow-partial     # while shards are unfinished

See kv_quantization/SHARDS.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_quantization.suites.cli import merge_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(merge_main())
