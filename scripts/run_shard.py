"""
Run one shard of the team's LongBench / LoCoMo tests through our caches.  Works on Colab, Kaggle and locally.

    python scripts/run_shard.py --suite longbench --shard 1 --case-limit 1     # smoke test
    python scripts/run_shard.py --suite longbench --shard 1                    # the full shard; re-run to resume

See kv_quantization/SHARDS.md.  ``--help`` lists every option.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_quantization.suites.cli import run_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_main())
