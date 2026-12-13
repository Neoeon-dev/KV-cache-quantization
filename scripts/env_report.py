"""
Record the exact environment a result was produced in.

Every results file this track emits should carry this blob. "It worked on my
machine" is not reproducibility, and the Transformers cache API in particular
changed shape between v4 and v5 -- a result is meaningless without the version
that produced it.

Usage:
    python scripts/env_report.py
    python scripts/env_report.py --json > results/env.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from typing import Any


def collect() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_total_memory_gib"] = round(props.total_memory / 1024**3, 3)
            info["gpu_capability"] = f"{props.major}.{props.minor}"
            info["gpu_count"] = torch.cuda.device_count()
        else:
            info["gpu_name"] = None
            info["note_no_cuda"] = (
                "torch reports no CUDA device. On Windows the default PyPI torch "
                "wheel is CPU-only; a CUDA build must be installed from "
                "https://download.pytorch.org/whl/<cuxxx>."
            )
    except ImportError as exc:
        info["torch"] = f"NOT INSTALLED ({exc})"

    try:
        import transformers

        info["transformers"] = transformers.__version__
        info["transformers_major"] = int(transformers.__version__.split(".")[0])
        # The cache API differs between v4 and v5; record which one is present.
        import transformers.cache_utils as cu

        info["cache_api"] = {
            "has_DynamicCache": hasattr(cu, "DynamicCache"),
            "has_QuantizedLayer": hasattr(cu, "QuantizedLayer"),
            "has_BaseQuantizedLayer": hasattr(cu, "BaseQuantizedLayer"),
            "has_CacheLayerMixin": hasattr(cu, "CacheLayerMixin"),
        }
    except ImportError as exc:
        info["transformers"] = f"NOT INSTALLED ({exc})"

    for mod in ("numpy", "tokenizers", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = "NOT INSTALLED"

    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = ap.parse_args()

    info = collect()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        width = max(len(k) for k in info)
        for k, v in info.items():
            print(f"{k:<{width}} : {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
