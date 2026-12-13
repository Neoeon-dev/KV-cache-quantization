"""
Measure the *real* persistent storage of the quantized cache at a model's shape.

What this measures:   bytes actually held by the cache's tensors (deduplicated by
                      storage pointer), for every layer, after a prefill plus a
                      few decode steps.
What this does NOT:   recall accuracy, peak VRAM, or latency.  The K/V content is
                      random (seeded), so reconstruction error here says nothing
                      about a real model.  Those need the model harness.

Usage:
    python scripts/measure_cache_storage.py
    python scripts/measure_cache_storage.py --tokens 32768 --layers 36 --kv-heads 2
    python scripts/measure_cache_storage.py --json results/storage_qwen3b_8k.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.kivi_cache import QuantizedKVCache  # noqa: E402
from kv_quantization.memory import fp16_kv_payload_bytes, storage_bytes  # noqa: E402

MIB = 1024**2


def configs() -> list[tuple[KVQuantConfig, float]]:
    """(config, ideal payload saving ignoring metadata) pairs."""
    out: list[tuple[KVQuantConfig, float]] = [(KVQuantConfig.int8(), 0.50)]
    for bits, ideal in ((4, 0.75), (2, 0.875)):
        for g in (32, 64, 128):
            out.append((KVQuantConfig.kivi(bits=bits, group_size=g, residual_length=128), ideal))
    return out


def measure(cfg: KVQuantConfig, layers: int, heads: int, head_dim: int, tokens: int,
            decode_steps: int, seed: int) -> dict:
    cache = QuantizedKVCache(cfg)
    gen = torch.Generator().manual_seed(seed)

    with torch.inference_mode():
        for li in range(layers):
            k = torch.randn(1, heads, tokens, head_dim, generator=gen).half()
            v = torch.randn(1, heads, tokens, head_dim, generator=gen).half()
            cache.update(k, v, li)
            del k, v
        for _ in range(decode_steps):
            for li in range(layers):
                k = torch.randn(1, heads, 1, head_dim, generator=gen).half()
                v = torch.randn(1, heads, 1, head_dim, generator=gen).half()
                cache.update(k, v, li)

    total_t = tokens + decode_steps
    r = cache.memory_report()
    assert r.total_bytes == storage_bytes(cache.persistent_tensors())
    assert r.fp16_reference_bytes == fp16_kv_payload_bytes(1, layers, heads, total_t, head_dim)
    d = r.as_dict()
    d.update(cfg.as_dict())
    d.update(layers=layers, kv_heads=heads, head_dim=head_dim, tokens=total_t,
             quantized_tokens=cache.layers[0].quantized_len,
             residual_tokens=cache.layers[0].residual_len)
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tokens", type=int, default=8192, help="prefill length")
    ap.add_argument("--decode-steps", type=int, default=20)
    ap.add_argument("--layers", type=int, default=36, help="Qwen2.5-3B: 36")
    ap.add_argument("--kv-heads", type=int, default=2, help="Qwen2.5-3B: 2")
    ap.add_argument("--head-dim", type=int, default=128, help="Qwen2.5-3B: 128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None, help="write rows to this file")
    args = ap.parse_args()

    rows = []
    print(f"shape: {args.layers} layers x {args.kv_heads} KV heads x head_dim {args.head_dim}, "
          f"{args.tokens} prefill + {args.decode_steps} decode tokens, batch 1")
    print("SYNTHETIC random K/V: storage numbers are real, accuracy is not measured here.\n")
    hdr = f"{'method':<22}{'KV MiB':>10}{'fp16 MiB':>10}{'saved %':>9}{'ideal %':>9}{'payload':>10}{'scales+zeros':>14}{'residual':>10}"
    print(hdr)
    print("-" * len(hdr))
    for cfg, ideal in configs():
        row = measure(cfg, args.layers, args.kv_heads, args.head_dim,
                      args.tokens, args.decode_steps, args.seed)
        row["ideal_payload_saving_percent"] = 100 * ideal
        rows.append(row)
        print(f"{cfg.name:<22}{row['total_mib']:>10.2f}{row['fp16_reference_mib']:>10.2f}"
              f"{row['reduction_percent']:>9.2f}{100 * ideal:>9.2f}"
              f"{row['packed_payload_bytes'] / MIB:>10.2f}"
              f"{(row['scale_bytes'] + row['zero_bytes']) / MIB:>14.2f}"
              f"{row['residual_fp16_bytes'] / MIB:>10.2f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"note": "synthetic random K/V; storage only", "rows": rows}, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
