"""
Small-scale sanity experiment: does protecting salient tokens help, on a real model?

THIS IS NOT THE BENCHMARK.  It is a first look at whether the Phase 2 implementation
produces a sane signal, at a scale a CPU can run: one small model, one context length,
a dozen prompts.  The full length x depth x sample matrix on the target model is a
separate milestone and needs a GPU.  Nothing here supports a claim about Qwen2.5-3B.

Metric (smooth, so a dozen prompts can show something that 0/1 exact match cannot):
    After compressing the DOCUMENT, feed the question and the correct answer with
    teacher forcing and measure the log-likelihood the model assigns to the five
    passkey digits (``digits_logp``) and whether argmax reproduces all five
    (``tf_exact``).  ``delta_logp`` is paired against the FP cache on the same prompt.

Protocol:
    query-blind (default)   document is prefilled and compressed BEFORE the question
                            exists in the cache; the scoring window is the document's
                            own last tokens.  Nothing about the question, the needle
                            location or the answer reaches selection.
    query-aware (labelled)  the question is part of the prefill, so the scoring window
                            covers it.  Reported separately, never mixed in.

Budget matching: protected variants cost more bytes than plain INT2, so every row
carries its measured bytes.  ``uniform-int2-g16`` spends comparable extra bytes the
other way (finer groups) and is the natural budget-comparable uniform baseline.
``random`` protects the same number of tokens as the saliency methods.

Diagnostic only (never used for selection): ``needle_capture`` = fraction of the
needle-sentence tokens that ended up protected, averaged over layers.  Random
selection would score about ``protected_fraction``.

Usage:
    python scripts/saliency_sanity.py --bits 2 --seeds 4 --out results/saliency_sanity_int2.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from kv_quantization.config import KVQuantConfig  # noqa: E402
from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.hf_saliency import prefill_document  # noqa: E402
from kv_quantization.memory import storage_bytes  # noqa: E402
from kv_quantization.smoke import build_passkey_example  # noqa: E402


def method_table(bits: int, window: int, seed: int):
    """(label, config-or-None, query_aware) in the order they are run."""
    def mk(p, method, g=32, s=seed):
        return KVQuantConfig.kivi(bits=bits, group_size=g, residual_length=128, protected_fraction=p,
                                  saliency_method=method, score_window=window, seed=s)

    return [
        ("fp", None, False),
        (f"uniform-int{bits}-g32", mk(0.0, "attention_sum"), False),
        (f"uniform-int{bits}-g16", mk(0.0, "attention_sum", g=16), False),
        (f"p5-attention_sum", mk(0.05, "attention_sum"), False),
        (f"p5-attention_max", mk(0.05, "attention_max"), False),
        (f"p5-key_l2", mk(0.05, "key_l2"), False),
        (f"p5-random", mk(0.05, "random"), False),
        (f"p10-attention_sum", mk(0.10, "attention_sum"), False),
        (f"p10-random", mk(0.10, "random"), False),
        (f"p5-attention_sum[query_aware]", mk(0.05, "attention_sum"), True),
    ]


def method_table_controls(bits: int, window: int, seed: int):
    """
    Sink controls at the 5% budget.  Every protected variant here protects the same
    number of tokens (32 of 640) and costs the same bytes; only WHICH tokens differ.

        random            reference control (as in the main table)
        random+sink       random, but token 0 is always protected      -> isolates the sink
        attention_sum     reference method (as in the main table)
        attention_sum-nosink   attention, token 0 never protected      -> everything but the sink
        attention_max-nosink   same for the max aggregation
        key_l2+sink       large-norm keys, token 0 always protected
    """
    def mk(method, policy="none", tokens=1, p=0.05):
        return KVQuantConfig.kivi(bits=bits, group_size=32, residual_length=128, protected_fraction=p,
                                  saliency_method=method, score_window=window, seed=seed,
                                  sink_policy=policy, sink_tokens=tokens)

    return [
        ("fp", None, False),
        (f"uniform-int{bits}-g32", KVQuantConfig.kivi(bits=bits, group_size=32, residual_length=128), False),
        ("p5-random", mk("random"), False),
        ("p5-random+sink", mk("random", "pin"), False),
        ("p5-attention_sum", mk("attention_sum"), False),
        ("p5-attention_sum-nosink", mk("attention_sum", "exclude"), False),
        ("p5-attention_max-nosink", mk("attention_max", "exclude"), False),
        ("p5-key_l2+sink", mk("key_l2", "pin"), False),
    ]


@torch.inference_mode()
def run_one(model, ex, cfg, query_aware: bool):
    from transformers import DynamicCache

    ids, q_start = ex.input_ids, ex.question_start
    doc, question, ans = ids[:, :q_start], ids[:, q_start:], ex.answer_ids.unsqueeze(0)

    if cfg is None:
        cache = DynamicCache()
    else:
        cache = QuantizedHFCache(model.config, cfg)

    t0 = time.perf_counter()
    if query_aware:
        # question (minus its last token) is part of the prefill: window covers it
        pre = ids[:, : ids.shape[1] - 1]
        stats = prefill_document(model, cache, pre, includes_question=True)
        feed = torch.cat([ids[:, -1:], ans[:, :-1]], dim=1)
        first = 0                                    # logits[0] predicts ans[0]
    else:
        if cfg is None:
            model(input_ids=doc, cache=cache, use_cache=True, logits_to_keep=1)
            stats = None
        else:
            stats = prefill_document(model, cache, doc)
        feed = torch.cat([question, ans[:, :-1]], dim=1)
        first = question.shape[1] - 1                # logits[len(q)-1] predicts ans[0]

    if cfg is None:
        kv_bytes = storage_bytes([x for l in cache.layers for x in (l.keys, l.values)])
        report = None
    else:
        report = cache.memory_report()
        kv_bytes = report.total_bytes

    logits = model(input_ids=feed, cache=cache, use_cache=True).logits[0].float()
    seconds = time.perf_counter() - t0

    n = ans.shape[1]
    pred = logits[first : first + n]
    lp = torch.log_softmax(pred, dim=-1)
    tgt = ans[0]
    token_lp = lp[torch.arange(n), tgt]
    digits = slice(1, n)                              # skip the leading ' ' token
    row = {
        "digits_logp": float(token_lp[digits].sum()),
        "first_digit_logp": float(token_lp[1]),
        "tf_exact": bool((pred.argmax(-1)[digits] == tgt[digits]).all()),
        "kv_bytes_after_doc": int(kv_bytes),
        "seconds": seconds,
    }

    if report is not None:
        row["reduction_percent"] = 100 * report.reduction_fraction
        row["protected_fp16_bytes"] = report.protected_fp16_bytes
        row["index_bytes"] = report.index_bytes
        row["padded_code_slots"] = report.padded_code_slots
        if stats is not None:
            row["score_seconds"] = stats.score_seconds
            row["prefill_seconds"] = stats.prefill_seconds
        engines = [l.engine for l in cache.layers]
        # plain (p=0) configs use the Phase 1 layer, which has no protected set
        row["protected_per_layer"] = getattr(engines[0], "protected_count", 0)
        row["effective_protected_fraction"] = getattr(engines[0], "effective_protected_fraction", 0.0)
        if row["protected_per_layer"]:
            span = set(range(ex.needle_start, ex.needle_start + ex.needle_len))
            caps, sinks = [], []
            for e in engines:
                prot = set(e.protected_positions().tolist())
                caps.append(len(prot & span) / len(span))
                sinks.append(0 in prot)
            row["needle_capture"] = sum(caps) / len(caps)        # DIAGNOSTIC ONLY
            row["sink_protected_rate"] = sum(sinks) / len(sinks)
    return row


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def summarise(rows, labels, contrasts=None):
    by = {l: [r for r in rows if r["method"] == l] for l in labels}
    fp = {(r["depth"], r["seed"]): r for r in by["fp"]}
    print("\n=== per-method summary (paired against FP on the same prompts) ===")
    print(f"{'method':<34}{'N':>3}{'dlogp mean':>12}{'+-SE':>8}{'tf_exact':>10}{'KV MiB':>9}{'saved%':>8}{'needle cap':>11}{'sink':>6}")
    for l in labels:
        rs = by[l]
        if not rs:
            continue
        d = [r["digits_logp"] - fp[(r["depth"], r["seed"])]["digits_logp"] for r in rs]
        m, se = mean_se(d)
        ex = sum(r["tf_exact"] for r in rs) / len(rs)
        mib = sum(r["kv_bytes_after_doc"] for r in rs) / len(rs) / 1024**2
        red = [r["reduction_percent"] for r in rs if "reduction_percent" in r]
        cap = [r["needle_capture"] for r in rs if "needle_capture" in r]
        snk = [r["sink_protected_rate"] for r in rs if "sink_protected_rate" in r]
        print(f"{l:<34}{len(rs):>3}{m:>12.3f}{se:>8.3f}{ex:>10.2f}{mib:>9.3f}"
              f"{(sum(red) / len(red) if red else 0):>8.1f}{(sum(cap) / len(cap) if cap else float('nan')):>11.3f}"
              f"{(sum(snk) / len(snk) if snk else float('nan')):>6.2f}")

    def paired(a, b):
        ka = {(r["depth"], r["seed"]): r["digits_logp"] for r in by[a]}
        kb = {(r["depth"], r["seed"]): r["digits_logp"] for r in by[b]}
        d = [ka[k] - kb[k] for k in ka if k in kb]
        return mean_se(d), len(d)

    print("\n=== paired contrasts: mean(A - B) in digits log-likelihood (positive = A better) ===")
    if contrasts is None:
        contrasts = [
            ("p5-attention_sum", "p5-random"), ("p5-key_l2", "p5-random"), ("p5-attention_max", "p5-random"),
            ("p10-attention_sum", "p10-random"),
        ]
        u32 = next(l for l in labels if l.endswith("-g32") and l.startswith("uniform"))
        u16 = next(l for l in labels if l.endswith("-g16") and l.startswith("uniform"))
        contrasts += [("p5-attention_sum", u32), ("p5-random", u32), (u16, u32), ("p5-attention_sum", u16),
                      ("p5-attention_sum[query_aware]", "p5-attention_sum")]
    for a, b in contrasts:
        if a in by and b in by and by[a] and by[b]:
            (m, se), n = paired(a, b)
            print(f"{a:<34} - {b:<28} N={n:<3} {m:+8.3f} +- {se:.3f}")
    print("\n(No significance is claimed: N is small and the prompts are a single easy task.)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--bits", type=int, default=2, choices=[2, 4])
    ap.add_argument("--context-tokens", type=int, default=606,
                    help="606 + 1-copy needle = a 640-token document: residual is empty, so every depth is compressed")
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--controls", action="store_true",
                    help="run the sink-control table (random+sink, attention minus sink, ...) instead of the main table")
    ap.add_argument("--needle-copies", type=int, default=1, choices=[1, 2],
                    help="1 = passkey stated once (harder, more sensitive); 2 = stated twice")
    ap.add_argument("--out", type=Path, default=Path("results/saliency_sanity.json"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).eval()

    rows, labels = [], None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        for depth in args.depths:
            ex = build_passkey_example(tok, args.context_tokens, depth, seed=seed, needle_copies=args.needle_copies)
            table = (method_table_controls if args.controls else method_table)(args.bits, args.window, seed)
            labels = [t[0] for t in table]
            for label, cfg, qa in table:
                r = run_one(model, ex, cfg, qa)
                r.update(method=label, depth=depth, seed=seed, passkey=ex.passkey,
                         context_tokens=ex.context_tokens, total_tokens=ex.total_tokens,
                         doc_tokens=ex.question_start, needle_copies=args.needle_copies, bits=args.bits, window=args.window,
                         protocol="query_aware" if qa else "query_blind", model=args.model)
                if cfg is not None:
                    r.update({k: v for k, v in cfg.as_dict().items() if k not in r})
                rows.append(r)
            print(f"done seed={seed} depth={depth}  (fp digits_logp="
                  f"{rows[-len(table)]['digits_logp']:.2f}, tf_exact={rows[-len(table)]['tf_exact']})", flush=True)
            args.out.write_text(json.dumps({"note": "sanity experiment, NOT the benchmark", "rows": rows}, indent=1))

    contrasts = None
    if args.controls:
        contrasts = [
            ("p5-random+sink", "p5-random"),                 # does protecting only the sink help random?
            ("p5-attention_sum", "p5-random+sink"),          # does attention beat random once the sink is pinned?
            ("p5-attention_sum-nosink", "p5-random"),        # attention without the sink vs random
            ("p5-attention_sum-nosink", "p5-random+sink"),   # ... vs random that has the sink
            ("p5-attention_sum", "p5-attention_sum-nosink"), # what the sink contributes to attention
            ("p5-attention_max-nosink", "p5-random"),
            ("p5-key_l2+sink", "p5-random+sink"),
            ("p5-attention_sum", "p5-random"),               # reproduces the main-table contrast
        ]
    summarise(rows, labels, contrasts)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
