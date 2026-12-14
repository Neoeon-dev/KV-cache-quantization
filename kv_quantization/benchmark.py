"""
Benchmark runner core: one timed run, the evaluation matrix, and honest aggregation.

Design rules (they come from the spec and from mistakes this project already made):

* **Nothing is invented.**  Peak GPU memory is ``None`` on CPU, with the reason, never a
  guess.  A run that was skipped or failed stays in the output with a reason; it is
  reported, not dropped, and never silently counted as a success or a miss.
* **Query-blind protocol.**  The document is prefilled and compressed first (including
  any saliency scoring); the question arrives afterwards.  Nothing that selects
  protected tokens can see the question, the needle position or the answer.
* **Fixed settings across methods.**  Same prompt, same greedy decoding, same answer
  extraction, same device and dtype for every method on a given example.
* **Documents are sized, not guessed.**  ``fit_document`` makes the document exactly
  ``doc_tokens`` long, so a 128-multiple target leaves an empty residual and every needle
  depth falls in the compressed region (a needle in the residual is never compressed).

Timing definitions (all synchronised on CUDA):
    prefill_ms   document prefill INCLUDING saliency scoring and compression
    score_ms     the part of prefill_ms spent in the saliency hook (0 for hook-free methods)
    question_ms  forward over the question tokens, producing the first answer token
    ttft_ms      prefill_ms + question_ms   (time to first generated token)
    decode_ms_per_token   mean over the 1-token decode steps after the first token
"""

from __future__ import annotations

import csv
import dataclasses
import gc
import json
import math
import os
import re
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from kv_quantization.config import ATTENTION_EVICTIONS, ATTENTION_METHODS, KVQuantConfig
from kv_quantization.memory import fp16_kv_payload_bytes, storage_bytes
from kv_quantization.smoke import build_passkey_example, exact_match

__all__ = [
    "MethodSpec", "parse_method", "fit_document", "run_one", "run_matrix", "row_key",
    "wilson_interval", "summarise", "pareto_frontier", "write_outputs", "plot_pareto",
    "SPEC_FIELDS", "PRESETS",
]

# columns the spec asks for come first in the CSV
SPEC_FIELDS = [
    "model", "method", "bits", "group_size", "residual_length", "protected_fraction",
    "saliency_method", "context_tokens", "needle_depth", "seed", "exact_match", "kv_bytes",
    "peak_allocated_bytes", "ttft_ms", "decode_ms_per_token", "status", "reason",
]


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MethodSpec:
    label: str
    config: KVQuantConfig | None      # None = uncompressed reference cache
    bits: int                         # 16 for the reference

    @property
    def needs_hook(self) -> bool:
        c = self.config
        if c is None:
            return False
        return c.eviction in ATTENTION_EVICTIONS or (c.protected_fraction > 0 and c.saliency_method in ATTENTION_METHODS)


_METHOD_RE = re.compile(
    r"^kivi(?P<bits>[24])(?:-g(?P<g>\d+))?(?:-p(?P<p>\d+(?:\.\d+)?)-(?P<kind>[a-z0-9_+\-]+))?$"
)
# kind -> (saliency_method, sink_policy)
_KINDS: dict[str, tuple[str, str]] = {
    "attention_sum": ("attention_sum", "none"),
    "attention_max": ("attention_max", "none"),
    "key_l2": ("key_l2", "none"),
    "random": ("random", "none"),
    "random+sink": ("random", "pin"),
    "key_l2+sink": ("key_l2", "pin"),
    "sinkkey": ("key_l2", "pin"),                 # alias: the named hook-free baseline
    "attention_sum-nosink": ("attention_sum", "exclude"),
    "attention_max-nosink": ("attention_max", "exclude"),
}


_EVICT_RE = re.compile(
    r"^(?P<ev>snaphedge|snapkv|random|randsink|keynorm|sinkkey)-b(?P<b>\d+(?:\.\d+)?)(?:-(?P<store>fp16|kivi[24].*))?$"
)


def parse_method(name: str, residual_length: int | None = None, score_window: int = 64) -> MethodSpec:
    """
    ``fp`` | ``int8`` | ``kivi{2,4}`` | ``kivi{b}[-g{G}][-p{PCT}-{kind}]``
    | ``{snaphedge|snapkv}-b{BUDGET%}[-fp16 | -kivi{b}[-g{G}][-p{PCT}-{kind}]]``

    Examples: ``kivi4``, ``kivi2-g16``, ``kivi2-p5-attention_sum``, ``kivi4-p2-sinkkey``,
    ``kivi2-p5-random+sink``, ``snaphedge-b10`` (keep 10%, survivors FP16), ``snapkv-b10-kivi4``,
    ``snaphedge-b10-kivi4-p5-sinkkey`` (SnapHedge eviction, INT4 survivors, 5% of them protected in FP16).
    ``PCT`` is a percentage (5 -> 0.05).  ``residual_length`` defaults to 128, or 64 for eviction methods
    (the team spec's "last 64 tokens stay FP16").
    """
    if name == "fp":
        return MethodSpec("fp", None, 16)
    if name == "int8":
        return MethodSpec("int8", KVQuantConfig.int8(), 8)
    ev = _EVICT_RE.match(name)
    if ev:
        return _parse_eviction(name, ev, 64 if residual_length is None else residual_length, score_window)
    residual_length = 128 if residual_length is None else residual_length
    m = _METHOD_RE.match(name)
    if not m:
        raise ValueError(
            f"unknown method {name!r}; expected fp | int8 | kivi{{2,4}}[-g<G>][-p<PCT>-<kind>] | "
            f"(snaphedge|snapkv)-b<PCT>[-fp16|-kivi...] with kind in {sorted(_KINDS)}"
        )
    bits, g = int(m["bits"]), int(m["g"] or 32)
    if m["p"] is None:
        cfg = KVQuantConfig.kivi(bits=bits, group_size=g, residual_length=residual_length)
    else:
        kind = m["kind"]
        if kind not in _KINDS:
            raise ValueError(f"unknown protection kind {kind!r} in {name!r}; choose from {sorted(_KINDS)}")
        method, policy = _KINDS[kind]
        cfg = KVQuantConfig.kivi(
            bits=bits, group_size=g, residual_length=residual_length,
            protected_fraction=float(m["p"]) / 100.0, saliency_method=method,
            score_window=score_window, sink_policy=policy, sink_tokens=1,
        )
    return MethodSpec(name, cfg, bits)


def _parse_eviction(name: str, ev: re.Match, residual_length: int, score_window: int) -> MethodSpec:
    budget = float(ev["b"]) / 100.0
    store = ev["store"]
    common = dict(budget=budget, kind=ev["ev"], residual_length=residual_length)
    if store in (None, "fp16"):
        return MethodSpec(name, KVQuantConfig.snaphedge(bits=16, **common), 16)
    m = _METHOD_RE.match(store)
    if not m:
        raise ValueError(f"cannot parse the storage part {store!r} of {name!r}; expected fp16 | kivi{{2,4}}[-g<G>][-p<PCT>-<kind>]")
    bits, g = int(m["bits"]), int(m["g"] or 32)
    extra: dict = {}
    if m["p"] is not None:
        kind = m["kind"]
        if kind not in _KINDS:
            raise ValueError(f"unknown protection kind {kind!r} in {name!r}; choose from {sorted(_KINDS)}")
        method, policy = _KINDS[kind]
        extra = dict(protected_fraction=float(m["p"]) / 100.0, saliency_method=method, sink_policy=policy)
    return MethodSpec(name, KVQuantConfig.snaphedge(bits=bits, group_size=g, **common, **extra), bits)


PRESETS: dict[str, dict[str, Any]] = {
    # fits on a CPU in minutes; verifies the plumbing, says nothing about recall at scale
    "smoke": dict(
        methods=["fp", "int8", "kivi4", "kivi2", "kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random"],
        context_tokens=[640], depths=[0.1, 0.5, 0.9], seeds=2,
    ),
    # the required experiments first: baselines + one protection level against both controls
    "priority": dict(
        methods=["fp", "int8", "kivi4", "kivi2",
                 "kivi4-p5-attention_sum", "kivi4-p5-sinkkey", "kivi4-p5-random",
                 "kivi2-p5-attention_sum", "kivi2-p5-sinkkey", "kivi2-p5-random"],
        context_tokens=[8192], depths=[0.1, 0.25, 0.5, 0.75, 0.9], seeds=3,
    ),
    # The merged family at the team's 10% budget, in three groups so each comparison is budget-matched:
    #   (1) which tokens EXIST: attention-based eviction vs our selectors (random control, key norm, sink + key norm)
    #   (2) which survivors stay FP16: SnapHedge's attention score vs our selectors, incl. the random control
    #   (3) eviction without quantization
    "hybrid": dict(
        methods=["fp", "kivi4",
                 "snapkv-b10-kivi4", "snaphedge-b10-kivi4",
                 "random-b10-kivi4", "randsink-b10-kivi4", "keynorm-b10-kivi4", "sinkkey-b10-kivi4",
                 "snaphedge-b10-kivi4-p5-attention_sum", "snaphedge-b10-kivi4-p5-sinkkey", "snaphedge-b10-kivi4-p5-random",
                 "snaphedge-b10"],
        context_tokens=[8192], depths=[0.1, 0.25, 0.5, 0.75, 0.9], seeds=3,
    ),
    # the full spec matrix: 8K/16K/32K x 5 depths x 5 seeds x 2%/5% x INT4/INT2 x 3 selectors
    "full": dict(
        methods=["fp", "int8", "kivi4", "kivi2"] + [
            f"kivi{b}-p{p}-{k}" for b in (4, 2) for p in (2, 5) for k in ("attention_sum", "sinkkey", "random")
        ],
        context_tokens=[8192, 16384, 32256], depths=[0.1, 0.25, 0.5, 0.75, 0.9], seeds=5,
    ),
}


# --------------------------------------------------------------------------- #
# prompt sizing
# --------------------------------------------------------------------------- #
def fit_document(tokenizer, doc_tokens: int, depth: float, seed: int, needle_copies: int = 1):
    """
    A passkey example whose DOCUMENT (everything before the question) is exactly
    ``doc_tokens`` tokens.  The overhead (instruction + needle) is measured with the
    tokenizer, then the filler is shrunk to compensate.
    """
    probe = build_passkey_example(tokenizer, doc_tokens, depth, seed=seed, needle_copies=needle_copies)
    overhead = probe.question_start - doc_tokens
    filler = doc_tokens - overhead
    if filler < 1:
        raise ValueError(f"doc_tokens={doc_tokens} is smaller than the fixed prompt overhead ({overhead})")
    ex = build_passkey_example(tokenizer, filler, depth, seed=seed, needle_copies=needle_copies)
    if ex.question_start != doc_tokens:
        raise RuntimeError(f"could not size the document: got {ex.question_start}, wanted {doc_tokens}")
    return ex


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cache_bytes(cache) -> int:
    if hasattr(cache, "memory_report"):
        return cache.memory_report().total_bytes
    return storage_bytes([t for layer in cache.layers for t in (layer.keys, layer.values)])


def row_key(row: dict) -> tuple:
    # the protocol is part of the identity: a query-blind and a query-aware run are different experiments
    return (row["method"], row["context_tokens"], row["needle_depth"], row["seed"], row.get("protocol", "query_blind"))


PROTOCOLS = ("query_blind", "query_aware")


def _base_row(model_id: str, spec: MethodSpec, doc_tokens: int, depth: float, seed: int,
              protocol: str = "query_blind") -> dict[str, Any]:
    c = spec.config
    prot = c is not None and c.protected_fraction > 0
    return {
        "model": model_id, "method": spec.label, "bits": spec.bits,
        "group_size": None if c is None else c.group_size,
        "residual_length": None if c is None else c.residual_length,
        "protected_fraction": c.protected_fraction if c is not None else 0.0,
        "saliency_method": c.saliency_method if prot else None,
        "sink_policy": c.sink_policy if prot else None,
        "eviction": c.eviction if c is not None and c.eviction != "none" else None,
        "keep_budget": c.keep_budget if c is not None and c.eviction != "none" else None,
        "context_tokens": doc_tokens, "needle_depth": depth, "seed": seed,
        "protocol": protocol, "exact_match": None, "kv_bytes": None,
        "peak_allocated_bytes": None, "ttft_ms": None, "decode_ms_per_token": None,
        "status": "ok", "reason": None,
    }


def needle_survival(span: torch.Tensor, kept_positions: list[torch.Tensor]) -> dict[str, float | None]:
    """
    How much of the needle survived eviction, from each layer's ``[H_kv, B]`` kept positions.  DIAGNOSTIC ONLY.

      per_head   mean over (layer, KV head) of the fraction of needle tokens that head kept
      any_head   mean over layers of the fraction kept by AT LEAST ONE KV head (the union)
      full       share of (layer, KV head) pairs that kept EVERY needle token

    ``per_head`` is what a head can actually attend to.  ``any_head`` overstates it (for two independent random heads
    keeping 17% each it reads 32%); it is reported only so older results stay interpretable.
    """
    if not kept_positions:
        return {"per_head": None, "any_head": None, "full": None}
    per_head = [torch.isin(span, kp[h]).float().mean().item() for kp in kept_positions for h in range(kp.shape[0])]
    any_head = [torch.isin(span, kp).float().mean().item() for kp in kept_positions]
    full = [bool(torch.isin(span, kp[h]).all()) for kp in kept_positions for h in range(kp.shape[0])]
    return {"per_head": float(statistics.fmean(per_head)), "any_head": float(statistics.fmean(any_head)),
            "full": float(statistics.fmean(full))}


@torch.inference_mode()
def run_one(
    model, tokenizer, model_id: str, spec: MethodSpec, doc_tokens: int, depth: float, seed: int,
    max_new_tokens: int = 12, needle_copies: int = 1, example=None, protocol: str = "query_blind",
) -> dict[str, Any]:
    """
    One (method, context, depth, seed) run.  Raises on error; ``run_matrix`` records it.

    ``protocol``:
      query_blind  the DOCUMENT is prefilled and compressed first; the question arrives afterwards.  The
                   scoring window contains only document text.  (The team spec's "follow-up, Q2" situation.)
      query_aware  the whole prompt INCLUDING the question is prefilled and compressed together, so the
                   observation window covers the question.  (The team spec's needle tests.)  Report separately.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    from transformers import DynamicCache

    from kv_quantization.hf_adapter import QuantizedHFCache
    from kv_quantization.hf_saliency import prefill_document

    row = _base_row(model_id, spec, doc_tokens, depth, seed, protocol)
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    mc = model.config.get_text_config(decoder=True)
    head_dim = getattr(mc, "head_dim", None) or mc.hidden_size // mc.num_attention_heads
    elt = next(model.parameters()).element_size()

    ex = example or fit_document(tokenizer, doc_tokens, depth, seed, needle_copies)
    ids = ex.input_ids.to(device)
    doc, question = ids[:, : ex.question_start], ids[:, ex.question_start:]
    aware = protocol == "query_aware"
    # query_aware: compress the whole prompt except its last token (that token's forward yields the first
    # answer logits, exactly as in a normal prompt); query_blind: compress the document only.
    pre, tail = (ids[:, :-1], ids[:, -1:]) if aware else (doc, question)
    evicting = spec.config is not None and spec.config.eviction != "none"
    cfg = None if spec.config is None else dataclasses.replace(spec.config, seed=seed, debug_positions=evicting)
    cache = DynamicCache() if cfg is None else QuantizedHFCache(model.config, cfg)

    hist = doc.shape[1] if cfg is None or not cfg.residual_length else (doc.shape[1] // cfg.residual_length) * cfg.residual_length
    # with eviction the question is whether the needle SURVIVES, reported separately (needle_kept_fraction)
    in_residual = bool(cfg is not None and not evicting and ex.needle_start + ex.needle_len > hist)
    row.update(passkey=ex.passkey, total_tokens=int(ids.shape[1]), question_tokens=int(question.shape[1]),
               needle_start=ex.needle_start, needle_in_residual=in_residual,
               device=str(device), dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
               max_new_tokens=max_new_tokens, needle_copies=needle_copies)

    base_alloc = 0
    if cuda:
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    # -- document prefill (+ saliency scoring + compression), timed ----------------------------
    _sync(device)
    t0 = time.perf_counter()
    stats = None
    if cfg is None:
        model(input_ids=pre, cache=cache, use_cache=True, logits_to_keep=1)
    else:
        stats = prefill_document(model, cache, pre, includes_question=aware)
    _sync(device)
    prefill_s = time.perf_counter() - t0
    peak_prefill = torch.cuda.max_memory_allocated(device) if cuda else None
    kv_after_prefill = _cache_bytes(cache)
    kept_after_prefill = None
    if evicting:
        kept_after_prefill = int(cache.layers[0].engine.physical_len)
        # DIAGNOSTIC ONLY, computed after the fact from the debug copy of the kept positions: how much of the
        # needle sentence survived.  Never used for selection.
        span = torch.arange(ex.needle_start, ex.needle_start + ex.needle_len)
        surv = needle_survival(span, [l.engine.kept_positions for l in cache.layers if l.engine.kept_positions is not None])
        row["needle_kept_fraction"] = surv["per_head"]
        row["needle_kept_any_head_fraction"] = surv["any_head"]
        # Reading a 5-digit number needs ALL its tokens in the SAME head.  This is a better indicator than the per-token
        # average but NOT sufficient (Qwen2.5-0.5B, query_blind: 61% of heads kept the whole needle, recall still 0/6).
        row["needle_fully_kept_fraction"] = surv["full"]

    # -- question -> first token, timed ---------------------------------------------------------
    t1 = time.perf_counter()
    logits = model(input_ids=tail, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    nxt = logits.argmax(-1, keepdim=True)
    _sync(device)
    question_s = time.perf_counter() - t1

    # -- greedy decode, timed per step ----------------------------------------------------------
    gc_eos = model.generation_config.eos_token_id
    eos = {gc_eos} if isinstance(gc_eos, int) else set(gc_eos or [])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)
    generated: list[int] = []
    step_s: list[float] = []
    for step in range(max_new_tokens):
        tok = int(nxt.item())
        if tok in eos:
            break
        generated.append(tok)
        if step == max_new_tokens - 1:
            break
        t2 = time.perf_counter()
        nxt = model(input_ids=nxt, cache=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
        _sync(device)
        step_s.append(time.perf_counter() - t2)

    text = tokenizer.decode(generated, skip_special_tokens=True)
    seq_len = int(cache.get_seq_length())
    kv_final = _cache_bytes(cache)
    ref_bytes = fp16_kv_payload_bytes(1, mc.num_hidden_layers, mc.num_key_value_heads, seq_len, head_dim, elt)

    row.update(
        exact_match=bool(exact_match(text, ex.passkey)), generated_text=text, generated_token_ids=generated,
        n_generated=len(generated),
        kv_bytes=int(kv_final), kv_bytes_after_prefill=int(kv_after_prefill),
        fp_reference_bytes=int(ref_bytes), kv_reduction_percent=100.0 * (1.0 - kv_final / ref_bytes),
        prefill_ms=1000 * prefill_s, question_ms=1000 * question_s, ttft_ms=1000 * (prefill_s + question_s),
        score_ms=1000 * (stats.score_seconds if stats else 0.0),
        decode_ms_per_token=1000 * statistics.fmean(step_s) if step_s else None,
        decode_ms_median=1000 * statistics.median(step_s) if step_s else None,
    )
    if cuda:
        row.update(
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
            peak_prefill_bytes=int(peak_prefill),
            baseline_allocated_bytes=int(base_alloc),
            peak_over_baseline_bytes=int(torch.cuda.max_memory_allocated(device) - base_alloc),
        )
    else:
        row["memory_note"] = "peak GPU memory not measured: no CUDA device (CPU run)"
    engines = [getattr(layer, "engine", None) for layer in getattr(cache, "layers", [])]
    if engines and engines[0] is not None:
        row["protected_per_layer"] = getattr(engines[0], "protected_count", 0)
        row["effective_protected_fraction"] = getattr(engines[0], "effective_protected_fraction", 0.0)
    if evicting:
        row["kept_tokens_per_head"] = kept_after_prefill
        row["evicted_fraction"] = 1.0 - kept_after_prefill / int(pre.shape[1])
    return row


# --------------------------------------------------------------------------- #
# the matrix
# --------------------------------------------------------------------------- #
def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_matrix(
    model, tokenizer, model_id: str, methods: list[MethodSpec], contexts: list[int],
    depths: list[float], seeds: Iterable[int], out_jsonl: Path, max_new_tokens: int = 12,
    needle_copies: int = 1, resume: bool = False, warmup: bool = True, fail_fast: bool = False,
    progress: Callable[[str], None] = print, runner: Callable[..., dict] | None = None,
    example_factory: Callable[..., Any] | None = None, protocol: str = "query_blind",
    session: str | None = None,
) -> list[dict]:
    """
    Run every (context, depth, seed, method).  Rows are appended to ``out_jsonl`` as they
    finish, so an interrupted run loses nothing; ``resume`` skips rows already recorded as
    ok/skipped (failed rows are retried).
    """
    runner = runner or run_one
    example_factory = example_factory or fit_document
    # One id per invocation.  Timing is only comparable between rows measured in the SAME session (same machine
    # load, same warm-up), so every row records which invocation produced it; `--resume` starts a new session.
    session = session or f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    device = next(model.parameters()).device
    max_pos = model.config.get_text_config(decoder=True).max_position_embeddings
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple, dict] = {}
    rows: list[dict] = []
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["status"] in ("ok", "skipped"):
                    done[row_key(r)] = r
        rows.extend(done.values())
        progress(f"resume: {len(done)} finished rows found in {out_jsonl}")
    elif out_jsonl.exists():
        out_jsonl.unlink()

    seeds = list(seeds)
    if warmup and methods:
        # one untimed pass per method so kernel compilation / allocator warm-up is not billed
        # to the first measured row.  Smallest context, first seed, middle depth; discarded.
        for spec in methods:
            try:
                runner(model, tokenizer, model_id, spec, min(contexts), 0.5, seeds[0], max_new_tokens, needle_copies,
                       protocol=protocol)
            except Exception as exc:  # noqa: BLE001  (warm-up failures are re-reported by the real rows)
                progress(f"warm-up failed for {spec.label}: {type(exc).__name__}: {exc}")
            _cleanup(device)

    total = len(contexts) * len(depths) * len(seeds) * len(methods)
    n = 0
    for ctx in contexts:
        for depth in depths:
            for seed in seeds:
                example = None
                for spec in methods:
                    n += 1
                    base = _base_row(model_id, spec, ctx, depth, seed, protocol)
                    if row_key(base) in done:
                        continue
                    need = ctx + 24 + max_new_tokens          # document + question + answer
                    if need > max_pos:
                        row = {**base, "status": "skipped",
                               "reason": f"needs ~{need} tokens > max_position_embeddings={max_pos}"}
                    else:
                        try:
                            if example is None:
                                example = example_factory(tokenizer, ctx, depth, seed, needle_copies)
                            t_row = time.perf_counter()
                            row = runner(model, tokenizer, model_id, spec, ctx, depth, seed,
                                         max_new_tokens, needle_copies, example=example, protocol=protocol)
                            # whole-run wall time (prefill + question + decode + bookkeeping): what a
                            # time estimate for the remaining matrix should be extrapolated from
                            row["wall_seconds"] = time.perf_counter() - t_row
                        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                            if fail_fast:
                                raise
                            oom = type(exc).__name__ == "OutOfMemoryError"
                            row = {**base, "status": "failed",
                                   "reason": ("CUDA out of memory" if oom else f"{type(exc).__name__}: {exc}")[:400]}
                        finally:
                            _cleanup(device)
                    row.setdefault("session", session)
                    rows.append(row)
                    with out_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(_jsonable(row)) + "\n")
                    tag = row["status"] if row["status"] != "ok" else f"EM={row['exact_match']}"
                    progress(f"[{n}/{total}] ctx={ctx} depth={depth} seed={seed} {spec.label:<28} {tag}")
    return rows


def _jsonable(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (honest at small n and near 0/1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Flag points no other point dominates (higher saved% AND higher accuracy)."""
    out = []
    for p in points:
        dominated = any(
            q is not p and q["memory_saved_percent"] >= p["memory_saved_percent"] and q["accuracy"] >= p["accuracy"]
            and (q["memory_saved_percent"] > p["memory_saved_percent"] or q["accuracy"] > p["accuracy"])
            for q in points
        )
        out.append({**p, "on_frontier": not dominated})
    return out


def summarise(rows: list[dict]) -> dict[str, Any]:
    """Per-method accuracy with Wilson CIs, paired loss vs FP, breakdowns, Pareto points, warnings."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    ok = [r for r in rows if r["status"] == "ok"]
    warnings: list[str] = []

    by_method: dict[str, dict] = {}
    for m in methods:
        allm = [r for r in rows if r["method"] == m]
        okm = [r for r in ok if r["method"] == m]
        k = sum(bool(r["exact_match"]) for r in okm)
        lo, hi = wilson_interval(k, len(okm))
        red = _mean([r.get("kv_reduction_percent") for r in okm])
        by_method[m] = {
            "n_total": len(allm), "n_ok": len(okm),
            "n_failed": sum(r["status"] == "failed" for r in allm),
            "n_skipped": sum(r["status"] == "skipped" for r in allm),
            "n_correct": k, "accuracy": (k / len(okm)) if okm else None, "ci95": [lo, hi] if okm else None,
            "kv_bytes_mean": _mean([r["kv_bytes"] for r in okm]),
            "memory_saved_percent": red,
            "ttft_ms_median": statistics.median([r["ttft_ms"] for r in okm]) if okm else None,
            "decode_ms_per_token_median": (
                statistics.median([r["decode_ms_per_token"] for r in okm if r["decode_ms_per_token"] is not None])
                if any(r["decode_ms_per_token"] is not None for r in okm) else None),
            "score_ms_mean": _mean([r.get("score_ms") for r in okm]),
            "peak_allocated_bytes_max": (max((r["peak_allocated_bytes"] for r in okm
                                              if r.get("peak_allocated_bytes") is not None), default=None)),
            "needle_in_residual_runs": sum(bool(r.get("needle_in_residual")) for r in okm),
            "needle_kept_fraction_mean": _mean([r.get("needle_kept_fraction") for r in okm]),
            "needle_kept_any_head_fraction_mean": _mean([r.get("needle_kept_any_head_fraction") for r in okm]),
            "needle_fully_kept_fraction_mean": _mean([r.get("needle_fully_kept_fraction") for r in okm]),
            "evicted_fraction_mean": _mean([r.get("evicted_fraction") for r in okm]),
        }
        if by_method[m]["n_failed"]:
            warnings.append(f"{m}: {by_method[m]['n_failed']} failed run(s) -- accuracy is over the {len(okm)} ok runs only")

    # paired comparison against the FP reference on identical examples
    paired: dict[str, dict] = {}
    def _ex(r):  # an example is identified by protocol too: never pair a blind row with an aware one
        return (r.get("protocol", "query_blind"), r["context_tokens"], r["needle_depth"], r["seed"])

    fp = {_ex(r): bool(r["exact_match"]) for r in ok if r["method"] == "fp"}
    for m in methods:
        if m == "fp" or not fp:
            continue
        pairs = [(fp[k], bool(r["exact_match"])) for r in ok if r["method"] == m
                 for k in [_ex(r)] if k in fp]
        if not pairs:
            continue
        n = len(pairs)
        paired[m] = {
            "n_paired": n,
            "accuracy_loss_pp": 100.0 * (sum(a for a, _ in pairs) - sum(b for _, b in pairs)) / n,
            "fp_right_method_wrong": sum(a and not b for a, b in pairs),
            "fp_wrong_method_right": sum((not a) and b for a, b in pairs),
        }

    # Timing relative to the FP run on the SAME example.  Contention bursts (a busy CPU, a shared
    # GPU) slow every method on an example together, so ratios cancel what absolute medians cannot.
    def _tx(r):  # a timing pair also needs the same session; rows from before sessions existed share None
        return _ex(r) + (r.get("session"),)

    fp_t = {_tx(r): r for r in ok if r["method"] == "fp"}
    timing: dict[str, dict] = {}
    cross_session = 0
    for m in methods:
        if m == "fp" or not fp_t:
            continue
        dec, ttf = [], []
        for r in ok:
            if r["method"] != m:
                continue
            f = fp_t.get(_tx(r))
            if f is None:
                if any(_ex(r) == _ex(x) for x in ok if x["method"] == "fp"):
                    cross_session += 1           # an FP row exists for this example, but from another session
                continue
            if r["decode_ms_per_token"] and f["decode_ms_per_token"]:
                dec.append(r["decode_ms_per_token"] / f["decode_ms_per_token"])
            if r["ttft_ms"] and f["ttft_ms"]:
                ttf.append(r["ttft_ms"] / f["ttft_ms"])
        timing[m] = {
            "n_paired": len(ttf),
            "decode_ratio_median": statistics.median(dec) if dec else None,
            "ttft_ratio_median": statistics.median(ttf) if ttf else None,
        }
    if cross_session:
        warnings.append(
            f"{cross_session} row(s) have an FP reference from a DIFFERENT session (e.g. appended with --resume), so their "
            "paired timing ratios are omitted: machine load differs between sessions. Re-run `fp` in the same invocation "
            "to time them."
        )
    for m in methods:
        d = [r["decode_ms_per_token"] for r in ok if r["method"] == m and r["decode_ms_per_token"]]
        spread = (max(d) / min(d)) if len(d) >= 3 and min(d) > 0 else None
        by_method[m]["decode_spread_max_over_min"] = spread
        if spread is not None and spread > 2.0:
            warnings.append(
                f"{m}: decode time varies {spread:.1f}x across rows ({min(d):.0f}-{max(d):.0f} ms/token); "
                "absolute timings are noisy (machine contention?). Prefer the paired 'x FP' ratios and "
                "repeat on a quiet machine."
            )

    if "fp" in by_method and by_method["fp"]["accuracy"] is not None and by_method["fp"]["accuracy"] < 0.9:
        warnings.append(
            f"FP baseline recall is only {100 * by_method['fp']['accuracy']:.0f}% "
            f"({by_method['fp']['n_correct']}/{by_method['fp']['n_ok']}); comparisons against it are weak "
            "evidence. The spec requires verifying strong FP recall first."
        )
    protocols = sorted({r.get("protocol", "query_blind") for r in rows})
    if len(protocols) > 1:
        warnings.append(f"rows from {len(protocols)} protocols {protocols} are pooled in the per-method tables; "
                        "report query_blind and query_aware separately (they are different experiments)")
    if "fp" not in by_method:
        warnings.append("no FP reference rows: paired accuracy loss cannot be computed")
    resid = sum(v["needle_in_residual_runs"] for v in by_method.values())
    if resid:
        warnings.append(f"{resid} run(s) had the needle inside the never-compressed residual (trivially recalled)")

    def breakdown(key: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for m in methods:
            cells: dict[Any, list[bool]] = {}
            for r in ok:
                if r["method"] == m:
                    cells.setdefault(r[key], []).append(bool(r["exact_match"]))
            out[m] = {str(c): {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v)}
                      for c, v in sorted(cells.items())}
        return out

    points = [
        {"method": m, "memory_saved_percent": v["memory_saved_percent"], "accuracy": v["accuracy"],
         "ci95_low": v["ci95"][0], "ci95_high": v["ci95"][1], "n": v["n_ok"]}
        for m, v in by_method.items() if v["accuracy"] is not None and v["memory_saved_percent"] is not None
    ]
    return {
        "by_method": by_method, "paired_vs_fp": paired, "timing_vs_fp": timing,
        "by_context": breakdown("context_tokens"), "by_depth": breakdown("needle_depth"),
        "pareto": pareto_frontier(points), "warnings": warnings,
        "counts": {"rows": len(rows), "ok": len(ok),
                   "failed": sum(r["status"] == "failed" for r in rows),
                   "skipped": sum(r["status"] == "skipped" for r in rows)},
    }


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
def _fmt(x, spec=".1f", none="-"):
    return none if x is None else format(x, spec)


def _markdown(summary: dict, env: dict | None) -> str:
    L = ["# Benchmark summary", ""]
    c = summary["counts"]
    L.append(f"rows: {c['rows']} (ok {c['ok']}, failed {c['failed']}, skipped {c['skipped']})")
    if env:
        L.append(f"device: {env.get('gpu_name') or 'CPU'} | torch {env.get('torch')} | transformers {env.get('transformers')}")
    for w in summary["warnings"]:
        L.append(f"\n> WARNING: {w}")
    L += ["", "## Per method", "",
          "| method | ok/total | exact match | 95% CI | KV saved % | loss vs FP (pp) | TTFT ms (median) | TTFT x FP | decode ms/tok (median) | decode x FP | peak GPU MiB (max) |",
          "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, v in summary["by_method"].items():
        ci = "-" if v["ci95"] is None else f"[{100 * v['ci95'][0]:.0f}, {100 * v['ci95'][1]:.0f}]%"
        loss = summary["paired_vs_fp"].get(m, {}).get("accuracy_loss_pp")
        peak = None if v["peak_allocated_bytes_max"] is None else v["peak_allocated_bytes_max"] / 1024**2
        acc = "-" if v["accuracy"] is None else f"{100 * v['accuracy']:.0f}% ({v['n_correct']}/{v['n_ok']})"
        tv = summary["timing_vs_fp"].get(m, {})
        L.append(f"| {m} | {v['n_ok']}/{v['n_total']} | {acc} | {ci} | {_fmt(v['memory_saved_percent'])} | "
                 f"{_fmt(loss, '+.1f')} | {_fmt(v['ttft_ms_median'], '.0f')} | {_fmt(tv.get('ttft_ratio_median'), '.2f')} | "
                 f"{_fmt(v['decode_ms_per_token_median'], '.1f')} | {_fmt(tv.get('decode_ratio_median'), '.2f')} | "
                 f"{_fmt(peak, '.0f')} |")
    ev = {m: v for m, v in summary["by_method"].items() if v.get("evicted_fraction_mean") is not None}
    if ev:
        L += ["", "## Eviction diagnostics (needle survival is measured AFTER selection; it never influences it)", "",
              "| method | tokens evicted | needle tokens kept, per head | kept in at least one KV head | needle kept IN FULL, same head | exact match |",
              "|---|---:|---:|---:|---:|---:|"]
        pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
        for m, v in ev.items():
            acc = "-" if v["accuracy"] is None else f"{100 * v['accuracy']:.0f}%"
            L.append(f"| {m} | {pct(v['evicted_fraction_mean'])} | {pct(v.get('needle_kept_fraction_mean'))} | "
                     f"{pct(v.get('needle_kept_any_head_fraction_mean'))} | {pct(v.get('needle_fully_kept_fraction_mean'))} | {acc} |")
        L += ["", "Recalling a multi-token answer needs ALL its tokens in the same head, so the 'in full' column is the more "
                  "relevant one -- but it is not sufficient: which layers and heads keep the needle matters too."]
    L += ["", "## Pareto points (measured memory saved vs exact-match accuracy)", "",
          "| method | KV saved % | accuracy | n | on frontier |", "|---|---:|---:|---:|:---:|"]
    for p in sorted(summary["pareto"], key=lambda p: -p["memory_saved_percent"]):
        L.append(f"| {p['method']} | {p['memory_saved_percent']:.1f} | {100 * p['accuracy']:.0f}% | {p['n']} | "
                 f"{'yes' if p['on_frontier'] else ''} |")
    L += ["", "The frontier uses POINT ESTIMATES only and ignores uncertainty: at small n the intervals overlap",
          "heavily, so a method being off the frontier is not evidence that it is worse.",
          "'x FP' columns are medians of per-example ratios against the FP run on the same example, which",
          "cancels contention bursts that absolute medians absorb.", "",
          "Accuracy is over `ok` runs; failed and skipped runs are listed in results.csv with reasons.",
          "Small n gives wide intervals -- read the CI column, not just the point estimate.", ""]
    return "\n".join(L)


def write_outputs(rows: list[dict], out_dir: Path, env: dict | None = None) -> dict[str, Path]:
    """results.csv, summary.json, summary.md, pareto.csv, env.json (+ pareto.png if matplotlib exists)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = sorted({k for r in rows for k in r} - set(SPEC_FIELDS))
    cols = SPEC_FIELDS + extra
    paths = {"csv": out_dir / "results.csv", "summary_json": out_dir / "summary.json",
             "summary_md": out_dir / "summary.md", "pareto_csv": out_dir / "pareto.csv"}
    with paths["csv"].open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})

    summary = summarise(rows)
    paths["summary_json"].write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    paths["summary_md"].write_text(_markdown(summary, env), encoding="utf-8")
    with paths["pareto_csv"].open("w", newline="", encoding="utf-8") as f:
        pc = ["method", "memory_saved_percent", "accuracy", "ci95_low", "ci95_high", "n", "on_frontier"]
        w = csv.DictWriter(f, fieldnames=pc)
        w.writeheader()
        for p in summary["pareto"]:
            w.writerow({k: p[k] for k in pc})
    if env is not None:
        (out_dir / "env.json").write_text(json.dumps(_jsonable(env), indent=2), encoding="utf-8")
        paths["env"] = out_dir / "env.json"
    png = plot_pareto(summary["pareto"], out_dir / "pareto.png")
    if png:
        paths["pareto_png"] = png
    return paths


def plot_pareto(points: list[dict], path: Path) -> Path | None:
    """Scatter of memory saved vs accuracy with CI bars and the frontier. None if matplotlib is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not points:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    for p in points:
        yerr = [[100 * (p["accuracy"] - p["ci95_low"])], [100 * (p["ci95_high"] - p["accuracy"])]]
        ax.errorbar(p["memory_saved_percent"], 100 * p["accuracy"], yerr=yerr, fmt="o" if p["on_frontier"] else "x",
                    capsize=3, label=p["method"])
    fr = sorted((p for p in points if p["on_frontier"]), key=lambda p: p["memory_saved_percent"])
    ax.plot([p["memory_saved_percent"] for p in fr], [100 * p["accuracy"] for p in fr], "--", linewidth=1)
    ax.set_xlabel("KV cache memory saved vs FP (%), measured")
    ax.set_ylabel("exact-match accuracy (%), 95% Wilson CI")
    ax.set_title("Memory saved vs recall")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
