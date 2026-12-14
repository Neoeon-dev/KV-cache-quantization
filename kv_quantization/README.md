# Member 2 — KV Cache Quantization

Track: **Squeezing Long-Context Inference into Less Memory**, Problem 2.
Owner deliverables: INT8 and KIVI-style INT4 baselines (Phase 1), and
**Saliency-Protected Mixed Precision** (Phase 2).

This document is the design of record. It is written so that each claim is
either (a) math you can check, or (b) a number produced by a script in this
repo. Anything not yet measured is marked **NOT MEASURED**.

---

## 1. What this track is and is not

**Is:** reducing the bytes used by the key/value tensors that the model caches
during autoregressive decoding, by storing them at lower numerical precision.
Every token stays in the cache — nothing is evicted, nothing is merged.

**Is not:** weight quantization (the model's parameters stay fp16), training or
fine-tuning, token eviction (Member 1), or token merging (Member 3).

The thing being compressed, per transformer layer, is a pair of tensors

```
K, V : [B, H_kv, T, D]
```

| symbol | meaning | why it matters here |
|---|---|---|
| `B` | batch size | 1 for all our experiments (single-sequence focus) |
| `H_kv` | number of **key/value** heads | with GQA this is much smaller than the query-head count; it is the single biggest lever on cache size |
| `T` | tokens cached so far | grows by 1 per decode step; 8K–32K in our evaluation |
| `D` | head dimension | 64 or 128 for our candidate models |

Uncompressed size:

```
bytes = 2 · B · L · H_kv · T · D · 2
         ↑                          ↑
       K and V                  fp16 bytes
```

`L` is the number of layers. This formula is implemented once, in
`memory.fp16_kv_payload_bytes`, and the tests pin it against a hand-computed
value so it cannot silently drift.

---

## 2. Quantization design

### 2.1 Grouping — the one decision that matters

Quantization error is driven by the **dynamic range inside a group**. One scale
must cover every element in its group, so a single outlier inflates the step
size for everything else sharing that scale. The art is choosing groups whose
members have similar magnitude.

KIVI's empirical observation is that **keys and values have differently shaped
outliers**:

- **Keys** have a handful of *feature channels* that are persistently large
  across all tokens. Therefore group keys **along the token axis** (`axis=2`),
  so each channel gets its own scales and the outlier channels are quarantined.
  This is *per-channel* quantization.
- **Values** show no such channel structure. Therefore group values **along the
  feature axis** (`axis=3`), one scale per token per group of features. This is
  *per-token* quantization.

`tests/test_quantization.py::test_per_channel_beats_per_token_for_channel_outlier_keys`
reproduces this on synthetic data with injected channel outliers: per-channel
grouping must beat per-token grouping by >5× in mean absolute error, or the
test fails. That test is the executable version of the argument above.

### 2.2 The two quantizers

**Symmetric signed (INT8 baseline).** One parameter per group:

```
scale = max|x| / 127
q     = clamp(round(x / scale), −127, +127)
x̂     = q · scale
```

Symmetric means zero maps to code 0 exactly. We use `−127..+127` rather than
`−128..127` so the range is symmetric about zero — giving up one code to avoid
an asymmetry that would bias the reconstruction.

**Asymmetric affine (KIVI-style INT4/INT2).** Two parameters per group:

```
scale = (max − min) / (2^b − 1)
q     = clamp(round((x − min) / scale), 0, 2^b − 1)
x̂     = q · scale + min
```

Asymmetric is the right choice at low bit-width: with only 16 (INT4) or 4
(INT2) codes available, spending half of them on a sign you may not need is
unaffordable. Min–max affine spends every code inside the group's actual range.

### 2.3 Degenerate cases, handled not hoped

| case | what breaks naively | what we do |
|---|---|---|
| all-zero group (symmetric) | `scale = 0` → divide by zero → NaN | force `scale = 1`; codes are 0, `x̂ = 0` — exact |
| constant group (asymmetric) | `max − min = 0` → `scale = 0` → NaN | force `scale = 1`; codes are 0, `x̂ = min` — exact |
| fp16 input with large magnitudes | reducing in fp16 overflows to `inf` | all statistics computed in fp32 |
| incomplete final group | zero-padding drags min/max toward 0 and corrupts the scale of *real* elements | pad by replicating the last real element — it is already inside the group's range, so the scale is unchanged |

Padded slots are wasted storage. They are counted, not ignored.

### 2.4 Metadata precision

Scales and zero-points are **stored in fp16** by default (`scale_dtype`),
matching KIVI. Crucially, the forward quantization divides by the *stored*
(already fp16-rounded) scale, so the encoder and decoder agree exactly — there
is no hidden mismatch where quantization used fp32 and dequantization used
fp16.

Metadata is not free, and this is where "INT4 gives 75% savings" stops being
true. Per group of size `g`, affine quantization stores one scale + one zero in
fp16 = 4 bytes, amortized over `g` elements:

| group size | payload bits/elem (INT4) | metadata bits/elem | total | real saving vs fp16 |
|---:|---:|---:|---:|---:|
| 32 | 4.0 | 1.0 | 5.0 | 68.75% |
| 64 | 4.0 | 0.5 | 4.5 | 71.875% |
| 128 | 4.0 | 0.25 | 4.25 | 73.4% |

and for INT2 the metadata is relatively far worse:

| group size | payload bits/elem (INT2) | metadata bits/elem | total | real saving vs fp16 |
|---:|---:|---:|---:|---:|
| 32 | 2.0 | 1.0 | 3.0 | 81.25% |
| 64 | 2.0 | 0.5 | 2.5 | 84.375% |

The ideal-savings table in the brief (75% for INT4, 87.5% for INT2) ignores
metadata entirely. **We report measured bytes**, and `memory.KVMemoryReport`
breaks them down into payload / scales / zeros / protected fp16 / residual /
indices so there is nowhere for overhead to hide. Larger groups save metadata
but raise quantization error — that trade-off is an ablation, not a guess.

### 2.5 True sub-byte packing

A `uint8` tensor holding values 0–15 is **not** INT4 compression. `packing.py`
packs 2 codes per byte (INT4) or 4 per byte (INT2), little-endian within the
byte, and `tests/test_packing.py` asserts the exact byte layout, exact
round-trip for every representable code, correct handling of lengths that do
not divide evenly, and that the buffer really is `n·bits/8` bytes.

---

## 3. Memory accounting

Three different numbers get conflated in the literature. This repo keeps them
apart:

1. **Logical bytes** — `numel × element_size`. Paper arithmetic.
2. **Storage bytes** — size of the distinct underlying allocations, deduplicated
   by storage pointer. A narrow view of a big arena reports the whole arena,
   because the arena is what is resident. This is the number to quote for
   "persistent KV cache memory".
3. **Peak VRAM** — `torch.cuda.max_memory_allocated()` around a real forward
   pass, with proper synchronisation and reset. **A byte estimate is not a peak
   VRAM measurement** and will never be reported as one.

A known limitation to state up front: a *dequantize-then-attend* reference
implementation materializes a full-precision copy of one layer's cache during
attention. That reduces *persistent* storage but may not reduce *peak* VRAM.
We will measure both and report the gap honestly rather than quoting only the
flattering number.

---

## 4. Module layout

```
kv_quantization/
  quantization.py      ✅ grouped symmetric / asymmetric quantization math
  packing.py           ✅ true INT4 / INT2 bit packing
  memory.py            ✅ logical vs. storage byte accounting
  config.py            ✅ validated configuration + INT8 / KIVI presets
  quantized_tensor.py  ✅ one packed K or V tensor: dequantize, append, byte counts
  kivi_cache.py        ✅ per-layer state machine + multi-layer container
                          (INT8 is the same engine: KVQuantConfig.int8(); there is
                           deliberately no separate int8_cache.py)
  hf_adapter.py        ✅ Transformers v5 Cache adapter (QuantizedHFCache)
  smoke.py             ✅ passkey prompt builder + scheme->cache factory (NOT the shared harness)
  saliency.py          ✅ window-attention scoring + protected-token selection (pure torch)
  mixed_precision.py   ✅ protected-FP16 + packed low-bit layer (Phase 2)
  hf_saliency.py       ✅ attention hook (captures post-RoPE queries) + document prefill
  benchmark.py         ✅ matrix runner core: timing, resume, Wilson CIs, paired loss, Pareto data
  snaphedge_nh_global.py  ✅ the team's SnapHedge selection function (vendored, byte-identical, unchanged)
  snaphedge_layer.py   ✅ eviction + mixed-precision hybrid layer (per-head survivors, no position bytes)
  profiling.py         ⬜ VRAM / latency measurement helpers
  tests/               ✅ test_quantization, test_packing, test_memory, test_cache,
                          test_hf_adapter, test_real_model_smoke (skips if no cached model),
                          test_saliency, test_mixed_precision, test_hf_saliency,
                          test_sink_controls, test_sink_keynorm_baseline,
                          test_benchmark_core, test_benchmark_run,
                          test_snaphedge_scoring, test_snaphedge_layer, test_snaphedge_hf (oracle),
                          test_merge_results, test_kaggle_bundle
scripts/
  model_kv_profile.py       ✅ KV arithmetic per checkpoint (config download only)
  env_report.py             ✅ record versions / device for reproducibility
  measure_cache_storage.py  ✅ real stored bytes at a model's shape (synthetic K/V)
  smoke_generate.py         ✅ ONE passkey example through one scheme on a real checkpoint
  saliency_sanity.py        ✅ small-scale first look: protection vs random vs uniform
  run_benchmark.py          ✅ the benchmark matrix CLI (--dry-run, --resume, --summarise-only)
```

✅ = implemented and tested. ⬜ = planned.

---

## 4b. The cache engine (milestone 3)

State of one layer is `quantized history || FP16 residual`, chronological.

```
update(k_new, v_new):
    output  = dequant(history) || residual || k_new        # what attention sees
    pending = residual || k_new
    if len(pending) >= R:  quantize the leading floor(len/R)*R tokens into history;
                           the remainder (< R tokens) becomes the new residual
```

* **Prefill is exact.** On the first call history and residual are empty, so the
  output *is* the input. Only the stored cache is lossy.
* **State is a function of length only.** After any update the residual holds
  `< R` tokens, so `history = (T // R) * R`. Chunked and one-shot prefill land in
  the same state (tested bit for bit).
* **`residual_length` must be a multiple of `group_size`** for channel-grouped
  Keys, so every flush forms only complete groups and nothing is padded.
  Padding *is* supported by the primitives and is counted; it appears when
  `head_dim % group_size != 0` for token-grouped tensors.
* **The residual is an owned copy.** A slice of the prefill tensor would keep the
  entire prefill allocated through its storage, erasing the savings. A test fails
  if this regresses (verified by deliberately reintroducing the bug).
* **Deviation from the KIVI reference:** INT4/INT2 packed in pure PyTorch rather
  than 2-bit with fused CUDA kernels; flushes happen in blocks of `R` tokens.
  The grouping axes (per-channel K, per-token V), asymmetric min-max, and the FP16
  residual follow the paper.

## 4c. Transformers v5 adapter (milestone 4)

`hf_adapter.py`: `QuantizedHFCache(model.config, KVQuantConfig.kivi(bits=4))` is a
`transformers.Cache` built from `CacheLayerMixin` layers (the same construction as
HF's own `QuantizedCache`), delegating all compression to the engine above.

```python
cache = QuantizedHFCache(model.config, KVQuantConfig.kivi(bits=4))
out = model.generate(**inputs, cache=cache, do_sample=False)   # note: cache=, not past_key_values=
print(cache.memory_report().summary())
```

**Verified facts about Transformers 5.27.0** (read from the installed source and
confirmed by tests, not assumed):

* The cache keyword is **`cache=`**. `past_key_values=` still works but warns and
  is scheduled for removal (5.40.0 for `forward`, 6.0.0 for `generate`). Anyone
  sharing a harness across v5 versions should use `cache=`.
* Layer cache layout is `[B, H_kv, T, D]`; with GQA, `H_kv < H_q` (Qwen2.5-0.5B:
  2 of 14, Qwen2.5-3B: 2 of 16). The closed-form FP size equals the actually
  allocated bytes of a `DynamicCache` exactly.
* Masks: the model asks `get_mask_sizes(query_len)`. We answer
  `(seq_len + query_len, 0)` -- the length `update()` returns, offset 0 -- which is
  what keeps masks, cache positions and RoPE positions consistent. Keys are cached
  *after* RoPE at their true absolute positions and order is never changed, so
  nothing about RoPE needs special handling.

**What the integration tests prove** (`tests/test_hf_adapter.py`, real Transformers
generation on a tiny random-weight Qwen2 with GQA; no download):

* When nothing is quantized (residual longer than the sequence) generation and
  scores are **bit-identical to `DynamicCache`**, including a left-padded batch.
  Any difference there would be an adapter bug, not quantization error.
* Prefill-step logits are exact for every scheme.
* Decode error grows as bits shrink; cache length, quantized/residual split,
  determinism, reset, and memory accounting are checked.
* Three deliberate adapter bugs (off-by-one mask, dropped history, wrong length)
  were each caught by the suite.

Random weights mean these tests establish *plumbing*, not recall.

### Real-checkpoint smoke results (Qwen2.5-0.5B-Instruct, CPU, bf16)

`tests/test_real_model_smoke.py` and `scripts/smoke_generate.py`. The 0.5B model
shares the 3B target's family, tokenizer and GQA design but has 24 layers and
head_dim 64 (3B: 36 layers, head_dim 128), so **passing here does not validate 3B
numbers.** Run it:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme fp
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme int8
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme kivi4
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme kivi2
```

Observed (one prompt of 656 tokens, passkey at 50% depth, bf16 reference):

| scheme | KV saved vs bf16 | passkey (1 example) | note |
|---|---:|---|---|
| fp (DynamicCache) | 0 | found | |
| INT8 | 48.4% | found | tokens identical to fp |
| KIVI INT4 g32 r128 | 66.0% | found | continuation diverges from fp after the digits |
| KIVI INT2 g32 r128 | 78.0% | found | continuation diverges from fp after the digits |

**Read this table for what it is.** It is a *smoke test*: two prompts, an easy task
(the passkey is stated twice, inside highly repetitive filler), a 0.5B model. It
shows the schemes run end to end and that byte savings are real. It is **not
evidence of recall parity** -- that needs the full depth x length x sample matrix
on the target model, which is not run yet. The FP baseline recalled the passkey in
both prompts tried, but strong FP recall is still to be established by the harness.

Savings depend strongly on context length because the FP16 residual (up to
`residual_length - 1` tokens) is a fixed cost: the same INT4 config saves 66.0% at
~660 tokens but only 48.0% at ~370 tokens. The 8K-32K evaluation is where the
asymptotic figures (68-73% for INT4) apply.

Non-finite scores: `generate(min_new_tokens=...)` sets EOS logits to `-inf` on the
FP path and the compressed path alike (verified). The tests therefore assert "no
NaN, no +inf, -inf only at EOS ids" rather than a blanket `isfinite`.

## 4d. Saliency-Protected Mixed Precision (milestone 5)

**Hypothesis (to be tested, not assumed):** uniform INT2/INT4 distorts some KV vectors
that matter for exact retrieval; keeping a small set of high-saliency tokens in FP16
may improve recall at a similar memory budget. High attention does not necessarily
imply factual importance, so this may well fail -- a negative result is a result.

### Pipeline

```
prefill_document(model, cache, doc_ids)          # query-blind: document only
    for each layer, inside the forward pass:
        cache.update(k, v)       stage the exact FP16 K/V, return them (prefill is exact)
        attention hook           score = last-W-queries attention over all keys   [T]
        cache.receive_scores     split staged K/V into protected | compressed | residual
model.generate(doc + question, cache=cache)      # question arrives AFTER compression
```

* **Where the queries come from.** A cache only sees K and V. In Transformers v5 each
  attention layer calls `attention_interface(module, query, key, value, mask, ...)`
  with the post-RoPE query and the cache's returned key. `hf_saliency.saliency_scoring`
  wraps the `sdpa` entry of that interface for one prefill, slices the trailing `W`
  queries, scores them, hands the scores to the layer's cache, then calls the original
  attention -- so the model's output is bit-identical (tested). Only `sdpa` is
  supported; other implementations raise instead of silently scoring nothing.
* **Scores** (per layer, one mask shared across KV heads and batch -- the simplest
  granularity): `attention_sum` = sum over the window of head-averaged attention paid
  to the token; `attention_max` = the max instead; `key_l2` = mean key norm (needs no
  attention); `random` = seeded control. Window `W` defaults to 64.
* **Cost / no T x T.** Window scoring is O(W*T*D) per layer, processed in query chunks
  of 16, so transient memory is `B*H_q*16*T*4` bytes -- never T x T.
* **Peak memory.** Compression happens layer by layer inside the forward pass, so only
  one layer's staged FP16 K/V exists beyond what the model already holds; the full FP16
  cache of all layers is never resident at once. The cost of scoring is measured and
  reported (`PrefillStats.score_seconds`) so it can be included in end-to-end numbers.
  (This is reasoning from the design; peak VRAM is **not yet measured**.)
* **Logits.** `prefill_document` passes `logits_to_keep=1`; full-vocab logits at 32K
  tokens would be ~20 GB of fp32 for a 152K-vocab model.

### Storage layout and the Key-grouping interaction

Positions split into three disjoint sets: **residual** `[hist, T)` (FP16, as in Phase 1),
**protected** `P` (FP16, chosen from `[0, hist)` only, `hist = (T // R) * R`), and
**compressed** `[0, hist) \ P` (packed low-bit, chronological).

Keys are grouped along the token axis in blocks of `G`. Removing protected tokens
leaves holes in absolute position, but groups are formed over the *compact* stream of
consecutive non-protected tokens, so a group may straddle a hole. That is harmless: a
channel's min/max over `G` tokens does not depend on whether they were adjacent.

To keep the stream a whole number of groups, the protected count is rounded to the
nearest multiple of `G` (minimum one group, never silently zero). Measured, not
assumed: **0 padded slots**, later flush blocks append cleanly, and the achieved
fraction differs from the request by at most `G/2` tokens (at `hist=640`, `G=32`: 5% ->
32 tokens, 10% -> 64). The random control uses the same count, so budgets match
exactly. Protected positions cost `int32 x n_p` per layer and are counted in
`index_bytes`; the complement is recomputed on demand and never persisted. Protecting
a token swaps its packed bytes + metadata for FP16 K and V plus an index; the exact
extra cost is asserted in `test_protection_costs_the_predicted_extra_bytes_over_uniform`.

**A confound to keep in mind.** If protected tokens are the outlier-heavy ones,
removing them from the groups also *narrows the groups' ranges*, which helps the rest.
So any gain over uniform may come from "outliers no longer inflate scales" rather than
"the protected token is exact". Random protection does not remove outliers, so
saliency-vs-random is the contrast that separates the two explanations.

### Query-blind vs query-aware

Decided by *what is prefilled*, not by a flag: prefill the document alone and the
selection cannot depend on the question (tested: identical protected sets for different
questions). If the question is in the prefill, the window overlaps it; that is
query-aware, recorded as `mode="query_aware"` by the caller's declaration, and must be
reported separately. Nothing selects using the needle location or the answer.

### What the tests establish (`test_saliency`, `test_mixed_precision`, `test_hf_saliency`)

* Window attention equals the trailing rows of a naive full T x T reference, including
  the GQA head mapping (a deliberately wrong tiled mapping is shown to differ),
  causality, boolean and additive padding masks, and chunking invariance.
* **Through the real model**, the hook's scores match HF *eager* attention
  (`output_attentions=True`) at every layer, for both aggregations, a window smaller
  than the chunk, and a left-padded batch.
* Protected tokens are unchanged FP16 at their original positions; the compressed
  stream equals direct quantization of the non-protected tokens bit for bit; protected,
  compressed and residual positions partition the sequence; order is chronological after
  decode flushes; the selection stays fixed; bytes match a hand computation and the
  report equals measured storage (no hidden copies); inputs are never aliased.
* Mutation checks: nine deliberate bugs (scrambled scatter, double-counted tokens,
  off-by-one residual, inverted selection, pinned view; first-W instead of last-W
  queries, ignored scaling, wrong GQA grouping, dropped padding mask) were each caught.

### Limitations (stated, not hidden)

* The prefill must be a **single forward pass** over the document so the last `W`
  queries and all keys are available together; chunked document prefill is not scored.
* Selection is **per layer, shared across KV heads**, and fixed at prefill (decode
  tokens are never protected). Per-KV-head selection and dynamic protection are not
  implemented.
* Documents shorter than one residual window (`< R` tokens) protect nothing.
  **Tokens in the final `< R` positions are never compressed**, so a needle placed
  there is trivially recalled; experiments must size documents so the needle is in the
  compressed region (the sanity script does, and checks it).
* At short contexts the minimum-one-group rule inflates the fraction (2% of 256 tokens
  is one group = 12.5%); 2% is only representable at roughly 1.6K+ eligible tokens.
* Protected variants cost **more** bytes than uniform at the same bit width; every
  comparison against uniform must state its bytes. Saliency vs random is the matched one.
* Batch > 1 shares one selection across the batch (scores are batch-averaged).

### First look on a real model (sanity experiment -- NOT the benchmark)

`scripts/saliency_sanity.py`; raw rows in `results/saliency_sanity_int2_qwen0.5b.json`
(120 rows). Reproduce (about 45 minutes on this CPU):

```powershell
.\.venv\Scripts\python.exe scripts\saliency_sanity.py --bits 2 --seeds 4 --out results\saliency_sanity_int2_qwen0.5b.json
```

Setup: Qwen2.5-0.5B-Instruct, bf16, CPU. 640-token document (residual empty, so every
needle depth falls in the compressed region -- checked), single-copy passkey, depths
10/50/90%, 4 seeds = 12 prompts. **Query-blind**: the document is compressed before the
question exists in the cache; the scoring window is the document's own last 64 tokens.
Metric: log-likelihood of the 5 passkey digits, teacher-forced, paired against FP on the
same prompt. FP recovers the passkey on 12/12 prompts (log-lik about -0.02 to -0.05), so
there is headroom to see damage.

| method | dlogp vs FP | passkey (teacher-forced) | KV MiB | saved | needle capture | sink protected |
|---|---:|---:|---:|---:|---:|---:|
| FP | 0 | 12/12 | 7.50 | 0% | - | - |
| uniform INT2 g32 | -1.11 +- 0.25 | 11/12 | 1.41 | 81.2% | - | - |
| uniform INT2 g16 | -0.52 +- 0.16 | 11/12 | 1.88 | 75.0% | - | - |
| 5% attention_sum | -0.21 +- 0.08 | 12/12 | 1.71 | 77.1% | 0.23 | 0.88 |
| 5% attention_max | -0.27 +- 0.11 | 11/12 | 1.71 | 77.1% | 0.09 | 0.88 |
| 5% key_l2 | -0.77 +- 0.23 | 10/12 | 1.71 | 77.1% | 0.02 | 0.04 |
| 5% random | -0.78 +- 0.27 | 11/12 | 1.71 | 77.1% | 0.05 | 0.03 |
| 10% attention_sum | -0.24 +- 0.08 | 12/12 | 2.02 | 73.0% | 0.37 | 0.88 |
| 10% random | -0.82 +- 0.20 | 10/12 | 2.02 | 73.0% | 0.10 | 0.07 |
| 5% attention_sum, query-aware | -0.07 +- 0.02 | 12/12 | 1.83 | 76.0% | 0.22 | 0.88 |

"5%"/"10%" are 32/64 of 640 tokens (group-aligned). *Needle capture* = fraction of the
15 needle-sentence tokens that ended up protected, averaged over layers: a post-hoc
diagnostic that never influences selection. *Sink protected* = fraction of layers that
protected token 0. +- is a standard error treating the 12 prompts as independent (they
are not -- see below).

Paired contrasts (mean difference in digit log-likelihood, positive = first is better):

| contrast | difference |
|---|---:|
| 5% attention_sum - 5% random (same bytes) | +0.57 +- 0.28 |
| 10% attention_sum - 10% random (same bytes) | +0.58 +- 0.20 |
| 5% attention_max - 5% random (same bytes) | +0.51 +- 0.28 |
| 5% key_l2 - 5% random (same bytes) | +0.01 +- 0.33 |
| 5% attention_sum - uniform g16 (saliency uses fewer bytes) | +0.31 +- 0.21 |
| 5% random - uniform g32 | +0.34 +- 0.29 |
| query-aware - query-blind (5% attention_sum) | +0.14 +- 0.08 |

Direction is consistent across needle depths (5% attention_sum vs 5% random: -0.18 vs
-0.61 at 10% depth, -0.32 vs -1.27 at 50%, -0.12 vs -0.46 at 90%).

**What this does and does not show.**

* It shows the Phase 2 pipeline works on a real model and that saliency-guided
  protection did better than random protection at identical bytes on these prompts,
  by roughly 2-3 standard errors.
* **Open confound -- the attention sink.** Both attention methods protect token 0 in 88%
  of layers; random and `key_l2` almost never do. The track's own hypothesis names the
  sink as a fragile vector, so the gain over random may come mostly from protecting that
  *one* token rather than from finding the needle (the attention methods also capture
  about 4x more needle tokens than chance, but that is 3-4 tokens of 32). This
  experiment cannot separate the two. The controls were run afterwards -- see
  "Sink controls" below, which changes the interpretation.
* **Not independent samples.** All 12 prompts share identical filler text; only the
  passkey digits and needle depth vary. The standard errors are therefore optimistic.
* **Scope.** 0.5B model, 640 tokens, one easy task, teacher-forced log-likelihood rather
  than free-generation exact match, 11 of 12 passkeys already recovered by plain INT2.
  Nothing here is a statement about Qwen2.5-3B or 8K-32K contexts, and 2% protection is
  not representable at this length.
* **Scoring cost (measured, this run):** attention scoring took 0.20 s of a 10.5 s prefill
  on average (about 2%), CPU, 24 layers, 640 tokens. Peak VRAM was not measured.

### Sink controls (follow-up on the same 12 prompts)

Two new options, `sink_policy="pin"|"exclude"` and `sink_tokens`, let the first `k`
tokens be always protected (counted inside the budget) or never protected. Tests assert
all three policies protect the same number of tokens and cost identical bytes. Script:
`scripts/saliency_sanity.py --controls`; raw rows in
`results/saliency_sink_controls_int2_qwen0.5b.json`.

```powershell
.\.venv\Scripts\python.exe scripts\saliency_sanity.py --bits 2 --seeds 4 --controls --out results\saliency_sink_controls_int2_qwen0.5b.json
```

**Reproducibility:** the four reference methods shared with the first run (FP, uniform
g32, 5% random, 5% attention_sum) reproduced **bit-identically on all 48 shared rows**.

All rows below use the same 32-of-640-token budget and the same 1.714 MiB.

| method | dlogp vs FP | passkey | needle capture | sink protected | damage closed* |
|---|---:|---:|---:|---:|---:|
| uniform INT2 g32 (reference, 1.41 MiB) | -1.11 +- 0.25 | 11/12 | - | - | 0% |
| 5% random | -0.78 +- 0.27 | 11/12 | 0.05 | 0.03 | 30% |
| 5% random + sink pinned | -0.59 +- 0.36 | 10/12 | 0.05 | 1.00 | 47% |
| 5% attention_sum, sink excluded | -0.49 +- 0.13 | 12/12 | 0.24 | 0.00 | 56% |
| 5% attention_max, sink excluded | -0.88 +- 0.26 | 11/12 | 0.09 | 0.00 | 21% |
| 5% key_l2 + sink pinned | -0.25 +- 0.13 | 11/12 | **0.02** | 1.00 | 77% |
| 5% attention_sum | -0.21 +- 0.08 | 12/12 | 0.23 | 0.88 | 81% |

\*share of the uniform-INT2-g32 log-likelihood damage that the method removes; a
descriptive rescaling of the column before it, not a separate measurement.

Paired contrasts (positive = first is better; "wins" = prompts out of 12):

| contrast | difference | wins |
|---|---:|---:|
| attention_sum - attention_sum with sink excluded | +0.28 +- 0.10 | 10/12 |
| key_l2 + sink - key_l2 (no sink pin) | +0.51 +- 0.24 | 11/12 |
| random + sink - random | +0.19 +- 0.44 | 10/12 |
| attention_sum - key_l2 + sink | +0.05 +- 0.15 | 8/12 |
| attention_sum, sink excluded - random | +0.29 +- 0.28 | - |
| attention_sum, sink excluded - random + sink | +0.10 +- 0.39 | 4/12 |
| attention_max, sink excluded - random | -0.10 +- 0.37 | - |

**Reading it (N=12, one easy task, 0.5B model -- suggestive, not conclusive):**

* **The sink is doing real work.** Taking it away from `attention_sum` costs 0.28 +- 0.10
  (10/12 prompts) -- the best-determined number here. Pinning it onto `key_l2` helps by
  0.51 +- 0.24 (11/12), turning a method that was no better than random into one that
  closes 77% of the damage.
* **A method that finds no needle matches attention scoring.** `key_l2 + sink` captures
  only 0.02 of the needle tokens (below chance) yet is statistically indistinguishable from
  `attention_sum` (+0.05 +- 0.15). So the earlier gain over random is **not** evidence that
  the attention window finds the needle. It is consistent with "protect the sink plus a
  few large-norm / structural tokens", which needs no attention hook.
* **Beyond the sink, no reliable benefit is shown.** With the sink excluded, attention
  scoring is only about 1 standard error better than random (+0.29 +- 0.28) and
  indistinguishable from random-with-sink (+0.10 +- 0.39); `attention_max` without the
  sink is no better than random. This is low power, so it does *not* show attention is
  useless beyond the sink -- only that these 12 prompts cannot tell.
* **Random + sink is noisy** (+0.19 +- 0.44): the point estimate improves but the data
  cannot confirm it.
* **What to test at scale:** a simple "pin token 0 + top-k key norm" rule is a strong,
  hook-free competitor, so the real benchmark must include it (and sink-pinned random) as
  baselines before any claim that attention-based saliency adds value.

### Named baseline: sink + key-norm (hook-free)

`KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05)` = `key_l2` selection with
the first token pinned. It exists because the sink controls showed it matching
attention scoring on the sanity prompts without capturing the needle, so **any claim that
attention-based saliency adds value must beat this baseline, not only random protection**.

* Needs no attention hook and no queries: it works with a plain `model.generate`.
* Protects exactly the same number of tokens, at exactly the same bytes, as every other
  protected variant at the same `protected_fraction` (tested against random, random+sink
  and plain key-norm).
* Query-blind by construction: selection depends only on the prefill keys.
* Smoke-test it, and the plain-random control at the same budget, on a real checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme kivi2-sinkkey5
.\.venv\Scripts\python.exe scripts\smoke_generate.py --scheme kivi2-random5
```

One prompt on the 0.5B model recovered the passkey with 74.0% KV saved at 656 tokens --
a smoke test of the plumbing, not evidence about recall.

### Measured storage (synthetic K/V, Qwen2.5-3B shape, 8192 + 20 tokens)

Produced by `scripts/measure_cache_storage.py`; raw rows in
`results/storage_qwen3b_8k.json`. Bytes are real (deduplicated allocations).
**Content is random, so this says nothing about accuracy.**

| method | KV MiB | saved % | ideal payload % | metadata MiB |
|---|---:|---:|---:|---:|
| fp16 reference | 288.70 | 0 | 0 | 0 |
| INT8 (per-token, group = head_dim) | 146.61 | 49.22 | 50.00 | 2.26 |
| KIVI INT4, g32 | 90.70 | 68.58 | 75.00 | 18.00 |
| KIVI INT4, g64 | 81.70 | 71.70 | 75.00 | 9.00 |
| KIVI INT4, g128 | 77.20 | 73.26 | 75.00 | 4.50 |
| KIVI INT2, g32 | 54.70 | 81.05 | 87.50 | 18.00 |
| KIVI INT2, g64 | 45.70 | 84.17 | 87.50 | 9.00 |
| KIVI INT2, g128 | 41.20 | 85.73 | 87.50 | 4.50 |

The shortfall against the ideal column is metadata plus the 20-token FP16
residual (0.70 MiB). These are the numbers to quote -- not the ideal column.

### Known limitations (stated, not hidden)

* **Dequantize-then-attend.** Each `update` materialises one layer's full-precision
  K and V as a temporary. Persistent storage is compressed; **peak VRAM may not
  fall by the same amount**, and decode cost is O(T) per layer per token. Not yet
  measured -- needs a GPU. No speedup is claimed.
* **Batch / beam search:** per-layer state assumes a fixed batch; `reorder_cache`
  and `batch_select_indices` are not implemented.
* **fp16 scale overflow:** bf16 inputs with group range > 65504 x qmax need
  `scale_dtype=float32`. Underflow (tiny ranges) is handled and regression-tested.

---

## 4e. Benchmark runner (milestone 6)

`scripts/run_benchmark.py` (CLI) over `kv_quantization/benchmark.py` (tested core). It runs
the (context x depth x seed x method) matrix under the query-blind protocol, streams every
row to `results.jsonl`, and writes the CSV/JSON/Pareto outputs the spec asks for.

```powershell
# 1. size the run and check it fits BEFORE renting a GPU (config.json only; exact weight count)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --dry-run

# 2. CPU plumbing check (about 12 minutes on this machine; says nothing about recall at scale)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --preset smoke --out results\bench_smoke_qwen0.5b

# 3. the real runs, on a GPU.  Resumable: re-run the same command after an interruption.
python scripts/run_benchmark.py --preset priority --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --out results/bench_3b_priority --resume
python scripts/run_benchmark.py --preset full     --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype float16 --out results/bench_3b_full --resume

# 4. re-aggregate an existing results.jsonl (e.g. after merging runs); runs nothing
python scripts/run_benchmark.py --summarise-only --out results/bench_3b_priority
```

**Methods** are named `fp | int8 | kivi{2,4}[-g<G>][-p<PCT>-<kind>]`; `kind` is one of
`attention_sum`, `attention_max`, `key_l2`, `random`, `sinkkey` (pin sink + key norm;
hook-free), `random+sink`, `key_l2+sink`, `attention_sum-nosink`, `attention_max-nosink`.
Example: `kivi2-p5-attention_sum` = INT2 with 5% saliency-protected FP16 tokens.

**Presets.** `smoke` (CPU, 7 methods x 1 context x 3 depths x 2 seeds = 42 runs), `priority`
(10 methods x 8K x 5 depths x 3 seeds = 150 runs: baselines plus one protection level
against both controls), `full` (the spec matrix: 16 methods x {8192, 16384, 32256} x 5
depths x 5 seeds = 1200 runs). `32256` = 252 x 128, the largest 128-multiple that leaves
room for the question and answer under Qwen2.5's 32,768 limit. **Per-run time is not
estimated here** -- it is unmeasured until a small GPU slice is run
(`--preset priority --seeds 1`). Rows whose prompt would exceed the model's limit are
recorded as `skipped` with a reason.

**Protocol and fairness.** The document is sized to exactly `--context-tokens` tokens
(`fit_document`, verified for many lengths/depths/seeds), so a 128-multiple target leaves an
empty residual and every needle depth is compressed (a needle in the residual would be
recalled trivially; such runs are flagged `needle_in_residual` and warned about). The
document is prefilled and compressed -- including any saliency scoring -- *before* the
question exists in the cache. All methods see the same prompt, greedy decoding, answer
extraction (first digit run == passkey), device and dtype. A warm-up pass per method is run
and discarded so kernel/allocator start-up is not billed to the first measured row.

**Metric definitions** (all CUDA-synchronised): `prefill_ms` = document prefill *including*
scoring and compression; `score_ms` = the saliency-hook part of it; `ttft_ms` = `prefill_ms`
+ the question forward; `decode_ms_per_token` = mean over the 1-token steps after the first
token. `kv_bytes` = persistent cache bytes at the end (measured allocation, not an estimate);
`kv_reduction_percent` is against the closed-form FP reference for the same sequence length.
On CUDA, `peak_allocated_bytes` / `peak_prefill_bytes` come from `torch.cuda.max_memory_allocated`
with the peak reset per row, and `peak_over_baseline_bytes` subtracts what was already
allocated (the weights) so KV-related peak is separable from model memory.
**On CPU these are `null` with a `memory_note` -- never a guess.**

**Honest aggregation.** Accuracy is over `ok` runs with a 95% Wilson interval (valid at small
n and near 0/1). Failed (e.g. `CUDA out of memory`) and skipped runs stay in `results.csv` with
reasons, are counted per method, and trigger a warning -- they are never silently dropped or
scored. The "loss vs FP" is paired on identical examples, with the discordant counts shown.
A warning fires if FP recall is below 90% (the spec requires strong FP recall first).
`pareto.csv` holds one measured (memory saved %, accuracy, CI, n, on_frontier) row per method
for Member 3's chart; `pareto.png` is written only if matplotlib is installed.

**What the tests establish** (`test_benchmark_core`, `test_benchmark_run`): Wilson intervals match
hand-derived values; paired loss, Pareto flags and warnings are computed correctly; the matrix
covers every cell, streams to disk, warm-ups are not recorded, oversized prompts are skipped
without reaching the runner, failures are recorded and the run continues, and `--resume` re-runs
only failed cells with no duplicates. On a tiny model with the real tokenizer: documents are
exactly the requested length, **the timed decode loop produces exactly the tokens
`model.generate` does** (FP, INT8, INT4, three protected variants), TTFT includes the prefill,
score time is zero for hook-free methods, CPU runs report no peak memory, and runs are
deterministic. Four deliberate runner bugs (off-by-one decode, TTFT without prefill, fabricated
CPU peak memory, question leaking into the compressed prefill) were each caught.

### CPU smoke run of the runner (plumbing demonstration -- NOT a result)

`--preset smoke` on Qwen2.5-0.5B, bf16, CPU: 42 rows (7 methods x 3 depths x 2 seeds, 640-token
document, empty residual), all `ok`; outputs in `results/bench_smoke_qwen0.5b/`. It shows every
output file is produced and consistent. Measured, not estimated:

| method | KV saved | exact match (n=6, 95% CI) | decode vs FP (paired) | TTFT vs FP (paired) |
|---|---:|---|---:|---:|
| fp | 0% | 6/6 [61, 100]% | - | - |
| int8 | 48.4% | 6/6 [61, 100]% | 1.21x | 0.95x |
| kivi4 | 66.5% | 6/6 [61, 100]% | 1.32x | 0.96x |
| kivi2 | 78.5% | 5/6 [44, 97]% | 1.22x | 0.98x |
| kivi2 + 5% attention_sum | 74.6% | 6/6 [61, 100]% | 1.47x | 1.07x |
| kivi2 + 5% sinkkey | 74.6% | 6/6 [61, 100]% | 1.43x | 1.04x |
| kivi2 + 5% random | 74.6% | 6/6 [61, 100]% | 1.54x | 1.04x |

* **Accuracy says nothing here.** n=6 per method; every interval spans at least 36 points and the
  intervals overlap. The one miss (INT2, depth 10%) is one prompt.
* **The tool caught its own noisy timings.** Absolute decode times varied 2.6-3.4x across rows for
  *every* method, because bursts of machine contention slowed all methods on an example together
  (the summary prints a warning for each). Absolute medians were therefore unusable (the three
  protected variants, which run identical cache code, read 163 / 261 / 290 ms/token); the **paired
  ratio against the FP run on the same example** is what to read, and it puts them at 1.43-1.54x.
  This was found by inspecting this run, then added to the runner with tests.
* **What the ratios do suggest, on CPU only:** the dequantize-then-attend design costs roughly
  1.2-1.5x per decode step here, and nothing in prefill/TTFT (0.95-1.07x). This matches the limitation
  stated in section 4b -- no speedup is claimed -- but it is a CPU number and may not transfer to a GPU.
* Peak GPU memory is `null` for every row (no CUDA device), as designed.

**Not yet measured:** anything on a GPU, Qwen2.5-3B, or contexts beyond 640 tokens. Member 3's shared
harness does not exist yet; this runner is this track's own and uses its own prompt format
(`kv_quantization/smoke.py`). Adopting the shared harness means replacing `fit_document` /
`exact_match` and keeping the cache classes.

## 4f. Running on Kaggle

```powershell
.\.venv\Scripts\python.exe scripts\make_kaggle_bundle.py      # -> dist\kv_quantization_kaggle.zip + dist\kv_cache_kaggle.ipynb
```

1. On kaggle.com create a **Dataset** from `kv_quantization_kaggle.zip` (code only, ~130 KiB).
2. **File -> Import Notebook** with `kv_cache_kaggle.ipynb`; set *Accelerator* to a GPU (T4 x2 or P100),
   *Internet* ON (phone-verified account), and **Add Input** -> your dataset.
3. Run the cells in order, stopping at the first red one. The notebook: checks the GPU, copies the
   project, upgrades `transformers` to v5, runs the tests, runs the **GPU smoke test on the 0.5B model
   (the first time this code touches CUDA)**, sizes the 3B run, measures a 10-run slice to turn
   *measured* seconds-per-run into an estimate, then runs the `priority` preset with `--resume`.
   Optional cells: both T4s in parallel (merged with `scripts/merge_results.py`) and the full matrix.

Why a Kaggle T4 is enough: Qwen2.5-3B weights are 5.75 GiB at fp16 and the FP16 KV cache is ~1.1 GiB
at 32K, comfortably inside 16 GB (activations and allocator overhead are extra; `--dry-run` prints the
lower bound). Things to know:

* **Hardware parity.** Latency and peak memory are only comparable to other numbers from the *same* GPU
  model; re-run the FP baseline on Kaggle if teammates measured elsewhere.
* **fp16 on T4.** The T4 has no native bf16, so the default is fp16. If FP recall comes out ~0% or the
  text is garbled in the smoke test, fp16 overflowed -- the notebook says to re-run with `--dtype bfloat16`.
* **Sessions end.** Interactive outputs are lost with the session; use *Save & Run All* for unattended runs,
  or zip and download. Every run is resumable from `results.jsonl`.
* **Untested here:** Python 3.11/3.12 (Kaggle's) -- this was developed on 3.15 -- and every CUDA path.
  The notebook's smoke step exists to find such problems cheaply.
* The tests guard the bundle: the zip is extracted into a clean directory and run with this repository off
  the path, and every script, flag, preset and method name in the notebook is checked against the real CLIs
  (a renamed flag fails the suite, not a GPU session).

## 4g. The SnapHedge hybrid: token eviction + our mixed-precision storage

**Request:** mix the team's `SnapHedge-NH-global` selection (`snaphedge_nh_global.py`, write-up in
`SnapHedge_NH_global.md`) with this track's quantization. **Result:** one cache in which SnapHedge decides *which
tokens exist* and our storage decides *how the survivors are held*.

### What each half contributes

| | SnapHedge-NH-global (the team's file) | this track |
|---|---|---|
| decides | which tokens to **keep** (per layer, per KV head); the rest are deleted | how kept tokens are **stored**: FP16, packed INT4/INT2, or INT + an FP16-protected tier |
| budget | `B` tokens, e.g. 10% of the prompt | bytes per token |
| from the write-up | "optional 4-bit storage on top" (their own KIVI inside `kvbench`) | our KIVI-style per-channel Keys / per-token Values, true bit packing, measured bytes |

We use their selection function **unchanged** (`kv_quantization/snaphedge_nh_global.py` is a byte-identical copy; a test
fails if it drifts from `snaphedge_nh_global.py`). SnapKV is the same function with `share=1.0` (question part only),
checked against an independent max-pool + top-k oracle.

### Per-layer pipeline (all inside the prefill forward pass)

```
cache.update(k, v)         stage the exact K/V, return them (prefill attention stays exact)
attention hook             window_scores[h,t] = attention from the last 32 queries
                           total_scores[h,t]  = attention from ALL queries      (summed over the G query heads of KV head h)
                           (+ the model's own RoPE tables, to undo RoPE for the novelty part)
snaphedge_nh_global_keep   -> B survivors per KV head: last 32 tokens + question / novelty / history parts
store the survivors        window (32)            -> FP16 residual
                           protected tier (opt.)  -> FP16, chosen per head       (Phase 2 idea, among the survivors)
                           the rest               -> INT4/INT2 stream, per-channel Keys, per-token Values
                           (bits=16: every survivor stays FP16 = eviction only)
```

* **No T x T matrix is ever stored.** The all-queries sum is accumulated in query chunks; transient memory is
  `H_q * chunk * T * 4` bytes. The *compute* is O(T^2 * D) per layer, so prefill does extra work (the write-up reports
  about 2x); the runner records it as `score_ms` / `ttft_ms`. **Not yet measured on a GPU.**
* **Per-head sets fit our storage** because quantization never mixes heads: each head's survivors form their own
  stream, so `[1, H, n, D]` is an ordinary tensor whose slot `j` came from a different original position in each head.
* **Zero position bytes.** Keys are cached after RoPE, and attention is a softmax over a *set* of keys, so storage
  order is irrelevant; positions of new tokens come from a counter. (The Phase 2 layer stored `int32` positions;
  this one stores none. A debug-only CPU copy exists for diagnostics and is not counted.)
* **Budget alignment, measured.** Per-channel Keys need the packed stream to be whole groups, so the kept count is
  rounded: within half a group of the request (`plan_eviction`). Tiny budgets are inflated to at least one group.
  The achieved count is what is reported.

### Positions and the attention mask (the subtle part)

After eviction the cache holds `P` tokens but the model has processed `L > P`. Two different lengths are needed:

* **logical length `L`** -> `get_seq_length()` -> RoPE position and `cache_position` of the next token;
* **physical length `P`** -> how many keys attention sees.

Transformers v5 builds the causal mask from `get_mask_sizes() = (kv_length, kv_offset)` and `get_query_offset()`;
slot `s` is treated as position `s + kv_offset`. Every stored token precedes every new token, so `kv_offset = L - P`
(the evicted count) makes all stored slots visible and keeps a multi-token chunk causal.

**Verified against an oracle that shares no code with the cache or mask logic:** one ordinary forward pass over
`doc + question + answer` with attention wrapped so that, in each layer and each query head, later tokens may attend
only to that head's kept document tokens (+ later tokens, causally). The evicted cache, fed the same tokens in chunks
(`11, 1, 1, ..., 9, 1, 1, ..., 4`: a question, decode steps, a second turn), matches its logits to `2e-4`, for SnapHedge
and SnapKV; greedy `generate` equals greedy decoding under the oracle. Forcing `kv_offset=0`, or using the physical
length as the position, makes the oracle test fail (so it can fail).

### Our selectors merged into the eviction stage (random, key norm, sink + key norm)

The hybrid has two independent choices, and **our selectors are available in both**:

| stage | choice | options |
|---|---|---|
| 1. which tokens **exist** (eviction) | `<policy>-b<budget>` | `snapkv`, `snaphedge` (need the attention hook) and our `random`, `randsink`, `keynorm`, `sinkkey` (no hook) |
| 2. which survivors stay **FP16** (protected tier) | `-p<pct>-<score>` | `attention_sum`, `key_l2`, `sinkkey`, `random`, `random+sink`, `key_l2+sink` (our hook-free ones only under hook-free eviction) |

| eviction policy | rule (per KV head, outside the 32-token window) | attention hook | role |
|---|---|---|---|
| `snapkv` | top pooled attention from the window | yes | team baseline |
| `snaphedge` | question + novelty + history parts | yes (all-queries pass) | team method |
| `random` | seeded random survivors, independent per head | no | budget-matched **control** |
| `randsink` | random, first token always kept | no | control for "is it only the sink?" |
| `keynorm` | largest key L2 norm | no | cheap baseline |
| `sinkkey` | first token + largest key norm | no | the hook-free baseline from the sink controls |

Every policy returns the same shape (`[H, B]`, window last) and feeds the **same** protected tier and storage, so at one
budget they hold the same number of tokens and cost **identical bytes**; tests assert this for all six, with and without the
protected tier, in the layer and through the runner. Hook-free policies compress the prompt inside plain
`model.generate(prompt)` (no `prefill_document`); that is the query-aware situation, since the whole prompt is one prefill.
Each is checked against the explicit per-head-mask oracle in a real model, and the random ones against seeding rules
(same seed -> same tokens; different per head, layer and seed; independent of the K/V content).

### Methods and commands

```powershell
# names:  {snaphedge|snapkv|random|randsink|keynorm|sinkkey}-b<BUDGET%>[-fp16 | -kivi{2,4}[-g<G>][-p<PCT>-<kind>]]
#   snaphedge-b10                      keep 10%, survivors FP16 (eviction only)
#   snapkv-b10-kivi4                   SnapKV selection, INT4 survivors
#   snaphedge-b10-kivi4                SnapHedge selection, INT4 survivors
#   snaphedge-b10-kivi4-p5-sinkkey     ... plus 5% of survivors FP16 (pinned sink + large key norm)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --preset hybrid --protocol query_blind --out results\hybrid_blind
.\.venv\Scripts\python.exe scripts\run_benchmark.py --preset hybrid --protocol query_aware --out results\hybrid_aware
```

**Two protocols, never pooled.** `query_blind`: the document is compressed first, the question arrives afterwards (the team
spec's hard follow-up situation: the observation window holds only document text). `query_aware`: the question is part
of the compressed prompt, so the window sees it (the team spec's needle tests). Rows record the protocol, resume and
pairing keep them apart, and the summary warns if they are pooled.

### Limits (stated)

* Batch size 1; the prompt must be prefilled in **one** forward pass (the team's engine uses 512-token chunks; this
  cannot, because the scores need every query and key together). Selection is fixed at prefill; every layer keeps the same
  count (one mask serves all layers).
* `attention_max` is not available for the protected tier under eviction (it needs per-head window maxima).
* The kept count depends on storage only through group alignment, so FP16 survivors keep slightly fewer tokens than INT ones
  at the same nominal budget; the runner reports the achieved count.
* **Not reproduced:** the team's reported numbers (Qwen2.5-1.5B, T4, their own engine and KIVI). This implementation
  differs (our KIVI, alignment, residual of 32 window tokens + decode, single-pass prefill), so those numbers say nothing
  about ours and ours say nothing about theirs until run under `test_spec/` on the same prompts.
* **The team's test suite is not integrated.** `KV Cache extended/test_spec.zip` defines RULER-style needle tasks
  (passkey, niah_single/multikey/multivalue/multiquery, variable tracking), 120 LongBench questions, and a 60-chat
  follow-up test, with a chat template, answer prefixes and `kvbench` scorers. This runner still uses its own
  single-needle passkey prompt. Running the team's prompts through our cache is the natural next step.

### First real-model results (Qwen2.5-0.5B, CPU, 768-token documents; demonstration scale, NOT the benchmark)

Runs: `results/bench_hybrid_blind_qwen0.5b/` and `results/bench_hybrid_aware_qwen0.5b/` (6 prompts per method per protocol:
depths 0.1/0.5/0.9 x seeds 0/1; 20% budget; FP recovered the passkey 6/6 in both). The two protocols are **separate
experiments** and are never pooled. Peak GPU memory is `null` (CPU).

| method | KV saved (blind / aware) | exact match, query_blind (n=6) | exact match, query_aware (n=6) |
|---|---:|---|---|
| fp | 0% | 6/6 | 6/6 |
| kivi4 (no eviction) | 66.8% | 6/6 | 6/6 |
| snapkv-b20-kivi4 | 88.1% / 89.4% | **0/6** [0, 39]% | 4/6 [30, 90]% |
| snaphedge-b20-kivi4 | 88.1% / 89.4% | **1/6** [3, 56]% | 4/6 [30, 90]% |
| snaphedge-b20-kivi4 + 5% FP16 (`p5-sinkkey`) | 85.3% / 86.6% | 0/6 | 3/6 [19, 81]% |
| snaphedge-b20 (survivors FP16, no quantization) | 77.7% / 78.7% | 0/6 | 3/6 [19, 81]% |

Decode cost, as paired ratios against the FP run on the same prompt (CPU, noisy -- the tool raised noise warnings):
quantization alone costs **1.44-1.50x** per step (dequantize-then-attend), while the evicting INT4 caches cost
**0.94-1.09x** and FP16 survivors **0.81-0.88x**: attending to ~20% of the keys pays for the dequantization.

**What this does and does not show (n=6, one easy task, a 0.5B model):**

* **The hybrid works as a cache**: 88-89% of the KV saved while keeping the model running correctly (see the oracle
  below). It also composes with the protected tier (85-87% saved).
* **At a 20% budget most of the recall is gone**, much more under `query_blind` (0-1 of 6) than `query_aware` (3-4 of 6),
  which is the direction the SnapKV design predicts (the window can only favour the question if it contains it).
  Quantization is not the cause: INT4 alone is 6/6, and FP16 survivors (no quantization) also fail.
* **No evidence either way between SnapKV and SnapHedge here**: 0/6 vs 1/6 and 4/6 vs 4/6, intervals overlap
  completely. The write-up's claimed SnapHedge advantage is on follow-up questions, with a 1.5B model, 16K-32K prompts and 60
  chats; this run is not a test of it, and it neither supports nor refutes those numbers.
* The protected tier did not help here (and cannot be judged at n=6).

#### Is the low recall a bug? Checked on the real checkpoint

The tiny-model oracle cannot rule out a problem specific to this model (14 query heads over 2 KV heads, bf16). So the same
per-head-mask oracle was run on Qwen2.5-0.5B itself, using the kept sets from an actual run (one prompt, depth 0.5):

| | cache vs oracle | eviction itself (oracle vs full) | passkey-digits log-likelihood (full -0.02) |
|---|---:|---:|---|
| FP16 survivors | max logit diff **0.28** (bf16 noise) | 9.6 | oracle -11.64, cache -11.78 |
| INT4 survivors | 1.47 (the oracle models no quantization), top-1 agreement 100% | 9.8 | oracle -10.94, cache -10.76 |

The cache reproduces the independent implementation, so the loss of recall is the *method's* effect at this budget.

#### Why recall fails although most of the needle survives (diagnostic only; it uses the needle location, so it is not a method)

**A correction first.** The runner's first survival diagnostic (`needle sentence kept`, 84-94% for SnapKV/SnapHedge) tested
membership in the *union* of the two KV heads, so it measured "kept by at least one head". That overstates what any one head can
use: for two independent random heads that each keep 17% of the tokens it reads 32%. It is now stored as
`needle_kept_any_head_fraction` (the existing results were relabelled; nothing else about them changed), and
`needle_kept_fraction` is computed **per head**. A regression test reproduces the 17%-vs-32% illusion with simulated random heads.

Counted per (layer, KV head) -- as the single-prompt diagnostic below did -- each digit token survived in only **56-79%** of
slots, and a 5-digit number is readable only if *all* its digits are present in the same head. Forcing back **just the five
digit tokens** (in every layer and head) restores the digits' log-likelihood from -9.75 (SnapKV) / -11.64 (SnapHedge) to
-0.05 / -0.06 (full cache: -0.02). The information is in the prompt; the selection drops part of it from the heads that need it.

`needle_fully_kept_fraction` (the share of layer x KV-head pairs that kept the whole needle sentence) is a better indicator than
a per-token average, **but it is not sufficient**: in the runs below, 61% of heads kept the whole needle under `query_blind` and
recall was still 0/6. Which layers and heads keep the needle matters, not just how many.

### Our selectors merged into the eviction stage: results (same prompts, same budget, same bytes)

Appended to the two result folders above with `--resume` (6 prompts per method per protocol; FP and the earlier methods are the
same rows). Rows in the same group hold the same number of tokens and cost identical bytes (88.1% saved blind / 89.4% aware with
INT4 survivors; 85.3% / 86.6% with a 5% FP16 tier; asserted by tests). Qwen2.5-0.5B, CPU, 768-token documents, 20% budget.
`n/m` = not measured (the first run recorded only the union over heads).

**Stage 1 -- which tokens exist** (INT4 survivors):

| eviction policy | needle kept in >=1 KV head (blind / aware) | kept in full, one head | exact match, query_blind | exact match, query_aware |
|---|---:|---:|---|---|
| `snapkv` | 84% / 88% | n/m | 0/6 | **4/6** [30, 90]% |
| `snaphedge` | 90% / 94% | n/m | 1/6 | **4/6** [30, 90]% |
| `random` (control) | 32% / 33% | 0% | 0/6 | 0/6 [0, 39]% |
| `randsink` | 32% / 33% | 0% | 0/6 | 0/6 |
| `keynorm` | 8% / 8% | 0% | 0/6 | 0/6 |
| `sinkkey` | 8% / 8% | 0% | 0/6 | 0/6 |

**Stage 2 -- which survivors stay FP16** (SnapHedge eviction; 5% of the survivors FP16, the rest INT4):

| tier selector | kept in full, one head (blind / aware) | exact match, query_blind | exact match, query_aware |
|---|---:|---|---|
| none (`snaphedge-b20-kivi4`) | n/m | 1/6 | 4/6 |
| `sinkkey` | n/m | 0/6 | 3/6 |
| `random` | 61% / 72% | 0/6 | 4/6 |
| `random+sink` | 61% / 72% | 0/6 | 4/6 |

**What this shows (n=6 per cell, one easy task, a 0.5B model -- suggestive, not conclusive):**

* **Attention-based eviction keeps the needle; our hook-free selectors do not.** SnapKV/SnapHedge kept it in at least one head
  84-94% of the time; `random` 32-33% (what chance gives for a 17%-per-head sample), and the key-norm policies only 8%, *below*
  chance: large-norm keys are not where the passkey sits. In full, in a single head, all four of ours: 0%. Recall follows:
  4/6 versus 0/6 under `query_aware`, with intervals that only just overlap ([30, 90]% vs [0, 39]%).
* **So "sink + key norm matches attention scoring" does not carry over from the protected tier to eviction.** That earlier result was
  about choosing which *survivors* to keep in FP16, where it made little difference; as a rule for deciding what to *delete* it fails.
  Pinning the sink does not rescue it (`randsink`, `sinkkey` equal their un-pinned versions).
* **The `random` controls matter in the other direction too:** random eviction (0/6) is the floor the attention-based policies clear, and
  it keeps the same bytes, so the comparison is not a memory artefact.
* **Under SnapHedge eviction the tier selector made no visible difference** (3/6-4/6 aware, 0/6 blind for all of none / `sinkkey` /
  `random` / `random+sink`); at n=6 this cannot separate them. (The `-p5-attention_sum` tier is in the `hybrid` preset but was not
  run in these real-model demonstrations.)
* **Timing is not reported for the appended rows.** They were measured in a separate invocation (`--resume`), so their paired
  decode-time ratios against the earlier FP rows compared different machine loads (an apparent 0.5x "speedup" that was a load
  artefact). The tool now records a session per row and omits cross-session ratios, with a warning.

## 4h. Sharded LongBench / LoCoMo runs

`kv_quantization/suites/` runs the team's LongBench (120 cases) and LoCoMo (1,986 questions) tests through our caches in five
shards per suite, resumable, with a strict merge; `notebooks/kv_shards.ipynb` does it on Colab or Kaggle after cloning the
repo. Usage, resume rules, what is and is not verified: **[SHARDS.md](SHARDS.md)**.

## 5. Running the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

No GPU and no model download required for the unit tests — that is deliberate,
so the math is proven correct before any expensive experiment runs.

Model sizing (downloads `config.json` only, a few kB):

```powershell
.\.venv\Scripts\python.exe scripts\model_kv_profile.py --vram-gib 16
```
