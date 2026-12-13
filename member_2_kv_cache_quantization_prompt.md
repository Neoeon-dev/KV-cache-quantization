# AI Coding Agent Prompt — Member 2: KV Cache Quantization

## 1. Role and objective

Act as a senior machine learning systems engineer and research coding partner. Help me implement, understand, test, and benchmark my assigned track in a three-member hackathon project titled **Squeezing Long-Context Inference into Less Memory**.

I am **Member 2 — KV Cache Quantization Specialist**. My objective is to reduce the memory footprint of the key-value (KV) cache of an existing 1B–3B instruction-tuned language model while preserving its ability to retrieve facts from earlier context. This is an inference optimization project, not model training or model-weight quantization.

The other members own token eviction/sparsity (Member 1) and the shared recall/VRAM benchmarking harness, token merging, and hybrid integration (Member 3). Keep my implementation modular so it can be integrated with their work. Do not implement their entire tracks or overwrite their code.

## 2. Working instructions

- Inspect the existing repository, dependencies, model configuration, and benchmark interfaces before changing anything. If the repository is empty, propose a minimal structure and then implement it.
- Use Python and PyTorch as the initial implementation stack, with Hugging Face Transformers for model inference. Verify the installed Transformers version and its cache interfaces rather than assuming a particular API. Use an existing reliable low-bit backend where appropriate, but explain what it does and whether it matches our baseline definitions.
- Agree with the shared harness on a single model, tokenizer, prompt format, FP16 baseline, generation settings, device, and metric definitions. Candidate checkpoints from our team plan are `Qwen/Qwen2.5-3B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`. Neither is a mandatory choice until the team agrees; verify context limits, access requirements, and available GPU memory.
- I want to understand the implementation, not merely receive generated code. Explain the mathematics, tensor shapes, design decisions, and trade-offs alongside each milestone. Keep the code readable, typed where useful, and small enough to debug.
- Prefer correctness and reproducible experiments before optimization. Do not start with custom CUDA/Triton kernels unless profiling justifies them and the core solution already works.
- Make incremental changes and run tests after each milestone. Do not claim a benchmark was run unless it actually ran. If GPU access, dependencies, or model access are unavailable, report the blocker and provide a runnable command for the remaining experiment.
- Do not commit credentials, download large model weights without checking storage/access, or make unrelated changes to teammates' files.

## 3. Required deliverables — Phase 1: baselines

### A. Uncompressed reference

Integrate with the team's FP16 reference model. Inspect the cache after prefill and during autoregressive decoding. For typical decoder-only attention, each layer's K and V have shape `[batch, num_kv_heads, sequence_length, head_dim]`; verify this with the chosen model, including grouped-query attention (GQA), rather than assuming query and KV head counts are equal.

The theoretical FP16 KV payload for batch size B is:

`bytes = 2 * B * num_layers * num_kv_heads * sequence_length * head_dim * 2`

The first factor of two represents K and V; the last represents FP16 bytes. Count actual allocated cache storage separately.

### B. Symmetric INT8 cache

Implement and benchmark symmetric signed INT8 quantization of K and V. Start with a documented granularity (for example, per-token or per-group), with an optional simple per-tensor reference for correctness.

For each group:

- `scale = max(abs(x)) / 127`
- `q = clamp(round(x / scale), -127, 127)`
- `x_hat = q * scale`

Handle zero-valued groups safely and compute scales in an appropriate floating-point dtype. Retain the integer payload and scale metadata, not a duplicate persistent FP16 copy. Report the granularity and metadata overhead. INT8 has an ideal 50% payload reduction relative to FP16; actual savings will be smaller with metadata/residuals.

### C. KIVI-style asymmetric INT4 cache

Implement a faithful, clearly documented INT4 adaptation of KIVI. The original KIVI paper is a 2-bit approach, so do not claim that our INT4 adaptation is the original algorithm.

Reference: https://arxiv.org/abs/2402.02750

Core requirements:

- Quantize **Keys per-channel**, grouping along the sequence/token dimension independently for each feature channel.
- Quantize **Values per-token**, grouping along the head feature dimension independently for each token.
- Implement asymmetric affine/min-max quantization. One acceptable representation uses `scale = (max - min) / (2^bits - 1)`, `q = clamp(round((x - min) / scale), 0, 2^bits - 1)`, and `x_hat = q * scale + min`. Document how constant groups, rounding, and metadata precision are handled.
- Support configurable group size (start with 32 or 64 as an engineering choice), padding for incomplete groups, and a configurable recent FP16 residual cache if following the KIVI streaming design. Quantize completed Key groups as the cache grows. Explain any deviations from the reference implementation.
- Store actual packed INT4 data: two unsigned 4-bit values per `uint8` byte. Do not report tensors containing only values 0–15 but stored as one byte each as true INT4 compression.
- Add INT2 packing (four values per byte) as an extension after INT4 is correct; this will support the stretch goal.
- Verify both numerical reconstruction and actual storage consumption.

## 4. Required deliverables — Phase 2: algorithmic modification

Implement **Saliency-Protected Mixed Precision** (also called Outlier-Protected Mixed Precision in the team plan).

### Hypothesis

Uniform low-bit quantization can distort some KV vectors that matter to exact retrieval. Preserving a small subset of high-saliency tokens in FP16 may improve recall at a similar memory budget. Treat this as a hypothesis to test, not an established result. High attention does not necessarily imply factual importance.

### Initial algorithm

1. Prefill a long input sequence and obtain the model's KV cache.
2. Compute a reproducible saliency score for cached tokens using prefill attention. Start with an observation window of recent document queries (e.g., 32 or 64 tokens) and aggregate attention over eligible query positions and heads. Document whether scores and token selections are per-layer, per-KV-head, or shared across heads/layers; start with a per-layer mask shared across KV heads for simplicity.
3. Select the highest-scoring 2% or 5% of eligible tokens. Preserve the original FP16 K and V for those positions. Keep recent residual tokens separate and avoid double counting them.
4. Store all other eligible tokens using packed KIVI-style INT4 or INT2. Preserve original token positions and chronological order when reconstructing or consuming the cache. Explain how non-contiguous protected positions interact with the Key quantization grouping; count any wasted packed slots or padding.
5. During decode, append new tokens, respect the residual/grouping policy, and reconstruct or directly consume the cache while preserving causal masks, RoPE positions, cache positions, and generation semantics. A fixed prefill selection with a documented residual policy is sufficient for the first version; dynamic protection is optional.
6. Measure whether saliency-based protection improves exact recall relative to uniform quantization and random protection at the same memory budget.

Avoid materializing full `T x T` attention matrices for long contexts. Prefer extracting or recomputing a small query window with correct scaling, masking, positional treatment, and GQA mapping. If obtaining attention requires a different attention backend, account for its effect on peak memory and latency. Include saliency extraction costs in end-to-end measurements.

Use a **query-blind** scoring setup as the main comparison: compress the document cache before seeing the final retrieval question. If the question is present during prefill/scoring, label that experiment query-aware and report it separately. Never use the known needle location, ground-truth answer, or test labels when selecting protected tokens.

### Experiments

Compare FP16, INT8, KIVI-style INT4, optionally uniform INT2, and the proposed 2%/5% protected variants. Include random protection using the same number of FP16 tokens and identical residual/group-size settings. Where practical, include a budget-matched competing baseline from Member 1 or 3. Run ablations on protection percentage, low-bit precision, and saliency method; prioritize the required experiments before optional variants.

Ignoring metadata and residuals, the ideal mixed-precision payload uses `16*p + b*(1-p)` bits per element, where `p` is the protected fraction and `b` is the low-bit width. Do not confuse these estimates with measured savings.

| Configuration | Ideal payload saved vs FP16 |
|---|---:|
| INT8 | 50% |
| INT4 | 75% |
| INT4 + 2% FP16 | 73.5% |
| INT4 + 5% FP16 | 71.25% |
| INT2 | 87.5% |
| INT2 + 2% FP16 | 85.75% |
| INT2 + 5% FP16 | 83.125% |

The team plan asks for comparisons at 25%, 50%, and 75% memory targets. Clarify with the team whether these are **remaining cache budget** percentages or **memory reduction** percentages. Fixed bit widths do not exactly reach arbitrary targets once metadata is included. Report achieved memory ratios and use mixed precision if necessary for fair matched-budget comparisons.

## 5. Model integration and architecture

Use the shared cache interface if it exists. Otherwise propose a small adapter exposing the necessary operations (prefill/update, decode/update, sequence length, and memory statistics) and coordinate it with Member 3. Verify compatibility with the actual Transformers cache protocol, including any model-specific cache position/mask requirements.

A possible standalone directory layout, subject to the existing repository:

```text
kv_quantization/
  __init__.py
  quantization.py       # symmetric and asymmetric group quantization
  packing.py            # true INT4 / INT2 packing and unpacking
  int8_cache.py         # INT8 baseline
  kivi_cache.py         # grouped low-bit cache and residual handling
  saliency.py           # importance scoring and token selection
  mixed_precision.py    # protected FP16 and compressed cache storage
  memory.py             # payload and allocated-storage accounting
  tests/
    test_quantization.py
    test_packing.py
    test_cache.py
    test_mixed_precision.py
  README.md
```

Keep configuration explicit: bit width, group size, residual length, protected fraction, score window, dtype, device, and seed. Use `torch.inference_mode()` for inference. Avoid needless copies and CPU/GPU transfers.

A simple dequantize-then-attend reference is acceptable for an initial correct implementation, but distinguish it from a genuinely memory-efficient attention kernel. Do not persist reconstructed full-precision tensors as part of the compressed cache. If full-cache or per-layer temporary reconstruction prevents peak VRAM improvement, report that limitation; only then consider blockwise or fused dequantization/attention. Do not claim a speedup from smaller storage without measurements.

## 6. Evaluation protocol

Use the common recall harness owned by Member 3. Required tasks from the team plan are Needle-in-a-Haystack/passkey retrieval and key-value pair retrieval. Evaluate the same inputs and generation settings across methods.

- Context lengths: 8K, 16K, 32K tokens, within the agreed model's actual context limit and allowing room for the query and generated answer.
- Needle/fact depths: 10%, 25%, 50%, 75%, 90% of the document context, measured with the tokenizer rather than character counts.
- Use multiple seeded examples per length/depth combination; report sample counts. First verify that FP16 has strong recall on the selected task. Do not silently remove baseline failures or claim a 100% baseline without evidence.
- Hold model weights, tokenizer, prompts, answer extraction, generation budget, hardware, and evaluation protocol fixed. Prefer deterministic generation for exact-match tests.
- Start with short contexts and a small smoke-test suite, then run the full matrix on a suitable GPU. Do not assume my local machine can run 32K context with a 3B model.

Record the following metrics:

1. **Exact-match recall accuracy**, with breakdowns by context length and needle depth; report absolute percentage-point loss relative to FP16.
2. **Persistent KV cache memory**: packed payload, scales/offsets or zero points, protected FP16 entries, recent residual cache, position metadata, and padding. Count real storage, avoid double-counting shared tensor storage, and report bytes/MiB and percent reduction.
3. **Peak GPU memory** during prefill, compression, and decode. Use CUDA memory statistics when on CUDA, synchronize measurements, reset peak stats consistently, and distinguish total model/inference memory from KV-only storage. A theoretical byte estimate is not measured peak VRAM.
4. **Latency**: prefill and compression time, time to first generated token (TTFT), decode milliseconds/token and tokens/second. Include scoring and reconstruction overhead. Warm up and repeat measurements consistently.

Export structured CSV/JSON results with fields such as `model`, `method`, `bits`, `group_size`, `residual_length`, `protected_fraction`, `saliency_method`, `context_tokens`, `needle_depth`, `seed`, `exact_match`, `kv_bytes`, `peak_allocated_bytes`, `ttft_ms`, and `decode_ms_per_token`. Mark skipped or failed experiments with a reason. Provide a clear memory-savings-versus-recall plot or data suitable for Member 3's unified Pareto-frontier chart.

## 7. Testing and acceptance criteria

Write automated tests before expensive model experiments. At minimum, cover:

- Exact round-trip packing/unpacking for INT4 and INT2, including odd/incomplete lengths and all representable codes.
- Quantization of zeros, constant groups, mixed signs, outliers, non-contiguous inputs, and group-size edge cases; finite scale/reconstruction and appropriate reconstruction-error tolerance.
- Key and Value grouping on the correct axes for `[B, H_kv, T, D]` tensors.
- Cache updates through multiple decode steps, residual flushes, original sequence length/order, positions and mask compatibility, and no accidentally dropped or duplicated tokens.
- Mixed-precision reconstruction with protected vectors unchanged in FP16, disjoint protected/compressed/residual positions, and correct index mapping.
- Real packed byte counts (including all metadata) and no unintended full-precision persistent cache copies.
- Short real-model smoke tests comparing the FP16 path and compressed path, checking finite logits, valid generation, and reproducible results.
- An integration test for the shared harness and a documented command for running each baseline and the proposed algorithm.

Acceptance is a working, reproducible implementation with honest measured trade-offs. There is no guaranteed accuracy or latency improvement; negative results are useful if clearly reported and investigated.

## 8. Execution order and hackathon priorities

The team plan allocates hours 0–2 to shared setup, hours 2–6 to baseline benchmarking, hours 6–14 to custom modifications, and hours 14–18 to integration and presentation. Use these as priorities rather than guaranteed completion times.

1. Agree on interfaces/model and run a short FP16 inference smoke test.
2. Implement quantization math and bit packing with unit tests.
3. Integrate INT8 and measure a real baseline.
4. Integrate KIVI-style INT4 with correct grouping and residual handling; benchmark against FP16/INT8.
5. Implement saliency scoring and protected FP16 storage, initially with INT4 and a fixed prefill selection.
6. Run random-protection controls and matched-budget ablations. Add INT2 only when the core path is stable.
7. Produce measured tables, plots, limitations, and integration instructions. Expose the quantization component so Member 3 can combine it with Member 1's eviction method; do not promise multiplicative savings without measuring combined metadata and residuals.

## 9. What I expect from your first response

First inspect the repository if available. Then give me:

1. Your understanding of the problem and my assigned responsibilities.
2. A concise technical design, including tensor shapes, cache lifecycle, and quantization grouping.
3. The existing files/interfaces you will reuse or the minimal new files you propose.
4. Dependencies, hardware constraints, and any assumptions or unresolved integration decisions.
5. A milestone-based implementation plan and test strategy.

After that, begin with the smallest useful implementation (quantization primitives and packing tests, or an equivalent missing foundation in the existing repository). Explain the code and how to run it. Continue incrementally rather than generating a huge untested codebase at once.

## 10. Source and scope notes

The authoritative team assignment is **Hackathon Execution Plan.pdf**, especially page 2 (Member 2 responsibilities) and page 3 (shared evaluation and schedule). If available in the workspace, read it before implementing. The specific group sizes, scoring window, query-blind protocol, random-protection control, test cases, adapter suggestions, and storage-accounting details above are recommended engineering choices added to make the assignment executable; they are not additional official hackathon requirements. Adjust them based on evidence and shared team decisions, and document any changes.
