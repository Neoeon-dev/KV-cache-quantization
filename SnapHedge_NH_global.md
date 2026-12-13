# SnapHedge-NH-global: what to keep in the KV cache

**File:** `snaphedge_nh_global.py`. It's a selection method only, with **no quantization (no KIVI)**: kept tokens stay in their normal precision.

## 1. The problem it solves
A long prompt (a document, or a chat history) makes a huge KV cache. After the model has read the prompt, we want to **keep only a small part of the cache** (e.g. 10% of the tokens) and delete the rest, while still answering questions correctly, **including questions that come later**.

The standard method, **SnapKV**, keeps the tokens that the question at the end of the prompt pays attention to. That works well when the question is already known. It fails when a **follow-up question** asks about something the first question never pointed to: those tokens are already deleted.

SnapHedge-NH-global keeps most of the budget for the current question, but **saves part of it as insurance** for later questions.

## 2. How it works (per layer, per KV head, once after reading the prompt)
Let `T` = prompt length, `B` = budget in tokens (e.g. 10% of `T`, at least 40), `window` = 32.

1. **Always keep the last 32 tokens** (the question window).
2. Split the remaining `B - 32` slots into three parts (defaults):

| Part | Share | Picks tokens with the highest... | Why |
|---|---|---|---|
| **Question** | 75% | attention from the last 32 prompt tokens, max-pooled over 7 neighbours | what the current question needs (same as SnapKV) |
| **Novelty** | 12.5% | `1 - cosine(key, average key of the whole prompt)`, max-pooled over 7 neighbours (RoPE removed from keys first) | unusual tokens: names, numbers, rare facts that a later question may ask about |
| **History** | 12.5% | attention received from the **whole** prompt minus the question's share, plus half of each adjacent token's score | tokens the text itself kept referring back to (neighbour-H2O) |

3. The parts are filled **in that order**, and each part only picks tokens not already picked.
4. Delete every other token. Kept tokens keep their original positions.

**Example at 16K tokens, 10% budget:** B = 1,638, minus the 32 window tokens = 1,606 slots, split as **1,204 question + 201 novelty + 201 history**.

**Formulas** (for token `i`, one KV head):
- question score: `Q_i = maxpool_7( sum of attention from the last 32 queries to token i )`
- novelty score: `N_i = maxpool_7( 1 - cos(k_i, mean_j k_j) )`, where the `k` are normalized keys without RoPE
- history score: `H_i = max(0, S_i - Q_raw_i)` (`S_i` = attention from all prompt queries), then `R_i = H_i + 0.5 (H_{i-1} + H_{i+1})`

## 3. What it needs as input
- **The keys** of the prompt for each layer: `[KV heads, T, head_dim]`.
- **Two attention sums per token** (summed over the query heads that share a KV head):
  - `window_scores`: attention from the last 32 prompt tokens. SnapKV needs this too.
  - `total_scores`: attention from **all** prompt tokens, added up while reading (like H2O).
- **RoPE cos/sin** for the token positions, if your keys are stored with RoPE (recommended).

**Important:** fast attention kernels (FlashAttention, PyTorch SDPA) **don't return attention weights**. To get `total_scores` you must compute attention "by hand" (eager mode, or your own matmul + softmax) while reading the prompt. That's why this method reads prompts about **2× slower** than SnapKV. The memory saving afterwards is the same.

## 4. How to use it
**Standalone (any PyTorch code), for each layer after reading the prompt:**
```python
from snaphedge_nh_global import snaphedge_nh_global_keep
keep = snaphedge_nh_global_keep(keys, window_scores, total_scores, budget=0.1,
                                positions=pos, cos=cos, sin=sin)       # [H, B] indices
keys, values = keys.gather(1, keep[..., None].expand(-1, -1, D)), values.gather(1, keep[..., None].expand(-1, -1, D))
```

**With our kvbench kit:** import the file once after `kvbench`, then use the method string:
```
"snaphedge_nh_global:budget=0.1"                  # no quantization
"snaphedge_nh_global:budget=0.1+kivi:bits=4"      # optional 4-bit storage on top
```
This is the same method as `snaphedge_nh:budget=0.1,share=0.75,history_share=0.5,lam=0.5,anchor=global`.

**Options:** `share=0.75` (question part), `history_share=0.5` (history's share of the rest), `lam=0.5` (neighbour bonus), `window=32`, `kernel=7`.

## 5. Memory
- **Stored cache:** about **budget × full cache**. At 10% budget, about 10% of the full cache (no quantization). With KIVI 4-bit on top, it was about 3.4% in our runs.
- **Peak memory while reading:** the same as the full cache, because the whole prompt is read before deleting.

## 6. Results we measured
All on **Qwen2.5-1.5B-Instruct, T4**, and all **with KIVI 4-bit on top** (not yet tested without it):

| Test (10% budget) | SnapHedge-NH-global | SnapKV |
|---|---|---|
| Follow-up question about a planted fact (60 chats, 16K + 32K) | **60 / 60** | 43 / 60 |
| Needle tests (RULER-style, 16K + 32K) | **95.6%** of full | 95.0% |
| LongBench, question known (120 questions) | 92.5% of full | 95.6% |
| LongBench, question asked after compression (200 docs) | tie | tie |
| LoCoMo chat memory (500 questions, asked after compression) | **49.8%** of full | 44.1% |
| LoCoMo, facts from the first third of the chat | **0.130 F1** (best of all methods) | 0.094 |

**Honest notes:**
- On LoCoMo, **H2O (54.9%) and StreamingLLM (53.6%) scored higher overall**, because recency and attention history matter more in chats. NH-global keeps **early** facts best.
- When the question comes after compression, every method at 10% loses about 35–50% of full quality. This method only partly helps.
- Without KIVI, accuracy should be the same or slightly better (no rounding), but memory is about 3× higher at the same budget.
