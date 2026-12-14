"""
The benchmark runner end to end on a tiny random-weight model with the real Qwen
tokenizer (skipped if that tokenizer is not in the local Hugging Face cache).

Random weights mean ``exact_match`` is meaningless here; these tests establish the
plumbing: document sizing, the query-blind flow, timing/field bookkeeping, that the
hand-written timed decode loop produces exactly the tokens ``model.generate`` does, and
that nothing is reported that was not measured.
"""

from __future__ import annotations

import json

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoTokenizer, DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from kv_quantization.benchmark import (  # noqa: E402
    fit_document, parse_method, run_matrix, run_one, summarise, write_outputs,
)
from kv_quantization.hf_adapter import QuantizedHFCache  # noqa: E402
from kv_quantization.hf_saliency import prefill_document  # noqa: E402

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAXPOS = 2048
NEW = 8


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{TOKENIZER_ID} tokenizer not in the local cache ({type(exc).__name__})")


@pytest.fixture(scope="module")
def model(tok):
    # hidden 128 / 4 heads -> head_dim 32: the cache requires group_size (32) <= head_dim
    cfg = Qwen2Config(vocab_size=151936, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=MAXPOS,
                      pad_token_id=0, eos_token_id=None)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


# --------------------------------------------------------------------------- #
# document sizing (tokenizer only)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target", [256, 640, 1000])
@pytest.mark.parametrize("depth", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_fit_document_makes_the_document_exactly_the_requested_length(tok, target, depth, seed) -> None:
    ex = fit_document(tok, target, depth, seed)
    assert ex.question_start == target
    assert ex.input_ids.shape[1] == target + (ex.total_tokens - target)
    # depth is measured in tokens of the filler: the needle starts at ~depth of the way in
    frac = (ex.needle_start - 19) / (target - 34)
    assert abs(frac - depth) < 0.03


def test_fit_document_rejects_targets_smaller_than_the_fixed_prompt(tok) -> None:
    with pytest.raises(ValueError, match="smaller than the fixed prompt overhead"):
        fit_document(tok, 20, 0.5, 0)


def test_a_128_multiple_document_has_no_residual_so_every_needle_is_compressed(tok, model) -> None:
    for depth in (0.1, 0.5, 0.9):
        row = run_one(model, tok, "tiny", parse_method("kivi2-p5-key_l2"), 256, depth, 0, NEW)
        assert row["needle_in_residual"] is False
    # a document that is NOT a multiple of R leaves a residual; a late needle can land inside it
    row = run_one(model, tok, "tiny", parse_method("kivi2-p5-key_l2"), 200, 0.95, 0, NEW)
    assert row["needle_in_residual"] is True


# --------------------------------------------------------------------------- #
# the timed decode loop is the same computation as model.generate
# --------------------------------------------------------------------------- #
def _reference_tokens(model, tok, spec, doc_tokens, depth, seed):
    """Same protocol via the library's own generate(): doc prefill, then question + greedy decode."""
    import dataclasses

    ex = fit_document(tok, doc_tokens, depth, seed)
    ids = ex.input_ids
    cfg = None if spec.config is None else dataclasses.replace(spec.config, seed=seed)
    cache = DynamicCache() if cfg is None else QuantizedHFCache(model.config, cfg)
    with torch.inference_mode():
        if cfg is None:
            model(input_ids=ids[:, : ex.question_start], cache=cache, use_cache=True, logits_to_keep=1)
        else:
            prefill_document(model, cache, ids[:, : ex.question_start])
        out = model.generate(input_ids=ids, cache=cache, max_new_tokens=NEW, min_new_tokens=NEW,
                             do_sample=False, pad_token_id=0)
    gen = out[0, ids.shape[1]:].tolist()
    eos = tok.eos_token_id
    return gen[: gen.index(eos)] if eos in gen else gen


@pytest.mark.parametrize("name", ["fp", "int8", "kivi4", "kivi2-p5-random", "kivi2-p5-sinkkey", "kivi2-p5-attention_sum"])
def test_timed_decode_loop_matches_model_generate_token_for_token(tok, model, name) -> None:
    spec = parse_method(name)
    row = run_one(model, tok, "tiny", spec, 256, 0.5, 3, NEW)
    assert row["status"] == "ok"
    assert row["generated_token_ids"] == _reference_tokens(model, tok, spec, 256, 0.5, 3), name


def test_runs_are_deterministic(tok, model) -> None:
    spec = parse_method("kivi2-p5-attention_sum")
    a = run_one(model, tok, "tiny", spec, 256, 0.5, 1, NEW)
    b = run_one(model, tok, "tiny", spec, 256, 0.5, 1, NEW)
    for k in ("generated_token_ids", "kv_bytes", "kv_bytes_after_prefill", "protected_per_layer", "exact_match"):
        assert a[k] == b[k], k


# --------------------------------------------------------------------------- #
# what a row reports
# --------------------------------------------------------------------------- #
def test_row_fields_types_and_honest_cpu_memory_reporting(tok, model) -> None:
    row = run_one(model, tok, "tiny", parse_method("kivi2-p5-attention_sum"), 256, 0.5, 0, NEW)
    from kv_quantization.benchmark import SPEC_FIELDS

    assert all(f in row for f in SPEC_FIELDS)
    assert row["status"] == "ok" and row["reason"] is None
    assert isinstance(row["exact_match"], bool) and row["protocol"] == "query_blind"
    assert row["bits"] == 2 and row["group_size"] == 32 and row["residual_length"] == 128
    assert row["protected_fraction"] == 0.05 and row["saliency_method"] == "attention_sum"
    # CPU: nothing about GPU memory may be reported as a number
    assert row["peak_allocated_bytes"] is None and "no CUDA" in row["memory_note"]
    assert "peak_prefill_bytes" not in row

    assert row["ttft_ms"] == pytest.approx(row["prefill_ms"] + row["question_ms"])
    assert row["prefill_ms"] > row["score_ms"] > 0, "scoring is a measured part of prefill"
    assert row["decode_ms_per_token"] > 0 and row["n_generated"] == len(row["generated_token_ids"])
    assert row["protected_per_layer"] == 32 and row["effective_protected_fraction"] == pytest.approx(0.125)
    json.dumps(row)                                   # must be JSON-serialisable as is


def test_score_time_is_zero_for_methods_without_the_hook(tok, model) -> None:
    for name in ("fp", "kivi4", "kivi2-p5-sinkkey", "kivi2-p5-random"):
        assert run_one(model, tok, "tiny", parse_method(name), 256, 0.5, 0, NEW)["score_ms"] == 0.0


def test_kv_bytes_order_and_reference_accounting(tok, model) -> None:
    rows = {n: run_one(model, tok, "tiny", parse_method(n), 256, 0.5, 0, NEW)
            for n in ("fp", "int8", "kivi4", "kivi2", "kivi2-p5-sinkkey")}
    kv = {n: r["kv_bytes"] for n, r in rows.items()}
    assert kv["fp"] > kv["int8"] > kv["kivi4"] > kv["kivi2"]
    assert kv["kivi2"] < kv["kivi2-p5-sinkkey"], "protecting FP16 tokens must cost measurable bytes"
    # the FP row's measured allocation must equal the closed-form reference exactly
    assert rows["fp"]["kv_bytes"] == rows["fp"]["fp_reference_bytes"]
    assert rows["fp"]["kv_reduction_percent"] == pytest.approx(0.0)
    for n in ("int8", "kivi4", "kivi2"):
        assert rows[n]["kv_reduction_percent"] == pytest.approx(100 * (1 - kv[n] / rows[n]["fp_reference_bytes"]))
    assert len({r["fp_reference_bytes"] for r in rows.values()}) == 1      # same sequences -> same reference


def test_query_blind_selection_is_independent_of_the_question(tok, model) -> None:
    """Different needle depths/seeds change the document; the SAME document with a different
    question must yield identical protected positions (the question arrives after compression)."""
    import dataclasses

    spec = parse_method("kivi2-p5-attention_sum")
    ex = fit_document(tok, 256, 0.5, 0)
    doc = ex.input_ids[:, : ex.question_start]
    sets = []
    for q in (tok("\nWhat colour is the sky?", return_tensors="pt", add_special_tokens=False).input_ids,
              tok("\nWhat is the pass key? The pass key is", return_tensors="pt", add_special_tokens=False).input_ids):
        cache = QuantizedHFCache(model.config, dataclasses.replace(spec.config, seed=0))
        with torch.inference_mode():
            prefill_document(model, cache, doc)
            model(input_ids=q, cache=cache, use_cache=True)
        sets.append([l.engine.protected_positions() for l in cache.layers])
    for a, b in zip(*sets):
        assert torch.equal(a, b)


# --------------------------------------------------------------------------- #
# the matrix with a real model
# --------------------------------------------------------------------------- #
def test_matrix_end_to_end_with_skip_outputs_and_summary(tok, model, tmp_path) -> None:
    methods = [parse_method(n) for n in ("fp", "int8", "kivi4", "kivi2-p5-sinkkey", "kivi2-p5-attention_sum")]
    log: list[str] = []
    rows = run_matrix(model, tok, "tiny", methods, [256, 2040], [0.5], range(2), tmp_path / "results.jsonl",
                      max_new_tokens=NEW, progress=log.append)

    ok = [r for r in rows if r["status"] == "ok"]
    skipped = [r for r in rows if r["status"] == "skipped"]
    assert len(ok) == 5 * 2 and len(skipped) == 5 * 2          # 2040 + question + answer > 2048
    assert all(r["context_tokens"] == 2040 and "max_position_embeddings" in r["reason"] for r in skipped)
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == len(rows)

    paths = write_outputs(rows, tmp_path / "out", env={"torch": torch.__version__})
    s = summarise(rows)
    assert s["by_method"]["fp"]["n_ok"] == 2 and s["by_method"]["fp"]["n_skipped"] == 2
    assert s["by_method"]["kivi4"]["memory_saved_percent"] > 50
    assert (tmp_path / "out" / "pareto.csv").exists() and paths["csv"].stat().st_size > 0
    assert any("[" in line for line in log)


# --------------------------------------------------------------------------- #
# eviction hybrids through the runner
# --------------------------------------------------------------------------- #
HYBRIDS = ["snaphedge-b30", "snapkv-b30-kivi4", "snaphedge-b30-kivi4", "snaphedge-b30-kivi4-p25-sinkkey",
           "snaphedge-b30-kivi4-p25-attention_sum"]


@pytest.mark.parametrize("name", HYBRIDS)
def test_hybrid_timed_decode_loop_matches_model_generate_token_for_token(tok, model, name) -> None:
    spec = parse_method(name)
    row = run_one(model, tok, "tiny", spec, 256, 0.5, 3, NEW)
    assert row["status"] == "ok"
    assert row["generated_token_ids"] == _reference_tokens(model, tok, spec, 256, 0.5, 3), name


def test_hybrid_rows_report_eviction_fields_and_a_post_hoc_needle_diagnostic(tok, model) -> None:
    row = run_one(model, tok, "tiny", parse_method("snaphedge-b30-kivi4"), 256, 0.5, 0, NEW)
    assert row["eviction"] == "snaphedge" and row["keep_budget"] == pytest.approx(0.30)
    assert row["needle_in_residual"] is False
    kept = row["kept_tokens_per_head"]
    assert 60 <= kept <= 100 and row["evicted_fraction"] == pytest.approx(1 - kept / 256)
    assert 0.0 <= row["needle_kept_fraction"] <= 1.0
    assert row["score_ms"] > 0, "the all-queries scoring is a measured part of prefill"
    json.dumps(row)


def test_eviction_saves_more_than_quantization_alone_and_fp16_survivors_sit_in_between(tok, model) -> None:
    rows = {n: run_one(model, tok, "tiny", parse_method(n), 256, 0.5, 0, NEW)
            for n in ("fp", "kivi4", "snaphedge-b30", "snaphedge-b30-kivi4")}
    red = {n: r["kv_reduction_percent"] for n, r in rows.items()}
    assert red["fp"] == pytest.approx(0.0)
    assert red["snaphedge-b30-kivi4"] > red["kivi4"] > 0
    assert red["snaphedge-b30-kivi4"] > red["snaphedge-b30"] > 0
    assert len({r["fp_reference_bytes"] for r in rows.values()}) == 1, "the reference is the FULL cache for every method"


def test_hybrid_matrix_end_to_end(tok, model, tmp_path) -> None:
    methods = [parse_method(n) for n in ("fp", "kivi4", "snapkv-b30-kivi4", "snaphedge-b30-kivi4-p25-sinkkey")]
    rows = run_matrix(model, tok, "tiny", methods, [256], [0.5], range(2), tmp_path / "r.jsonl",
                      max_new_tokens=NEW, progress=lambda s: None)
    assert [r["status"] for r in rows] == ["ok"] * 8
    s = summarise(rows)
    assert s["by_method"]["snapkv-b30-kivi4"]["evicted_fraction_mean"] > 0.5
    md = write_outputs(rows, tmp_path / "out")["summary_md"].read_text(encoding="utf-8")
    assert "Eviction diagnostics" in md


# --------------------------------------------------------------------------- #
# the query-aware protocol (question inside the compressed prompt)
# --------------------------------------------------------------------------- #
def _reference_tokens_aware(model, tok, spec, doc_tokens, depth, seed):
    """query_aware reference via generate(): prefill everything but the last prompt token, then generate."""
    import dataclasses

    ex = fit_document(tok, doc_tokens, depth, seed)
    ids = ex.input_ids
    cfg = None if spec.config is None else dataclasses.replace(spec.config, seed=seed)
    cache = DynamicCache() if cfg is None else QuantizedHFCache(model.config, cfg)
    with torch.inference_mode():
        if cfg is None:
            model(input_ids=ids[:, :-1], cache=cache, use_cache=True, logits_to_keep=1)
        else:
            prefill_document(model, cache, ids[:, :-1], includes_question=True)
        out = model.generate(input_ids=ids, cache=cache, max_new_tokens=NEW, min_new_tokens=NEW,
                             do_sample=False, pad_token_id=0)
    gen = out[0, ids.shape[1]:].tolist()
    return gen[: gen.index(tok.eos_token_id)] if tok.eos_token_id in gen else gen


@pytest.mark.parametrize("name", ["fp", "kivi4", "snapkv-b30-kivi4", "snaphedge-b30-kivi4-p25-sinkkey"])
def test_query_aware_decode_loop_matches_model_generate(tok, model, name) -> None:
    spec = parse_method(name)
    row = run_one(model, tok, "tiny", spec, 256, 0.5, 3, NEW, protocol="query_aware")
    assert row["protocol"] == "query_aware"
    assert row["generated_token_ids"] == _reference_tokens_aware(model, tok, spec, 256, 0.5, 3), name


def test_the_observation_window_sees_the_question_only_under_query_aware(tok, model) -> None:
    """Same prompt, same method: the compressed prompt differs by exactly the question tokens in the window."""
    spec = parse_method("snapkv-b30-kivi4")
    blind = run_one(model, tok, "tiny", spec, 256, 0.5, 0, NEW, protocol="query_blind")
    aware = run_one(model, tok, "tiny", spec, 256, 0.5, 0, NEW, protocol="query_aware")
    assert blind["protocol"] == "query_blind" and aware["protocol"] == "query_aware"
    # the aware prefill is longer by (question tokens - 1); both then answer the same question
    assert aware["total_tokens"] == blind["total_tokens"]
    assert aware["fp_reference_bytes"] == blind["fp_reference_bytes"]
    # The budget is a fraction of what is PREFILLED: the query-aware prefill also contains the question
    # (266 vs 256 tokens here), so each lands within one group (32) of its OWN 30% target.
    assert abs(blind["kept_tokens_per_head"] - round(0.30 * 256)) <= 32
    assert abs(aware["kept_tokens_per_head"] - round(0.30 * 266)) <= 32
    assert aware["generated_token_ids"] != blind["generated_token_ids"] or aware["needle_kept_fraction"] != blind["needle_kept_fraction"], \
        "if the window really sees the question, something about the compressed prompt must differ"


def test_joint_needle_survival_never_exceeds_the_per_token_average_and_is_reported(tok, model) -> None:
    """All-tokens-in-one-head can only be rarer than the average token surviving."""
    for name in ("snapkv-b30-kivi4", "snaphedge-b30-kivi4"):
        row = run_one(model, tok, "tiny", parse_method(name), 256, 0.5, 0, NEW)
        avg, full = row["needle_kept_fraction"], row["needle_fully_kept_fraction"]
        union = row["needle_kept_any_head_fraction"]
        assert 0.0 <= full <= avg <= union <= 1.0, (name, full, avg, union)
    # at a 100%-ish budget nothing is evicted, so every head keeps the whole needle
    row = run_one(model, tok, "tiny", parse_method("snaphedge-b95-kivi4"), 256, 0.5, 0, NEW)
    assert row["needle_fully_kept_fraction"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# our selectors as eviction policies, through the runner
# --------------------------------------------------------------------------- #
OURS_RUN = ["random-b30-kivi4", "randsink-b30-kivi4", "keynorm-b30", "sinkkey-b30-kivi4",
            "sinkkey-b30-kivi4-p25-random", "snaphedge-b30-kivi4-p25-random"]


@pytest.mark.parametrize("name", OURS_RUN)
def test_our_eviction_selectors_decode_loop_matches_model_generate(tok, model, name) -> None:
    spec = parse_method(name)
    row = run_one(model, tok, "tiny", spec, 256, 0.5, 3, NEW)
    assert row["status"] == "ok" and row["eviction"] == spec.config.eviction
    assert row["generated_token_ids"] == _reference_tokens(model, tok, spec, 256, 0.5, 3), name


def test_every_selector_costs_identical_bytes_at_the_same_budget_through_the_runner(tok, model) -> None:
    kinds = ["snapkv", "snaphedge", "random", "randsink", "keynorm", "sinkkey"]
    rows = {k: run_one(model, tok, "tiny", parse_method(f"{k}-b30-kivi4"), 256, 0.5, 0, NEW) for k in kinds}
    assert len({r["kept_tokens_per_head"] for r in rows.values()}) == 1
    assert len({r["kv_bytes"] for r in rows.values()}) == 1, {k: r["kv_bytes"] for k, r in rows.items()}
    assert len({r["fp_reference_bytes"] for r in rows.values()}) == 1
    # and the protected-tier variants, with each score at the same fraction
    prot = {m: run_one(model, tok, "tiny", parse_method(m), 256, 0.5, 0, NEW)
            for m in ("snaphedge-b30-kivi4-p25-attention_sum", "snaphedge-b30-kivi4-p25-sinkkey",
                      "snaphedge-b30-kivi4-p25-random")}
    assert len({r["kv_bytes"] for r in prot.values()}) == 1, {m: r["kv_bytes"] for m, r in prot.items()}


def test_hook_free_selectors_report_no_scoring_cost_and_still_record_needle_survival(tok, model) -> None:
    for name in ("random-b30-kivi4", "sinkkey-b30-kivi4"):
        row = run_one(model, tok, "tiny", parse_method(name), 256, 0.5, 0, NEW)
        assert row["score_ms"] == 0.0, "no attention pass runs for these policies"
        assert 0.0 <= row["needle_fully_kept_fraction"] <= row["needle_kept_fraction"] <= row["needle_kept_any_head_fraction"] <= 1.0
    assert run_one(model, tok, "tiny", parse_method("snaphedge-b30-kivi4"), 256, 0.5, 0, NEW)["score_ms"] > 0
