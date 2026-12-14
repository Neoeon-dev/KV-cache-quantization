"""
The shard runner, the merge and the CLIs, end to end on a tiny random Qwen2 + the REAL Qwen tokenizer + synthetic data.

No downloads and no GPU.  What these establish is the *plumbing* the team's results depend on: the right cases run
with the right methods, every row has the documented schema, interrupted runs resume without redoing or mixing
anything, bad shards are refused by the merge, and the aggregates equal hand computation.  They say nothing about
model quality -- the model is random.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
import transformers  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from kv_quantization.suites import SHARDS, all_cases, manifest_cases  # noqa: E402
from kv_quantization.suites import _kvbench_longbench as kb  # noqa: E402
from kv_quantization.suites import cli, runner  # noqa: E402
from kv_quantization.suites import locomo as lc  # noqa: E402
from kv_quantization.suites.merge import MergeError, merge  # noqa: E402
from kv_quantization.suites.methods import METHOD_SETS, QUICK_METHODS, TEAM_METHODS, resolve_method  # noqa: E402

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{TOKENIZER_ID} tokenizer not in the local cache ({type(exc).__name__})")


@pytest.fixture(scope="module")
def model(tok):
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True, pad_token_id=0, eos_token_id=None)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture
def fake_longbench(monkeypatch):
    def records(task):
        return [{"context": f"CTX-{task}-{i} " + "filler words " * (40 + 5 * i), "input": f"question {i}?",
                 "answers": [f"answer {i}"] if task != "passage_retrieval_en" else [f"Paragraph {i % 30 + 1}"],
                 "all_classes": None} for i in range(25)]

    monkeypatch.setattr(kb, "load_task", records)
    monkeypatch.setattr(kb, "_configs", lambda: (kb._FALLBACK_PROMPT, kb._FALLBACK_MAXLEN))


def _locomo_file(tmp_path: Path, conv_ids=("conv-30", "conv-42"), n_qa=4):
    convs = []
    for sid in conv_ids:
        sessions = {}
        for n in (1, 2):
            sessions[f"session_{n}"] = [{"speaker": "Ann", "text": f"{sid} hello {n} " + "lorem ipsum " * 30},
                                        {"speaker": "Bob", "text": f"{sid} reply {n}"}]
            sessions[f"session_{n}_date_time"] = f"{n} May 2023"
        convs.append({"sample_id": sid, "conversation": {"speaker_a": "Ann", "speaker_b": "Bob", **sessions},
                      "qa": [{"question": f"Q{i}?", "answer": f"ans {i}", "category": i % 5 + 1} for i in range(n_qa)]})
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps(convs), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _run(suite, shard, model, tok, out, **kw):
    kw.setdefault("progress", lambda *_: None)
    kw.setdefault("cache_revision", "testrev")
    return runner.run_shard(suite, shard, model=model, tokenizer=tok, model_name="tiny-random", model_commit=None,
                            out_dir=out, **kw)


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# method sets
# --------------------------------------------------------------------------- #
def test_method_sets_contain_the_teams_ten_and_every_label_resolves() -> None:
    assert len(TEAM_METHODS) == 10 and TEAM_METHODS[0] == "fp" and len(set(TEAM_METHODS)) == 10
    assert METHOD_SETS["team10"] == TEAM_METHODS and len(set(METHOD_SETS["merged"])) == len(METHOD_SETS["merged"])
    assert QUICK_METHODS[0] == "fp"
    for label in METHOD_SETS["merged"]:
        assert resolve_method(label).label == label
    with pytest.raises(Exception):  # noqa: B017 - any parse error is fine, silence would not be
        resolve_method("not-a-method")


# --------------------------------------------------------------------------- #
# LongBench shard
# --------------------------------------------------------------------------- #
def test_longbench_shard_runs_all_ten_methods_with_the_documented_schema(model, tok, fake_longbench, tmp_path) -> None:
    path = _run("longbench", 1, model, tok, tmp_path, case_limit=1)
    rows = _rows(path)
    assert [r["method"] for r in rows] == TEAM_METHODS and {r["case"] for r in rows} == {manifest_cases("longbench", 1)[0]}
    for r in rows:
        assert {"case", "method", "shard", "recipe", "prediction", "score", "runtime", "seconds", "group", "kv_bytes",
                "prefill_mode", "prompt_tokens"} <= set(r)
        assert r["shard"] == 1 and 0 <= r["score"] <= 1 and r["kv_bytes"] > 0 and r["group"] == "qasper"
        assert r["recipe"] == rows[0]["recipe"] and r["recipe"]["cache_revision"] == "testrev"
        assert r["runtime"]["gpu"] == "cpu" and r["prompt_tokens"] > 50
    by = {r["method"]: r for r in rows}
    assert by["fp"]["kv_bytes"] == max(r["kv_bytes"] for r in rows), "the FP cache is the largest"
    assert by["kivi2"]["kv_bytes"] < by["int8"]["kv_bytes"] < by["fp"]["kv_bytes"], "2-bit < 8-bit < FP16-sized storage"
    # the prompt is only a few hundred tokens, so the 32-token window and group alignment dominate the 10% budget
    assert by["snapkv-b10-kivi4"]["kv_bytes"] < by["kivi4"]["kv_bytes"], "eviction stores fewer bytes than keeping every token"
    modes = {m: by[m]["prefill_mode"] for m in by}
    assert modes["fp"] == "chunk512" and modes["kivi2-postprefill"] == "dense_chunk512_then_compress"
    assert modes["snaphedge-b10-kivi4"] == "single_pass_eviction_blocked_sdpa"
    assert by["fp"]["recipe"]["methods"] == TEAM_METHODS and by["fp"]["recipe"]["dtype"] == "float32"


def test_fp_prediction_equals_the_models_own_greedy_generation(model, tok, fake_longbench, tmp_path) -> None:
    """The 'fp' row must be what the unmodified model says: the benchmark's reference is not a different system."""
    path = _run("longbench", 2, model, tok, tmp_path, case_limit=1, methods=["fp"])
    row = _rows(path)[0]
    from kv_quantization.suites import longbench as lb
    case = lb.build_cases(tok, [row["case"]])[row["case"]]
    ids = torch.tensor([case["ids"]])
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=case["max_new"], do_sample=False, pad_token_id=0)
    assert row["prediction"] == tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def test_rerun_resumes_without_repeating_or_rewriting_finished_evaluations(model, tok, fake_longbench, tmp_path) -> None:
    methods = QUICK_METHODS
    path = _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=methods)
    first = path.read_text(encoding="utf-8")
    again = _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=methods)
    assert again.read_text(encoding="utf-8") == first, "nothing re-run, nothing rewritten"

    path = _run("longbench", 1, model, tok, tmp_path, case_limit=2, methods=methods)         # a larger slice extends the file
    rows = _rows(path)
    assert len(rows) == 2 * len(methods) and path.read_text(encoding="utf-8").startswith(first)
    assert len({(r["case"], r["method"]) for r in rows}) == len(rows), "no duplicates"


def test_killed_mid_write_the_half_line_is_cut_and_only_that_evaluation_is_redone(model, tok, fake_longbench, tmp_path) -> None:
    path = _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=QUICK_METHODS)
    good = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(good[:-1]) + good[-1][: len(good[-1]) // 2], encoding="utf-8")       # simulate a crash mid-line
    _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=QUICK_METHODS)
    rows = _rows(path)
    assert [r["method"] for r in rows] == QUICK_METHODS, "the damaged evaluation was redone, the others kept"
    assert path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1] == good[:-1]


def test_corruption_that_is_not_a_truncated_tail_is_not_silently_repaired(tmp_path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"case":"a","method":"b"}\nGARBAGE\n{"case":"c","method":"d"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        runner.read_rows(p)


def test_results_from_a_different_configuration_are_refused_not_mixed(model, tok, fake_longbench, tmp_path) -> None:
    _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=QUICK_METHODS)
    with pytest.raises(RuntimeError, match=r"different configuration \(differs in: \['cache_revision'\]\)"):
        _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=QUICK_METHODS, cache_revision="other-commit")
    with pytest.raises(RuntimeError, match="methods"):
        _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=["fp", "int8"])
    with pytest.raises(RuntimeError, match="differs in"):
        _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=QUICK_METHODS, chunk=256)


def test_failures_are_logged_and_retried_and_fail_fast_raises(model, tok, fake_longbench, tmp_path, monkeypatch) -> None:
    real = runner.build_cache
    state = {"explode": True}

    def flaky(model_, prefix, method, *a, **k):
        if method == "int8" and state["explode"]:
            raise RuntimeError("synthetic failure")
        return real(model_, prefix, method, *a, **k)

    monkeypatch.setattr(runner, "build_cache", flaky)
    path = _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=["fp", "int8", "kivi4"])
    assert [r["method"] for r in _rows(path)] == ["fp", "kivi4"], "the other methods still ran"
    err = _rows(runner.errors_path(tmp_path, "longbench", 1))
    assert len(err) == 1 and err[0]["method"] == "int8" and "synthetic failure" in err[0]["error"]

    state["explode"] = False                                                   # the next run retries exactly the missing one
    _run("longbench", 1, model, tok, tmp_path, case_limit=1, methods=["fp", "int8", "kivi4"])
    assert sorted(r["method"] for r in _rows(path)) == ["fp", "int8", "kivi4"]

    state["explode"] = True
    with pytest.raises(RuntimeError, match="synthetic failure"):
        _run("longbench", 1, model, tok, tmp_path / "ff", case_limit=1, methods=["int8"], fail_fast=True)


def test_case_limit_must_be_positive(model, tok, tmp_path) -> None:
    with pytest.raises(ValueError, match="case_limit"):
        _run("longbench", 1, model, tok, tmp_path, case_limit=0)


# --------------------------------------------------------------------------- #
# LoCoMo shard
# --------------------------------------------------------------------------- #
def test_locomo_shard_builds_one_cache_per_conversation_and_method_and_answers_every_question(model, tok, tmp_path, monkeypatch) -> None:
    data, sha = _locomo_file(tmp_path)
    ids = [f"conv-30:{i}" for i in range(4)] + [f"conv-42:{i}" for i in range(2)]
    monkeypatch.setattr(runner, "manifest_cases", lambda suite, shard: ids)
    builds: list[tuple[str, int]] = []
    real = runner.build_cache

    def counting(model_, prefix, method, seed, **k):
        builds.append((method, prefix.shape[1]))
        return real(model_, prefix, method, seed, **k)

    monkeypatch.setattr(runner, "build_cache", counting)
    path = _run("locomo", 1, model, tok, tmp_path / "out", methods=["fp", "int8", "snapkv-b10-kivi4"], locomo_data=data,
                locomo_sha256=sha, history_cap=400)
    rows = _rows(path)
    assert len(rows) == len(ids) * 3 and {(r["case"], r["method"]) for r in rows} == {(c, m) for c in ids for m in ("fp", "int8", "snapkv-b10-kivi4")}
    assert len(builds) == 2 * 3, "history prefilled once per (conversation, method), not once per question"
    for r in rows:
        assert r["group"] in (1, 2, 3, 4, 5) and r["context_tokens"] >= r["retained_context_tokens"] > 0
        assert r["history_prefill_seconds"] >= 0 and 0 <= r["score"] <= 1
    first = {r["case"]: r for r in rows if r["method"] == "fp"}
    assert first["conv-30:0"]["kv_bytes"] == first["conv-30:3"]["kv_bytes"], "questions share their conversation's stored cache"
    assert rows[0]["recipe"]["dataset"] == lc.DATA_SHA256 and rows[0]["recipe"]["protocol"] == lc.PROTOCOL + " [history_cap=400]"


def test_locomo_questions_do_not_contaminate_each_other(model, tok, tmp_path, monkeypatch) -> None:
    """Answer of question k must not depend on which questions were asked before it (each runs on its own deep copy)."""
    data, sha = _locomo_file(tmp_path)
    all4 = [f"conv-30:{i}" for i in range(4)]
    monkeypatch.setattr(runner, "manifest_cases", lambda suite, shard: all4)
    full = {r["case"]: r["prediction"] for r in _rows(_run("locomo", 1, model, tok, tmp_path / "a", methods=["kivi4"],
                                                              locomo_data=data, locomo_sha256=sha, history_cap=400))}
    monkeypatch.setattr(runner, "manifest_cases", lambda suite, shard: [all4[3]])
    alone = {r["case"]: r["prediction"] for r in _rows(_run("locomo", 1, model, tok, tmp_path / "b", methods=["kivi4"],
                                                               locomo_data=data, locomo_sha256=sha, history_cap=400))}
    assert alone["conv-30:3"] == full["conv-30:3"]

    # a random model's answers can coincide whatever the context, so also check the mechanism directly:
    # every question must start from a cache that holds exactly the history, never earlier questions or answers
    monkeypatch.setattr(runner, "manifest_cases", lambda suite, shard: all4)
    seen: list[int] = []
    real = runner.greedy

    def spy(model_, tok_, cache, pending, max_new):
        seen.append(cache.get_seq_length())
        return real(model_, tok_, cache, pending, max_new)

    monkeypatch.setattr(runner, "greedy", spy)
    _run("locomo", 1, model, tok, tmp_path / "c", methods=["fp"], locomo_data=data, locomo_sha256=sha, history_cap=400)
    assert len(seen) == 4 and len(set(seen)) == 1, seen


def test_locomo_resume_only_answers_the_missing_questions(model, tok, tmp_path, monkeypatch) -> None:
    data, sha = _locomo_file(tmp_path)
    ids = [f"conv-30:{i}" for i in range(3)]
    monkeypatch.setattr(runner, "manifest_cases", lambda suite, shard: ids)
    out = tmp_path / "o"
    path = _run("locomo", 1, model, tok, out, methods=["fp"], locomo_data=data, locomo_sha256=sha, history_cap=400)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:2]), encoding="utf-8")                                  # lose the last question
    calls = {"n": 0}
    real = runner.greedy

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(runner, "greedy", counting)
    _run("locomo", 1, model, tok, out, methods=["fp"], locomo_data=data, locomo_sha256=sha, history_cap=400)
    after = path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert calls["n"] == 1 and after[:2] == lines[:2], "finished answers are untouched; exactly one question was re-asked"
    assert [json.loads(x)["case"] for x in after] == ids and json.loads(after[2])["case"] == json.loads(lines[2])["case"]


def test_locomo_refuses_data_with_the_wrong_checksum(model, tok, tmp_path) -> None:
    data, _ = _locomo_file(tmp_path)
    with pytest.raises(RuntimeError, match="checksum failed"):
        _run("locomo", 1, model, tok, tmp_path / "o", case_limit=1, methods=["fp"], locomo_data=data)   # default pins the real file's hash


# --------------------------------------------------------------------------- #
# merge
# --------------------------------------------------------------------------- #
def _recipe(methods=("fp", "a"), **over):
    r = dict(suite="longbench", model="m", model_commit=None, cache_revision="rev", transformers="5.27.0", dtype="float16",
             methods=list(methods), protocol="p", dataset="d", runner_version=1, chunk=512, attention_query_chunk=256)
    r.update(over)
    return r


def _fake_shards(tmp_path: Path, suite="longbench", *, scores=None, methods=("fp", "a"), recipe=None, bytes_=None):
    """Write a COMPLETE, synthetic set of shard files.  scores(case, method) -> float."""
    scores = scores or (lambda case, method: 1.0 if method == "fp" else 0.5)
    bytes_ = bytes_ or (lambda case, method: 1000 if method == "fp" else 250)
    tmp_path.mkdir(parents=True, exist_ok=True)
    recipe = recipe or _recipe(methods, suite=suite)
    for shard, ids in all_cases(suite).items():
        with (tmp_path / f"{suite}_shard_{shard}.jsonl").open("w", encoding="utf-8") as f:
            for case in ids:
                for m in methods:
                    group = case.split(":")[0] if suite == "longbench" else 1
                    f.write(json.dumps(dict(case=case, method=m, shard=shard, recipe=recipe, prediction="x", score=scores(case, m),
                                            runtime={}, seconds=1.0, group=group, kv_bytes=bytes_(case, m))) + "\n")
    return tmp_path


def test_merge_of_complete_shards_matches_hand_computation(tmp_path) -> None:
    def score(case, method):                       # 'a' gets 1.0 on even case index, 0.0 on odd; FP always 1.0
        return 1.0 if method == "fp" or int(case.split(":")[1]) % 2 == 0 else 0.0

    d = _fake_shards(tmp_path / "in", scores=score)
    res = merge([d], tmp_path / "out")["longbench"]
    # indexes per task: 0..19 -> half even
    assert res["cases_complete"] == res["cases_in_suite"] == 120 and not res["partial"]
    assert res["overall"]["fp"] == dict(cases=120, score_pct=100.0, se_pct=0.0, mean_stored_kv_pct=100.0, pct_of_fp_score=100.0)
    a = res["overall"]["a"]
    assert (a["cases"], a["score_pct"], a["mean_stored_kv_pct"], a["pct_of_fp_score"]) == (120, 50.0, 25.0, 50.0)
    assert a["se_pct"] == pytest.approx(100 * (0.25 * 120 / 119) ** 0.5 / 120 ** 0.5, abs=0.01)
    p = res["paired"]["a"]
    assert (p["mean_diff_pct"], p["better_than_fp"], p["worse_than_fp"], p["same_as_fp"]) == (-50.0, 0, 60, 60)
    assert p["ci95_low"] < -50.0 < p["ci95_high"]
    by = {k: v for k, v in res["by_group"].items()}
    assert by[("qasper", "a")]["score_pct"] == 50.0 and by[("qasper", "a")]["cases"] == 20
    out = tmp_path / "out"
    assert {f.name for f in (out / "longbench").iterdir()} == {"overall.csv", "by_group.csv", "paired_vs_fp.csv", "predictions.jsonl", "configuration.json"}
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| a | 120 | 50.0 |" in summary and "PARTIAL" not in summary
    assert len((out / "longbench" / "predictions.jsonl").read_text().splitlines()) == 240


def test_merge_bootstrap_is_deterministic_and_can_be_skipped(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in", scores=lambda c, m: 1.0 if m == "fp" else float(int(c.split(":")[1]) % 3 == 0))
    one = merge([d], tmp_path / "o1", seed=7)["longbench"]["paired"]
    two = merge([d], tmp_path / "o2", seed=7)["longbench"]["paired"]
    assert one == two
    skipped = merge([d], tmp_path / "o3", bootstrap=0)["longbench"]["paired"]["a"]
    assert skipped["ci95_low"] != skipped["ci95_low"] and skipped["mean_diff_pct"] == one["a"]["mean_diff_pct"]   # NaN, same mean


def test_merge_rejects_missing_files_and_missing_evaluations(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in")
    (d / "longbench_shard_3.jsonl").unlink()
    with pytest.raises(MergeError, match="missing files: longbench_shard_3.jsonl"):
        merge([d], tmp_path / "o")
    d = _fake_shards(tmp_path / "in2")
    p = d / "longbench_shard_2.jsonl"
    p.write_text("".join(p.read_text().splitlines(keepends=True)[:-1]), encoding="utf-8")
    with pytest.raises(MergeError, match=r"longbench_shard_2.jsonl: 1 evaluations missing"):
        merge([d], tmp_path / "o")


def test_merge_rejects_duplicates_foreign_cases_and_cross_shard_rows(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in")
    p = d / "longbench_shard_1.jsonl"
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines) + lines[0], encoding="utf-8")
    with pytest.raises(MergeError, match="unexpected or duplicate"):
        merge([d], tmp_path / "o")

    d = _fake_shards(tmp_path / "in2")                                           # shard 2's file holding a shard-1 case
    other = (d / "longbench_shard_1.jsonl").read_text().splitlines(keepends=True)[0]
    p = d / "longbench_shard_2.jsonl"
    p.write_text(p.read_text() + other, encoding="utf-8")
    with pytest.raises(MergeError, match="unexpected or duplicate"):
        merge([d], tmp_path / "o")


def test_merge_rejects_shards_from_different_configurations(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in")
    p = d / "longbench_shard_4.jsonl"
    p.write_text(p.read_text().replace('"cache_revision": "rev"', '"cache_revision": "OTHER"'), encoding="utf-8")
    with pytest.raises(MergeError, match=r"incompatible benchmark configuration \(differs in: \['cache_revision'\]\)"):
        merge([d], tmp_path / "o")


@pytest.mark.parametrize("bad", [2.0, -0.1, float("nan"), "0.5", None])
def test_merge_rejects_invalid_scores(tmp_path, bad) -> None:
    d = _fake_shards(tmp_path / "in")
    p = d / "longbench_shard_1.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    rows[5]["score"] = bad
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(MergeError, match="invalid metrics"):
        merge([d], tmp_path / "o")


def test_merge_rejects_nonpositive_cache_bytes_and_broken_json(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in", bytes_=lambda c, m: 0 if m == "a" else 10)
    with pytest.raises(MergeError, match="invalid metrics"):
        merge([d], tmp_path / "o")
    d = _fake_shards(tmp_path / "in2")
    p = d / "longbench_shard_5.jsonl"
    p.write_text("{not json\n" + p.read_text(), encoding="utf-8")
    with pytest.raises(MergeError, match="line 1 is not valid JSON"):
        merge([d], tmp_path / "o")


def test_merge_with_no_inputs_or_without_the_fp_reference_fails_clearly(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(MergeError, match="no <suite>_shard_<n>.jsonl files found"):
        merge([tmp_path / "empty"], tmp_path / "o")
    d = _fake_shards(tmp_path / "in", methods=("a", "b"))
    with pytest.raises(MergeError, match="'fp' reference"):
        merge([d], tmp_path / "o")


def test_partial_merge_is_labelled_and_only_aggregates_cases_with_every_method(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in")
    for s in (3, 4, 5):
        (d / f"longbench_shard_{s}.jsonl").unlink()
    p = d / "longbench_shard_2.jsonl"                                              # shard 2 loses 'a' on its last case
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:-1]), encoding="utf-8")
    res = merge([d], tmp_path / "o", allow_partial=True)["longbench"]
    assert res["partial"] and res["shards"] == [1, 2]
    assert res["cases_complete"] == 47 and res["cases_seen"] == 48 and res["cases_in_suite"] == 120
    assert res["overall"]["fp"]["cases"] == res["overall"]["a"]["cases"] == 47, "FP-only case dropped so comparisons stay paired"
    assert "PARTIAL" in (tmp_path / "o" / "summary.md").read_text() and "47 of 120" in (tmp_path / "o" / "summary.md").read_text()


def test_both_suites_merge_together_and_locomo_groups_are_categories(tmp_path) -> None:
    d = tmp_path / "in"
    _fake_shards(d, "longbench")
    _fake_shards(d, "locomo")
    res = merge([d], tmp_path / "o")
    assert set(res) == {"longbench", "locomo"} and res["locomo"]["cases_complete"] == 1986
    assert {g for g, _ in res["locomo"]["by_group"]} == {1}


def test_merge_accepts_individual_files_and_rejects_the_same_shard_from_two_places(tmp_path) -> None:
    d = _fake_shards(tmp_path / "in")
    files = sorted(d.glob("*.jsonl"))
    merge(files, tmp_path / "o")
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    (copy_dir / "longbench_shard_1.jsonl").write_bytes(files[0].read_bytes())
    with pytest.raises(MergeError, match="appears twice"):
        merge([d, copy_dir], tmp_path / "o2")


def test_runner_output_merges_with_the_real_manifests_in_partial_mode(model, tok, fake_longbench, tmp_path) -> None:
    """Round trip: what run_shard writes is exactly what merge reads (a smoke slice of two shards)."""
    for shard in (1, 2):
        _run("longbench", shard, model, tok, tmp_path / "r", case_limit=2, methods=QUICK_METHODS)
    res = merge([tmp_path / "r"], tmp_path / "m", allow_partial=True, bootstrap=50)["longbench"]
    assert res["cases_complete"] == 4 and res["partial"] and list(res["overall"]) == QUICK_METHODS
    assert res["overall"]["fp"]["mean_stored_kv_pct"] == 100.0
    assert all(res["overall"][m]["mean_stored_kv_pct"] < 100 for m in QUICK_METHODS if m != "fp")
    with pytest.raises(MergeError):                                               # strict mode refuses the smoke slice
        merge([tmp_path / "r"], tmp_path / "m2")


# --------------------------------------------------------------------------- #
# command lines
# --------------------------------------------------------------------------- #
def test_run_shard_dry_run_prints_the_plan_and_touches_nothing(tmp_path, capsys) -> None:
    code = cli.run_main(["--suite", "locomo", "--shard", "3", "--dry-run", "--out", str(tmp_path / "o"), "--method-set", "merged", "--case-limit", "5"])
    out = capsys.readouterr().out
    assert code == 0 and "cases: 5 of 429" in out and f"methods: {len(METHOD_SETS['merged'])}" in out
    assert "single_pass_eviction_blocked_sdpa" in out and not (tmp_path / "o").exists()


def test_cli_rejects_bad_arguments_before_doing_any_work(capsys) -> None:
    for argv in (["--suite", "needles", "--shard", "1"], ["--suite", "locomo", "--shard", "6"], ["--suite", "locomo"]):
        with pytest.raises(SystemExit) as e:
            cli.run_main(argv)
        assert e.value.code == 2
    with pytest.raises(Exception):  # noqa: B017
        cli.run_main(["--suite", "locomo", "--shard", "1", "--methods", "bogus", "--dry-run"])


def test_merge_cli_exit_codes_and_output(tmp_path, capsys) -> None:
    d = _fake_shards(tmp_path / "in")
    assert cli.merge_main(["--inputs", str(d), "--out", str(tmp_path / "o"), "--bootstrap", "20"]) == 0
    assert "| a | 120 |" in capsys.readouterr().out
    (d / "longbench_shard_1.jsonl").unlink()
    assert cli.merge_main(["--inputs", str(d), "--out", str(tmp_path / "o2")]) == 2
    assert "MERGE FAILED" in capsys.readouterr().err
    assert cli.merge_main(["--inputs", str(d), "--out", str(tmp_path / "o3"), "--allow-partial", "--bootstrap", "0"]) == 0


def test_script_wrappers_import_and_expose_help() -> None:
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    for script in ("run_shard.py", "merge_shards.py"):
        r = subprocess.run([sys.executable, str(root / "scripts" / script), "--help"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "usage:" in r.stdout, r.stderr[-500:]


def test_git_revision_marks_dirty_trees_and_survives_non_repos(tmp_path) -> None:
    assert runner.git_revision(tmp_path) == "unknown"
    assert runner.git_revision() == "unknown" or len(runner.git_revision().split("-")[0]) == 40
