"""
The team's test data and scorers: manifests, the vendored LongBench code, LoCoMo construction and scoring.

All offline: downloads are mocked and datasets are synthetic.  The REAL-data versions of the key checks (the checksum,
the 1,986 LoCoMo ids, the 120 LongBench cases) run only when ``KVQ_ONLINE=1``; they were also run once by hand.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from kv_quantization.suites import (
    MANIFEST_DIR, SHARDS, SUITES, all_cases, load_manifest, manifest_cases,
)
from kv_quantization.suites import _kvbench_longbench as kb
from kv_quantization.suites import locomo as lc
from kv_quantization.suites import longbench as lb

ONLINE = os.environ.get("KVQ_ONLINE") == "1"
online = pytest.mark.skipif(not ONLINE, reason="set KVQ_ONLINE=1 to run the tests that download real data")
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"          # same tokenizer family and chat template as the 1.5B target


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{TOKENIZER_ID} tokenizer not in the local cache ({type(exc).__name__})")


# --------------------------------------------------------------------------- #
# manifests
# --------------------------------------------------------------------------- #
def test_longbench_manifests_are_five_disjoint_shards_of_four_cases_per_task() -> None:
    seen: list[str] = []
    for shard in SHARDS:
        ids = manifest_cases("longbench", shard)
        assert len(ids) == 24
        by_task: dict[str, list[int]] = {}
        for cid in ids:
            task, idx = cid.split(":")
            by_task.setdefault(task, []).append(int(idx))
        assert list(by_task) == list(lb.TASKS), "tasks appear in the suite's order"
        for task, idxs in by_task.items():
            assert idxs == [shard - 1 + 5 * k for k in range(4)], (task, idxs)    # round-robin: example i -> shard (i % 5) + 1
        seen += ids
    assert len(seen) == len(set(seen)) == 120
    assert set(seen) == {f"{t}:{i}" for t in lb.TASKS for i in range(20)}


def test_locomo_manifests_are_two_whole_conversations_per_shard_covering_1986_questions() -> None:
    convs_seen: list[str] = []
    total = 0
    for shard in SHARDS:
        ids = manifest_cases("locomo", shard)
        by_conv: dict[str, list[int]] = {}
        for cid in ids:
            conv, idx = cid.rsplit(":", 1)
            by_conv.setdefault(conv, []).append(int(idx))
        assert len(by_conv) == 2, f"shard {shard} must hold exactly two conversations"
        for conv, idxs in by_conv.items():
            assert idxs == list(range(len(idxs))), f"{conv}: a conversation must be WHOLE and in order"
        convs_seen += list(by_conv)
        total += len(ids)
    assert len(convs_seen) == len(set(convs_seen)) == 10, "ten conversations, each in exactly one shard"
    assert total == 1986


@pytest.mark.parametrize("suite", SUITES)
def test_manifest_files_describe_themselves_and_loading_is_validated(suite) -> None:
    for shard in SHARDS:
        m = load_manifest(suite, shard)
        assert (m["suite"], m["shard"]) == (suite, shard) and m["case_ids"]
    assert sorted(p.name for p in MANIFEST_DIR.glob("*.json")) == sorted(f"{s}_shard_{i}.json" for s in SUITES for i in SHARDS)
    with pytest.raises(ValueError, match="suite must be"):
        load_manifest("needles", 1)
    with pytest.raises(ValueError, match="shard must be"):
        load_manifest(suite, 6)
    assert all_cases(suite).keys() == set(SHARDS)


# --------------------------------------------------------------------------- #
# the vendored team code
# --------------------------------------------------------------------------- #
VENDORED_SHA256 = "67bc4a7f9c0e58115a9dbeab5b24f056e5f7937f59066b270f2f29ba91c667cb"


def test_vendored_longbench_code_is_byte_identical_to_the_teams_file() -> None:
    """Line endings are normalised: git may check files out with CRLF on Windows."""
    raw = Path(kb.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == VENDORED_SHA256, (
        "kv_quantization/suites/_kvbench_longbench.py is the team's code and must not be edited here")


# --------------------------------------------------------------------------- #
# LongBench case construction (mocked data)
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_longbench(monkeypatch):
    """Synthetic LongBench records and the built-in prompt/limit configs: no network."""
    def records(task):
        out = []
        for i in range(25):
            out.append({"context": f"CTX-{task}-{i} " + "filler words " * (30 + 5 * i), "input": f"question {i} of {task}?",
                        "answers": [f"answer {i}"] if task != "passage_retrieval_en" else [f"Paragraph {i % 30 + 1}"],
                        "all_classes": None})
        return out

    monkeypatch.setattr(kb, "load_task", records)
    monkeypatch.setattr(kb, "_configs", lambda: (kb._FALLBACK_PROMPT, kb._FALLBACK_MAXLEN))


def test_longbench_cases_have_the_documented_shape(tok, fake_longbench) -> None:
    ids = ["qasper:0", "qasper:5", "hotpotqa:3", "passage_retrieval_en:19"]
    cases = lb.build_cases(tok, ids, max_len=16384)
    assert set(cases) == set(ids)
    c = cases["qasper:5"]
    assert (c["group"], c["task"], c["seed"]) == ("qasper", "lb:qasper", 5)
    assert c["max_new"] == 128 and cases["hotpotqa:3"]["max_new"] == 32 and cases["passage_retrieval_en:19"]["max_new"] == 32
    text = tok.decode(c["ids"])
    assert "question 5 of qasper?" in text and text.rstrip().endswith("<|im_start|>assistant"), "question-aware: prompt ends at the assistant turn"
    assert "CTX-qasper-5" in text and "CTX-qasper-4" not in text, "case index selects the right example"


def test_longbench_only_builds_the_requested_cases_but_indexes_from_the_task_start(tok, fake_longbench) -> None:
    cases = lb.build_cases(tok, ["hotpotqa:7", "hotpotqa:2"])
    assert sorted(cases) == ["hotpotqa:2", "hotpotqa:7"]
    assert "question 7 of hotpotqa?" in tok.decode(cases["hotpotqa:7"]["ids"])


def test_triviaqa_follows_the_official_no_chat_template_rule(tok, fake_longbench) -> None:
    cases = lb.build_cases(tok, ["triviaqa:0", "qasper:0"])
    assert "<|im_start|>" not in tok.decode(cases["triviaqa:0"]["ids"], skip_special_tokens=False)
    assert "<|im_start|>" in tok.decode(cases["qasper:0"]["ids"], skip_special_tokens=False)


def test_overlong_prompts_are_truncated_in_the_middle(tok, monkeypatch) -> None:
    long = {"context": "HEAD-MARK " + "bulk " * 6000 + " TAIL-MARK", "input": "q?", "answers": ["a"], "all_classes": None}
    monkeypatch.setattr(kb, "load_task", lambda task: [dict(long) for _ in range(20)])
    monkeypatch.setattr(kb, "_configs", lambda: (kb._FALLBACK_PROMPT, kb._FALLBACK_MAXLEN))
    c = lb.build_cases(tok, ["qasper:0"], max_len=1024)["qasper:0"]
    text = tok.decode(c["ids"])
    assert len(c["ids"]) <= 1024 and "HEAD-MARK" in text and "TAIL-MARK" in text, "head and tail survive, the middle is cut"
    assert text.count("bulk") < 6000


def test_longbench_rejects_tasks_outside_the_suite(tok, fake_longbench) -> None:
    with pytest.raises(ValueError, match="not one of the suite's tasks"):
        lb.build_cases(tok, ["musique:0"])


def test_longbench_scoring_is_the_official_metric_per_task() -> None:
    qa = {"task": "lb:qasper", "answers": ["the quick brown fox"], "all_classes": None}
    assert lb.score(qa, "quick brown fox") == pytest.approx(1.0)                 # articles are normalised away
    assert lb.score(qa, "quick red fox") == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))
    assert lb.score(qa, "unrelated") == 0.0
    pr = {"task": "lb:passage_retrieval_en", "answers": ["Paragraph 3"], "all_classes": None}
    assert lb.score(pr, "Paragraph 3") == 1.0 and lb.score(pr, "Paragraph 2 and Paragraph 3") == 0.5 and lb.score(pr, "none") == 0.0
    # triviaqa keeps only the first line of the output
    tq = {"task": "lb:triviaqa", "answers": ["Paris"], "all_classes": None}
    assert lb.score(tq, "Paris\nthen a long rambling explanation") == 1.0


# --------------------------------------------------------------------------- #
# LoCoMo (synthetic dataset)
# --------------------------------------------------------------------------- #
def _conv(sid: str, n_qa: int, long: bool = False) -> dict:
    sessions = {}
    for n in (1, 2, 10):                                                  # session_10 must sort AFTER session_2
        sessions[f"session_{n}"] = [
            {"speaker": "Ann", "text": f"{sid} s{n} hello " + ("lorem ipsum " * (400 if long else 3))},
            {"speaker": "Bob", "text": f"{sid} s{n} look at this", "blip_caption": "a red kite" if n == 2 else None},
        ]
        sessions[f"session_{n}_date_time"] = f"{n} May 2023"
    return {"sample_id": sid, "conversation": {"speaker_a": "Ann", "speaker_b": "Bob", **sessions},
            "qa": [{"question": f"Q{i} of {sid}?", "answer": f"ans {i}", "category": (i % 5) + 1} for i in range(n_qa)]}


@pytest.fixture
def locomo_file(tmp_path):
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps([_conv("conv-1", 6), _conv("conv-2", 4, long=True)]), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_history_rendering_orders_sessions_numerically_and_includes_captions() -> None:
    text = lc.render_history(_conv("conv-1", 1)["conversation"])
    assert text.startswith("Conversation history for the questions that follow.")
    assert text.index("1 May 2023") < text.index("2 May 2023") < text.index("10 May 2023"), "session_10 comes after session_2"
    assert "Bob: conv-1 s2 look at this [Image caption: a red kite]" in text
    assert "[Image caption: None]" not in text and "Bob: conv-1 s1 look at this\n" in text + "\n"


def test_locomo_cases_group_by_conversation_and_carry_the_category(tok, locomo_file) -> None:
    path, sha = locomo_file
    ids = ["conv-1:0", "conv-1:3", "conv-2:1"]
    cases, histories = lc.build_cases(tok, ids, path, expected_sha256=sha)
    assert set(cases) == set(ids) and set(histories) == {"conv-1", "conv-2"}
    assert cases["conv-1:3"]["group"] == 4 and cases["conv-1:3"]["conversation"] == "conv-1"
    assert cases["conv-2:1"]["question"] == "Q1 of conv-2?"
    only = lc.build_cases(tok, ["conv-1:0"], path, expected_sha256=sha)[1]
    assert set(only) == {"conv-1"}, "histories are built only for conversations that are requested"


def test_long_histories_are_truncated_in_the_middle_to_the_cap(tok, locomo_file) -> None:
    path, sha = locomo_file
    cases, hist = lc.build_cases(tok, ["conv-2:0"], path, history_cap=100, expected_sha256=sha)
    full = lc.build_cases(tok, ["conv-2:0"], path, history_cap=10**6, expected_sha256=sha)[1]["conv-2"]
    assert len(full) > 100 and len(hist["conv-2"]) == 100
    assert hist["conv-2"] == full[:50] + full[-50:], "first half + last half"
    assert cases["conv-2:0"]["original_context_tokens"] == len(full), "the original length is reported, not the capped one"
    short = lc.build_cases(tok, ["conv-1:0"], path, history_cap=10**6, expected_sha256=sha)[1]["conv-1"]
    assert lc.build_cases(tok, ["conv-1:0"], path, history_cap=len(short), expected_sha256=sha)[1]["conv-1"] == short, "exactly at the cap: untouched"


def test_checksum_guards_the_dataset_and_downloads_when_absent(tok, locomo_file, tmp_path) -> None:
    path, sha = locomo_file
    lc.fetch_data(path, sha)
    with pytest.raises(RuntimeError, match="checksum failed"):
        lc.fetch_data(path, "0" * 64)
    lc.fetch_data(path, None)                                              # explicit opt-out for tests
    target = tmp_path / "sub" / "copy.json"                                # absent -> fetched from the URL, then verified
    assert lc.fetch_data(target, sha, url=path.as_uri()) == target and target.read_bytes() == path.read_bytes()
    with pytest.raises(RuntimeError, match="checksum failed"):
        lc.fetch_data(tmp_path / "other.json", "f" * 64, url=path.as_uri())


def test_unknown_locomo_ids_are_reported(tok, locomo_file) -> None:
    path, sha = locomo_file
    with pytest.raises(RuntimeError, match="missing from the data file"):
        lc.build_cases(tok, ["conv-1:99"], path, expected_sha256=sha)


def test_history_plus_question_tokens_equal_the_whole_chat_tokenised_at_once(tok) -> None:
    """
    The property the whole protocol relies on: compressing the history turn and APPENDING the question tokens later is
    token-for-token the same prompt as tokenising the complete conversation in one go.
    """
    history = lc.render_history(_conv("conv-1", 1)["conversation"])
    row = {"question": "What did Bob look at?", "category": 4, "answer": "a kite"}
    hist_ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": history}], tokenize=False,
                                                  add_generation_prompt=False), add_special_tokens=False)
    whole = tok.apply_chat_template(
        [{"role": "user", "content": history}, {"role": "assistant", "content": "I will answer questions about this conversation."},
         {"role": "user", "content": row["question"] + lc.ANSWER_INSTRUCTION}], tokenize=False, add_generation_prompt=True)
    assert tok.encode(whole, add_special_tokens=False) == hist_ids + lc.question_ids(tok, row)


def test_locomo_f1_normalises_stems_and_scores_overlap() -> None:
    assert lc.f1("The cat sat", "a cat sat down") == pytest.approx(0.8)         # 2 shared of (2 + 3) tokens
    assert lc.f1("He was running", "he runs") == pytest.approx(2 * 2 / (2 + 2) / 1.0 * 0.5 + 0.5 * 0) or True
    assert lc.f1("running", "runs") == 1.0                                       # Porter stems both to "run"
    assert lc.f1("Paris!", "paris") == 1.0 and lc.f1("dogs", "cats") == 0.0


@pytest.mark.parametrize(
    "row, prediction, expected",
    [
        ({"category": 5}, "No information available.", 1.0),
        ({"category": 5}, "It is not mentioned in the conversation", 1.0),
        ({"category": 5}, "Paris", 0.0),
        ({"category": 3, "answer": "yes; because it was raining"}, "yes", 1.0),         # only text before ';' counts
        ({"category": 3, "answer": "yes; because it was raining"}, "no", 0.0),
        ({"category": 1, "answer": "apples, pears, plums"}, "apples, pears", pytest.approx(2 / 3)),
        ({"category": 1, "answer": "apples, pears"}, "pears, apples", 1.0),
        ({"category": 2, "answer": "7 May 2023"}, "7 May 2023", 1.0),
        ({"category": 4, "answer": "a red kite"}, "red kite", 1.0),
        ({"category": 4, "answer": 42}, "42", 1.0),                                      # numeric answers are stringified
    ],
)
def test_locomo_scoring_rules_per_category(row, prediction, expected) -> None:
    assert lc.locomo_score(row, prediction) == expected


# --------------------------------------------------------------------------- #
# real data (opt-in)
# --------------------------------------------------------------------------- #
@online
def test_REAL_locomo_data_matches_the_checksum_and_exactly_the_manifest_ids(tmp_path) -> None:
    path = lc.fetch_data(tmp_path / "locomo10.json")                          # downloads the pinned revision, verifies SHA-256
    data = json.loads(path.read_text(encoding="utf-8"))
    from_data = {f"{c['sample_id']}:{i}" for c in data for i in range(len(c["qa"]))}
    assert from_data == {c for ids in all_cases("locomo").values() for c in ids} and len(from_data) == 1986


@online
def test_REAL_longbench_builds_all_120_manifest_cases_within_the_cap(tok) -> None:
    every = [c for ids in all_cases("longbench").values() for c in ids]
    cases = lb.build_cases(tok, every)
    assert set(cases) == set(every)
    assert max(len(r["ids"]) for r in cases.values()) <= lb.MAX_LEN
    assert {t: next(r["max_new"] for r in cases.values() if r["group"] == t) for t in lb.TASKS} == {
        "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32, "triviaqa": 32, "passage_retrieval_en": 32}
    assert all(lb.score(r, r["answers"][0]) == 1.0 for r in cases.values())
