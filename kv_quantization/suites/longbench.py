"""
LongBench, as the team ran it: the first 20 examples of six tasks (120 cases), question-aware.

Prompts and scorers are the team's own code (``_kvbench_longbench.py``, vendored byte-for-byte and pinned by a test):
official LongBench v1 data, official prompt templates and output limits, official metrics scaled to 0..1, long inputs
truncated in the middle to ``max_len`` tokens.  This module only adds the thin layer that turns it into shard cases.

"Question-aware" means the question is the last line of the prompt, so it lies inside the observation window of
SnapKV-style methods; the whole prompt except its final token is compressed and the final token starts generation.
"""

from __future__ import annotations

from typing import Any

from kv_quantization.suites import _kvbench_longbench as _kb

__all__ = ["TASKS", "CASES_PER_TASK", "MAX_LEN", "PROTOCOL", "DATA_ID", "PromptBuilder", "build_cases", "score"]

# order matters: it is the order of the manifests
TASKS: tuple[str, ...] = ("qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "triviaqa", "passage_retrieval_en")
CASES_PER_TASK = 20
MAX_LEN = 16384
PROTOCOL = "LongBench v1 question-aware, six-task 120-case subset"
DATA_ID = "LongBench v1 official data.zip, original test_spec"


class PromptBuilder:
    """
    The two prompt helpers the team's engine used, without loading any model (identical to ``TokenizerOnly`` in the
    team's ``export_prompts.py``).  ``make_lb_samples`` needs exactly ``.tok`` and ``.build_prompt``.
    """

    def __init__(self, tokenizer) -> None:
        self.tok = tokenizer

    def chat_text(self, msgs: list[dict]) -> str:
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def build_prompt(self, user_text: str, answer_prefix: str = "") -> list[int]:
        s = self.chat_text([{"role": "user", "content": user_text}]) + answer_prefix
        return self.tok(s, add_special_tokens=False)["input_ids"]


def build_cases(tokenizer, case_ids: list[str], max_len: int = MAX_LEN) -> dict[str, dict[str, Any]]:
    """
    ``{case_id: row}`` for the requested ids (``"<task>:<index>"``).  Each row has ``ids`` (the prompt tokens, chat
    template included), ``answers``, ``max_new``, ``seed`` (= the example index), ``task`` (``"lb:<task>"``) and
    ``group`` (= the task name).  Needs LongBench's data (Hugging Face) the first time; see ``_kvbench_longbench``.
    """
    wanted = set(case_ids)
    builder = PromptBuilder(tokenizer)
    cases: dict[str, dict[str, Any]] = {}
    for task in dict.fromkeys(c.split(":")[0] for c in case_ids):
        if task not in TASKS:
            raise ValueError(f"{task!r} is not one of the suite's tasks {TASKS}")
        for index, row in enumerate(_kb.make_lb_samples(builder, task, n=CASES_PER_TASK, max_len=max_len)):
            case = f"{task}:{index}"
            if case in wanted:
                cases[case] = dict(row, group=task)
    if set(cases) != wanted:
        raise RuntimeError(f"could not build cases {sorted(wanted - set(cases))[:5]} ...")
    return cases


def score(row: dict[str, Any], text: str) -> float:
    """The official LongBench metric for this task (QA-F1 or retrieval), 0..1, best over the gold answers."""
    return float(_kb.lb_score(row, text))
