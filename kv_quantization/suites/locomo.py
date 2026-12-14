"""
LoCoMo, as the team ran it: a question-BLIND text QA benchmark over long conversations.

Protocol (from the team's Colab kit; not the upstream prompting and not the multimodal task):

* data   upstream ``locomo10.json`` at a pinned revision, verified by SHA-256
* input  one conversation history per case group: every session in order, ``speaker: text`` per turn, image captions
         included as text (``[Image caption: ...]``), chat-templated as a single user turn;
         a history longer than ``HISTORY_CAP`` tokens is truncated IN THE MIDDLE (first half + last half)
* cache  the history is compressed BEFORE any question exists (question-blind); each question is then appended to a
         private copy of the compressed cache and answered greedily (48 new tokens)
* score  stemmed answer F1, with category rules: 5 = abstention check, 3 = text before ';', 1 = comma-separated lists

Each shard holds two WHOLE conversations, so the expensive history prefill is paid once per (conversation, method) and
shared by all of its questions.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import mean
from string import punctuation
from typing import Any

__all__ = [
    "REVISION", "DATA_URL", "DATA_SHA256", "HISTORY_CAP", "MAX_NEW", "PROTOCOL", "ANSWER_INSTRUCTION",
    "fetch_data", "render_history", "build_cases", "question_ids", "f1", "locomo_score",
]

REVISION = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
DATA_URL = f"https://raw.githubusercontent.com/snap-research/locomo/{REVISION}/data/locomo10.json"
DATA_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
HISTORY_CAP = 16384
MAX_NEW = 48
PROTOCOL = "LoCoMo question-blind text QA; history cap 16384; stemmed F1 or abstention"
ANSWER_INSTRUCTION = "\nGive a short answer. If the conversation does not answer the question, say 'No information available.'"
ABSTENTIONS = ("no information available", "not mentioned")


def fetch_data(path: str | Path, expected_sha256: str | None = DATA_SHA256, url: str = DATA_URL) -> Path:
    """
    Make sure ``locomo10.json`` exists at ``path`` (downloading the pinned revision if absent) and matches the checksum.
    ``expected_sha256=None`` skips the check (tests only).
    """
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if expected_sha256 is not None:
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != expected_sha256:
            raise RuntimeError(
                f"LoCoMo checksum failed for {path} (got {got[:12]}..., want {expected_sha256[:12]}...). "
                "Remove the local copy and rerun."
            )
    return path


def render_history(conversation: dict[str, Any]) -> str:
    """The plain-text history the model reads: sessions in numeric order, dated, one line per turn."""
    sessions = sorted(int(m[1]) for key in conversation if (m := re.fullmatch(r"session_(\d+)", key)))
    lines = ["Conversation history for the questions that follow."]
    for index in sessions:
        key = f"session_{index}"
        lines.append("\nSession date: " + conversation[key + "_date_time"])
        for turn in conversation[key]:
            line = f"{turn['speaker']}: {turn['text']}"
            if turn.get("blip_caption"):
                line += f" [Image caption: {turn['blip_caption']}]"
            lines.append(line)
    return "\n".join(lines)


def build_cases(
    tokenizer,
    case_ids: list[str],
    data_path: str | Path,
    history_cap: int = HISTORY_CAP,
    expected_sha256: str | None = DATA_SHA256,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[int]]]:
    """
    ``(CASES, HISTORIES)`` for the requested ids (``"<conv-id>:<question-index>"``).

    ``HISTORIES[conv]`` is the chat-templated, possibly middle-truncated token list; ``CASES[id]`` is the QA record plus
    ``group`` (= its category), ``conversation`` and ``original_context_tokens``.
    """
    data = fetch_data(data_path, expected_sha256)
    wanted = set(case_ids)
    cases: dict[str, dict[str, Any]] = {}
    histories: dict[str, list[int]] = {}
    for conv in json.loads(Path(data).read_text(encoding="utf-8")):
        conv_id = conv["sample_id"]
        if not any(c.startswith(conv_id + ":") for c in wanted):
            continue
        turn = [{"role": "user", "content": render_history(conv["conversation"])}]
        rendered = tokenizer.apply_chat_template(turn, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        histories[conv_id] = tokens if len(tokens) <= history_cap else tokens[: history_cap // 2] + tokens[-(history_cap // 2):]
        for index, qa in enumerate(conv["qa"]):
            case = f"{conv_id}:{index}"
            if case in wanted:
                cases[case] = dict(qa, group=int(qa["category"]), conversation=conv_id, original_context_tokens=len(tokens))
    if set(cases) != wanted:
        raise RuntimeError(f"cases missing from the data file: {sorted(wanted - set(cases))[:5]} ...")
    return cases, histories


def question_ids(tokenizer, row: dict[str, Any]) -> list[int]:
    """
    Token ids of the question turn ONLY, so it can be appended to an already-compressed history cache.

    The full chat is rendered with a placeholder history; the part after the history turn is what gets appended.
    """
    question = row["question"] + ANSWER_INSTRUCTION
    messages = [
        {"role": "user", "content": "History placeholder"},
        {"role": "assistant", "content": "I will answer questions about this conversation."},
        {"role": "user", "content": question},
    ]
    whole = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=False)
    if not whole.startswith(prefix):
        raise RuntimeError("The chat template changed; cannot append the question.")
    return tokenizer.encode(whole[len(prefix):], add_special_tokens=False)


# ------------------------------------------------------------------------------------------------- scoring
_stemmer = None


def _stem(word: str) -> str:
    global _stemmer
    if _stemmer is None:
        try:
            from nltk.stem import PorterStemmer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("the LoCoMo scorer needs nltk: pip install nltk") from exc
        _stemmer = PorterStemmer()
    return _stemmer.stem(word)


def _normalize(text: str) -> list[str]:
    text = text.lower().translate(str.maketrans("", "", punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return [_stem(word) for word in text.split()]


def f1(prediction: str, reference: str) -> float:
    left, right = _normalize(prediction), _normalize(reference)
    overlap = sum((Counter(left) & Counter(right)).values())
    return 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def locomo_score(row: dict[str, Any], prediction: str) -> float:
    """Category 5: did the model abstain?  Otherwise stemmed F1 (category 3 uses the part before ';', 1 is a list)."""
    cat = row["category"]
    if cat == 5:
        return float(any(x in prediction.lower() for x in ABSTENTIONS))
    reference = str(row["answer"])
    if cat == 3:
        reference = reference.split(";", 1)[0].strip()
    if cat == 1:
        return mean(max(f1(p, r) for p in prediction.split(",")) for r in reference.split(","))
    return f1(prediction, reference)
