"""
longbench.py - real LongBench (v1) data, run through OUR engine so cache methods apply.

Data:    the official data.zip from the Hugging Face dataset THUDM/LongBench (zai-org/LongBench).
Prompts: the official config files (dataset2prompt.json / dataset2maxlen.json) are downloaded from
         the LongBench GitHub repo. If that download fails, close built-in copies are used and a
         warning is printed (scores are then not exactly comparable with published numbers).
Long inputs are truncated in the middle to `max_len` tokens, like the official LongBench script.
Metrics follow the official ones (QA-F1, ROUGE-L, classification, retrieval, count, code similarity),
scaled to 0..1.

Use tasks like "lb:hotpotqa" in run_suite. English tasks with short answers run fastest:
    qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique, triviaqa, passage_retrieval_en, passage_count
"""
import difflib
import io
import json
import os
import re
import string
import urllib.request
import zipfile
from collections import Counter

CACHE_DIR = os.path.expanduser("~/.cache/kvbench")
GH = "https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/config/"
NO_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}  # official: no chat template
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}                     # official: keep first line only

# Fallback copies (used only if GitHub cannot be reached).
_FALLBACK_PROMPT = {
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "lcc": "Please complete the code given below. \n{context}Now, complete the code given below:\n",
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
}
_FALLBACK_MAXLEN = {"qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32, "musique": 32,
                    "triviaqa": 32, "passage_retrieval_en": 32, "passage_count": 32, "trec": 64,
                    "samsum": 128, "gov_report": 512, "lcc": 64, "narrativeqa": 128}


# ------------------------------------------------------------------ metrics (official logic)
def _normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gt, **_):
    p, g = _normalize(pred).split(), _normalize(gt).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred, gt, **_):
    p, g = pred.lower().split(), gt.lower().split()
    if not p or not g:
        return 0.0
    dp = [0] * (len(g) + 1)
    for a in p:  # LCS, one row at a time
        prev = 0
        for j, b in enumerate(g, 1):
            cur = dp[j]
            dp[j] = prev + 1 if a == b else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    r, pr = lcs / len(g), lcs / len(p)
    return 2 * r * pr / (r + pr)


def classification(pred, gt, all_classes=None, **_):
    em = [c for c in (all_classes or []) if c in pred]
    em = [c for c in em if not (c in gt and c != gt)]
    return (1.0 / len(em)) if gt in em else 0.0


def retrieval(pred, gt, **_):
    m = re.findall(r"Paragraph (\d+)", gt)
    if not m:
        return 0.0
    nums = re.findall(r"\d+", pred)
    return (sum(n == m[0] for n in nums) / len(nums)) if nums else 0.0


def count(pred, gt, **_):
    nums = re.findall(r"\d+", pred)
    return (sum(n == str(gt) for n in nums) / len(nums)) if nums else 0.0


def code_sim(pred, gt, **_):
    line = ""
    for l in pred.lstrip("\n").split("\n"):
        if "`" not in l and "#" not in l and "//" not in l:
            line = l
            break
    return difflib.SequenceMatcher(None, line, gt).ratio()


METRIC = {"narrativeqa": qa_f1, "qasper": qa_f1, "multifieldqa_en": qa_f1, "hotpotqa": qa_f1,
          "2wikimqa": qa_f1, "musique": qa_f1, "gov_report": rouge_l, "qmsum": rouge_l, "multi_news": rouge_l,
          "trec": classification, "triviaqa": qa_f1, "samsum": rouge_l, "passage_retrieval_en": retrieval,
          "passage_count": count, "lcc": code_sim, "repobench-p": code_sim}


def lb_score(sample, text):
    task = sample["task"][3:]
    pred = text.lstrip("\n").split("\n")[0] if task in FIRST_LINE else text
    f = METRIC[task]
    return max(f(pred, gt, all_classes=sample.get("all_classes")) for gt in sample["answers"])


# ------------------------------------------------------------------ data
def _configs():
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = []
    for name, fb in (("dataset2prompt.json", _FALLBACK_PROMPT), ("dataset2maxlen.json", _FALLBACK_MAXLEN)):
        p = os.path.join(CACHE_DIR, name)
        if not os.path.exists(p):
            try:
                urllib.request.urlretrieve(GH + name, p)
            except Exception as e:
                print(f"[longbench] could not download official {name} ({e}); using built-in copy")
                out.append(fb)
                continue
        out.append(json.load(open(p)))
    return out


def _zip():
    from huggingface_hub import hf_hub_download
    for repo in ("THUDM/LongBench", "zai-org/LongBench"):
        try:
            return hf_hub_download(repo_id=repo, filename="data.zip", repo_type="dataset")
        except Exception as e:
            err = e
    raise RuntimeError(f"could not download LongBench data.zip: {err}")


def load_task(task):
    with zipfile.ZipFile(_zip()) as z:
        name = [n for n in z.namelist() if n.endswith(f"/{task}.jsonl") or n == f"{task}.jsonl"]
        if not name:
            raise KeyError(f"LongBench task '{task}' not found. Examples: hotpotqa, qasper, triviaqa")
        with z.open(name[0]) as f:
            return [json.loads(l) for l in io.TextIOWrapper(f, encoding="utf-8") if l.strip()]


def make_lb_samples(engine, task, n=20, max_len=8192):
    """First `n` examples of a LongBench task, truncated in the middle to fit `max_len` tokens."""
    prompts, maxlens = _configs()
    if task not in prompts or task not in METRIC:
        raise KeyError(f"unsupported LongBench task '{task}'")
    tok = engine.tok
    recs = load_task(task)[:n]
    out = []
    room = max_len - 64  # leave space for the chat template
    for i, r in enumerate(recs):
        text = prompts[task].format(**r)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > room:
            half = room // 2
            text = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
        if task in NO_CHAT:
            ids = tok(text, add_special_tokens=True)["input_ids"]
        else:
            ids = engine.build_prompt(text)
        out.append(dict(task=f"lb:{task}", length=max_len, depth=-1.0, seed=i, ids=ids,
                        answers=r["answers"], all_classes=r.get("all_classes"), max_new=int(maxlens[task])))
    print(f"[longbench] {task}: {len(out)} samples, mean length {sum(len(s['ids']) for s in out)/max(1,len(out)):.0f} tokens")
    return out


def length_report(engine, tasks, n=20, limit=16384):
    """How long are the first n documents of each task, and how many would a `limit`-token cap cut?"""
    prompts, _ = _configs()
    rows = []
    for t in tasks:
        t = t[3:] if t.startswith("lb:") else t
        lens = [len(engine.tok(prompts[t].format(**r), add_special_tokens=False)["input_ids"]) for r in load_task(t)[:n]]
        cut = sum(l > limit - 64 for l in lens)
        rows.append(dict(task=t, mean=int(sum(lens) / len(lens)), max=max(lens), cut_at_limit=f"{cut}/{len(lens)}"))
        print(f"{t:22s} mean {rows[-1]['mean']:6d}  max {rows[-1]['max']:6d}  cut at {limit}: {cut}/{len(lens)}")
    return rows
