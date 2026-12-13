"""
Minimal smoke-test helpers: a passkey prompt builder and a scheme -> cache factory.

THIS IS NOT THE SHARED EVALUATION HARNESS.  Member 3 owns the real recall harness
(prompt format, answer extraction, depth/length matrix, metric definitions).  This
module exists so that this track can run *one example at a time* end to end and so
the integration tests have something realistic to feed the model.  When the shared
harness lands, swap it in and delete nothing here that it does not replace.

Needle depth is measured in tokenizer tokens, not characters (spec section 6).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from kv_quantization.config import KVQuantConfig

__all__ = ["SCHEMES", "PasskeyExample", "build_passkey_example", "make_cache", "exact_match"]

# scheme name -> quantization config (None = uncompressed reference cache)
SCHEMES: dict[str, KVQuantConfig | None] = {
    "fp": None,
    "int8": KVQuantConfig.int8(),
    "kivi4": KVQuantConfig.kivi(bits=4, group_size=32, residual_length=128),
    "kivi2": KVQuantConfig.kivi(bits=2, group_size=32, residual_length=128),
    # Phase 2 baselines that need no attention hook, so they work with plain model.generate.
    # (Attention-based saliency needs hf_saliency.prefill_document and is not offered here.)
    "kivi2-sinkkey5": KVQuantConfig.sink_keynorm(bits=2, protected_fraction=0.05),
    "kivi2-random5": KVQuantConfig.kivi(bits=2, protected_fraction=0.05, saliency_method="random"),
}

_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


_QUESTION = "\nWhat is the pass key? The pass key is"


@dataclass(frozen=True)
class PasskeyExample:
    input_ids: torch.Tensor      # [1, T_total]
    passkey: str
    context_tokens: int          # filler tokens, excluding needle and question
    depth: float                 # requested fraction of the filler before the needle
    needle_start: int            # token index of the needle in input_ids
    total_tokens: int
    needle_len: int = 0          # tokens in the needle sentence (for post-hoc diagnostics ONLY)
    question_start: int = 0      # first token of the question; input_ids[:, :question_start] is the document
    answer_ids: torch.Tensor | None = None   # tokens of " <passkey>", for teacher-forced scoring


def build_passkey_example(
    tokenizer, context_tokens: int, depth: float, seed: int = 0, passkey_digits: int = 5,
    needle_copies: int = 2,
) -> PasskeyExample:
    """
    Filler of ``context_tokens`` tokens with a passkey sentence inserted so that
    ``depth`` (0..1) of the filler precedes it, then a retrieval question.

    The passkey is drawn from ``seed`` only; nothing here reads or leaks the
    needle location to any compression method.

    ``needle_copies``: 2 (default) states the key twice, which makes retrieval robust
    and leaves little headroom to see compression damage; 1 states it once, the harder
    and more sensitive variant.
    """
    if needle_copies not in (1, 2):
        raise ValueError(f"needle_copies must be 1 or 2, got {needle_copies}")
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    rng = random.Random(seed)
    passkey = "".join(rng.choice("0123456789") for _ in range(passkey_digits))
    passkey = str(max(int(passkey), 10 ** (passkey_digits - 1)))  # no leading zeros

    enc = lambda s: tokenizer(s, add_special_tokens=False, return_tensors="pt").input_ids[0]  # noqa: E731
    unit = enc(_FILLER)
    reps = context_tokens // len(unit) + 1
    filler = unit.repeat(reps)[:context_tokens]

    cut = int(round(depth * context_tokens))
    prefix = enc("There is important information hidden inside a lot of irrelevant text. Find it and memorize it.\n")
    needle_text = f" The pass key is {passkey}. Remember it. "
    if needle_copies == 2:
        needle_text += f"{passkey} is the pass key. "
    needle = enc(needle_text)
    question = enc(_QUESTION)

    ids = torch.cat([prefix, filler[:cut], needle, filler[cut:], question]).unsqueeze(0)

    # Answer tokens: tokenise question+answer together and take the tail, so the split
    # matches how the model would actually tokenise the continuation.
    both = enc(_QUESTION + f" {passkey}")
    if not torch.equal(both[: len(question)], question):
        raise RuntimeError("question tokenisation is not a prefix of question+answer tokenisation")
    answer = both[len(question):]

    return PasskeyExample(
        input_ids=ids, passkey=passkey, context_tokens=context_tokens, depth=depth,
        needle_start=len(prefix) + cut, total_tokens=ids.shape[1],
        needle_len=len(needle), question_start=ids.shape[1] - len(question), answer_ids=answer,
    )


def make_cache(scheme: str, model_config):
    """Cache for a named scheme: 'fp' -> Transformers DynamicCache, else QuantizedHFCache."""
    if scheme not in SCHEMES:
        raise KeyError(f"unknown scheme {scheme!r}; choose from {sorted(SCHEMES)}")
    qc = SCHEMES[scheme]
    if qc is None:
        from transformers import DynamicCache

        return DynamicCache()
    from kv_quantization.hf_adapter import QuantizedHFCache

    return QuantizedHFCache(model_config, qc)


def exact_match(generated_text: str, passkey: str) -> bool:
    """Exact-match: the first run of digits in the answer equals the passkey."""
    import re

    m = re.search(r"\d+", generated_text)
    return m is not None and m.group(0) == passkey
