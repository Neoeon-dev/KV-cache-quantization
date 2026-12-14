"""
Explicit, validated configuration for the quantized KV cache.

Every knob that changes a result lives here, and is validated at construction
time so that an impossible combination fails immediately with a readable message
instead of producing a subtly wrong cache deep inside a decode loop.

Vocabulary
----------
``grouping`` says which axis a quantization group runs along, in the
``[B, H_kv, T, D]`` layout:

    "channel" -> group runs along the TOKEN axis (axis 2): one scale per feature
                 channel per block of ``group_size`` tokens.  KIVI uses this for Keys.
    "token"   -> group runs along the FEATURE axis (axis 3): one scale per token
                 per block of ``group_size`` features.  KIVI uses this for Values.

(The names describe what the scale is *attached to*, which is the convention in
the KIVI paper: "per-channel" means each channel has its own statistics.)

The residual window
-------------------
Channel-grouped data needs ``group_size`` tokens before a group can be formed, so
the most recent tokens are kept in full precision in a *residual* buffer and
flushed into quantized storage in blocks.  Flushing happens when the buffer
reaches ``residual_length`` tokens, and always flushes a whole multiple of
``residual_length``.  Because ``residual_length`` is a multiple of
``group_size``, flushed blocks contain only complete groups -- no padding.
After any update the residual holds strictly fewer than ``residual_length``
tokens, so the cache state is a pure function of the sequence length.

Deviation from the KIVI reference, stated plainly: KIVI keeps the *residual
length* fixed for both K and V and quantizes Values per-token; we do the same.
We differ in bit width (INT4/INT2 packed here, 2-bit in the paper) and in that
all tensors are plain PyTorch ops rather than fused CUDA kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

__all__ = ["KVQuantConfig", "Grouping", "GROUP_AXIS", "SALIENCY_METHODS", "ATTENTION_METHODS", "EVICTIONS",
           "ATTENTION_EVICTIONS", "OUR_EVICTIONS"]

Grouping = Literal["channel", "token"]
SaliencyMethod = Literal["attention_sum", "attention_max", "key_l2", "random"]
# What to do about the leading "attention sink" tokens when choosing protected tokens:
#   none     leave selection to the method (the default)
#   pin      always protect the first ``sink_tokens`` tokens; they count inside the budget,
#            the remaining slots are filled by the method
#   exclude  never protect the first ``sink_tokens`` tokens; the method fills the whole
#            budget from the later tokens
# Both keep the protected COUNT identical to ``none``, so memory stays budget-matched.
# They exist as experimental controls: attention-based scores tend to select the sink,
# which makes "saliency beats random" ambiguous unless the sink is controlled for.
SinkPolicy = Literal["none", "pin", "exclude"]
SINK_POLICIES: tuple[str, ...] = ("none", "pin", "exclude")

# Token EVICTION applied after prefill, in front of the quantized storage (per layer, per KV head):
#   none       keep every token (Phase 1 / Phase 2 behaviour)
#   snaphedge  SnapHedge-NH-global: last `evict_window` tokens + question / novelty / history parts
#   snapkv     SnapKV-style: last `evict_window` tokens + question part only (share = 1.0)
#
# Our own selectors, usable as eviction policies too (same budget, same storage, so they are exact
# budget-matched controls for the two above).  None of them needs the attention hook:
#   random    seeded random survivors, independently per KV head           (the control)
#   randsink  random survivors with the first `sink_tokens` tokens always kept
#   keynorm   the largest-L2-norm keys
#   sinkkey   the first `sink_tokens` tokens + the largest-L2-norm keys     (the hook-free baseline)
Eviction = Literal["none", "snaphedge", "snapkv", "random", "randsink", "keynorm", "sinkkey"]
EVICTIONS: tuple[str, ...] = ("none", "snaphedge", "snapkv", "random", "randsink", "keynorm", "sinkkey")
ATTENTION_EVICTIONS: tuple[str, ...] = ("snaphedge", "snapkv")      # need the attention hook (window / total scores)
OUR_EVICTIONS: tuple[str, ...] = ("random", "randsink", "keynorm", "sinkkey")
FP16_BITS = 16      # key_bits = value_bits = 16 with eviction on means: survivors stay FP16 (no quantization)

# How a token's saliency is scored (see saliency.py for the exact definitions):
#   attention_sum  sum over the observation window of head-averaged attention paid to the token
#   attention_max  max over the observation window of head-averaged attention paid to the token
#   key_l2         L2 norm of the token's key (no attention needed; a cheap ablation)
#   random         seeded random choice -- the budget-matched CONTROL, not a real method
SALIENCY_METHODS: tuple[str, ...] = ("attention_sum", "attention_max", "key_l2", "random")
# methods that need the window's queries (and therefore the attention hook)
ATTENTION_METHODS: tuple[str, ...] = ("attention_sum", "attention_max")

# axis in the [B, H_kv, T, D] layout along which each grouping forms its groups
GROUP_AXIS: dict[str, int] = {"channel": 2, "token": 3}

_ASYMMETRIC_BITS = (2, 4, 8)


@dataclass(frozen=True)
class KVQuantConfig:
    """
    Configuration of one quantized-KV scheme.

    Use the presets for the two baselines the team plan names:

        KVQuantConfig.int8()                      # symmetric INT8, per-token
        KVQuantConfig.kivi(bits=4)                # KIVI-style INT4
        KVQuantConfig.kivi(bits=2, group_size=32) # INT2 extension
    """

    key_bits: int = 4
    value_bits: int = 4
    # ``None`` means "one group per head vector" (group_size = head_dim), which
    # is what per-token quantization conventionally means.  Only legal when both
    # K and V are token-grouped, because channel grouping needs a token count.
    group_size: int | None = 32
    residual_length: int = 128
    key_grouping: Grouping = "channel"
    value_grouping: Grouping = "token"
    symmetric: bool = False
    scale_dtype: torch.dtype = torch.float16

    # Phase 2 -- Saliency-Protected Mixed Precision.  0.0 disables it entirely and
    # the cache is then exactly the Phase 1 cache.
    protected_fraction: float = 0.0
    saliency_method: SaliencyMethod = "attention_sum"
    score_window: int = 64          # number of trailing prefill queries used for scoring
    seed: int = 0                   # drives the 'random' control only
    sink_policy: SinkPolicy = "none"
    sink_tokens: int = 1            # how many leading tokens ``sink_policy`` applies to

    # Hybrid -- token EVICTION in front of the quantized storage.  "none" disables it entirely.
    # ``keep_budget`` <= 1 is a fraction of the prompt (count = round(fraction * T)); > 1 is an absolute
    # token count.  Either way at least ``evict_window + 8`` tokens are kept, as in the team spec.
    eviction: Eviction = "none"
    keep_budget: float = 0.1
    evict_window: int = 32          # last tokens of the prompt, always kept (the observation window)
    evict_share: float = 0.75       # SnapHedge: share of the free slots for the question part
    evict_history_share: float = 0.5  # SnapHedge: share of the REST given to the history part
    evict_lam: float = 0.5          # SnapHedge: neighbour bonus for the history part
    evict_kernel: int = 7           # max-pool kernel for the question / novelty scores
    # Diagnostics only: keep the kept token positions on the CPU so experiments can ask which tokens
    # survived.  NOT part of the cache (attention never uses them) and NOT counted in kv_bytes.
    debug_positions: bool = False

    # ------------------------------------------------------------------ #
    # presets
    # ------------------------------------------------------------------ #
    @classmethod
    def int8(cls, group_size: int | None = None) -> "KVQuantConfig":
        """Symmetric signed INT8, per-token for both K and V, no residual window."""
        return cls(
            key_bits=8,
            value_bits=8,
            group_size=group_size,
            residual_length=0,
            key_grouping="token",
            value_grouping="token",
            symmetric=True,
        )

    @classmethod
    def kivi(
        cls,
        bits: int = 4,
        group_size: int = 32,
        residual_length: int = 128,
        value_bits: int | None = None,
        scale_dtype: torch.dtype = torch.float16,
        protected_fraction: float = 0.0,
        saliency_method: SaliencyMethod = "attention_sum",
        score_window: int = 64,
        seed: int = 0,
        sink_policy: SinkPolicy = "none",
        sink_tokens: int = 1,
    ) -> "KVQuantConfig":
        """
        KIVI-style asymmetric: per-channel Keys, per-token Values, FP16 residual.
        With ``protected_fraction > 0`` this is the Phase 2 mixed-precision variant.
        """
        return cls(
            key_bits=bits,
            value_bits=bits if value_bits is None else value_bits,
            group_size=group_size,
            residual_length=residual_length,
            key_grouping="channel",
            value_grouping="token",
            symmetric=False,
            scale_dtype=scale_dtype,
            protected_fraction=protected_fraction,
            saliency_method=saliency_method,
            score_window=score_window,
            seed=seed,
            sink_policy=sink_policy,
            sink_tokens=sink_tokens,
        )

    @classmethod
    def sink_keynorm(
        cls,
        bits: int = 2,
        group_size: int = 32,
        residual_length: int = 128,
        protected_fraction: float = 0.05,
        sink_tokens: int = 1,
        scale_dtype: torch.dtype = torch.float16,
    ) -> "KVQuantConfig":
        """
        The hook-free baseline: **pin the first ``sink_tokens`` tokens, fill the rest of
        the FP16 budget with the largest-key-norm tokens.**

        It needs no attention hook and no queries (it works with a plain
        ``model.generate``), costs one norm per key, and protects exactly the same number
        of tokens as the attention-based method at the same ``protected_fraction`` -- so
        it is byte-matched to every other protected variant.

        It exists because in the first sanity experiment it matched attention-based
        saliency while capturing none of the needle (see the README, "Sink controls").
        Any claim that attention scoring adds value must beat THIS baseline, not only
        random protection.  Selection never sees the question, the needle position or
        the answer.
        """
        return cls.kivi(
            bits=bits,
            group_size=group_size,
            residual_length=residual_length,
            scale_dtype=scale_dtype,
            protected_fraction=protected_fraction,
            saliency_method="key_l2",
            sink_policy="pin",
            sink_tokens=sink_tokens,
        )

    @classmethod
    def snaphedge(
        cls,
        budget: float = 0.1,
        bits: int = 4,
        group_size: int = 32,
        residual_length: int = 64,
        kind: str = "snaphedge",
        protected_fraction: float = 0.0,
        saliency_method: SaliencyMethod = "attention_sum",
        sink_policy: SinkPolicy = "none",
        sink_tokens: int = 1,
        share: float = 0.75,
        history_share: float = 0.5,
        lam: float = 0.5,
        window: int = 32,
        kernel: int = 7,
        seed: int = 0,
        scale_dtype: torch.dtype = torch.float16,
    ) -> "KVQuantConfig":
        """
        Token eviction (SnapHedge-NH-global, or SnapKV with ``kind="snapkv"``) followed by KIVI-style
        storage of the survivors.  ``bits=16`` keeps the survivors in FP16 (eviction only, no
        quantization); ``bits`` in {2, 4} quantizes them.  With ``protected_fraction > 0`` a share of
        the survivors is kept in FP16 on top of the quantized rest (the mixed-precision tier).

        ``residual_length`` defaults to 64 = the team spec's "last 64 tokens stay FP16".
        """
        return cls(
            key_bits=bits, value_bits=bits, group_size=group_size, residual_length=residual_length,
            key_grouping="channel", value_grouping="token", symmetric=False, scale_dtype=scale_dtype,
            protected_fraction=protected_fraction, saliency_method=saliency_method, seed=seed,
            sink_policy=sink_policy, sink_tokens=sink_tokens,
            eviction=kind, keep_budget=budget, evict_window=window, evict_share=share,
            evict_history_share=history_share, evict_lam=lam, evict_kernel=kernel,
        )

    @property
    def fp16_survivors(self) -> bool:
        """Eviction without quantization: survivors are stored in full precision."""
        return self.eviction != "none" and self.key_bits == FP16_BITS and self.value_bits == FP16_BITS

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        for name, g in (("key_grouping", self.key_grouping), ("value_grouping", self.value_grouping)):
            if g not in GROUP_AXIS:
                raise ValueError(f"{name} must be 'channel' or 'token', got {g!r}")

        if self.eviction not in EVICTIONS:
            raise ValueError(f"eviction must be one of {EVICTIONS}, got {self.eviction!r}")
        if self.eviction != "none":
            self._validate_eviction()
        # (without eviction, 16 bits falls through to the ordinary "bits must be one of ..." check below)
        if self.fp16_survivors:
            return          # nothing is quantized, so none of the quantizer / grouping checks apply

        if self.symmetric:
            if (self.key_bits, self.value_bits) != (8, 8):
                raise ValueError(
                    "symmetric quantization is only implemented for 8 bits "
                    f"(got key_bits={self.key_bits}, value_bits={self.value_bits}); "
                    "use symmetric=False for INT4/INT2"
                )
        else:
            for name, b in (("key_bits", self.key_bits), ("value_bits", self.value_bits)):
                if b not in _ASYMMETRIC_BITS:
                    raise ValueError(f"{name} must be one of {_ASYMMETRIC_BITS}, got {b}")

        token_grouped_only = self.key_grouping == "token" and self.value_grouping == "token"
        if self.group_size is None:
            if not token_grouped_only:
                raise ValueError(
                    "group_size=None (one group per head vector) is only valid when "
                    "both key_grouping and value_grouping are 'token'"
                )
        else:
            if self.group_size <= 0:
                raise ValueError(f"group_size must be positive, got {self.group_size}")
            # Sub-byte codes are packed along the group axis; a group size that is
            # not a multiple of values-per-byte would waste a partial byte per group.
            for name, bits in (("key_bits", self.key_bits), ("value_bits", self.value_bits)):
                vpb = 8 // bits
                if self.group_size % vpb != 0:
                    raise ValueError(
                        f"group_size={self.group_size} is not a multiple of {vpb} "
                        f"(codes per byte at {name}={bits}); packing would waste bits in every group"
                    )

        if self.residual_length < 0:
            raise ValueError(f"residual_length must be >= 0, got {self.residual_length}")

        if not 0.0 <= self.protected_fraction < 1.0:
            raise ValueError(f"protected_fraction must be in [0, 1), got {self.protected_fraction}")
        if self.saliency_method not in SALIENCY_METHODS:
            raise ValueError(
                f"saliency_method must be one of {SALIENCY_METHODS}, got {self.saliency_method!r}"
            )
        if self.score_window < 1:
            raise ValueError(f"score_window must be >= 1, got {self.score_window}")
        if self.sink_policy not in SINK_POLICIES:
            raise ValueError(f"sink_policy must be one of {SINK_POLICIES}, got {self.sink_policy!r}")
        if self.sink_tokens < 1:
            raise ValueError(f"sink_tokens must be >= 1, got {self.sink_tokens}")
        if self.sink_policy != "none" and self.protected_fraction <= 0:
            raise ValueError("sink_policy only applies when protected_fraction > 0")

        if "channel" in (self.key_grouping, self.value_grouping):
            assert self.group_size is not None  # guaranteed by the check above
            if self.residual_length <= 0 or self.residual_length % self.group_size != 0:
                raise ValueError(
                    "channel grouping forms groups along the token axis, so "
                    "residual_length must be a positive multiple of group_size "
                    f"(got residual_length={self.residual_length}, group_size={self.group_size})"
                )

    def _validate_eviction(self) -> None:
        if (self.key_bits == FP16_BITS) != (self.value_bits == FP16_BITS):
            raise ValueError("key_bits and value_bits must both be 16 (FP16 survivors) or both be quantized")
        if self.fp16_survivors:
            if self.protected_fraction > 0:
                raise ValueError("protected_fraction needs quantized survivors: with FP16 survivors everything "
                                 "kept is already full precision")
            if self.symmetric:
                raise ValueError("symmetric does not apply to FP16 survivors")
        b = self.keep_budget
        if not (0.0 < b <= 1.0 or (b > 1.0 and float(b).is_integer())):
            raise ValueError(f"keep_budget must be a fraction in (0, 1] or an integer token count > 1, got {b}")
        if self.evict_window < 1 or self.evict_kernel < 1:
            raise ValueError("evict_window and evict_kernel must be >= 1")
        if not (0.0 <= self.evict_share <= 1.0 and 0.0 <= self.evict_history_share <= 1.0):
            raise ValueError("evict_share and evict_history_share must be in [0, 1]")
        if self.evict_lam < 0:
            raise ValueError("evict_lam must be >= 0")
        if self.protected_fraction > 0 and self.eviction in OUR_EVICTIONS and self.saliency_method in ATTENTION_METHODS:
            raise ValueError(
                f"eviction={self.eviction!r} runs without the attention hook, so its protected tier has no attention "
                "scores to use: choose saliency_method 'key_l2' or 'random' for the protected tier"
            )
        if self.protected_fraction > 0 and self.saliency_method == "attention_max":
            raise ValueError(
                "with eviction the protected tier is scored per KV head from the window attention SUM; "
                "use saliency_method 'attention_sum', 'key_l2' or 'random' (attention_max is not available)"
            )

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def name(self) -> str:
        """Short method label for result tables, e.g. 'int8', 'kivi-int4-g32-r128', 'snaphedge-b10+kivi-int4-g32-r64'."""
        if self.eviction == "none":
            return self._storage_name()
        b = self.keep_budget
        tag = f"b{b * 100:g}" if b <= 1.0 else f"n{int(b)}"
        return f"{self.eviction}-{tag}+{self._storage_name()}"

    def _storage_name(self) -> str:
        if self.fp16_survivors:
            return "fp16"
        if self.symmetric:
            g = "head" if self.group_size is None else f"g{self.group_size}"
            return f"int8-sym-{g}{self._protection_suffix()}"
        bits = (
            f"int{self.key_bits}"
            if self.key_bits == self.value_bits
            else f"k{self.key_bits}v{self.value_bits}"
        )
        axes = ""
        if (self.key_grouping, self.value_grouping) != ("channel", "token"):
            axes = f"-K{self.key_grouping}-V{self.value_grouping}"
        g = "head" if self.group_size is None else f"g{self.group_size}"
        return f"kivi-{bits}-{g}-r{self.residual_length}{axes}{self._protection_suffix()}"

    def _protection_suffix(self) -> str:
        if self.protected_fraction <= 0:
            return ""
        base = f"+p{self.protected_fraction * 100:g}-{self.saliency_method}"
        if self.sink_policy == "pin":
            base += f"+sink{self.sink_tokens}"
        elif self.sink_policy == "exclude":
            base += f"-nosink{self.sink_tokens}"
        return base

    def as_dict(self) -> dict[str, Any]:
        """Flat, JSON-serialisable form for the results files."""
        return {
            "method": self.name,
            "key_bits": self.key_bits,
            "value_bits": self.value_bits,
            "group_size": self.group_size,
            "residual_length": self.residual_length,
            "key_grouping": self.key_grouping,
            "value_grouping": self.value_grouping,
            "symmetric": self.symmetric,
            "scale_dtype": str(self.scale_dtype).replace("torch.", ""),
            "protected_fraction": self.protected_fraction,
            "saliency_method": self.saliency_method if self.protected_fraction > 0 else None,
            "score_window": self.score_window if self.protected_fraction > 0 else None,
            "seed": self.seed,
            "sink_policy": self.sink_policy if self.protected_fraction > 0 else None,
            "sink_tokens": self.sink_tokens if self.sink_policy != "none" else None,
            "eviction": self.eviction,
            "keep_budget": self.keep_budget if self.eviction != "none" else None,
            "evict_window": self.evict_window if self.eviction != "none" else None,
            "evict_share": (1.0 if self.eviction == "snapkv" else self.evict_share) if self.eviction != "none" else None,
            "evict_history_share": self.evict_history_share if self.eviction == "snaphedge" else None,
        }
