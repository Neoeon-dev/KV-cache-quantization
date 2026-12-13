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

__all__ = ["KVQuantConfig", "Grouping", "GROUP_AXIS", "SALIENCY_METHODS", "ATTENTION_METHODS"]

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

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        for name, g in (("key_grouping", self.key_grouping), ("value_grouping", self.value_grouping)):
            if g not in GROUP_AXIS:
                raise ValueError(f"{name} must be 'channel' or 'token', got {g!r}")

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

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def name(self) -> str:
        """Short method label for result tables, e.g. 'int8', 'kivi-int4-g32-r128'."""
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
        }
