"""Backend abstraction.

Every engine only has to answer one question: *given the prompt AttnFS laid out,
how much attention did each key position get?* Everything above this line
(probe, GC, prefetch, ranking) is engine agnostic.

The public core includes the Hugging Face backend for decode attention and prefix reuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepOutput:
    prompt_tokens: int = 0
    gen_tokens: int = 0
    text: str = ""
    attentions: Any | None = None  # layer-major list of [H, Q, K] arrays
    token_ids: list[int] = field(default_factory=list)
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    kv_hit_tokens: int = 0
    computed_tokens: int = 0
    peak_mem_mb: float | None = None
    mode: str = "attention"
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "gen_tokens": self.gen_tokens,
            "ttft_ms": round(self.ttft_ms, 3),
            "e2e_ms": round(self.e2e_ms, 3),
            "kv_hit_tokens": self.kv_hit_tokens,
            "computed_tokens": self.computed_tokens,
            "peak_mem_mb": None if self.peak_mem_mb is None else round(self.peak_mem_mb, 1),
            "mode": self.mode,
            **self.meta,
        }


class BaseBackend:
    name = "base"
    mode = "attention"

    def __init__(self, config: Any = None):
        self.config = config
        self.counter = None  # tokenizer that matches encode() exactly
        self._cached_ids: list[int] = []
        self.total_computed = 0
        self.total_reused = 0
        self.calls = 0

    # ------------------------------------------------------------- tokens
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids) -> str:
        raise NotImplementedError

    def token_ids(self) -> list[int]:
        return list(self._cached_ids)

    # ------------------------------------------------------------- prefix
    def prefix_reuse(self, ids: list[int]) -> int:
        """Longest common prefix with what is already in the KV cache."""
        n = min(len(ids), len(self._cached_ids))
        i = 0
        while i < n and ids[i] == self._cached_ids[i]:
            i += 1
        return i

    def reset(self) -> None:
        self._cached_ids = []
        self.total_computed = 0
        self.total_reused = 0
        self.calls = 0

    # ------------------------------------------------------------- run
    def run_step(self, prompt_text: str, prompt_ids: list[int] | None = None,
                 max_new_tokens: int = 24, page_table=None, pages=None,
                 capture_attention: bool = True) -> StepOutput:
        raise NotImplementedError

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "mode": self.mode,
            "calls": self.calls,
            "total_computed": self.total_computed,
            "total_reused": self.total_reused,
            "prefix_reuse_rate": (
                self.total_reused / (self.total_reused + self.total_computed)
                if (self.total_reused + self.total_computed)
                else 0.0
            ),
        }
