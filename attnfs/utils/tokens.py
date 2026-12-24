"""Token accounting.

Two backends:
  * exact    -- a real HF tokenizer (used when an engine backend is attached)
  * estimate -- deterministic ceil(chars / chars_per_token) heuristic

The heuristic is what makes every unit test and the CPU benchmark reproducible
without downloading weights. It is *not* used for any reported quality metric;
eval/run_* harnesses bind an exact tokenizer.
"""

from __future__ import annotations

import math
from typing import Callable, Protocol


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


class ExactTokenizer:
    """Wraps an HF tokenizer (or anything with .encode)."""

    def __init__(self, tokenizer, add_special_tokens: bool = False):
        self._tok = tokenizer
        self._add = add_special_tokens

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text, add_special_tokens=self._add))

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=self._add)

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids))

    @property
    def vocab_size(self) -> int:
        return int(getattr(self._tok, "vocab_size", 0) or 0)


class HeuristicTokenizer:
    """Deterministic character-based estimate.

    chars_per_token defaults to 3.6 which tracks cl100k/qwen on mixed
    English+code text within ~8%.
    """

    def __init__(self, chars_per_token: float = 3.6):
        self.cpt = float(chars_per_token)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, int(math.ceil(len(text) / self.cpt)))

    def encode(self, text: str) -> list[int]:
        """Cheap pseudo token ids: one id per estimated token (stable hash buckets)."""
        n = self.count(text)
        if n == 0:
            return []
        step = max(1, len(text) // n)
        return [hash(text[i : i + step]) & 0xFFFFFF for i in range(0, len(text), step)][:n]

    def decode(self, ids) -> str:
        raise NotImplementedError("HeuristicTokenizer cannot decode ids")


def truncate_tokens(text: str, budget: int, counter: Tokenizer, ellipsis: str = " ...") -> str:
    """Truncate text so that counter.count(result) <= budget (binary search on chars)."""
    if counter.count(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter.count(text[:mid] + ellipsis) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


class WordTokenizer:
    """Whitespace/word tokenizer used by the CPU mock backend.

    It is a real tokenizer (count and encode agree exactly), which is what makes
    the mock path's page-span <-> attention-column alignment exact.
    """

    PATTERN = r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]"

    def __init__(self):
        import re

        self._re = re.compile(self.PATTERN)
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def tokenize(self, text: str) -> list[str]:
        return self._re.findall(text)

    def encode(self, text: str) -> list[int]:
        out = []
        for tok in self.tokenize(text):
            tid = self._vocab.get(tok)
            if tid is None:
                tid = len(self._vocab) + 1
                self._vocab[tok] = tid
                self._inv[tid] = tok
            out.append(tid)
        return out

    def decode(self, ids) -> str:
        return " ".join(self._inv.get(int(i), "") for i in ids)

    def count(self, text: str) -> int:
        return len(self.tokenize(text))

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) + 1


def get_counter(kind: str = "heuristic", tokenizer=None, **kwargs) -> Tokenizer:
    if kind == "exact":
        if tokenizer is None:
            raise ValueError("exact tokenizer requires a tokenizer object")
        return ExactTokenizer(tokenizer)
    return HeuristicTokenizer(**kwargs)
