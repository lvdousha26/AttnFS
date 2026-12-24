"""SemanticPageTable: token-span bookkeeping for O(N) attention reduction.

The table maps exact token indices in the *current prompt sequence* to page ids.
Because AttnFS renders the prompt itself (Old Gen then Eden, both append-only),
spans are known at render time -- no tokenizer alignment guessing, no re-tokenize
offsets to fix up.

Reduction is done with a single cumulative sum over the key axis, so extracting
attention credit for P pages over K keys costs O(K + P) instead of O(P*K).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class Span:
    start_tok: int
    end_tok: int
    page_id: str
    resolution: str = "raw"

    @property
    def length(self) -> int:
        return max(0, self.end_tok - self.start_tok)

    def to_dict(self) -> dict:
        return {
            "page_id": self.page_id,
            "start": self.start_tok,
            "end": self.end_tok,
            "resolution": self.resolution,
        }


class SemanticPageTable:
    """Interval index over the active prompt."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._by_page: dict[str, list[Span]] = {}
        self.length: int = 0
        self._frozen = False

    # ------------------------------------------------------------- mutate
    def clear(self) -> None:
        self.spans.clear()
        self._by_page.clear()
        self.length = 0
        self._frozen = False

    def register_page(self, page, start_tok: int, end_tok: int, resolution=None) -> Span:
        """Map [start_tok, end_tok) to ``page.page_id``.

        ``page`` may be a SemanticPage or a bare id string.
        """
        if self._frozen:
            self._frozen = False
        pid = page if isinstance(page, str) else page.page_id
        res = resolution or getattr(page, "resolution", "raw")
        res_val = res.value if hasattr(res, "value") else str(res)
        span = Span(int(start_tok), int(end_tok), pid, res_val)
        self.spans.append(span)
        self._by_page.setdefault(pid, []).append(span)
        self.length = max(self.length, span.end_tok)
        return span

    def finalize(self) -> "SemanticPageTable":
        self.spans.sort(key=lambda s: s.start_tok)
        for spans in self._by_page.values():
            spans.sort(key=lambda s: s.start_tok)
        if self.spans:
            self.length = max(s.end_tok for s in self.spans)
        self._frozen = True
        return self

    # ------------------------------------------------------------- query
    def page_ids(self) -> list[str]:
        return list(self._by_page.keys())

    def spans_of(self, page_id: str) -> list[Span]:
        return self._by_page.get(page_id, [])

    def page_at(self, token_index: int) -> str | None:
        for span in self.spans:
            if span.start_tok <= token_index < span.end_tok:
                return span.page_id
        return None

    def page_ids_in_range(self, start: int, end: int) -> list[str]:
        return [s.page_id for s in self.spans if s.start_tok < end and s.end_tok > start]

    def tokens_of(self, page_id: str) -> int:
        return sum(s.length for s in self._by_page.get(page_id, []))

    def __len__(self) -> int:
        return len(self._by_page)

    def __contains__(self, page_id: str) -> bool:
        return page_id in self._by_page

    # ------------------------------------------------------------- reduction
    def reduce_columns(self, col_weights: np.ndarray) -> dict[str, float]:
        """Per-page average attention over the key axis.

        ``col_weights`` is a 1-D array of length ``length`` (mass already summed
        over layers, heads and query positions). Returns ``sum(span)/len(span)``.
        """
        out: dict[str, float] = {}
        if not self.spans:
            return out
        w = np.asarray(col_weights, dtype=np.float64).ravel()
        n = w.size
        cum = np.concatenate(([0.0], np.cumsum(w)))
        for pid, spans in self._by_page.items():
            total = 0.0
            length = 0
            for sp in spans:
                s = min(max(sp.start_tok, 0), n)
                e = min(max(sp.end_tok, 0), n)
                if e > s:
                    total += float(cum[e] - cum[s])
                    length += e - s
            if length:
                out[pid] = total / length
        return out

    def reduce_rows(self, attn_qk: np.ndarray, row_slice: slice | None = None) -> dict[str, float]:
        """Full O(K+P) reduction of a [Q, K] attention block."""
        a = np.asarray(attn_qk)
        if a.ndim == 3:  # [H, Q, K] -> head average
            a = a.mean(axis=0)
        if a.ndim == 1:
            a = a[None, :]
        if row_slice is not None:
            a = a[row_slice]
        col = a.sum(axis=0)
        return self.reduce_columns(col)

    # ------------------------------------------------------------- KV cache
    def kv_safe_prefix(self, mutated_pages: Iterable[str]) -> int:
        """Largest prefix token index that is bit-identical to the previous step.

        Everything strictly before the earliest mutated span can be served from
        the prefix KV cache without recomputation.
        """
        mutated = set(mutated_pages)
        starts = [s.start_tok for s in self.spans if s.page_id in mutated]
        return min(starts) if starts else self.length

    def snapshot(self) -> list[dict]:
        return [s.to_dict() for s in self.spans]

    def copy(self) -> "SemanticPageTable":
        new = SemanticPageTable()
        for sp in self.spans:
            new.register_page(sp.page_id, sp.start_tok, sp.end_tok, sp.resolution)
        new.length = self.length
        return new.finalize()

    def to_dict(self) -> dict:
        return {"length": self.length, "spans": self.snapshot()}
