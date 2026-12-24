"""AttentionProbe: the OS "accessed bit" read directly off Transformer attention.

Design contract (spec section 2.1 / 3):

    credits = AttentionProbe.extract_page_credits(attentions, page_table)

* take only the final ``K`` layers (default 4) -- deep layers carry the
  semantic/salience signal, early layers are positional wash;
* mask the first ``S`` tokens (attention sinks) so the BOS blob never wins;
* head-average, then for every page sum attention mass over its token span and
  divide by span length -> A_t(p_i);
* additionally return the top-``k`` *drift tokens* per hot page: in-page tokens
  that received attention but were not part of the query that produced the page.
  These are what enable zero-turn prefetching.

Everything is numpy; the reduction is O(K + P) via cumulative sums.

A heuristic mode is provided for backends whose attention tensors are not
reachable (hosted APIs). It is explicitly *not* attention: it scores pages by
query-term overlap and reference frequency, and is tagged as such in every
trace record.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .page_table import SemanticPageTable, Span


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):  # torch tensor
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


@dataclass
class ProbeResult:
    credits: dict[str, float] = field(default_factory=dict)
    drift: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    num_query_tokens: int = 0
    layers_used: list[int] = field(default_factory=list)
    total_mass: float = 0.0
    mode: str = "attention"

    def top_pages(self, n: int = 5) -> list[tuple[str, float]]:
        return sorted(self.credits.items(), key=lambda kv: kv[1], reverse=True)[:n]

    def to_dict(self, drift_top: int = 3) -> dict:
        return {
            "mode": self.mode,
            "num_query_tokens": self.num_query_tokens,
            "layers_used": self.layers_used,
            "credits": {k: round(v, 8) for k, v in self.credits.items()},
            "drift": {k: v[:drift_top] for k, v in self.drift.items()},
        }


class AttentionProbe:
    """Stateless attention reducer + drift extractor."""

    def __init__(
        self,
        k_layers: int = 4,
        sink_tokens: int = 4,
        drift_top_k: int = 3,
        credit_epsilon: float = 1e-6,
        mode: str = "attention",
    ):
        self.k_layers = int(k_layers)
        self.sink_tokens = int(sink_tokens)
        self.drift_top_k = int(drift_top_k)
        self.credit_epsilon = float(credit_epsilon)
        self.mode = mode

    # ------------------------------------------------------------------ core
    def _stack_last_k(self, attentions: Any) -> np.ndarray:
        """Normalize any supported attention container to [K, Q, N] (head-averaged)."""
        if isinstance(attentions, (list, tuple)):
            layers = [_to_numpy(a) for a in attentions]
        else:
            arr = _to_numpy(attentions)
            if arr.ndim == 4:  # already [L, H, Q, K]
                layers = [arr[i] for i in range(arr.shape[0])]
            elif arr.ndim == 5:  # [L, B, H, Q, K]
                layers = [arr[i] for i in range(arr.shape[0])]
            else:
                raise ValueError(f"unsupported attention shape {arr.shape}")
        if not layers:
            return np.zeros((0, 0, 0), dtype=np.float32)

        last = layers[-self.k_layers :] if self.k_layers > 0 else layers
        reduced: list[np.ndarray] = []
        for a in last:
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 5:  # [B, H, Q, K]
                a = a[0]
            if a.ndim == 4:  # [B, H, Q, K] with a leading singleton batch
                a = a[0]
            if a.ndim == 3:  # [H, Q, K] -> head average
                a = a.mean(axis=0)
            elif a.ndim != 2:  # [Q, K]
                raise ValueError(f"unsupported per-layer attention shape {a.shape}")
            reduced.append(a)
        q = min(r.shape[0] for r in reduced)
        k = min(r.shape[1] for r in reduced)
        stacked = np.stack([r[:q, :k] for r in reduced], axis=0)  # [K, Q, N]
        return stacked

    def extract_page_credits(
        self,
        attentions: Any,
        page_table: SemanticPageTable,
        row_slice: slice | None = None,
        layer_indices: Sequence[int] | None = None,
    ) -> ProbeResult:
        """Primary path: per-page average attention credit from the last K layers."""
        stacked = self._stack_last_k(attentions)
        if stacked.size == 0 or not page_table.spans:
            return ProbeResult(mode="attention", layers_used=[])
        if layer_indices is not None:
            stacked = stacked[list(layer_indices)]

        mass = stacked.sum(axis=0)  # [Q, N] summed over the K layers
        s = min(self.sink_tokens, mass.shape[1])
        if s:
            mass = mass.copy()
            mass[:, :s] = 0.0
        if row_slice is not None:
            mass = mass[row_slice]

        credits = page_table.reduce_rows(mass)
        drift = self._drift_from_mass(mass, page_table, credits)
        n_layers = stacked.shape[0]
        return ProbeResult(
            credits=credits,
            drift=drift,
            num_query_tokens=int(mass.shape[0]),
            layers_used=list(range(max(0, n_layers - n_layers), n_layers)),
            total_mass=float(mass.sum()),
            mode="attention",
        )

    def _drift_from_mass(
        self, mass: np.ndarray, page_table: SemanticPageTable, credits: dict[str, float]
    ) -> dict[str, list[tuple[int, float]]]:
        """Top-k in-page columns by attention mass for the hottest pages."""
        if not credits or mass.size == 0:
            return {}
        rows = mass[-1:] if mass.shape[0] > 1 else mass  # last generated token
        col = rows.sum(axis=0)
        hot_cut = np.quantile(list(credits.values()), 0.75) if len(credits) > 1 else 0.0
        out: dict[str, list[tuple[int, float]]] = {}
        for pid, credit in credits.items():
            if credit < max(hot_cut, self.credit_epsilon) or credit <= 0:
                continue
            cand: list[tuple[int, float]] = []
            for sp in page_table.spans_of(pid):
                e = min(sp.end_tok, col.size)
                if e <= sp.start_tok:
                    continue
                seg = col[sp.start_tok : e]
                k = min(self.drift_top_k, seg.size)
                if k <= 0:
                    continue
                idx = np.argpartition(-seg, k - 1)[:k]
                for j in idx:
                    cand.append((sp.start_tok + int(j), float(seg[j])))
            cand.sort(key=lambda t: t[1], reverse=True)
            out[pid] = [t for t in cand if t[1] > 0][: self.drift_top_k]
        return out

    # ------------------------------------------------------------- heuristic
    def extract_page_credits_heuristic(
        self,
        pages: Iterable[Any],
        query_terms: Sequence[str],
        delta: float = 0.92,
    ) -> ProbeResult:
        """Fallback when raw attention is unreachable (hosted API / closed backend).

        Pseudo-credit = term overlap with the live query, boosted by reference
        frequency inside the current prompt, damped by length. Tagged mode=
        'heuristic' so no reported number can silently pass as attention-based.
        """
        from ..utils.text import term_overlap

        credits: dict[str, float] = {}
        for page in pages:
            pid = page if isinstance(page, str) else page.page_id
            terms = getattr(page, "query_terms", []) or []
            text = getattr(page, "content", {}).get("raw", "") if hasattr(page, "content") else ""
            overlap = term_overlap(query_terms, terms or text.split())
            freq = 1.0 + (getattr(page, "hits", 0) ** 0.5) * 0.1
            length = max(1, getattr(page, "token_length", lambda *a: 200)())
            credits[pid] = (0.5 * overlap + 0.5 / math.sqrt(length / 200.0)) * freq * (delta ** 0)
        return ProbeResult(credits=credits, mode="heuristic", num_query_tokens=0, layers_used=[])

    # ------------------------------------------------------------- drift kw
    @staticmethod
    def tokens_to_keywords(
        token_positions: Sequence[tuple[int, float]],
        token_ids: Sequence[int] | np.ndarray,
        detokenize,
        exclude_ids: set[int] | None = None,
        max_keywords: int = 6,
        min_len: int = 3,
        *,
        spans: Sequence[Span] | None = None,
        eligible: set[str] | None = None,
    ) -> list[str]:
        """Map drift token positions -> surface keywords, filtered."""
        from ..utils.text import STOPWORDS, IDENT_RE

        exclude = set(exclude_ids or ())
        ids = np.asarray(token_ids).ravel()
        out: list[str] = []
        seen: set[str] = set()
        for pos, _w in token_positions:
            # Widen to reconstruct subwords, but never borrow an adjacent
            # page or a generated token when scoring a scoped prediction.
            lo, hi = max(0, pos - 2), min(ids.size, pos + 3)
            if spans is not None:
                span = next((sp for sp in spans if sp.start_tok <= pos < sp.end_tok), None)
                if span is None or span.start_tok < 0 or span.end_tok > ids.size:
                    raise ValueError(f"Invalid drift span at token {pos}")
                lo, hi = max(lo, span.start_tok), min(hi, span.end_tok)
            elif pos < 0 or pos >= ids.size:
                continue
            tid = int(ids[pos])
            if tid in exclude:
                continue
            piece = detokenize(ids[lo:hi])
            for m in IDENT_RE.finditer(piece):
                term = m.group(0)
                low = term.lower()
                if eligible is not None and low not in eligible:
                    continue
                key = low if eligible is not None else term
                if len(term) < min_len or low in STOPWORDS or key in seen:
                    continue
                seen.add(key)
                out.append(term)
                if len(out) >= max_keywords:
                    return out
        return out
