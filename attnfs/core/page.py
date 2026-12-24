"""SemanticPage: the unit of virtual memory in AttnFS.

A page is a discrete context block -- a ripgrep match aligned to AST/Markdown
boundaries, a tool-call observation, or a ``.md`` section -- with three
co-resident resolutions (Pointer / Summary / Raw) that form a mipmap.

The page is *never* the owner of ground truth: ``uri`` always points back at a
local file so a stubbed page is byte-exactly restorable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ResolutionEnum(str, Enum):
    POINTER = "pointer"
    SUMMARY = "summary"
    RAW = "raw"

    @property
    def rank(self) -> int:
        return {"pointer": 0, "summary": 1, "raw": 2}[self.value]

    def __lt__(self, other: "ResolutionEnum") -> bool:  # type: ignore[override]
        return self.rank < other.rank

    def next_up(self) -> "ResolutionEnum":
        return ResolutionEnum.RAW if self is ResolutionEnum.POINTER else ResolutionEnum.SUMMARY

    @classmethod
    def coerce(cls, value: Any) -> "ResolutionEnum":
        if isinstance(value, cls):
            return value
        return cls(str(value).lower())


@dataclass(frozen=True)
class PageURI:
    """Physical source pointer. ``start_line``/``end_line`` are 1-based inclusive."""

    file_path: str
    start_line: int = 1
    end_line: int = 1

    def render(self) -> str:
        return f"{self.file_path}:{self.start_line}-{self.end_line}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.render()


@dataclass
class TombstoneStub:
    """The 12-ish token replacement left in place of an evaporated page.

    Rendering is fixed by the spec so that a model can always recover the page
    by emitting ``restore_page(<id>)``.
    """

    page_id: str
    uri: PageURI | None
    tokens: int
    kind: str = "page"

    TEMPLATE = "[Evicted Page #{pid}: {loc} ({tokens} tok) | call restore_page({pid}) if needed]"

    def render(self) -> str:
        loc = self.uri.render() if self.uri else self.kind
        return self.TEMPLATE.format(pid=self.page_id, loc=loc, tokens=self.tokens)

    def to_dict(self) -> dict:
        return {
            "page_id": self.page_id,
            "uri": self.uri.render() if self.uri else None,
            "tokens": self.tokens,
        }


@dataclass
class SemanticPage:
    """A managed context page.

    Attention bookkeeping
    ---------------------
    ``attention_sum`` is the exponentially decayed accumulated credit
    ``sum_t A_t * delta**(step - last_touch_step)``, i.e. the numerator of the
    GDSF priority in spec 2.2. ``last_step_attn`` is the *instantaneous* credit
    from the most recent probe and drives pointer->raw promotion.
    """

    page_id: str
    uri: PageURI | None = None
    kind: str = "grep"  # grep | tool | md | memory
    content: dict[str, str] = field(default_factory=dict)  # resolution -> rendered text
    resolution: ResolutionEnum = ResolutionEnum.RAW
    created_step: int = 0
    last_touch_step: int = -1
    attention_sum: float = 0.0
    last_step_attn: float = 0.0
    peak_attn: float = 0.0
    hits: int = 0
    valid: bool = True
    evicted: bool = False
    evict_count: int = 0
    pinned: bool = False
    query_terms: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ rendering
    def render(self, resolution: ResolutionEnum | None = None) -> str:
        res = ResolutionEnum.coerce(resolution or self.resolution)
        if self.evicted:
            return self.stub().render()
        if res.value in self.content:
            return self.content[res.value]
        # graceful downgrade: raw -> summary -> pointer, upgrade: pointer only
        order = [ResolutionEnum.RAW, ResolutionEnum.SUMMARY, ResolutionEnum.POINTER]
        if res is ResolutionEnum.SUMMARY:
            order = [ResolutionEnum.SUMMARY, ResolutionEnum.POINTER]
        elif res is ResolutionEnum.POINTER:
            order = [ResolutionEnum.POINTER]
        for cand in order:
            if cand.value in self.content:
                return self.content[cand.value]
        return f"[Page #{self.page_id}: no content]"

    def _content_at(self, resolution: ResolutionEnum | None = None) -> str:
        """Resolution text regardless of eviction state (used for priority math)."""
        res = ResolutionEnum.coerce(resolution or self.resolution)
        if res.value in self.content:
            return self.content[res.value]
        for cand in (ResolutionEnum.SUMMARY, ResolutionEnum.POINTER):
            if cand.value in self.content:
                return self.content[cand.value]
        return ""

    def token_length(self, resolution: ResolutionEnum | None = None, counter=None) -> int:
        """L(p_i, r) -- token length at a given resolution."""
        text = self._content_at(resolution)
        if counter is not None:
            return max(1, counter.count(text))
        return max(1, int(math.ceil(len(text) / 3.6)))

    def layout_tokens(self, counter=None) -> int:
        """Tokens this page currently occupies in the prompt (stub if evicted)."""
        if self.evicted:
            text = self.stub().render()
        else:
            text = self.render()
        if counter is not None:
            return max(1, counter.count(text))
        return max(1, int(math.ceil(len(text) / 3.6)))

    def available_resolutions(self) -> list[ResolutionEnum]:
        return [ResolutionEnum.RAW, ResolutionEnum.SUMMARY, ResolutionEnum.POINTER]

    def set_resolution(self, resolution: ResolutionEnum, step: int = -1) -> None:
        self.resolution = ResolutionEnum.coerce(resolution)
        self.last_touch_step = max(self.last_touch_step, step)

    # ------------------------------------------------------------ attention
    def observe_attention(self, credit: float, step: int, delta: float, epsilon: float = 1e-6) -> None:
        """Accumulate A_t(p_i) with temporal decay.

        Older credit decays by delta**elapsed so a page that was hot five steps
        ago but is stale now loses priority -- this is what stops a single grep
        dump from camping in memory forever.
        """
        if self.last_touch_step >= 0 and step > self.last_touch_step:
            elapsed = step - self.last_touch_step
            self.attention_sum *= delta ** elapsed
        self.attention_sum += max(0.0, float(credit))
        self.last_step_attn = float(credit)
        self.peak_attn = max(self.peak_attn, float(credit))
        self.last_touch_step = step
        if credit > epsilon:
            self.hits += 1

    def decay_to(self, step: int, delta: float) -> None:
        if self.last_touch_step >= 0 and step > self.last_touch_step:
            self.attention_sum *= delta ** (step - self.last_touch_step)

    # ------------------------------------------------------------ priority
    def utility_density(self, gamma: float, counter=None, invalid_multiplier: float = 0.1, freq_weight: float = 0.0) -> float:
        """GDSF utility-per-token  (spec 2.2 numerator / L**gamma)."""
        length = max(1, self.token_length(self.resolution, counter))
        numer = self.attention_sum
        if freq_weight:
            numer *= 1.0 + freq_weight * math.log1p(self.hits)
        if not self.valid:
            numer *= invalid_multiplier
        return numer / (length ** gamma)

    # ------------------------------------------------------------ eviction
    def stub(self) -> TombstoneStub:
        return TombstoneStub(
            page_id=self.page_id,
            uri=self.uri,
            tokens=self.token_length(ResolutionEnum.RAW),
            kind=self.kind,
        )
    def evict(self, step: int = -1) -> TombstoneStub:
        self.evicted = True
        self.evict_count += 1
        self.last_touch_step = max(self.last_touch_step, step)
        return self.stub()

    def restore(self, step: int = -1) -> str:
        """Bring the page back at full resolution; returns its exact Raw text."""
        self.evicted = False
        self.resolution = ResolutionEnum.RAW
        self.hits += 1
        self.last_touch_step = max(self.last_touch_step, step)
        return self.render(ResolutionEnum.RAW)

    # ------------------------------------------------------------ serialize
    def to_dict(self) -> dict:
        return {
            "page_id": self.page_id,
            "uri": self.uri.render() if self.uri else None,
            "kind": self.kind,
            "resolution": self.resolution.value,
            "tokens": self.token_length(self.resolution),
            "raw_tokens": self.token_length(ResolutionEnum.RAW),
            "attention_sum": round(self.attention_sum, 6),
            "last_step_attn": round(self.last_step_attn, 6),
            "hits": self.hits,
            "valid": self.valid,
            "evicted": self.evicted,
            "evict_count": self.evict_count,
            "created_step": self.created_step,
            "last_touch_step": self.last_touch_step,
            "query_terms": self.query_terms,
        }


def make_page(
    page_id: str,
    raw: str,
    summary: str | None = None,
    pointer: str | None = None,
    uri: PageURI | None = None,
    kind: str = "grep",
    counter=None,
    step: int = 0,
    query_terms: list[str] | None = None,
) -> SemanticPage:
    """Build a page with its mipmap. Missing levels degrade to the level above."""
    from ..utils.text import prefix_stub

    content: dict[str, str] = {"raw": raw}
    if summary is None:
        summary = raw.strip().split("\n\n")[0][:600]
    content["summary"] = summary
    if pointer is None:
        pointer = prefix_stub(raw, 15, counter) if counter else raw.strip().splitlines()[0][:200]
    content["pointer"] = pointer
    return SemanticPage(
        page_id=page_id,
        uri=uri,
        kind=kind,
        content=content,
        resolution=ResolutionEnum.RAW,
        created_step=step,
        query_terms=list(query_terms or []),
    )
