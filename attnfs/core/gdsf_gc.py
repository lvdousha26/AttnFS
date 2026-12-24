"""Generational context management + GDSF local evaporation.

Two generations, mirroring a generational GC / OS page cache:

  Old Gen : static prefix pages (memory.md hot sections, the system prompt).
            Rendered once at boot, never mutated -> their KV blocks are always
            reusable, so they are pure cache profit.
  Eden    : append-only working buffer (grep results, tool observations,
            prefetched pointer pages). New material is strictly appended to the
            tail, which is what keeps the prefix KV cache alive across turns.

Only when Eden pushes the active prompt above ``b_high`` does GDSF fire. Instead
of a destructive global /compact (which rewrites the whole sequence and throws
away every cached KV block plus every fine-grained detail), AttnFS evaporates
individual low-utility pages and leaves a 12-token restorable stub in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .attention_probe import ProbeResult
from .page import PageURI, ResolutionEnum, SemanticPage
from .page_table import SemanticPageTable
from ..utils.tokens import HeuristicTokenizer, Tokenizer


def _cfg(cfg: Any, dotted: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get_path"):
        return cfg.get_path(dotted, default)
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


@dataclass
class GCEvent:
    step: int
    evicted: list[dict] = field(default_factory=list)
    clock_before: float = 0.0
    clock_after: float = 0.0
    tokens_before: int = 0
    tokens_after: int = 0
    anchor_tokens: int = 0
    anchor_relaxed: bool = False

    def to_dict(self) -> dict:
        return {
            "type": "gc",
            "step": self.step,
            "evicted": self.evicted,
            "n_evicted": len(self.evicted),
            "clock_before": round(self.clock_before, 6),
            "clock_after": round(self.clock_after, 6),
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "anchor_tokens": self.anchor_tokens,
            "anchor_relaxed": self.anchor_relaxed,
        }


@dataclass
class StepResult:
    step: int
    prompt_text: str
    prompt_tokens: int
    prefix_kv_hit_rate: float
    table: SemanticPageTable
    gc: GCEvent | None = None
    promoted: list[str] = field(default_factory=list)
    appended: list[str] = field(default_factory=list)
    credits: dict[str, float] = field(default_factory=dict)
    stub_tokens: int = 0
    prompt_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "type": "step",
            "step": self.step,
            "prompt_tokens": self.prompt_tokens,
            "prefix_kv_hit_rate": round(self.prefix_kv_hit_rate, 6),
            "n_pages": len(self.table),
            "promoted": self.promoted,
            "appended": self.appended,
            "stub_tokens": self.stub_tokens,
            "n_top_credits": {k: round(v, 6) for k, v in list(self.credits.items())[:5]},
        }
        if self.gc:
            d["gc"] = self.gc.to_dict()
        return d


class GenerationalContextManager:
    """Owns the page set, the layout, and the eviction policy."""

    def __init__(self, config: Any = None, counter: Tokenizer | None = None,
                 layout_mode: str = "generational", credit_mode: str = "attention"):
        self.config = config
        # "generational" = append-only (prefix KV friendly)
        # "sorted"       = re-rank the whole sequence every step (ablation)
        self.layout_mode = layout_mode
        # "attention" = GDSF priority driven by measured attention credit
        # "lru"       = priority driven by ingestion/reference recency only.
        #               This is the comparator the attention mechanism has to beat,
        #               and it needs to be a *real* policy, not "attention with the
        #               signal switched off".
        self.credit_mode = credit_mode
        self.counter = counter or HeuristicTokenizer()
        self.budget = int(_cfg(config, "context.budget", 16384))
        self.b_high = int(_cfg(config, "context.b_high", 14000))
        self.b_low = int(_cfg(config, "context.b_low", 10000))
        self.promo_threshold = float(_cfg(config, "context.promo_threshold", 0.02))
        self.prefix_anchor = float(_cfg(config, "context.prefix_anchor", 0.0))
        self.eviction_scope = str(_cfg(config, "context.eviction_scope", "global"))
        self.gamma = float(_cfg(config, "gdsf.gamma", 0.8))
        self.delta = float(_cfg(config, "gdsf.delta", 0.92))
        self.invalid_mult = float(_cfg(config, "gdsf.invalid_multiplier", 0.1))
        self.freq_weight = float(_cfg(config, "gdsf.freq_weight", 0.0))

        self.pages: dict[str, SemanticPage] = {}
        self.old_gen: list[str] = []
        self.eden: list[str] = []
        self.table = SemanticPageTable()
        self.clock = 0.0
        self.step = 0
        self.gc_count = 0
        self.eviction_history: list[str] = []
        self._last_total = 0
        self._last_safe_prefix = 0

    # ------------------------------------------------------------- boot
    def boot(self, static_pages: Sequence[SemanticPage], step: int = 0, encoder=None) -> StepResult:
        """Load the static prefix. Highest utility-density sections go first so the
        most valuable material sits in the cheapest-to-cache region."""
        ranked = sorted(
            static_pages,
            key=lambda p: p.utility_density(self.gamma, self.counter, self.invalid_mult, self.freq_weight),
            reverse=True,
        )
        for page in ranked:
            page.created_step = min(page.created_step, step)
            self.pages[page.page_id] = page
            self.old_gen.append(page.page_id)
        return self.step_update(step=step, probe_result=None, do_gc=False, encoder=encoder)

    # ------------------------------------------------------------- append
    def append(self, page: SemanticPage, resolution: ResolutionEnum | None = None) -> str:
        """Strictly tail-append into Eden (prefix KV cache preservation).

        Re-fetching a page that is already resident must never duplicate its
        tokens: a live page just gets its hit counter bumped, and an evaporated
        page is re-materialized *in place* so its position (and therefore the
        downstream layout) is stable.
        """
        target_res = ResolutionEnum.coerce(resolution) if resolution else page.resolution
        existing = self.pages.get(page.page_id)
        if existing is not None:
            if existing.evicted:
                existing.restore(self.step)
            existing.hits += 1
            existing.last_touch_step = max(existing.last_touch_step, self.step)
            if target_res.rank > existing.resolution.rank:
                existing.set_resolution(target_res, self.step)
            for level, text in page.content.items():
                existing.content.setdefault(level, text)
            return existing.page_id

        page.resolution = target_res
        page.created_step = self.step
        self.pages[page.page_id] = page
        if page.page_id not in self.old_gen:
            self.eden.append(page.page_id)
        return page.page_id

    # ------------------------------------------------------------- totals
    def total_tokens(self) -> int:
        return sum(self.pages[pid].layout_tokens(self.counter) for pid in self.old_gen + self.eden)

    def active_pages(self) -> list[SemanticPage]:
        return [self.pages[pid] for pid in self.old_gen + self.eden]

    # ------------------------------------------------------------- render
    def render(self, encoder=None) -> tuple[str, SemanticPageTable, list[int] | None]:
        """Materialize the prompt and rebuild the span table. O(pages).

        If ``encoder`` (anything with .encode) is given, the prompt is built as a
        *token id sequence* by encoding chunk by chunk, and spans come from the
        real chunk lengths. That makes page spans and attention columns exactly
        aligned -- no post-hoc retokenization offsets to reconcile.
        """
        table = SemanticPageTable()
        parts: list[str] = []
        ids: list[int] | None = [] if encoder is not None else None
        cursor = 0
        order = self.old_gen + self.eden
        if self.layout_mode == "sorted":
            order = list(self.old_gen) + sorted(self.eden, key=lambda p: self.priority(self.pages[p]), reverse=True)
        for pid in order:
            page = self.pages[pid]
            text = page.render()
            if encoder is None:
                n = max(1, self.counter.count(text))
            else:
                seg = text if not parts else "\n\n" + text
                seg_ids = encoder.encode(seg) if hasattr(encoder, "encode") else encoder(seg)
                ids.extend(seg_ids)
                n = len(seg_ids)
            table.register_page(pid, cursor, cursor + n, page.resolution)
            cursor += n
            parts.append(text)
        table.finalize()
        self.table = table
        return "\n\n".join(parts), table, ids

    # ------------------------------------------------------------- priority
    def priority(self, page: SemanticPage) -> float:
        """H(p_i) = Clock + (sum_t A_t * delta^dt * I_valid) / L**gamma."""
        if self.credit_mode == "lru":
            # Pure recency key: the page touched/ingested longest ago is evicted
            # first. The 1/L term only breaks ties inside the same step, which is
            # the "LRU + length penalty" comparator.
            recency = float(max(page.last_touch_step, page.created_step))
            penalty = 1e-6 * (max(1, page.layout_tokens(self.counter)) ** -self.gamma)
            return recency + penalty
        return self.clock + page.utility_density(
            self.gamma, self.counter, self.invalid_mult, self.freq_weight
        )

    # ------------------------------------------------------------- step
    def step_update(
        self,
        step: int,
        probe_result: ProbeResult | None = None,
        new_pages: Iterable[SemanticPage | tuple[SemanticPage, ResolutionEnum]] = (),
        failed_page_ids: Iterable[str] = (),
        do_gc: bool = True,
        promote: bool = True,
        encoder=None,
    ) -> StepResult:
        """Advance one agent step.

        Order of operations is deliberate:
          1. read the accessed bits (attention credits) into the pages;
          2. absorb negative feedback (failed tool calls);
          3. tail-append new pages;
          4. promote hot pointer pages;
          5. only then consider GC, against the *pre-mutation* layout so the KV
             prefix that stays valid is measurable.
        """
        self.step = int(step)
        prev_table = self.table.copy()
        prev_total = self._last_total or prev_table.length

        credits = probe_result.credits if probe_result else {}
        if probe_result is not None:
            for pid, credit in credits.items():
                page = self.pages.get(pid)
                if page is not None:
                    page.observe_attention(credit, self.step, self.delta)
            for pid in failed_page_ids:
                page = self.pages.get(pid)
                if page is not None:
                    page.valid = False

        appended: list[str] = []
        for item in new_pages:
            if isinstance(item, tuple):
                page, res = item
            else:
                page, res = item, None
            appended.append(self.append(page, res))

        promoted: list[str] = []
        if promote:
            promoted = self._promote()

        gc_event = None
        if do_gc and self.total_tokens() > self.b_high:
            gc_event = self._gdsf_gc(prev_table, prev_total)

        mutated = {e["page_id"] for e in (gc_event.evicted if gc_event else [])} | set(promoted)
        safe_prefix = prev_table.kv_safe_prefix(mutated) if mutated else prev_table.length
        if not prev_table.spans:
            safe_prefix = 0
        if self.layout_mode == "sorted":
            # a full re-rank moves pages across the sequence, so nothing downstream
            # of the first swap survives
            safe_prefix = 0

        text, table, ids = self.render(encoder)
        prompt_tokens = table.length
        hit_rate = (min(safe_prefix, prompt_tokens) / prompt_tokens) if prompt_tokens else 0.0
        self._last_total = prompt_tokens
        self._last_safe_prefix = safe_prefix

        stub_tokens = sum(
            self.pages[pid].layout_tokens(self.counter)
            for pid in self.old_gen + self.eden
            if self.pages[pid].evicted
        )
        return StepResult(
            step=self.step,
            prompt_text=text,
            prompt_tokens=prompt_tokens,
            prefix_kv_hit_rate=hit_rate,
            table=table,
            gc=gc_event,
            promoted=promoted,
            appended=appended,
            credits=credits,
            stub_tokens=stub_tokens,
            prompt_ids=ids or [],
        )

    # ------------------------------------------------------------- promote
    def _promote(self) -> list[str]:
        """Upgrade hot pointer pages -- but only outside the frozen prefix.

        A promotion changes a page's token count, which shifts every token after
        it, so promoting a page inside the protected prefix would invalidate the
        very KV blocks `prefix_anchor` exists to protect. Promotions are held to
        the same tail-only rule as evictions.
        """
        out: list[str] = []
        anchor = int(self.prefix_anchor * max(self._last_total, 1))
        for pid in self.eden:
            page = self.pages[pid]
            if page.evicted or page.resolution is ResolutionEnum.RAW:
                continue
            if anchor > 0:
                spans = self.table.spans_of(pid)
                if spans and spans[0].start_tok < anchor:
                    continue
            if page.last_step_attn >= self.promo_threshold:
                target = ResolutionEnum.RAW if page.last_step_attn >= 3 * self.promo_threshold else ResolutionEnum.SUMMARY
                if target.rank > page.resolution.rank:
                    page.set_resolution(target, self.step)
                    out.append(pid)
        return out

    # ------------------------------------------------------------- GDSF
    def _evictable(self) -> list[SemanticPage]:
        """Pages GC may touch: Eden only, not pinned, not already a stub,
        and meaningfully larger than the stub it would be replaced by."""
        out = []
        for pid in self.eden:
            page = self.pages[pid]
            if page.pinned or page.evicted:
                continue
            if page.layout_tokens(self.counter) <= self.counter.count(page.stub().render()) + 2:
                continue
            out.append(page)
        return out

    def _gdsf_gc(self, prev_table: SemanticPageTable, prev_total: int) -> GCEvent:
        tokens_before = self.total_tokens()
        anchor_tokens = int(self.prefix_anchor * max(tokens_before, 1))
        if self.eviction_scope == "tail" and anchor_tokens == 0:
            anchor_tokens = int(0.5 * max(tokens_before, 1))
        event = GCEvent(
            step=self.step,
            clock_before=self.clock,
            tokens_before=tokens_before,
            anchor_tokens=anchor_tokens,
        )

        candidates = self._evictable()
        guard = range(0, len(candidates) + 1)
        for relaxed in (False, True):
            pool = []
            for page in candidates:
                if page.evicted:
                    continue
                if not relaxed and anchor_tokens > 0:
                    spans = prev_table.spans_of(page.page_id)
                    if spans and spans[0].start_tok < anchor_tokens:
                        continue  # inside the protected prefix: evicting it would
                        # invalidate every downstream KV block.
                pool.append(page)
            pool.sort(key=lambda p: self.priority(p))
            for page in pool:
                # A smaller experimental budget can put the trigger below the
                # configured low watermark. In that case enforce the trigger.
                if self.total_tokens() <= min(self.b_low, self.b_high):
                    break
                before = page.layout_tokens(self.counter)
                page.evict(self.step)
                after = page.layout_tokens(self.counter)
                h = self.priority(page)
                self.clock = max(self.clock, h)
                self.eviction_history.append(page.page_id)
                event.evicted.append(
                    {
                        "page_id": page.page_id,
                        "uri": page.uri.render() if page.uri else None,
                        "tokens_before": before,
                        "tokens_after": after,
                        "priority": round(h, 8),
                    }
                )
            if self.total_tokens() <= self.b_high or relaxed:
                break
            event.anchor_relaxed = True

        event.clock_after = self.clock
        event.tokens_after = self.total_tokens()
        self.gc_count += 1
        return event

    # ------------------------------------------------------------- restore
    def restore_page(self, page_id: str) -> str:
        """Tool entry point: byte-exact restoration of an evaporated page."""
        if page_id not in self.pages:
            # allow restoring by prefix, e.g. "p12" matching "p12"/"p12@7"
            for pid in self.pages:
                if pid.split("@")[0] == page_id:
                    page_id = pid
                    break
            else:
                raise KeyError(f"unknown page_id {page_id!r}")
        page = self.pages[page_id]
        text = page.restore(self.step)
        return text

    def is_stub(self, page_id: str) -> bool:
        page = self.pages.get(page_id)
        return bool(page and page.evicted)

    # ------------------------------------------------------------- trace
    def snapshot(self) -> dict:
        return {
            "step": self.step,
            "clock": round(self.clock, 8),
            "total_tokens": self.total_tokens(),
            "prompt_tokens": self.table.length,
            "old_gen": self.old_gen,
            "eden": self.eden,
            "pages": [self.pages[pid].to_dict() for pid in self.old_gen + self.eden],
            "gc_count": self.gc_count,
            "eviction_history": self.eviction_history[-50:],
            "spans": self.table.snapshot(),
        }

    def to_dict(self) -> dict:
        return self.snapshot()
