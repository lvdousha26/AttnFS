"""Gate 2 checks for the generational manager + GDSF evaporator."""

from __future__ import annotations

import numpy as np
import pytest

from attnfs.core.attention_probe import AttentionProbe
from attnfs.core.gdsf_gc import GenerationalContextManager
from attnfs.core.page import PageURI, ResolutionEnum, make_page
from attnfs.utils.config import load_config


def _cfg(**over):
    base = {
        "context.budget": 1200,
        "context.b_high": 1000,
        "context.b_low": 700,
        "context.prefix_anchor": 0.0,
        "gdsf.gamma": 0.8,
        "gdsf.delta": 0.9,
    }
    base.update(over)
    return load_config(overrides=[f"{k}={v}" for k, v in base.items()])


def _page(pid: str, lines: int, kind: str = "grep"):
    body = "\n".join(f"line {i} of {pid} with some identifiers payload" for i in range(lines))
    return make_page(pid, body, uri=PageURI(f"{pid}.py", 1, lines), kind=kind)


def test_boot_orders_old_gen_by_utility_density():
    cfg = _cfg()
    m = GenerationalContextManager(cfg)
    cold = _page("cold", 5)
    hot = _page("hot", 5)
    hot.attention_sum = 10.0
    m.boot([cold, hot])
    assert m.old_gen[0] == "hot"


def test_priority_formula():
    cfg = _cfg(**{"gdsf.gamma": 0.5, "gdsf.delta": 0.9})
    m = GenerationalContextManager(cfg)
    p = _page("p", 10)
    p.attention_sum = 4.0
    p.resolution = ResolutionEnum.RAW
    length = p.token_length()
    expected = (4.0) / (length ** 0.5)
    assert m.priority(p) == pytest.approx(expected, rel=1e-9)
    p.valid = False
    assert m.priority(p) == pytest.approx(expected * 0.1, rel=1e-9)


def test_clock_is_monotonic_and_never_decreases():
    cfg = _cfg()
    m = GenerationalContextManager(cfg)
    m.boot([])
    for i in range(12):
        m.append(_page(f"p{i}", 12))
    m.step_update(1)
    c = m.clock
    assert c >= 0
    m.append(_page("extra", 12))
    m.step_update(2)
    assert m.clock >= c


def test_gc_fires_only_above_b_high_and_stops_below_b_low():
    cfg = _cfg()
    m = GenerationalContextManager(cfg)
    m.boot([])
    for i in range(3):
        m.append(_page(f"p{i}", 5))
    r = m.step_update(1)
    assert r.gc is None, "no eviction below B_high"

    for i in range(3, 20):
        m.append(_page(f"p{i}", 5))
    r = m.step_update(2)
    assert r.gc is not None
    assert r.gc.tokens_after <= cfg.get_path("context.b_high")
    assert r.gc.tokens_before > cfg.get_path("context.b_high")


def test_stub_rendering_is_exact_spec_string():
    m = GenerationalContextManager(_cfg())
    m.boot([])
    p = _page("p7", 40)
    m.append(p)
    m.step_update(1)
    stub = p.evict(2)
    assert stub.render() == ("[Evicted Page #p7: p7.py:1-40 ("
                             f"{p.token_length(ResolutionEnum.RAW)} tok) | call restore_page(p7) if needed]")


def test_append_only_prefix_invariance():
    """Gate 2(a): a step that only appends must leave all earlier spans untouched."""
    m = GenerationalContextManager(_cfg(**{"context.b_high": 10 ** 9}))
    m.boot([_page("a", 10)])
    r1 = m.step_update(1)
    spans_before = {s.page_id: (s.start_tok, s.end_tok) for s in r1.table.spans}
    text_before = r1.prompt_text

    m.append(_page("b", 10))
    r2 = m.step_update(2)
    spans_after = {s.page_id: (s.start_tok, s.end_tok) for s in r2.table.spans}
    for pid, span in spans_before.items():
        assert spans_after[pid] == span
    assert r2.prompt_text.startswith(text_before)
    # every previously computed token is served from cache; the denominator is
    # the (larger) new prompt, so the *ratio* is < 1 even with a perfect cache
    prev_len = sum(e - s for s, e in spans_before.values())
    assert r2.prefix_kv_hit_rate == pytest.approx(prev_len / r2.prompt_tokens, rel=1e-6)


def test_restore_is_byte_exact():
    """Gate 2(b): an evaporated page comes back exactly, in its original slot."""
    m = GenerationalContextManager(_cfg())
    m.boot([_page("a", 5)])
    target = _page("b", 60)
    original = target.render(ResolutionEnum.RAW)
    m.append(target)
    m.step_update(1)
    m.step_update(2)
    while not m.pages["b"].evicted:
        m.append(_page(f"filler_{len(m.eden)}", 8))
        m.step_update(m.step + 1)
        if len(m.pages) > 80:
            pytest.fail("page b never evicted")

    stub_text = m.pages["b"].render()
    assert stub_text.startswith("[Evicted Page #b:")

    restored = m.restore_page("b")
    assert restored == original
    assert m.pages["b"].resolution is ResolutionEnum.RAW
    assert m.pages["b"].render() == original
    # position preserved: b still precedes any later-appended filler
    order = m.old_gen + m.eden
    assert order.index("b") < order.index("filler_3")


def test_promotion_respects_anchor():
    cfg = _cfg(**{"context.prefix_anchor": 0.9, "context.promo_threshold": 0.001,
                  "context.budget": 20000, "context.b_high": 19000, "context.b_low": 18000})
    m = GenerationalContextManager(cfg)
    m.boot([_page("prefix", 100)])
    m.append(_page("mid", 40), ResolutionEnum.POINTER)
    m.append(_page("filler", 300), ResolutionEnum.RAW)
    m.append(_page("tail", 20), ResolutionEnum.POINTER)
    m.step_update(1)
    assert m._last_total > 3000
    m.pages["mid"].last_step_attn = 1.0
    m.pages["tail"].last_step_attn = 1.0
    r = m.step_update(2)
    assert "mid" not in r.promoted, "prefix-region page must not be promoted"
    assert "tail" in r.promoted


def test_prefix_anchor_keeps_kv_hit_high():
    cfg = _cfg(**{"context.prefix_anchor": 0.85, "context.b_high": 900, "context.b_low": 780})
    m = GenerationalContextManager(cfg)
    m.boot([_page("static", 20)])
    rates = []
    for i in range(25):
        m.append(_page(f"p{i}", 6))
        r = m.step_update(i + 1)
        rates.append(r.prefix_kv_hit_rate)
    assert sum(rates) / len(rates) > 0.6
    assert max(m.total_tokens(), 0) <= cfg.get_path("context.b_high")


def test_attention_credit_changes_survivors():
    """Low-attention big pages die first under the same pressure."""
    cfg = _cfg()

    def run(hot_pid: str) -> set[str]:
        m = GenerationalContextManager(cfg)
        m.boot([])
        for pid in ("cold", "hot", "warm"):
            m.append(_page(pid, 12))
        r = m.step_update(1)
        att = np.zeros((4, 2, 1, r.prompt_tokens), dtype=np.float32)
        for span in r.table.spans_of(hot_pid):
            att[..., span.start_tok : span.end_tok] = 1.0
        probe = AttentionProbe().extract_page_credits(att, r.table)
        for i in range(12):
            m.append(_page(f"fill{i}", 10))
            r = m.step_update(2 + i, probe_result=probe if i == 0 else None)
        return {pid for pid, p in m.pages.items() if p.evicted}

    when_hot_attended = run("hot")
    when_cold_attended = run("cold")
    assert "cold" in when_hot_attended, "unattended page must be the first to evaporate"
    assert "hot" not in when_hot_attended, "attended page must survive"
    assert "cold" not in when_cold_attended, "attended page must survive regardless of order"
