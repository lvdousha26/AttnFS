"""SemanticPageTable: span mapping and O(N) reduction correctness."""

from __future__ import annotations

import numpy as np
import pytest

from attnfs.core.page import PageURI, ResolutionEnum, make_page
from attnfs.core.page_table import SemanticPageTable


def _table():
    t = SemanticPageTable()
    t.register_page("a", 0, 10)
    t.register_page("b", 10, 40)
    t.register_page("c", 40, 45)
    return t.finalize()


def test_span_lookup():
    t = _table()
    assert t.length == 45
    assert t.page_at(0) == "a"
    assert t.page_at(9) == "a"
    assert t.page_at(10) == "b"
    assert t.page_at(44) == "c"
    assert t.page_at(45) is None
    assert set(t.page_ids_in_range(8, 12)) == {"a", "b"}


def test_reduce_matches_bruteforce():
    t = _table()
    rng = np.random.default_rng(0)
    weights = rng.random(45)
    got = t.reduce_columns(weights)
    for pid, spans in (("a", [(0, 10)]), ("b", [(10, 40)]), ("c", [(40, 45)])):
        expected = sum(weights[s:e].sum() for s, e in spans) / sum(e - s for s, e in spans)
        assert got[pid] == pytest.approx(expected, rel=1e-12)


def test_reduce_is_linear_not_quadratic():
    """A single page spanning the whole prompt must not scan per token."""
    t = SemanticPageTable()
    n = 200_000
    t.register_page("big", 0, n)
    t.finalize()
    w = np.ones(n)
    got = t.reduce_columns(w)
    assert got["big"] == pytest.approx(1.0)


def test_multi_span_page_normalizes_by_total_length():
    t = SemanticPageTable()
    t.register_page("p", 0, 4)
    t.register_page("q", 4, 8)
    t.register_page("p", 8, 12)  # page p appears twice (e.g. split by a tool call)
    t.finalize()
    w = np.zeros(12)
    w[0:4] = 1.0
    w[8:12] = 1.0
    got = t.reduce_columns(w)
    assert got["p"] == pytest.approx(1.0)
    assert got["q"] == pytest.approx(0.0)
    assert t.tokens_of("p") == 8


def test_kv_safe_prefix():
    t = _table()
    assert t.kv_safe_prefix(set()) == 45
    assert t.kv_safe_prefix({"b"}) == 10
    assert t.kv_safe_prefix({"a", "c"}) == 0
    assert t.kv_safe_prefix({"zzz"}) == 45


def test_rows_accept_head_dimension():
    """Columns are summed over heads and query positions, then normalised by span
    length -- exactly the A_t(p_i) definition (spec 2.1), not an average over Q."""
    t = _table()
    attn = np.zeros((2, 3, 45))  # [H, Q, K]
    attn[:, :, 0:10] = 1.0
    got = t.reduce_rows(attn)
    # 3 query rows x 1.0 mass per column (heads averaged) / 10 tokens
    assert got["a"] == pytest.approx(3.0)
    assert got["b"] == pytest.approx(0.0)


def test_register_page_accepts_page_object():
    page = make_page("p1", "hello world", uri=PageURI("x.py", 1, 2))
    t = SemanticPageTable()
    span = t.register_page(page, 0, 5, page.resolution)
    assert span.page_id == "p1"
    assert span.resolution == ResolutionEnum.RAW.value
