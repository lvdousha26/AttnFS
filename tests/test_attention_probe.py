"""AttentionProbe: shape handling, sink masking, normalisation, drift extraction."""

from __future__ import annotations

import numpy as np
import pytest

from attnfs.core.attention_probe import AttentionProbe
from attnfs.core.page_table import SemanticPageTable


def _table():
    t = SemanticPageTable()
    t.register_page("a", 0, 5)
    t.register_page("b", 5, 25)
    return t.finalize()


def test_masks_sink_tokens():
    """Attention parked on the first S tokens must not earn any page credit."""
    t = _table()
    att = np.zeros((4, 1, 1, 25), dtype=np.float32)
    att[..., :4] = 1.0
    res = AttentionProbe(sink_tokens=4).extract_page_credits(att, t)
    assert sum(res.credits.values()) == pytest.approx(0.0)


def test_normalises_by_span_length():
    t = _table()
    att = np.zeros((1, 1, 1, 25), dtype=np.float32)
    att[..., 5:25] = 1.0  # page b, 20 tokens
    res = AttentionProbe(k_layers=1).extract_page_credits(att, t)
    assert res.credits["b"] == pytest.approx(1.0)  # 20 / 20
    assert res.credits["a"] == pytest.approx(0.0)


def test_accepts_layer_tuple():
    t = _table()
    a = np.zeros((1, 1, 1, 25), dtype=np.float32)
    a[..., 5:] = 1.0  # page b, entirely past the sink window
    res = AttentionProbe().extract_page_credits(tuple(a for _ in range(6)), t)
    assert res.credits["b"] == pytest.approx(4.0)  # last 4 layers, summed


def test_accepts_5d_batched():
    t = _table()
    a = np.zeros((4, 1, 2, 1, 25), dtype=np.float32)
    a[..., 5:] = 1.0
    res = AttentionProbe().extract_page_credits(a, t)
    assert res.credits["b"] == pytest.approx(4.0)


def test_last_k_layers_only():
    t = _table()
    shallow = np.zeros((3, 1, 1, 25), dtype=np.float32)
    shallow[..., :5] = 1.0
    deep = np.zeros((3, 1, 1, 25), dtype=np.float32)
    deep[..., 5:] = 1.0
    res = AttentionProbe(k_layers=3).extract_page_credits(list(shallow) + list(deep), t)
    assert res.credits["b"] == pytest.approx(3.0)  # three layers, summed
    assert res.credits["a"] == pytest.approx(0.0)
    assert res.layers_used == [0, 1, 2]


def test_drift_excludes_zero_weights_and_ranks():
    t = _table()
    att = np.zeros((4, 1, 1, 25), dtype=np.float32)
    att[..., 5] = 0.5
    att[..., 7] = 0.9
    att[..., 9] = 0.1
    res = AttentionProbe(drift_top_k=2).extract_page_credits(att, t)
    pos = [p for p, _w in res.drift["b"]]
    assert pos[0] == 7
    assert len(pos) == 2
    assert all(w > 0 for _p, w in res.drift["b"])


def test_row_slice_uses_only_new_tokens():
    t = _table()
    att = np.zeros((1, 1, 4, 25), dtype=np.float32)
    att[0, 0, 0, :5] = 1.0  # old query rows look at a
    att[0, 0, 3, 5:] = 1.0  # the newest row looks at b
    res = AttentionProbe(k_layers=1).extract_page_credits(att, t, row_slice=slice(-1, None))
    assert res.credits["b"] == pytest.approx(1.0)
    assert res.credits["a"] == pytest.approx(0.0)
    assert res.num_query_tokens == 1


def test_heuristic_mode_is_tagged():
    from attnfs.core.page import make_page

    pages = [make_page("p1", "refresh_token expired session")]
    res = AttentionProbe().extract_page_credits_heuristic(pages, ["refresh_token"])
    assert res.mode == "heuristic"
    assert "p1" in res.credits
