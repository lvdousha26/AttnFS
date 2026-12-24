"""Synthetic P3 tail decisions on old prompt spans, without model inference."""

from dataclasses import replace

import pytest

from attnfs.core.joint_gc import Candidate
from attnfs.core.p3_tail import extension


PREFIX = Candidate("prefix", 0, 100, 10, 1)
PICK = Candidate("pick", 100, 1000, 24, 1)
TAIL = Candidate("tail", 1100, 1000, 40, 4)


def check(result, extra, before, after, limit):
    assert isinstance(result["reason"], str) and result["reason"]
    assert result["extra"] == extra
    assert (result["before"], result["after"], result["limit"]) == (before, after, limit)
    if extra is None:
        assert after == before
    else:
        assert result["reason"] == "proposed"


@pytest.mark.parametrize("raw, appended, limit, reason", [
    (999, 1024, 256, "small"),               # 1023 tokens before extension
    (1000, 1024, 256, "proposed"),           # 1024 before, exactly 64 + 2 * 96 after
    (1000, 1023, 255, "insufficient_room"),  # floor division leaves one token too little
    (1511, 4096, 768, "small"),              # one below twice the capped limit
    (1512, 4096, 768, "proposed"),
])
def test_rebuild_threshold_and_budget_boundaries(raw, appended, limit, reason):
    tail = replace(TAIL, raw=raw)
    pages = [tail, PREFIX, PICK]
    original = pages.copy()
    result = extension(pages, ("pick",), tail.start + raw, appended)
    before = 24 + raw
    assert result["reason"] == reason
    accepted = reason == "proposed"
    check(result, "tail" if accepted else None, before, 64 if accepted else before, limit)
    assert pages == original
    assert extension(pages[::-1], ("pick",), tail.start + raw, appended) == result


@pytest.mark.parametrize("credits, accepted", [
    ((0, 0, 0), True),
    ((1, 1, 4), True),      # exactly twice the mean of the entire pool
    ((1, 1, 4.01), False),
])
def test_credit_guard_includes_selected_and_prefix_pages(credits, accepted):
    pages = [replace(p, credit=c) for p, c in zip((PREFIX, PICK, TAIL), credits)]
    result = extension(pages, ("pick",), 2100, 1024)
    check(result, "tail" if accepted else None, 1024, 64 if accepted else 1024, 256)
    if not accepted:
        assert result["reason"] == "hot"


def test_unlisted_stub_after_last_candidate_blocks_extension():
    # The extra 16 tokens still fit the budget but the old tail is not evictable.
    result = extension([PREFIX, PICK, TAIL], ("pick",), 2116, 1200)
    check(result, None, 1040, 1040, 300)
    assert result["reason"] == "ineligible"


def test_selected_tail_does_not_allow_falling_back_to_an_interior_page():
    middle = replace(TAIL, raw=1600, credit=1)
    last = Candidate("last", 2700, 500, 40, 1)
    result = extension([PICK, middle, last], ("pick", "last"), 3200, 2048)
    check(result, None, 1664, 1664, 512)
    assert result["reason"] == "ineligible"


@pytest.mark.parametrize("limit, accepted", [(367, False), (368, True)])
def test_each_selected_page_and_extension_get_a_reservation(limit, accepted):
    middle = Candidate("middle", 1100, 400, 16, 1)
    tail = replace(TAIL, start=1500, raw=1600)
    result = extension([PICK, middle, tail], ("middle", "pick"), 3100, 4 * limit)
    # 24 + 16 + 40 stub tokens and three 96-token reservations.
    check(result, "tail" if accepted else None, 1640, 80 if accepted else 1640, limit)


def test_interior_gap_stays_in_the_shared_rebuild():
    tail = replace(TAIL, start=1180)
    result = extension([PREFIX, tail, PICK], ("pick",), 2180, 1344)
    check(result, "tail", 1104, 144, 336)


@pytest.mark.parametrize("changed", [(), ("missing",), ("pick", "pick"), ("pick", "missing")])
def test_invalid_selection(changed):
    with pytest.raises(ValueError):
        extension([PREFIX, PICK, TAIL], changed, 2100, 1024)


@pytest.mark.parametrize("fields", [
    {"pid": "pick"}, {"pid": ""}, {"start": -1}, {"start": 1099},
    {"raw": 1001}, {"stub": -1}, {"stub": 1000}, {"credit": -1},
    {"credit": float("nan")}, {"credit": float("inf")}, {"credit": True},
])
def test_rejects_invalid_candidates_before_deciding(fields):
    with pytest.raises(ValueError):
        extension([PREFIX, PICK, replace(TAIL, **fields)], ("pick",), 2100, 1024)


@pytest.mark.parametrize("previous, appended", [
    (-1, 1024), (2100.0, 1024), (2100, -1), (2100, 0), (2100, True), (2100, 1024.0),
])
def test_invalid_token_lengths(previous, appended):
    with pytest.raises(ValueError):
        extension([PREFIX, PICK, TAIL], ("pick",), previous, appended)


@pytest.mark.parametrize("valid_line", [True, False])
def test_extension_is_atomic_preserves_prefix_and_can_restore(valid_line):
    from dataclasses import asdict

    from attnfs.core.gdsf_gc import GenerationalContextManager
    from attnfs.core.p3_tail import compress
    from attnfs.core.page import make_page
    from attnfs.utils.tokens import HeuristicTokenizer
    from attnfs.stream import CAP, candidates

    tok = HeuristicTokenizer(chars_per_token=1)
    m = GenerationalContextManager({}, counter=tok)
    m.boot([make_page("task", "static")], encoder=tok.encode)
    raw = ("size = 1024\n" if valid_line else "# ignored\n") * 200
    old = m.step_update(1, new_pages=[make_page("picked", "count = 10\n" * 300),
                                     make_page("tail", raw)], do_gc=False, encoder=tok.encode)
    pool = candidates(m, old.table)
    m.pages["picked"].evict(2)
    bare = m.step_update(2, new_pages=[make_page("new", "z" * 2304)],
                         do_gc=False, encoder=tok.encode)
    detail = dict(changed=("picked",), pool=[asdict(p) for p in pool])
    result, view = compress(m, old.table, bare, detail, tok.encode, "tail", CAP)
    assert result.is_stub("tail") == valid_line and not m.is_stub("tail")
    assert not result.is_stub("new") and not result.is_stub("task")
    assert view.prompt_ids == result.render(tok.encode)[2]
    assert detail["tail"]["reason"] == ("accepted" if valid_line else "fallback")
    if valid_line:
        assert bare.prompt_tokens - view.prompt_tokens >= 512
        assert "size = 1024" in result.pages["tail"].render()
        assert result.restore_page("tail") == raw
    else:
        assert bare.prompt_ids == view.prompt_ids
