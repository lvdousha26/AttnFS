"""Synthetic tests for P2 excerpts, per-page quotas and reversible eviction."""

import pytest

from attnfs.core.p2_guard import GuardPage, allocate, excerpt
from attnfs.core.page import PageURI, SemanticPage, make_page
from attnfs.utils.tokens import HeuristicTokenizer


HEADER = "\n[Source excerpts]\n"


@pytest.mark.parametrize("line", ["MAX_WAIT = 3", "def run(x):", "    wait=15,"])
def test_excerpt_prioritizes_source_lines_while_head_preserves_order(line):
    text = "check(value)\n" + line
    # One ASCII line plus its newline fits. Two lines cannot fit.
    limit = len(HEADER) + 14
    assert excerpt(text, "[stub]", limit, str.encode) == HEADER + line
    assert excerpt(text, "[stub]", limit, str.encode, head=True) == HEADER + "check(value)"


@pytest.mark.parametrize("head", [False, True])
def test_excerpt_uses_actual_chunk_delta_and_never_splits_lines(head):
    stub = "[stub]"
    prefix = "\n\n" + stub
    text = "check(value)\n    B = '雪'\nC = 33333"

    def encode(chunk):
        # A fused stub token splits when the next newline is appended.
        return [0] if chunk == prefix else list(chunk.encode())

    for limit in range(1 + len(encode(prefix + HEADER + text))):
        extra = excerpt(text, stub, limit, encode, head=head)
        assert len(encode(prefix + extra)) - len(encode(prefix)) <= limit
        if extra:
            assert extra.startswith(HEADER)
            kept = extra[len(HEADER):].splitlines()
            assert kept == [line for line in text.splitlines() if line in kept]
        if limit <= 1:
            assert extra == ""
    assert extra == HEADER + text


@pytest.mark.parametrize("limit", [-1, True, 2.5])
def test_excerpt_rejects_invalid_budget(limit):
    with pytest.raises(ValueError):
        excerpt("A = 1", "[stub]", limit, str.encode)


@pytest.mark.parametrize("flat, uniform, expected", [
    (False, False, [50, 90]),
    (True, False, [100, 60]),
    (False, True, [40, 120]),
    (True, True, [80, 80]),
])
def test_allocation_separates_length_and_credit(flat, uniform, expected):
    # The two normalized credits are 3/4 and 1/4, with a 1/2 floor added to each.
    for credits in ([3, 1], [0.75, 0.25]):
        assert allocate([100, 300], credits, sum(expected), flat=flat, uniform=uniform) == expected


def test_zero_credit_keeps_length_weighting_and_redistributes_the_cap():
    assert allocate([100, 300], [0, 0], 160) == [40, 120]
    assert allocate([2000, 1000, 1000], [0, 0, 0], 1200) == [512, 344, 344]


@pytest.mark.parametrize("budget", [0, 1, 17, 513, 1025, 1535, 1536, 2000])
def test_allocations_are_integral_and_exhaust_the_usable_budget(budget):
    quotas = allocate([2000, 500, 300], [0.98, 0.02, 0.0], budget)
    assert len(quotas) == 3
    assert all(type(q) is int and 0 <= q <= 512 for q in quotas)
    assert sum(quotas) == min(budget, 3 * 512)


@pytest.mark.parametrize("lengths, credits, budget", [
    ([], [], 1), ([100], [], 1), ([100], [1, 2], 1),
    ([0], [1], 1), ([-1], [1], 1), ([1.5], [1], 1),
    ([100], [-1], 1), ([100], [float("nan")], 1), ([100], [float("inf")], 1),
    ([100], [1], -1), ([100], [1], 1.5),
])
def test_invalid_allocation_inputs(lengths, credits, budget):
    with pytest.raises(ValueError):
        allocate(lengths, credits, budget)


@pytest.mark.parametrize("extra", ["", HEADER + "    VALUE = '雪'"])
def test_guard_preserves_stub_and_restores_raw_text_exactly(extra):
    raw = "class Demo:\n    VALUE = '雪'\n    private = 42\n"
    base = make_page("tool_7", raw, uri=PageURI("demo.py", 1, 3), kind="tool")
    page = GuardPage(**vars(base), extra=extra)
    counter = HeuristicTokenizer(chars_per_token=1)
    assert isinstance(page, SemanticPage)
    assert page.render() == raw
    for step in (1, 3):
        page.evict(step)
        assert page.evicted
        assert page.render() == base.stub().render() + extra
        assert page.layout_tokens(counter) == counter.count(page.render())
        assert page.restore(step + 1) == raw
        assert not page.evicted and page.render() == raw
        assert page.layout_tokens(counter) == counter.count(raw)
