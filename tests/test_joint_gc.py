"""Check the joint selector against enumeration on small, uneven pages."""

from fractions import Fraction
from itertools import combinations

import pytest

from attnfs.core.joint_gc import Candidate, choose


VARIANTS = ("joint", "no_value", "no_cost", "no_restore")


def exhaustive(pages, need, previous, budget, variant):
    """Independent reference using the objective directly and testing each removal."""
    pages = sorted(pages, key=lambda p: p.start)
    credit = sum(Fraction(p.credit) for p in pages)
    options = []
    for size in range(1, len(pages) + 1):
        for group in combinations(pages, size):
            released = sum(p.raw - p.stub for p in group)
            if released < need or any(released - (p.raw - p.stub) >= need for p in group):
                continue
            value = Fraction(0)
            for p in group:
                w = Fraction(p.credit) / credit if credit else Fraction(1, len(pages))
                if variant != "no_value":
                    value += w
                    if variant != "no_restore":
                        value += w * Fraction(p.raw, budget)
            if variant != "no_cost":
                value += Fraction(previous - group[0].start - released, budget)
            options.append((value, released, tuple(p in group for p in pages), tuple(p.pid for p in group)))
    return min(options)[-1]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("credits", [(0, 0, 0, 0, 0, 0), (0.1, 0.2, 0.4, 0.0, 0.1, 0.2)])
def test_matches_exact_search_across_release_targets(variant, credits):
    spans = [(3, 8, 3), (12, 6, 3), (18, 12, 2), (30, 7, 2), (42, 9, 2), (52, 5, 1)]
    pages = [Candidate(str(i), *span, credits[i]) for i, span in enumerate(spans)]
    for need in range(1, 1 + sum(p.raw - p.stub for p in pages)):
        expected = exhaustive(pages, need, 58, 70, variant)
        assert choose(pages[::-1], need, 58, 70, variant=variant) == expected


def test_variants_separate_semantics_restore_and_shared_rebuild():
    pages = [Candidate("first", 0, 20, 2, 10), Candidate("mid", 40, 20, 2, 25),
             Candidate("tail", 80, 20, 2, 65)]
    assert choose(pages, 18, 100, 100) == ("mid",)
    assert choose(pages, 18, 100, 100, variant="no_cost") == ("first",)
    assert choose(pages, 18, 100, 100, variant="no_value") == ("tail",)
    # Exact tie on the two later positions when restore risk is removed.
    assert choose(pages, 18, 100, 100, variant="no_restore") == ("tail",)


def test_equal_length_short_pages_fit_without_enumerating_subsets():
    pages = [Candidate(f"p{i}", 50 + i * 501, 501, 28, 0.0) for i in range(27)]
    original = pages.copy()
    assert choose(pages, 3049, 13577, 16384) == tuple(f"p{i}" for i in range(20, 27))
    assert pages == original


def test_no_value_cannot_delete_extra_pages_to_reduce_rebuild():
    pages = [Candidate("a", 0, 10, 1, 0), Candidate("b", 10, 6, 1, 0)]
    assert choose(pages, 9, 16, 16, variant="no_value") == ("a",)
    assert choose([], 0, 0, 16) == ()
    with pytest.raises(ValueError, match="Insufficient"):
        choose(pages, 15, 16, 16)


@pytest.mark.parametrize("credit", [-1.0, float("inf"), float("nan"), True, "1"])
def test_invalid_credit(credit):
    with pytest.raises(ValueError):
        choose([Candidate("a", 0, 5, 1, credit)], 1, 5, 8)


@pytest.mark.parametrize("other", [
    Candidate("a", 5, 4, 1, 1), Candidate("", 5, 4, 1, 1),
    Candidate("b", 4, 4, 1, 1), Candidate("b", 6, 5, 1, 1),
    Candidate("b", -1, 2, 1, 1), Candidate("b", 5, 4, -1, 1),
    Candidate("b", 5, 4, 4, 1), Candidate("b", 5, 4.0, 2, 1),
])
def test_invalid_candidates(other):
    with pytest.raises(ValueError):
        choose([Candidate("a", 0, 5, 1, 1), other], 1, 10, 10)


@pytest.mark.parametrize("args", [(-1, 1, 1), (True, 1, 1), (0, -1, 1), (0, 3, 2), (0, 0, 0)])
def test_invalid_limits(args):
    with pytest.raises(ValueError):
        choose([], *args)


def test_invalid_variant_and_candidate_limit():
    with pytest.raises(ValueError, match="variant"):
        choose([], 0, 0, 1, variant="oracle")
    with pytest.raises(ValueError, match="27"):
        choose([Candidate(str(i), i, 1, 0, 1) for i in range(28)], 1, 28, 28)
