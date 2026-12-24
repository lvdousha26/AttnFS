"""Select an irreducible set of old pages for one append-only collection."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    """A live, unpinned old page. Both lengths include its chunk separator."""

    pid: str
    start: int
    raw: int
    stub: int
    credit: float


def choose(
    pages: list[Candidate], need: int, previous: int, budget: int, *, variant: str = "joint"
) -> tuple[str, ...]:
    """Return IDs in prompt order, minimizing loss, restore risk and shared rebuild.

    Only previous-prompt spans and previously observed credits enter the decision.
    Equal scores prefer less excess release, then preserving earlier pages.
    """
    if variant not in ("joint", "no_cost", "no_value", "no_restore"):
        raise ValueError("Unknown joint GC variant")
    if (any(type(n) is not int for n in (need, previous, budget))
            or budget <= 0 or not 0 <= previous <= budget or need < 0):
        raise ValueError("Invalid token limits")
    if len(pages) > 27:
        raise ValueError("Joint GC supports at most 27 candidates")
    seen = set()
    for p in pages:
        if not isinstance(p, Candidate) or not isinstance(p.pid, str) or not p.pid.strip() or p.pid in seen:
            raise ValueError("Expected unique non-empty candidate IDs")
        seen.add(p.pid)
        if (any(type(n) is not int for n in (p.start, p.raw, p.stub))
                or p.start < 0 or not 0 <= p.stub < p.raw or p.start + p.raw > previous):
            raise ValueError("Invalid previous-prompt span or stub length")
        if (isinstance(p.credit, bool) or not isinstance(p.credit, (int, float))
                or not math.isfinite(p.credit) or p.credit < 0):
            raise ValueError("Expected finite non-negative credit")

    ordered = sorted(pages, key=lambda p: p.start, reverse=True)
    if any(a.start < b.start + b.raw for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Overlapping candidate spans")
    if need == 0:
        return ()
    remaining = sum(p.raw - p.stub for p in ordered)
    if remaining < need:
        raise ValueError("Insufficient releasable tokens")

    # Float denominators are powers of two. Scale the objective by budget times
    # the total integer credit, so exact ties do not depend on addition order.
    ratios = [p.credit.as_integer_ratio() for p in ordered]
    scale = max(d for _, d in ratios)
    weights = [n * (scale // d) for n, d in ratios]
    if not any(weights):
        weights = [1] * len(ordered)
    weight_sum = sum(weights)

    # Scan right to left. Every extension replaces the earliest changed start,
    # so for each (release, smallest release) only the best additive score and
    # mask matter. There are at most O(len(pages) * need) unfinished states.
    states = {(0, previous): (0, 0)}
    best = None
    for i, (page, weight) in enumerate(zip(ordered, weights)):
        delta = page.raw - page.stub
        remaining -= delta
        charge = 0 if variant == "no_value" else weight * budget
        if variant in ("joint", "no_cost"):
            charge += weight * page.raw
        following = {k: v for k, v in states.items() if k[0] + remaining >= need}
        for (released, smallest), (score, mask) in states.items():
            total = released + delta
            minimum = min(smallest, delta)
            if total + remaining < need or total - minimum >= need:
                continue
            score += charge
            mask |= 1 << i
            if total >= need:
                # Removing the smallest member breaks feasibility, so the
                # completed set is irreducible and no superset can qualify.
                if variant != "no_cost":
                    score += weight_sum * (previous - page.start - total)
                option = (score, total, mask)
                if best is None or option < best:
                    best = option
            else:
                key = (total, minimum)
                if key not in following or (score, mask) < following[key]:
                    following[key] = (score, mask)
        states = following
        if not states:
            break

    if best is None:
        raise RuntimeError("No irreducible set found despite sufficient capacity")
    return tuple(ordered[i].pid for i in reversed(range(len(ordered))) if best[2] & (1 << i))
