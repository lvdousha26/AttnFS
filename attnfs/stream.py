"""Inputs and initial selection for the streaming code-reading policies."""

from .core.joint_gc import Candidate, choose

BUDGET = 16384
CAP = BUDGET - 256  # Leave room for the closing question.


def candidates(m, prev):
    result = []
    for p in m._evictable():
        s, = prev.spans_of(p.page_id)
        n = len(m.counter.encode("\n\n" + p.stub().render()))
        if s.length > n:
            result.append(Candidate(p.page_id, s.start_tok, s.length, n, float(p.attention_sum)))
    return result


def initial_batch(pool, need, previous):
    """Use shared rebuild cost as the objective, as in the paper."""
    return choose(pool, need, previous, BUDGET, variant="no_value")
