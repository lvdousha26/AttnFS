"""Carry physical excerpt space across one collection, never across trajectories."""
import copy
import re
from collections import Counter

from .p2_guard import GuardPage, allocate, excerpt, _BINDING, _EFFECT, _rank
from .p3_tail import compress
from .page import SemanticPage


def reserve(budget, net, n):
    if any(type(x) is not int or x < 0 for x in (budget, net, n)) or not n:
        raise ValueError("Invalid reserve inputs")
    return min(net // 4, budget // 3, max(0, budget - 96 * n))


_NUMBER = re.compile(r"\b\d[\d_]*\b")
_CALL = re.compile(r"^[\w.]+\(")


def _lane(line):
    s = line.strip()
    if _BINDING.search(s) and _NUMBER.search(s):
        return 0
    if s.startswith("class "):
        return 1
    if _EFFECT.match(s):
        return 2
    if _CALL.match(s):
        return 3
    return 4


def select(text, stub, limit, encode):
    """Round-robin source categories, then restore source order within the excerpt."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Invalid excerpt budget")
    lines = text.splitlines()
    lanes = [[] for _ in range(5)]
    for i, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("#"):
            lanes[_lane(line)].append(i)
    lanes[-1].sort(key=lambda i: _rank(lines[i]))
    order = [i for _, _, i in sorted((j, k, i) for k, lane in enumerate(lanes)
                                     for j, i in enumerate(lane))]
    # P2 packs whole lines in the supplied order. Recheck both encodings after sorting.
    packed = excerpt("\n".join(lines[i] for i in order), stub, limit, encode, head=True)
    if not packed:
        return ""
    header, body = packed.split("]\n", 1)
    counts = Counter(body.splitlines())
    chosen = []
    for i in order:
        if counts[lines[i]]:
            chosen.append(i)
            counts[lines[i]] -= 1
    while chosen:
        extra = header + "]\n" + "\n".join(lines[i] for i in sorted(chosen))
        if all(len(encode(s + extra)) - len(encode(s)) <= limit for s in (stub, "\n\n" + stub)):
            return extra
        chosen.pop()
    return ""


def _repack(m, prev, keys, limit, pick, encode, cap, *, allow_empty=False):
    """Tentative edits to this batch only. A failed proposal leaves P3 intact."""
    branch = copy.copy(m)
    branch.pages = m.pages.copy()
    lengths = [prev.spans_of(k)[0].length for k in keys]
    quotas = allocate(lengths, [m.pages[k].attention_sum for k in keys], limit)
    for k, raw, quota in zip(keys, lengths, quotas):
        p = m.pages[k]
        if not p.evicted or p.pinned or p.evict_count != 1:
            return None
        stub = SemanticPage.stub(p).render()
        room = min(quota, raw - len(encode("\n\n" + stub)) - 1)
        extra = pick(p.content["raw"], stub, max(0, room), encode)
        if not allow_empty and not any(s.strip() and not s.lstrip().startswith("#")
                                       for s in extra.splitlines()[2:]):
            return None
        branch.pages[k] = GuardPage(**{**vars(p), "extra": extra})
    view = branch.step_update(m.step, do_gc=False, promote=False, encoder=encode)
    if branch.total_tokens() > m.b_low or view.prompt_tokens > cap:
        return None
    return branch, view, dict(zip(keys, quotas))


class Bank:
    """A credit expires at the next GC, even if another extension replaces it."""
    def __init__(self, policy):
        if policy not in ("bank", "plain", "local", "expire"):
            raise ValueError("Unknown bank policy")
        self.policy = policy
        self.balance = 0
        self.pending = False

    def _reserve(self, m, prev, keys, budget, amount, encode, cap, detail):
        limit = budget - amount
        return limit, _repack(m, prev, keys, limit, excerpt, encode, cap)

    def __call__(self, manager, prev, view, detail, encode, policy, cap):
        if policy != self.policy:
            raise ValueError("Bank policy changed within trajectory")
        m, out = compress(manager, prev, view, detail, encode, "tail", cap)
        t, g = detail["tail"], detail["guard"]
        accepted = t["reason"] == "accepted"
        incoming, pending = self.balance, self.pending
        self.balance, self.pending = 0, accepted
        # Removing tokens earlier already increases current slack. Never add them twice.
        base = min(g["budget"], max(0, g["slack"] - incoming))
        record = detail["bank"] = dict(incoming=incoming, pending=pending, saved=0,
                                       spent=0, expired=incoming, base=base, action="unchanged",
                                       original=g["extra_cost"], original_budget=g["budget"])
        keys = list(g["quotas"])
        if accepted:
            amount = reserve(g["budget"], t["net"], len(keys))
            if not amount or policy == "local":
                return m, out
            limit, proposal = self._reserve(m, prev, keys, g["budget"], amount, encode, cap, detail)
        elif pending and policy == "expire" and base == g["budget"]:
            return m, out
        elif pending and policy != "plain":
            limit = base if policy == "expire" else g["budget"]
            pick = excerpt if policy == "expire" else select
            proposal = _repack(m, prev, keys, limit, pick, encode, cap, allow_empty=policy == "expire")
        else:
            if pending:
                self._account(record, g)
            return m, out

        if proposal is None:
            record["action"] = "fallback"
            if not accepted:
                if policy == "expire":
                    raise ValueError("Cannot enforce reserve expiration")
                self._account(record, g)
            return m, out
        branch, trial, quotas = proposal
        delta = out.prompt_tokens - trial.prompt_tokens
        actual = g["extra_cost"] - delta
        if not 0 <= actual <= limit or trial.prompt_tokens > cap or branch.total_tokens() > m.b_low:
            raise ValueError("Repacked batch exceeds capacity")
        if accepted:
            saved = min(delta, m.total_tokens() - branch.total_tokens())
            if saved <= 0:
                record["action"] = "fallback"
                return m, out
            t["net"] += delta
            self.balance = record["saved"] = saved
            record["action"] = "reserve"
        else:
            record["action"] = "expire" if policy == "expire" else "diversify"
        g.update(budget=limit, extra_cost=actual, quotas=quotas)
        if not accepted:
            self._account(record, g)
        return branch, trial

    @staticmethod
    def _account(record, guard):
        spent = max(0, guard["extra_cost"] - record["base"])
        if spent > record["incoming"]:
            raise ValueError("Repeated reserve spending")
        record.update(spent=spent, expired=record["incoming"] - spent)
