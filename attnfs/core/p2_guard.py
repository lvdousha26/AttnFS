"""Read-time evidence retention with a bounded shared suffix rebuild."""

from dataclasses import dataclass
import math
import re

from .page import SemanticPage, TombstoneStub

PAGE_MAX = 512
BATCH_MAX = 768


@dataclass
class GuardStub(TombstoneStub):
    extra: str = ""

    def render(self):
        return super().render() + self.extra


@dataclass
class GuardPage(SemanticPage):
    extra: str = ""

    def stub(self):
        return GuardStub(**vars(super().stub()), extra=self.extra)


def allocate(lengths, credits, budget, *, flat=False, uniform=False):
    """Capped proportional allocation, with half the demand prior uniform."""
    n = len(lengths)
    if (n == 0 or n != len(credits) or type(budget) is not int or budget < 0
            or any(type(x) is not int or x <= 0 for x in lengths)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in credits)):
        raise ValueError("Invalid restoration inputs")
    total = sum(credits)
    if not math.isfinite(total):
        raise ValueError("Non-finite credit sum")
    demand = [1 / n if uniform or not total else x / total for x in credits]
    risks = [(1 / n + p) * (1 if flat else length) for p, length in zip(demand, lengths)]
    room = min(budget, n * PAGE_MAX)
    out = [0] * n
    active = list(range(n))
    while room:
        weight = sum(risks[i] for i in active)
        shares = {i: room * risks[i] / weight for i in active}
        saturated = [i for i in active if shares[i] >= PAGE_MAX]
        if saturated:
            for i in saturated:
                out[i] = PAGE_MAX
                active.remove(i)
                room -= PAGE_MAX
            continue
        for i in active:
            out[i] = int(shares[i])
        left = room - sum(out[i] for i in active)
        for i in sorted(active, key=lambda j: out[j] - shares[j])[:left]:
            out[i] += 1
        break
    return out


_BINDING = re.compile(r"(?<![=!<>:])=(?!=)")
_CONSTANT = re.compile(r"""(?:\b(?:True|False|None|\d+)\b|['"])""")
_DECL = re.compile(r"^(?:async\s+def|def|class)\s+")
_EFFECT = re.compile(r"^(?:return|raise|assert|yield)\b")


def _rank(line):
    s = line.strip()
    if s.startswith("#"):
        return 6
    if _BINDING.search(s):
        return 0 if _CONSTANT.search(s) else 2
    if _DECL.match(s):
        return 1
    if _EFFECT.match(s):
        return 3
    return 4 if _CONSTANT.search(s) else 5


def excerpt(text, stub, limit, encode, *, head=False):
    """Keep verbatim lines in source order. The selector never sees the question."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Invalid excerpt budget")
    if not limit:
        return ""
    base = "\n\n" + stub
    header = "\n[Source excerpts]\n"
    lines = text.splitlines()
    order = [i for i, line in enumerate(lines) if line.strip()]
    if not head:
        order.sort(key=lambda i: _rank(lines[i]))
    remaining = limit - len(encode(header))
    picked = []
    for i in order:
        if remaining <= 0:
            break
        cost = len(encode(lines[i] + "\n"))
        if cost <= remaining:
            picked.append(i)
            remaining -= cost
    initial = len(encode(base))
    while picked:
        extra = header + "\n".join(lines[i] for i in sorted(picked))
        if len(encode(base + extra)) - initial <= limit and len(encode(stub + extra)) - len(encode(stub)) <= limit:
            return extra
        picked.pop()
    return ""


def protect(m, before, view, changes, encode, policy, cap):
    """Spend only existing release slack. Never evict an extra page for excerpts."""
    keys = sorted(changes, key=lambda k: before.spans_of(k)[0].start_tok)
    lengths = [before.spans_of(k)[0].length for k in keys]
    pages = [m.pages[k] for k in keys]
    if not all(p.evicted and not p.pinned for p in pages):
        raise ValueError("Only newly evicted old pages may carry excerpts")
    start = before.spans_of(keys[0])[0].start_tok
    end = view.table.spans_of(m.eden[-1])[0].start_tok
    # Old suffix tokens already being rebuilt consume the soft budget first.
    rebuilt = end - start
    appended = view.prompt_tokens - end
    slack = max(0, min(m.b_low - m.total_tokens(), cap - view.prompt_tokens))
    budget = slack if policy == "fixed" else min(slack, max(0, min(BATCH_MAX, appended // 4) - rebuilt))
    quotas = allocate(lengths, [p.attention_sum for p in pages], budget,
                      flat=policy == "flat", uniform=policy == "uniform")
    for k, p, raw, quota in zip(keys, pages, lengths, quotas):
        if isinstance(p, GuardPage):
            # A restored page already carries its frozen excerpt in the stub cost.
            continue
        stub = p.stub().render()
        available = max(0, raw - len(encode("\n\n" + stub)) - 1)
        extra = excerpt(p.content["raw"], stub, min(quota, available), encode, head=policy == "head")
        if extra:
            m.pages[k] = GuardPage(**vars(p), extra=extra)
    result = m.step_update(m.step, do_gc=False, promote=False, encoder=encode)
    extra_cost = result.prompt_tokens - view.prompt_tokens
    if not 0 <= extra_cost <= budget or result.prompt_tokens > cap or (extra_cost and m.total_tokens() > m.b_low):
        raise ValueError("Excerpt violated release or reading budget")
    return result, dict(rebuilt=rebuilt, budget=budget, quotas=dict(zip(keys, quotas)),
                        extra_cost=extra_cost, slack=slack)
