"""Reject reservation proposals that discard protected source lines."""
import re
from collections import Counter

from .p4_bank import Bank


_DIGITS = r"[0-9](?:_?[0-9])*"
_DECIMAL = rf"[+-]?(?:{_DIGITS}(?:\.(?:{_DIGITS})?)?|\.{_DIGITS})(?:[eE][+-]?{_DIGITS})?"
_BINDING = re.compile(
    rf"(?:[^\W\d]\w*(?:\.[^\W\d]\w*)*(?:\s*:[^=#]+)?\s*=\s*)?{_DECIMAL}\s*,?\s*(?:#.*)?"
)
_DECLARATION = re.compile(r"class\s+[^\W\d]\w*\s*(?:\(|:|\[)")
_RESULT = re.compile(r"(?:return|raise)\b\s*[^\s#]")


def critical(line):
    """A lexical proxy for directly stated values and behaviour in partial Python files."""
    s = line.strip()
    return bool(_BINDING.fullmatch(s) or _DECLARATION.match(s) or _RESULT.match(s))


def _protected(text):
    return Counter(s.strip() for s in text.splitlines() if critical(s))


def loss(before, after):
    return sum((_protected(before) - _protected(after)).values())


class LossBank(Bank):
    """Compare proposals to the untrimmed P3 batch, before committing any state."""
    def __init__(self, policy):
        if policy not in ("safe", "half"):
            raise ValueError("Unknown loss policy")
        super().__init__("bank")
        self.variant = policy

    def __call__(self, manager, prev, view, detail, encode, policy, cap):
        if policy != self.variant:
            raise ValueError("Loss policy changed within trajectory")
        detail["loss"] = dict(decision="none", trials=[])
        return super().__call__(manager, prev, view, detail, encode, "bank", cap)

    def _reserve(self, m, prev, keys, budget, amount, encode, cap, detail):
        record = detail["loss"]
        record.update(decision="veto", target=amount)
        sizes = (amount, amount // 2) if self.variant == "safe" else (amount // 2,)
        for size in sizes:
            if not size:
                continue
            limit, proposal = super()._reserve(m, prev, keys, budget, size, encode, cap, detail)
            trial = dict(amount=size, feasible=False)
            record["trials"].append(trial)
            if proposal is None:
                continue
            branch, view, _ = proposal
            saved = min(m.table.length - view.prompt_tokens, m.total_tokens() - branch.total_tokens())
            removed = {k: loss(m.pages[k].extra, branch.pages[k].extra) for k in keys}
            trial.update(feasible=saved > 0, removed=removed, saved=saved)
            if saved <= 0 or (self.variant == "safe" and any(removed.values())):
                continue
            record["decision"] = "full" if size == amount else "half"
            return limit, proposal
        return budget, None
