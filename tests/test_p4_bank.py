"""Synthetic P4 reservation, excerpt and cross-collection accounting checks."""

from dataclasses import asdict

import pytest

from attnfs.core.gdsf_gc import GenerationalContextManager
from attnfs.core.p4_bank import Bank, reserve, select
from attnfs.core.page import make_page
from attnfs.utils.tokens import HeuristicTokenizer
from attnfs.stream import CAP, candidates


HEADER = "\n[Source excerpts]\n"
SOURCE = """class Retry:
    ATTEMPTS = 3
    def run(self):
        notify('雪')
        if self.failed:
            raise RuntimeError()
        return self.result"""


@pytest.mark.parametrize("budget, net, n, expected", [
    (0, 4096, 1, 0),
    (95, 4096, 1, 0),
    (192, 4096, 2, 0),
    (193, 4096, 2, 1),
    (410, 4096, 2, 136),
    (768, 511, 2, 127),
    (768, 0, 2, 0),
])
def test_reserve_respects_each_ceiling(budget, net, n, expected):
    saved = reserve(budget, net, n)
    assert type(saved) is int and saved == expected


@pytest.mark.parametrize("args", [
    (-1, 512, 1), (512, -1, 1), (512, 512, 0), (512, 512, -1),
    (512.0, 512, 1), (512, 512.0, 1), (512, 512, 1.0),
    (True, 512, 1), (512, False, 1), (512, 512, True),
])
def test_invalid_reservation(args):
    with pytest.raises(ValueError):
        reserve(*args)


@pytest.mark.parametrize("limit", [-1, 2.5, True, None])
def test_invalid_excerpt_limit(limit):
    with pytest.raises(ValueError):
        select(SOURCE, "[stub]", limit, str.encode)


@pytest.mark.parametrize("fused_prefix", ["[stub]", "\n\n[stub]"])
def test_selected_lines_preserve_order_and_fit_both_token_boundaries(fused_prefix):
    # Simulate a fused token that splits when an excerpt follows the stub.
    def encode(text):
        return [0] if text == fused_prefix else list(text.encode())

    source = SOURCE.splitlines()
    for limit in range(len((fused_prefix + HEADER + SOURCE).encode()) + 16):
        extra = select(SOURCE, "[stub]", limit, encode)
        for prefix in ("[stub]", "\n\n[stub]"):
            assert len(encode(prefix + extra)) - len(encode(prefix)) <= limit
        if limit <= len(HEADER):
            assert extra == ""
        if extra:
            assert extra.startswith(HEADER)
            lines = extra[len(HEADER):].splitlines()
            assert lines and lines == [line for line in source if line in lines]
    assert extra == HEADER + SOURCE


def test_tight_budget_includes_multiple_categories_before_a_second_binding():
    text = "A = 1\nB = 2\nC = 3\nrun()\nclass X:\n    return y"
    expected = HEADER + "A = 1\nrun()\nclass X:\n    return y"
    assert select(text, "[stub]", len(expected) + 1, str.encode) == expected


@pytest.mark.parametrize("policy", ["", "tail", "guard", None])
def test_bank_rejects_unknown_policy(policy):
    with pytest.raises(ValueError):
        Bank(policy)


def code(name):
    return "".join(f"{name}_{i} = {i}\n" for i in range(240))


def initial_manager():
    m = GenerationalContextManager({}, counter=HeuristicTokenizer(chars_per_token=1))
    m.boot([make_page("task", "static")], encoder=m.counter.encode)
    pages = [make_page(name, code(name)) for name in ("picked", "tail")]
    m.step_update(1, new_pages=pages, do_gc=False, encoder=m.counter.encode)
    return m


def prepare(m, picked, fresh, slack=None):
    prev = m.table
    pool = [asdict(p) for p in candidates(m, prev)]
    step = m.step + 1
    m.pages[picked].evict(step)
    # With one character per token this fixes the slack without changing watermarks.
    text = code(fresh) if slack is None else "x" * (m.b_low - m.total_tokens() - slack)
    view = m.step_update(step, new_pages=[make_page(fresh, text)], do_gc=False,
                         promote=False, encoder=m.counter.encode)
    return prev, view, dict(changed=(picked,), pool=pool)


def test_policy_mismatch_does_not_modify_the_account():
    bank = Bank("bank")
    m = initial_manager()
    prev, view, detail = prepare(m, "picked", "next")
    with pytest.raises(ValueError):
        bank(m, prev, view, detail, m.counter.encode, "local", CAP)
    assert bank.balance == 0


def collect(bank, policy, m, picked, fresh, slack=None):
    before = bank.balance
    prev, view, detail = prepare(m, picked, fresh, slack)
    result, active = bank(m, prev, view, detail, m.counter.encode, policy, CAP)
    account = detail["bank"]
    for key in ("saved", "incoming", "spent", "expired"):
        assert type(account[key]) is int and account[key] >= 0
    assert before == account["incoming"] == account["spent"] + account["expired"]
    assert bank.balance == account["saved"]
    actual = detail["guard"]["extra_cost"]
    if slack is None:
        # In this character tokenizer, prompt and logical savings coincide.
        assert account["saved"] == account["original"] - actual
    else:
        # Saved space is reflected in physical slack and cannot be added again.
        assert actual <= slack
        assert account["spent"] == max(0, actual - max(0, slack - before))
    assert result.is_stub(picked) and not result.is_stub(fresh)
    assert not result.is_stub("task") and result.total_tokens() <= result.b_low
    assert active.prompt_tokens <= CAP and active.prompt_ids == result.render(m.counter.encode)[2]
    return result, account


@pytest.mark.parametrize("policy", ["bank", "plain", "local", "expire"])
def test_one_collection_balance_only_spends_under_pressure(policy):
    bank = Bank(policy)
    assert bank.balance == 0
    m, first = collect(bank, policy, initial_manager(), "picked", "next")
    assert m.is_stub("tail")
    assert (first["saved"] > 0) == (policy != "local")
    assert Bank(policy).balance == 0
    m, second = collect(bank, policy, m, "next", "final", slack=260)
    assert second["incoming"] == first["saved"]
    assert second["saved"] == 0
    assert (second["spent"] > 0) == (policy in ("bank", "plain"))
    assert bank.balance == 0


def test_unused_balance_expires_instead_of_rolling_forward():
    bank = Bank("bank")
    m, first = collect(bank, "bank", initial_manager(), "picked", "next")
    assert first["saved"] > 0
    m, second = collect(bank, "bank", m, "next", "final", slack=2000)
    assert second["expired"] == first["saved"] and second["spent"] == 0
    assert bank.balance == 0


def test_consecutive_extensions_replace_the_balance():
    bank = Bank("bank")
    m, first = collect(bank, "bank", initial_manager(), "picked", "next")
    m.step_update(m.step + 1, new_pages=[make_page("other", code("other"))],
                  do_gc=False, encoder=m.counter.encode)
    m, second = collect(bank, "bank", m, "next", "final")
    assert m.is_stub("other")
    assert second["expired"] == first["saved"] > 0
    assert second["spent"] == 0
    assert bank.balance == second["saved"] > 0
