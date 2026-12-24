"""Lexical loss and synthetic P5 reservations against the untrimmed P3 batch."""

import pytest

from attnfs.core.p3_tail import compress
from attnfs.core.p5_loss import LossBank, critical, loss
from attnfs.core.page import make_page
from attnfs.stream import CAP
from test_p4_bank import HEADER, initial_manager, prepare


@pytest.mark.parametrize("line", [
    "42,", "  -0.75  ", "+.5e-3", "1_024.0_5E+2", "    wait=1.,  # seconds",
    "limit: int = 1_000", "self.scale = -2.5e+03", "class Retry:", "class Retry(Base):",
    "    return self.value", "return(x)", "raise ValueError('bad input')",
])
def test_critical_values_and_behaviour(line):
    assert critical(line) is True


@pytest.mark.parametrize("line", [
    "", " # limit = 5", "# class X:", "enabled = True", "False", "opt = None", "s = '7'",
    "x == 12", "x <= 4", "n = 2 * 3", "n = call(2)", "retry(wait=5)", "bad = 1__2",
    "def run(x=3):", "return", "raise  # reraised", "returned = value", "classify(item)",
])
def test_noncritical_lines(line):
    assert critical(line) is False


def test_loss_counts_missing_occurrences_without_offsetting_gains():
    before = HEADER + "    x = 1\nx = 1\nreturn x\nlog(x)"
    after = HEADER + "return x  \n  x = 1\nx = 2\nclass Added:"
    assert loss(before, after) == 1
    assert loss(after, before) == 2
    assert loss(before, HEADER + "return x\nx = 1\nx = 1") == 0
    assert loss(before, "") == 3
    assert loss(HEADER + "x = 1", HEADER + "x=1") == 1


@pytest.mark.parametrize("policy", ["bank", "tail", "local", "", None])
def test_rejects_unknown_policy(policy):
    with pytest.raises(ValueError):
        LossBank(policy)


def test_policy_cannot_change_within_trajectory():
    bank = LossBank("safe")
    m = initial_manager()
    prev, view, detail = prepare(m, "picked", "next")
    with pytest.raises(ValueError):
        bank(m, prev, view, detail, m.counter.encode, "half", CAP)
    assert bank.balance == 0


@pytest.mark.parametrize("policy, counts, decision, expected_losses", [
    ("safe", (1, 1), "full", [False]),
    ("safe", (1, 21), "half", [True, False]),
    ("safe", (40, 1), "veto", [True, True]),
    ("half", (40, 1), "half", [True]),
])
def test_reservation_decision_and_next_collection(policy, counts, decision, expected_losses):
    m = initial_manager()
    # Every line costs ten characters. Twenty-one bindings fit the half-reserve
    # excerpt, but not the full one. A loss on either page must trigger the guard.
    for key, count in zip(("picked", "tail"), counts):
        raw = "MAX = 123\n" * count + "consume()\n" * (330 - count)
        m.pages[key] = make_page(key, raw)
    encode = m.counter.encode
    m.step_update(m.step, do_gc=False, promote=False, encoder=encode)
    prev, view, detail = prepare(m, "picked", "next")
    ref, original = compress(m, prev, view, detail.copy(), encode, "tail", CAP)
    bank = LossBank(policy)
    result, active = bank(m, prev, view, detail, encode, policy, CAP)
    record = detail["loss"]
    assert record["decision"] == decision
    trials = record["trials"]
    assert [any(t["removed"].values()) for t in trials] == expected_losses
    amount = record["target"]
    assert [t["amount"] for t in trials] == (
        [amount // 2] if policy == "half" else [amount, amount // 2][:len(expected_losses)]
    )
    removed = {k: loss(ref.pages[k].extra, result.pages[k].extra) for k in ("picked", "tail")}
    assert any(removed.values()) == (policy == "half")
    assert active.prompt_ids == result.render(encode)[2]
    assert not m.is_stub("tail") and result.is_stub("tail")
    saved = original.prompt_tokens - active.prompt_tokens
    assert saved == bank.balance == detail["bank"]["saved"]
    if decision == "veto":
        assert saved == 0 and active.prompt_ids == original.prompt_ids
    else:
        assert saved > 0 and removed == trials[-1]["removed"]

    prev, view, detail = prepare(result, "next", "last", slack=260)
    bank(result, prev, view, detail, encode, policy, CAP)
    assert detail["loss"]["decision"] == "none" and detail["loss"]["trials"] == []
    assert detail["bank"]["incoming"] == saved
    assert bank.balance == 0
