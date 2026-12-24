"""Regression checks for the public numerical example."""
from examples.read6 import replay


def test_paper_selection():
    result = replay()
    assert result["initial"] == ["tool_3"]
    assert result["trial"] == dict(extra="tool_4", reason="proposed",
                                   before=2694, after=76, limit=469)
    assert result["budget"] == 393
    assert result["quotas"] == {"tool_3": 261, "tool_4": 132}
