"""Exercise the real HF input path, stopping before cache lookup or inference."""

import pytest

from attnfs.core.page_table import SemanticPageTable
from attnfs.engine.hf_hook_backend import HFHookBackend


class ReachedCache(Exception):
    """Carries the exact token IDs passed to the cache boundary."""


class OfflineBackend(HFHookBackend):
    def _load(self):
        self.torch = None

    def prefix_reuse(self, ids):
        raise ReachedCache(ids)


def _table(length):
    table = SemanticPageTable()
    table.register_page("observation", 0, length)
    return table.finalize()


@pytest.mark.parametrize("capture", [True, False])
def test_rejects_left_truncation_before_cache_lookup(capture):
    backend = OfflineBackend(device="cpu", max_prompt_tokens=3)
    with pytest.raises(ValueError) as err:
        backend.run_step("", prompt_ids=[1, 2, 3, 4], page_table=_table(4),
                         capture_attention=capture)
    assert "max_prompt_tokens" in str(err.value)
    assert backend.calls == 0


def test_rejects_page_spans_beyond_prompt():
    backend = OfflineBackend(device="cpu", max_prompt_tokens=4)
    with pytest.raises(ValueError) as err:
        backend.run_step("", prompt_ids=[1, 2, 3], page_table=_table(4))
    assert "page_table" in str(err.value)


@pytest.mark.parametrize("span_length", [2, 3])
def test_at_limit_preserves_full_and_prefix_only_tables(span_length):
    # measure_engine appends tokens after the last registered page.
    backend = OfflineBackend(device="cpu", max_prompt_tokens=3)
    with pytest.raises(ReachedCache) as boundary:
        backend.run_step("", prompt_ids=[1, 2, 3], page_table=_table(span_length))
    assert boundary.value.args[0] == [1, 2, 3]


def test_unpaged_prompt_keeps_legacy_tail_truncation():
    backend = OfflineBackend(device="cpu", max_prompt_tokens=3)
    with pytest.raises(ReachedCache) as boundary:
        backend.run_step("", prompt_ids=[1, 2, 3, 4])
    assert boundary.value.args[0] == [2, 3, 4]
