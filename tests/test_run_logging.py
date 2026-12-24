"""A finished run must retain its original start timestamp."""

import json

from attnfs.utils import logging


def test_finish_preserves_run_start(tmp_path, monkeypatch):
    log = logging.RunLogger.create(tmp_path, prefix="clock")
    path = log.root / "meta.json"
    started = json.loads(path.read_text(encoding="utf-8"))["started_at"]
    monkeypatch.setattr(logging.time, "strftime", lambda fmt: "later")
    log.finish(status="failed", error="injected")
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final["started_at"] == started
    assert final["status"] == "failed"
