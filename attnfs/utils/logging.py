"""Run logging.

Every experiment writes to  outputs/runs/<experiment_id>/ :
  meta.json    -- hyperparameters, git-ish fingerprint, host, timings, status
  trace.jsonl  -- append-only per-step records (the paper artifact)
  run.log      -- human readable progression

This satisfies the project rule that a run must be able to answer: when it ran,
with what parameters, for how long, and whether it succeeded.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "value"):  # Enum
        return obj.value
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return repr(obj)


@dataclass
class RunLogger:
    experiment_id: str
    root: Path
    config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter)
    _trace_path: Path | None = None
    _started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"), init=False)

    @classmethod
    def create(cls, outputs_dir: str | Path, prefix: str = "run", config: dict | None = None, **meta) -> "RunLogger":
        stamp = time.strftime("%Y%m%d-%H%M%S")
        eid = f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"
        root = Path(outputs_dir) / "runs" / eid
        root.mkdir(parents=True, exist_ok=True)
        inst = cls(experiment_id=eid, root=root, config=config or {}, meta=meta)
        inst._write_meta(status="running")
        inst.log(f"experiment_id={eid}")
        return inst

    # ---------------------------------------------------------------- paths
    @property
    def trace_path(self) -> Path:
        if self._trace_path is None:
            self._trace_path = self.root / "trace.jsonl"
        return self._trace_path

    # ---------------------------------------------------------------- write
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with open(self.root / "run.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def trace(self, record: dict) -> None:
        with open(self.trace_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_jsonable(record), ensure_ascii=False) + "\n")

    def metric(self, name: str, value: float, **extra) -> None:
        self.trace({"type": "metric", "name": name, "value": value, "t": time.time(), **extra})

    def _write_meta(self, status: str, **extra) -> None:
        payload = {
            "experiment_id": self.experiment_id,
            "status": status,
            "started_at": self._started_at,
            "elapsed_s": round(time.perf_counter() - self._t0, 3),
            "host": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cwd": os.getcwd(),
            "argv": sys.argv,
            "config": _jsonable(self.config),
            "meta": _jsonable(self.meta),
            **extra,
        }
        with open(self.root / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    def finish(self, status: str = "success", **extra) -> Path:
        self._write_meta(status=status, **extra)
        self.log(f"finished status={status} elapsed={time.perf_counter() - self._t0:.2f}s")
        return self.root

    def close(self, **extra) -> Path:
        return self.finish("success", **extra)


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def list_runs(outputs_dir: str | Path) -> list[Path]:
    base = Path(outputs_dir) / "runs"
    if not base.exists():
        return []
    return sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name)


def latest_run(outputs_dir: str | Path) -> Path | None:
    runs = list_runs(outputs_dir)
    return runs[-1] if runs else None
