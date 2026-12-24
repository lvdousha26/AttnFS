"""Replay the numerical selection in Figures 2 and 3 without a model."""
import json
from pathlib import Path

from attnfs.core.joint_gc import Candidate
from attnfs.core.p2_guard import allocate
from attnfs.core.p3_tail import extension
from attnfs.stream import initial_batch
from attnfs.utils.logging import RunLogger


def replay():
    row = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    pool = [Candidate(**p) for p in row["pool"]]
    batch = initial_batch(pool, row["need"], row["previous"])
    trial = extension(pool, batch, row["previous"], row["fresh"])
    if trial["reason"] != "proposed":
        raise ValueError("The reference input should propose a tail edit")
    ids = (*batch, trial["extra"])
    pages = {p.pid: p for p in pool}
    # For this read the suffix allowance is tighter than both prompt limits.
    budget = trial["limit"] - trial["after"]
    quotas = allocate([pages[k].raw for k in ids], [pages[k].credit for k in ids], budget)
    return dict(initial=list(batch), trial=trial, budget=budget, quotas=dict(zip(ids, quotas)))


def main():
    log = RunLogger.create("outputs", prefix="read6", mode="offline_replay")
    try:
        result = replay()
        log.trace(dict(type="selection", mode="offline_replay", **result))
        print(json.dumps(result, indent=2))
        print(f"Offline replay saved in {log.root}")
    except Exception as exc:
        log.finish("failed", error=str(exc))
        raise
    log.finish()


if __name__ == "__main__":
    main()
