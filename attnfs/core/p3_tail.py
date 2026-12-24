"""Optional one-page extension inside a suffix that already needs rebuilding."""
import copy
from math import fsum

from .joint_gc import Candidate, choose
from .p2_guard import BATCH_MAX, protect


def extension(pages: list[Candidate], changed: tuple[str, ...], previous: int, appended: int):
    """No lookahead. The page touching the old right boundary is the only option."""
    if (type(appended) is not int or appended <= 0 or type(previous) is not int or previous <= 0
            or not isinstance(changed, (tuple, list)) or not changed
            or not all(isinstance(k, str) for k in changed) or len(changed) != len(set(changed))):
        raise ValueError("Invalid batch")
    # Reuse P1's span/credit validation; zero demand skips the dynamic program.
    choose(pages, 0, previous, previous)
    pool = {p.pid: p for p in pages}
    if not set(changed) <= pool.keys():
        raise ValueError("Non-candidate ID")
    first = min(pool[k].start for k in changed)
    before = previous - first - sum(pool[k].raw - pool[k].stub for k in changed)
    limit = min(BATCH_MAX, appended // 4)

    def decision(reason, extra=None, after=before):
        return dict(extra=extra, reason=reason, before=before, after=after, limit=limit)

    if before < max(1024, 2 * limit):
        return decision("small")
    tail = max(pages, key=lambda p: p.start)
    if tail.start + tail.raw != previous or tail.pid in changed or tail.start <= first:
        return decision("ineligible")
    mean = fsum(p.credit / len(pages) for p in pages)
    if tail.credit > 2 * mean:
        return decision("hot")
    after = before - tail.raw + tail.stub
    if after + 96 * (len(changed) + 1) > limit:
        return decision("insufficient_room")
    return decision("proposed", tail.pid, after)


def compress(manager, prev, view, detail, encode, policy, cap):
    """Trial the change on a branch. Only a validated branch becomes the next state."""
    if policy not in ("tail", "bare", "roomy"):
        raise ValueError("Unknown tail policy")
    changed = tuple(detail["changed"])
    fresh = view.table.spans_of(manager.eden[-1])[0].length
    info = extension([Candidate(**p) for p in detail["pool"]], changed, prev.length, fresh)
    detail["tail"] = info
    extra = info["extra"]
    if extra is not None:
        page = manager.pages[extra]
        if page.evicted or page.pinned or extra == manager.eden[-1] or extra not in manager.eden:
            raise ValueError("Expected a live, unpinned old page")
        branch = copy.copy(manager)
        branch.pages = manager.pages.copy()
        branch.pages[extra] = copy.copy(page)
        branch.pages[extra].evict(branch.step)
        trial = branch.step_update(branch.step, do_gc=False, promote=False, encoder=encode)
        group = changed + (extra,)
        if view.prompt_tokens - trial.prompt_tokens != info["before"] - info["after"]:
            raise ValueError("Release disagrees with token layout")
        record = {}
        if policy != "bare":
            mode = "fixed" if policy == "roomy" else "guard"
            trial, record = protect(branch, prev, trial, group, encode, mode, cap)
        sufficient = policy == "bare" or all(
            any(s.strip() and not s.lstrip().startswith("#")
                for s in getattr(branch.pages[k], "extra", "").splitlines()[2:])
            for k in group
        )
        net = view.prompt_tokens - trial.prompt_tokens
        if sufficient and net >= 512 and branch.total_tokens() <= branch.b_low and trial.prompt_tokens <= cap:
            if policy == "tail" and info["before"] - net > info["limit"]:
                raise ValueError("Exceeded suffix budget")
            detail["changed"] = group
            if record:
                detail["guard"] = record
            info.update(reason="accepted", net=net)
            return branch, trial
        info.update(reason="fallback", net=0)
    view, detail["guard"] = protect(manager, prev, view, changed, encode, "guard", cap)
    return manager, view
