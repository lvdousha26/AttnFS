"""Run pytest with the same durable audit trail as the experiments."""

import subprocess
import sys

from attnfs.utils.logging import RunLogger


def main() -> int:
    args = sys.argv[1:] or ["tests"]
    log = RunLogger.create("outputs", prefix="pytest", pytest_args=args)
    print(f"artifacts: {log.root}", flush=True)
    log.trace({"type": "pytest_start", "args": args})
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "pytest", *args],
            capture_output=True, text=True, encoding="utf-8",
        )
    except BaseException as exc:
        log.trace({"type": "pytest_error", "error": repr(exc)})
        log.finish(status="failed", error=repr(exc))
        raise
    for output, stream in ((result.stdout, sys.stdout), (result.stderr, sys.stderr)):
        if output:
            log.log(output.rstrip())
            print(output, file=stream, end="")
    log.trace({"type": "pytest_finish", "exit_code": result.returncode})
    log.finish("failed" if result.returncode else "success", exit_code=result.returncode)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
