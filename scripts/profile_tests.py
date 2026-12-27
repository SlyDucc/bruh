"""Profile pytest runs with per-test time and peak memory output.

Run as a script, ``python scripts/profile_tests.py -- <pytest args>``, or load it as a
pytest plugin with ``scripts/`` on PYTHONPATH and ``-p profile_tests``. Rows are written
as JSON lines to $TESTPROF_OUT (default ``testprof.jsonl``) with the fields ``id``, ``s``,
``rss_mb``, ``rss_grow_mb``, and ``peak_mb``.
"""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

_out = None


def _rss_mb() -> float:
    """Return the current resident set size of this process in megabytes."""
    with open("/proc/self/statm") as handle:
        return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def _out_path() -> Path:
    """Return the profile output path (one file per pytest-xdist worker)."""
    path = Path(os.environ.get("TESTPROF_OUT", "testprof.jsonl"))
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    return path.with_name(f"{path.stem}-{worker}{path.suffix}") if worker else path


def pytest_configure(config) -> None:
    """Open the profile output file."""
    global _out
    _out = open(_out_path(), "a", encoding="utf-8")


def pytest_runtest_protocol(item, nextitem):
    """Remember the start time and RSS before a test runs."""
    item._tp = (time.perf_counter(), _rss_mb())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Write one profile row after the teardown report of each test."""
    report = yield
    if call.when != "teardown" or not hasattr(item, "_tp") or _out is None:
        return report
    start, rss_start = item._tp
    row = {
        "id": item.nodeid,
        "s": round(time.perf_counter() - start, 3),
        "rss_mb": round(_rss_mb()),
        "rss_grow_mb": round(_rss_mb() - rss_start),
        "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    _out.write(json.dumps(row) + "\n")
    _out.flush()
    return report


def _child_env() -> dict[str, str]:
    """Return the environment for the profiled pytest child process."""
    env = dict(os.environ)
    env.setdefault("TESTPROF_OUT", "testprof.jsonl")
    entries = [str(SCRIPT_DIR), str(REPO_ROOT / "src")]
    if env.get("PYTHONPATH"):
        entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env


USAGE = (
    "Usage: python scripts/profile_tests.py [--] [pytest args...]\n"
    "Runs pytest with this profiler plugin loaded. Rows are written as JSON lines\n"
    "to $TESTPROF_OUT (default testprof.jsonl). Pass -- before pytest flags that\n"
    "start with a dash pair if needed, for example -- --help for pytest help."
)


def main(argv: list[str] | None = None) -> int:
    """Run pytest with this profiler plugin loaded and return its exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["--help"], ["-h"]):
        print(USAGE)
        return 0
    if args and args[0] == "--":
        args = args[1:]
    command = [sys.executable, "-m", "pytest", "-p", "profile_tests", *args]
    print("profile_tests: running:", " ".join(command), file=sys.stderr)
    return subprocess.call(command, env=_child_env())


if __name__ == "__main__":
    raise SystemExit(main())
