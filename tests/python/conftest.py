"""Pytest setup for the python tests: slow marks, the JAX compile cache, and the duration gate.

Set ENN_TEST_JAX_CACHE=0 to disable the persistent compile cache (cold measurements).
Tests over ENN_TEST_REPORT_SECS (default 10) are written to .cache/test-durations.json
and printed at the end of the run. The gate is report-only by default; set
ENN_TEST_DURATION_GATE=1 or pass --strict-duration to fail non-slow tests over
ENN_TEST_FAIL_SECS (default 30).
"""

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache" / "jax-tests"
REPORT_PATH = ROOT / ".cache" / "test-durations.json"

_durations: dict[str, dict[str, object]] = {}
_violations: list[str] = []


def _env_seconds(name: str, default: float) -> float:
    """Return a positive seconds limit from an environment variable or the default."""
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def _enabled(name: str) -> bool:
    """Return True unless an environment switch variable disables a feature."""
    return os.environ.get(name, "1").strip().lower() not in {"0", "false", "no", "off", ""}


def _flagged(name: str) -> bool:
    """Return True when an environment switch variable explicitly enables a feature."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def report_secs() -> float:
    """Return the seconds threshold above which tests enter the duration report."""
    return _env_seconds("ENN_TEST_REPORT_SECS", 10.0)


def fail_secs() -> float:
    """Return the seconds threshold above which a non-slow test fails the run."""
    return _env_seconds("ENN_TEST_FAIL_SECS", 30.0)


def _setup_jax_cache() -> None:
    """Point JAX at the persistent test compile cache unless it is disabled by env."""
    if not _enabled("ENN_TEST_JAX_CACHE"):
        return
    try:
        import jax
    except ImportError:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(CACHE_DIR))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


_setup_jax_cache()


def _is_slow(item: pytest.Item) -> bool:
    """Return True when a test item carries the slow marker."""
    return "slow" in getattr(item, "keywords", {})


def is_violation(seconds: float, slow: bool, limit: float | None = None) -> bool:
    """Return True when a non-slow test ran longer than the fail limit."""
    return seconds > (fail_secs() if limit is None else limit) and not slow


def gate_failed(seconds: float, slow: bool, strict: bool, limit: float | None = None) -> bool:
    """Return True when the duration gate should fail a test: strict mode, over limit, non-slow."""
    return strict and is_violation(seconds, slow, limit)


def report_rows(durations: dict[str, dict[str, object]] | None = None, limit: float | None = None) -> list[dict]:
    """Return report rows for tests over the report threshold, slowest first."""
    rows = durations if durations is not None else _durations
    threshold = report_secs() if limit is None else limit
    selected = [
        {"id": nodeid, "seconds": round(float(row["seconds"]), 3), "slow": bool(row["slow"])}
        for nodeid, row in rows.items()
        if float(row["seconds"]) > threshold
    ]
    return sorted(selected, key=lambda row: row["seconds"], reverse=True)


def _write_report() -> None:
    """Write the over-threshold duration rows as JSON under the repository cache folder."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report_rows(), indent=2) + "\n", encoding="utf-8")


def _strict_duration(config: pytest.Config) -> bool:
    """Return True when the duration gate fails tests: env flag or --strict-duration."""
    if _flagged("ENN_TEST_DURATION_GATE"):
        return True
    try:
        return bool(config.getoption("--strict-duration"))
    except (ValueError, AttributeError):
        return False


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the --runslow and --strict-duration options for the python tests."""
    parser.addoption("--runslow", action="store_true", help="run tests marked slow")
    parser.addoption(
        "--strict-duration",
        action="store_true",
        help="fail non-slow tests over the duration fail limit (default is report-only)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip slow-marked tests unless --runslow was given."""
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow; run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


def pytest_configure(config: pytest.Config) -> None:
    """Reset the recorded durations at the start of a run."""
    _durations.clear()
    _violations.clear()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Record call durations; in strict mode, fail non-slow tests over the fail limit."""
    report = yield
    if call.when != "call" or report.skipped:
        return report
    slow = _is_slow(item)
    seconds = float(report.duration)
    _durations[item.nodeid] = {"seconds": seconds, "slow": slow}
    if gate_failed(seconds, slow, _strict_duration(item.config)):
        _violations.append(item.nodeid)
        report.outcome = "failed"
        report.sections.append(
            ("duration gate", f"{item.nodeid} took {seconds:.1f}s non-slow (limit {fail_secs():g}s)")
        )
    return report


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write the duration report and print every test over the report threshold."""
    if _durations:
        _write_report()
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    for row in report_rows():
        reporter.write_line(f"[duration] {row['seconds']:.1f}s slow={row['slow']} {row['id']}")
    for nodeid in _violations:
        reporter.write_line(f"[duration-gate] non-slow test over {fail_secs():g}s: {nodeid}")
