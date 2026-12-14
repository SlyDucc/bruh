"""Pytest setup for the python tests: slow marks, the JAX compile cache, and the duration gate.

Set ENN_TEST_JAX_CACHE=0 to disable the persistent compile cache (cold measurements).
All xdist workers share one cache directory; JAX locks each entry and evicts by LRU under its cap.
Tests over ENN_TEST_REPORT_SECS (default 1.0) are written to .cache/test-durations.json
and printed at the end of the run; the gate is report-only unless --strict-duration
(or ENN_TEST_DURATION_GATE=1) fails non-slow tests over ENN_TEST_FAIL_SECS (default 3.0).
The default platform is the CPU unless JAX_PLATFORMS is set.
On CPU without --runslow, XLA_FLAGS gains test-only -O0 flags (opt out: ENN_TEST_XLA_FAST=0).
The session fixtures at the end compile canonical 8x8x8 passes and worlds lazily, never at collection.
"""

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # bit-exact tests need the CPU; set JAX_PLATFORMS to opt in to a GPU

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache" / "jax-tests"
REPORT_PATH = ROOT / ".cache" / "test-durations.json"
DEFAULT_CACHE_CAP_BYTES = 2 * 1024**3

_durations: dict[str, dict[str, object]] = {}
_violations: list[str] = []


def _worker() -> str:
    """Return the pytest-xdist worker id (``gw0``, ``gw1``, ...), or empty outside xdist."""
    return os.environ.get("PYTEST_XDIST_WORKER", "")


def _cache_dir() -> Path:
    """Return the one shared JAX cache dir used by the controller and every xdist worker."""
    return CACHE_DIR


def _report_path() -> Path:
    """Return this process's duration report path (per-worker under xdist)."""
    worker = _worker()
    return REPORT_PATH.with_name(f"test-durations-{worker}.json") if worker else REPORT_PATH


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
    return _env_seconds("ENN_TEST_REPORT_SECS", 1.0)


def fail_secs() -> float:
    """Return the seconds threshold above which a non-slow test fails the run."""
    return _env_seconds("ENN_TEST_FAIL_SECS", 3.0)


def cache_cap_bytes() -> int:
    """Return the byte cap for the persistent test compile cache."""
    try:
        value = int(os.environ.get("ENN_TEST_JAX_CACHE_MAX_BYTES", ""))
    except ValueError:
        return DEFAULT_CACHE_CAP_BYTES
    return value if value > 0 else DEFAULT_CACHE_CAP_BYTES


def _prune_jax_cache(cap: int | None = None) -> None:
    """Delete oldest cache files until the cache fits its cap; controller only, workers skip."""
    if _worker():
        return
    limit = cache_cap_bytes() if cap is None else cap
    try:
        files = [path for path in _cache_dir().rglob("*") if path.is_file()]
    except OSError:
        return
    entries: list[tuple[float, int, Path]] = []
    for path in files:
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, stat.st_size, path))
    total = sum(size for _, size, _ in entries)
    excess = total - limit
    for _, size, path in sorted(entries):
        if excess <= 0:
            break
        try:
            path.unlink()
        except OSError:
            continue
        excess -= size


def _setup_xla_fast_compile() -> None:
    """Append test-only XLA -O0 flags for fast CPU compiles unless disabled; runs before jax import."""
    if "--runslow" in sys.argv or not _enabled("ENN_TEST_XLA_FAST"):
        return
    if os.environ.get("JAX_PLATFORMS", "cpu").strip().lower() != "cpu":
        return
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_backend_optimization_level" in flags:
        return
    fast = "--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true"
    os.environ["XLA_FLAGS"] = f"{flags} {fast}".strip()


def _setup_jax_cache() -> None:
    """Point JAX at the shared persistent compile cache unless it is disabled by env."""
    if not _enabled("ENN_TEST_JAX_CACHE"):
        return
    try:
        import jax
    except ImportError:
        return
    try:
        import filelock  # noqa: F401
    except ImportError:
        if _worker():
            raise RuntimeError("filelock required for shared JAX cache under xdist: pip install -e .[dev]") from None
        print("warning: filelock missing; compile cache runs unlocked, pip install -e .[dev]")
        filelock = None
    cache_dir = _cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    _prune_jax_cache()
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    if filelock is not None:
        jax.config.update("jax_compilation_cache_max_size", cache_cap_bytes())
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


_setup_xla_fast_compile()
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
        {"id": n, "seconds": round(float(r["seconds"]), 3), "slow": bool(r["slow"])}
        for n, r in rows.items()
        if float(r["seconds"]) > threshold
    ]
    return sorted(selected, key=lambda row: row["seconds"], reverse=True)


def _write_report() -> None:
    """Write the over-threshold duration rows as JSON under the repository cache folder."""
    path = _report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_rows(), indent=2) + "\n", encoding="utf-8")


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
    parser.addoption("--strict-duration", action="store_true", help="fail non-slow tests over the fail limit")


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


# --- Canonical session fixtures: lazy, compiled on first use ---

CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


def _canonical_constants():
    """Build CANONICAL_GRID and CANONICAL_WORLD_CFG: 8x8x8, 2 agents, 1 tick, pass rates on."""
    from evolutionary_neural_networks.matter.cells import Config
    from evolutionary_neural_networks.matter.world import WorldConfig

    grid = Config(8, 8, 8)
    return grid, WorldConfig(grid=grid, max_agents=2, physics_ticks=1, use_pass_rates=True)


CANONICAL_GRID, CANONICAL_WORLD_CFG = _canonical_constants()


class _GenomeLogitBrain:
    """Stub brain emitting its genome row directly as logits (zeros means noop)."""

    def initialize_carry(self, key, obs):
        """Return a scalar zero carry (pattern from test_world_food_metric.py)."""
        import jax.numpy as jnp

        return jnp.zeros((), jnp.int32)

    def apply(self, genome, carry, obs):
        """Return the genome row as the action logits, carry unchanged."""
        from evolutionary_neural_networks.brains.io import BrainAction

        return BrainAction(logits=genome), carry


def _build_pass_jit(name: str, chem):
    """Return the jitted canonical wrapper for one pass name, closing over the session chem (never traced)."""
    import jax

    from evolutionary_neural_networks.matter.agents.actions import apply_actions
    from evolutionary_neural_networks.matter.agents.senses import sense_all
    from evolutionary_neural_networks.matter.passes.charge import charge_pass
    from evolutionary_neural_networks.matter.passes.fields import fields_pass
    from evolutionary_neural_networks.matter.passes.fire import fire_pass
    from evolutionary_neural_networks.matter.passes.heat import heat_pass
    from evolutionary_neural_networks.matter.passes.life import life_pass
    from evolutionary_neural_networks.matter.passes.move import move_pass
    from evolutionary_neural_networks.matter.passes.react import react_pass
    from evolutionary_neural_networks.matter.passes.support import support_pass

    body_cfg = CANONICAL_WORLD_CFG.body
    if name == "sense_all":
        return jax.jit(lambda cells, bodies: sense_all(cells, bodies, chem, body_cfg))
    if name == "apply_actions":
        return jax.jit(lambda cells, bodies, logits, key: apply_actions(cells, bodies, logits, chem, body_cfg, key))
    names = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")
    fns = (move_pass, support_pass, react_pass, heat_pass, fire_pass, charge_pass, life_pass, fields_pass)
    pass_fn = dict(zip(names, fns, strict=True))[name]
    return jax.jit(lambda cells, key, phase, fn=pass_fn: fn(cells, chem, key, phase))


class _LazyPassJits(dict):
    """Session pass jits by name; each name is built and compiled on first access only."""

    def __init__(self, chem):
        """Store the session chem captured by every pass closure."""
        super().__init__()
        self._chem = chem

    def __missing__(self, name):
        """Build, cache, and return the jitted pass for `name` (KeyError if unknown)."""
        built = _build_pass_jit(name, self._chem)
        self[name] = built
        return built


@pytest.fixture(scope="session")
def chem():
    """Return the shipped catalog compiled once for the whole session."""
    from evolutionary_neural_networks.matter.chemistry import compile_catalog

    return compile_catalog(CATALOG_DIR)


@pytest.fixture(scope="session")
def canonical_brain():
    """Return the small GrowingBrain (8 hidden slots, 6 init conns, no hormones).

    Spatial defaults stay: `sense_all` always emits `(A, 54, 10)` for any grid size.
    """
    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config

    return GrowingBrain(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0))


@pytest.fixture(scope="session")
def canonical_logit_brain():
    """Return the stub brain whose `(2, 13)` genome rows are emitted as logits."""
    return _GenomeLogitBrain()


@pytest.fixture(scope="session")
def canonical_pass_jits(chem):
    """Return the lazy canonical pass jits by name (see `_build_pass_jit` signatures)."""
    return _LazyPassJits(chem)


@pytest.fixture(scope="session")
def canonical_step_world(chem, canonical_brain):
    """Return `jax.jit(step_world)` bound to the canonical config and GrowingBrain."""
    import jax

    from evolutionary_neural_networks.matter.world import step_world

    return jax.jit(lambda state, genomes: step_world(state, genomes, chem, canonical_brain, CANONICAL_WORLD_CFG))


@pytest.fixture(scope="session")
def canonical_step_logit(chem, canonical_logit_brain):
    """Return `jax.jit(step_world)` bound to the canonical config and the logit stub brain."""
    import jax

    from evolutionary_neural_networks.matter.world import step_world

    brain = canonical_logit_brain
    return jax.jit(lambda state, genomes: step_world(state, genomes, chem, brain, CANONICAL_WORLD_CFG))


@pytest.fixture(scope="session")
def canonical_run_tick(chem):
    """Return `jax.jit(run_tick)` with DEFAULT_PASSES and DEFAULT_PASS_RATES captured."""
    import jax

    from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick

    return jax.jit(
        lambda cells, key, tick: run_tick(cells, chem, key, tick, passes=DEFAULT_PASSES, rates=DEFAULT_PASS_RATES)
    )


@pytest.fixture(scope="session")
def canonical_sandbox_sim(chem):
    """Return one paused 8x8x8 SandboxSimulation (8 agents, empty preset, no warmup).

    Reset it with `reset_state` between tests.
    """
    from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, num_agents=8, preset="empty", warmup=False)
    return SandboxSimulation(config, chem=chem)
