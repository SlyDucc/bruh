"""Pytest setup for the python tests: slow marks, the JAX compile cache, and the duration gate.

Set ENN_TEST_JAX_CACHE=0 to disable the persistent compile cache (cold measurements).
The cache stays at or below ENN_TEST_JAX_CACHE_MAX_BYTES (default 2 GiB).
Tests over ENN_TEST_REPORT_SECS (default 1.0) are written to .cache/test-durations.json
and printed at the end of the run; the gate is report-only unless --strict-duration
(or ENN_TEST_DURATION_GATE=1) fails non-slow tests over ENN_TEST_FAIL_SECS (default 3.0).
On CPU without --runslow, XLA_FLAGS gains test-only -O0 compile flags (opt out with
ENN_TEST_XLA_FAST=0). The session fixtures at the end compile canonical 8x8x8 passes
and worlds lazily on first use, never at collection.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache" / "jax-tests"
REPORT_PATH = ROOT / ".cache" / "test-durations.json"
DEFAULT_CACHE_CAP_BYTES = 2 * 1024**3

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
    """Delete the oldest cache files until the cache fits its byte cap, best effort."""
    limit = cache_cap_bytes() if cap is None else cap
    try:
        files = [path for path in CACHE_DIR.rglob("*") if path.is_file()]
    except OSError:
        return
    entries: list[tuple[float, int, Path]] = []
    total = 0
    for path in files:
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, stat.st_size, path))
        total += stat.st_size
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
    """Append test-only XLA -O0 flags for fast CPU compiles, unless explicitly disabled.

    Enabled only when `--runslow` is absent, ENN_TEST_XLA_FAST is on (default), and
    JAX_PLATFORMS is cpu (the default when unset). Skipped when an optimization level
    flag is already present in XLA_FLAGS. Must run before `_setup_jax_cache` imports jax.
    """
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
    """Point JAX at the persistent test compile cache unless it is disabled by env."""
    if not _enabled("ENN_TEST_JAX_CACHE"):
        return
    try:
        import jax
    except ImportError:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _prune_jax_cache()
    jax.config.update("jax_compilation_cache_dir", str(CACHE_DIR))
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


# --- Canonical session fixtures (brief 372 section 3C): lazy, compiled on first use ---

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
    """Return the jitted canonical wrapper for one pass name, closing over the session chem.

    Passes keep their `(cells, chem, key, phase)` shape; `sense_all` keeps
    `(cells, bodies)` and `apply_actions` keeps `(cells, bodies, logits, key)`, with
    chem and the canonical body config captured here, never traced.
    """
    import jax

    from evolutionary_neural_networks.matter.actions import apply_actions
    from evolutionary_neural_networks.matter.passes.charge import charge_pass
    from evolutionary_neural_networks.matter.passes.fields import fields_pass
    from evolutionary_neural_networks.matter.passes.fire import fire_pass
    from evolutionary_neural_networks.matter.passes.heat import heat_pass
    from evolutionary_neural_networks.matter.passes.life import life_pass
    from evolutionary_neural_networks.matter.passes.move import move_pass
    from evolutionary_neural_networks.matter.passes.react import react_pass
    from evolutionary_neural_networks.matter.passes.support import support_pass
    from evolutionary_neural_networks.matter.senses import sense_all

    body_cfg = CANONICAL_WORLD_CFG.body
    if name == "sense_all":
        return jax.jit(lambda cells, bodies: sense_all(cells, bodies, chem, body_cfg))
    if name == "apply_actions":
        return jax.jit(lambda cells, bodies, logits, key: apply_actions(cells, bodies, logits, chem, body_cfg, key))
    passes = {
        "move": move_pass,
        "support": support_pass,
        "react": react_pass,
        "heat": heat_pass,
        "fire": fire_pass,
        "charge": charge_pass,
        "life": life_pass,
        "fields": fields_pass,
    }
    pass_fn = passes[name]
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
    """Return the small GrowingBrain: 8 hidden slots, 6 init conns, no hormones.

    Spatial defaults (54 cells, 10 channels, 16 scalars, 13 outputs) are kept:
    `sense_all` always emits `(A, 54, 10)`, whatever the grid size.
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

    The real constructor takes a `SandboxSimConfig`; reset it with `reset_state`
    between tests (wiring is the sandbox slice's job, not this fixture's).
    """
    from evolutionary_neural_networks.viewer.sandbox_sim import SandboxSimConfig, SandboxSimulation

    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, num_agents=8, preset="empty", warmup=False)
    return SandboxSimulation(config, chem=chem)
