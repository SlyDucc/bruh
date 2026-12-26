"""Exercise an installed Sim binding on the selected JAX backend without the reference checkout."""

import argparse
import hashlib
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import evolutionary_neural_networks as pkg
import sim
from evolutionary_neural_networks.matter.world import WorldConfig, environment
from sim.cells import Cells, Config, initial_cells
from sim.chemistry import compile_catalog
from sim.step import run_tick, run_ticks


def check_ticks(grid, chem, key):
    cells = initial_cells(grid, chem)
    program = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 2)).lower(cells, key)
    assert "sim_ticks" in program.as_text()
    got = program.compile()(cells, key)
    if jax.default_backend() == "cpu":
        # Independent CPU JAX replay at 004bdd89 with the same grid, key and two ticks.
        digest = hashlib.sha256(b"".join(a.tobytes() for a in jax.tree.leaves(got)))
        assert digest.hexdigest() == "392de9d3fc37d74c48bb3778ebb11a4132fbd04350cd6de2fe5fc9fec3e6be24"
    want = run_tick(run_tick(cells, chem, key, 0), chem, key, 1)
    assert jax.tree.structure(got) == jax.tree.structure(want)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def check_agents(grid, chem, key):
    cfg = WorldConfig(grid, max_agents=2, physics_ticks=2)

    def advance(seed):
        state = environment.reset(cfg, chem, seed)
        obs = environment.observe(state, chem, cfg.body)
        motion = jnp.zeros((2, 6), jnp.float32).at[:, 1].set(obs.scalar[:, 0] > 0)
        actions = environment.Actions(motion, jnp.zeros((2,), jnp.uint8), jnp.zeros((2, 1), jnp.float32))
        return environment.step(state, actions, chem, cfg)

    program = jax.jit(advance).lower(key)
    for operation in ("sim_reset", "bruh_observe", "sim_step"):
        assert f"custom_call @{operation}(" in program.as_text()
    frame = program.compile()(key)
    assert frame.bodies.alive.all() and frame.tick == 2
    assert frame.bodies.energy.shape == (2,) and np.isfinite(frame.bodies.energy).all()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path(pkg.__file__).resolve().parent
    physics = Path(sim.__file__).resolve().parent
    frontend = Path(__file__).resolve().parents[1] / "src/evolutionary_neural_networks/web"
    for asset in frontend.rglob("*"):
        if asset.suffix in {".html", ".css", ".js"}:
            installed = root / "web" / asset.relative_to(frontend)
            assert installed.read_bytes() == asset.read_bytes(), installed
    assert (root / "web/matter_viewer.html").is_file()
    assert not (root / "matter/catalog").exists()
    assert import_module("evolutionary_neural_networks.matter.cells").Cells is Cells
    assert import_module("evolutionary_neural_networks.matter.step").run_tick is run_tick
    library = find_spec("sim.libenn_physics")
    assert library and library.origin and Path(library.origin).is_file()
    for rel in ("catalog/land.toml", "catalog/water.toml", "native.py"):
        assert (physics / rel).is_file(), f"Missing physics package data: {rel}"
    chem = compile_catalog()
    assert chem.names
    grid, key = Config(8, 8, 8), jax.random.key(7)
    check_ticks(grid, chem, key)
    check_agents(grid, chem, key)
    print(f"Verified {root} and {physics} with JAX {jax.__version__} on {jax.devices()}")


if __name__ == "__main__":
    main()
