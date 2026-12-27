"""Check a bruh installation with PyTorch tensors and the linked Sim library."""

import argparse
import hashlib
from pathlib import Path

import torch

import evolutionary_neural_networks as pkg
from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment, generation, native
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import run_tick, run_ticks
from evolutionary_neural_networks.tensors import tree_leaves


def check_ticks(grid, chem, key):
    cells = initial_cells(grid, chem)
    got = run_ticks(cells, chem, key, 0, 2)
    if key.device.type == "cpu":
        # Preserve the independent two-tick CPU snapshot from revision 004bdd89.
        digest = hashlib.sha256(b"".join(t.view(torch.uint8).numpy().tobytes() for t in tree_leaves(got)))
        assert digest.hexdigest() == "392de9d3fc37d74c48bb3778ebb11a4132fbd04350cd6de2fe5fc9fec3e6be24"
    want = run_tick(run_tick(cells, chem, key, 0), chem, key, 1)
    for a, b in zip(tree_leaves(got), tree_leaves(want), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def check_generation(chem):
    """Exercise the installed preset registry, default world and custom material input."""
    grid = Config(16, 10, 16)
    assert generation.default_environment() in generation.world_presets()
    terrain = generation.generate_world(grid, chem, seed=42)
    material = terrain.cells.material.clone()
    material[4, 3, 5] = chem.names.index("ice")
    custom = generation.generate_world(grid, chem, material=material)
    assert custom.cells.material.device == chem.state.device
    assert torch.equal(custom.cells.material, material)
    torch.testing.assert_close(custom.cells.temp, chem.start_temp[material.long()].bfloat16())


def check_agents(grid, chem, key):
    cfg = WorldConfig(grid, max_agents=2, physics_ticks=2)
    state = environment.reset(cfg, chem, key)
    obs = environment.observe(state, chem, cfg.body)
    motion = torch.zeros(2, 6)
    motion[:, 1] = obs.scalar[:, 0] > 0
    actions = environment.Actions(motion, torch.zeros(2, dtype=torch.uint8), torch.zeros(2, 1))
    frame = environment.step(state, actions, chem, cfg)
    observed, food, cost, _ = environment.step_with_metrics(state, actions, chem, cfg, snapshot=False)
    assert frame.bodies.alive.all() and frame.tick == 2
    assert (food == 0).all() and (cost > 0).all()
    for a, b in zip(tree_leaves(frame), tree_leaves(observed), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="PyTorch device such as cpu, cuda or cuda:1")
    device = torch.device(parser.parse_args().device)
    root = Path(pkg.__file__).resolve().parent
    frontend = Path(__file__).resolve().parents[1] / "src/evolutionary_neural_networks/web"
    for asset in frontend.rglob("*"):
        if asset.suffix in {".html", ".css", ".js"}:
            installed = root / "web" / asset.relative_to(frontend)
            assert installed.read_bytes() == asset.read_bytes(), installed
    assert (root / "web/matter_viewer.html").is_file()
    with device:
        chem = compile_catalog()
        grid, key = Config(8, 8, 8), randomness.key(7)
        check_generation(chem)
        check_ticks(grid, chem, key)
        check_agents(grid, chem, key)
    print(
        f"Verified {root} with PyTorch {torch.__version__} on {device} and Sim {native.replay_settings()['revision']}"
    )


if __name__ == "__main__":
    main()
