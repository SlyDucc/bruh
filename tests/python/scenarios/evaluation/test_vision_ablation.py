"""Contract tests for the 5-mode counterfactual vision ablation utility."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.vision_ablation import (
    ABLATION_MODES,
    _ablation_step,
    _const_sand_far_feature,
    _reduce_mode,
    ablate_observation,
    format_ablation_table,
    run_vision_ablation,
)
from evolutionary_neural_networks.scenarios.scripted import ReactiveForager
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_map

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def _world_with_front_fruit(chem):
    grid = Config(10, 8, 10)
    base = initial_cells(grid, chem)
    mat = as_numpy(base.material).copy()
    mat[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    mat[5, 3, 5] = chem.names.index("fruit")
    cells = base.replace(material=torch.as_tensor(mat, dtype=torch.uint8))
    cfg = WorldConfig(grid=grid, body=BodyConfig(), max_agents=1, physics_ticks=1, fluid_flow=False)
    brain = ReactiveForager()
    state = init_world(cfg, chem, brain, rng.key(0), spawn_pos=np.asarray([[4, 3, 5]], np.int32), cells=cells)
    state = state.replace(bodies=state.bodies.replace(facing=torch.as_tensor([0], dtype=torch.int32)))
    return state, cfg, brain


def test_ablate_observation_modes_transform_only_observations(chem) -> None:
    state, cfg, _ = _world_with_front_fruit(chem)
    # Seed non-zero odor to verify food_as_sand and food_as_air do not leak food odor through channel 7.
    state = state.replace(cells=state.cells.replace(odor=torch.ones_like(state.cells.odor)))
    sand_id = chem.names.index("sand")
    air_id = chem.names.index("air")
    const_far = torch.ones((10,), dtype=torch.float32) * 0.25

    sp_norm, sc_norm, aim_norm = ablate_observation(
        state.cells, state.bodies, chem, cfg.body, 0, sand_id, air_id, const_far
    )
    sp_sand, _, aim_sand = ablate_observation(state.cells, state.bodies, chem, cfg.body, 1, sand_id, air_id, const_far)
    sp_air, _, aim_air = ablate_observation(state.cells, state.bodies, chem, cfg.body, 2, sand_id, air_id, const_far)
    sp_const, _, aim_const = ablate_observation(
        state.cells, state.bodies, chem, cfg.body, 3, sand_id, air_id, const_far
    )
    sp_blind, sc_blind, aim_blind = ablate_observation(
        state.cells, state.bodies, chem, cfg.body, 4, sand_id, air_id, const_far
    )

    assert float(aim_norm[0, 7]) > 0.0
    assert float(aim_sand[0, 7]) == 0.0 and float(aim_air[0, 7]) == 0.0
    assert float(sp_sand[0, :, 7].max()) == 0.0 and float(sp_air[0, :, 7].max()) == 0.0
    assert not np.allclose(np.asarray(aim_norm), np.asarray(aim_sand))
    assert not np.allclose(np.asarray(aim_norm), np.asarray(aim_air))
    assert not np.allclose(np.asarray(aim_sand), np.asarray(aim_air))
    np.testing.assert_allclose(np.asarray(sp_const[:, :27, :]), np.asarray(sp_norm[:, :27, :]))
    np.testing.assert_allclose(np.asarray(sp_const[:, 27:, :]), np.full((1, 27, 10), 0.25, np.float32))
    np.testing.assert_allclose(np.asarray(aim_const), np.asarray(aim_norm))
    np.testing.assert_allclose(np.asarray(sp_blind), 0.0)
    np.testing.assert_allclose(np.asarray(aim_blind), 0.0)
    np.testing.assert_allclose(np.asarray(sc_blind), np.asarray(sc_norm))


@pytest.mark.parametrize("mode", ABLATION_MODES)
def test_meal_does_not_reveal_hidden_material_through_the_retinal_trace(chem, mode):
    state, cfg, _ = _world_with_front_fruit(chem)
    brain = GrowingBrain(matter_brain_config(hidden_max=0, hormones=0))
    genomes = random_population(brain, 1, 3)
    genomes["input_w"].zero_()
    genomes["input_bias"].fill_(1.0)
    # Make the eat command independent of random hidden weights and their width.
    genomes["layer_w"].copy_(torch.eye(brain.n_nodes))
    genomes["log_noise"].fill_(-torch.inf)
    genomes["conn_mask"].fill_(1.0)
    genomes["w0"].zero_()
    genomes["w0"][:, 8] = 1.0
    carry = tree_map(lambda x: x[None], brain.initialize_carry(rng.key(1), None))
    state = state.replace(brain_carry=carry)
    args = (
        ABLATION_MODES.index(mode),
        chem.names.index("sand"),
        chem.names.index("air"),
        _const_sand_far_feature(chem, cfg.body),
    )
    _, _, expected = ablate_observation(state.cells, state.bodies, chem, cfg.body, *args)
    after, (gain, _, _, _) = _ablation_step(state, genomes, chem, brain, cfg, *args)
    assert gain.item() > 0
    torch.testing.assert_close(after.brain_carry["ret_input"], expected)


@pytest.mark.parametrize("mode", ABLATION_MODES)
def test_camera_uses_the_same_disguised_scene_as_the_local_retina(chem, mode):
    color = torch.zeros_like(chem.color)
    color[chem.names.index("fruit"), 0] = 255
    chem = chem.replace(color=color)
    state, cfg, _ = _world_with_front_fruit(chem)
    brain = GrowingBrain(matter_brain_config())
    genomes = random_population(brain, 1, 3)
    genomes["camera_filters"].zero_()
    genomes["camera_filters"][:, 0, 0] = 1.0
    genomes["input_w"].zero_()
    genomes["input_w"][:, 0, 201 + 32] = 1.0
    genomes["layer_w"].copy_(torch.eye(brain.n_nodes))
    carry = tree_map(lambda x: x[None], brain.initialize_carry(rng.key(1), None))
    args = (
        ABLATION_MODES.index(mode),
        chem.names.index("sand"),
        chem.names.index("air"),
        _const_sand_far_feature(chem, cfg.body),
    )
    after, _ = _ablation_step(state.replace(brain_carry=carry), genomes, chem, brain, cfg, *args)
    assert bool(after.brain_carry["last_pre"].any()) == (mode == "normal")


def test_normal_mode_matches_step_world_and_hides_food_for_reactive(chem) -> None:
    cfg = WorldConfig(grid=Config(12, 10, 12), body=BodyConfig(), max_agents=2, physics_ticks=1, fluid_flow=False)
    worlds = EnvironmentMix.from_options("ecosystem")
    brain = ReactiveForager()
    genome = brain.default_params()

    cells = worlds.build(cfg.grid, chem, 31000)
    from evolutionary_neural_networks.brains.genome_io import tile_genome
    from evolutionary_neural_networks.scenarios.evaluation.foraging import spawn_pos

    spw = spawn_pos(cells, chem, 2, "spread", 31000)
    s0 = init_world(cfg, chem, brain, rng.key(31000), spawn_pos=spw, cells=cells)
    tiled = tile_genome(genome, 2)

    ref_food = torch.zeros(2)
    for _ in range(12):
        s0, metrics = step_world(s0, tiled, chem, brain, cfg, rate_tick=s0.tick)
        ref_food += metrics["food_energy_gain"]

    results = run_vision_ablation(brain, genome, chem, cfg, worlds, seeds=(31000,), steps=12, modes=ABLATION_MODES)
    assert set(results) == set(ABLATION_MODES)
    assert results["normal"].mean_food == pytest.approx(float(ref_food.mean()), abs=1e-4)
    assert results["normal"].mean_food > 0.0
    assert results["food_as_air"].mean_food == pytest.approx(0.0, abs=1e-4)
    assert results["blind"].mean_food == pytest.approx(0.0, abs=1e-4)
    assert results["blind"].eat_rate == 0.0
    assert 0.0 <= results["normal"].eat_rate <= 1.0
    table = format_ablation_table(results)
    for mode in ABLATION_MODES:
        assert mode in table


@pytest.fixture(scope="module")
def cli():
    path = ROOT / "experiments" / "analysis" / "vision_ablation.py"
    spec = importlib.util.spec_from_file_location("vision_ablation_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record_runs(cli, monkeypatch) -> dict:
    seen: dict = {}

    def fake_run(brain, _genome, _chem, world_cfg, worlds, **kwargs):
        seen.update(brain=brain, world=world_cfg, body=world_cfg.body, mix=worlds, spawn=kwargs["spawn"])
        return {}

    monkeypatch.setattr(cli, "run_vision_ablation", fake_run)
    return seen


def test_cli_uses_the_settings_saved_with_the_genome(cli, tmp_path, monkeypatch) -> None:
    config = matter_brain_config()
    genome = tree_map(lambda x: x[0], random_population(GrowingBrain(config), 1, 0))
    arguments = {
        "vision_rays": True,
        "vision_range": 12,
        "eat_cost": 0.0,
        "physics_ticks": 1,
        "fluid_flow": True,
        "grid": [12, 10, 12],
        "agents_per_world": 2,
        "environment": "arid,patchwork",
        "region_side": 8,
        "region_biomes": "arid",
        "spawn": "cluster",
    }
    path = str(save_genome(tmp_path / "genome.npz", genome, config, {"arguments": arguments}))
    seen = _record_runs(cli, monkeypatch)
    assert cli.main(["--genome", path]) == 0
    body = BodyConfig(vision_rays=True, vision_range=12, eat_cost=0.0)
    assert seen["world"] == WorldConfig(Config(12, 10, 12), body, max_agents=2, physics_ticks=1, fluid_flow=True)
    assert seen["mix"] == EnvironmentMix.from_options("arid,patchwork", 8, "arid") and seen["spawn"] == "cluster"
    flags = ["--no-vision-rays", "--eat-cost", "0.2", "--physics-ticks", "3", "--no-fluid-flow", "--spawn", "spread"]
    assert cli.main(["--genome", path, *flags]) == 0
    assert (seen["body"].vision_rays, seen["body"].eat_cost, seen["spawn"]) == (False, 0.2, "spread")
    assert (seen["world"].physics_ticks, seen["world"].fluid_flow) == (3, False)


def _saved_world(cli, tmp_path, monkeypatch, config, arguments) -> dict:
    """Return the world settings that the script picks for a fresh genome saved with `arguments`."""
    genome = tree_map(lambda x: x[0], random_population(GrowingBrain(config), 1, 0))
    path = str(save_genome(tmp_path / "genome.npz", genome, config, {"arguments": arguments}))
    seen = _record_runs(cli, monkeypatch)
    assert cli.main(["--genome", path]) == 0
    return seen


def test_cli_uses_the_foraging_world_of_the_lifetime_curriculum(cli, tmp_path, monkeypatch) -> None:
    """The saved Stage 2 grid is the color choice arena, so the ablation takes the foraging grid and biomes."""
    saved = {"curriculum": "lifetime", "grid": [20, 10, 20], "smoke": False, "agents_per_world": 4}
    seen = _saved_world(cli, tmp_path, monkeypatch, matter_brain_config(), saved)
    assert seen["world"].grid == Config(32, 16, 32) and seen["world"].max_agents == 4
    assert seen["mix"] == EnvironmentMix.from_options("arid,ecosystem,forest,highlands,wetland")


def test_cli_names_defaults_and_gives_communication_genomes_two_agents(cli, tmp_path, monkeypatch, capsys) -> None:
    config = dataclasses.replace(matter_brain_config(), scalar_inputs=20, n_outputs=14)
    seen = _saved_world(cli, tmp_path, monkeypatch, config, {"grid": [20, 10, 20], "agents_per_world": None})
    assert seen["world"].max_agents == 2
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("not saved"))
    assert "environment" in line and "grid" not in line and "agents_per_world" not in line


def test_cli_loads_saved_fixture_genome_and_prints_table(cli, capsys, monkeypatch) -> None:
    fixture = ROOT / "tests" / "fixtures" / "runs" / "stage1-face-51acaae" / "best_genome.npz"
    code = cli.main(
        [
            "--genome",
            str(fixture),
            "--grid",
            "12",
            "10",
            "12",
            "--agents-per-world",
            "1",
            "--seeds",
            "1",
            "--steps",
            "4",
            "--physics-ticks",
            "1",
            "--modes",
            "normal",
            "blind",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "normal" in out and "blind" in out
    seen = _record_runs(cli, monkeypatch)
    assert cli.main(["--scripted", "reactive", "--vision-rays", "--vision-range", "20", "--eat-cost", "1.5"]) == 0
    assert isinstance(seen["brain"], ReactiveForager) and seen["brain"]._vision_rays is True
    assert (seen["body"].vision_rays, seen["body"].vision_range, seen["body"].eat_cost) == (
        True,
        20,
        pytest.approx(1.5),
    )
    for bad in (
        ["--scripted", "random", "--vision-range", "0"],
        ["--scripted", "random", "--eat-cost", "-1"],
        ["--scripted", "random", "--eat-cost", "nan"],
    ):
        with pytest.raises(SystemExit):
            cli._parse_args(bad)


def test_run_vision_ablation_validates_inputs(chem) -> None:
    """Unknown modes and empty seed lists raise `ValueError`."""
    cfg = WorldConfig(grid=Config(12, 10, 12), body=BodyConfig(), max_agents=1, physics_ticks=1, fluid_flow=False)
    brain = ReactiveForager()
    genome = brain.default_params()
    with pytest.raises(ValueError, match="unknown ablation modes"):
        run_vision_ablation(brain, genome, chem, cfg, seeds=(0,), steps=5, modes=("normal", "bogus"))
    with pytest.raises(ValueError, match="seeds"):
        run_vision_ablation(brain, genome, chem, cfg, seeds=(), steps=5)


def test_reduction_counts_starved_agents_and_choices_per_living_step() -> None:
    food, alive = [[0.0, 0.5], [0.5, 40.0]], [[10, 0], [30, 40]]
    summary = _reduce_mode("normal", food, alive, [[11, 1], [30, 40]], [[1, 0], [0, 40]])
    assert (summary.mean_food, summary.median_food, summary.zero_food_frac) == (10.25, 0.5, 0.75)
    assert (summary.mean_alive, summary.eat_rate) == (20.0, 0.5)
