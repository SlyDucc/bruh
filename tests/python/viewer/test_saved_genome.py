"""Check that a saved genome runs with the body, ticks, and pass rates it was trained with."""

import pytest

from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks
from evolutionary_neural_networks.tensors import tree_map
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation
from evolutionary_neural_networks.viewer.saved_genome import load_saved_genome

pytestmark = pytest.mark.xdist_group("world")
STAGE1 = {"vision_rays": True, "vision_range": 12, "eat_cost": 0.02, "physics_ticks": 1, "fluid_flow": True}
SPAWN = {"action": "spawn_agent", "x": 3, "y": 3, "z": 3}


def _save(folder, arguments=None, **widths):
    config = matter_brain_config(**widths)
    genome = tree_map(lambda x: x[0], random_population(GrowingBrain(config), 1, 0))
    metadata = {"gen": 0} if arguments is None else {"gen": 0, "arguments": arguments}
    return save_genome(folder / "genome.npz", genome, config, metadata)


def _sandbox(path, chem, **options):
    return SandboxSimulation(SandboxSimConfig(8, 8, 8, num_agents=2, genome_path=path, **options), chem=chem)


def test_saved_settings_reach_both_viewers(tmp_path, chem) -> None:
    path = _save(tmp_path, {**STAGE1, "inventory_size": 4, "plant_energy": -1.0})
    body = BodyConfig(vision_rays=True, vision_range=12, eat_cost=0.02, inventory_size=4)
    plain = MatterSimulation(MatterSimConfig(8, 8, 8, genome_path=path), chem=chem)
    assert (plain._world_cfg.body, plain._world_cfg.physics_ticks, plain._world_cfg.fluid_flow) == (body, 1, True)
    assert plain.info()["physics_ticks"] == 1
    sandbox = _sandbox(path, chem)
    state = sandbox._state
    plant = chem.names.index("plant")
    assert plain._chem.energy[plant] == state._chem.energy[plant] == -1
    assert chem.energy[plant] == 20
    assert (state._body_cfg, state._fluid_flow) == (body, True)
    assert state._bodies.inv_has.shape[1] == 4
    for change in ({"action": "reset"}, {"action": "preset", "name": "powder_flow"}):
        sandbox.control(change)
        status = sandbox.status()
        assert (status["physics_ticks"], tuple(status["pass_rates"])) == (1, pass_rates_for_ticks(1))


def test_import_wider_inventory_and_step_without_genome(tmp_path, chem) -> None:
    path = _save(tmp_path, {"inventory_size": 4})
    source = _sandbox(path, chem)
    source.control({**SPAWN, "kind": "random"})
    target = _sandbox(None, chem)
    target.import_scene_bytes(source.export_scene_bytes())
    assert target.step_once()
    assert target._state.bodies.inv_has.shape[1] == 4
    target.control({"action": "reset"})
    assert target._state.bodies.inv_has.shape[1] == BodyConfig().inventory_size


def test_explicit_options_win_over_saved_settings(tmp_path, chem) -> None:
    path = _save(tmp_path, STAGE1)
    plain = MatterSimulation(MatterSimConfig(8, 8, 8, physics_ticks=3, genome_path=path), chem=chem)
    assert plain._world_cfg.physics_ticks == 3
    sandbox = _sandbox(path, chem, physics_ticks=2, fluid_flow=False)
    assert sandbox.status()["physics_ticks"] == 2 and not sandbox._state._fluid_flow


def test_genome_without_arguments_keeps_the_defaults(tmp_path) -> None:
    saved = load_saved_genome(_save(tmp_path))
    assert (saved.body, saved.physics_ticks, saved.fluid_flow) == (BodyConfig(), None, None)


def test_unknown_brain_widths_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="no body has 20 scalar inputs and 13 outputs"):
        load_saved_genome(_save(tmp_path, scalar_inputs=20))


def test_communication_genome_steps_beside_a_scripted_agent(tmp_path, chem) -> None:
    path = _save(tmp_path, {"physics_ticks": 1}, scalar_inputs=20, n_outputs=14)
    sandbox = _sandbox(path, chem)
    sandbox.control({**SPAWN, "kind": "genome"})
    sandbox.control({**SPAWN, "kind": "random", "x": 5})
    assert sandbox.step_once()
    assert sandbox._state._bodies.signal.shape[1] == 2
    plain = MatterSimulation(MatterSimConfig(8, 8, 8, num_agents=1, genome_path=path), chem=chem)
    plain.step_once()
    assert plain.status()["step"] == 1


def test_pass_rates_follow_ticks_until_the_page_changes_them(chem) -> None:
    sandbox = SandboxSimulation(SandboxSimConfig(8, 8, 8), chem=chem)
    assert sandbox.status()["pass_rates"] == list(DEFAULT_PASS_RATES)
    for ticks in (1, 2, 4):
        status = sandbox.control({"action": "set", "physics_ticks": ticks})
        assert status["pass_rates"] == list(pass_rates_for_ticks(ticks))
    custom = [3] * len(DEFAULT_PASS_RATES)
    sandbox.control({"action": "passes", "rates": custom})
    assert sandbox.control({"action": "set", "physics_ticks": 1})["pass_rates"] == custom
