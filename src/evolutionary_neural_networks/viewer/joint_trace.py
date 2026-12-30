"""Replay saved validation commands only while their physical results agree with the archived trace."""

from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix, spawn_pos
from evolutionary_neural_networks.scenarios.evaluation.foraging import EVAL_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, eval_keys
from evolutionary_neural_networks.scenarios.world.brain_io import decode_actions
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS, SCALAR_INPUTS
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint_catalog
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig
from evolutionary_neural_networks.viewer.replay import _Episode, _Foraging, _living_metrics
from evolutionary_neural_networks.viewer.runs import integer


def _array(archive, name, index, count, width):
    array = archive[name]
    if array.ndim != 4 or array.shape != (count, array.shape[1], CONFIG.max_agents, width):
        raise ValueError(f"Invalid validation {name} shape")
    row = array[index]
    if row.dtype != np.float32 or not np.isfinite(row).all():
        raise ValueError(f"Expected finite float32 validation {name}")
    return torch.from_numpy(row.copy())


def _read(item, index):
    count = item["seeds"]
    with np.load(joint_catalog.trace_path(item), allow_pickle=False) as archive:
        if joint_catalog.trace_seeds(archive, item) != item["world_seeds"]:
            raise ValueError("The validation trace changed during loading")
        frames = _array(archive, "frames", index, count, len(FIELDS))
        commands = _array(archive, "actions", index, count, N_ACTIONS)
        heard = _array(archive, "heard", index, count, 3) if "heard" in archive.files else None
    if len(commands) != len(frames) or (heard is not None and len(heard) != len(frames)):
        raise ValueError("Mismatched validation trace lengths")
    if commands.abs().gt(1).any() or len(frames) > item["steps"]:
        raise ValueError("Invalid commands or episode length in validation trace")
    # A batch can continue well after both bodies in this world die, or contain padding for a shorter batch.
    active = frames[..., FIELDS.index("alive")].bool().any(-1)
    steps = int(active.sum())
    if not steps or not active[:steps].all():
        raise ValueError("Missing or disjoint validation life")
    if steps < item["steps"] and frames[steps - 1, :, FIELDS.index("survived")].bool().any():
        raise ValueError("Validation trace ended before the last life")
    return frames[:steps], decode_actions(commands[:steps]), heard


def _frame(before, after, food, cost, events):
    # The original benchmark identifies plant bites before physics and settles the reward after physics.
    plant = (events[1].energy - before.energy + cost < -0.5) & before.alive
    reward = torch.where(before.alive, after.energy - before.energy, 0.0)
    return torch.stack(
        (
            *before.pos.unbind(-1),
            before.facing,
            before.energy,
            before.health,
            before.alive,
            *events[-1][2:6],
            food,
            after.energy,
            after.health,
            after.alive,
            *after.pos.unbind(-1),
            plant,
            reward,
        ),
        -1,
    )


class RecordedTrace(_Episode[environment.Frame]):
    """Use the benchmark's recorded decisions without evaluating a different checkpoint or policy."""

    def __init__(self, item, index, game):
        index = integer(index, "world", 0, item["seeds"] - 1)
        seed = item["world_seeds"][index]
        options = item["options"]
        with torch.device("cpu"):
            self._frames, self._commands, self._heard = _read(item, index)
            self.limit = len(self._frames)
            self.details = joint_catalog.details(item, index, self.limit)
            cfg = getattr(game, "config", CONFIG)
            config = MatterSimConfig(
                *cfg.grid.shape, num_agents=cfg.max_agents, seed=seed, physics_ticks=cfg.physics_ticks
            )
            super().__init__(config, chem=compile_catalog())
            channels = int(self._heard is not None)
            self._world_cfg = replace(cfg, body=replace(cfg.body, signal_channels=channels))
            self.foraging = _Foraging(self._chem, cfg.max_agents, seed, game.steps, game.interval or None, PLANT_ENERGY)
            self._chem = self.foraging.chem
            mix = EnvironmentMix.from_options(game.habitat, extra_food_density=game.density)
            cells = mix.build(cfg.grid, self._chem, seed)
            positions = spawn_pos(cells, self._chem, cfg.max_agents, layout=game.spawn, seed=seed)
            key = eval_keys(options["key_seed"], options["key_count"])[seed - EVAL_SEED_BASE]
            spawn = torch.as_tensor(positions, dtype=torch.int32)
            self.initial = environment.reset(self._world_cfg, self._chem, key, spawn, cells)
            self._verify_hearing(self.initial, 0)
            self._checked_step(self.initial, 0)
        self.control({"action": "pause"})

    def _verify_hearing(self, state, index):
        if self._heard is None or index == self.limit:
            return
        ears = environment.observe(state, self._chem, self._world_cfg.body).scalar[:, SCALAR_INPUTS:]
        # The CPU and GPU can round nonzero amplitudes differently. Silence must agree exactly.
        if not torch.allclose(ears, self._heard[index], rtol=1e-5, atol=0):
            raise ValueError(f"Validation hearing differs at step {index + 1}")

    def _checked_step(self, state, index):
        assert self.foraging is not None
        actions = environment.Actions(*(part[index] for part in self._commands))
        chem = self.foraging.active(state.step)
        after, food, cost, events = environment.step_with_metrics(
            state, actions, chem, self._world_cfg, record_events=True
        )
        actual = _frame(state.bodies, after.bodies, food, cost, events)
        if not torch.equal(actual, self._frames[index]):
            field = int((actual != self._frames[index]).nonzero()[0, 1])
            raise ValueError(f"Validation {FIELDS[field]} differs at step {index + 1}. Use the original simulator.")
        self._verify_hearing(after, index + 1)
        return after, food

    def _advance(self, state, genomes):
        assert self.foraging is not None
        after, food = self._checked_step(state, self._step)
        self.foraging.update(state.bodies, after.bodies, food)
        return after, _living_metrics(after.bodies)
