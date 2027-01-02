"""Five-mode counterfactual vision ablation for foraging brains without altering world physics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import camera_bank
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE, spawn_pos
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.world import (
    WorldConfig,
    WorldState,
    food_energy_gain,
    init_world,
    resolve_step,
)
from evolutionary_neural_networks.scenarios.world.brain_io import observations
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features
from evolutionary_neural_networks.sim_adapter.agents.senses import material_features, sense_all
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

__all__ = [
    "ABLATION_MODES",
    "AblationSummary",
    "ablate_observation",
    "format_ablation_table",
    "run_vision_ablation",
]

ABLATION_MODES = ("normal", "food_as_sand", "food_as_air", "const_sand_far", "blind")
_MODE_TO_ID = {name: idx for idx, name in enumerate(ABLATION_MODES)}
_INTERACT_EAT = 1


@dataclass(frozen=True)
class AblationSummary:
    """Reduced holdout metrics for one counterfactual vision ablation mode."""

    mode: str
    mean_food: float
    median_food: float
    zero_food_frac: float
    mean_alive: float
    eat_rate: float


def _const_sand_far_feature(chem: Chemistry, body_cfg) -> torch.Tensor:
    """Return one constant `sand` far-view feature vector matching the active sensor channel layout."""
    sand_id = chem.names.index("sand")
    table = material_features(chem)
    if getattr(body_cfg, "vision_rays", False):
        tail = table.new_tensor([0.0, 1.0, 1.0 / 6.0, 0.0, 0.0], dtype=torch.float32)
    else:
        tail = table.new_tensor([0.0, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32)
    return torch.cat([table[sand_id], tail])


def _visible_cells(cells, chem, mode_id, sand_id, air_id):
    if mode_id in (1, 2):
        is_edible = chem.edible[cells.material.long()]
        replacement = sand_id if mode_id == 1 else air_id
        cells = cells.replace(
            material=torch.where(is_edible, replacement, cells.material),
            temp=torch.where(is_edible, chem.start_temp[replacement].to(cells.temp.dtype), cells.temp),
            odor=torch.zeros_like(cells.odor),
        )
    return cells


def ablate_observation(
    cells,
    bodies,
    chem: Chemistry,
    body_cfg,
    mode_id: int,
    sand_id: int,
    air_id: int,
    const_far_feat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(spatial, scalar, aim_feat)` after applying ablation `mode_id`."""
    cells = _visible_cells(cells, chem, mode_id, sand_id, air_id)
    return _senses(cells, bodies, chem, body_cfg, mode_id, const_far_feat)


def _senses(cells, bodies, chem, body_cfg, mode_id, const_far_feat):
    spatial, scalar, aim_feat = sense_all(cells, bodies, chem, body_cfg)
    if mode_id == 3:
        spatial = spatial.clone()
        spatial[..., 27:, :] = const_far_feat
    elif mode_id == 4:
        spatial = torch.zeros_like(spatial)
        aim_feat = torch.zeros_like(aim_feat)
    return spatial, scalar, aim_feat


def _ablation_step(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    mode_id: int,
    sand_id: int,
    air_id: int,
    const_far_feat: torch.Tensor,
):
    """Run one world step under sensing ablation `mode_id` with unmodified world physics."""

    cells = _visible_cells(state.cells, chem, mode_id, sand_id, air_id)
    senses = _senses(cells, state.bodies, chem, config.body, mode_id, const_far_feat)
    filters = camera_bank(genomes, state.brain_carry)
    camera = None
    if filters is not None and mode_id not in (_MODE_TO_ID["const_sand_far"], _MODE_TO_ID["blind"]):
        camera = camera_features(cells, state.bodies, chem, config.body, filters, grid=brain.config.camera_grid)
    obs = observations(senses, state.last_reward_delta, camera)
    alive = state.bodies.alive
    logits, carry = rollout_actions(brain, config.body, genomes, state.brain_carry, obs, alive)
    # A disguised or blind observation must not regain the real color through the next learning trace.
    next_state, food_eaten, _ = resolve_step(
        state,
        logits,
        carry,
        chem,
        config,
        rate_tick=state.tick,
        snapshot=False,
        record_bites=mode_id in (_MODE_TO_ID["normal"], _MODE_TO_ID["const_sand_far"]),
    )
    eat_choice = (logits[..., 7:13].argmax(dim=-1) == _INTERACT_EAT) & alive
    gain = food_energy_gain(state.bodies, next_state.bodies, food_eaten)
    return next_state, (gain, next_state.bodies.alive, alive, eat_choice)


def _build_seed_states(
    seeds: tuple[int, ...],
    worlds: EnvironmentMix,
    world_cfg: WorldConfig,
    chem: Chemistry,
    brain,
    spawn: str,
) -> WorldState:
    cells, spawns, keys = [], [], []
    for seed in seeds:
        world = worlds.build(world_cfg.grid, chem, seed)
        cells.append(world)
        spawns.append(spawn_pos(world, chem, int(world_cfg.max_agents), spawn, seed))
        keys.append(rng.key(seed))
    positions = torch.as_tensor(np.stack(spawns), dtype=torch.int32)
    return init_world(world_cfg, chem, brain, torch.stack(keys), spawn_pos=positions, cells=tree_stack(cells))


def _reduce_mode(mode: str, food, alive, pre_alive, eat_choices) -> AblationSummary:
    af = as_numpy(food, dtype=np.float32).reshape(-1)
    aa = as_numpy(alive, dtype=np.float32).reshape(-1)
    ap = as_numpy(pre_alive, dtype=np.float32).reshape(-1)
    ae = as_numpy(eat_choices, dtype=np.float32).reshape(-1)
    return AblationSummary(
        mode=mode,
        mean_food=float(af.mean()),
        median_food=float(np.median(af)),
        zero_food_frac=float((af < 1.0).mean()),
        mean_alive=float(aa.mean()),
        eat_rate=float(ae.sum() / max(float(ap.sum()), 1.0)),
    )


def run_vision_ablation(
    brain,
    genome,
    chem: Chemistry,
    world_cfg: WorldConfig,
    worlds: EnvironmentMix | None = None,
    *,
    seeds: tuple[int, ...] | list[int] | None = None,
    steps: int = 1000,
    spawn: str = "spread",
    modes: tuple[str, ...] = ABLATION_MODES,
) -> dict[str, AblationSummary]:
    """Evaluate `genome` across counterfactual sensing modes on the same batch of unseen worlds."""
    unknown = [mode for mode in modes if mode not in _MODE_TO_ID]
    if unknown:
        raise ValueError(f"unknown ablation modes {unknown}; choices: {', '.join(ABLATION_MODES)}")
    seed_tuple = (
        tuple(range(HOLDOUT_SEED_BASE, HOLDOUT_SEED_BASE + 8)) if seeds is None else tuple(int(s) for s in seeds)
    )
    if not seed_tuple:
        raise ValueError("seeds must not be empty")
    mix = EnvironmentMix() if worlds is None else worlds
    sand_id = chem.names.index("sand")
    air_id = chem.names.index("air")
    const_far_feat = _const_sand_far_feature(chem, world_cfg.body)
    genomes = single_grouped(genome, int(world_cfg.max_agents), len(seed_tuple))
    initial = _build_seed_states(seed_tuple, mix, world_cfg, chem, brain, spawn)
    results: dict[str, AblationSummary] = {}
    for mode in modes:
        state = initial
        totals = torch.zeros((4, *state.bodies.alive.shape), dtype=torch.float32, device=state.bodies.alive.device)
        for _ in range(int(steps)):
            state, metrics = _ablation_step(
                state, genomes, chem, brain, world_cfg, _MODE_TO_ID[mode], sand_id, air_id, const_far_feat
            )
            totals += torch.stack(metrics)
        results[mode] = _reduce_mode(mode, *as_numpy(totals))
    return results


def format_ablation_table(results: dict[str, AblationSummary]) -> str:
    """Format ablation summaries as a compact text table for CLI logs and reports."""
    lines = ["mode               mean_food   median   zero_food   alive   eat_rate"]
    for summary in results.values():
        lines.append(
            f"{summary.mode:18s} {summary.mean_food:9.2f} {summary.median_food:8.1f} "
            f"{100.0 * summary.zero_food_frac:10.1f}% {summary.mean_alive:7.1f} {100.0 * summary.eat_rate:9.1f}%"
        )
    return "\n".join(lines)
