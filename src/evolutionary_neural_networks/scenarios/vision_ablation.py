"""Five-mode counterfactual vision ablation for foraging brains without altering world physics."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents import apply_body_effects, resolve_burial
from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.agents.senses import _mat_table, sense_all
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.step import movement_passes, pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState, init_world
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.foraging_eval import HOLDOUT_SEED_BASE, spawn_pos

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


def _const_sand_far_feature(chem: Chemistry, body_cfg) -> jax.Array:
    """Return one constant `sand` far-view feature vector matching the active sensor channel layout."""
    sand_id = chem.names.index("sand")
    table = _mat_table(chem)
    if getattr(body_cfg, "vision_rays", False):
        tail = jnp.asarray([0.0, 1.0, 1.0 / 6.0, 0.0, 0.0], jnp.float32)
    else:
        tail = jnp.asarray([0.0, 0.5, 0.0, 0.0, 0.0], jnp.float32)
    return jnp.concatenate([table[sand_id], tail])


def ablate_observation(
    cells,
    bodies,
    chem: Chemistry,
    body_cfg,
    mode_id: jax.Array,
    sand_id: int,
    air_id: int,
    const_far_feat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(spatial, scalar, aim_feat)` after applying traced ablation `mode_id`."""
    is_edible = chem.edible[cells.material]
    zero_odor = jnp.zeros_like(cells.odor)
    sand_temp = chem.start_temp[sand_id].astype(cells.temp.dtype)
    air_temp = chem.start_temp[air_id].astype(cells.temp.dtype)
    cells_sand = cells.replace(
        material=jnp.where(is_edible, jnp.uint8(sand_id), cells.material),
        temp=jnp.where(is_edible, sand_temp, cells.temp),
        odor=zero_odor,
    )
    cells_air = cells.replace(
        material=jnp.where(is_edible, jnp.uint8(air_id), cells.material),
        temp=jnp.where(is_edible, air_temp, cells.temp),
        odor=zero_odor,
    )
    sense_cells = jax.lax.cond(
        mode_id == 1,
        lambda: cells_sand,
        lambda: jax.lax.cond(mode_id == 2, lambda: cells_air, lambda: cells),
    )
    spatial, scalar, aim_feat = sense_all(sense_cells, bodies, chem, body_cfg)
    const_far = jnp.broadcast_to(const_far_feat[None, None, :], spatial[:, 27:, :].shape)
    spatial = jnp.where(mode_id == 3, spatial.at[:, 27:, :].set(const_far), spatial)
    spatial = jnp.where(mode_id == 4, jnp.zeros_like(spatial), spatial)
    aim_feat = jnp.where(mode_id == 4, jnp.zeros_like(aim_feat), aim_feat)
    return spatial, scalar, aim_feat


def _freeze_dead_carry(alive: jax.Array, new_carry, old_carry):
    """Hold brain carry state constant for dead agents, matching `matter.world.step`."""

    def freeze(new, old):
        cond = alive.reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(cond, new, old)

    return jax.tree.map(freeze, new_carry, old_carry)


def _ablation_step(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    mode_id: jax.Array,
    sand_id: int,
    air_id: int,
    const_far_feat: jax.Array,
):
    """Run one world step under sensing ablation `mode_id` with unmodified world physics."""
    next_key, act_key, phys_key = jax.random.split(state.key, 3)
    alive = state.bodies.alive
    spatial, scalar, aim_feat = ablate_observation(
        state.cells, state.bodies, chem, config.body, mode_id, sand_id, air_id, const_far_feat
    )
    obs = BrainObs(
        spatial=spatial,
        scalar=scalar,
        aim_features=aim_feat,
        reward_delta=state.last_reward_delta,
        born=jnp.zeros_like(alive),
    )
    actions_out, new_carry_raw = jax.vmap(brain.apply)(genomes, state.brain_carry, obs)
    logits = jnp.where(alive[:, None], actions_out.logits, jnp.zeros_like(actions_out.logits))
    brain_carry = _freeze_dead_carry(alive, new_carry_raw, state.brain_carry)

    energy_before, health_before = state.bodies.energy, state.bodies.health
    resolved = apply_actions(state.cells, state.bodies, logits, chem, config.body, act_key)
    cells_1, bodies_1, expected_cost = resolved[:3]
    raw_eat = jnp.maximum(bodies_1.energy - energy_before + expected_cost, jnp.float32(0.0))
    food_eaten = jnp.where(bodies_1.health < health_before, jnp.float32(0.0), raw_eat)

    rates = pass_rates_for_ticks(config.physics_ticks) if config.use_pass_rates else None
    cells_2 = run_ticks(
        cells_1,
        chem,
        phys_key,
        state.tick,
        config.physics_ticks,
        passes=movement_passes(config.move_capacity),
        rates=rates,
        rate_tick=state.tick,
    )
    bodies_2, crush_dmg = resolve_burial(bodies_1, cells_2, chem, config.body)
    bodies_3, reward_delta = apply_body_effects(
        bodies_2, cells_2, chem, config.body, energy_before, health_before, expected_cost, crush_dmg
    )
    next_state = WorldState(
        cells=cells_2,
        bodies=bodies_3,
        brain_carry=brain_carry,
        last_reward_delta=reward_delta,
        tick=state.tick + jnp.asarray(config.physics_ticks, jnp.int32),
        step=state.step + jnp.asarray(1, jnp.int32),
        key=next_key,
    )
    eat_choice = ((jnp.argmax(logits[:, 7:13], axis=-1) == _INTERACT_EAT) & alive).astype(jnp.float32)
    return next_state, (food_eaten, bodies_3.alive.astype(jnp.float32), alive.astype(jnp.float32), eat_choice)


def _build_seed_states(
    seeds: tuple[int, ...],
    worlds: EnvironmentMix,
    world_cfg: WorldConfig,
    chem: Chemistry,
    brain,
    spawn: str,
) -> WorldState:
    """Stack initial world states across `seeds`."""
    states = []
    for seed in seeds:
        cells = worlds.build(world_cfg.grid, chem, int(seed))
        spawns = spawn_pos(cells, chem, int(world_cfg.max_agents), spawn, int(seed))
        states.append(init_world(world_cfg, chem, brain, jax.random.PRNGKey(int(seed)), spawn_pos=spawns, cells=cells))
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)


def _reduce_mode(mode: str, food, alive, pre_alive, eat_choices) -> AblationSummary:
    """Reduce per-world agent totals into one `AblationSummary`."""
    af = np.asarray(food, dtype=np.float32).reshape(-1)
    aa = np.asarray(alive, dtype=np.float32).reshape(-1)
    ap = np.asarray(pre_alive, dtype=np.float32).reshape(-1)
    ae = np.asarray(eat_choices, dtype=np.float32).reshape(-1)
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
    """Evaluate `genome` across counterfactual sensing modes on unseen worlds with one compiled rollout."""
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
    genomes = tile_genome(genome, int(world_cfg.max_agents))

    def rollout_one(s0: WorldState, mode_id: jax.Array):
        def body(state, _):
            return _ablation_step(state, genomes, chem, brain, world_cfg, mode_id, sand_id, air_id, const_far_feat)

        _, (foods, alives, pre_alives, eats) = jax.lax.scan(body, s0, None, length=int(steps))
        return foods.sum(axis=0), alives.sum(axis=0), pre_alives.sum(axis=0), eats.sum(axis=0)

    rollout_batch = jax.jit(jax.vmap(rollout_one, in_axes=(0, None)))
    states = _build_seed_states(seed_tuple, mix, world_cfg, chem, brain, spawn)
    results: dict[str, AblationSummary] = {}
    for mode in modes:
        food, alive, pre_alive, eats = rollout_batch(states, jnp.int32(_MODE_TO_ID[mode]))
        results[mode] = _reduce_mode(mode, food, alive, pre_alive, eats)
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
