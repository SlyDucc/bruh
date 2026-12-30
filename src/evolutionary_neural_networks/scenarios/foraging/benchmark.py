"""Measure complete lives on paired ecosystem worlds and save the sampled motor commands for the viewer."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS, Agent, play
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, with_plant_energy
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

CONFIG = WorldConfig(Config(*stage1_defaults.GRID), max_agents=2, physics_ticks=stage1_defaults.PHYSICS_TICKS)


@dataclass(frozen=True)
class Ecosystem:
    steps: int
    interval: int
    density: float

    def worlds(self, agent: Agent, pairs):
        chem = with_plant_energy(compile_catalog(), PLANT_ENERGY)
        mix = EnvironmentMix.from_options("ecosystem", extra_food_density=self.density)
        cfg = CONFIG if agent.voice is None else replace(CONFIG, body=replace(CONFIG.body, signal_channels=1))
        env = ForagingEvaluator(chem, cfg, self.steps, mix, "spread")
        for state, seeds, _ in env.world_batches(agent.brain, 1, pairs):
            yield state, seeds, chem, cfg

    def episodes(self, agent: Agent, pairs, epsilon, training):
        for state, seeds, chem, cfg in self.worlds(agent, pairs):
            yield (
                seeds,
                play(
                    state,
                    seeds,
                    agent,
                    chem,
                    cfg,
                    steps=self.steps,
                    interval=self.interval,
                    epsilon=epsilon,
                    training=training,
                ),
            )


def measures(frames, interval, best):
    """Include agents with no meal and count only decisions made while alive."""
    x = dict(zip(FIELDS, np.moveaxis(frames, -1, 0), strict=True))
    live = x["alive"] > 0
    energy = np.where(live, x["after_energy"] - x["energy"], 0)
    if not np.array_equal(x["reward"], energy):
        raise ValueError("Step reward differs from the signed energy change")
    meal = live & (x["food"] > 0)
    return dict(
        alive=live.sum(1),
        fed=meal.any(1),
        meals=meal.sum(1),
        plants=x["plant_bite"].sum(1),
        gain=np.where(meal, energy.clip(min=0), 0).sum(1, dtype=float),
        net=energy.sum(1, dtype=float),
        post_meals=meal[:, interval:].sum(1),
        post_best=(meal[:, interval:] & (x["food"][:, interval:] == best)).sum(1),
        reserve=(x["after_energy"][:, interval:] * x["survived"][:, interval:]).sum(1, dtype=float),
    )


def activity(frames, commands, after_material, plant, heard):
    """Separate consumption, digging and relocation. No material identity enters the controller."""
    x = dict(zip(FIELDS, np.moveaxis(frames, -1, 0), strict=True))
    live = x["alive"] > 0
    removed = (x["material"] == plant) & (after_material != plant) & live
    horizontal = (x["x"] != x["end_x"]) | (x["z"] != x["end_z"])
    counts = dict(
        plant_digs=(removed & (commands[..., 11] > 0)).sum(1),
        plant_pushes=(removed & (commands[..., 12] > 0)).sum(1),
        plant_losses=(removed & ((commands[..., 8] > 0) | (commands[..., 11] > 0))).sum(1),
        plant_changes=removed.sum(1),
        horizontal=(horizontal & live).sum(1),
        vertical=((x["y"] != x["end_y"]) & ~horizontal & live).sum(1),
        finished=(x["survived"][:, -1] > 0),
        died_with_energy=(live & (x["survived"] == 0) & (x["after_energy"] > 0)).any(1),
        calls=((commands[..., 6] != 0) & live).sum(1),
    )
    if heard is not None:
        counts["heard"] = ((heard != 0) & live).sum(1)
    return counts


def summarize(stats, env):
    result = {key: float(value.mean()) for key, value in stats.items()}
    result["reserve"] /= (env.steps - env.interval) * CONFIG.body.max_energy
    if env.interval:
        result["higher_value_share"] = float(stats["post_best"].sum() / max(1, stats["post_meals"].sum()))
    for name in (
        "meals",
        "plants",
        "plant_digs",
        "plant_changes",
        "plant_losses",
        "plant_pushes",
        "calls",
        "heard",
        "horizontal",
        "vertical",
    ):
        if name in result:
            result[name + "_rate"] = 1000 * result[name] / max(1, result["alive"])
    if "heard" in stats:
        result["mutual"] = float((stats["heard"] > 0).all(axis=1).mean())
    return result


def validate_recording_pairs(names, seeds, keys):
    """Check the recording index without decompressing any motor commands."""
    count = len(names)
    if not count or seeds.dtype != np.int64 or seeds.shape != (count,):
        raise ValueError("Expected one int64 world_seeds entry per recorded world")
    if keys.dtype != np.int32 or keys.shape != (count, 2):
        raise ValueError("Expected one pair of int32 world_keys values per recorded world")
    if (seeds < 0).any() or (seeds > np.iinfo(np.uint32).max).any():
        raise ValueError("Expected world_seeds in the unsigned 32-bit seed range")
    if set(names) != {str(seed) for seed in seeds}:
        raise ValueError("Expected unique world_seeds matching the recorded action names")


def write_recording(
    directory: Path, env: Ecosystem, actions: dict[str, np.ndarray], voice, *, pairs: list[tuple[int, torch.Tensor]]
):
    """Save actions keyed by decimal seed, preserving the evaluation order and original Sim reset keys."""
    if not pairs:
        raise ValueError("Expected at least one recorded world")
    seeds, keys = zip(*pairs, strict=True)
    world_seeds = np.asarray(seeds)
    world_keys = torch.stack(keys).cpu().numpy()
    validate_recording_pairs(actions, world_seeds, world_keys)
    arrays: dict[str, Any] = dict(
        actions,
        world_seeds=world_seeds,
        world_keys=world_keys,
        plant_energy=PLANT_ENERGY,
        extra_food_density=env.density,
        fruit_decays_to_seed=True,
    )
    if env.interval:
        arrays["food_interval"] = env.interval
    if voice is not None:
        arrays["signal_channels"] = 1
    temp = directory / "recording.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(directory / "foraging-replay.npz")


def evaluate(agent, env, pairs, epsilon, directory: Path, *, recording=False, observe=None):
    """Keep per-agent scores and the first three full traces even when observations change during a life."""
    directory.mkdir(parents=True, exist_ok=False)
    chem = compile_catalog(device="cpu")
    best = max(float(chem.energy[chem.names.index(name)]) for name in ("seed", "fruit"))
    all_stats, actions = [], {}
    for seeds, result in env.episodes(agent, pairs, epsilon, False):
        x = result["frames"].cpu().numpy()
        commands = result["actions"].cpu().numpy()
        ears = result.get("heard")
        if observe is not None:
            ears = ears.cpu()
            observe(seeds, x, commands, ears.numpy())
        if not all_stats:
            extra = {"heard": ears[:3].cpu().numpy()} if ears is not None else {}
            np.savez_compressed(
                directory / "trace.npz", fields=FIELDS, frames=x[:3], seeds=seeds[:3], actions=commands[:3], **extra
            )
        stats = measures(x, env.interval, best)
        heard = ears[..., 0].cpu().numpy() if ears is not None else None
        new_material = result["after_material"].cpu().numpy()
        stats.update(activity(x, commands, new_material, chem.names.index("plant"), heard))
        all_stats.append(stats)
        if recording:
            lengths = x[..., FIELDS.index("alive")].any(2).sum(1)
            for seed, cmd, n in zip(seeds, commands, lengths, strict=True):
                actions[str(seed)] = cmd[:n].copy()
    stats: dict[str, Any] = {k: np.concatenate([v[k] for v in all_stats]) for k in all_stats[0]}
    np.savez(directory / "scores.npz", seeds=[seed for seed, _ in pairs], **stats)
    if recording:
        write_recording(directory, env, actions, agent.voice, pairs=pairs)
    return summarize(stats, env)
