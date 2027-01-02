"""Measure complete lives on paired ecosystem worlds and save the sampled motor commands for the viewer."""

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments import (
    DEFAULT_ENVIRONMENT,
    ENVIRONMENTS,
    SPAWN_LAYOUTS,
    EnvironmentMix,
    environment_for_seed,
    parse_mix,
)
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.foraging import recording
from evolutionary_neural_networks.scenarios.foraging.outcrops import Outcrops
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS, Agent, play
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, with_plant_energy
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import updated

CONFIG = WorldConfig(Config(*stage1_defaults.GRID), max_agents=2, physics_ticks=stage1_defaults.PHYSICS_TICKS)


def add_world_options(parser, *, mixed=True):
    """Use the same world geometry, placement and clock for fitting, evolution and comparison."""
    if mixed:
        parser.add_argument(
            "--habitat", type=validate_habitat, default=DEFAULT_ENVIRONMENT, help="One habitat or a comma-separated mix"
        )
    else:
        parser.add_argument("--habitat", choices=tuple(ENVIRONMENTS), default=DEFAULT_ENVIRONMENT)
    parser.add_argument("--spawn", choices=SPAWN_LAYOUTS, default="spread", help="Initial agent placement")
    parser.add_argument("--grid", type=int, nargs=3, metavar=("X", "Y", "Z"), default=CONFIG.grid.shape)
    parser.add_argument(
        "--season-steps",
        type=int,
        default=0,
        help="Decisions per full cycle of regional daylight (0 keeps constant light)",
    )


def validate_world(grid, season_steps):
    """Check the geometry and clock before allocating a native batch or creating an output directory."""
    if len(grid) != 3 or any(type(size) is not int for size in grid):
        raise ValueError("Expected three integer grid dimensions")
    Config(*grid)
    if math.prod(grid) > np.iinfo(np.int32).max:
        raise ValueError("Grid cell count exceeds the native index range")
    if type(season_steps) is not int or not 0 <= season_steps * CONFIG.physics_ticks <= np.iinfo(np.int32).max:
        raise ValueError("Expected a nonnegative season length that fits the native physics clock")


def world_args(parser, argv):
    args = parser.parse_args(argv)
    try:
        validate_world(args.grid, args.season_steps)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def validate_habitat(text: str) -> str:
    """Keep the seed-to-habitat mapping stable when reading a saved mix or a command line."""
    if not isinstance(text, str) or not all(name.strip() for name in text.split(",")):
        raise ValueError("Expected a habitat name or a comma-separated list of habitat names")
    return ",".join(parse_mix(text))


def layout_digest(material: torch.Tensor, positions: torch.Tensor) -> np.ndarray:
    """Identify one reset by its material grid and starting coordinates in body order."""
    digest = hashlib.sha256(material.numpy().astype(np.uint8, copy=False).tobytes())
    digest.update(positions.numpy().astype("<i4", copy=False).tobytes())
    return np.frombuffer(digest.digest(), dtype=np.uint8)


@dataclass(frozen=True)
class Ecosystem:
    steps: int
    interval: int
    density: float
    habitat: str = field(default=DEFAULT_ENVIRONMENT, kw_only=True)
    spawn: str = field(default="spread", kw_only=True)
    grid: tuple[int, int, int] = field(default=CONFIG.grid.shape, kw_only=True)
    season_steps: int = field(default=0, kw_only=True)
    inventory_size: int = field(default=CONFIG.body.inventory_size, kw_only=True)
    compacted_soil: bool = field(default=False, kw_only=True)
    subsoil_saturation: float | None = field(default=None, kw_only=True)
    subsoil_width: int | None = field(default=None, kw_only=True)
    outcrop_cover: float = field(default=0.0, kw_only=True)
    caves: bool = field(default=False, kw_only=True)
    embers: int = field(default=0, kw_only=True)

    def __post_init__(self):
        validate_world(self.grid, self.season_steps)
        recording.validate_inventory(self.inventory_size, CONFIG.max_agents)
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "habitat", validate_habitat(self.habitat))
        if self.outcrop_cover or self.caves or self.embers:
            Outcrops.check(self.habitat, self.grid, self.outcrop_cover, self.caves, self.embers)
        if self.subsoil_saturation is not None or self.subsoil_width is not None:
            self._validate_subsoil()
        if self.spawn not in SPAWN_LAYOUTS:
            raise ValueError(f"Unknown spawn layout {self.spawn!r}")

    def _validate_subsoil(self):
        if self.subsoil_saturation is None or not 0 <= self.subsoil_saturation <= 1:
            raise ValueError("Expected subsoil saturation in [0, 1]")
        if self.grid[1] < 6 or set(parse_mix(self.habitat)) - {"wind_plain", "flat_forage", "flat_distractors"}:
            raise ValueError("Subsoil requires a level plain at least six cells high")
        size = self.subsoil_width
        if size is not None and (type(size) is not int or not 1 <= size <= min(self.grid[::2]) - 2):
            raise ValueError("Subsoil width must fit both interior axes")

    @classmethod
    def from_options(cls, args, steps, interval, density):
        return cls(
            steps,
            interval,
            density,
            habitat=args.habitat,
            spawn=args.spawn,
            grid=args.grid,
            season_steps=args.season_steps,
        )

    @property
    def layout(self) -> dict[str, Any]:
        return dict(habitat=self.habitat, spawn=self.spawn, grid=self.grid, season_steps=self.season_steps)

    @property
    def config(self):
        body = replace(CONFIG.body, inventory_size=self.inventory_size)
        return replace(
            CONFIG, body=body, grid=Config(*self.grid), season_ticks=self.season_steps * CONFIG.physics_ticks
        )

    def _environment(self, cfg):
        chem = with_plant_energy(compile_catalog(), PLANT_ENERGY)
        if self.compacted_soil:
            # A hard surface leaves crops and loose building materials intact while closing the shallow pit shortcut.
            soil, rock = chem.names.index("soil"), chem.names.index("rock")
            chem = chem.replace(
                hardness=updated(chem.hardness, soil, chem.hardness[rock]),
                mass=updated(chem.mass, soil, chem.mass[rock]),
            )
        mix = EnvironmentMix.from_options(
            self.habitat,
            extra_food_density=self.density,
            subsoil_saturation=self.subsoil_saturation,
            subsoil_width=self.subsoil_width,
        )
        if self.outcrop_cover or self.embers:
            mix = Outcrops(**vars(mix), cover=self.outcrop_cover, caves=self.caves, embers=self.embers)
        return chem, ForagingEvaluator(chem, cfg, self.steps, mix, self.spawn)

    def worlds(self, agent: Agent, pairs, *, layouts=None):
        cfg = self.config
        if agent.voice is not None:
            cfg = replace(cfg, body=replace(cfg.body, signal_channels=1))
        chem, env = self._environment(cfg)
        for state, seeds, _ in env.world_batches(agent.brain, 1, pairs):
            if layouts is not None:
                materials, positions = state.cells.material.cpu(), state.bodies.pos.cpu()
                layouts.extend(layout_digest(m, p) for m, p in zip(materials, positions, strict=True))
            yield state, seeds, chem, cfg

    def episodes(self, agent: Agent, pairs, epsilon, training, *, layouts=None):
        for state, seeds, chem, cfg in self.worlds(agent, pairs, layouts=layouts):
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
    directory: Path,
    env: Ecosystem,
    actions: dict[str, np.ndarray],
    voice,
    *,
    pairs: list[tuple[int, torch.Tensor]],
    layouts: list[np.ndarray] | None = None,
):
    """Save actions keyed by decimal seed, preserving the evaluation order and original Sim reset keys."""
    if not pairs:
        raise ValueError("Expected at least one recorded world")
    seeds, keys = zip(*pairs, strict=True)
    world_seeds = np.asarray(seeds)
    world_keys = torch.stack(keys).cpu().numpy()
    validate_recording_pairs(actions, world_seeds, world_keys)
    arrays: dict[str, Any] = dict(actions, world_seeds=world_seeds, world_keys=world_keys)
    if env.habitat != DEFAULT_ENVIRONMENT:
        arrays[recording.HABITAT] = env.habitat
    if env.spawn != "spread":
        arrays[recording.SPAWN] = env.spawn
    if env.grid != CONFIG.grid.shape:
        arrays[recording.GRID] = np.asarray(env.grid, dtype=np.int32)
    if env.season_steps:
        arrays[recording.SEASON_STEPS] = env.season_steps
    if env.inventory_size != CONFIG.body.inventory_size:
        arrays[recording.INVENTORY_SIZE] = env.inventory_size
    if env.subsoil_saturation is not None:
        arrays[recording.SUBSOIL_SATURATION] = env.subsoil_saturation
    if env.subsoil_width is not None:
        arrays[recording.SUBSOIL_WIDTH] = env.subsoil_width
    if layouts is not None:
        arrays[recording.LAYOUT_SHA256] = np.stack(layouts)
    if voice is not None:
        arrays[recording.SIGNAL_CHANNELS] = 1
    recording.write_recording(directory, arrays, density=env.density, interval=env.interval)


def _examples(habitats):
    """Keep the original three worlds plus the first appearance of each remaining habitat."""
    keep = np.zeros(len(habitats), dtype=bool)
    keep[:3] = True
    keep[np.unique(habitats, return_index=True)[1]] = True
    return keep


def _join_examples(rows):
    """Batches with no surviving bodies can end early, leaving fewer steps for their dead agents."""
    if len(rows) == 1:
        return rows[0]
    steps = max(row.shape[1] for row in rows)
    joined = np.zeros((sum(len(row) for row in rows), steps, *rows[0].shape[2:]), dtype=rows[0].dtype)
    start = 0
    for row in rows:
        joined[start : start + len(row), : row.shape[1]] = row
        start += len(row)
    return joined


def _save_results(directory, env, seeds, habitats, examples, traces, stats):
    """Report each habitat separately so an aggregate selection score cannot hide regressions on one terrain."""
    trace: dict[str, Any] = {key: _join_examples([row[key] for row in traces]) for key in traces[0]}
    if "," in env.habitat:
        trace["habitats"] = habitats[examples]
        grouped = {}
        for name in dict.fromkeys(env.habitat.split(",")):
            mask = habitats == name
            data = {key: values[mask] for key, values in stats.items()}
            scores = summarize(data, env) if mask.any() else None
            grouped[name] = dict(worlds=int(mask.sum()), scores=scores)
        content = json.dumps(grouped, indent=2, allow_nan=False)
        (directory / "by-habitat.json").write_text(content + "\n")
    np.savez_compressed(directory / "trace.npz", fields=FIELDS, seeds=seeds[examples], **trace)
    np.savez(directory / "scores.npz", seeds=seeds, **stats)


def evaluate(agent, env, pairs, epsilon, directory: Path, *, recording=False, observe=None):
    """Keep per-agent scores and example trajectories for every habitat observed during evaluation."""
    directory.mkdir(parents=True, exist_ok=False)
    chem = compile_catalog(device="cpu")
    best = max(float(chem.energy[chem.names.index(name)]) for name in ("seed", "fruit"))
    mix = parse_mix(env.habitat)
    world_seeds = np.asarray([seed for seed, _ in pairs], dtype=np.int64)
    habitats = np.asarray([environment_for_seed(mix, int(seed)) for seed in world_seeds])
    examples = _examples(habitats)
    all_stats, actions, traces = [], {}, []
    start = 0
    custom_layout = env.habitat != DEFAULT_ENVIRONMENT or env.spawn != "spread" or env.grid != CONFIG.grid.shape
    custom_layout = custom_layout or bool(env.season_steps)
    layouts = [] if recording and custom_layout else None
    for seeds, result in env.episodes(agent, pairs, epsilon, False, layouts=layouts):
        x = result["frames"].cpu().numpy()
        commands = result["actions"].cpu().numpy()
        ears = result.get("heard")
        if observe is not None:
            ears = ears.cpu()
            observe(seeds, x, commands, ears.numpy())
        take = examples[start : start + len(seeds)]
        start += len(seeds)
        if take.any():
            row = dict(frames=x[take], actions=commands[take])
            if ears is not None:
                row["heard"] = ears.cpu().numpy()[take]
            traces.append(row)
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
    _save_results(directory, env, world_seeds, habitats, examples, traces, stats)
    if recording:
        write_recording(directory, env, actions, agent.voice, pairs=pairs, layouts=layouts)
    return summarize(stats, env)
