"""Find a joint policy's validation settings without loading its model weights."""

import json
import math
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, SPAWN_LAYOUTS, environment_for_seed
from evolutionary_neural_networks.scenarios.evaluation.foraging import EVAL_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging import (
    climate,
    conditional,
    context,
    credit,
    exploration,
    hand,
    handling,
    mobility,
    places,
    refinement,
    steering,
    thermogenesis,
    voice,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import validate_habitat
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS, SCALAR_INPUTS
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, MOTION_MODEL, POSE_WIDTH

# foraging.train fixes the validation stream across training seeds. foraging.evolve uses each run's seed.
_TRAIN_KEY_SEED = 20261228


def _manifest(directory):
    path = directory.parent / "manifest.json"
    if path.is_symlink():
        raise ValueError("Choose a local checkpoint manifest")
    if not path.is_file():
        return {}, ""
    manifest = json.loads(path.read_text())
    commit = str(manifest.get("commit", ""))
    revision = commit[:8] if re.fullmatch("[0-9a-fA-F]+", commit) else ""
    return manifest["config"]["arguments"], revision


def _shape(archive, field):
    with archive.open(f"{field}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(stream)[0]
        if version == (2, 0):
            return np.lib.format.read_array_header_2_0(stream)[0]
        raise ValueError("Unsupported array header")


def _projection_width(path):
    with ZipFile(path.with_name("body.npz")) as body:
        if "leaf__input_bias.npy" not in body.namelist():
            return 0
        (projection,) = _shape(body, "leaf__input_bias")
        return projection


def _settings_error(fields, archive):
    if "mobility_weights" in fields and "steering" not in fields:
        return "Continuous control is required for mobility weights"
    if fields & {"reach_memory", "hand_alignment"} and "steering" not in fields:
        return "Continuous control is required for reach memory and hand alignment"
    if "reach_memory" in fields and "lifetime_rate" not in fields:
        return "Reach memory requires lifetime learning"
    if "inventory_mask" in fields and _shape(archive, "inventory_mask") != ():
        return "Unsupported inventory mask shape"
    if "reach_memory" in fields and _shape(archive, "reach_memory") != ():
        return "Unsupported reach memory shape"
    return None


def readouts(path):
    """Check headers only, so listing runs never needs a model or experimental projection weights."""
    widths = dict(
        voice=(voice.WIDTH,),
        feedback=(refinement.WIDTH,),
        responses=context.WIDTHS,
        exploration=(exploration.WIDTH,),
        camera_prior=(4,),
        place_weights=(places.WIDTH,),
        local_rule=(SCALAR_INPUTS + 2,),
        credit_rule=credit.WIDTHS,
        steering=(steering.WIDTH,),
        mobility_weights=(mobility.WIDTH,),
        conditional_weights=(conditional.WIDTH,),
        hand_alignment=(hand.WIDTH,),
    )
    with ZipFile(path) as archive:
        fields = {key.removesuffix(".npy") for key in archive.namelist()}
        if len(fields) != len(archive.namelist()) or not {"weights", "active"} <= fields:
            raise ValueError("Duplicate or missing joint action values")
        issue = _settings_error(fields, archive)
        if issue:
            return fields, issue
        if fields & {"wind_weights", "handling_weights"}:
            projection = _projection_width(path)
            widths["wind_weights"] = (wind.width(projection),)
            widths["handling_weights"] = (handling.width(projection),)
        if "heat_weights" in fields:
            with ZipFile(path.with_name("body.npz")) as body:
                (nodes,) = _shape(body, "leaf__node_mask")
            widths["heat_weights"] = (thermogenesis.width(nodes),)
        unknown = fields - {"weights", "active", "lifetime_rate", "inventory_mask", "reach_memory"} - widths.keys()
        if unknown:
            return fields, f"Unsupported joint policy fields {sorted(unknown)}"
        for name, sizes in widths.items():
            if name in fields:
                shape = _shape(archive, name)
                if len(shape) != 1 or shape[0] not in sizes:
                    return fields, f"Unsupported joint {name} shape {shape}"
    return fields, None


def _settings(args, number, fields):
    if "stage" in args:
        stage = args["stage"]
        if type(stage) is not int or stage not in (1, 2):
            raise ValueError("Expected a joint foraging stage of 1 or 2")
        if type(number) is not int or number < 1:
            raise ValueError("Expected a positive batch number for a training checkpoint")
        interval = args["interval"] if stage == 2 else 0
        density = 0.0 if number <= args["standard_batches"] else args["extra_food_density"]
        return (
            "validation",
            args["eval_worlds"],
            args["steps"],
            interval,
            density,
            args["eval_explore"],
            _TRAIN_KEY_SEED,
        )
    if "eval_steps" in args:
        return (
            "validation",
            args["eval_worlds"],
            args["eval_steps"],
            args["interval"],
            0.0,
            args["explore"],
            args["seed"],
        )

    # Standalone transfers have no original validation settings. Offer ordinary example worlds explicitly.
    interval = STAGES["stage2"].defaults["food_interval"] if {"lifetime_rate", "voice"} & fields else 0
    return "example", 64, stage1_defaults.STEPS, interval, 0.0, 0.08, _TRAIN_KEY_SEED


def _world_options(args):
    options = {}
    if "grid" in args:
        grid = tuple(args["grid"])
        if len(grid) != 3 or any(type(size) is not int for size in grid):
            raise ValueError("Expected three integer world dimensions")
        options["grid"] = Config(*grid).shape
    if "season_steps" in args:
        season = args["season_steps"]
        if type(season) is not int or season < 0:
            raise ValueError("Expected a nonnegative season length")
        options["season_steps"] = season
    return options


def _metadata(directory, number, fields, args):
    kind, count, steps, interval, density, epsilon, key = _settings(args, number, fields)
    if type(count) is not int or type(steps) is not int or min(count, steps) < 1:
        raise ValueError("Expected positive world and step counts")
    minimum = 1 if kind == "validation" and args.get("stage", 2) == 2 else 0
    if type(interval) is not int or not minimum <= interval < steps:
        raise ValueError("Expected a food interval shorter than the episode")
    if type(key) is not int or not 0 <= epsilon <= 1 or not math.isfinite(density) or density < 0:
        raise ValueError("Invalid joint validation settings")
    habitat = validate_habitat(args.get("habitat", DEFAULT_ENVIRONMENT))
    spawn = args.get("spawn", "spread")
    if spawn not in SPAWN_LAYOUTS:
        raise ValueError(f"Unknown spawn layout {spawn!r}")
    seeds = list(range(EVAL_SEED_BASE, EVAL_SEED_BASE + count))
    world = _world_options(args)
    item = dict(
        id=str(directory),
        state="finished",
        stage="stage2" if interval else "stage1",
        joint=True,
        checkpoint=None,
        preview_type=kind,
        seeds=count,
        seed=seeds[0],
        world_seeds=seeds,
        habitat=habitat,
        spawn=spawn,
        density=density,
        steps=steps,
        options=dict(interval=interval, epsilon=epsilon, key_seed=key, **world),
        **world,
    )
    if number is not None:
        numbered = directory.name.startswith("g") and directory.name[1:].isdecimal()
        generation = "eval_steps" in args or ("stage" not in args and (numbered or "generations" in args))
        item["generation" if generation else "batch"] = number
    return item


def trace_path(item):
    """Use only a local validation archive in the checkpoint's own benchmark folder."""
    directory = Path(item["id"])
    path = directory / ("validation" if "batch" in item else "standard") / "trace.npz"
    if any(p.is_symlink() for p in (directory, path.parent, path)):
        raise ValueError("Choose a local validation trace")
    return path


def trace_seeds(archive, item):
    """Keep the original validation stream even when a trace contains only a few of its indices."""
    fields = set(archive.files)
    if len(fields) != len(archive.files) or not {"fields", "seeds", "frames", "actions"} <= fields:
        raise ValueError("Duplicate or missing validation trace fields")
    if archive["fields"].tolist() != FIELDS or ("heard" in fields) != item["options"]["trace_voice"]:
        raise ValueError("Validation frame fields or hearing channels disagree with the checkpoint")
    seeds = archive["seeds"]
    if seeds.dtype != np.int64 or seeds.ndim != 1 or not len(seeds) or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Expected distinct validation seeds")
    if (seeds < EVAL_SEED_BASE).any() or (seeds >= EVAL_SEED_BASE + item["options"]["key_count"]).any():
        raise ValueError("Recorded seed outside the validation worlds")
    if "habitats" in fields:
        mix = tuple(item["habitat"].split(","))
        if archive["habitats"].tolist() != [environment_for_seed(mix, seed) for seed in seeds]:
            raise ValueError("Recorded habitats disagree with the manifest")
    return seeds.tolist()


def _recorded(item, fields):
    if item["preview_type"] != "validation":
        raise ValueError("No original validation settings")
    path = trace_path(item)
    if not path.is_file():
        raise ValueError("No saved validation trace")
    item["options"].update(trace_voice="voice" in fields, key_count=item["seeds"])
    with np.load(path, allow_pickle=False) as archive:
        seeds = trace_seeds(archive, item)
    scores = path.with_name("scores.npz")
    if scores.is_symlink():
        raise ValueError("Choose local validation scores")
    if scores.is_file():
        with np.load(scores, allow_pickle=False) as archive:
            if not np.array_equal(archive["seeds"], item["world_seeds"]):
                raise ValueError("Validation scores disagree with the manifest")
    item.update(recorded_trace=True, preview_type="recorded", world_seeds=seeds, seed=seeds[0], seeds=len(seeds))


def details(item, index, steps):
    """Report the selected habitat and the playable length of this one world."""
    keys = ("id", "joint", "spawn", "preview_type", "density", "recorded_trace", "grid", "season_steps")
    result = {key: item[key] for key in keys if key in item}
    habitat = item["world_habitats"][index] if "world_habitats" in item else item["habitat"]
    if item.get("spawn") == "mixed":
        result["spawn"] = "lowland" if habitat == "strict" else "random"
    return dict(result, index=index, steps=steps, habitat=habitat)


def seasonal_source(directory):
    """A checkpoint can carry the actual seasonal assessment alongside its two weight files."""
    folder = directory / "seasonal"
    manifest, recording = folder / "manifest.json", folder / "live.npz"
    if any(p.is_symlink() for p in (directory, folder, manifest, recording)):
        raise ValueError("Choose a local seasonal recording")
    return json.loads(manifest.read_text()), recording


def _check_thermal_fields(saved, shape, meta, weather):
    if weather.heat_model != "legacy":
        if meta.get("heat_fields") != list(HEAT_FIELDS) or _shape(saved, "heat") != (*shape, len(HEAT_FIELDS)):
            raise ValueError("Seasonal heat budget does not match its manifest")
    if weather.max_active:
        fields = thermogenesis.FIELDS
        if meta.get("heating_fields") != list(fields) or _shape(saved, "heating") != (*shape, len(fields)):
            raise ValueError("Seasonal heating effort does not match its manifest")
    if weather.solar_peak:
        fields = climate.SOLAR_FIELDS
        if meta.get("solar_fields") != list(fields) or _shape(saved, "solar") != (*shape, len(fields)):
            raise ValueError("Seasonal solar heat does not match its manifest")
    elif "solar_fields" in meta or "solar.npy" in saved.namelist():
        raise ValueError("Unexpected solar heat in a recording with sunlight heating disabled")


def _seasonal(item, directory, device, continuous):
    meta, path = seasonal_source(directory)
    if meta["fields"] != climate.FIELDS or not path.is_file():
        raise ValueError("Missing or incompatible seasonal recording")
    motion = meta.get("motion_model")
    if motion is not None and (not continuous or motion != MOTION_MODEL):
        raise ValueError("Unknown seasonal motion model")
    settings = dict(meta["settings"])
    # Before terrain edits affected wind, recordings stored only the initial cliff geometry.
    options = dict(settings.pop("climate"))
    options.setdefault("dynamic_shelter", False)
    options.setdefault("reciprocal_phase", device == "cuda")
    options.setdefault("heat_model", "legacy")
    weather = climate.Climate(**options)
    trial = climate.Trial(weather, **settings)
    game = trial.ecosystem()
    seed, count = meta["seed"], meta["count"]
    if type(seed) is not int or type(count) is not int or seed < 0 or count <= 0 or seed + count > 2**32:
        raise ValueError("Invalid seasonal world range")
    if type(game.steps) is not int or game.steps <= 0:
        raise ValueError("Expected a positive seasonal recording length")
    with ZipFile(path) as saved:
        shape = (count, game.steps, game.config.max_agents)
        _check_thermal_fields(saved, shape, meta, weather)
        if continuous and _shape(saved, "pose") != (*shape, POSE_WIDTH):
            raise ValueError("Seasonal pose does not match its manifest")
        width = N_ACTIONS + int(continuous)
        if _shape(saved, "track") != (*shape, len(climate.FIELDS)) or _shape(saved, "command") != (*shape, width):
            raise ValueError("Seasonal recording does not match its manifest")
    item.update(
        **game.layout,
        seed=seed,
        seeds=count,
        world_seeds=list(range(seed, seed + count)),
        steps=game.steps,
        stage="stage2",
        density=game.density,
        recorded_trace=True,
        preview_type="recorded",
        options=dict(trial=trial, source=meta["source"], settings=meta["settings"], motion_model=motion),
    )
    if isinstance(game, climate.MixedTerrain):
        item["world_habitats"] = [game.kind(seed) for seed in item["world_seeds"]]


def describe(directory: Path):
    """Describe a live joint checkpoint, keeping it out of the bare-genome warm-start menu."""
    body, values = directory / "body.npz", directory / "values.npz"
    if directory.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (body, values)):
        return None
    with np.load(body, allow_pickle=False) as saved:
        number = json.loads(str(saved["meta_json"]))["metadata"].get("batch")
    if number is not None and (type(number) is not int or number < 0):
        raise ValueError("Expected a nonnegative checkpoint number")
    fields, reason = readouts(values)
    args, revision = _manifest(directory)
    item = _metadata(directory, number, fields, args)
    item["updated"] = max(body.stat().st_mtime, values.stat().st_mtime)
    if (directory / "seasonal").is_dir():
        try:
            _seasonal(item, directory, args.get("device"), "steering" in fields)
        except (ValueError, OSError, KeyError, TypeError, BadZipFile, EOFError) as error:
            item.update(playback_error=f"Invalid seasonal recording. {error}", preview_type="unavailable")
    elif reason:
        try:
            _recorded(item, fields)
        except (ValueError, OSError, KeyError, TypeError, BadZipFile, EOFError) as error:
            original = f" (original revision {revision})" if revision else ""
            item.update(playback_error=f"{reason}{original}. {error}.", preview_type="unavailable")
    if "," in item["habitat"] and "world_habitats" not in item:
        mix = tuple(item["habitat"].split(","))
        item["world_habitats"] = [environment_for_seed(mix, seed) for seed in item["world_seeds"]]
    return item
