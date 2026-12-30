"""Discover evolution checkpoints and foraging recordings and manage local stage subprocesses."""

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, SPAWN_LAYOUTS, environment_for_seed
from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging.benchmark import (
    CONFIG,
    validate_habitat,
    validate_recording_pairs,
    validate_world,
)
from evolutionary_neural_networks.scenarios.runner import run_record
from evolutionary_neural_networks.scenarios.stages import STAGES, stage_from_summary
from evolutionary_neural_networks.viewer import joint_catalog

SCRIPTS = Path(__file__).resolve().parents[3] / "experiments/evolve"
RECORDING = "foraging-replay.npz"
FOOD_DENSITY = "extra_food_density"
FOOD_INTERVAL = "food_interval"
PLANT_ENERGY_KEY = "plant_energy"
FRUIT_DECAY = "fruit_decays_to_seed"
SIGNAL_CHANNELS = "signal_channels"
HABITAT = "habitat"
SPAWN = "spawn"
LAYOUT_SHA256 = "layout_sha256"
LAYER_STAGES = ("stage1", "stage2")


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def choices():
    """Return what the page needs to offer each stage as a new run."""
    return [
        {
            "id": stage.id,
            "title": stage.title,
            "gens": stage.defaults["gens"],
            "smoke_gens": stage.smoke["gens"],
            "warm_start": stage.warm_start,
            "hidden_layers": matter_brain_config().residual_layers if stage.id in LAYER_STAGES else None,
            "coev": "coev" in stage.modes,
        }
        for stage in STAGES.values()
    ]


def _latest(history):
    if not history.is_file():
        return {}
    with history.open("rb") as stream:
        stream.seek(max(0, history.stat().st_size - 16384))
        for line in reversed(stream.readlines()):
            if line.endswith(b"\n"):
                return json.loads(line)
    return {}


def _state(directory, summary):
    if summary:
        return "finished"
    states = {True: "running", False: "interrupted", None: "in progress or interrupted"}
    return states[run_record.is_active(directory)]


def _recorded_text(archive, name, default):
    if name not in archive.files:
        return default
    value = np.asarray(archive[name])
    if value.ndim or value.dtype.kind != "U":
        raise ValueError(f"Expected a Unicode {name} scalar")
    return value.item()


def recording_layout(archive, world_count):
    """Read the recorded terrain mix and spawn layout, using the original defaults for older archives."""
    habitat = validate_habitat(_recorded_text(archive, HABITAT, DEFAULT_ENVIRONMENT))
    spawn = _recorded_text(archive, SPAWN, "spread")
    if spawn not in SPAWN_LAYOUTS:
        raise ValueError(f"Unknown spawn layout {spawn!r}")
    digests = None
    if LAYOUT_SHA256 in archive.files:
        digests = np.asarray(archive[LAYOUT_SHA256])
        if digests.dtype != np.uint8 or digests.shape != (world_count, 32):
            raise ValueError("Expected one 32-byte uint8 layout_sha256 row per recorded world")
    return habitat, spawn, digests


def recording_region(archive):
    """Default only absent fields so invalid worlds cannot silently play at the old size or in constant light."""
    grid = np.asarray(archive.get("grid", CONFIG.grid.shape))
    steps = np.asarray(archive.get("season_steps", 0))
    if grid.shape != (3,) or grid.dtype.kind not in "iu":
        raise ValueError("Expected three integer grid dimensions")
    if steps.ndim or steps.dtype.kind not in "iu":
        raise ValueError("Expected an integer season_steps scalar")
    shape = tuple(grid.tolist())
    validate_world(shape, steps.item())
    return shape, steps.item()


def recording_worlds(archive):
    """Keep explicit pairs in evaluation order and reserve implicit keys for legacy holdouts."""
    names = set(archive.files)
    if len(names) != len(archive.files):
        raise ValueError("Duplicate recording entries")
    names.difference_update(("grid", "season_steps"))
    names.difference_update(
        (FOOD_DENSITY, PLANT_ENERGY_KEY, FRUIT_DECAY, FOOD_INTERVAL, SIGNAL_CHANNELS, HABITAT, SPAWN, LAYOUT_SHA256)
    )
    if "world_seeds" in names or "world_keys" in names:
        names.difference_update(("world_seeds", "world_keys"))
        seeds = np.asarray(archive.get("world_seeds"))
        keys = np.asarray(archive.get("world_keys"))
        validate_recording_pairs(names, seeds, keys)
        return seeds.tolist(), keys
    holdout = list(range(HOLDOUT_SEED_BASE, HOLDOUT_SEED_BASE + len(names)))
    if not names or names != {str(seed) for seed in holdout}:
        raise ValueError("Expected consecutive holdout seeds or explicit world_seeds and world_keys")
    return holdout, None


def _recording(directory):
    path = directory / RECORDING
    if path.is_symlink() or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        seeds, keys = recording_worlds(archive)
        habitat, spawn, _ = recording_layout(archive, len(seeds))
        grid, season_steps = recording_region(archive)
        stage = "stage2" if FOOD_INTERVAL in archive.files else "stage1"
    item = dict(
        id=str(directory),
        updated=path.stat().st_mtime,
        stage=stage,
        state="finished",
        recording=True,
        seeds=len(seeds),
        seed=seeds[0],
        checkpoint=None,
    )
    if keys is not None:
        item["world_seeds"] = seeds
    if grid != CONFIG.grid.shape or season_steps:
        item.update(grid=grid, season_steps=season_steps)
    if spawn != "spread":
        item["spawn"] = spawn
    if habitat != DEFAULT_ENVIRONMENT:
        item["habitat"] = habitat
        if "," in habitat:
            mix = tuple(habitat.split(","))
            item["world_habitats"] = [environment_for_seed(mix, seed) for seed in seeds]
    return item


def _describe(directory):
    summary = directory / "summary.json"
    checkpoint = directory / "best_genome.npz"
    history = directory / "history.jsonl"
    announced = directory / run_record.RECORD
    if any(p.is_symlink() for p in (checkpoint, summary, history, announced)):
        return None
    if not checkpoint.is_file() and (directory / RECORDING).is_file():
        return _recording(directory)
    if not checkpoint.is_file() and (directory / "body.npz").is_file() and (directory / "values.npz").is_file():
        return joint_catalog.describe(directory)
    record = run_record.read(directory)
    data = json.loads(summary.read_text()) if summary.is_file() else {}
    meta, brain = {}, {}
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            header = json.loads(str(saved["meta_json"]))
        meta, brain = header["metadata"], header.get("brain_config", {})
    stage = record.get("stage")
    if stage not in STAGES:  # An old record can hold the name of a wrapper script.
        stage = stage_from_summary(data) or meta.get("stage")
    if stage not in STAGES:
        return None
    args = (
        data.get("manifest", {}).get("config", {}).get("arguments") or meta.get("arguments") or record.get("arguments")
    )
    row = _latest(history)
    fitness = row.get("fitness_best")
    options = args or data
    return {
        "id": str(directory),
        "updated": max(p.stat().st_mtime for p in (summary, history, checkpoint, announced) if p.is_file()),
        "stage": stage,
        "brain": brain.get("GROW_ARCHITECTURE") or options.get("architecture") or "growing",
        "state": _state(directory, data),
        "checkpoint": meta.get("gen"),
        "legacy": not args,
        "options": options,
        "generation": row.get("gen"),
        "gens": options.get("gens"),
        "seeds": options.get("seeds", STAGES[stage].defaults["seeds"]) + options.get("finalist_seeds", 0),
        "fitness": fitness if fitness is not None and math.isfinite(fitness) else None,
        "seed": options.get("seed", STAGES[stage].defaults["seed"]),
        "fluid": options.get("fluid_flow", False),
    }


def _folders(roots):
    for root in roots:
        if root.is_symlink():
            continue
        for folder, dirs, files in os.walk(root):
            # A scratch copy can contain an entire second runs tree, including test fixtures.
            if ".viewer-ignore" in files:
                dirs.clear()
                continue
            regular = {run_record.RECORD, "best_genome.npz", "summary.json", RECORDING}.intersection(files)
            if regular or {"body.npz", "values.npz"}.issubset(files):
                yield Path(folder)
    yield from run_record.registered()


def discover(roots):
    """List the runs below `roots`, and the announced runs in other folders."""
    results, seen = {}, set()
    for folder in _folders(roots):
        try:
            real = folder.resolve()
            if real in seen:
                continue
            seen.add(real)
            item = _describe(folder)
            if item:
                results[item["id"]] = item
        except (ValueError, KeyError, OSError, TypeError, BadZipFile, EOFError, AttributeError):
            continue  # A concurrent writer can still be filling the archive.
    return dict(sorted(results.items(), key=lambda pair: pair[1]["updated"], reverse=True))


def _command(cmd):
    stage = STAGES.get(cmd.get("stage"))
    if stage is None:
        raise ValueError("Choose an evolution stage")
    device = cmd.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA")
    seed = integer(cmd.get("seed"), "seed", 0, 2**32 - 1)
    gens = integer(cmd.get("gens"), "generations", 1, 2**31 - 1)
    script = SCRIPTS / f"{stage.id}.py"
    if not script.is_file():
        raise ValueError("Training requires a source checkout with experiments/evolve")
    argv = [sys.executable, "-u", str(script), "--seed", str(seed), "--gens", str(gens)]
    if "hidden_layers" in cmd:
        if stage.id not in LAYER_STAGES or cmd.get("from_run") is not None:
            raise ValueError("Choose hidden layers for a fresh Stage 1 or Stage 2 run")
        layers = integer(cmd["hidden_layers"], "hidden layers", 0, 2**31 - 1)
        argv.extend(["--hidden-layers", str(layers)])
    if cmd.get("fluid") is True:
        argv.append("--fluid-flow")
    if "coev" in stage.modes and cmd.get("coev") is True:
        argv.extend(["--mode", "coev"])
    if cmd.get("smoke") is True:
        argv.append("--smoke")
    return argv, device


class Runs:
    """Own only children launched in this viewer session."""

    def __init__(self, root=Path("runs"), archive=Path("experiments/results")):
        self.roots = (root, archive)
        self.lock = threading.Lock()
        self.jobs = {}

    def _poll(self):
        for proc, item in self.jobs.values():
            code = proc.poll()
            if code is not None:
                if item["state"] == "stopping":
                    item["state"] = "stopped"
                elif item["state"] == "running":
                    item["state"] = "failed" if code else "finished"

    def _job(self, name):
        # Each job owns one fresh folder, so match on it: the stage script picks the output name inside it.
        folder = Path(name).parent if isinstance(name, str) else None
        return next((k for k in self.jobs if Path(k).parent == folder), None)

    def catalog(self):
        results = discover(self.roots)
        with self.lock:
            self._poll()
            for name, (_, item) in self.jobs.items():
                found = next((k for k in results if self._job(k) == name), None)
                record = results[found] if found else results.setdefault(name, item.copy())
                record["state"] = item["state"]
                record["owned"] = True
                if item["state"] == "failed":
                    record["log"] = str(Path(name).parent / "train.log")
        return results

    def launch(self, cmd):
        argv, device = _command(cmd)
        source = cmd.get("from_run")
        if source is not None:
            item = self.catalog().get(source) if isinstance(source, str) else None
            if not item or item.get("checkpoint") is None or not STAGES[cmd["stage"]].warm_start:
                raise ValueError("Choose a saved checkpoint and a task that accepts an initial genome")
            argv.extend(["--init-genome", str(Path(source) / "best_genome.npz")])
        with self.lock:
            self._poll()
            if any(proc.returncode is None for proc, _ in self.jobs.values()):
                raise ValueError("A viewer training run is already active")
            stage = STAGES[cmd["stage"]]
            root = self.roots[0]
            if root.is_symlink():
                raise ValueError("Choose a local runs directory")
            root.mkdir(exist_ok=True, parents=True)
            folder = Path(tempfile.mkdtemp(prefix=f"{stage.id}-s{cmd['seed']}-", dir=root))
            output = folder / "train"
            smoke = "--smoke" in argv
            # Placeholder name until the first checkpoint; `catalog` then uses the folder that `discover` finds.
            name = str(output) + (stage.smoke_suffix if smoke else "")
            with (folder / "train.log").open("xb") as log:
                proc = subprocess.Popen(
                    argv + ["--device", device, "--out-dir", str(output)], stdout=log, stderr=subprocess.STDOUT
                )
            gens = stage.smoke["gens"] if smoke else cmd["gens"]
            item = dict(id=name, stage=stage.id, state="running", seed=cmd["seed"], gens=gens)
            self.jobs[name] = proc, item
            return item.copy()

    def cancel(self, name):
        with self.lock:
            job = self.jobs.get(self._job(name))
            if not job or job[0].poll() is not None:
                raise ValueError("No active viewer job with that name")
            job[0].terminate()
            job[1]["state"] = "stopping"
            return job[1].copy()
