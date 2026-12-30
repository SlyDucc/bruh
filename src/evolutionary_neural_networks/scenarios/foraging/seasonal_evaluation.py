"""Record complete seasonal lives and distinguish attempted actions from completed terrain changes."""

import json
from dataclasses import asdict

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate
from evolutionary_neural_networks.scenarios.foraging.weather import windbreaks
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


def terrain_edits(data):
    """Identify changes to windbreak materials from native action events before gravity or another actor intervenes."""
    obstacles = windbreaks(compile_catalog(device="cpu")).numpy()
    dug, placed, _, _, material = np.moveaxis(data["edits"], -1, 0)
    original = data["target"][..., 3]
    return dug.astype(bool) & obstacles[original], placed.astype(bool) & obstacles[material]


def summary(data, cfg):
    track = data["track"]
    x = dict(zip(climate.FIELDS, np.moveaxis(track, -1, 0), strict=True))
    np.testing.assert_array_equal(x["reward"], (x["after_energy"] - x["energy"]) * x["alive"])
    dug, placed = terrain_edits(data)
    pickup, held = data["edits"][..., 2:4].astype(bool).transpose(3, 0, 1, 2)
    attempts = (data["actions"][..., 7:].argmax(-1) == 3) & (x["alive"] > 0)
    cold = np.maximum(cfg.temp_comfort_lo - x["temp"], 0) * x["alive"]
    return dict(
        reserve=float(climate.scores(track).mean() * 100 / cfg.max_energy),
        survival=float(x["survived"][:, -1].mean()),
        steps=float(x["alive"].sum(1).mean()),
        meals=float((x["food"] > 0).sum(1).mean()),
        cold_per_step=float(cold.sum() / max(1, x["alive"].sum())),
        pickups=int(pickup.sum()),
        place_attempts=int(attempts.sum()),
        empty_attempts=int((attempts & ~held).sum()),
        digs=int(dug.sum()),
        placements=int(placed.sum()),
        builders=int(placed.any(1).sum()),
    )


def trace(data, world=0, slot=0):
    """Use one-based steps and retain the agent's route, meals and physical edits for inspection."""
    track = data["track"][world, :, slot]
    steps = int(track[:, 5].sum())
    meals = np.flatnonzero(track[:, 13] > 0)
    end = int(meals[0]) + 1 if len(meals) else min(steps, 40)
    actions = data["edits"][world, :, slot]
    sites = data["target"][world, :, slot]
    edits = []
    for t in np.flatnonzero(actions[:, :3].any(1)):
        kind = climate.EDIT_FIELDS[actions[t, :3].argmax()]
        edits.append([int(t + 1), kind, *sites[t].tolist(), int(actions[t, -1])])
    return dict(
        seed=int(data["seeds"][world]),
        slot=slot,
        steps=steps,
        route=track[max(end - 10, 0) : end, [0, 2, 6, 8]].astype(int).tolist(),
        meals=[[int(i + 1), float(track[i, 13])] for i in meals],
        edits=edits,
    )


def record(directory, agent, generation, trial, first, count):
    """Evaluate the serialized policy on separate maps and save a recording for the standard viewer."""
    checkpoint.save(directory, agent, generation)
    loaded = checkpoint.initialize(0, directory)
    data = climate.collect(loaded, trial, first, count, detail=False, record=True)
    outcome = summary(data, trial.ecosystem().config.body)
    route = trace(data)
    folder = directory / "seasonal"
    folder.mkdir()
    np.savez_compressed(folder / "live.npz", command=data.pop("actions"), **data)
    manifest = dict(
        settings=asdict(trial),
        seed=first,
        count=count,
        fields=climate.FIELDS,
        edits=climate.EDIT_FIELDS,
        materials=compile_catalog(device="cpu").names,
        source=checkpoint.fingerprints(directory),
        summary=outcome,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (directory / "trace.json").write_text(json.dumps(route, indent=2) + "\n")
    return dict(generation=generation, **outcome)
