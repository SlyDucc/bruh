"""Record complete seasonal lives and distinguish attempted actions from completed terrain changes."""

import json
from dataclasses import asdict

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, enclosure, survival, thermogenesis
from evolutionary_neural_networks.scenarios.foraging.terraces import TOP
from evolutionary_neural_networks.scenarios.foraging.weather import windbreaks, winter_windows
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, MOTION_MODEL


def terrain_edits(data):
    """Identify changes to windbreak materials from native action events before gravity or another actor intervenes."""
    obstacles = windbreaks(compile_catalog(device="cpu")).numpy()
    dug, placed, _, _, material = np.moveaxis(data["edits"], -1, 0)
    original = data["target"][..., 3]
    return dug.astype(bool) & obstacles[original], placed.astype(bool) & obstacles[material]


def reserve(track, capacity, start):
    """Rank each world and policy on the same interval while retaining dead agents in the denominator."""
    window = track[..., start:, :, :]
    energy = window[..., 9] * window[..., 11]
    return energy.mean((-2, -1), dtype=np.float64) * 100 / capacity


def summary(data, cfg):
    track = data["track"]
    x = dict(zip(climate.FIELDS, np.moveaxis(track, -1, 0), strict=True))
    np.testing.assert_array_equal(x["reward"], (x["after_energy"] - x["energy"]) * x["alive"])
    dug, placed = terrain_edits(data)
    pickup, held = data["edits"][..., 2:4].astype(bool).transpose(3, 0, 1, 2)
    attempts = (data["actions"][..., 7:13].argmax(-1) == 3) & (x["alive"] > 0)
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


def _crop_visits(plateau, top, target, inside, arrived, meals):
    """Require a crop target on the eater's side of the rim to distinguish visits from carried meals."""
    names = compile_catalog(device="cpu").names
    x, y, z, material = np.moveaxis(target, -1, 0)
    over = plateau[np.arange(len(plateau))[:, None, None], x, z]
    crop = meals & np.isin(material, [names.index("seed"), names.index("fruit")])
    upper = arrived & crop & over & (y >= top)
    earlier = np.logical_or.accumulate(upper, axis=1)
    later = np.logical_or.accumulate(upper[:, ::-1], axis=1)[:, ::-1]
    away = ~inside & earlier & later
    return dict(
        upper_crop_meals=int(upper.sum()),
        returned_for_crop=int(away.any(1).sum()),
        foraged_between_visits=int((away & crop & ~over).any(1).sum()),
    )


def orchard_access(track, plateau, top=TOP, *, target=None):
    """Count plateau visits and meals separately from midair jumps over the lowland."""
    x = dict(zip(climate.FIELDS, np.moveaxis(track, -1, 0), strict=True))
    world = np.arange(len(track))[:, None, None]
    high = plateau[world, x["end_x"].astype(int), x["end_z"].astype(int)]
    top = np.asarray(top).reshape(-1, 1, 1)
    live = x["alive"] > 0
    arrived = high & (x["end_y"] >= top) & live
    meals = live & (x["food"] > 0)
    ate = arrived & meals
    outcome = dict(
        reached_plateau=int(arrived.any(1).sum()),
        ate_on_plateau=int(ate.any(1).sum()),
        worlds_fed_on_plateau=int(ate.any((1, 2)).sum()),
    )
    if target is not None:
        outcome.update(_crop_visits(plateau, top, target, high, arrived, meals))
    return outcome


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


def _peak_motion(data, peak, live, cover):
    """Distinguish entering a protected cell from pushing against an obstacle or resting there."""
    commands = data["actions"][:, peak]
    track = data["track"][:, peak]
    moved = np.any(track[..., :3] != track[..., 6:9], axis=-1)
    entered = moved & (track[..., 15] < 0.5) & cover
    outcome = dict(entered_cover=int(entered.any(1).sum()), entries=int(entered.sum()))
    if "pose" in data:
        pose = data["pose"][:, peak]
        travel = np.maximum(np.hypot(pose[..., 3], pose[..., 5]), abs(pose[..., 4]))
        drive = np.hypot(commands[..., 1], commands[..., 2])
        still = (travel < 0.01) & (commands[..., 3] == 0) & live
        outcome.update(
            stalled_steps=int(((drive > 0.8) & still).sum()),
            stalled_in_cover=int(((drive > 0.8) & still & cover).sum()),
            resting_in_cover=int(((drive < 0.2) & still & cover).sum()),
        )
    return outcome


def winters(data, weather):
    """Report observed movement and exposure per peak. Keep every initial body in the thaw count."""
    track = data["track"]
    reports = []
    catalog = compile_catalog(device="cpu") if "neighbors" in data else None
    for cycle, peak, thaw in winter_windows(weather, track.shape[1]):
        window = track[:, peak]
        live = window[..., 5].astype(bool)
        protection = window[..., 16]
        cover = (protection >= 0.5) & live
        budget = data["heat"][:, peak]
        reports.append(
            dict(
                year=int(cycle),
                reached_peak=int(live[:, 0].sum()),
                survived_thaw=int(track[:, thaw, :, 11].sum()) if thaw is not None else None,
                live_steps=int(live.sum()),
                cover_steps=int(cover.sum()),
                above_half_steps=int(((protection > 0.5) & live).sum()),
                mean_wind=float(budget[..., 6][live].mean()) if live.any() else None,
                mean_shiver=float(budget[..., 5][live].mean()) if live.any() else None,
                **_peak_motion(data, peak, live, cover),
            )
        )
        if "heating" in data:
            efforts = data["heating"][:, peak][..., 0][live]
            reports[-1]["mean_effort"] = float(efforts.mean()) if efforts.size else None
        if catalog is not None:
            reports[-1]["enclosure"] = enclosure.measure(data["neighbors"][:, peak], window, catalog)
    return reports


def _heatwaves(data, weather, cfg):
    """Summarize core temperatures and absorbed sunlight while agents experience the daytime peak."""
    track = data["track"]
    reports = []
    for cycle, peak, cooldown in winter_windows(weather, track.shape[1]):
        window = track[:, peak]
        live = window[..., 5].astype(bool)
        temperature = window[..., 12][live]
        report = dict(
            year=cycle,
            reached_peak=int(live[:, 0].sum()),
            survived_cooldown=int(track[:, cooldown, :, 11].sum()) if cooldown is not None else None,
            live_steps=int(live.sum()),
            overheated_steps=int((temperature > cfg.temp_comfort_hi).sum()),
            max_core_c=float(temperature.max()) if temperature.size else None,
        )
        if "solar" in data:
            gained = data["solar"][:, peak][..., 1][live]
            report["mean_solar_degrees"] = float(gained.mean()) if gained.size else None
        reports.append(report)
    return reports


def _metrics(data, cfg, score_from):
    outcome = summary(data, cfg)
    if "heat" in data:
        heat = dict(zip(HEAT_FIELDS, np.moveaxis(data["heat"], -1, 0), strict=True))
        outcome["shiver_energy"] = float(heat["shiver_cost"].sum(axis=1).mean())
        outcome["generated_degrees"] = float(heat["generated"].sum(axis=1).mean())
        outcome["net_heat_loss_degrees"] = float(heat["loss"].sum(axis=1).mean())
    if "heating" in data:
        outcome["active_energy"] = float(data["heating"][..., 1].sum(axis=1).mean())
    if "solar" in data:
        outcome["solar_gain_degrees"] = float(data["solar"][..., 1].sum(axis=1).mean())
    outcome["selection_reserve"] = outcome["reserve"]
    if score_from:
        outcome["selection_reserve"] = float(reserve(data["track"], cfg.max_energy, score_from).mean())
    if "plateau" in data:
        top = data.get("plateau_y", TOP)
        outcome.update(orchard_access(data["track"], data["plateau"], top, target=data["target"]))
    return outcome


def results(data, trial, score_from=0):
    """Keep the selection score pooled and report each kind of terrain separately."""
    game = trial.ecosystem()
    cfg = game.config.body
    outcome = _metrics(data, cfg, score_from)
    if "carried_embers" in data:
        outcome["burning_wood"] = enclosure.fire(data)
    if trial.survival:
        outcome.update(
            years=trial.years,
            outcrop_cover=trial.outcrop_cover,
            objective="lifespan_pct",
            lifespan_pct=float(survival.lifespan(data["track"]).mean()),
        )
    if trial.climate.high is not None:
        outcome["heatwaves"] = _heatwaves(data, trial.climate, cfg)
    elif "heat" in data:
        outcome["winters"] = winters(data, trial.climate)
    if isinstance(game, climate.MixedTerrain):
        kinds = np.array([game.kind(seed) for seed in data["seeds"]])
        outcome["by_map"] = {}
        for kind in np.unique(kinds):
            subset = {key: values[kinds == kind] for key, values in data.items()}
            count = len(subset["seeds"])
            stats = _metrics(subset, cfg, score_from)
            outcome["by_map"][str(kind)] = dict(worlds=count, agents=count * game.config.max_agents, **stats)
    return outcome


def record(directory, agent, generation, trial, first, count, *, score_from=0, learning=None, report_maps=None):
    """Evaluate the serialized policy on separate maps and save a recording for the standard viewer."""
    checkpoint.save(directory, agent, generation)
    loaded = checkpoint.initialize(0, directory)
    data = climate.collect(loaded, trial, first, count, detail=False, record=True, learning=learning)
    if report_maps is not None:
        capacity = trial.ecosystem().config.body.max_energy
        life = dict(lifespan=survival.lifespan(data["track"]), years=trial.years) if trial.survival else {}
        report_maps(data["seeds"], reserve(data["track"], capacity, score_from), **life)
    outcome = results(data, trial, score_from)
    route = trace(data)
    folder = directory / "seasonal"
    folder.mkdir()
    np.savez_compressed(folder / "live.npz", command=data.pop("actions"), **data)
    manifest = dict(
        settings=asdict(trial),
        score_from=score_from,
        seed=first,
        count=count,
        fields=climate.FIELDS,
        neighbor_faces=enclosure.FACES,
        edits=climate.EDIT_FIELDS,
        materials=compile_catalog(device="cpu").names,
        source=checkpoint.fingerprints(directory),
        summary=outcome,
    )
    if learning is not None:
        manifest["online"] = True
    if loaded.steering is not None:
        manifest["motion_model"] = MOTION_MODEL
    if "heat" in data:
        manifest["heat_fields"] = HEAT_FIELDS
    if "heating" in data:
        manifest["heating_fields"] = thermogenesis.FIELDS
    if "solar" in data:
        manifest["solar_fields"] = climate.SOLAR_FIELDS
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (directory / "trace.json").write_text(json.dumps(route, indent=2) + "\n")
    return dict(generation=generation, **outcome)
