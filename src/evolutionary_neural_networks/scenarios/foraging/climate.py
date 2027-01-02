"""Run continuous two-body lives under prescribed weather with native material and body effects."""

import math
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.scenarios.foraging import (
    continual,
    crop_calendar,
    enclosure,
    mobility,
    partners,
    rollout,
    search,
    thermogenesis,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem
from evolutionary_neural_networks.scenarios.foraging.harvest import Harvest
from evolutionary_neural_networks.scenarios.foraging.mixed_terrain import MixedTerrain
from evolutionary_neural_networks.scenarios.foraging.terraces import Terraces
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import single_grouped, world_sequence
from evolutionary_neural_networks.scenarios.world import run_steps
from evolutionary_neural_networks.sim_adapter.fields import HeatExchange
from evolutionary_neural_networks.tensors import tree_map

TRACK = "x y z energy health alive end_x end_y end_z after_energy after_health survived temp food reward lee end_lee"
FIELDS = TRACK.split()
EDIT_FIELDS = ("dig", "place", "pickup", "held", "material_after")
SOLAR_FIELDS = ("full_light", "absorbed")


@dataclass(frozen=True)
class Trial:
    climate: Climate
    years: int = 2
    side: int = 32
    habitat: str = "valleys"
    explore: float = 0.08
    density: float = 0
    crop_range: tuple[float, float] | None = None
    footholds: int | None = None
    lowland: int = 0
    fixed: bool = False
    allow_place: bool = True
    separate: bool = False
    map_mix: tuple[int, int, int, int] | None = None
    harvest_every: int = 0
    harvest_jitter: int = 0
    compacted_soil: bool = False
    apron_width: int = 1
    crop_window: tuple[int, int] | None = None
    subsoil_saturation: float | None = None
    subsoil_width: int | None = None
    hidden_cost: float = 0.0
    tall_ledge_fraction: float = 0.0
    inventory_size: int = CONFIG.body.inventory_size
    survival: bool = False
    outcrop_cover: float = 0.0
    caves: bool = False
    embers: int = 0

    def __post_init__(self):
        if type(self.hidden_cost) not in (float, int) or not math.isfinite(self.hidden_cost) or self.hidden_cost < 0:
            raise ValueError("Expected a finite nonnegative hidden neuron cost")
        crop_calendar.validate(self.crop_range, self.crop_window)
        if type(self.compacted_soil) is not bool:
            raise ValueError("Expected a boolean compacted soil setting")
        if self.compacted_soil and (self.map_mix is not None or self.footholds is not None):
            raise ValueError("Compacted soil requires a regular ecosystem")
        if self.subsoil_saturation is not None or self.subsoil_width is not None:
            if self.map_mix is not None or self.footholds is not None:
                raise ValueError("Subsoil requires a plain without orchards")
        self._check_harvest()

    def _check_harvest(self):
        every, jitter = self.harvest_every, self.harvest_jitter
        if type(every) is not int or type(jitter) is not int or min(every, jitter) < 0:
            raise ValueError("Harvest interval and jitter must be nonnegative integers")
        if jitter and 2 * jitter >= every:
            raise ValueError("Harvest jitter must be less than half a harvest interval")
        if self.survival:
            if self.habitat != "wind_plain" or self.map_mix is not None or self.footholds is not None:
                raise ValueError("Seasonal survival uses the wind plain without raised orchards")
            if self.climate.high is not None:
                raise ValueError("Use a winter cycle for seasonal survival")
        elif self.outcrop_cover or self.caves or self.embers:
            raise ValueError("Outcrops and embers require seasonal survival")
        elif every and (self.map_mix is None or not any(self.map_mix[1:3])):
            raise ValueError("Harvests require a map mix with cliffs or slopes")

    def upkeep(self, genome):
        """Count inherited recurrent neurons once per life, excluding output nodes and unused capacity."""
        if not self.hidden_cost:
            return None
        hidden = genome["node_mask"][..., :-N_ACTIONS] > 0.5
        return hidden.sum(-1, dtype=torch.float32) * self.hidden_cost

    def harvest(self, game, cells, chem, seeds):
        if self.survival and self.harvest_every:
            return Harvest.plain(game, cells, chem, seeds, self.harvest_every, self.harvest_jitter, self.climate)
        if self.harvest_every:
            return Harvest.prepare(game, cells, chem, seeds, self.harvest_every, self.harvest_jitter)
        return None

    def nutrition(self, chem, seeds):
        return crop_calendar.nutrition(chem, seeds, self.climate, self.years, self.crop_range, self.crop_window)

    def ecosystem(self):
        period = self.climate.year_steps
        grid = (self.side, 16, self.side)
        if self.map_mix is not None:
            if self.footholds is not None or self.lowland or self.fixed or self.separate:
                raise ValueError("Choose a map mix or a single orchard configuration")
            return MixedTerrain(
                self.years * period,
                0,
                self.density,
                habitat=self.habitat,
                spawn="random",
                grid=grid,
                season_steps=self.climate.daylight_steps,
                weights=self.map_mix,
                inventory_size=self.inventory_size,
                tall_ledge_fraction=self.tall_ledge_fraction,
                apron_width=self.apron_width,
                allow_place=self.allow_place,
            )
        if self.footholds is not None:
            return Terraces(
                self.years * period,
                0,
                self.density,
                habitat=self.habitat,
                spawn="random",
                grid=grid,
                season_steps=self.climate.daylight_steps,
                footholds=self.footholds,
                inventory_size=self.inventory_size,
                tall_ledge_fraction=self.tall_ledge_fraction,
                apron_width=self.apron_width,
                lowland=self.lowland,
                fixed=self.fixed,
                allow_place=self.allow_place,
                separate=self.separate,
            )
        if self.tall_ledge_fraction:
            raise ValueError("Tall ledges require strict maps or a terrace orchard")
        if self.lowland or self.fixed or self.separate or not self.allow_place or self.apron_width != 1:
            raise ValueError("Orchard settings require a foothold count")
        return Ecosystem(
            self.years * period,
            0,
            self.density,
            habitat=self.habitat,
            spawn="random",
            grid=grid,
            season_steps=self.climate.daylight_steps,
            compacted_soil=self.compacted_soil,
            inventory_size=self.inventory_size,
            subsoil_saturation=self.subsoil_saturation,
            subsoil_width=self.subsoil_width,
            outcrop_cover=self.outcrop_cover,
            caves=self.caves,
            embers=self.embers,
        )


def _at(shadow, pos):
    row = pos[..., 0].long()
    if shadow.ndim == 4:
        row = row * shadow.shape[-2] + pos[..., 1]
    idx = row * shadow.shape[-1] + pos[..., 2]
    return shadow.flatten(1).gather(1, idx)


def _record(before, after, food, shadow):
    b, a = before.bodies, after.bodies
    if isinstance(shadow, HeatExchange):
        start, end = shadow.readings[..., 0], shadow.readings[..., 1]
    else:
        start, end = _at(shadow, b.pos), _at(shadow, a.pos)
    return torch.stack(
        (
            *b.pos.unbind(-1),
            b.energy,
            b.health,
            b.alive,
            *a.pos.unbind(-1),
            a.energy,
            a.health,
            a.alive,
            a.body_temp,
            food,
            after.last_reward_delta,
            start,
            end,
        ),
        -1,
    )


def _stock(material, seed, fruit):
    # Use separate bits so an overhanging fruit cannot hide a seed below it in the path analysis.
    return (material == seed).any(2).byte() + 2 * (material == fruit).any(2).byte()


def _edits(events, before, after):
    dig, place, *_, material = events
    pickup = (after.inv_has & ~before.inv_has).any(-1)
    return torch.stack((dig, place, pickup, before.inv_has.any(-1), material), -1)


def expose(state, weather, harvest):
    """Prepare the same harvest and weather for live agents and saved commands."""
    if harvest is not None:
        state = harvest.apply(state)
    return weather.apply(state)


def solar_readings(heat: HeatExchange):
    """Pair the forcing in full light with the body's gain after optical attenuation."""
    if heat.solar is None or heat.solar_gain is None:
        raise ValueError("Solar recordings need both full sunlight and the absorbed heat")
    return torch.stack((heat.solar[:, None].expand_as(heat.solar_gain), heat.solar_gain), -1)


def _record_heat(data, heat):
    data["heat"] = heat.readings
    if heat.effort is not None:
        data["heating"] = torch.stack((heat.effort, heat.active_cost), -1)
    if heat.solar is not None:
        data["solar"] = solar_readings(heat)


def _step(
    state,
    params,
    chem,
    brain,
    config,
    *,
    agent,
    weather,
    harvest,
    epsilon,
    detail,
    rate_tick,
    policy,
    plan=None,
    interval=0,
    record=False,
    upkeep=None,
    capture_mobility=False,
    capture_edits=False,
):
    exposed, shadow = expose(state, weather, harvest)
    heat = shadow if isinstance(shadow, HeatExchange) else None
    heat = thermogenesis.command(heat, exposed, agent.heat_weights, config.body)
    gain = inputs = None
    if capture_mobility:
        gain, inputs = mobility.read(exposed, agent.mobility_weights, config.body)
    capture_edits = record or capture_edits
    after, food, events, cmd, _, _ = rollout.advance(
        exposed,
        params,
        chem,
        agent,
        config,
        plan=plan,
        interval=interval,
        epsilon=epsilon,
        training=not detail,
        record_events=capture_edits,
        rate_tick=rate_tick,
        policy=policy,
        heat=heat,
        gain=gain,
        upkeep=upkeep,
    )
    data = {"track": _record(exposed, after, food, shadow)}
    if inputs is not None:
        data["mobility"] = inputs
    if detail:
        seed, fruit = (chem.names.index(k) for k in ("seed", "fruit"))
        material = exposed.cells.material
        data["stock"] = _stock(material, seed, fruit)
        data["counts"] = torch.stack([(material == i).flatten(1).sum(1) for i in (seed, fruit)], -1)
    if detail or record:
        if heat is not None:
            _record_heat(data, heat)
        data["actions"] = cmd
    if detail or capture_edits:
        data["target"] = torch.stack(events[-1][2:6], -1)
    if record:
        data.update(enclosure.record(after, chem))
        if after.bodies.pose is not None:
            data["pose"] = after.bodies.pose
    if capture_edits:
        data["edits"] = _edits(events[-1], exposed.bodies, after.bodies)
    return after, data


def _replicate(state, count):
    """Keep both agents' independent memories aligned with each repeated terrain."""
    worlds = len(state.step)
    return tree_map(lambda x: x.unflatten(0, (worlds, -1)).repeat_interleave(count, 0).flatten(0, 1), state)


def _decision_readouts(agent, bodies):
    # A compiled dot product can sum a shared row in a different order from the per-body rows used in selection.
    rows = {}
    for field in ("heat_weights", "mobility_weights", "handling_weights", "conditional_weights", "hand_alignment"):
        value = getattr(agent, field)
        if value is not None and value.ndim == 1:
            rows[field] = value.expand(bodies, -1).contiguous()
    return replace(agent, **rows) if rows else agent


def simulate(
    agent, trial, start, worlds, *, variants=None, detail=True, steps=None, record=False, grouped=False, learning=None
):
    """Give each candidate the same initial cells, wind, keys and two starting positions in every world."""
    env = trial.ecosystem()
    count = 1 if variants is None else len(variants)
    n_steps = env.steps if steps is None else steps
    pairs = world_sequence(start, worlds)
    if grouped and isinstance(env, MixedTerrain):
        pairs = env.grouped(pairs)
    if agent.weights.is_cuda:
        brain, genome = rollout.compact(agent.brain, agent.genome)
        agent = replace(agent, brain=brain, genome=genome)
    for initial, seeds, chem, cfg in env.worlds(agent, pairs):
        state, _ = rollout.begin(initial, seeds, agent, chem, n_steps, 0)
        current = partners.expand(agent, len(seeds) * count)
        if variants is not None:
            vector = np.tile(variants, (len(seeds), 1)).repeat(cfg.max_agents, axis=0)
            current = search.policy(current, vector)
            state = _replicate(state, count)
        current = _decision_readouts(current, state.bodies.alive.numel())
        if learning is not None:
            state = continual.begin(state, current)
        ids = np.repeat(seeds, count)
        weather = Weather.prepare(trial.climate, state.cells, chem, ids)
        params = single_grouped(current.genome, cfg.max_agents, len(ids))
        transition = partial(
            _step,
            agent=current,
            upkeep=trial.upkeep(params),
            weather=weather,
            harvest=trial.harvest(env, state.cells, chem, ids),
            epsilon=trial.explore,
            detail=detail,
            record=record,
            **trial.nutrition(chem, ids),
        )
        end, data = run_steps(state, params, chem, current.brain, cfg, n_steps, transition=transition)
        if learning is not None:
            learning.add(end)
        if record and isinstance(env, (Terraces, MixedTerrain)):
            data["plateau"], data["plateau_y"] = env.plateau(state.cells, chem, ids)
        if detail:
            data.update(terrain=state.cells.material, shadow=weather.protection)
        yield {"seeds": ids, **{k: t.cpu().numpy() for k, t in data.items()}}


def collect(agent, trial, start, worlds, **kwargs):
    """Return a contiguous, world-major set of trajectories even when the evaluator uses multiple batches."""
    pieces = list(simulate(agent, trial, start, worlds, grouped=True, **kwargs))
    order = range(start, start + worlds) if trial.map_mix is not None else None
    return merge_batches(pieces, order)


def merge_batches(pieces, order=None):
    """Restore the caller's seed order after batching by chemistry, preserving siblings and repeated policies."""
    if len(pieces) == 1:
        return pieces[0]
    data = {key: np.concatenate([x[key] for x in pieces], 0) for key in pieces[0]}
    if order is None:
        return data
    positions = {int(seed): i for i, seed in enumerate(order)}
    index = np.argsort([positions[int(seed)] for seed in data["seeds"]], kind="stable")
    return {key: values[index] for key, values in data.items()}


def scores(track):
    fields = dict(zip(FIELDS, np.moveaxis(track, -1, 0), strict=True))
    return (fields["after_energy"] * fields["survived"]).mean(axis=(1, 2), dtype=np.float64)


def crop_bites(gain, aimed, values, names):
    """Identify seed and fruit meals, including carried bites aimed at air or the world boundary."""
    if gain.shape != aimed.shape or len(gain) != len(values) or gain.shape[1] % values.shape[1]:
        raise ValueError("The crop calendar must match each map and evenly divide the recorded interval")
    if values.shape[-1] != 2 or (values[..., 0] == values[..., 1]).any():
        raise ValueError("The two crop values must be distinct")
    carried_targets = [i for i, name in enumerate(names) if name in ("air", "bedrock")]
    inventory = (gain > 0) & np.isin(aimed, carried_targets)
    result = np.where(gain > 0, aimed.astype(np.int32, copy=False), -1)
    for i, name in enumerate(("seed", "fruit")):
        expected = values[:, :, i].repeat(gain.shape[1] // values.shape[1], 1)[..., None]
        material = names.index(name)
        if ((result == material) & (gain != expected)).any():
            raise ValueError("The recorded crop and its energy do not match the calendar")
        result[inventory & (gain == expected)] = material
    return result
