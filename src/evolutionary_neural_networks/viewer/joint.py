"""Run a saved joint policy one decision at a time on the viewer's CPU."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, partners, rollout, thermogenesis, wind
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.weather import Weather
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, eval_keys, single_grouped, world_sequence
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.world import WorldState, resolve_step
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, POSE_WIDTH, HeatExchange
from evolutionary_neural_networks.tensors import tree_map
from evolutionary_neural_networks.viewer import joint_catalog
from evolutionary_neural_networks.viewer.joint_trace import RecordedTrace, _array
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig
from evolutionary_neural_networks.viewer.replay import _Episode, _Foraging, _living_metrics
from evolutionary_neural_networks.viewer.runs import integer


class UnsupportedCheckpoint(ValueError):
    """The saved joint model cannot run with this version of the foraging policy."""


def _agent(directory, seed):
    if directory.is_symlink() or any((directory / name).is_symlink() for name in ("body.npz", "values.npz")):
        raise ValueError("Choose a local joint checkpoint")
    _, reason = joint_catalog.readouts(directory / "values.npz")
    if reason:
        raise UnsupportedCheckpoint(reason)
    try:
        return checkpoint.initialize(seed, directory)
    except (KeyError, ValueError) as error:
        raise UnsupportedCheckpoint(f"Cannot load this joint checkpoint ({error})") from error


def _ecosystem(item):
    options = item["options"]
    defaults = {"grid": stage1_defaults.GRID, "season_steps": 0}
    custom = {key: options[key] for key, value in defaults.items() if options.get(key, value) != value}
    try:
        return Ecosystem(
            item["steps"], options["interval"], item["density"], habitat=item["habitat"], spawn=item["spawn"], **custom
        )
    except TypeError as error:
        raise ValueError(f"Unsupported joint world settings {custom}") from error


def _single(batch):
    return tree_map(lambda t: t[0], batch)


def load(item, index):
    """Honor the catalog's advertised playback mode even when the files change between requests."""
    if item.get("playback_error"):
        raise UnsupportedCheckpoint(item["playback_error"])
    if "trial" in item.get("options", {}):
        return SeasonalTrace(item, index)
    if item.get("recorded_trace"):
        return RecordedTrace(item, index, _ecosystem(item))
    return JointForaging(item, index)


class _BatchedEpisode(_Episode[WorldState]):
    def _encode_snapshot(self, state):
        # Private experience is indexed by body. Only the physical frame has one removable world axis.
        frame = environment.Frame(state.cells, state.bodies, state.key, state.tick, state.step)
        return super()._encode_snapshot(_single(frame))


class JointForaging(_BatchedEpisode):
    """Preserve both bodies' private memories throughout a live validation or example episode."""

    @torch.no_grad()
    def __init__(self, item, index):
        index = integer(index, "world", 0, item["seeds"] - 1)
        options = item["options"]
        seed = item["world_seeds"][index]
        with torch.device("cpu"):
            key = eval_keys(options["key_seed"], item["seeds"])[index]
            agent = _agent(Path(item["id"]), seed)
            game = _ecosystem(item)
            state, seeds, chem, cfg = next(game.worlds(agent, [(seed, key)]))
            agent = partners.expand(agent, len(seeds))
            config = MatterSimConfig(
                *cfg.grid.shape, num_agents=cfg.max_agents, seed=seed, physics_ticks=cfg.physics_ticks
            )
            super().__init__(config, chem=chem, brain=agent.brain)
            self._world_cfg = cfg
            self.initial, plan = rollout.begin(state, seeds, agent, chem, game.steps, game.interval)
            self._genomes = tree_map(torch.Tensor.contiguous, single_grouped(agent.genome, cfg.max_agents, len(seeds)))
            self._decision = partial(
                rollout.advance,
                chem=chem,
                agent=agent,
                config=cfg,
                plan=plan,
                interval=game.interval,
                epsilon=options["epsilon"],
                training=False,
                rate_tick=None,
                policy=rollout_actions,
            )
            self.foraging = _Foraging(chem, cfg.max_agents, seed, game.steps, game.interval or None, PLANT_ENERGY)
        self.limit = game.steps
        self.details = joint_catalog.details(item, index, self.limit)
        self.control({"action": "pause"})

    @torch.no_grad()
    def _advance(self, state, genomes):
        assert self.foraging is not None
        after, food, *_ = self._decision(state, genomes)
        bodies = _single(after.bodies)
        self.foraging.update(_single(state.bodies), bodies, food[0])
        return after, _living_metrics(bodies)


def _heat_budget(archive, meta, index, trial, steps):
    if trial.climate.heat_model == "legacy":
        return None
    heat = _array(archive, "heat", index, meta["count"], len(HEAT_FIELDS))
    if meta.get("heat_fields") != list(HEAT_FIELDS) or len(heat) != steps:
        raise ValueError("Invalid seasonal heat budget")
    return heat


def _heating(archive, meta, index, trial, steps):
    if not trial.climate.max_active:
        return None
    fields = thermogenesis.FIELDS
    values = _array(archive, "heating", index, meta["count"], len(fields))
    if meta.get("heating_fields") != list(fields) or len(values) != steps:
        raise ValueError("Invalid seasonal heating effort")
    if values.min() < 0 or values[..., 0].max() > 1:
        raise ValueError("Seasonal heating effort outside its range")
    return values


def _solar(archive, meta, index, trial, steps):
    if not trial.climate.solar_peak:
        return None
    fields = climate.SOLAR_FIELDS
    values = _array(archive, "solar", index, meta["count"], len(fields))
    if meta.get("solar_fields") != list(fields) or len(values) != steps:
        raise ValueError("Invalid seasonal solar heat")
    full, absorbed = values.unbind(-1)
    if absorbed.min() < 0 or full.max() > trial.climate.solar_peak or (absorbed > full).any():
        raise ValueError("Seasonal solar heat outside its range")
    return values


class SeasonalTrace(_BatchedEpisode):
    """Replay archived decisions with the original weather, food calendar and physics keys."""

    @torch.no_grad()
    def __init__(self, item, index):
        index = integer(index, "world", 0, item["seeds"] - 1)
        directory = Path(item["id"])
        meta, path = joint_catalog.seasonal_source(directory)
        if meta["settings"] != item["options"]["settings"] or (meta["seed"], meta["count"]) != (
            item["seed"],
            item["seeds"],
        ):
            raise ValueError("Seasonal recording changed during loading")
        if meta.get("motion_model") != item["options"]["motion_model"]:
            raise ValueError("Seasonal motion model changed during loading")
        if meta["source"] != item["options"]["source"]:
            raise ValueError("Seasonal recording belongs to another checkpoint")
        trial = item["options"]["trial"]
        game = trial.ecosystem()
        self.limit = game.steps
        self.details = joint_catalog.details(item, index, self.limit)
        with torch.device("cpu"), np.load(path, allow_pickle=False) as archive:
            self._frames = _array(archive, "track", index, item["seeds"], len(climate.FIELDS))
            self._heat = _heat_budget(archive, meta, index, trial, self.limit)
            self._heating = _heating(archive, meta, index, trial, self.limit)
            self._solar = _solar(archive, meta, index, trial, self.limit)
            pairs = world_sequence(item["seed"], 1, offset=index)
            seed = pairs[0][0]
            agent = _agent(directory, seed)
            self._wind_sensor = agent.wind_weights is not None
            self._upkeep = trial.upkeep(agent.genome)
            width = N_ACTIONS + int(agent.steering is not None)
            self._poses = None
            if agent.steering is not None:
                self._poses = _array(archive, "pose", index, item["seeds"], POSE_WIDTH)
                if len(self._poses) != self.limit:
                    raise ValueError("Invalid seasonal pose duration")
            self._commands = _array(archive, "command", index, item["seeds"], width)
            if len(self._commands) != self.limit or len(self._frames) != self.limit or self._commands.abs().gt(1).any():
                raise ValueError("Invalid seasonal commands or duration")
            if meta["source"] != checkpoint.fingerprints(directory):
                raise ValueError("Seasonal recording belongs to another checkpoint")
            state, seeds, chem, cfg = next(game.worlds(agent, pairs))
            config = MatterSimConfig(
                *cfg.grid.shape, num_agents=cfg.max_agents, seed=seed, physics_ticks=cfg.physics_ticks
            )
            super().__init__(config, chem=chem, brain=agent.brain)
            self._world_cfg = cfg
            self._legacy_cells = agent.steering is not None and meta.get("motion_model") is None
            if agent.steering is not None:
                state = state.replace(bodies=state.bodies.continuous())
            self.initial = state
            self.weather = Weather.prepare(trial.climate, state.cells, chem, seeds)
            self.harvest = trial.harvest(game, state.cells, chem, seeds)
            if self._legacy_cells and self.harvest is not None:
                self.harvest = replace(self.harvest, legacy_cells=True)
            self.foraging = _Foraging(chem, cfg.max_agents, seed, game.steps, None, PLANT_ENERGY)
            if schedule := trial.nutrition(chem, seeds):
                self.foraging.plan = schedule["plan"][0]
                self.foraging.interval = schedule["interval"]
            self._checked_step(state, 0)
        self.control({"action": "pause"})

    def _check_heat(self, heat, index):
        if self._solar is not None and (
            heat is None or not torch.equal(climate.solar_readings(heat)[0], self._solar[index])
        ):
            raise ValueError(f"Seasonal solar heat differs at step {index + 1}")
        if heat is not None and (self._heat is None or not torch.equal(heat.readings[0], self._heat[index])):
            raise ValueError(f"Seasonal heat budget differs at step {index + 1}")
        if self._heating is not None and (
            heat is None or heat.active_cost is None or not torch.equal(heat.active_cost[0], self._heating[index, :, 1])
        ):
            raise ValueError(f"Seasonal heating cost differs at step {index + 1}")
        self._exchange = heat

    def _checked_step(self, state, index):
        assert self.foraging is not None
        exposed, shadow = climate.expose(state, self.weather, self.harvest)
        chem = self.foraging.active(state.step[0])
        cmd = self._commands[index].unsqueeze(0)
        heat = shadow if isinstance(shadow, HeatExchange) else None
        if heat is not None and self._heating is not None:
            requested = self._heating[None, index, :, 0].contiguous()
            heat = replace(heat, effort=requested, active_cost=torch.empty_like(requested))
        charged = rollout.pay_upkeep(exposed, self._upkeep)
        after, food, _ = resolve_step(
            charged, cmd, None, chem, self._world_cfg, snapshot=False, legacy_cells=self._legacy_cells, heat=heat
        )
        after = adaptation.energy_feedback(state.bodies, after)
        self._check_heat(heat, index)
        if self._poses is not None and not torch.equal(after.bodies.pose[0], self._poses[index]):
            raise ValueError(f"Seasonal pose differs at step {index + 1}")
        actual = climate._record(exposed, after, food, shadow)[0]
        if not torch.equal(actual, self._frames[index]):
            field = int((actual != self._frames[index]).nonzero()[0, 1])
            raise ValueError(f"Seasonal {climate.FIELDS[field]} differs at step {index + 1}")
        return after, food

    def _encode_snapshot(self, state):
        payload = super()._encode_snapshot(state)
        step = payload["step"]
        heat = self._exchange
        if step and heat is not None:
            active = self._frames[step - 1, :, climate.FIELDS.index("alive")]
            payload["foraging"]["heat"] = dict(
                outdoor=heat.outdoor.item(),
                direction=("+x", "-x", "+z", "-z")[heat.direction.item()],
                wind_speed=heat.wind_speed,
                insulation=heat.insulation,
                bodies=[
                    dict(zip(HEAT_FIELDS, row, strict=True)) if alive else None
                    for row, alive in zip(heat.readings[0].tolist(), active, strict=True)
                ],
            )
            if self._heating is not None:
                payload["foraging"]["heat"]["heating"] = self._heating[step - 1].tolist()
            if self._solar is not None:
                payload["foraging"]["heat"]["solar"] = self._solar[step - 1].tolist()
            if self._wind_sensor:
                payload["foraging"]["heat"]["relative"] = wind.observe(state.bodies, heat)[0].tolist()
        return payload

    @torch.no_grad()
    def _advance(self, state, genomes):
        assert self.foraging is not None
        after, food = self._checked_step(state, self._step)
        bodies = _single(after.bodies)
        self.foraging.update(_single(state.bodies), bodies, food[0])
        return after, _living_metrics(bodies)
