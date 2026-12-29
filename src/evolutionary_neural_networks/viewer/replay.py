"""Replay a training checkpoint or recorded foraging actions with the original world layout."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.environments import (
    DEFAULT_ENVIRONMENT,
    EnvironmentMix,
    environment_for_seed,
    spawn_pos,
)
from evolutionary_neural_networks.scenarios.evaluation.building import STEP_UP
from evolutionary_neural_networks.scenarios.evaluation.foraging import TRAIN_SEED_MOD, holdout_pairs
from evolutionary_neural_networks.scenarios.foraging.benchmark import layout_digest
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedScout
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, train_worlds, with_plant_energy
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.scenarios.tasks import adaptation, comm, lifetime, stage2
from evolutionary_neural_networks.scenarios.world import (
    WorldState,
    alive_means,
    food_energy_gain,
    init_world,
    step_world,
)
from evolutionary_neural_networks.scenarios.world.brain_io import decode_actions
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import N_ACTIONS, SCALAR_INPUTS, signal_array
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation
from evolutionary_neural_networks.viewer.runs import (
    FOOD_DENSITY,
    FOOD_INTERVAL,
    FRUIT_DECAY,
    PLANT_ENERGY_KEY,
    RECORDING,
    SIGNAL_CHANNELS,
    integer,
    recording_layout,
    recording_region,
    recording_worlds,
)


def _living_metrics(bodies):
    return dict(zip(("alive_count", "energy_mean", "health_mean"), alive_means(bodies), strict=True))


def _group_state(state, key, brain, count, groups):
    if groups == 1:
        return state
    # Recover group zero without allocating a batch of full worlds (stage_common.build_batched_states).
    key_a, key_b = rng.split(key)
    keys = rng.split(key_a, groups * count)[:count]
    carry = torch.vmap(lambda k: brain.initialize_carry(k, None))(keys)
    return state.replace(brain_carry=carry, key=rng.split(key_b, groups)[0])


class _Foraging:
    """Keep the displayed reserves, meals and changing food values on the same frame as the world."""

    def __init__(self, chem, count, seed, steps, interval, plant_energy):
        self.chem = with_plant_energy(chem, plant_energy)
        self.interval = interval
        self.show_values = plant_energy is not None
        self.plan = (
            None if interval is None else adaptation.schedule(chem, seed, steps, interval, plant_energy=plant_energy)
        )
        self.crops = torch.tensor([name in adaptation.FOODS for name in chem.names])
        self.meals = torch.zeros(count, dtype=torch.int32)
        self.score = torch.zeros(count)
        self.delta = torch.zeros(count)

    def reset(self):
        self.meals.zero_()
        self.score.zero_()
        self.delta.zero_()

    def active(self, step):
        if self.plan is None:
            return self.chem
        return adaptation.active_chemistry(self.chem, self.plan, step, self.interval)

    def update(self, before, after, food):
        self.meals += food > 0
        self.score += food_energy_gain(before, after, food)
        self.delta = torch.where(before.alive, after.energy - before.energy, 0.0)

    def snapshot(self, state, body):
        cells = self.crops[state.cells.material.long()].sum()
        data: dict = dict(
            cells=int(cells), meals=self.meals.tolist(), score=self.score.tolist(), energy_delta=self.delta.tolist()
        )
        if self.show_values:
            values = self.active(state.step).energy[adaptation.food_ids(self.chem)].tolist()
            data["food_values"] = dict(zip(adaptation.FOODS, values, strict=True))
        if body.signal_channels == 1:
            # The published frame holds this step's emissions and the next decision's sensor inputs.
            ears = environment.observe(state, self.chem, body).scalar[:, SCALAR_INPUTS:]
            data["calls"] = dict(
                sent=signal_array(state.bodies, body)[:, 0].tolist(),
                heard=ears[:, 0].tolist(),
                forward=ears[:, 1].tolist(),
                right=ears[:, 2].tolist(),
            )
        return data


class _Episode[State](MatterSimulation):
    """Share bounded playback, restart and pause behavior between replays."""

    initial: State
    limit: int
    unlimited = False
    foraging: _Foraging | None = None

    def control(self, cmd):
        if cmd.get("action") == "resume" and self._episode_ended():
            super().control({"action": "reset"})  # Play the episode again, as a video player does.
        return super().control(cmd)

    def _episode_ended(self):
        return not self.unlimited and self._step >= self.limit

    def _status_locked(self):
        return {**super()._status_locked(), "episode_steps": None if self.unlimited else self.limit}

    def reset_state(self, seed=None):
        with self._lock:
            if self.foraging is not None:
                self.foraging.reset()
            self._state = self.initial
            self._history.clear()
            self._epoch += 1
        self._publish(self.initial, None)

    def _encode_snapshot(self, state):
        payload = super()._encode_snapshot(state)
        if self.foraging is not None:
            payload["foraging"] = self.foraging.snapshot(state, self._world_cfg.body)
        return payload

    def step_once(self):
        if not self._episode_ended():
            self._play_step()
        if self._episode_ended():
            self.control({"action": "pause"})

    def _play_step(self):
        super().step_once()


class Replay(_Episode[WorldState]):
    """Run a training episode with the standard viewer transport and playback controls."""

    def __init__(self, item, generation, index):
        stage = item["stage"]
        definition = STAGES[stage]
        args = definition.settings(item["options"])
        genome, brain_cfg, meta = load_genome(Path(item["id"]) / "best_genome.npz")
        generation = meta["gen"] if generation is None else generation
        # A checkpoint arrives before the history row of its generation, so the history can be one evaluation behind.
        logged = args["gens"] - 1 if item.get("generation") is None else item["generation"]
        generation = integer(generation, "generation", 0, max(logged, meta["gen"]))
        index = integer(index, "world", 0, item["seeds"] - 1)
        extra = args.get("finalist_seeds", 0)
        seed, key = train_worlds(item["seed"], generation, item["seeds"] - extra, extra, TRAIN_SEED_MOD)[index]
        brain = make_brain(brain_cfg, float_slots=meta.get("float_slots", 0))
        if meta.get("float_slots"):
            genome = brain.prepare(genome)
        cfg = MatterSimConfig(
            *args["grid"], num_agents=args["agents_per_world"], seed=seed, physics_ticks=args["physics_ticks"]
        )
        super().__init__(cfg, brain=brain)
        self.details = dict(id=item["id"], generation=generation, index=index, checkpoint=meta["gen"])
        self.limit = args["steps"]
        self.unlimited = False
        self._world_cfg = replace(self._world_cfg, fluid_flow=item["fluid"], body=definition.body(args))
        self._trial = None
        if stage in ("stage1", "stage2") and args.get("plant_energy") is not None:
            interval = args["food_interval"] if stage == "stage2" else None
            self._prepare_ecosystem(seed, interval, args["plant_energy"])
        if stage == "comm":
            self._chem = comm.comm_chem(self._chem)
        if stage == "stage2" and args["curriculum"] == "classic":
            self._prepare_shift(seed, index)
        cfg = self._world_cfg
        cells, spawn, masks = definition.layout(cfg.grid, self._chem, args, seed, index, generation)
        state = init_world(cfg, self._chem, self._brain, key, spawn_pos=spawn, cells=cells)
        # The worlds after the first `seeds` hold only the finalists, so fewer groups share their random keys.
        genomes = args["finalists"] if args.get("finalists") and index >= args["seeds"] else args["pop"]
        groups = definition.groups(args, genomes)
        self.initial = _group_state(state, key, self._brain, cfg.max_agents, groups)
        self._genomes = tile_genome(genome, cfg.max_agents)
        if stage == "stage2" and args["curriculum"] == "lifetime":
            self._prepare_lifetime(seed, args["color_periods"], args["meal_rest"])
        if stage == "stage4_stepup":
            self._chem = STEP_UP.rollout_chem(self._chem)
        if stage == "comm":
            self._prepare_comm(genome, args, masks, (index + generation) % 2, key)
        self.control({"action": "pause"})

    def _prepare_ecosystem(self, seed, interval, plant_energy):
        stats = _Foraging(self._chem, self._world_cfg.max_agents, seed, self.limit, interval, plant_energy)
        self.foraging = stats
        self._chem = stats.chem

        def advance(state, genomes):
            if interval is None:
                nxt, metrics = step_world(state, genomes, self._chem, self._brain, self._world_cfg)
            else:
                nxt, metrics = adaptation.transition(
                    state, genomes, self._chem, self._brain, self._world_cfg, plan=stats.plan, interval=interval
                )
            stats.update(state.bodies, nxt.bodies, metrics["food_eaten"])
            return nxt, _living_metrics(nxt.bodies)

        self._step_fn = advance

    def _prepare_lifetime(self, seed, periods, meal_rest):
        plan = tuple(map(torch.as_tensor, lifetime.schedule(seed, periods, self.limit)))
        pair, cfg = lifetime.chemistry(self._chem), self._world_cfg
        if meal_rest:
            pair, cfg = lifetime.meals_only(pair, cfg)
            self.initial = lifetime.start_awake(self.initial)
        sites = lifetime.food_sites(self.initial.cells, self._chem)
        self.details["cue_colors"] = {
            "starts": plan[0].tolist(),
            "colors": plan[2].tolist(),
            "ids": lifetime.cue_ids(self._chem).tolist(),
        }
        self._chem = lifetime.active_chemistry(pair, plan, 0)

        def advance(state, genomes):
            nxt, _ = lifetime.transition(sites, state, genomes, self._brain, cfg, pair, plan, meal_rest=meal_rest)
            return nxt, _living_metrics(nxt.bodies)

        self._step_fn = advance

    def _prepare_shift(self, seed, index):
        a, b = stage2.stage2_chems(self._chem)
        self._chem = a
        polarity, shift = stage2.draw_shift_schedule(seed, self.limit, index % 2)
        brain, cfg = self._brain, self._world_cfg

        def advance(state, genomes):
            use_a = (polarity == 0) ^ (state.step >= shift)
            active = a.replace(
                energy=torch.where(use_a, a.energy, b.energy), toxicity=torch.where(use_a, a.toxicity, b.toxicity)
            )
            return step_world(state, genomes, active, brain, cfg, rate_tick=state.tick)

        self._step_fn = advance

    def _prepare_comm(self, genome, args, masks, food, key):
        chem = self._chem
        scout = ScriptedScout() if args["mode"] == "listener" else self._brain
        scout_genome = scout.default_params() if isinstance(scout, ScriptedScout) else genome
        ctx = comm.trial_context(chem, scout, self._brain, self._world_cfg, self.limit, args["trials"])
        bodies = self.initial.bodies.replace(facing=torch.as_tensor(masks["init_facing"], dtype=torch.int32))
        self.initial = self.initial.replace(bodies=bodies)
        self._trial, transition, self.limit = comm.prepare_trial_scan(
            self.initial,
            scout_genome,
            genome,
            torch.as_tensor(masks["west_mask"]),
            torch.as_tensor(masks["east_mask"]),
            torch.as_tensor(food, dtype=torch.int32),
            key,
            ctx,
        )
        self._transition = transition
        self._trial_limit = self.limit

    def reset_state(self, seed=None):
        self._carry = self._trial
        if self._trial is not None:
            self.limit = self._trial_limit
        super().reset_state(seed)

    def _play_step(self):
        if self._trial is None:
            return super()._play_step()
        started = time.perf_counter()
        self._carry, finished = self._transition(self._carry, self._step)
        world = self._carry[0]
        if finished:
            self.limit = int(world.step)
        self._publish(world, _living_metrics(world.bodies))
        self._record_speed(started)


def _recorded_environment(archive, world_count):
    habitat, spawn, digests = recording_layout(archive, world_count)
    decay = np.asarray(archive.get(FRUIT_DECAY, False))
    if decay.ndim or decay.dtype.kind != "b":
        raise ValueError("Expected a boolean fruit_decays_to_seed scalar")
    density = np.asarray(archive.get(FOOD_DENSITY, 0.0))
    if density.ndim or density.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric extra_food_density scalar")
    worlds = EnvironmentMix.from_options(habitat, extra_food_density=density.item())
    interval = None
    if FOOD_INTERVAL in archive.files:
        value = np.asarray(archive[FOOD_INTERVAL])
        if value.ndim or value.dtype.kind not in "iu" or value.item() <= 0:
            raise ValueError("Expected a positive integer food_interval")
        interval = value.item()
    plant = None if interval is None else PLANT_ENERGY
    if PLANT_ENERGY_KEY in archive.files:
        value = np.asarray(archive[PLANT_ENERGY_KEY])
        if value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value):
            raise ValueError("Expected a finite numeric plant_energy scalar")
        plant = value.item()
    return worlds, spawn, digests, interval, plant, decay.item(), *recording_region(archive)


def _recorded_world(path, index):
    if path.is_symlink():
        raise ValueError("Choose a local recording")
    with np.load(path, allow_pickle=False) as archive:
        seeds, keys = recording_worlds(archive)
        index = integer(index, "world", 0, len(seeds) - 1)
        seed = seeds[index]
        key = holdout_pairs(len(seeds))[index][1] if keys is None else torch.as_tensor(keys[index])
        settings = _recorded_environment(archive, len(seeds))
        channels = np.asarray(archive.get(SIGNAL_CHANNELS, 0))
        if channels.ndim or channels.dtype.kind not in "iu" or channels.item() not in (0, 1):
            raise ValueError("Expected signal_channels to be the integer 0 or 1")
        commands = archive[str(seed)]
    if not isinstance(commands, np.ndarray) or commands.ndim != 3:
        raise ValueError("Expected an array of actions for each world")
    if not len(commands) or not commands.shape[1]:
        raise ValueError("Expected recorded steps and agent slots")
    if commands.shape[-1] != N_ACTIONS or commands.dtype not in (np.int8, np.float32):
        raise ValueError(f"Expected {N_ACTIONS} int8 or float32 motor outputs per slot")
    if not np.isfinite(commands).all() or (commands < -1).any() or (commands > 1).any():
        raise ValueError("Expected finite motor outputs in [-1, 1]")
    return seed, key, settings, channels.item(), torch.as_tensor(commands, dtype=torch.float32)


class RecordedForaging(_Episode[environment.Frame]):
    """Replay sampled actions with the recorded food supply, food changes and physics key."""

    def __init__(self, item, index):
        seed, key, settings, channels, commands = _recorded_world(Path(item["id"]) / RECORDING, index)
        worlds, spawn, digests, interval, plant, decay, grid, season_steps = settings
        count = commands.shape[1]
        config = MatterSimConfig(*grid, num_agents=count, seed=seed, physics_ticks=stage1_defaults.PHYSICS_TICKS)
        super().__init__(config, chem=compile_catalog(fruit_decays_to_seed=decay))
        self._world_cfg = replace(
            self._world_cfg,
            body=replace(self._world_cfg.body, signal_channels=channels),
            season_ticks=season_steps * config.physics_ticks,
        )
        self.foraging = _Foraging(self._chem, count, seed, len(commands), interval, plant)
        self._chem = self.foraging.chem
        cells = worlds.build(self._world_cfg.grid, self._chem, seed)
        positions = torch.as_tensor(spawn_pos(cells, self._chem, count, layout=spawn, seed=seed), dtype=torch.int32)
        self.initial = environment.reset(self._world_cfg, self._chem, key, positions, cells)
        if digests is not None:
            actual = layout_digest(self.initial.cells.material, self.initial.bodies.pos)
            if not np.array_equal(actual, digests[index]):
                raise ValueError(f"Recorded layout differs for seed {seed}. Use the original Sim world generator.")
        self.limit = len(commands)
        self.details = dict(id=item["id"], index=index, recording=True, steps=self.limit)
        if grid != stage1_defaults.GRID or season_steps:
            self.details.update(grid=grid, season_steps=season_steps)
        if worlds.names != (DEFAULT_ENVIRONMENT,):
            self.details["habitat"] = environment_for_seed(worlds.names, seed)
        if spawn != "spread":
            self.details["spawn"] = spawn
        self._actions = decode_actions(commands)
        self.control({"action": "pause"})

    def _advance(self, state, genomes):
        assert self.foraging is not None
        actions = environment.Actions(*(part[self._step] for part in self._actions))
        chem = self.foraging.active(state.step)
        nxt, food, _, _ = environment.step_with_metrics(state, actions, chem, self._world_cfg, snapshot=False)
        self.foraging.update(state.bodies, nxt.bodies, food)
        return nxt, _living_metrics(nxt.bodies)
