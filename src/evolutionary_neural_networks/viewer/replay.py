"""Reconstruct one training layout with the saved champion in each evolved slot."""

import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.scripted.comm import ScriptedScout
from evolutionary_neural_networks.matter.world import alive_means, init_world, step_world
from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, REGION_SIDE, EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.building import DAM, STEP_UP
from evolutionary_neural_networks.scenarios.evaluation.foraging import TRAIN_SEED_MOD, spawn_pos
from evolutionary_neural_networks.scenarios.stage_common import train_keys, train_world_seeds
from evolutionary_neural_networks.scenarios.tasks import comm, lifetime, stage2, stage3
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation
from evolutionary_neural_networks.viewer.runs import integer

GRIDS = {"stage1": (32, 16, 32), "stage2": (20, 10, 20), "stage4_stepup": (14, 10, 14)}


def _replay_options(stage, saved):
    """Estimate missing settings for old runs. Stage 1 uses the defaults before ADR 0022."""
    defaults = {
        "pop": 64,
        "gens": {"stage1": 60, "stage2": 150}.get(stage, 200),
        "agents_per_world": {"stage1": 8, "stage2": 4}.get(stage, 1),
        "steps": {"stage1": 400, "stage2": 400, "stage4_stepup": 300}.get(stage, 500),
    }
    if stage == "comm":
        defaults.update(mode="listener", trials=6, steps=saved.get("steps_per_trial", 60))
    return defaults | saved


def _living_metrics(bodies):
    return dict(zip(("alive_count", "energy_mean", "health_mean"), alive_means(bodies), strict=True))


def _layout(stage, cfg, chem, args, seed, index, gen):
    side = index % 4
    if stage == "stage1":
        worlds = EnvironmentMix.from_options(
            args.get("environment", DEFAULT_ENVIRONMENT),
            args.get("region_side", REGION_SIDE),
            args.get("region_biomes", ""),
        )
        cells = worlds.build(cfg.grid, chem, seed)
        return cells, spawn_pos(cells, chem, cfg.max_agents, args.get("spawn", "spread"), seed), {}
    if stage == "stage2":
        return (*stage2.build_stage2_cells(cfg.grid, chem, seed, cfg.max_agents), {})
    if stage == "stage3":
        return stage3.build_stage3_cells(cfg.grid, chem, seed, side)
    if stage == "comm":
        return comm.build_comm_cells(cfg.grid, chem, seed, side, (index + gen) % 2)
    task = STEP_UP if stage == "stage4_stepup" else DAM
    bricks = args.get("bricks", 14 if task is STEP_UP else 4)
    return task.build_cells(
        cfg.grid, chem, seed, side, n_bricks=bricks, **{task.dimension: args.get(task.dimension, 2)}
    )


def _config(stage, args, seed):
    grid = args.get("grid", GRIDS.get(stage, (16, 10, 16)))
    count = 2 if stage == "comm" else args["agents_per_world"]
    ticks = args.get("physics_ticks", 1 if stage == "comm" else 4)
    return MatterSimConfig(*grid, num_agents=count, seed=seed, physics_ticks=ticks)


def _group_state(state, key, brain, count, groups):
    if groups == 1:
        return state
    # Recover group zero without allocating a batch of full worlds (stage_common.build_batched_states).
    key_a, key_b = jax.random.split(key)
    keys = jax.random.split(key_a, groups * count)[:count]
    carry = jax.vmap(lambda k: brain.initialize_carry(k, None))(keys)
    return state.replace(brain_carry=carry, key=jax.random.split(key_b, groups)[0])


class Replay(MatterSimulation):
    """Run a training episode with the standard viewer transport and playback controls."""

    def __init__(self, item, generation, index):
        stage = item["stage"]
        args = _replay_options(stage, item["options"])
        genome, brain_cfg, meta = load_genome(Path(item["id"]) / "best_genome.npz")
        generation = meta["gen"] if generation is None else generation
        # A checkpoint arrives before the history row of its generation, so the history can be one evaluation behind.
        logged = args["gens"] - 1 if item.get("generation") is None else item["generation"]
        generation = integer(generation, "generation", 0, max(logged, meta["gen"]))
        index = integer(index, "world", 0, item["seeds"] - 1)
        seed = train_world_seeds(item["seed"], generation, item["seeds"], TRAIN_SEED_MOD)[index]
        key = train_keys(item["seed"], generation, item["seeds"])[index]
        brain = GrowingBrain(brain_cfg, float_slots=meta.get("float_slots", 0))
        if meta.get("float_slots"):
            genome = brain.prepare(genome)
        super().__init__(_config(stage, args, seed), brain=brain)
        self.details = dict(id=item["id"], generation=generation, index=index, checkpoint=meta["gen"])
        self.limit = args["steps"]
        self.unlimited = False
        self._world_cfg = replace(self._world_cfg, fluid_flow=item["fluid"])
        self._trial = None
        if stage == "comm":
            self._chem = comm.comm_chem(self._chem)
            self._world_cfg = replace(
                self._world_cfg, body=BodyConfig(signal_channels=2, allow_signal=True, allow_hear=True)
            )
        if stage.startswith("stage4"):
            body = BodyConfig(inventory_size=args.get("inventory_size", 4), allow_place=True)
            self._world_cfg = replace(self._world_cfg, body=body)
        if args.get("vision_rays"):
            body = replace(self._world_cfg.body, vision_rays=True, vision_range=int(args.get("vision_range", 24)))
            self._world_cfg = replace(self._world_cfg, body=body)
        if args.get("eat_cost") is not None:
            body = replace(self._world_cfg.body, eat_cost=float(args["eat_cost"]))
            self._world_cfg = replace(self._world_cfg, body=body)
        if stage == "stage2" and args.get("curriculum") != "lifetime":
            self._prepare_shift(seed, index)
        cfg = self._world_cfg
        cells, spawn, masks = _layout(stage, cfg, self._chem, args, seed, index, generation)
        state = init_world(cfg, self._chem, self._brain, key, spawn_pos=spawn, cells=cells)
        # The worlds after the first `seeds` hold only the finalists, so fewer groups share their random keys.
        genomes = args["finalists"] if args.get("finalists") and index >= args["seeds"] else args["pop"]
        groups = genomes if stage == "comm" else genomes // cfg.max_agents
        self.initial = _group_state(state, key, self._brain, cfg.max_agents, groups)
        self._genomes = tile_genome(genome, cfg.max_agents)
        if stage == "stage2" and args.get("curriculum") == "lifetime":
            self._prepare_lifetime(seed, args["color_periods"])
        if stage == "stage4_stepup":
            self._chem = STEP_UP.rollout_chem(self._chem)
        if stage == "comm":
            self._prepare_comm(genome, args, masks, (index + generation) % 2, key)
        self.control({"action": "pause"})

    def _prepare_lifetime(self, seed, periods):
        plan = tuple(map(jnp.asarray, lifetime.schedule(seed, periods, self.limit)))
        pair = lifetime.chemistry(self._chem)
        sites = lifetime.food_sites(self.initial.cells, self._chem)
        self.details["cue_colors"] = {
            "starts": plan[0].tolist(),
            "colors": plan[2].tolist(),
            "ids": lifetime.cue_ids(self._chem).tolist(),
        }
        self._chem = lifetime.active_chemistry(pair, plan, 0)

        @jax.jit
        def advance(state, genomes):
            nxt, _ = lifetime.transition(sites, state, genomes, self._brain, self._world_cfg, pair, plan)
            return nxt, _living_metrics(nxt.bodies)

        self._step_fn = advance

    def _prepare_shift(self, seed, index):
        a, b = stage2.stage2_chems(self._chem)
        self._chem = a
        polarity, shift = stage2.draw_shift_schedule(seed, self.limit, index % 2)
        brain, cfg = self._brain, self._world_cfg

        @jax.jit
        def advance(state, genomes):
            use_a = (polarity == 0) ^ (state.step >= shift)
            active = a.replace(
                energy=jnp.where(use_a, a.energy, b.energy), toxicity=jnp.where(use_a, a.toxicity, b.toxicity)
            )
            return step_world(state, genomes, active, brain, cfg, rate_tick=state.tick)

        self._step_fn = advance

    def _prepare_comm(self, genome, args, masks, food, key):
        chem = self._chem
        scout = ScriptedScout() if args["mode"] == "listener" else self._brain
        scout_genome = scout.default_params() if isinstance(scout, ScriptedScout) else genome
        ctx = comm.trial_context(chem, scout, self._brain, self._world_cfg, self.limit, args["trials"])
        bodies = self.initial.bodies.replace(facing=jnp.asarray(masks["init_facing"], jnp.int32))
        self.initial = self.initial.replace(bodies=bodies)
        self._trial, transition, self.limit = comm.prepare_trial_scan(
            self.initial,
            scout_genome,
            genome,
            jnp.asarray(masks["west_mask"]),
            jnp.asarray(masks["east_mask"]),
            jnp.int32(food),
            key,
            ctx,
        )
        self._transition = jax.jit(transition)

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
            self._state = self.initial
            self._carry = self._trial
            self._history.clear()
            self._epoch += 1
        self._publish(self.initial, None)

    def step_once(self):
        if self.unlimited or self._step < self.limit:
            if self._trial is None:
                super().step_once()
            else:
                started = time.perf_counter()
                self._carry, _ = self._transition(self._carry, jnp.int32(self._step))
                world = self._carry[0]
                self._publish(world, jax.device_get(_living_metrics(world.bodies)))
                self._record_speed(started)
        if self._episode_ended():
            self.control({"action": "pause"})
