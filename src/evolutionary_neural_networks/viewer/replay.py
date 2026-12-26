"""Reconstruct one training layout with the saved champion in each evolved slot."""

import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.matter.scripted.comm import ScriptedScout
from evolutionary_neural_networks.matter.world import alive_means, init_world, step_world
from evolutionary_neural_networks.scenarios.evaluation.building import STEP_UP
from evolutionary_neural_networks.scenarios.evaluation.foraging import TRAIN_SEED_MOD
from evolutionary_neural_networks.scenarios.stage_common import train_worlds
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.scenarios.tasks import comm, lifetime, stage2
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation
from evolutionary_neural_networks.viewer.runs import integer


def _living_metrics(bodies):
    return dict(zip(("alive_count", "energy_mean", "health_mean"), alive_means(bodies), strict=True))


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
        if stage == "comm":
            self._chem = comm.comm_chem(self._chem)
        if stage == "stage2" and args["curriculum"] != "lifetime":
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

    def _prepare_lifetime(self, seed, periods, meal_rest):
        plan = tuple(map(jnp.asarray, lifetime.schedule(seed, periods, self.limit)))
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

        @jax.jit
        def advance(state, genomes):
            nxt, _ = lifetime.transition(sites, state, genomes, self._brain, cfg, pair, plan, meal_rest=meal_rest)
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
        self._trial_limit = self.limit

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
            if self._trial is not None:
                self.limit = self._trial_limit
            self._history.clear()
            self._epoch += 1
        self._publish(self.initial, None)

    def step_once(self):
        if self.unlimited or self._step < self.limit:
            if self._trial is None:
                super().step_once()
            else:
                started = time.perf_counter()
                self._carry, finished = self._transition(self._carry, jnp.int32(self._step))
                world = self._carry[0]
                metrics, finished = jax.device_get((_living_metrics(world.bodies), finished))
                if finished:
                    self.limit = int(world.step)
                self._publish(world, metrics)
                self._record_speed(started)
        if self._episode_ended():
            self.control({"action": "pause"})
