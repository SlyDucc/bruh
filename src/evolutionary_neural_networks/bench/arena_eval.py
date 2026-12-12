"""Runs brains in arena benchmarks and collects episode metrics."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena_defs_extra import (
    BENCHMARK,
    REFERENCE_BRAINS,
    SEED_OFFSET,
    STEPS,
    arena_config,
)
from evolutionary_neural_networks.brains.actions import food_world_actions
from evolutionary_neural_networks.world.setup import build_world, fast_food_arena_step


class GroupArenaResult:
    """Per-agent results for multi-agent arenas (`num_alive >= 1`), shape `(groups * seeds, num_alive)`."""

    food: np.ndarray  # food eaten per agent slot 0..num_alive-1
    steps_alive: np.ndarray
    final_energy: np.ndarray


@dataclasses.dataclass
class TwoGenArenaResult:
    """2-generation cultural transmission results (ADR 0005 Step 5): demonstrator + naive newborn learner."""

    learner_food: np.ndarray  # (pairs * seeds,) total learner food in phase 2
    learner_steps_alive: np.ndarray  # (pairs * seeds,)
    demo_food: np.ndarray  # (pairs * seeds,) demonstrator food in phase 2
    demo_steps_alive: np.ndarray  # (pairs * seeds,)
    learner_food_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner food
    learner_alive_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner alive mask
    learner_poison_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner poison bite indicator (0 or 1)


@dataclasses.dataclass
class ArenaResult:
    """Per-arena results, each an array over arenas."""

    food: np.ndarray  # total food eaten
    steps_alive: np.ndarray
    food_first_half: np.ndarray
    food_second_half: np.ndarray
    final_energy: np.ndarray


class Arena:
    def __init__(
        self,
        source_config: dict,
        source_types: tuple[str, ...],
        steps: int = STEPS,
        benchmark: str = BENCHMARK,
        *,
        num_alive: int | None = None,
    ):
        self.benchmark = benchmark
        self.config = (
            arena_config(source_config, benchmark)
            if num_alive is None
            else arena_config(source_config, benchmark, num_alive=num_alive)
        )
        self.num_alive = int(self.config["ARENA_NUM_ALIVE"])
        self.steps = steps
        self.names = tuple(source_types) + tuple(r for r in REFERENCE_BRAINS if r not in source_types)
        # Compact dead agent padding slots only when every brain ignores extra obs.agents slots
        # (LSTM and MLP flatten obs.agents into their input layer, so their weights depend on AGENT_NUM_VIEW_AGENTS).
        # Keep at least num_alive - 1 view slots so broadcasts/hits still reach every living neighbour identically.
        if set(self.names) <= {"growing", "hebbian", "greedy", "forager", "hunter", "still", "random"}:
            min_view = max(
                int(self.config.get("GROW_VIEW_AGENTS", 2)) if self.config.get("GROW_SOCIAL") else 1,
                self.num_alive - 1,
            )
            if int(self.config["AGENT_NUM_VIEW_AGENTS"]) > min_view:
                self.config["AGENT_NUM_VIEW_AGENTS"] = min_view
                self.config["NUM_AGENTS"] = min_view + self.num_alive
        actions = food_world_actions(self.config, allow_reproduce=False)
        self.world = build_world(self.config, food=True, shares=dict.fromkeys(self.names, 1.0), allowed_actions=actions)
        self.net = self.world.agent.network
        can_fast = (
            bool(self.config.get("NO_BIRTHS", False))
            and float(self.config.get("PUSH_SPEED", 0.0)) == 0.0
            and float(self.config.get("ACT_TERRAIN_ENERGY_GAIN", 0.0)) == 0.0
            and float(self.config.get("ACT_TERRAIN_MOVE_COST", 0.0)) == 0.0
        )
        grow_idx = self.names.index("growing") if "growing" in self.names else None
        self._step_fast = fast_food_arena_step(self.world, self.config, grow_idx) if can_fast else None
        self._run = jax.jit(jax.vmap(self._run_one))
        self._run_grp = jax.jit(jax.vmap(self._run_group))

    def template(self, rng) -> dict:
        """A complete genome with freshly initialized parameters for every brain type."""
        from world.structs import AgentObservation  # JaxLife

        carry = self.net.initialize_carry(rng, (self.config["HSIZE"],))
        return self.net.init(rng, carry, AgentObservation.dummy_obs(self.config))

    def genome(self, brain: str, template: dict, params: dict | None = None) -> dict:
        """A genome of type `brain`: the template's parameters, with `params` ({type: params}) swapped in."""
        merged = {**template["params"], **(params or {})}
        return {"type": jnp.int32(self.names.index(brain)), "params": merged}

    def _prepare(self, genome: dict) -> dict:
        """The run form of one genome: each brain with a `prepare` step builds it once, before the steps."""
        params = dict(genome["params"])
        for name, brain in self.net.brains.items():
            if name in params and hasattr(brain, "prepare"):
                params[name] = brain.prepare(params[name])
        return {**genome, "params": params}

    def _run_one(self, genome, key):
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        use_fast = self._step_fast is not None and bool(self.config.get("NO_BIRTHS", False))
        if use_fast:
            k = self.num_alive
            active_genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), self._prepare(genome))
            a = a.replace(alive=alive, energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0), genome_params=None)
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

            def body(ws, _):
                ws, eat_k = self._step_fast(ws, active_genomes)
                s = ws.agent_states
                return ws, (eat_k[0], s.alive[0], jnp.where(s.alive[0], s.energy[0], 0.0))

            _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
            half = self.steps // 2
            return food.sum(), alive_t.sum(), food[:half].sum(), food[half:].sum(), energy_t[-1]

        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), genome),
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            ws, metrics = self.world.step(ws, None)
            s = ws.agent_states
            return ws, (metrics["eat_gain"].sum(), s.alive.any(), (s.energy * s.alive).sum())

        _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
        half = self.steps // 2
        return food.sum(), alive_t.sum(), food[:half].sum(), food[half:].sum(), energy_t[-1]

    def run(self, genomes: list[dict], seeds: list[int], batch: int = 64) -> ArenaResult:
        """Runs every genome on every seed; results are ordered genome-major (all seeds of genome 0 first)."""
        jobs = [(g, s) for g in range(len(genomes)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))  # one compiled shape for every batch
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(genomes[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(self._run(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs]).astype(np.float64) for i in range(5)]
        return ArenaResult(*cols)

    def _run_group(self, group_genomes, key):
        """Runs `self.num_alive` living agents together (`group_genomes` has leading axis `num_alive`)."""
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        k = self.num_alive
        alive = jnp.arange(n) < k
        no_births = bool(self.config.get("NO_BIRTHS", False))
        if self._step_fast is not None and no_births:
            # Fast path: keep read-only group_genomes out of the scan carry and skip full-world diffs.
            group_genomes = jax.vmap(self._prepare)(group_genomes)
            a = a.replace(alive=alive, energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0), genome_params=None)
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

            def body(ws, _):
                ws, eat_k = self._step_fast(ws, group_genomes)
                s = ws.agent_states
                return ws, (eat_k, s.alive[:k].astype(jnp.float32), s.energy[:k] * s.alive[:k])

            _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
            return food.sum(axis=0), alive_t.sum(axis=0), energy_t[-1]

        # Place the k group genomes in slots 0..k-1 and pad remaining dead slots with slot 0's shape/values.
        idx = jnp.minimum(jnp.arange(n), k - 1)
        gp = jax.tree.map(lambda x: x[idx], group_genomes)
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
            genome_params=gp,
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
        init_ids = ws.agent_states.id[:k, :-3]

        def body(ws, _):
            if no_births:
                ws, metrics = self.world.step(ws, None)
                s = ws.agent_states
                return ws, (metrics["eat_gain"][:k], s.alive[:k].astype(jnp.float32), s.energy[:k] * s.alive[:k])
            # Slow path (NO_BIRTHS=False) sorts and reverses agent slots each step; track via immutable id[:-3].
            pre_idx = jnp.argmax(jnp.all(ws.agent_states.id[:, None, :-3] == init_ids[None, :, :], axis=-1), axis=0)
            ws, metrics = self.world.step(ws, None)
            s = ws.agent_states
            post_idx = jnp.argmax(jnp.all(s.id[:, None, :-3] == init_ids[None, :, :], axis=-1), axis=0)
            return ws, (
                metrics["eat_gain"][pre_idx],
                s.alive[post_idx].astype(jnp.float32),
                s.energy[post_idx] * s.alive[post_idx],
            )

        _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
        return food.sum(axis=0), alive_t.sum(axis=0), energy_t[-1]

    def run_group(self, groups: list[list[dict]], seeds: list[int], batch: int = 64) -> GroupArenaResult:
        """Runs each group of `num_alive` genomes on every seed; ordered group-major, shape `(G * S, num_alive)`."""
        for grp in groups:
            if len(grp) != self.num_alive:
                raise ValueError(f"each group must have {self.num_alive} genomes, got {len(grp)}")
        stacked = [jax.tree.map(lambda *xs: jnp.stack(xs), *grp) for grp in groups]
        jobs = [(g, s) for g in range(len(stacked)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(stacked[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(self._run_grp(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs], axis=0).astype(np.float64) for i in range(3)]
        return GroupArenaResult(*cols)

    def run_two_gen(
        self,
        pairs: list[tuple[dict, dict]],
        seeds: list[int],
        *,
        demo_steps: int = 200,
        learn_steps: int = 400,
        solo_orphan: bool = False,
        batch: int = 64,
    ) -> TwoGenArenaResult:
        """ADR 0005 Step 5 2-generation episode: demonstrator runs `demo_steps`, then naive learner is born fresh.

        Zero Lamarckian weight copying: slot 1's hidden state (`carry`) is freshly initialized at birth via
        `net.initialize_carry`, placed 1 cell from the living demonstrator (or kept dead in phase 1 if
        `solo_orphan=True`, so solo orphan and cross-fostered learners see identical food/polarity states).
        """
        if self.num_alive < 2:
            raise ValueError(f"run_two_gen requires num_alive >= 2, got {self.num_alive}")
        if self._step_fast is None:
            raise ValueError("run_two_gen requires a NO_BIRTHS fast-step food arena")
        cell = float(self.config["CELL_SIZE"])
        world_size = float(self.config["MAP_SIZE"]) * cell
        hsize = int(self.config["HSIZE"])
        init_e = float(self.config["INITIAL_ENERGY"])

        one = functools.partial(
            self._run_two_gen_one,
            solo_orphan=solo_orphan,
            demo_steps=demo_steps,
            learn_steps=learn_steps,
            cell=cell,
            world_size=world_size,
            hsize=hsize,
            init_e=init_e,
        )
        run_fn = jax.jit(jax.vmap(one))
        k = self.num_alive
        stacked = []
        for demo_g, learn_g in pairs:
            grp = [demo_g, learn_g] + [learn_g] * (k - 2)
            stacked.append(jax.tree.map(lambda *xs: jnp.stack(xs), *grp))
        jobs = [(g, s) for g in range(len(stacked)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(stacked[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(run_fn(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs], axis=0).astype(np.float64) for i in range(7)]
        return TwoGenArenaResult(*cols)

    def _run_two_gen_one(
        self, pair_genomes, key, *, solo_orphan, demo_steps, learn_steps, cell, world_size, hsize, init_e
    ):
        pair_genomes = jax.vmap(self._prepare)(pair_genomes)
        k_init, k_born = jax.random.split(key)
        ws = self.world.initialize(k_init)
        a = ws.agent_states
        n = a.alive.shape[0]
        # Phase 1: only slot 0 (demonstrator) lives when not solo_orphan; slot 1 stays unborn (dead).
        alive1 = (jnp.arange(n) == 0) if not solo_orphan else jnp.zeros((n,), dtype=bool)
        a1 = a.replace(alive=alive1, energy=jnp.where(alive1, init_e, 0.0), genome_params=None)
        ws = ws.replace(agent_states=a1, t=jnp.int32(ws.t))

        def step_p1(ws, _):
            ws, _ = self._step_fast(ws, pair_genomes)
            return ws, None

        ws, _ = jax.lax.scan(step_p1, ws, None, demo_steps)

        # Phase 2 birth: spawn slot 1 with brand-new carry (NO weight copying) 1 cell from demonstrator.
        s = ws.agent_states
        fresh_carry = self.net.initialize_carry(k_born, (hsize,))
        hidden2 = jax.tree.map(lambda full, c: full.at[1].set(c), s.hidden_state_params, fresh_carry)
        demo_alive = s.alive[0]
        lx = jnp.where(demo_alive, (s.pos_x[0] + cell) % world_size, s.pos_x[1])
        ly = jnp.where(demo_alive, s.pos_y[0], s.pos_y[1])
        a2 = s.replace(
            alive=s.alive.at[1].set(True),
            energy=s.energy.at[1].set(init_e),
            age=s.age.at[1].set(0.0),
            pos_x=s.pos_x.at[1].set(lx),
            pos_y=s.pos_y.at[1].set(ly),
            hidden_state_params=hidden2,
        )
        ws = ws.replace(agent_states=a2)

        def step_p2(ws, _):
            e_prev = ws.agent_states.energy[1]
            al_prev = ws.agent_states.alive[1]
            ws, eat_k = self._step_fast(ws, pair_genomes)
            st = ws.agent_states
            poison = (al_prev & (eat_k[1] <= 0.0) & ((e_prev - st.energy[1]) > 3.0)).astype(jnp.float32)
            return ws, (
                eat_k[1],
                st.alive[1].astype(jnp.float32),
                eat_k[0],
                st.alive[0].astype(jnp.float32),
                poison,
            )

        _, (l_eat, l_al, d_eat, d_al, l_poi) = jax.lax.scan(step_p2, ws, None, learn_steps)
        return l_eat.sum(), l_al.sum(), d_eat.sum(), d_al.sum(), l_eat, l_al, l_poi
