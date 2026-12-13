"""Growing Hebbian brain in matter mode: fixed max size, active masks, CTRNN recurrence, and RigL growth.

Fixed shapes for JAX `vmap`/`jit`: `N_in` inputs (spatial channels through the plastic retina when
`GROW_RETINA` is on, else flattened, plus scalar senses), `H_max` hidden slots starting inactive, and
always-active outputs. All computational nodes read the full node vector through one weight matrix and
update once per step; `node_mask`/`conn_mask` gate activity, updates, and noise. Each connection uses
three-factor Hebbian plasticity with eligibility traces, decay, and Oja shrinkage (see `brains/plasticity.py`
and the stage helpers in `growing_step.py`/`growing_synapses.py`). Hebbian RigL growth/pruning during life
sprouts inactive synapses whose causal score `pre * post * M(t)` exceeds `exp(log_theta_grow)` and prunes
weak synapses held under threshold. The world supplies `reward_delta` and `born`, so
`M(t) = tanh(reward_delta / M_SCALE)`, or `REPRODUCE_SIGNAL` on a birth step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing_config import (
    _HORMONE_CHAN_KEYS,
    _HORMONE_NODE_KEYS,
    _HORMONE_ZERO_KEYS,
    DEFAULT_HIDDEN_MAX,
    DEFAULT_INIT_CONNS,
    GROW_SAMPLE_FLOOR,
    HORMONE_WEIGHT_THRESH,
    NEW_CONN_STD,
    UNIT_START,
    _fmix32,
    _valid_pair_mask,
    enforce_masks,
    grow_candidates,
    growing_n_hormones,
    growing_n_outputs,
    hash_uniform,
    hormone_weight_count,
    hormones_off,
    hormones_phasic_enabled,
    learning_off,
    lifetime_rigl_enabled,
    network_size,
    pc_off,
    phasic_off,
    predictive_enabled,
    retina_enabled,
    retina_off,
    stdp_enabled,
    stdp_off,
    stochastic_round,
    synapse_count,
    synapse_levels,
    synapse_slots,
    upgrade_genome,
)
from evolutionary_neural_networks.brains.growing_step import (
    _modulator_signal,
    _next_carry,
    _node_masks,
    _recurrent_step,
    _rigl_params,
    _step_rng,
    _update_hormones,
    _update_predictive_coding,
    _update_retina,
    _update_traces,
)
from evolutionary_neural_networks.brains.growing_synapses import (
    _apply_oja_homeostasis,
    _prune_synapses,
    _setup_synapses,
    _update_synapses,
)
from evolutionary_neural_networks.brains.growing_synapses import (
    size_cost as _size_cost,
)
from evolutionary_neural_networks.brains.growing_synapses import (
    synapse_list as _synapse_list,
)
from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.brains.mutate import crossover_growing, mutate_growing
from evolutionary_neural_networks.brains.plasticity import INIT_WEIGHT_STD, OJA_START, RETAIN_MAX, W_MAX

__all__ = [
    "DEFAULT_HIDDEN_MAX",
    "DEFAULT_INIT_CONNS",
    "GROW_SAMPLE_FLOOR",
    "HORMONE_WEIGHT_THRESH",
    "NEW_CONN_STD",
    "UNIT_START",
    "GrowingBrain",
    "_HORMONE_CHAN_KEYS",
    "_HORMONE_NODE_KEYS",
    "_HORMONE_ZERO_KEYS",
    "_fmix32",
    "_valid_pair_mask",
    "crossover_growing",
    "enforce_masks",
    "grow_candidates",
    "growing_n_hormones",
    "growing_n_outputs",
    "hash_uniform",
    "hormone_weight_count",
    "hormones_off",
    "hormones_phasic_enabled",
    "learning_off",
    "lifetime_rigl_enabled",
    "mutate_growing",
    "network_size",
    "pc_off",
    "phasic_off",
    "predictive_enabled",
    "retina_enabled",
    "retina_off",
    "stdp_enabled",
    "stdp_off",
    "stochastic_round",
    "synapse_count",
    "synapse_levels",
    "synapse_slots",
    "upgrade_genome",
]


class GrowingBrain:
    """Matter-mode growing brain with `initialize_carry`, `init`, and `apply` over `BrainObs`."""

    def __init__(self, config: dict):
        self.config = config
        # Unknown legacy keys in loaded checkpoint configs are ignored; only `BRAIN_IO` is validated.
        self.brain_io = str(config.get("BRAIN_IO", "matter"))
        if self.brain_io != "matter":
            raise ValueError(f"BRAIN_IO must be 'matter', not {self.brain_io!r}")
        self.matter = True
        self.n_hormones = growing_n_hormones(config)
        self.hormones_phasic = hormones_phasic_enabled(config)
        self.stdp = stdp_enabled(config)
        self.lifetime_rigl = lifetime_rigl_enabled(config)
        self.levels = synapse_levels(config)
        self.slots = synapse_slots(config)
        self.candidates = grow_candidates(config)
        self.list_rigl = bool(self.slots) and self.lifetime_rigl
        self.dense_rigl = self.lifetime_rigl and not self.slots
        self.retina = retina_enabled(config)
        self.predictive = predictive_enabled(config)
        self.n_spatial = int(config["BRAIN_SPATIAL_CELLS"])
        self.c_cell = int(config["BRAIN_SPATIAL_CHANNELS"])
        self.c_ret = int(config.get("BRAIN_RETINA_OUT_CHANNELS", 2))
        self.n_scalar = int(config["BRAIN_SCALAR_INPUTS"])
        self.n_in = self.n_spatial * (self.c_ret if self.retina else self.c_cell) + self.n_scalar
        self.ret_shape = (self.c_cell, self.c_ret)
        self.out_logits = tuple(range(int(config["BRAIN_N_OUTPUTS"])))
        self.h_max = int(config.get("GROW_HIDDEN_MAX", DEFAULT_HIDDEN_MAX))
        self.n_out = len(self.out_logits)
        self.m = self.h_max + self.n_out
        self.n_nodes = self.n_in + self.m
        self.init_conns = int(config.get("GROW_INIT_CONNS", DEFAULT_INIT_CONNS))
        self.cost_synapse = float(config.get("GROW_COST_SYNAPSE", 0.0))
        self.cost_neuron = float(config.get("GROW_COST_NEURON", 0.0))
        self.cost_hormone = float(config.get("GROW_COST_HORMONE", 0.0))
        if self.h_max < 0:
            raise ValueError(f"GROW_HIDDEN_MAX must be 0 or more, not {self.h_max}")
        if self.init_conns < 1:
            raise ValueError(f"GROW_INIT_CONNS must be at least 1, not {self.init_conns}")
        if self.cost_synapse < 0 or self.cost_neuron < 0 or self.cost_hormone < 0:
            raise ValueError("GROW_COST_SYNAPSE, GROW_COST_NEURON, and GROW_COST_HORMONE must be 0 or more")
        if not 0 <= self.levels <= 127:
            raise ValueError(f"GROW_SYNAPSE_LEVELS must be from 0 to 127, not {self.levels}")
        if self.levels and (self.dense_rigl or self.predictive):
            raise ValueError(
                "GROW_SYNAPSE_LEVELS needs GROW_PREDICTIVE False, and GROW_LIFETIME_RIGL False unless "
                "GROW_SYNAPSE_SLOTS > 0"
            )
        if self.slots < 0 or (self.slots and not self.levels):
            raise ValueError(f"GROW_SYNAPSE_SLOTS must be 0, or more than 0 with GROW_SYNAPSE_LEVELS, not {self.slots}")
        if self.list_rigl and self.candidates < 1:
            raise ValueError(f"GROW_CANDIDATES must be at least 1, not {self.candidates}")

    def initialize_carry(self, rng, input_shape):
        """A newborn's state: zero weights, traces, growth scores, prune ages, node states, and cost tracker."""
        m, n_nodes = self.m, self.n_nodes
        carry = {
            "node_mask": jnp.zeros((m,), jnp.bool_),
            "state": jnp.zeros((m,), jnp.float32),
            "last_pre": jnp.zeros((n_nodes,), jnp.float32),
            "last_energy": jnp.zeros((), jnp.float32),
            "last_cost": jnp.zeros((), jnp.float32),
            "started": jnp.zeros((), jnp.bool_),
            "rng": rng,
        }
        if self.slots:
            # Synapse list brains: one level and one trace for each list entry (the wiring comes from the genome).
            carry["syn_level"] = jnp.zeros((self.slots,), jnp.int8)
            carry["syn_e"] = jnp.zeros((self.slots,), jnp.float32)
            if self.list_rigl:
                # Lifetime growth: the wiring changes during life, so it lives here, with prune ages and the
                # candidate pool (source, target, running Hebbian score) that new synapses come from.
                carry["syn_src"] = jnp.zeros((self.slots,), jnp.int32)
                carry["syn_dst"] = jnp.zeros((self.slots,), jnp.int32)
                carry["syn_on"] = jnp.zeros((self.slots,), jnp.bool_)
                carry["syn_age"] = jnp.zeros((self.slots,), jnp.int16)
                carry["cand_src"] = jnp.zeros((self.candidates,), jnp.int32)
                carry["cand_dst"] = jnp.zeros((self.candidates,), jnp.int32)
                carry["cand_score"] = jnp.zeros((self.candidates,), jnp.float32)
                carry["grow_step"] = jnp.zeros((), jnp.int32)
        else:
            carry["e"] = jnp.zeros((m, n_nodes), jnp.float32)
            carry["conn_mask"] = jnp.zeros((m, n_nodes), jnp.bool_)
        if self.levels and not self.slots:
            carry["level"] = jnp.zeros((m, n_nodes), jnp.int8)
        elif not self.levels:
            carry["w"] = jnp.zeros((m, n_nodes), jnp.float32)
        if self.dense_rigl:
            carry["grow_score"] = jnp.zeros((m, n_nodes), jnp.float32)
            carry["prune_age"] = jnp.zeros((m, n_nodes), jnp.int16)
        if self.n_hormones > 0:
            carry["hormones"] = jnp.zeros((self.n_hormones,), jnp.float32)
        if self.retina:
            carry["ret_w"] = jnp.zeros(self.ret_shape, jnp.float32)
            carry["ret_e"] = jnp.zeros(self.ret_shape, jnp.float32)
        if self.predictive:
            # ADR 0004: plastic prediction P (n_in, m), feedback Q (h_max, n_in), last prediction, and homeo tracker.
            k_rng, k_q = jax.random.split(rng)
            carry["rng"] = k_rng
            carry["pc_P"] = jnp.zeros((self.n_in, m), jnp.float32)
            q_scale = 1.0 / jnp.sqrt(max(self.n_in, 1))
            carry["pc_Q"] = q_scale * jax.random.normal(k_q, (self.h_max, self.n_in), dtype=jnp.float32)
            carry["pc_x_hat"] = jnp.zeros((self.n_in,), jnp.float32)
            carry["pc_err_mse"] = jnp.zeros((), jnp.float32)
            carry["pc_h_act"] = jnp.full((self.h_max,), 0.25, jnp.float32)
        return carry

    def init(self, rng, carry, obs):
        """Minimal start: 0 active hidden neurons, `GROW_INIT_CONNS` random input->output connections."""
        k_conn, k_w, k_abcde, k_ret = jax.random.split(rng, 4)
        params = self._init_base(k_conn, k_w, k_abcde, k_ret)
        params = self._init_hormones_stdp(params)
        return self._init_retina_pc(rng, params)

    def _init_base(self, k_conn, k_w, k_abcde, k_ret):
        """Core genome: sparse input->output wiring, starting weights, plasticity genes, and retain/Oja state."""
        node_mask = jnp.zeros((self.m,), jnp.float32).at[self.h_max :].set(1.0)
        # Pick `init_conns` distinct random input -> output edges without replacement.
        n_io = self.n_out * self.n_in
        k_pick = min(self.init_conns, n_io)
        perm = jax.random.permutation(k_conn, n_io)[:k_pick]
        io_mask = jnp.zeros((n_io,), jnp.float32).at[perm].set(1.0).reshape(self.n_out, self.n_in)
        conn_mask = jnp.zeros((self.m, self.n_nodes), jnp.float32)
        conn_mask = conn_mask.at[self.h_max :, : self.n_in].set(io_mask)
        w0 = INIT_WEIGHT_STD * jax.random.normal(k_w, (self.m, self.n_nodes)) * conn_mask
        retain = jnp.zeros((self.m,), jnp.float32)
        if self.h_max > 0:
            retain = retain.at[: self.h_max].set(jax.random.uniform(k_ret, (self.h_max,), minval=0.0, maxval=0.9))
        params = {
            "w0": w0,
            "conn_mask": conn_mask,
            "node_mask": node_mask,
            "abcde": 0.3 * jax.random.normal(k_abcde, (5, self.m)),
            "log_eta": jnp.asarray(jnp.log(0.1), jnp.float32),
            "logit_trace": jnp.asarray(2.0, jnp.float32),
            "log_decay": jnp.asarray(jnp.log(1e-3), jnp.float32),
            "log_noise": jnp.asarray(jnp.log(0.2), jnp.float32),
            "oja": jnp.full((self.m,), OJA_START, jnp.float32),
            "retain": retain,
            # Stage 3 lifetime growth (Hebbian RigL) and pruning genes: high log_theta_grow disables growth.
            "log_theta_grow": jnp.asarray(jnp.log(0.25), jnp.float32),
            "logit_grow_decay": jnp.asarray(2.0, jnp.float32),
            "log_prune_thresh": jnp.asarray(jnp.log(0.02), jnp.float32),
            "log_prune_steps": jnp.asarray(jnp.log(40.0), jnp.float32),
        }
        if self.levels:
            # Unit size of each target neuron: weight = level * unit. `w0` stays the float starting value.
            params["log_unit"] = jnp.full((self.m,), jnp.log(UNIT_START), jnp.float32)
        return params

    def _init_hormones_stdp(self, params):
        """Optional hormone channels (zero-init) and the STDP coefficient for hormone/STDP genomes."""
        if self.n_hormones > 0:
            kh = self.n_hormones
            # Unlabeled slow hormone channels (ADR 0006): zero-init glands/receptors keep step-0 behavior clean.
            params.update(
                {
                    "hormone_logit_decay": jnp.linspace(0.5, 3.5, kh, dtype=jnp.float32),
                    "hormone_emit": jnp.zeros((kh, self.m), jnp.float32),
                    "hormone_m_emit": jnp.zeros((kh,), jnp.float32),
                    "hormone_rec_gain": jnp.zeros((kh, self.m), jnp.float32),
                    "hormone_rec_bias": jnp.zeros((kh, self.m), jnp.float32),
                    "hormone_rec_plast": jnp.zeros((kh, self.m), jnp.float32),
                    "hormone_rec_eta": jnp.zeros((kh,), jnp.float32),
                    "hormone_rec_noise": jnp.zeros((kh,), jnp.float32),
                }
            )
            if self.hormones_phasic:
                # Phasic surprise receptors (`release - tonic`): zero-init keeps step-0 behavior clean.
                params["hormone_rec_phasic_plast"] = jnp.zeros((kh, self.m), jnp.float32)
                params["hormone_rec_phasic_bias"] = jnp.zeros((kh, self.m), jnp.float32)
        if self.stdp:
            # Local differential Hebbian / asymmetric STDP coefficient F_i * (post_t - post_{t-1}) * pre_j.
            params["stdp_f"] = jnp.zeros((self.m,), jnp.float32)
        return params

    def _init_retina_pc(self, rng, params):
        """Optional evolved retinal filter and ADR 0004 predictive-coding genes."""
        if self.retina:
            # Evolved 2D plastic retinal filter: all weights and learning rule signs evolved.
            k_rw, k_ra, k_rb = jax.random.split(jax.random.fold_in(rng, 101), 3)
            params.update(
                {
                    "ret_w0": 0.3 * jax.random.normal(k_rw, self.ret_shape, jnp.float32),
                    "ret_a": 0.3 * jax.random.normal(k_ra, (), jnp.float32),
                    "ret_b": 0.3 * jax.random.normal(k_rb, (), jnp.float32),
                    "ret_log_eta": jnp.asarray(jnp.log(0.2), jnp.float32),
                    "ret_logit_trace": jnp.asarray(-2.0, jnp.float32),
                    "ret_log_decay": jnp.asarray(jnp.log(0.005), jnp.float32),
                }
            )
        if self.predictive:
            # ADR 0004: local predictive coding learning rates, decay, loop alignment Q rate, and homeostasis.
            params.update(
                {
                    "pc_log_eta_p": jnp.asarray(jnp.log(0.02), jnp.float32),
                    "pc_log_eta_f": jnp.asarray(jnp.log(0.02), jnp.float32),
                    "pc_log_eta_q": jnp.asarray(jnp.log(0.02), jnp.float32),
                    "pc_log_decay": jnp.asarray(jnp.log(0.01), jnp.float32),
                    "pc_log_homeo": jnp.asarray(jnp.log(0.005), jnp.float32),
                    "pc_logit_target": jnp.asarray(-1.1, jnp.float32),
                }
            )
        return params

    def _unit(self, genome: dict) -> jnp.ndarray:
        """The unit size `(m,)` of each target neuron for level brains, capped so K units are at most `W_MAX`."""
        return jnp.clip(jnp.exp(genome["log_unit"]), 1e-3, W_MAX / self.levels)

    def genome_levels(self, genome: dict, conn_mask: jnp.ndarray) -> jnp.ndarray:
        """Starting levels from `w0`: an active connection is at least level 1 in the sign of its weight."""
        mag = jnp.clip(jnp.round(jnp.abs(genome["w0"]) / self._unit(genome)[:, None]), 1.0, float(self.levels))
        return jnp.sign(genome["w0"]) * mag * conn_mask

    def synapse_list(self, genome: dict) -> dict:
        """The genome's active connections as a list of `slots` entries (see `growing_synapses.synapse_list`)."""
        return _synapse_list(self, genome)

    def prepare(self, genome: dict) -> dict:
        """The run form of a genome that does not change during a run: adds the synapse list once for list brains."""
        if not self.slots:
            return genome
        return {**genome, "syn": self.synapse_list(genome)}

    def _size_cost(self, conn_mask, node_mask, genome=None, synapses=None):
        """Metabolic size cost of the active wiring (see `growing_synapses.size_cost`)."""
        return _size_cost(self, conn_mask, node_mask, genome, synapses)

    def apply(self, genome, carry, obs):
        """One matter step: modulator, synapse update, recurrent step, Oja/homeostasis, traces, pruning, carry."""
        eta = jnp.exp(genome["log_eta"])
        trace = jax.nn.sigmoid(genome["logit_trace"])
        decay = jnp.clip(jnp.exp(genome["log_decay"]), 0.0, 1.0)
        noise = jnp.exp(genome["log_noise"])
        # Outputs respond immediately (retain = 0); hidden neurons keep evolved leak up to RETAIN_MAX.
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX).at[self.h_max :].set(0.0)

        # 1. The world supplies the exact net reward and birth flag: M(t) is 0 on an ordinary step, positive
        #    for a gain, negative for a loss, and REPRODUCE_SIGNAL on a birth step.
        m, started = _modulator_signal(carry, obs)
        node_mask_b, node_mask = _node_masks(self, genome, carry, started)
        prep = _setup_synapses(self, genome, carry, started, node_mask_b)
        rigl = _rigl_params(genome)
        state_prev = carry["state"] * node_mask
        horm = _update_hormones(self, genome, carry, started, m, state_prev, eta, noise)

        # 2. Initialize masks and weights from genome on step 0, then apply Stage 3 RigL growth and Hebbian update.
        rng, k_n, jump_bits = _step_rng(self, carry["rng"])
        syn = _update_synapses(self, genome, carry, started, prep, rigl, horm, decay, jump_bits)

        # 3. Single CTRNN-style recurrent step over all active nodes (loops allowed, no topological sort).
        retina = _update_retina(self, genome, carry, obs, started, m)
        pc = _update_predictive_coding(
            self, genome, carry, started, retina["x"], state_prev, node_mask, syn["w"], syn["conn_mask"]
        )
        rec = _recurrent_step(self, retina["x"], state_prev, pc["w"], horm, node_mask, retain, syn, k_n)

        # 4. Oja shrinkage and homeostasis, 5. eligibility traces, 6. Stage 3 pruning.
        syn = _apply_oja_homeostasis(self, genome, carry, started, syn, pc, rec["state"], horm["eta_eff"], jump_bits)
        syn = {**syn, "e": _update_traces(self, genome, started, rec["state"], state_prev, rec, syn, trace)}
        syn = _prune_synapses(self, carry, started, syn, rigl, horm["eta_eff"])

        # The world handles metabolic/action costs and supplies the exact reward_delta next step.
        action = BrainAction(logits=rec["y"])
        new_carry = _next_carry(
            self, genome, carry, syn, horm, retina, pc, rec, node_mask_b, node_mask, carry["last_energy"], rng
        )
        return action, new_carry
