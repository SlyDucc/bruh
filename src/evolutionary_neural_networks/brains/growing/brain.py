"""Growing Hebbian brain in matter mode: fixed max size, active masks, CTRNN recurrence, and RigL growth.

Fixed shapes for `torch.vmap`: `N_in` inputs (spatial channels through the plastic retina when
`GROW_RETINA` is on, else flattened, plus scalar senses), `H_max` hidden slots starting inactive, and
always-active outputs. In projected brains, hidden layers mix the observation with the previous state
before the plastic readout. The masks gate activity, updates, and noise. Each plastic connection uses
three-factor Hebbian plasticity with eligibility traces, decay, and Oja shrinkage (see `brains/plasticity.py`
and the stage helpers in `step.py` and `synapses.py`). Hebbian RigL growth/pruning during life
sprouts inactive synapses whose causal score `pre * post * M(t)` exceeds `exp(log_theta_grow)` and prunes
weak synapses held under threshold. The world supplies `reward_delta` and `born`, so
`M(t) = tanh(reward_delta / M_SCALE)`, or `REPRODUCE_SIGNAL` on a birth step.
"""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.attention import (
    CONTRAST_CHANNELS,
    init_salience_carry,
    init_salience_params,
    salience_input_dim,
    salience_ret_shape,
)
from evolutionary_neural_networks.brains.growing.config import (
    UNIT_START,
    add_input_rules,
    initial_camera_filters,
    input_groups,
)
from evolutionary_neural_networks.brains.growing.step import (
    _mix_layers,
    _next_carry,
    _node_masks,
    _recurrent_step,
    _rigl_params,
    _sensory_inputs,
    _step_rng,
    _update_hormones,
    _update_predictive_coding,
    _update_retina,
    _update_traces,
)
from evolutionary_neural_networks.brains.growing.synapses import (
    _apply_oja_homeostasis,
    _prune_synapses,
    _setup_synapses,
    _update_synapses,
)
from evolutionary_neural_networks.brains.growing.synapses_list import synapse_list as _synapse_list
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS, BrainConfig, brain_result
from evolutionary_neural_networks.brains.plasticity import (
    INIT_WEIGHT_STD,
    OJA_START,
    RETAIN_MAX,
    W_MAX,
    modulator_signal,
    sigmoid,
)


class GrowingBrain:
    """Matter-mode growing brain with `initialize_carry`, `init`, and `apply` over `BrainObs`."""

    supports_cuda_graphs = True

    def __init__(self, config: BrainConfig, *, float_slots: int = 0):
        if float_slots and (float_slots < 0 or config.synapse_levels or config.lifetime_rigl or config.predictive):
            raise ValueError("Sparse float rollouts require fixed wiring, float weights and no predictive coding")
        self.config = config
        self.brain_io = config.brain_io
        self.matter = True
        self.n_hormones = config.hormones
        self.hormones_phasic = config.hormones_phasic and config.hormones > 0
        self.stdp = config.stdp
        self.lifetime_rigl = config.lifetime_rigl
        self.levels = config.synapse_levels
        self.slots = float_slots or config.synapse_slots
        self.candidates = config.candidates
        self.list_rigl = bool(self.slots) and self.lifetime_rigl
        self.dense_rigl = self.lifetime_rigl and not self.slots
        self.retina = config.retina
        self.retina_evolve = config.retina_evolve
        self.retina_init_channels = config.retina_init_channels
        self.sal_k_far = config.salience_far_heads
        self.sal_k_near = config.salience_near_heads
        self.sal_far_rays = config.salience_far_rays
        self.salience = bool(self.sal_k_far or self.sal_k_near)
        self.predictive = config.predictive
        self.inherit_decay = config.inherit_decay
        self.n_spatial = config.spatial_cells
        self.c_cell = config.spatial_channels
        self.c_ret = config.retina_out_channels
        self.n_scalar = config.scalar_inputs
        if self.salience:
            self.n_in = salience_input_dim(self.sal_k_far, self.sal_k_near, self.c_ret, self.n_scalar)
            self.ret_shape = salience_ret_shape(self.c_cell, self.c_ret)
        else:
            self.n_in = self.n_spatial * (self.c_ret if self.retina else self.c_cell) + self.n_scalar
            self.ret_shape = (self.c_cell, self.c_ret)
        self.out_logits = tuple(range(config.n_outputs))
        self.h_max = config.hidden_max
        self.n_out = len(self.out_logits)
        self.m = self.h_max + self.n_out
        self.projection_inputs = self.n_in + self.m + (CAMERA_INPUTS if config.camera else 0)
        self.n_nodes = config.projection_width or (self.n_in + self.m)
        self.input_group = input_groups(config) if config.input_rules else None
        self.init_conns = config.init_conns

    def initialize_carry(self, rng, input_shape):
        """A newborn's state: zero weights, traces, growth scores, prune ages, and node states."""
        m, n_nodes = self.m, self.n_nodes
        carry = {
            "node_mask": rng.new_zeros((m,), dtype=torch.bool),
            "state": rng.new_zeros((m,), dtype=torch.float32),
            "last_pre": rng.new_zeros((n_nodes,), dtype=torch.float32),
            "last_energy": rng.new_zeros((), dtype=torch.float32),
            "started": rng.new_zeros((), dtype=torch.bool),
            "rng": rng,
        }
        if self.slots:
            if self.levels:
                carry["syn_level"] = rng.new_zeros((self.slots,), dtype=torch.int8)
            else:
                carry["w"] = rng.new_zeros((self.slots,), dtype=torch.float32)
            carry["syn_e"] = rng.new_zeros((self.slots,), dtype=torch.float32)
            if self.list_rigl:
                # Lifetime growth: the wiring changes during life, so it lives here, with prune ages and the
                # candidate pool (source, target, running Hebbian score) that new synapses come from.
                carry["syn_src"] = rng.new_zeros((self.slots,), dtype=torch.int32)
                carry["syn_dst"] = rng.new_zeros((self.slots,), dtype=torch.int32)
                carry["syn_on"] = rng.new_zeros((self.slots,), dtype=torch.bool)
                carry["syn_age"] = rng.new_zeros((self.slots,), dtype=torch.int16)
                carry["cand_src"] = rng.new_zeros((self.candidates,), dtype=torch.int32)
                carry["cand_dst"] = rng.new_zeros((self.candidates,), dtype=torch.int32)
                carry["cand_score"] = rng.new_zeros((self.candidates,), dtype=torch.float32)
                carry["grow_step"] = rng.new_zeros((), dtype=torch.int32)
        else:
            carry["e"] = rng.new_zeros((m, n_nodes), dtype=torch.float32)
            carry["conn_mask"] = rng.new_zeros((m, n_nodes), dtype=torch.bool)
        if self.levels and not self.slots:
            carry["level"] = rng.new_zeros((m, n_nodes), dtype=torch.int8)
        elif not self.slots:
            carry["w"] = rng.new_zeros((m, n_nodes), dtype=torch.float32)
        if self.dense_rigl:
            carry["grow_score"] = rng.new_zeros((m, n_nodes), dtype=torch.float32)
            carry["prune_age"] = rng.new_zeros((m, n_nodes), dtype=torch.int16)
        if self.n_hormones > 0:
            carry["hormones"] = rng.new_zeros((self.n_hormones,), dtype=torch.float32)
        if self.retina:
            carry["ret_w"] = rng.new_zeros(self.ret_shape, dtype=torch.float32)
            carry["ret_e"] = rng.new_zeros(self.ret_shape, dtype=torch.float32)
            carry["ret_input"] = rng.new_zeros((self.c_cell,), dtype=torch.float32)
        if self.salience:
            carry["ret_mean"] = rng.new_zeros((CONTRAST_CHANNELS,), dtype=torch.float32)
        if self.sal_k_far > 0:
            carry.update(init_salience_carry(self.sal_k_far, self.c_ret, device=rng.device))
        if self.predictive:
            # ADR 0004: plastic prediction P (n_in, m), feedback Q (h_max, n_in), last prediction, and homeo tracker.
            k_rng, k_q = randomness.split(rng)
            carry["rng"] = k_rng
            carry["pc_P"] = rng.new_zeros((self.n_in, m), dtype=torch.float32)
            q_scale = 1.0 / math.sqrt(max(self.n_in, 1))
            carry["pc_Q"] = q_scale * randomness.normal(k_q, (self.h_max, self.n_in), dtype=torch.float32)
            carry["pc_x_hat"] = rng.new_zeros((self.n_in,), dtype=torch.float32)
            carry["pc_err_mse"] = rng.new_zeros((), dtype=torch.float32)
            carry["pc_h_act"] = rng.new_full((self.h_max,), 0.25, dtype=torch.float32)
        return carry

    def init(self, rng, carry, obs):
        """Start with no active memory slots and `GROW_INIT_CONNS` random plastic links to outputs."""
        k_conn, k_w, k_abcde, k_ret = randomness.split(rng, 4)
        params = self._init_base(k_conn, k_w, k_abcde, k_ret)
        if self.config.projection_width or self.config.residual_layers:
            self._init_layers(rng, params)
        params = self._init_hormones_stdp(params)
        return self._init_retina_pc(rng, params)

    def _init_base(self, k_conn, k_w, k_abcde, k_ret):
        """Core genome with sparse plastic wiring, starting weights, learning rules, retention, and Oja shrinkage."""
        node_mask = (torch.arange(self.m, device=k_conn.device) >= self.h_max).float()
        sources = self.config.projection_width or self.n_in
        n_io = self.n_out * sources
        if self.retina_evolve and not self.config.projection_width:
            # An inactive channel has no inputs to sample until the first mutation enables it.
            active = torch.arange(self.c_ret, device=k_conn.device) < self.retina_init_channels
            inputs = torch.cat([active.repeat(self.n_spatial), active.new_ones((self.n_scalar,))])
            eligible = inputs.repeat(self.n_out)
            k_pick = min(self.init_conns, self.n_out * (self.n_spatial * self.retina_init_channels + self.n_scalar))
            scores = torch.where(eligible, randomness.uniform(k_conn, (n_io,)), -1.0)
            perm = torch.argsort(scores, stable=True)[-k_pick:]
        else:
            perm = randomness.permutation(k_conn, n_io)[: self.init_conns]
        io_mask = node_mask.new_zeros((n_io,)).scatter(0, perm, 1.0).reshape(self.n_out, sources)
        conn_mask = torch.nn.functional.pad(io_mask, (0, self.n_nodes - sources, self.h_max, 0))
        w0 = INIT_WEIGHT_STD * randomness.normal(k_w, (self.m, self.n_nodes)) * conn_mask
        initial = randomness.uniform(k_ret, (self.h_max,), maxval=0.9)
        retain = torch.nn.functional.pad(initial, (0, self.n_out))
        params = {
            "w0": w0,
            "conn_mask": conn_mask,
            "node_mask": node_mask,
            "abcde": 0.3 * randomness.normal(k_abcde, (5, self.m)),
            "log_eta": w0.new_full((), math.log(0.1)),
            "logit_trace": w0.new_full((), 2.0),
            "log_decay": w0.new_full((), math.log(1e-3)),
            "log_noise": w0.new_full((), math.log(0.2)),
            "oja": w0.new_full((self.m,), OJA_START),
            "retain": retain,
            # Stage 3 lifetime growth (Hebbian RigL) and pruning genes: high log_theta_grow disables growth.
            "log_theta_grow": w0.new_full((), math.log(0.25)),
            "logit_grow_decay": w0.new_full((), 2.0),
            "log_prune_thresh": w0.new_full((), math.log(0.02)),
            "log_prune_steps": w0.new_full((), math.log(40.0)),
        }
        if self.levels:
            # Unit size of each target neuron: weight = level * unit. `w0` stays the float starting value.
            params["log_unit"] = w0.new_full((self.m,), math.log(UNIT_START))
        return add_input_rules(params) if self.config.input_rules else params

    def _init_layers(self, rng, params):
        """Open the configured hidden layers at birth. Growth preserves an existing policy with closed gates."""
        depth = self.config.residual_layers
        width = self.config.projection_width
        w0 = params["w0"]
        params["layer_count"] = w0.new_full((), depth, dtype=torch.int64)
        if width:
            params["layer_gate"] = w0.new_ones(depth)
            shape = (depth, width, width)
            key = randomness.fold_in(rng, 304)
            params["layer_w"] = randomness.normal(key, shape) / math.sqrt(width) if depth else w0.new_empty(shape)
            k_input = randomness.fold_in(rng, 303)
            fan_in = self.projection_inputs
            params["input_w"] = randomness.normal(k_input, (width, fan_in)) / math.sqrt(fan_in)
            params["input_bias"] = w0.new_zeros(width)
            if self.config.camera:
                params["camera_filters"] = initial_camera_filters(rng)
        else:
            params["layer_gate"] = w0.new_zeros(depth)
            params["layer_w"] = torch.diag_embed(w0.new_ones((depth, self.m)))

    def _init_hormones_stdp(self, params):
        w0 = params["w0"]
        if self.n_hormones > 0:
            kh = self.n_hormones
            # Unlabeled slow hormone channels (ADR 0006): zero-init glands/receptors keep step-0 behavior clean.
            params.update(
                {
                    "hormone_logit_decay": torch.linspace(0.5, 3.5, kh, device=w0.device, dtype=torch.float32),
                    "hormone_emit": w0.new_zeros((kh, self.m)),
                    "hormone_m_emit": w0.new_zeros((kh,)),
                    "hormone_rec_gain": w0.new_zeros((kh, self.m)),
                    "hormone_rec_bias": w0.new_zeros((kh, self.m)),
                    "hormone_rec_plast": w0.new_zeros((kh, self.m)),
                    "hormone_rec_eta": w0.new_zeros((kh,)),
                    "hormone_rec_noise": w0.new_zeros((kh,)),
                }
            )
            if self.hormones_phasic:
                # Phasic surprise receptors (`release - tonic`): zero-init keeps step-0 behavior clean.
                params["hormone_rec_phasic_plast"] = w0.new_zeros((kh, self.m))
                params["hormone_rec_phasic_bias"] = w0.new_zeros((kh, self.m))
        if self.stdp:
            # Local differential Hebbian / asymmetric STDP coefficient F_i * (post_t - post_{t-1}) * pre_j.
            params["stdp_f"] = w0.new_zeros((self.m,))
        return params

    def _init_retina_pc(self, rng, params):
        """Optional evolved retinal filter and ADR 0004 predictive-coding genes."""
        w0 = params["w0"]
        if self.retina:
            # Evolved 2D plastic retinal filter: all weights and learning rule signs evolved.
            k_rw, k_ra, k_rb = randomness.split(randomness.fold_in(rng, 101), 3)
            rshape = (self.c_ret,) if self.retina_evolve else ()
            params.update(
                {
                    "ret_w0": 0.3 * randomness.normal(k_rw, self.ret_shape),
                    "ret_a": 0.3 * randomness.normal(k_ra, rshape),
                    "ret_b": 0.3 * randomness.normal(k_rb, rshape),
                    "ret_log_eta": w0.new_full(rshape, math.log(0.2)),
                    "ret_logit_trace": w0.new_full(rshape, -2.0),
                    "ret_log_decay": w0.new_full(rshape, math.log(0.005)),
                }
            )
            if self.retina_evolve:
                params["ret_mask"] = (torch.arange(self.c_ret, device=rng.device) < self.retina_init_channels).float()
        if self.salience:
            params.update(init_salience_params(rng, self.sal_k_far, self.sal_k_near, self.c_ret))
        if self.predictive:
            # ADR 0004: local predictive coding learning rates, decay, loop alignment Q rate, and homeostasis.
            params.update(
                {
                    "pc_log_eta_p": w0.new_full((), math.log(0.02)),
                    "pc_log_eta_f": w0.new_full((), math.log(0.02)),
                    "pc_log_eta_q": w0.new_full((), math.log(0.02)),
                    "pc_log_decay": w0.new_full((), math.log(0.01)),
                    "pc_log_homeo": w0.new_full((), math.log(0.005)),
                    "pc_logit_target": w0.new_full((), -1.1),
                }
            )
        return params

    def _unit(self, genome: dict) -> torch.Tensor:
        """The unit size `(m,)` of each target neuron for level brains, capped so K units are at most `W_MAX`."""
        return torch.clamp(torch.exp(genome["log_unit"]), 1e-3, W_MAX / self.levels)

    def genome_levels(self, genome: dict, conn_mask: torch.Tensor) -> torch.Tensor:
        """Starting levels from `w0`: an active connection is at least level 1 in the sign of its weight."""
        mag = torch.clamp(torch.round(torch.abs(genome["w0"]) / self._unit(genome)[:, None]), 1.0, float(self.levels))
        return torch.sign(genome["w0"]) * mag * conn_mask

    def synapse_list(self, genome: dict) -> dict:
        """The genome's active connections as a list of `slots` entries (see `synapses_list.synapse_list`)."""
        return _synapse_list(self, genome)

    def prepare(self, genome: dict) -> dict:
        """Pack rollout wiring once and omit dense matrices from floating-point lists."""
        if not self.slots:
            return genome
        packed = {**genome, "syn": self.synapse_list(genome)}
        if not self.levels:
            del packed["w0"], packed["conn_mask"]
        return packed

    def apply(self, genome, carry, obs):
        """Run one agent through the same sensory and recurrent stages as a batched rollout."""
        signals = self.sense(genome, carry, obs)
        if "input_w" in genome:
            signals = self.mix_layers(genome, signals)
        return self.readout(genome, carry, signals)

    def sense(self, genome, carry, obs):
        """Prepare the retinal state and the features that enter the hidden layers."""
        m, started = modulator_signal(carry, obs)
        node_mask_b, node_mask = _node_masks(self, genome, carry, started)
        state_prev = carry["state"] * node_mask
        retina = _update_retina(self, genome, carry, obs, started, m)
        pre, groups = _sensory_inputs(self, genome, retina["x"], state_prev, obs.camera)
        signals = {"m": m, "started": started, "nodes": node_mask_b, "mask": node_mask, "state": state_prev, "pre": pre}
        if groups is not None:
            signals["groups"] = groups
        signals["retina"] = {k: v for k, v in retina.items() if v is not None and (self.predictive or k != "x")}
        return signals

    @staticmethod
    def mix_layers(genome, signals):
        if not genome["layer_gate"].shape[-1]:
            return signals
        pre, groups = _mix_layers(genome, signals["pre"], signals.get("groups"))
        if groups is None:
            return {**signals, "pre": pre}
        return {**signals, "pre": pre, "groups": groups}

    def readout(self, genome, carry, signals):
        """Apply the plastic readout, update traces and return the next carry."""
        eta = torch.exp(genome["log_eta"])
        trace = sigmoid(genome["logit_trace"])
        decay = torch.clamp(torch.exp(genome["log_decay"]), 0.0, 1.0)
        noise = torch.exp(genome["log_noise"])
        retain = torch.clamp(genome["retain"], 0.0, RETAIN_MAX)
        retain[self.h_max :] = 0.0

        m, started = signals["m"], signals["started"]
        node_mask_b, node_mask = signals["nodes"], signals["mask"]
        state_prev, retina = signals["state"], signals["retina"]
        prep = _setup_synapses(self, genome, carry, started, node_mask_b)
        rigl = _rigl_params(genome) if self.lifetime_rigl else {}
        horm = _update_hormones(self, genome, carry, started, m, state_prev, eta, noise)

        rng, k_n, jump_bits = _step_rng(self, carry["rng"])
        syn = _update_synapses(self, genome, carry, started, prep, rigl, horm, decay, jump_bits)

        pc = _update_predictive_coding(
            self, genome, carry, started, retina.get("x"), state_prev, node_mask, syn["w"], syn["conn_mask"]
        )
        rec = _recurrent_step(
            self, genome, signals["pre"], signals.get("groups"), state_prev, pc["w"], horm, node_mask, retain, syn, k_n
        )

        syn = _apply_oja_homeostasis(
            self, genome, carry, started, {**syn, "w": pc["w"]}, pc, rec["state"], horm["eta_eff"], jump_bits
        )
        syn = {**syn, "e": _update_traces(self, genome, started, rec["state"], state_prev, rec, syn, trace)}
        syn = _prune_synapses(self, carry, started, syn, rigl, horm["eta_eff"])

        # The world handles metabolic/action costs and supplies the exact reward_delta next step.
        new_carry = _next_carry(self, genome, carry, syn, horm, retina, pc, rec, node_mask_b, carry["last_energy"], rng)
        return brain_result(rec["y"], carry, new_carry)
