"""Growing Hebbian brain (ADR 0003, stages 2-3): fixed max size, active masks, CTRNN recurrence, and RigL growth.

The network has fixed array shapes for JAX `vmap`/`jit`:
- `N_in` input nodes (same view as `hebbian.py`: food/cue/water grid, log energy, and bias 1).
- `H_max` hidden neuron slots (`GROW_HIDDEN_MAX`, default 64), starting inactive (0 hidden neurons at birth).
- `N_out` output nodes (`x_move`, `y_move`, `eat`, `reproduce`), always active.

All `M = H_max + N_out` computational nodes read from the full vector of `N_nodes = N_in + M` nodes through
one weight matrix `w` of shape `(M, N_nodes)` and update once per step (CTRNN-style; arbitrary cycles and
self-loops are allowed with no topological sort). `node_mask` (shape `(M,)`) and `conn_mask` (shape
`(M, N_nodes)`) gate every activity, weight update, and noise term so inactive parts have zero effect.

Each active connection uses three-factor Hebbian plasticity with eligibility traces, decay, and Oja shrinkage:

    e_ij <- (trace * e_ij + A_i post_i pre_j + B_i pre_j + C_i post_i + D_i + E_i noise_i pre_j) * conn_mask_ij
    w_ij <- clip((1 - decay) * w_ij + eta * M(t) * e_ij, -W_MAX, W_MAX) * conn_mask_ij
    w_ij <- w_ij * clip(1 - eta * max(oja_i, 0) * post_i^2, 0, 1)

Stage 3 (Hebbian RigL growth and pruning during life):
Each inactive valid synapse tracks a causal running mean `grow_score_ij` of `pre_{t-1,j} * post_{t-1,i} * M(t)`.
When `|grow_score_ij| > exp(log_theta_grow)`, the synapse turns on with weight 0. An active synapse whose `|w_ij|`
stays under `exp(log_prune_thresh)` for `exp(log_prune_steps)` consecutive steps prunes back to inactive. A high
`log_theta_grow` disables lifetime growth so evolution chooses between inherited and lifetime growth.

Gene-free walking-erosion fix for `M(t)`:
In `hebbian.py`, `M(t)` subtracted a running average of raw `dE` initialized at `-LIFE_COST`. Normal walking
steps (`dE` around `-0.75`) therefore gave `M(t) < 0` on every step between bites and eroded plastic steering
weights. Here the brain computes its own expected metabolic, movement, and brain-size energy cost from its
observation and action on step `t` (`last_cost`), and defines `net_dE = (energy - last_energy) + last_cost`.
Every normal non-eating step has `net_dE = 0` (`M(t) = 0`), food gives `M(t) > 0`, poison gives `M(t) < 0`,
and a birth gives `M(t) = REPRODUCE_SIGNAL`. No extra genes and no hidden world state are used.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.actions import action_logits_size
from evolutionary_neural_networks.brains.io import BrainAction

try:
    from evolutionary_neural_networks.brains.hebbian import (
        ENERGY_SCALE,
        INIT_WEIGHT_STD,
        M_SCALE,
        OJA_START,
        OUTPUT_LOGITS,
        REPRODUCE_SIGNAL,
        REPRODUCED,
        RETAIN_MAX,
        W_MAX,
        _eligibility,
        n_inputs,
    )
    from evolutionary_neural_networks.brains.reference import TERRAIN_FIELDS, cue_grid, food_grid, water_grid
except ImportError:  # matter mode without vendor/jaxlife: hebbian/reference import agent_brains at module level
    ENERGY_SCALE = 5.0
    INIT_WEIGHT_STD = 0.1
    M_SCALE = 8.0
    OJA_START = 0.1
    OUTPUT_LOGITS = (0, 1, 3, 4)
    REPRODUCE_SIGNAL = 1.0
    REPRODUCED = 4 + 5
    RETAIN_MAX = 0.95
    W_MAX = 4.0

    def _eligibility(abcde, pre, post, noise):
        a, b, c, d, e = (x[:, None] for x in abcde)
        pre, post, noise = pre[None, :], post[:, None], noise[:, None]
        return a * post * pre + b * pre + c * post + d + e * noise * pre

    def n_inputs(config: dict) -> int:
        side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
        return side * side + 2

    TERRAIN_FIELDS = 7

    def _no_jaxlife(*args, **kwargs):
        raise RuntimeError("legacy JaxLife grids need vendor/jaxlife (BRAIN_IO='matter' does not)")

    cue_grid = food_grid = water_grid = _no_jaxlife


def _logits_to_actions(logits, config):
    """JaxLife action conversion, imported lazily so matter mode needs no vendor/jaxlife."""
    from agent_brains.brain import logits_to_actions

    return logits_to_actions(logits, config)


NEW_CONN_STD = 0.05  # tiny starting weight when an add-connection mutation activates a synapse
DEFAULT_HIDDEN_MAX = 64
DEFAULT_INIT_CONNS = 8
DEFAULT_VIEW_AGENTS = 2
DEFAULT_MSG_CHANNELS = 2
CARRY_LOGIT = 2  # logits_to_actions index for push, reused for signed pickup (>0.3) / drop (<-0.3)
HIT_LOGIT = 5  # logits_to_actions index for hit (vendor/jaxlife/src/agent_brains/brain.py)
MESSAGE_OTHER_LOGIT = 6  # logits_to_actions index for message_other (vendor/jaxlife/src/agent_brains/brain.py)


def carry_enabled(config: dict) -> bool:
    """Whether per-agent item storage slot (`ALLOW_CARRY`) is enabled on `GrowingBrain`."""
    return bool(config.get("ALLOW_CARRY", False))


def asym_cue_enabled(config: dict) -> bool:
    """Whether asymmetric private polarity sensing (`ASYM_CUE_POLARITY`) is enabled on `GrowingBrain`."""
    return bool(config.get("ASYM_CUE_POLARITY", False))


def social_enabled(config: dict) -> bool:
    """Whether ADR 0005 neighbour/message I/O is enabled on `GrowingBrain`."""
    return bool(config.get("GROW_SOCIAL", False))


def imitation_enabled(config: dict) -> bool:
    """Whether ADR 0005 Step 5 neighbour action inputs and imitation M(t) term are enabled on `GrowingBrain`."""
    return bool(config.get("GROW_IMITATION", False)) and social_enabled(config)


def predators_enabled(config: dict) -> bool:
    """Whether ADR 0005 Step 3 physical predator inputs and `hit` output are enabled on `GrowingBrain`."""
    return int(config.get("PREDATORS", 0)) > 0


def growing_view_agents(config: dict) -> int:
    """Number of nearest neighbours read from `obs.agents` when `GROW_SOCIAL` is enabled."""
    k = int(config.get("GROW_VIEW_AGENTS", DEFAULT_VIEW_AGENTS))
    if k < 0:
        raise ValueError(f"GROW_VIEW_AGENTS must be 0 or more, not {k}")
    return min(k, int(config["AGENT_NUM_VIEW_AGENTS"]))


def growing_msg_channels(config: dict) -> int:
    """Number of message channels (prefix of MESSAGE_SIZE) used when `GROW_SOCIAL` is enabled."""
    c = int(config.get("GROW_MSG_CHANNELS", DEFAULT_MSG_CHANNELS))
    msg_size = int(config["MESSAGE_SIZE"])
    if not 1 <= c <= msg_size:
        raise ValueError(f"GROW_MSG_CHANNELS must be from 1 to MESSAGE_SIZE ({msg_size}), not {c}")
    return c


def growing_output_logits(config: dict) -> tuple[int, ...]:
    """Action logit indices driven by `GrowingBrain` outputs.

    With GROW_SOCIAL False and PREDATORS 0 (default), returns OUTPUT_LOGITS (x_move, y_move, eat, reproduce).
    With GROW_SOCIAL True, appends JaxLife's message_other (6), self_message[:C], and other_message[:C].
    With PREDATORS > 0, appends JaxLife's hit (5).
    """
    out = list(OUTPUT_LOGITS)
    if social_enabled(config):
        c = growing_msg_channels(config)
        msg_size = int(config["MESSAGE_SIZE"])
        self_start = MESSAGE_OTHER_LOGIT + 1
        other_start = self_start + msg_size
        out.append(MESSAGE_OTHER_LOGIT)
        out.extend(range(self_start, self_start + c))
        out.extend(range(other_start, other_start + c))
    if predators_enabled(config):
        out.append(HIT_LOGIT)
    if carry_enabled(config):
        out.append(CARRY_LOGIT)
    return tuple(out)


def growing_n_outputs(config: dict) -> int:
    return len(growing_output_logits(config))


def crop_vision_enabled(config: dict) -> bool:
    """Whether GrowingBrain crops its visual grid input to the active `(2*VISION_RANGE+1)^2` patch."""
    return bool(config.get("GROW_CROP_VISION", False)) and int(config.get("VISION_RANGE", 0)) > 0


def growing_n_hormones(config: dict) -> int:
    """Number of unlabeled evolved slow hormone channels (`GROW_HORMONES`, default 0 = off)."""
    k = int(config.get("GROW_HORMONES", 0))
    if k < 0:
        raise ValueError(f"GROW_HORMONES must be 0 or more, not {k}")
    return k


def predictive_enabled(config: dict) -> bool:
    """Whether ADR 0004 local predictive coding (P, Q loop alignment, homeostasis) is enabled on `GrowingBrain`."""
    return bool(config.get("GROW_PREDICTIVE", False))


def hormones_phasic_enabled(config: dict) -> bool:
    """Whether phasic surprise receptors (`release - tonic`) are enabled on `GrowingBrain` hormone channels."""
    return bool(config.get("GROW_HORMONES_PHASIC", False)) and growing_n_hormones(config) > 0


def stdp_enabled(config: dict) -> bool:
    """Whether local differential Hebbian / STDP (`(post_t - post_{t-1}) * pre_j`) is enabled in the trace."""
    return bool(config.get("GROW_STDP", False))


def lifetime_rigl_enabled(config: dict) -> bool:
    """Whether synapses can sprout and prune during life (Stage 3). False drops `grow_score` and `prune_age`."""
    return bool(config.get("GROW_LIFETIME_RIGL", True))


def synapse_levels(config: dict) -> int:
    """K > 0: each connection is a whole level in [-K, K] times its target neuron's unit; 0: float weights."""
    return int(config.get("GROW_SYNAPSE_LEVELS", 0))


def synapse_slots(config: dict) -> int:
    """S > 0: a level brain keeps up to S synapses in a list (source, target, level, trace); 0: full matrices."""
    return int(config.get("GROW_SYNAPSE_SLOTS", 0))


def grow_candidates(config: dict) -> int:
    """The number of candidate connections a list brain with lifetime growth scores at a time."""
    return int(config.get("GROW_CANDIDATES", 32))


GROW_SAMPLE_FLOOR = 0.05  # added to |activity| when drawing candidates, so quiet nodes can still be picked
UNIT_START = 0.25  # the unit size of each neuron in fresh level genomes (level 1 = weight 0.25)


def _fmix32(h: jnp.ndarray) -> jnp.ndarray:
    """MurmurHash3's 32-bit finalizer: a fast, well-mixed integer hash."""
    h = h ^ (h >> 16)
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> 13)
    h = h * jnp.uint32(0xC2B2AE35)
    return h ^ (h >> 16)


def hash_uniform(bits: jnp.ndarray, index: jnp.ndarray, salt: int) -> jnp.ndarray:
    """Uniform [0, 1) numbers from 2 seeded words `bits` and integer `index` (same inputs give the same numbers).

    The number depends only on the seed words, the salt, and the index, so the dense matrix and a synapse list that
    hash the same `dst * n_nodes + src` index draw the same numbers.
    """
    h = index.astype(jnp.uint32) * jnp.uint32(0x9E3779B1) + bits[0] + jnp.uint32(salt) * jnp.uint32(0x632BE5AB)
    h = _fmix32(_fmix32(h) ^ bits[1])
    return (h >> 8).astype(jnp.float32) * jnp.float32(1.0 / (1 << 24))


def stochastic_round(x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    """floor(x + u) for uniform u: rounds to a neighbouring whole number with mean exactly x."""
    return jnp.floor(x + u)


def synapse_count(carry: dict) -> jnp.ndarray:
    """Synapses for the size cost: the sum of |level| for level brains, else the number of active connections."""
    if "level" in carry:
        return jnp.abs(carry["level"].astype(jnp.float32)).sum()
    if "syn_level" in carry:
        return jnp.abs(carry["syn_level"].astype(jnp.float32)).sum()
    return carry["conn_mask"].sum()


RETINA_CHANNELS = 4  # per-cell translation-invariant sensory channels: [food, food*cue, food*(2*cue^2-1), water]


def retina_enabled(config: dict) -> bool:
    """Whether the 4-weight evolved translation-invariant plastic retinal filter is enabled on `GrowingBrain`."""
    return bool(config.get("GROW_RETINA", False))


_HORMONE_NODE_KEYS = (
    "hormone_emit",
    "hormone_rec_gain",
    "hormone_rec_bias",
    "hormone_rec_plast",
    "hormone_rec_phasic_plast",
    "hormone_rec_phasic_bias",
)
_HORMONE_CHAN_KEYS = ("hormone_logit_decay", "hormone_m_emit", "hormone_rec_eta", "hormone_rec_noise")
_HORMONE_ZERO_KEYS = (
    "hormone_emit",
    "hormone_m_emit",
    "hormone_rec_gain",
    "hormone_rec_bias",
    "hormone_rec_plast",
    "hormone_rec_phasic_plast",
    "hormone_rec_phasic_bias",
    "hormone_rec_eta",
    "hormone_rec_noise",
)
HORMONE_WEIGHT_THRESH = 0.05


def hormone_weight_count(
    params: dict,
    node_mask: jnp.ndarray | None = None,
    *,
    thresh: float = HORMONE_WEIGHT_THRESH,
) -> jnp.ndarray:
    """Count of active hormone emission/receptor weights (`|w| > thresh` on active nodes) for fair size costing."""
    if "hormone_emit" not in params:
        nm = params["node_mask"] if node_mask is None else node_mask
        return jnp.zeros(nm.shape[:-1], jnp.float32)
    nm = (params["node_mask"] if node_mask is None else node_mask) > 0.5
    total = jnp.zeros(nm.shape[:-1], jnp.float32)
    for hk in _HORMONE_NODE_KEYS:
        if hk in params:
            act = (jnp.abs(params[hk]) > thresh) & nm[..., None, :]
            total = total + act.sum(axis=(-2, -1)).astype(jnp.float32)
    for hk in ("hormone_m_emit", "hormone_rec_eta", "hormone_rec_noise"):
        if hk in params:
            total = total + (jnp.abs(params[hk]) > thresh).sum(axis=-1).astype(jnp.float32)
    return total


def growing_n_inputs(config: dict) -> int:
    """Input count for `GrowingBrain`: base grid+energy+bias, plus social if GROW_SOCIAL, plus 4 if PREDATORS."""
    if crop_vision_enabled(config):
        r_vis = int(config["VISION_RANGE"])
        total = (2 * r_vis + 1) ** 2 + 2
    else:
        total = n_inputs(config)
    if social_enabled(config):
        k = growing_view_agents(config)
        c = growing_msg_channels(config)
        per_nbr = (4 + c + 3) if imitation_enabled(config) else (4 + c)
        if carry_enabled(config):
            per_nbr += 1  # visible neighbour carried amount normalized to [0, 1]
        total += c + k * per_nbr
    if predators_enabled(config):
        total += 4  # nearest visible predator: (dx_norm, dy_norm, present, health_norm)
    if carry_enabled(config):
        total += 3  # own storage slot: (item_type, item_amt_norm, item_cue_norm)
    if asym_cue_enabled(config):
        total += 2  # private episode polarity (+1/-1 for slot 0, 0 for peers) and role indicator (1 for slot 0, 0 else)
    return total


def _valid_pair_mask(node_mask: jnp.ndarray, n_in: int) -> jnp.ndarray:
    """Boolean-like float mask `(M, N_in + M)` of pairs `(dst, src)` where both endpoints are active."""
    src_mask = jnp.concatenate([jnp.ones((n_in,), node_mask.dtype), node_mask])
    return (node_mask[:, None] > 0.5) & (src_mask[None, :] > 0.5)


def pc_off(params: dict) -> dict:
    """The genome (or batch) with ADR 0004 predictive coding and homeostasis disabled (causal knockout)."""
    out = dict(params)
    for k in ("pc_log_eta_p", "pc_log_eta_f", "pc_log_eta_q", "pc_log_decay", "pc_log_homeo"):
        if k in out:
            out[k] = jnp.full_like(out[k], -jnp.inf)
    return out


def retina_off(params: dict) -> dict:
    """The genome (or batch) with online retinal plasticity and decay disabled (ret_w stays frozen at ret_w0)."""
    out = dict(params)
    for k in ("ret_log_eta", "ret_log_decay"):
        if k in out:
            out[k] = jnp.full_like(out[k], -jnp.inf)
    return out


def learning_off(params: dict) -> dict:
    """The genome (or batch) with all plasticity, decay, lifetime growth/pruning, retina, and PC off."""
    out = {
        **params,
        "log_eta": jnp.full_like(params["log_eta"], -jnp.inf),
        "log_decay": jnp.full_like(params["log_decay"], -jnp.inf),
    }
    if "log_theta_grow" in out:
        out["log_theta_grow"] = jnp.full_like(out["log_theta_grow"], jnp.inf)
    if "log_prune_thresh" in out:
        out["log_prune_thresh"] = jnp.full_like(out["log_prune_thresh"], -jnp.inf)
    return retina_off(pc_off(out))


def hormones_off(params: dict) -> dict:
    """The genome (or batch) with all evolved hormone emission and receptor weights zeroed (causal ablation)."""
    out = dict(params)
    for k in _HORMONE_ZERO_KEYS:
        if k in out:
            out[k] = jnp.zeros_like(out[k])
    return out


def phasic_off(params: dict) -> dict:
    """The genome (or batch) with phasic surprise hormone receptors zeroed while tonic hormones stay live."""
    out = dict(params)
    for k in ("hormone_rec_phasic_plast", "hormone_rec_phasic_bias"):
        if k in out:
            out[k] = jnp.zeros_like(out[k])
    return out


def stdp_off(params: dict) -> dict:
    """The genome (or batch) with the local differential Hebbian / STDP trace term (`stdp_f`) zeroed."""
    out = dict(params)
    if "stdp_f" in out:
        out["stdp_f"] = jnp.zeros_like(out["stdp_f"])
    return out


def imitation_off(params: dict) -> dict:
    """The genome (or batch) with evolved behavioral imitation weights zeroed (causal ablation)."""
    out = dict(params)
    for k in ("imitation_w", "social_eat_w", "ret_soc_eat_w", "ret_soc_de_w"):
        if k in out:
            out[k] = jnp.zeros_like(out[k])
    return out


def upgrade_genome(params: dict) -> dict:
    """Adds Stage 3 lifetime growth/pruning genes (disabled) to older Stage 2 `growing` genomes if missing."""
    out = dict(params)
    batch = jnp.shape(params["log_eta"])
    if "log_theta_grow" not in out:
        out["log_theta_grow"] = jnp.full(batch, jnp.inf, jnp.float32)
        out["logit_grow_decay"] = jnp.full(batch, 2.0, jnp.float32)
        out["log_prune_thresh"] = jnp.full(batch, -jnp.inf, jnp.float32)
        out["log_prune_steps"] = jnp.full(batch, jnp.log(40.0), jnp.float32)
    return out


def network_size(params: dict, n_out: int = len(OUTPUT_LOGITS)) -> tuple[jnp.ndarray, jnp.ndarray]:
    """(active_connections, active_hidden_neurons) for a single genome or a batch (leading axis)."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).astype(jnp.float32)
    src = jnp.concatenate([jnp.ones((*node.shape[:-1], n_in), jnp.float32), node], axis=-1)
    eff_conn = (params["conn_mask"] > 0.5).astype(jnp.float32) * node[..., :, None] * src[..., None, :]
    conns = eff_conn.sum(axis=(-2, -1))
    hidden = node[..., :h_max].sum(axis=-1)
    return conns, hidden


def enforce_masks(params: dict, n_out: int = len(OUTPUT_LOGITS)) -> dict:
    """Projects `node_mask` and `conn_mask` to valid binary `{0, 1}` masks with outputs active."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).astype(jnp.float32)
    node = node.at[..., h_max:].set(1.0)
    src = jnp.concatenate([jnp.ones((*node.shape[:-1], n_in), jnp.float32), node], axis=-1)
    conn = ((params["conn_mask"] > 0.5) & (node[..., :, None] > 0.5) & (src[..., None, :] > 0.5)).astype(jnp.float32)
    return {**params, "node_mask": node, "conn_mask": conn}


def _add_connection(rng, params: dict, p_add: float) -> dict:
    """With probability `p_add`, activates one random inactive valid connection with a tiny weight."""
    k_do, k_pick, k_w = jax.random.split(rng, 3)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    eligible = _valid_pair_mask(node, n_in) & (conn < 0.5)
    flat_el = eligible.reshape(-1)
    has_any = flat_el.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_any
    logits = jnp.where(flat_el, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    new_w = NEW_CONN_STD * jax.random.normal(k_w, ())
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 1.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, new_w, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def _del_connection(rng, params: dict, p_del: float) -> dict:
    """With probability `p_del`, deactivates one random active connection (keeps at least 1 active)."""
    k_do, k_pick = jax.random.split(rng, 2)
    conn = params["conn_mask"]
    w0 = params["w0"]
    _, n_nodes = conn.shape
    active = conn > 0.5
    flat_act = active.reshape(-1)
    can_del = flat_act.sum() > 1
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & can_del
    logits = jnp.where(flat_act, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 0.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, 0.0, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def _add_neuron(rng, params: dict, p_add: float, n_out: int = len(OUTPUT_LOGITS)) -> dict:
    """With probability `p_add`, splits a random active connection A->B into A->h_new->B (function-preserving)."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    free = node[:h_max] < 0.5
    has_free = free.any()
    h_new = jnp.argmax(free)
    flat_act = (conn > 0.5).reshape(-1)
    has_conn = flat_act.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_free & has_conn

    idx = jax.random.categorical(k_pick, jnp.where(flat_act, 0.0, -1e9))
    dst, src = idx // n_nodes, idx % n_nodes
    w_old = w0[dst, src]
    # Small linear-regime gain alpha >= 0.25 so tanh(alpha * u) * (w_old / alpha) approximates w_old * u.
    alpha = jnp.maximum(0.25, jnp.abs(w_old) / W_MAX)
    w_in = alpha
    w_out = jnp.clip(w_old / alpha, -W_MAX, W_MAX)

    node_new = node.at[h_new].set(jnp.where(do_it, 1.0, node[h_new]))
    conn_split = conn.at[dst, src].set(0.0).at[h_new, src].set(1.0).at[dst, n_in + h_new].set(1.0)
    w0_split = w0.at[dst, src].set(0.0).at[h_new, src].set(w_in).at[dst, n_in + h_new].set(w_out)
    retain_split = params["retain"].at[h_new].set(0.0)
    abcde_split = params["abcde"].at[:, h_new].set(0.0)
    oja_split = params["oja"].at[h_new].set(OJA_START)
    out = {
        **params,
        "node_mask": node_new,
        "conn_mask": jnp.where(do_it, conn_split, conn),
        "w0": jnp.where(do_it, w0_split, w0),
        "retain": jnp.where(do_it, retain_split, params["retain"]),
        "abcde": jnp.where(do_it, abcde_split, params["abcde"]),
        "oja": jnp.where(do_it, oja_split, params["oja"]),
    }
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_new].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_new].set(0.0), out["stdp_f"])
    if "log_unit" in out:
        # A free slot's unit drifts under mutation while unused; a new neuron starts from the fresh unit.
        fresh = out["log_unit"].at[h_new].set(jnp.log(UNIT_START))
        out["log_unit"] = jnp.where(do_it, fresh, out["log_unit"])
    return out


def _del_neuron(rng, params: dict, p_del: float, n_out: int = len(OUTPUT_LOGITS)) -> dict:
    """With probability `p_del`, removes a random active hidden neuron and its incident connections."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    act_h = node[:h_max] > 0.5
    has_h = act_h.any()
    h_del = jax.random.categorical(k_pick, jnp.where(act_h, 0.0, -1e9))
    # Only delete if at least one active connection remains outside the deleted neuron's row/column.
    row_mask = jnp.arange(m)[:, None] != h_del
    col_mask = jnp.arange(n_nodes)[None, :] != (n_in + h_del)
    keep_conn = row_mask & col_mask
    remaining = (conn * keep_conn).sum()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & has_h & (remaining >= 1.0)
    node_new = node.at[h_del].set(jnp.where(do_it, 0.0, node[h_del]))
    conn_new = jnp.where(do_it, conn * keep_conn, conn)
    w0_new = jnp.where(do_it, w0 * keep_conn, w0)
    out = {**params, "node_mask": node_new, "conn_mask": conn_new, "w0": w0_new}
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_del].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_del].set(0.0), out["stdp_f"])
    return out


def mutate_growing(
    rng,
    params: dict,
    std: float,
    *,
    p_add_conn: float = 0.25,
    p_del_conn: float = 0.15,
    p_add_neuron: float = 0.08,
    p_del_neuron: float = 0.04,
    n_out: int = len(OUTPUT_LOGITS),
) -> dict:
    """Mutates a single `growing` genome: continuous Gaussian noise plus structural connection/neuron mutations.

    Binary masks (`conn_mask`, `node_mask`) are never given Gaussian noise; they change only through
    structural mutations. Works cleanly under `jax.vmap` and `jax.jit`.
    """
    k_cont, k_add_c, k_del_c, k_add_n, k_del_n = jax.random.split(rng, 5)
    mask_keys = ("conn_mask", "node_mask")
    cont = {k: v for k, v in params.items() if k not in mask_keys}
    leaves, treedef = jax.tree.flatten(cont)
    keys = jax.random.split(k_cont, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    out = {**jax.tree.unflatten(treedef, noisy), "conn_mask": params["conn_mask"], "node_mask": params["node_mask"]}
    out = enforce_masks(out, n_out=n_out)
    out = _add_connection(k_add_c, out, p_add_conn)
    out = _del_connection(k_del_c, out, p_del_conn)
    out = _add_neuron(k_add_n, out, p_add_neuron, n_out=n_out)
    out = _del_neuron(k_del_n, out, p_del_neuron, n_out=n_out)
    # Keep inactive weights at 0 so newly activated connections always start fresh.
    out = {**out, "w0": out["w0"] * out["conn_mask"]}
    return out


def crossover_growing(
    rng,
    p1: dict,
    p2: dict,
    *,
    overlap_min: float = 0.3,
    n_out: int = len(OUTPUT_LOGITS),
) -> dict:
    """Neuron-atomic sexual crossover between two `growing` genomes (compatible with `jax.vmap` / `jax.jit`).

    - Structural compatibility gate: computes Jaccard overlap of active `conn_mask` entries; if below
      `overlap_min`, falls back to an asexual copy of `p1` so incompatible topologies do not scramble.
    - Global plasticity/growth scalars: independent uniform 50/50 choice per scalar key.
    - Hidden neurons (`0..H_max-1`): swapped atomically per slot `h` — `node_mask[h]`, `abcde[:, h]`,
      `retain[h]`, `oja[h]`, the entire incoming row `[h, :]`, and the outgoing motor column `[H_max:, n_in + h]`
      all come from the same parent.
    - Direct `input -> output` edges recombine uniformly per edge; output node parameters and `out -> out`
      edges follow a per-output coin. Masks are enforced and inactive `w0` zeroed.
    """
    p1_clean = enforce_masks(p1, n_out=n_out)
    p1_clean = {**p1_clean, "w0": p1_clean["w0"] * p1_clean["conn_mask"]}
    p2_clean = enforce_masks(p2, n_out=n_out)
    p2_clean = {**p2_clean, "w0": p2_clean["w0"] * p2_clean["conn_mask"]}

    c1 = p1_clean["conn_mask"] > 0.5
    c2 = p2_clean["conn_mask"] > 0.5
    inter = (c1 & c2).sum().astype(jnp.float32)
    union = (c1 | c2).sum().astype(jnp.float32)
    jaccard = inter / jnp.maximum(union, 1.0)
    compat = jaccard >= float(overlap_min)

    m, n_nodes = p1_clean["conn_mask"].shape
    n_in = n_nodes - m
    h_max = m - n_out

    k_h, k_o, k_io, k_sc, k_hrm, k_ret = jax.random.split(rng, 6)
    take_h = jax.random.bernoulli(k_h, 0.5, (h_max,)) if h_max > 0 else jnp.zeros((0,), jnp.bool_)
    take_o = jax.random.bernoulli(k_o, 0.5, (n_out,))
    take_m = jnp.concatenate([take_h, take_o])  # (m,)

    # Build edge selection mask (m, n_nodes):
    # - Hidden rows [0:h_max, :] follow take_h[h]
    # - Output rows [h_max:m, :n_in] follow uniform per-edge coin
    # - Output rows [h_max:m, n_in:n_in+h_max] follow take_h[h] (atomic outgoing column of hidden neuron h)
    # - Output rows [h_max:m, n_in+h_max:] follow take_o[o]
    take_io = jax.random.bernoulli(k_io, 0.5, (n_out, n_in))
    take_ho = jnp.broadcast_to(take_h[None, :], (n_out, h_max))
    take_oo = jnp.broadcast_to(take_o[:, None], (n_out, n_out))
    take_out_rows = jnp.concatenate([take_io, take_ho, take_oo], axis=1)  # (n_out, n_nodes)
    take_hid_rows = jnp.broadcast_to(take_h[:, None], (h_max, n_nodes))  # (h_max, n_nodes)
    take_edge = jnp.concatenate([take_hid_rows, take_out_rows], axis=0)  # (m, n_nodes)

    take_hrm = None
    if "hormone_logit_decay" in p1_clean:
        take_hrm = jax.random.bernoulli(k_hrm, 0.5, p1_clean["hormone_logit_decay"].shape)
    take_ret = jax.random.bernoulli(k_ret, 0.5)

    scalar_keys = [k for k, v in p1_clean.items() if jnp.ndim(v) == 0]
    sc_keys = jax.random.split(k_sc, max(len(scalar_keys), 1))
    child = {}
    sc_idx = 0
    for k in p1_clean:
        v1, v2 = p1_clean[k], p2_clean[k]
        if k in ("conn_mask", "w0"):
            child[k] = jnp.where(take_edge, v2, v1)
        elif k in ("node_mask", "retain", "oja", "stdp_f", "log_unit"):
            child[k] = jnp.where(take_m, v2, v1)
        elif k == "abcde" or k in _HORMONE_NODE_KEYS:
            child[k] = jnp.where(take_m[None, :], v2, v1)
        elif k in _HORMONE_CHAN_KEYS and take_hrm is not None:
            child[k] = jnp.where(take_hrm, v2, v1)
        elif k in ("ret_w0", "ret_msg_w", "ret_scent_w"):
            child[k] = jnp.where(take_ret, v2, v1)
        elif jnp.ndim(v1) == 0:
            coin = jax.random.bernoulli(sc_keys[sc_idx], 0.5)
            sc_idx += 1
            child[k] = jnp.where(coin, v2, v1)
        else:
            child[k] = v1

    child = enforce_masks(child, n_out=n_out)
    child = {**child, "w0": child["w0"] * child["conn_mask"]}
    use_child = compat & (child["conn_mask"].sum() >= 1.0)
    return jax.tree.map(lambda c, a: jnp.where(use_child, c, a), child, p1_clean)


class GrowingBrain:
    """Duck-typed like JaxLife's Flax brains: initialize_carry, init, apply."""

    def __init__(self, config: dict):
        self.config = config
        self.brain_io = str(config.get("BRAIN_IO", "jaxlife"))
        self.matter = self.brain_io == "matter"
        self.social = social_enabled(config)
        self.imitation = imitation_enabled(config)
        self.predators = predators_enabled(config)
        self.carry = carry_enabled(config)
        self.asym_cue = asym_cue_enabled(config)
        self.crop_vision = crop_vision_enabled(config)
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
        self.vision_range = int(config.get("VISION_RANGE", 0))
        if self.matter:
            self.n_spatial = int(config["BRAIN_SPATIAL_CELLS"])
            self.c_cell = int(config["BRAIN_SPATIAL_CHANNELS"])
            self.c_ret = int(config.get("BRAIN_RETINA_OUT_CHANNELS", 2))
            self.n_scalar = int(config["BRAIN_SCALAR_INPUTS"])
            self.n_in = self.n_spatial * (self.c_ret if self.retina else self.c_cell) + self.n_scalar
            self.ret_shape = (self.c_cell, self.c_ret)
            self.out_logits = tuple(range(int(config["BRAIN_N_OUTPUTS"])))
        else:
            self.n_in = growing_n_inputs(config)
            self.out_logits = growing_output_logits(config)
            self.ret_shape = (RETINA_CHANNELS,)
        self.h_max = int(config.get("GROW_HIDDEN_MAX", DEFAULT_HIDDEN_MAX))
        self.n_out = len(self.out_logits)
        self.m = self.h_max + self.n_out
        self.n_nodes = self.n_in + self.m
        self.init_conns = int(config.get("GROW_INIT_CONNS", DEFAULT_INIT_CONNS))
        self.food_max = float(config.get("FOOD_MAX_PER_CELL", 64.0))
        self.cost_synapse = float(config.get("GROW_COST_SYNAPSE", 0.0))
        self.cost_neuron = float(config.get("GROW_COST_NEURON", 0.0))
        self.cost_hormone = float(config.get("GROW_COST_HORMONE", 0.0))
        r_vis = int(config.get("VISION_RANGE", 0))
        r_scout = int(config.get("SCOUT_VISION_RANGE", 0))
        r_hear = float(config.get("HEAR_RANGE", 0.0))
        r_base = float(config.get("TERRAIN_VIEW_RANGE", 0))
        cell_px = float(config.get("CELL_SIZE", 1.0))
        if self.social:
            self.view_agents = growing_view_agents(config)
            self.msg_channels = growing_msg_channels(config)
            max_asym_c = int(config["MESSAGE_SIZE"]) - 2
            if self.asym_cue and self.msg_channels > max_asym_c:
                raise ValueError(f"ASYM_CUE_POLARITY requires GROW_MSG_CHANNELS <= {max_asym_c}")
            self.self_msg_off = 4 + int(config["ACTION_REP_SIZE"]) + int(config["ID_SIZE"])
            self.other_msg_off = self.self_msg_off + int(config["MESSAGE_SIZE"])
            self.pos_norm_px = max(r_hear, float(r_scout), float(r_vis) if r_vis > 0 else r_base, r_base) * cell_px
        if self.predators:
            r_pred = max(r_scout, r_vis) if r_vis > 0 else r_base
            self.pred_pos_norm_px = float(r_pred) * cell_px
            self.pred_max_energy = max(float(config.get("PRED_INITIAL_ENERGY", 24.0)), 1.0)
        if self.carry:
            self.carry_off = 4 + int(config["ACTION_REP_SIZE"]) + int(config["ID_SIZE"]) - 3
            self.carry_cap = max(float(config.get("CARRY_CAPACITY", 32.0)), 1.0)
            self.carry_move_cost = float(config.get("CARRY_MOVE_COST", 0.1))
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
            if self.imitation:
                carry["ret_e_soc"] = jnp.zeros((RETINA_CHANNELS,), jnp.float32)
                carry["last_nbr_energy"] = jnp.zeros((), jnp.float32)
                carry["last_nbr_seen"] = jnp.zeros((), jnp.bool_)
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
        if self.retina:
            # 4-weight translation-invariant plastic retinal filter: all weights and learning rule signs evolved.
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
            if self.social:
                # Zero-init top-down auditory/message modulation of retinal valence: evolution discovers sign/gain.
                params["ret_msg_w"] = jnp.zeros((self.msg_channels, RETINA_CHANNELS), jnp.float32)
            if self.asym_cue:
                # Zero-init top-down private scent polarity modulation of retinal valence (0 for non-scouts).
                params["ret_scent_w"] = jnp.zeros((RETINA_CHANNELS,), jnp.float32)
        if self.imitation:
            params["imitation_w"] = jnp.asarray(0.0, jnp.float32)
            params["social_eat_w"] = jnp.asarray(0.0, jnp.float32)
            if self.retina:
                # Zero-init observational/vicarious retinal weights: evolution discovers sign and gain.
                params["ret_soc_eat_w"] = jnp.asarray(0.0, jnp.float32)
                params["ret_soc_de_w"] = jnp.asarray(0.0, jnp.float32)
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

    def birth_possible(self, energy) -> jnp.ndarray:
        threshold = self.config.get("REPRODUCE_THRESHOLD")
        return jnp.asarray(True) if threshold is None else energy >= threshold

    def _retina_features(self, obs) -> tuple[jnp.ndarray, int]:
        """Per-cell local sensory features `(side, side, 4)` and center cell index for translation-invariant retina."""
        f_raw = food_grid(obs, self.config) / self.food_max
        c_raw = cue_grid(obs, self.config) if self.config.get("FOOD_CUES") else jnp.zeros_like(f_raw)
        w_raw = water_grid(obs, self.config) if self.config.get("WATER_BODIES", 0) > 0 else jnp.zeros_like(f_raw)
        u = jnp.stack([f_raw, f_raw * c_raw, f_raw * (2.0 * c_raw**2 - 1.0), w_raw], axis=-1)
        r_max = int(self.config["TERRAIN_VIEW_RANGE"])
        if self.crop_vision:
            rv = self.vision_range
            u = u[r_max - rv : r_max + rv + 1, r_max - rv : r_max + rv + 1, :]
            return u, rv
        return u, r_max

    def inputs(self, obs, grid_override: jnp.ndarray | None = None) -> jnp.ndarray:
        """Grid+energy+bias view, plus neighbour/message view if GROW_SOCIAL, plus nearest predator if PREDATORS."""
        if grid_override is not None:
            f_grid = grid_override
        else:
            f_grid = food_grid(obs, self.config) / self.food_max
            if self.config.get("FOOD_CUES"):
                f_grid = f_grid * cue_grid(obs, self.config)
            if self.config.get("WATER_BODIES", 0) > 0:
                f_grid = f_grid - water_grid(obs, self.config)
            if self.crop_vision:
                r_max = int(self.config["TERRAIN_VIEW_RANGE"])
                rv = self.vision_range
                f_grid = f_grid[r_max - rv : r_max + rv + 1, r_max - rv : r_max + rv + 1]
        food = f_grid.reshape(-1)
        parts = [jnp.concatenate([food, obs.self[:1] / ENERGY_SCALE, jnp.ones((1,))])]
        if self.social:
            c = self.msg_channels
            parts.append(obs.self[self.other_msg_off : self.other_msg_off + c])
            if self.view_agents > 0:
                nbr = obs.agents[: self.view_agents]
                nbr_msg = nbr[:, self.self_msg_off : self.self_msg_off + c]
                nbr_energy = jnp.maximum(jnp.exp(nbr[:, 0]) - 1e-4, 0.0)
                seen = nbr_energy > 1e-3
                heard = jnp.max(jnp.abs(nbr_msg), axis=-1) > 1e-3
                present = (seen | heard).astype(jnp.float32)
                energy_norm = jnp.where(seen, jnp.clip(nbr[:, 0] / ENERGY_SCALE, -1.0, 1.0), 0.0)
                dx_norm = jnp.clip(nbr[:, 2] / self.pos_norm_px, -1.0, 1.0) * present
                dy_norm = jnp.clip(nbr[:, 3] / self.pos_norm_px, -1.0, 1.0) * present
                nbr_cols = [dx_norm[:, None], dy_norm[:, None], present[:, None], energy_norm[:, None], nbr_msg]
                if self.imitation:
                    # JaxLife Action.to_repr(): 0=x_move, 1=y_move, 3=eat (offset +4 in obs.agents).
                    nbr_act = jnp.stack([nbr[:, 4], nbr[:, 5], nbr[:, 7]], axis=-1) * seen[:, None]
                    nbr_cols.append(nbr_act)
                if self.carry:
                    nbr_carry = jnp.clip(nbr[:, self.carry_off + 1] / self.carry_cap, 0.0, 1.0) * seen
                    nbr_cols.append(nbr_carry[:, None])
                nbr_feats = jnp.concatenate(nbr_cols, axis=-1).reshape(-1)
                parts.append(nbr_feats)
        if self.predators:
            if obs.bots.shape[0] > 0:
                b0 = obs.bots[0]
                b_energy = jnp.maximum(jnp.exp(b0[0]) - 1e-4, 0.0)
                b_present = (b_energy > 1e-3).astype(jnp.float32)
                b_dx = jnp.clip(b0[1] / self.pred_pos_norm_px, -1.0, 1.0) * b_present
                b_dy = jnp.clip(b0[2] / self.pred_pos_norm_px, -1.0, 1.0) * b_present
                b_hp = jnp.clip(b_energy / self.pred_max_energy, 0.0, 1.0) * b_present
                parts.append(jnp.array([b_dx, b_dy, b_present, b_hp], jnp.float32))
            else:
                parts.append(jnp.zeros((4,), jnp.float32))
        if self.carry:
            slot_type = obs.self[self.carry_off]
            slot_amt = obs.self[self.carry_off + 1]
            slot_raw_cue = obs.self[self.carry_off + 2]
            has_slot = (slot_amt > 1e-3).astype(jnp.float32)
            slot_amt_norm = jnp.clip(slot_amt / self.carry_cap, 0.0, 1.0) * has_slot
            if self.config.get("FOOD_CUES"):
                if self.config.get("FOOD_CUE_RANDOM"):
                    slot_cue = jnp.where(slot_raw_cue >= 0.25, 2.0 * (slot_raw_cue - 1.0), 0.0) * has_slot
                else:
                    slot_cue = jnp.where(slot_raw_cue >= 1.5, -1.0, jnp.where(slot_raw_cue >= 0.5, 1.0, 0.0)) * has_slot
            else:
                slot_cue = jnp.asarray(0.0, jnp.float32)
            parts.append(jnp.array([slot_type * has_slot, slot_amt_norm, slot_cue], jnp.float32))
        if self.asym_cue:
            parts.append(obs.self[-2:])
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts)

    def _unit(self, genome: dict) -> jnp.ndarray:
        """The unit size `(m,)` of each target neuron for level brains, capped so K units are at most `W_MAX`."""
        return jnp.clip(jnp.exp(genome["log_unit"]), 1e-3, W_MAX / self.levels)

    def genome_levels(self, genome: dict, conn_mask: jnp.ndarray) -> jnp.ndarray:
        """Starting levels from `w0`: an active connection is at least level 1 in the sign of its weight."""
        mag = jnp.clip(jnp.round(jnp.abs(genome["w0"]) / self._unit(genome)[:, None]), 1.0, float(self.levels))
        return jnp.sign(genome["w0"]) * mag * conn_mask

    def synapse_list(self, genome: dict) -> dict:
        """The genome's active connections as a list of `slots` entries, in slot order `dst * n_nodes + src`.

        Each entry has `src`, `dst`, `on` (False for unused entries), and the starting `level0`. If the genome has
        more connections than slots, the list keeps the first `slots` of them.
        """
        node_b = (genome["node_mask"] > 0.5).at[self.h_max :].set(True)
        src_b = jnp.concatenate([jnp.ones((self.n_in,), jnp.bool_), node_b])
        mask = (genome["conn_mask"] > 0.5) & node_b[:, None] & src_b[None, :]
        (flat,) = jnp.nonzero(mask.reshape(-1), size=self.slots, fill_value=-1)
        on = flat >= 0
        flat = jnp.where(on, flat, 0)
        dst, src = flat // self.n_nodes, flat % self.n_nodes
        w0 = genome["w0"].reshape(-1)[flat]
        mag = jnp.clip(jnp.round(jnp.abs(w0) / self._unit(genome)[dst]), 1.0, float(self.levels))
        level0 = jnp.sign(w0) * mag * on
        return {"src": src.astype(jnp.int32), "dst": dst.astype(jnp.int32), "on": on, "level0": level0.astype(jnp.int8)}

    def prepare(self, genome: dict) -> dict:
        """The run form of a genome that does not change during a run: adds the synapse list once for list brains."""
        if not self.slots:
            return genome
        return {**genome, "syn": self.synapse_list(genome)}

    def _list_grow(self, carry, started, node_mask_b, src, dst, on_b, m_node, theta_grow, grow_decay, eta_eff, bits):
        """Lifetime growth for list brains, the same rule as the full matrix on a pool of candidate connections.

        Each candidate keeps the running mean of post * pre * M(t). One over `theta_grow` takes a free list entry
        (in candidate order while entries last). Taken, unusable, and stale candidates (one each step, in turn,
        unless half-way to the threshold) are replaced by pairs drawn by the activity of the source and target.
        """
        n_nodes, c = self.n_nodes, self.candidates
        src_ok = jnp.concatenate([jnp.ones((self.n_in,), jnp.bool_), node_mask_b])
        c_src, c_dst = carry["cand_src"], carry["cand_dst"]
        c_idx = c_dst * n_nodes + c_src
        taken = jnp.any((c_idx[:, None] == (dst * n_nodes + src)[None, :]) & on_b[None, :], axis=1)
        earlier = jnp.arange(c)[None, :] < jnp.arange(c)[:, None]
        dup = jnp.any((c_idx[:, None] == c_idx[None, :]) & earlier, axis=1)
        valid = node_mask_b[c_dst] & src_ok[c_src] & ~taken & ~dup & started
        corr = carry["state"][c_dst] * carry["last_pre"][c_src] * m_node[c_dst]
        score = jnp.where(valid, grow_decay * carry["cand_score"] + (1.0 - grow_decay) * corr, 0.0)
        want = valid & (jnp.abs(score) > theta_grow) & (eta_eff > 0.0)
        free = ~on_b
        want_rank = jnp.cumsum(want) - 1
        grant = want & (want_rank < free.sum())
        hit = free[:, None] & grant[None, :] & ((jnp.cumsum(free) - 1)[:, None] == want_rank[None, :])
        sprout = hit.any(axis=1)
        src = jnp.where(sprout, jnp.sum(jnp.where(hit, c_src[None, :], 0), axis=1), src)
        dst = jnp.where(sprout, jnp.sum(jnp.where(hit, c_dst[None, :], 0), axis=1), dst)

        turn = (jnp.arange(c) == carry["grow_step"] % c) & (jnp.abs(score) <= 0.5 * theta_grow)
        replace = grant | ~valid | turn
        k = jnp.arange(c, dtype=jnp.uint32)

        def draw(p, u):
            cum = jnp.cumsum(p)
            # Count of running totals at or under the draw: a plain compare, much faster than a binary search here.
            return jnp.minimum((cum[None, :] <= (u * cum[-1])[:, None]).sum(axis=1), p.shape[0] - 1).astype(jnp.int32)

        p_src = (jnp.abs(carry["last_pre"]) + GROW_SAMPLE_FLOOR) * src_ok
        p_dst = (jnp.abs(carry["state"]) + GROW_SAMPLE_FLOOR) * node_mask_b
        c_src = jnp.where(replace, draw(p_src, hash_uniform(bits, k, 3)), c_src)
        c_dst = jnp.where(replace, draw(p_dst, hash_uniform(bits, k, 4)), c_dst)
        score = jnp.where(replace, 0.0, score)
        return src, dst, on_b | sprout, sprout, c_src, c_dst, score

    def _size_cost(
        self,
        conn_mask: jnp.ndarray | None,
        node_mask: jnp.ndarray,
        genome: dict | None = None,
        synapses: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        if self.cost_synapse == 0.0 and self.cost_neuron == 0.0 and self.cost_hormone == 0.0:
            return jnp.asarray(0.0, jnp.float32)
        conns = conn_mask.sum() if synapses is None else synapses
        hidden = node_mask[: self.h_max].sum()
        cost = self.cost_synapse * conns + self.cost_neuron * hidden
        if self.cost_hormone > 0.0 and self.n_hormones > 0 and genome is not None:
            cost = cost + self.cost_hormone * hormone_weight_count(genome, node_mask)
        return cost

    def apply(self, genome, carry, obs):
        eta = jnp.exp(genome["log_eta"])
        trace = jax.nn.sigmoid(genome["logit_trace"])
        decay = jnp.clip(jnp.exp(genome["log_decay"]), 0.0, 1.0)
        noise = jnp.exp(genome["log_noise"])
        # Outputs respond immediately (retain = 0); hidden neurons keep evolved leak up to RETAIN_MAX.
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX).at[self.h_max :].set(0.0)

        # 1. Gene-free M(t) without walking erosion: subtract this agent's own expected step cost so normal
        #    walking/standing gives net_dE == 0 (M == 0), food gives M > 0, poison gives M < 0, birth gives +1.
        if self.matter:
            energy = carry["last_energy"]
            age = jnp.zeros((), jnp.float32)
            born = jnp.asarray(obs.born, jnp.bool_)
            net_dE = obs.reward_delta
        else:
            energy = jnp.maximum(jnp.exp(obs.self[0]) - 1e-4, 0.0)
            age = jnp.maximum(jnp.exp(obs.self[1]) - 1e-4, 0.0)
            born = (obs.self[REPRODUCED] > 0.5) & self.birth_possible(carry["last_energy"])
            net_dE = (energy - carry["last_energy"]) + carry["last_cost"]
        started = jnp.asarray(carry["started"], jnp.bool_)
        m = jnp.where(born, REPRODUCE_SIGNAL, jnp.tanh(net_dE / M_SCALE)) * started.astype(jnp.float32)
        if self.imitation and self.view_agents > 0 and obs.agents.shape[0] > 0:
            # ADR 0005 Step 5 (Candidate A): gene-weighted social imitation modulation in M(t).
            nbr0 = obs.agents[0]
            seen0 = (jnp.maximum(jnp.exp(nbr0[0]) - 1e-4, 0.0) > 1e-3).astype(jnp.float32)
            own_prev_y = carry["state"][self.h_max :]
            align = (own_prev_y[0] * nbr0[4] + own_prev_y[1] * nbr0[5] + jax.nn.sigmoid(own_prev_y[2]) * nbr0[7]) / 3.0
            m_social = jnp.tanh(genome["imitation_w"] * align + genome["social_eat_w"] * nbr0[7]) * seen0
            m = jnp.clip(m + m_social, -2.0, 2.0) * started.astype(jnp.float32)

        # 2. Initialize masks and weights from genome on step 0, then apply Stage 3 RigL growth and Hebbian update.
        node_mask_b = jnp.where(started, jnp.asarray(carry["node_mask"], jnp.bool_), genome["node_mask"] > 0.5)
        node_mask_b = node_mask_b.at[self.h_max :].set(True)
        node_mask = node_mask_b.astype(jnp.float32)
        if self.slots:
            # Synapse list brains: the wiring is fixed for life, so it comes from the genome (built once by
            # `prepare`, or here at each step if the genome has no list).
            syn = genome["syn"] if "syn" in genome else self.synapse_list(genome)
            src, dst, on_b = syn["src"], syn["dst"], syn["on"]
            if self.list_rigl:
                # With lifetime growth the wiring changes, so after birth it comes from the carry.
                src = jnp.where(started, carry["syn_src"], src)
                dst = jnp.where(started, carry["syn_dst"], dst)
                on_b = jnp.where(started, carry["syn_on"], on_b)
            on_f = on_b.astype(jnp.float32)
            unit_all = self._unit(genome)
            unit_s = unit_all[dst]
            lvl_prev = jnp.where(started, carry["syn_level"], syn["level0"]).astype(jnp.float32) * on_f
            w_prev = lvl_prev * unit_s
            e_prev = carry["syn_e"] * on_f
            conn_mask = None
        else:
            src_mask_b = jnp.concatenate([jnp.ones((self.n_in,), jnp.bool_), node_mask_b])
            valid_b = node_mask_b[:, None] & src_mask_b[None, :]
            conn_mask_b = (
                jnp.where(started, jnp.asarray(carry["conn_mask"], jnp.bool_), genome["conn_mask"] > 0.5) & valid_b
            )
            conn_mask = conn_mask_b.astype(jnp.float32)
            if self.levels:
                unit_col = self._unit(genome)[:, None]
                lvl_prev = (
                    jnp.where(started, carry["level"].astype(jnp.float32), self.genome_levels(genome, conn_mask))
                    * conn_mask
                )
                w_prev = lvl_prev * unit_col
            else:
                w_prev = jnp.where(started, carry["w"], jnp.clip(genome["w0"], -W_MAX, W_MAX)) * conn_mask
            e_prev = carry["e"] * conn_mask

        # Stage 3 (Hebbian RigL): inactive valid synapses track causal running mean of pre_{t-1} * post_{t-1} * M(t).
        grow_decay = jax.nn.sigmoid(genome["logit_grow_decay"]) if "logit_grow_decay" in genome else jnp.asarray(0.88)
        theta_grow = jnp.exp(genome["log_theta_grow"]) if "log_theta_grow" in genome else jnp.asarray(jnp.inf)
        prune_thresh = jnp.exp(genome["log_prune_thresh"]) if "log_prune_thresh" in genome else jnp.asarray(0.0)
        prune_steps = (
            jnp.maximum(jnp.exp(genome["log_prune_steps"]), 1.0)
            if "log_prune_steps" in genome
            else jnp.asarray(jnp.inf)
        )
        state_prev = carry["state"] * node_mask
        if self.n_hormones > 0:
            # ADR 0006: unlabeled slow hormone channels released by active neurons + M(t) modulate gain/bias/plasticity.
            h_prev = carry["hormones"]
            h_decay = jnp.clip(jax.nn.sigmoid(genome["hormone_logit_decay"]), 0.0, 0.99)
            release = jnp.tanh(genome["hormone_emit"] @ state_prev + genome["hormone_m_emit"] * m)
            hormones = jnp.where(started, h_decay * h_prev + (1.0 - h_decay) * release, jnp.zeros_like(h_prev))
            if self.hormones_phasic:
                # Phasic contrast (`release - h_prev`): instantaneous surge/dip relative to each channel's tonic level.
                phasic = jnp.where(started, release - h_prev, jnp.zeros_like(h_prev))
                m_eff = jnp.clip(
                    m + hormones @ genome["hormone_rec_plast"] + phasic @ genome["hormone_rec_phasic_plast"],
                    -2.0,
                    2.0,
                ) * started.astype(jnp.float32)
                h_bias = hormones @ genome["hormone_rec_bias"] + phasic @ genome["hormone_rec_phasic_bias"]
            else:
                m_eff = jnp.clip(m + hormones @ genome["hormone_rec_plast"], -2.0, 2.0) * started.astype(jnp.float32)
                h_bias = hormones @ genome["hormone_rec_bias"]
            eta_eff = eta * jnp.exp(jnp.clip(hormones @ genome["hormone_rec_eta"], -2.0, 2.0))
            noise_eff = noise * jnp.exp(jnp.clip(hormones @ genome["hormone_rec_noise"], -2.0, 2.0))
            h_gain = jnp.clip(1.0 + hormones @ genome["hormone_rec_gain"], 0.1, 3.0)
            m_col = m_eff[:, None]
        else:
            hormones = None
            eta_eff = eta
            noise_eff = noise
            h_gain = 1.0
            h_bias = 0.0
            m_col = m

        if self.dense_rigl:
            inactive_b = valid_b & (~conn_mask_b)
            hebb_corr = carry["state"][:, None] * carry["last_pre"][None, :] * m_col
            grow_score = jnp.where(inactive_b, grow_decay * carry["grow_score"] + (1.0 - grow_decay) * hebb_corr, 0.0)
            sprout = inactive_b & (jnp.abs(grow_score) > theta_grow) & (eta_eff > 0.0) & started
            conn_mask_b = conn_mask_b | sprout
            conn_mask = conn_mask_b.astype(jnp.float32)
            w_prev = jnp.where(sprout, 0.0, w_prev)
            e_prev = jnp.where(sprout, 0.0, e_prev)
            grow_score = jnp.where(sprout, 0.0, grow_score)

        if self.levels:
            # Level brains: the same decay + Hebbian change, in units, rounded at random to whole levels (mean
            # exactly the float change). Seeded hash numbers keep runs reproducible.
            rng, k_n, k_jump = jax.random.split(carry["rng"], 3)
            jump_bits = jax.random.bits(k_jump, (2,), jnp.uint32)
            if self.slots:
                m_node = m_col[:, 0] if hormones is not None else jnp.full((self.m,), m_col)
                if self.list_rigl:
                    src, dst, on_b, sprout, cand_src, cand_dst, cand_score = self._list_grow(
                        carry, started, node_mask_b, src, dst, on_b, m_node, theta_grow, grow_decay, eta_eff, jump_bits
                    )
                    # New synapses start at level 0 with no trace, like sprouts in the full matrix.
                    on_f = on_b.astype(jnp.float32)
                    unit_s = unit_all[dst]
                    lvl_prev = jnp.where(sprout, 0.0, lvl_prev)
                    e_prev = jnp.where(sprout, 0.0, e_prev)
                    w_prev = lvl_prev * unit_s
                # The same slot index as the full matrix, so both forms draw the same numbers.
                slot_idx = (dst * self.n_nodes + src).astype(jnp.uint32)
                m_syn = m_node[dst]
                dlvl = (eta_eff * m_syn * e_prev - decay * w_prev) / unit_s
                lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
                lvl = jnp.clip(lvl_prev + lvl, -float(self.levels), float(self.levels)) * on_f
                w = lvl * unit_s
            else:
                slot_idx = jnp.arange(self.m * self.n_nodes, dtype=jnp.uint32).reshape(self.m, self.n_nodes)
                dlvl = (eta_eff * m_col * e_prev - decay * w_prev) / unit_col
                lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
                lvl = jnp.clip(lvl_prev + lvl, -float(self.levels), float(self.levels)) * conn_mask
                w = lvl * unit_col
        else:
            w = jnp.clip((1.0 - decay) * w_prev + eta_eff * m_col * e_prev, -W_MAX, W_MAX) * conn_mask

        # 3. Single CTRNN-style recurrent step over all active nodes (loops allowed, no topological sort).
        if not self.levels:
            rng, k_n = jax.random.split(carry["rng"])
        if self.retina:
            # Update the 4 shared retinal weights from M(t) and the previous center-cell trace before viewing obs(t).
            ret_w_prev = jnp.where(started, carry["ret_w"], jnp.clip(genome["ret_w0"], -W_MAX, W_MAX))
            ret_eta = jnp.exp(genome["ret_log_eta"])
            ret_decay = jnp.clip(jnp.exp(genome["ret_log_decay"]), 0.0, 1.0)
            ret_trace = jax.nn.sigmoid(genome["ret_logit_trace"])
            ret_dw = m * carry["ret_e"]
            if self.imitation:
                if self.view_agents > 0 and obs.agents.shape[0] > 0:
                    nbr0_r = obs.agents[0]
                    nbr_e_r = jnp.maximum(jnp.exp(nbr0_r[0]) - 1e-4, 0.0)
                    seen0_b = nbr_e_r > 1e-3
                    nbr_de = jnp.where(
                        seen0_b & carry["last_nbr_seen"] & started, nbr_e_r - carry["last_nbr_energy"], 0.0
                    )
                    m_ret_soc = (
                        jnp.tanh(
                            genome["ret_soc_eat_w"] * nbr0_r[7] + genome["ret_soc_de_w"] * jnp.tanh(nbr_de / M_SCALE)
                        )
                        * seen0_b.astype(jnp.float32)
                        * started.astype(jnp.float32)
                    )
                    ret_dw = ret_dw + m_ret_soc * carry["ret_e_soc"]
                else:
                    nbr0_r = None
                    nbr_e_r = jnp.asarray(0.0, jnp.float32)
                    seen0_b = jnp.asarray(False, jnp.bool_)
            ret_w = jnp.clip((1.0 - ret_decay) * ret_w_prev + ret_eta * ret_dw, -W_MAX, W_MAX)
            if self.matter:
                encoded = jnp.tanh(obs.spatial @ ret_w)
                x = jnp.concatenate([encoded.reshape(-1), obs.scalar])
                u_a = obs.aim_features
                v_a = jnp.tanh(u_a @ ret_w)
                ret_e = (
                    ret_trace * carry["ret_e"] + genome["ret_a"] * jnp.outer(u_a, v_a) + genome["ret_b"] * u_a[:, None]
                )
            else:
                ret_w_eff = ret_w
                if self.social and self.view_agents > 0 and obs.agents.shape[0] > 0 and "ret_msg_w" in genome:
                    nbr0_msg_r = obs.agents[0, self.self_msg_off : self.self_msg_off + self.msg_channels]
                    ret_w_eff = ret_w_eff + nbr0_msg_r @ genome["ret_msg_w"]
                if self.asym_cue and "ret_scent_w" in genome:
                    ret_w_eff = ret_w_eff + obs.self[-2] * genome["ret_scent_w"]
                ret_w_eff = jnp.clip(ret_w_eff, -W_MAX, W_MAX)
                u_ret, c_idx = self._retina_features(obs)
                val_grid = jnp.tanh(jnp.einsum("ijk,k->ij", u_ret, ret_w_eff))
                x = self.inputs(obs, grid_override=val_grid)
                u_c = u_ret[c_idx, c_idx]
                v_c = val_grid[c_idx, c_idx]
                ret_e = ret_trace * carry["ret_e"] + genome["ret_a"] * v_c * u_c + genome["ret_b"] * u_c
            if self.imitation:
                if nbr0_r is not None:
                    cell_px = float(self.config["CELL_SIZE"])
                    ox = jnp.floor((jnp.mod(obs.self[2], cell_px) + nbr0_r[2]) / cell_px).astype(jnp.int32)
                    oy = jnp.floor((jnp.mod(obs.self[3], cell_px) + nbr0_r[3]) / cell_px).astype(jnp.int32)
                    in_vis = seen0_b & (jnp.abs(ox) <= c_idx) & (jnp.abs(oy) <= c_idx)
                    ix = jnp.clip(c_idx + ox, 0, u_ret.shape[1] - 1)
                    iy = jnp.clip(c_idx + oy, 0, u_ret.shape[0] - 1)
                    u_nbr = jnp.where(in_vis, u_ret[iy, ix], jnp.zeros((RETINA_CHANNELS,), jnp.float32))
                    v_nbr = jnp.where(in_vis, val_grid[iy, ix], jnp.asarray(0.0, jnp.float32))
                    ret_e_soc = (
                        ret_trace * carry["ret_e_soc"] + genome["ret_a"] * v_nbr * u_nbr + genome["ret_b"] * u_nbr
                    )
                else:
                    ret_e_soc = jnp.zeros((RETINA_CHANNELS,), jnp.float32)
        elif self.matter:
            x = jnp.concatenate([obs.spatial.reshape(-1), obs.scalar])
        else:
            x = self.inputs(obs)
        if self.predictive:
            # ADR 0004: local prediction error err = x(t) - P [h(t-1), y(t-1)] updates P (delta rule), Q (loop
            # alignment toward P_h^T), and hidden-only weights w[:h_max, :] (output rows still learn only from M(t)).
            eta_p = jnp.exp(genome["pc_log_eta_p"])
            eta_f = jnp.exp(genome["pc_log_eta_f"])
            eta_q = jnp.exp(genome["pc_log_eta_q"])
            pc_decay = jnp.clip(jnp.exp(genome["pc_log_decay"]), 0.0, 1.0)
            eta_homeo = jnp.exp(genome["pc_log_homeo"])
            target_act = jax.nn.sigmoid(genome["pc_logit_target"])
            started_f = started.astype(jnp.float32)
            err = jnp.clip(x - carry["pc_x_hat"], -2.0, 2.0) * started_f
            pc_err_mse = jnp.mean(err**2)
            pc_P = (
                jnp.clip((1.0 - pc_decay) * carry["pc_P"] + eta_p * jnp.outer(err, state_prev), -W_MAX, W_MAX)
                * node_mask[None, :]
            )
            q_prev = carry["pc_Q"] * node_mask[: self.h_max, None]
            pc_Q = (
                jnp.where(
                    started,
                    jnp.clip(
                        (1.0 - pc_decay) * q_prev + eta_q * jnp.outer(state_prev[: self.h_max], err), -W_MAX, W_MAX
                    ),
                    q_prev,
                )
                * node_mask[: self.h_max, None]
            )
            delta_h = jnp.clip(q_prev @ err, -2.0, 2.0) * node_mask[: self.h_max]
            dw_pc_h = eta_f * jnp.outer(delta_h, carry["last_pre"])
            w = w.at[: self.h_max, :].set(jnp.clip(w[: self.h_max, :] + dw_pc_h, -W_MAX, W_MAX)) * conn_mask
        pre = jnp.concatenate([x, state_prev])
        n_vec = noise_eff * jax.random.normal(k_n, (self.m,)) * node_mask
        if self.slots:
            # Sum each entry's input into its target. A masked sum (not a scatter-add) keeps the order fixed, so
            # runs repeat exactly on the GPU.
            pre_s = pre[src]
            hits = dst[None, :] == jnp.arange(self.m)[:, None]
            drive = jnp.sum(jnp.where(hits, (w * pre_s)[None, :], 0.0), axis=1)
        else:
            drive = w @ pre
        raw = jnp.tanh(h_gain * drive + h_bias + n_vec)
        state = (retain * state_prev + (1.0 - retain) * raw) * node_mask
        y = state[self.h_max :]

        # 4. Oja shrinkage on active connections (same form as hebbian.py; off when eta == 0).
        oja_f = jnp.maximum(genome["oja"], 0.0)
        if self.slots:
            shrink = jnp.clip(eta_eff * oja_f * state**2, 0.0, 1.0)[dst]
            lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, slot_idx, 2))
            lvl = jnp.clip(lvl, -float(self.levels), float(self.levels)) * on_f
        elif self.levels:
            shrink = jnp.clip(eta_eff * oja_f * state**2, 0.0, 1.0)[:, None]
            lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, slot_idx, 2))
            lvl = jnp.clip(lvl, -float(self.levels), float(self.levels)) * conn_mask
            w = lvl * unit_col
        else:
            w = w * jnp.clip(1.0 - eta_eff * oja_f * state**2, 0.0, 1.0)[:, None] * conn_mask
        if self.predictive:
            # ADR 0004 step 6 (Wang et al., 2026): slow homeostatic scaling on hidden weights toward target_act.
            pc_h_act = jnp.where(
                started,
                0.95 * carry["pc_h_act"] + 0.05 * (state[: self.h_max] ** 2),
                carry["pc_h_act"],
            )
            homeo_scale = jnp.where(
                started,
                jnp.clip(1.0 + eta_homeo * (target_act - pc_h_act), 0.95, 1.05),
                1.0,
            )
            w = (
                w.at[: self.h_max, :].set(jnp.clip(w[: self.h_max, :] * homeo_scale[:, None], -W_MAX, W_MAX))
                * conn_mask
            )
            pc_x_hat = pc_P @ state

        # 5. Update eligibility trace on active connections for the next step's M(t).
        if self.slots:
            a, b, c, d, en = genome["abcde"][:, dst]
            post_s = state[dst]
            elig = a * post_s * pre_s + b * pre_s + c * post_s + d + en * n_vec[dst] * pre_s
            if self.stdp:
                d_post = (state - state_prev) * started.astype(jnp.float32)
                elig = elig + (genome["stdp_f"] * d_post)[dst] * pre_s
            e = (trace * e_prev + elig) * on_f
        else:
            elig = _eligibility(genome["abcde"], pre, state, n_vec)
            if self.stdp:
                # Local differential Hebbian / asymmetric STDP term: F_i * (post_i(t) - post_i(t-1)) * pre_j(t).
                d_post = (state - state_prev) * started.astype(jnp.float32)
                elig = elig + (genome["stdp_f"] * d_post)[:, None] * pre[None, :]
            e = (trace * e_prev + elig) * conn_mask

        # 6. Stage 3 pruning: deactivate active synapses whose |w| stays under prune_thresh for prune_steps.
        if self.list_rigl:
            is_weak = on_b & (jnp.abs(lvl * unit_s) < prune_thresh) & (~sprout)
            age_prev = jnp.where(started, carry["syn_age"], jnp.int16(0))
            syn_age = jnp.where(is_weak, jnp.minimum(age_prev + jnp.int16(1), jnp.int16(32000)), jnp.int16(0))
            do_prune = on_b & (syn_age.astype(jnp.float32) >= prune_steps) & (eta_eff > 0.0) & started
            on_b = on_b & (~do_prune)
            on_f = on_b.astype(jnp.float32)
            lvl = lvl * on_f
            e = e * on_f
            syn_age = jnp.where(on_b, syn_age, jnp.int16(0))
        if self.dense_rigl:
            is_weak = conn_mask_b & (jnp.abs(w) < prune_thresh) & (~sprout)
            prune_age_prev = jnp.asarray(carry["prune_age"], jnp.int16)
            prune_age = jnp.where(is_weak, jnp.minimum(prune_age_prev + jnp.int16(1), jnp.int16(32000)), jnp.int16(0))
            do_prune = conn_mask_b & (prune_age.astype(jnp.float32) >= prune_steps) & (eta_eff > 0.0) & started
            conn_mask_b = conn_mask_b & (~do_prune)
            conn_mask = conn_mask_b.astype(jnp.float32)
            w = w * conn_mask
            e = e * conn_mask
            prune_age = jnp.where(conn_mask_b, prune_age, jnp.int16(0))
            grow_score = jnp.where(do_prune, 0.0, grow_score)

        if self.matter:
            # The world handles metabolic/action costs and supplies the exact reward_delta next step.
            step_cost = self._size_cost(conn_mask, node_mask, genome, jnp.abs(lvl).sum() if self.levels else None)
            action = BrainAction(logits=y)
        else:
            # 7. Compute exact expected non-eating cost of this step for the next step's gene-free M(t).
            r = self.config["TERRAIN_VIEW_RANGE"]
            side = 2 * r + 1
            grid_view = obs.grid.reshape(side, TERRAIN_FIELDS, side)
            move_mult = grid_view[r, 1, r]
            action_logits = jnp.zeros(action_logits_size(self.config)).at[jnp.array(self.out_logits)].set(y)
            action = _logits_to_actions(action_logits, self.config)
            if self.predators:
                # Clamp hit >= 0: JaxLife's logits_to_actions passes raw signed logit to hit, where negative hit
                # would invert HIT_COST into free energy and heal bots.
                action = action.replace(hit=jnp.maximum(action.hit, 0.0))
            step_cost = (
                float(self.config["LIFE_COST"])
                + age / float(self.config["AGE_COST"])
                + float(self.config["MOVE_COST"]) * move_mult * (jnp.abs(action.x_move) + jnp.abs(action.y_move))
                + self._size_cost(conn_mask, node_mask, genome, jnp.abs(lvl).sum() if self.levels else None)
            )
            if self.social:
                msg_mult = grid_view[r, 4, r]
                step_cost = step_cost + float(self.config.get("MESSAGE_COST", 0.0)) * msg_mult * action.message_other
            if self.predators:
                step_cost = step_cost + float(self.config.get("HIT_COST", 0.0)) * action.hit
            if self.carry:
                has_item = (obs.self[self.carry_off + 1] > 1e-3).astype(jnp.float32)
                step_cost = step_cost + self.carry_move_cost * has_item * (
                    jnp.abs(action.x_move) + jnp.abs(action.y_move)
                )

        new_carry = {
            "node_mask": node_mask_b,
            "state": state,
            "last_pre": pre,
            "last_energy": energy,
            "last_cost": step_cost,
            "started": jnp.asarray(True, jnp.bool_),
            "rng": rng,
        }
        if self.slots:
            new_carry["syn_level"] = lvl.astype(jnp.int8)
            new_carry["syn_e"] = e
            if self.list_rigl:
                new_carry.update(
                    {
                        "syn_src": src,
                        "syn_dst": dst,
                        "syn_on": on_b,
                        "syn_age": syn_age,
                        "cand_src": cand_src,
                        "cand_dst": cand_dst,
                        "cand_score": cand_score,
                        "grow_step": carry["grow_step"] + 1,
                    }
                )
        else:
            new_carry["e"] = e
            new_carry["conn_mask"] = conn_mask_b
            if self.levels:
                new_carry["level"] = lvl.astype(jnp.int8)
            else:
                new_carry["w"] = w
        if self.dense_rigl:
            new_carry["grow_score"] = grow_score
            new_carry["prune_age"] = prune_age
        if hormones is not None:
            new_carry["hormones"] = hormones
        if self.retina:
            new_carry["ret_w"] = ret_w
            new_carry["ret_e"] = ret_e
            if self.imitation:
                new_carry["ret_e_soc"] = ret_e_soc
                new_carry["last_nbr_energy"] = nbr_e_r
                new_carry["last_nbr_seen"] = seen0_b
        if self.predictive:
            new_carry["pc_P"] = pc_P
            new_carry["pc_Q"] = pc_Q
            new_carry["pc_x_hat"] = pc_x_hat
            new_carry["pc_err_mse"] = pc_err_mse
            new_carry["pc_h_act"] = pc_h_act
        return action, new_carry
