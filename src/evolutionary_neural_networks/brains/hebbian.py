"""Hebbian brain, stage 1 (ADR 0003): weights that start at zero and change during life, with memory.

The genome holds the learning rule and the starting weights (`w1_0`, `w2_0`). The weights live in the carry: on
its first step an agent takes its starting weights from its genome (an inherited instinct), and then changes them
each step with a three-factor rule:

    M(t)   = tanh((dE - baseline) / M_SCALE)          global signal: change in the agent's own energy,
                                                      minus a running average of that change
    M(t)   = REPRODUCE_SIGNAL                         instead, on the step after the agent had a child: the
                                                      birth cost is not a foraging loss, and a birth is the
                                                      outcome that evolution rewards
    e_ij  <- trace * e_ij + A_i post_i pre_j + B_i pre_j + C_i post_i + D_i + E_i noise_i pre_j
    w_ij  <- clip((1 - decay) * w_ij + eta * M(t) * e_ij)

- pre_j: input or hidden activity; post_i: the neuron's output after tanh; noise_i: the exploration noise
  added to the neuron's input this step. The E term is node perturbation: noise that came before more
  energy is made more likely.
- A..E, eta, trace, decay and the noise size are evolved, per neuron (A..E) or per layer (the others).
- Memory (ADR 0003, "Memory"): the hidden layer is recurrent and leaky. Its previous output h_prev is a second
  input to it, through plastic weights wr (zero at birth) with their own evolved rule block `lr`, and
      h = retain * h_prev + (1 - retain) * tanh(w1 x + wr h_prev + noise)
  with `retain` evolved per hidden neuron (clipped to [0, RETAIN_MAX]). With retain 0 and an all-zero A..E in `lr`,
  wr stays 0 and the brain is the feedforward stage 1 brain step for step: upgrade_genome() gives genomes
  saved before the memory existed exactly these values, so their behavior does not change.
- Starting weights (ADR 0003, "Inherited starting weights"): w1 and w2 begin each life at the genome's w1_0 and
  w2_0 (clipped to W_MAX), and evolve by mutation like the rule. Genomes saved before they existed get zeros
  (upgrade_genome), which is the old start from zero, so they act as before. The recurrent weights wr still
  start at zero.
- Oja term (ADR 0003, "Lessons from studies of evolved plasticity"): after each step, every weight into neuron i
  shrinks by its own size times the neuron's squared output, w_ij <- w_ij * (1 - eta * F_i * post_i^2), with
  F_i = max(oja_i, 0) evolved per neuron. Active neurons cannot keep growing their weights to the clip, and a weight
  that is no longer reinforced fades, so a rule can be unlearned. It does not depend on M(t). Genomes saved before
  it existed get oja = 0 (upgrade_genome), which turns it off; with learning off (eta 0) it is off too.
- Credit is causal: M(t) is the result of the previous step's action, so it updates the weights with the
  trace of the steps before this one, and only then does this step's activity enter the trace.

Inputs: the food in the 9 x 9 view (scaled to [0, 1]), the agent's log energy, and a constant 1 (bias).
Outputs: x_move, y_move, eat, reproduce; all other action logits are 0. No masks or size cost yet (stage 2).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks.brains.actions import action_logits_size
from evolutionary_neural_networks.brains.reference import cue_grid, food_grid, water_grid

# Logit indexes that logits_to_actions reads as x_move, y_move, eat (> 0) and reproduce (> 0).
OUTPUT_LOGITS = (0, 1, 3, 4)
# Energy change that gives M = tanh(1). One step of eating takes EAT_RATE (20%) of the cell, about +6 from a
# cell of 32; one step costs LIFE_COST (0.25) + age / 256 plus up to 1 for moving.
M_SCALE = 8.0
BASELINE_RATE = 0.05  # running-average rate of the energy change
W_MAX = 4.0
ENERGY_SCALE = 5.0  # log energy / this, about 0.7 at the start energy of 32
# AgentState.to_obs: log energy, log age, x, y, then last_action (Action.to_repr), whose index 5 is reproduce.
REPRODUCED = 4 + 5
REPRODUCE_SIGNAL = 1.0  # M(t) after a birth: the largest value the energy signal can reach
INIT_WEIGHT_STD = 0.1  # spread of the starting weights in fresh genomes
RETAIN_MAX = 0.95  # largest share of a hidden neuron's last output that it keeps (time constant about 20 steps)
OJA_START = 0.1  # the Oja strength F of fresh genomes; older genomes get 0 (off)


def n_inputs(config: dict) -> int:
    """Number of brain inputs: the food in the square view, the log energy, and a bias."""
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    return side * side + 2


def _layer_genome(rng, n_out: int, noise: bool = True) -> dict:
    """Per-layer rule parameters in unconstrained form (JaxLife's mutation adds Gaussian noise to each)."""
    g = {
        "abcde": 0.3 * jax.random.normal(rng, (5, n_out)),  # A, B, C, D, E per post-synaptic neuron
        "log_eta": jnp.log(0.1),
        "logit_trace": jnp.asarray(2.0),  # sigmoid -> 0.88: credit reaches back about 8 steps
        "log_decay": jnp.log(1e-3),
        "oja": jnp.full((n_out,), OJA_START),  # F = max(oja, 0) for each post-synaptic neuron
    }
    if noise:
        g["log_noise"] = jnp.log(0.3)
    return g


def _rule(g: dict):
    eta = jnp.exp(g["log_eta"])
    trace = jax.nn.sigmoid(g["logit_trace"])
    decay = jnp.clip(jnp.exp(g["log_decay"]), 0.0, 1.0)
    noise = jnp.exp(g["log_noise"]) if "log_noise" in g else None
    return g["abcde"], eta, trace, decay, noise


def _oja_shrink(g: dict, eta, post) -> jnp.ndarray:
    """The factor (n_out, 1) that the Oja term multiplies a layer's weights by: 1 - eta F post^2, in [0, 1]."""
    if "oja" not in g:
        return jnp.ones((post.shape[0], 1))
    f = jnp.maximum(g["oja"], 0.0)
    return jnp.clip(1.0 - eta * f * post**2, 0.0, 1.0)[:, None]


def memory_off(hidden: int) -> dict:
    """Memory genes that do nothing: a recurrent rule with A..E all zero (wr stays 0) and retain 0 (no leak)."""
    lr = _layer_genome(jax.random.PRNGKey(0), hidden, noise=False)
    lr = {**lr, "abcde": jnp.zeros((5, hidden)), "oja": jnp.zeros((hidden,))}
    return {"lr": lr, "retain": jnp.zeros((hidden,))}


def learning_off(params: dict) -> dict:
    """The genome (or a batch of them) with all learning off: every rate and weight decay 0, so each weight keeps
    its starting value for the whole life. The exploration noise and the leak stay. A genome that does as well
    like this as with learning on is a static solver: its inherited weights do the task.
    """
    off = dict(params)
    for layer in ("l1", "l2", "lr"):
        if layer in off:
            g = off[layer]
            off[layer] = {**g, "log_eta": jnp.full_like(g["log_eta"], -jnp.inf),
                          "log_decay": jnp.full_like(g["log_decay"], -jnp.inf)}  # fmt: skip
    return off


def upgrade_genome(params: dict, n_in: int | None = None, n_out: int | None = None) -> dict:
    """A Hebbian genome (or a batch of them, leading axes allowed) with the genes of newer brains added if missing.

    Memory genes get memory_off() values, starting weights get zeros (the old start from zero), and the Oja term
    gets oja = 0 (off), so an old genome acts as before. n_in and n_out are needed only for genomes without
    starting weights; by default they come from the shape of the rule (n_out); a caller passes n_in
    (n_inputs(config)).
    """
    batch = jnp.shape(params["l1"]["log_eta"])
    hidden = params["l1"]["abcde"].shape[-1]
    out = dict(params)
    if "lr" not in out:
        off = jax.tree.map(lambda x: jnp.broadcast_to(x, (*batch, *jnp.shape(x))), memory_off(hidden))
        out.update(off)
    if "w1_0" not in out:
        if n_in is None:
            raise ValueError("a genome without starting weights needs n_in to add them")
        n_out = n_out if n_out is not None else params["l2"]["abcde"].shape[-1]
        out["w1_0"] = jnp.zeros((*batch, hidden, n_in))
        out["w2_0"] = jnp.zeros((*batch, n_out, hidden))
    for layer in ("l1", "l2", "lr"):
        if "oja" not in out[layer]:
            n = out[layer]["abcde"].shape[-1]
            out[layer] = {**out[layer], "oja": jnp.zeros((*batch, n))}
    return out


def upgrade_carry(carry: dict) -> dict:
    """A Hebbian carry (or a batch) with the memory state added if missing: zero wr, er, and h_prev."""
    if "wr" in carry:
        return carry
    batch = carry["w1"].shape[:-2]
    hidden = carry["w1"].shape[-2]
    zeros = jnp.zeros((*batch, hidden, hidden), carry["w1"].dtype)
    return {**carry, "wr": zeros, "er": zeros, "h": jnp.zeros((*batch, hidden), carry["w1"].dtype)}


def _eligibility(abcde, pre, post, noise):
    """A post pre + B pre + C post + D + E noise pre, shape (n_out, n_in)."""
    a, b, c, d, e = (x[:, None] for x in abcde)
    pre, post, noise = pre[None, :], post[:, None], noise[:, None]
    return a * post * pre + b * pre + c * post + d + e * noise * pre


class HebbianBrain:
    """Duck-typed like JaxLife's Flax brains: initialize_carry, init, apply."""

    def __init__(self, config: dict, hidden: int = 32):
        self.config = config
        self.hidden = hidden
        self.n_in = n_inputs(config)
        self.n_out = len(OUTPUT_LOGITS)
        self.food_max = float(config.get("FOOD_MAX_PER_CELL", 64.0))

    def initialize_carry(self, rng, input_shape):
        """A newborn's state: zero weights and traces, no energy seen yet, and its own random key."""
        h, n_in, n_out = self.hidden, self.n_in, self.n_out
        return {
            "w1": jnp.zeros((h, n_in)),
            "w2": jnp.zeros((n_out, h)),
            "e1": jnp.zeros((h, n_in)),
            "e2": jnp.zeros((n_out, h)),
            "wr": jnp.zeros((h, h)),
            "er": jnp.zeros((h, h)),
            "h": jnp.zeros((h,)),  # the hidden layer's last output
            "last_energy": jnp.zeros(()),
            "baseline": jnp.asarray(-self.config["LIFE_COST"], jnp.float32),  # every step costs at least this
            "started": jnp.zeros(()),
            "rng": rng,
        }

    def init(self, rng, carry, obs):
        k1, k2, kr, kk, kw1, kw2 = jax.random.split(rng, 6)
        return {
            # Starting weights: a small random instinct that evolution can shape.
            "w1_0": INIT_WEIGHT_STD * jax.random.normal(kw1, (self.hidden, self.n_in)),
            "w2_0": INIT_WEIGHT_STD * jax.random.normal(kw2, (self.n_out, self.hidden)),
            "l1": _layer_genome(k1, self.hidden),
            "l2": _layer_genome(k2, self.n_out),
            "lr": _layer_genome(kr, self.hidden, noise=False),
            # Fresh genomes get a spread of time constants, from no memory to about 10 steps.
            "retain": jax.random.uniform(kk, (self.hidden,), minval=0.0, maxval=0.9),
        }

    def birth_possible(self, energy) -> jnp.ndarray:
        """Whether a reproduce request with this energy gives a child (world/setup.py, reproduction_rules).

        Worlds without REPRODUCE_THRESHOLD (JaxLife's own rules, older snapshots) count every request.
        """
        threshold = self.config.get("REPRODUCE_THRESHOLD")
        return jnp.asarray(True) if threshold is None else energy >= threshold

    def inputs(self, obs) -> jnp.ndarray:
        """Each view cell gives one input: food (0 to 1), +/-food with FOOD_CUES, or -1 for water.

        Genome size stays fixed, and a genome from a world without cues or water acts as before.
        """
        food = food_grid(obs, self.config).reshape(-1) / self.food_max
        if self.config.get("FOOD_CUES"):
            food = food * cue_grid(obs, self.config).reshape(-1)
        if self.config.get("WATER_BODIES", 0) > 0:
            food = food - water_grid(obs, self.config).reshape(-1)
        return jnp.concatenate([food, obs.self[:1] / ENERGY_SCALE, jnp.ones((1,))])

    def apply(self, genome, carry, obs):
        abcde1, eta1, trace1, decay1, noise1 = _rule(genome["l1"])
        abcde2, eta2, trace2, decay2, noise2 = _rule(genome["l2"])
        abcder, etar, tracer, decayr, _ = _rule(genome["lr"])
        retain = jnp.clip(genome["retain"], 0.0, RETAIN_MAX)

        # 1. The global signal: what the previous action did to this agent's energy, or a birth. A birth costs
        #    the parent much energy; that drop is not a foraging loss, so the step after a birth gets
        #    REPRODUCE_SIGNAL and the baseline does not change.
        energy = jnp.exp(obs.self[0])
        d_energy = energy - carry["last_energy"]
        born = (obs.self[REPRODUCED] > 0.5) & self.birth_possible(carry["last_energy"])
        m = jnp.where(born, REPRODUCE_SIGNAL, jnp.tanh((d_energy - carry["baseline"]) / M_SCALE))
        m = m * carry["started"]
        keep = carry["started"] * (1.0 - born)
        baseline = carry["baseline"] + BASELINE_RATE * (d_energy - carry["baseline"]) * keep

        # 2. Learn from it with the traces of the earlier steps. On the first step of a life, the weights come
        #    from the genome (and the traces are still zero, so nothing is learned yet).
        w1_prev = jnp.where(carry["started"] > 0, carry["w1"], jnp.clip(genome["w1_0"], -W_MAX, W_MAX))
        w2_prev = jnp.where(carry["started"] > 0, carry["w2"], jnp.clip(genome["w2_0"], -W_MAX, W_MAX))
        w1 = jnp.clip((1.0 - decay1) * w1_prev + eta1 * m * carry["e1"], -W_MAX, W_MAX)
        w2 = jnp.clip((1.0 - decay2) * w2_prev + eta2 * m * carry["e2"], -W_MAX, W_MAX)
        wr = jnp.clip((1.0 - decayr) * carry["wr"] + etar * m * carry["er"], -W_MAX, W_MAX)

        # 3. Act, with exploration noise on every neuron. The hidden layer also sees its own last output, and
        #    keeps part of it (leaky neurons).
        rng, k1, k2 = jax.random.split(carry["rng"], 3)
        x = self.inputs(obs)
        h_prev = carry["h"]
        n1 = noise1 * jax.random.normal(k1, (self.hidden,))
        h = retain * h_prev + (1.0 - retain) * jnp.tanh(w1 @ x + wr @ h_prev + n1)
        n2 = noise2 * jax.random.normal(k2, (self.n_out,))
        y = jnp.tanh(w2 @ h + n2)

        # 4. The Oja term: each weight into an active neuron shrinks in proportion to its size.
        w1 = w1 * _oja_shrink(genome["l1"], eta1, h)
        w2 = w2 * _oja_shrink(genome["l2"], eta2, y)
        wr = wr * _oja_shrink(genome["lr"], etar, h)

        # 5. This step's activity enters the traces; the next step's M(t) judges it.
        e1 = trace1 * carry["e1"] + _eligibility(abcde1, x, h, n1)
        e2 = trace2 * carry["e2"] + _eligibility(abcde2, h, y, n2)
        er = tracer * carry["er"] + _eligibility(abcder, h_prev, h, n1)

        logits = jnp.zeros(action_logits_size(self.config)).at[jnp.array(OUTPUT_LOGITS)].set(y)
        new_carry = {
            "w1": w1,
            "w2": w2,
            "e1": e1,
            "e2": e2,
            "wr": wr,
            "er": er,
            "h": h,
            "last_energy": energy,
            "baseline": baseline,
            "started": jnp.ones(()),
            "rng": rng,
        }
        return logits_to_actions(logits, self.config), new_carry
