"""A second `GrowingBrain` step in plain NumPy loops, written from the learning rules, for tests to compare against."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.config import hash_uniform

FAR_RAYS = [((col - 4) / 4, row - 1) for row in range(3) for col in range(9)]
NEAR_CELLS = [(x - 1, y - 1, z - 1) for x in range(3) for y in range(3) for z in range(3)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _input_groups(config):
    """Label raw observations and feedback before a projection mixes them."""
    channels = config.retina_out_channels if config.retina else config.spatial_channels
    if config.salience_far_heads or config.salience_near_heads:
        head = 4 + channels
        visual = [0] * (head * config.salience_far_heads) + [1] * (head * config.salience_near_heads) + [2] * channels
    else:
        visual = [int(cell < 27) for cell in range(config.spatial_cells) for _ in range(channels)]
    camera = [0] * 96 if config.camera else []
    grid = [0] * 256 if config.camera_grid else []
    return np.array(grid + visual + [3] * config.scalar_inputs + [4] * (config.hidden_max + config.n_outputs) + camera)


class ReferenceBrain:
    """One life of one genome. `syn` maps each active `(dst, src)` pair to its weight, trace and age.

    Level brains hold whole levels in `syn` and multiply by the unit size of the target neuron. Lifetime growth
    follows the full-matrix form, or the list form when `slots` is set and `pool` holds this step's candidates.
    Predictive coding is left out.
    """

    def __init__(self, config, genome, slots=0):
        self.c = config
        self.g = g = {k: np.asarray(v, np.float64) for k, v in genome.items()}
        self.m = config.hidden_max + config.n_outputs
        self.n_nodes = g["w0"].shape[1]
        self.raw_groups = self.group = _input_groups(config)
        self.depth = int(g.get("layer_count", config.residual_layers))
        self.node = g["node_mask"] > 0.5
        self.node[config.hidden_max :] = True
        source = np.ones(self.n_nodes, bool)
        if "input_w" not in g:
            source[-self.m :] = self.node
            if "ret_mask" in g:
                source[: config.spatial_cells * config.retina_out_channels] = np.tile(
                    g["ret_mask"] > 0.5, config.spatial_cells
                )
        self.valid = [(i, j) for i in range(self.m) for j in range(self.n_nodes) if self.node[i] and source[j]]
        k = config.synapse_levels
        self.unit = np.clip(np.exp(g["log_unit"]), 1e-3, 4.0 / k) if k else np.ones(self.m)
        self.born = {}
        for i, j in self.valid:
            if g["conn_mask"][i, j] > 0.5:
                w = g["w0"][i, j]
                self.born[i, j] = (
                    np.sign(w) * np.clip(np.round(abs(w) / self.unit[i]), 1, k) if k else np.clip(w, -4, 4)
                )
        self.syn = {ij: [w, 0.0, 0] for ij, w in self.born.items()}
        self.score = dict.fromkeys(self.valid, 0.0)
        self.state = np.zeros(self.m)
        self.pre = np.zeros(self.n_nodes)
        self.hormones = np.zeros(config.hormones)
        if config.retina:
            self.ret_w = np.clip(g["ret_w0"], -4, 4) * g.get("ret_mask", 1.0)
            self.ret_e = np.zeros_like(self.ret_w)
        if config.salience_far_heads:
            self.query = np.clip(g["sal_q_far0"], -4, 4)
            self.query_e = np.zeros_like(self.query)
        self.key = randomness.key(0)
        self.started = False
        self.slots = slots
        self.pool = []  # `[source, target, score]` of each candidate, taken from the carry before the step
        self.replaced = set()

    def _signals(self, m):
        """Learning signal, gain and bias of each neuron, then the learning rate and noise that hormones set."""
        g, eta, noise = self.g, np.exp(self.g["log_eta"]), np.exp(self.g["log_noise"])
        if not self.c.hormones:
            return np.full(self.m, m), np.ones(self.m), np.zeros(self.m), eta, noise
        surge = np.zeros_like(self.hormones)
        if self.started:
            keep = np.minimum(_sigmoid(g["hormone_logit_decay"]), 0.99)
            release = np.tanh(g["hormone_emit"] @ self.state + g["hormone_m_emit"] * m)
            surge = release - self.hormones
            self.hormones = keep * self.hormones + (1 - keep) * release
        h = self.hormones
        signal, bias = m + h @ g["hormone_rec_plast"], h @ g["hormone_rec_bias"]
        if self.c.hormones_phasic:
            signal = signal + surge @ g["hormone_rec_phasic_plast"]
            bias = bias + surge @ g["hormone_rec_phasic_bias"]
        signal = np.clip(signal, -2, 2) * self.started
        gain = np.clip(1 + h @ g["hormone_rec_gain"], 0.1, 3.0)
        eta = eta * np.exp(np.clip(h @ g["hormone_rec_eta"], -2, 2))
        return signal, gain, bias, eta, noise * np.exp(np.clip(h @ g["hormone_rec_noise"], -2, 2))

    def _see(self, obs, m):
        """Move the retina weights by the last trace, encode the scene, then update the trace from the front cell."""
        if not self.c.retina:
            return np.concatenate([np.asarray(obs.spatial, np.float64).ravel(), obs.scalar])
        g, mask = self.g, self.g.get("ret_mask", 1.0)
        home = np.clip(g["ret_w0"], -4, 4) if self.c.inherit_decay else 0.0
        decay = np.clip(np.exp(g["ret_log_decay"]), 0, 1)
        moved = self.ret_w + decay * (home - self.ret_w) + np.exp(g["ret_log_eta"]) * m * self.ret_e
        self.ret_w = np.clip(moved, -4, 4) * mask
        aim = np.asarray(obs.aim_features, np.float64)
        seen = np.tanh(aim @ self.ret_w) * mask
        fresh = g["ret_a"] * np.outer(aim, seen) + g["ret_b"] * aim[:, None]
        self.ret_e = (_sigmoid(g["ret_logit_trace"]) * self.ret_e + fresh) * mask
        return np.concatenate([np.tanh(np.asarray(obs.spatial, np.float64) @ self.ret_w).ravel(), obs.scalar])

    def _attend(self, enc, visible, where, query, bias, log_temp):
        """What each head sees: the average place and features of the visible cells, weighted by softmax with a null."""
        out = []
        for head in range(query.shape[1]):
            score = np.clip(np.exp(log_temp[head]), 0.2, 12) * (enc @ query[:, head] + bias[head])
            weight = np.where(visible, np.exp(np.where(visible, score, 0)), 0)
            weight /= weight.sum() + 1
            out += [*(weight @ where), weight.sum(), *(weight @ enc)]
        return out

    def _look(self, obs, m):
        """The salience form of `_see`: cells are coded with their contrast to the visible mean, then attended."""
        g, scene = self.g, np.asarray(obs.spatial, np.float64)
        eta, decay = np.minimum(np.exp(g["ret_log_eta"]), 0.5), np.clip(np.exp(g["ret_log_decay"]), 0, 1)
        keep, a, b = _sigmoid(g["ret_logit_trace"]), g["ret_a"], g["ret_b"]
        home = np.clip(g["ret_w0"], -4, 4)
        self.ret_w = np.clip(self.ret_w + decay * (home - self.ret_w) + eta * m * self.ret_e, -4, 4)

        def encode(cells, mean):
            return np.tanh(np.concatenate([cells, cells[..., :5] - mean], axis=-1) @ self.ret_w + g["sal_ret_b0"])

        def average(cells, visible):
            return cells[visible, :5].mean(axis=0) if visible.any() else np.zeros(5)

        near, far, aim = scene[:27], scene[27:], np.asarray(obs.aim_features, np.float64)
        matter = np.abs(near[:, :5]).sum(axis=1) > 1e-6
        near_on = matter & ((near[:, 3] < 0.9) | (near[:, 5] > 0.25)) | (near[:, 9] > 0.5)
        near_on[13] = False  # the body itself
        near_mean = average(near, near_on)
        aim_enc = encode(aim, near_mean)
        aim_all = np.concatenate([aim, aim[:5] - near_mean])
        self.ret_e = keep * self.ret_e + a * np.outer(aim_all, aim_enc) + b * aim_all[:, None]
        rays = self.c.salience_far_rays
        far_on = far[:, 7] > 0 if rays else np.ones(27, bool)
        far_enc = encode(far, average(far, far_on)) * far_on[:, None]
        seen = []
        if self.c.salience_far_heads:
            home = np.clip(g["sal_q_far0"], -4, 4)
            self.query = np.clip(self.query + decay * (home - self.query) + eta * m * self.query_e, -4, 4)
            liked = np.tanh(aim_enc @ self.query + g["sal_b_far"])
            self.query_e = keep * self.query_e + a * np.outer(aim_enc, liked) + b * aim_enc[:, None]
            where = np.column_stack([FAR_RAYS, far[:, 7]]) if rays else np.asarray(NEAR_CELLS)
            seen += self._attend(far_enc, far_on, where, self.query, g["sal_b_far"], g["sal_log_temp_far"])
        if self.c.salience_near_heads:
            near_enc = encode(near, near_mean) * near_on[:, None]
            genes = g["sal_q_near0"], g["sal_b_near"], g["sal_log_temp_near"]
            seen += self._attend(near_enc, near_on, np.asarray(NEAR_CELLS), *genes)
        return np.concatenate([seen, aim_enc, obs.scalar])

    def _project(self, inputs):
        """Each feature inherits the rule of its strongest contributor through the active layers."""
        weights = self.g["input_w"]
        features = np.tanh(weights @ inputs + self.g["input_bias"])
        groups = self.raw_groups[np.argmax(abs(weights * inputs), axis=1)]
        for layer in range(self.depth):
            gate = self.g["layer_gate"][layer]
            matrix = self.g["layer_w"][layer]
            update = np.tanh(matrix @ features)
            next_groups = groups.copy()
            for j, row in enumerate(matrix):
                if abs(gate * update[j]) > abs((1 - gate) * features[j]):
                    next_groups[j] = groups[np.argmax(abs(row * features))]
            features = features + gate * (update - features)
            groups = next_groups
        self.group = groups
        return features

    def _drive(self):
        drive = np.zeros(self.m)
        for (i, j), s in self.syn.items():
            drive[i] += s[0] * self.unit[i] * self.pre[j]
        if "input_w" not in self.g:
            for layer in range(self.depth):
                residual = np.tanh(self.g["layer_w"][layer] @ drive)
                drive += self.g["layer_gate"][layer] * residual * self.node
        return drive

    def _grow(self, signal, eta):
        """Add and return the missing pairs whose running mean of post * pre * signal passes the threshold."""
        new = set()
        keep, limit = _sigmoid(self.g["logit_grow_decay"]), np.exp(self.g["log_theta_grow"])
        for i, j in self.valid:
            if (i, j) in self.syn:
                continue
            self.score[i, j] = keep * self.score[i, j] + (1 - keep) * self.state[i] * self.pre[j] * signal[i]
            if self.started and eta > 0 and abs(self.score[i, j]) > limit:
                self.syn[i, j] = [0.0, 0.0, 0]
                self.score[i, j] = 0.0
                new.add((i, j))
        return new

    def _grow_from_pool(self, signal, eta, turn):
        """The same rule for the candidates only. A full list grows nothing, and used or dull candidates retire."""
        new, tried, self.replaced = set(), set(), set()
        keep, limit = _sigmoid(self.g["logit_grow_decay"]), np.exp(self.g["log_theta_grow"])
        active = set(self.syn)
        for k, (j, i, score) in enumerate(self.pool):
            if not self.started or (i, j) not in self.valid or (i, j) in active | tried:
                self.replaced.add(k)
                continue
            tried.add((i, j))
            score = keep * score + (1 - keep) * self.state[i] * self.pre[j] * signal[i]
            self.pool[k][2] = score
            if eta > 0 and abs(score) > limit and len(self.syn) < self.slots:
                self.syn[i, j] = [0.0, 0.0, 0]
                new.add((i, j))
                self.replaced.add(k)
            elif k == turn % len(self.pool) and abs(score) <= 0.5 * limit:
                self.replaced.add(k)
        return new

    def _prune(self, new, eta):
        limit, wait = np.exp(self.g["log_prune_thresh"]), max(np.exp(self.g["log_prune_steps"]), 1.0)
        for ij, s in list(self.syn.items()):
            s[2] = s[2] + 1 if abs(s[0]) * self.unit[ij[0]] < limit and ij not in new else 0
            if self.started and eta > 0 and s[2] >= wait:
                del self.syn[ij]

    def _draw(self, bits, i, j, salt):
        return float(hash_uniform(bits, torch.tensor(i * self.n_nodes + j), salt))

    def _learn(self, signal, eta, bits):
        """Decay each weight toward zero or its inherited value, then add signal * trace."""
        k, decay = self.c.synapse_levels, np.clip(np.exp(self.g["log_decay"]), 0, 1)
        for (i, j), s in self.syn.items():
            home = self.born[i, j] if self.c.inherit_decay else 0.0
            change = decay * (home - s[0]) + eta * signal[i] * s[1] / self.unit[i]
            if k:
                change = np.floor(change + self._draw(bits, i, j, 1))
            s[0] = np.clip(s[0] + change, -(k or 4), k or 4)

    def _shrink(self, eta, bits):
        """Oja: shrink the weights into a neuron by its squared activity."""
        for (i, j), s in self.syn.items():
            part = np.clip(eta * max(self.g["oja"][i], 0.0) * self.state[i] ** 2, 0, 1)
            change = -s[0] * part
            s[0] += np.floor(change + self._draw(bits, i, j, 2)) if self.c.synapse_levels else change

    def _trace(self, before, noise):
        keep = _sigmoid(self.g["logit_trace"])
        for (i, j), s in self.syn.items():
            a, b, c, d, e = self.g["abcde"][:, i]
            if self.c.input_rules:
                a, b, c, d, e = self.g["abcde"][:, i] + self.g["rule_offset"][self.group[j], :, i]
            pre, post = self.pre[j], self.state[i]
            fresh = a * post * pre + b * pre + c * post + d + e * noise[i] * pre
            if self.c.stdp and self.started:
                fresh += self.g["stdp_f"][i] * (post - before[i]) * pre
            s[1] = keep * s[1] + fresh

    def step(self, obs, turn=0):
        """Advance one step and return the logits. `turn` is the step count that picks the candidate to review."""
        m = (1.0 if obs.born else np.tanh(float(obs.reward_delta) / 8)) * self.started
        if self.c.synapse_levels:
            self.key, k_noise, k_jump = randomness.split(self.key, 3)
            bits = randomness.bits(k_jump, (2,))
        else:
            (self.key, k_noise), bits = randomness.split(self.key), None
        signal, gain, bias, eta, noise_std = self._signals(m)
        new = set()
        if self.c.lifetime_rigl:
            new = self._grow_from_pool(signal, eta, turn) if self.slots else self._grow(signal, eta)
        self._learn(signal, eta, bits)
        before = self.state
        see = self._look if self.c.salience_far_heads or self.c.salience_near_heads else self._see
        inputs = np.concatenate([see(obs, m), before])
        if self.c.camera_grid:
            grid = obs.camera_grid if obs.camera is not None and obs.camera_grid is not None else np.zeros(256)
            inputs = np.concatenate([grid, inputs])
        if self.c.camera:
            inputs = np.concatenate([inputs, obs.camera if obs.camera is not None else np.zeros(96)])
        self.pre = self._project(inputs) if "input_w" in self.g else inputs
        noise = noise_std * np.asarray(randomness.normal(k_noise, (self.m,)), np.float64) * self.node
        drive = self._drive()
        keep = np.clip(self.g["retain"], 0, 0.95)
        keep[self.c.hidden_max :] = 0
        self.state = (keep * before + (1 - keep) * np.tanh(gain * drive + bias + noise)) * self.node
        self._shrink(eta, bits)
        self._trace(before, noise)
        if self.c.lifetime_rigl:
            self._prune(new, eta)
        self.started = True
        return self.state[self.c.hidden_max :]

    def carry(self):
        """The parts of the brain carry that every storage form can be compared on."""
        w, e, on = (np.zeros((self.m, self.n_nodes)) for _ in range(3))
        for (i, j), s in self.syn.items():
            w[i, j], e[i, j], on[i, j] = s[0], s[1], 1
        out = dict(w=w, e=e, on=on, state=self.state, last_pre=self.pre)
        if self.c.retina:
            out |= dict(ret_w=self.ret_w, ret_e=self.ret_e)
        if self.c.salience_far_heads:
            out |= dict(sal_q_far=self.query, sal_eq_far=self.query_e)
        return out | (dict(hormones=self.hormones) if self.c.hormones else {})
