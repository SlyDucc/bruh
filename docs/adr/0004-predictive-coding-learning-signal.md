---
type: ADR
title: "0004: predictive coding as a dense learning signal for Hebbian agents"
description: "Proposes a local prediction error that changes the Hebbian weights on every step, in addition to the sparse energy signal M(t)."
status: rejected
tags:
  - architecture
  - hebbian
  - predictive-coding
  - plasticity
  - memory
generated:
  by: human+agent
  at: "2026-12-01T00:00:00Z"
sources:
  - id: hebbian-random-networks
    title: "Najarro and Risi (2020), Meta-Learning through Hebbian Plasticity in Random Networks"
    resource: https://arxiv.org/abs/2007.02686
  - id: atlas-hebbian-pc
    title: "scime atlas open problems: Hebbian and predictive coding (AI-made summary of 14 papers, 2024 to 2026)"
    resource: https://atlas.scime.ai/problems/hebbian-and-predictive-coding
  - id: loop-alignment
    title: "Hirokane, Ueno, and Kitsukawa (2026), Loop alignment: self-organized weight transpose in predictive coding through independent Hebbian plasticity"
    resource: https://atlas.scime.ai/paper/92819/loop-alignment-self-organized-weight-transpose-in-predictive-coding-through
  - id: rao-ballard
    title: "Rao and Ballard (1999), Predictive coding in the visual cortex"
    resource: https://doi.org/10.1038/4580
  - id: whittington-bogacz
    title: "Whittington and Bogacz (2017), An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity"
    resource: https://doi.org/10.1162/NECO_a_00949
  - id: feedback-alignment
    title: "Lillicrap et al. (2016), Random synaptic feedback weights support error backpropagation for deep learning"
    resource: https://doi.org/10.1038/ncomms13276
stale_after: "2027-06-01"
---

# ADR 0004: predictive coding as a dense learning signal for Hebbian agents

- **Status:** Rejected as default (implemented behind `--grow-predictive` / `GROW_PREDICTIVE = False`; failed measurements 2 and 4)
- **Date:** 2026-12-01 (implemented and measured 2026-12-02)
- **Changes:** Adds an optional learning path to `GrowingBrain` (ADR `0003`). Off by default; does not replace `M(t)`.

## Context

The Hebbian brain (`brains/hebbian.py`) learns from one signal: `M(t)`, the change in the energy of the agent. `M(t)` is sparse and noisy:

- An agent gets a large `M(t)` only when it eats or has a child. Between these events, `M(t)` is near zero, and the weights do not change.
- In sparse food, an agent dies after about 50 steps (food-v1 arena), before it eats enough to learn. In dense food, an agent that walks at random lives, so `M(t)` does not separate good actions from bad actions.
- In all runs of 2026-12-01, the food-v1 skill stayed at about 0.03 for more than 2,000,000 steps. See ADR `0003`, "Sparser food and restarts from evolved agents".

Najarro and Risi (2020) evolved Hebbian rules. The rules helped when the task changed (a damaged leg: 68 to 452). On a task that did not change, they were worse than fixed weights (1,604 to 1,051). The stage 1 results agree: learning alone did not make a forager. ADR `0003` now adds inherited starting weights. The runs that test them are not complete.

Predictive coding gives a different signal. A network predicts its next input, and the prediction error changes the weights. Rao and Ballard (1999) proposed this for the visual cortex. Whittington and Bogacz (2017) showed that local Hebbian updates in a predictive coding network approximate backpropagation. Hirokane, Ueno, and Kitsukawa (2026) showed that feedback weights can align with the forward weights through independent Hebbian plasticity. So the network does not need to copy weights.

For this project, the important property is this: **a prediction error exists on every step**, also when the agent eats nothing. Each step can teach the agent how its view changes when it moves.

The scime atlas summary of 14 recent papers lists the limits of these methods:

- Most tests use small networks and small image datasets.
- Iterative inference costs extra compute and memory.
- The theory covers only linear networks.
- Local rules fall further behind backpropagation in deep networks.

The agent brain has one hidden layer of 32 neurons. It makes one step for each world step, so the first two limits are small here. The third and fourth limits mean that the results must come from experiments.

## Decision

Add an optional predictive coding part to the Hebbian brain. Evolution controls how much it learns, and it starts off for older genomes.

1. **Prediction.** After the agent acts, the hidden layer predicts the next input: `x_hat(t+1) = P [h(t), a(t)]`. `x` is the food view and the log energy. `a(t)` is the action of the agent (an efference copy), because the next view depends on the movement. `P` is a plastic matrix that starts at zero in each life.
2. **Prediction error.** On the next step: `err = x(t+1) - x_hat(t+1)`. The brain computes it with local values only.
3. **Learning the prediction.** `P <- P + eta_p err [h(t), a(t)]^T`. This is a delta rule: the error unit times the presynaptic activity.
4. **Learning the hidden layer from the error.** The error goes back to the hidden layer through feedback weights `Q`: `delta_h = Q err`. Then `w1 <- w1 + eta_f delta_h x(t)^T`, and `wr` gets the same kind of update. `Q` learns with its own Hebbian rule, as in loop alignment, so it moves toward the transpose of `P`. If that does not work, `Q` stays fixed and random, as in feedback alignment (Lillicrap et al., 2016).
5. **Two signals together.** The update from `M(t)` stays as it is. The prediction error adds an unsupervised update to `w1` and `wr` only. `w2` (the actions) still learns only from `M(t)`. So the hidden layer learns a model of the world, and `M(t)` learns which actions are good.
6. **Homeostasis.** Each hidden neuron scales its input weights slowly toward a target activity level. Wang and others (2026) found that a recurrent network that predicts its next observation needs homeostatic scaling. Without it, the network does not learn new rooms after the first room.
7. **Genome.** New values: `eta_p`, `eta_f`, a decay for `P` and `Q`, and a gate for each part. Older genomes get gates of zero, so they act as before. Fresh genomes get small random values. This is the same method as the memory and the starting weights in ADR `0003`.
8. **Value prediction (a later step).** One more output predicts the next energy change. Its error is a temporal-difference error, `r + gamma V(t+1) - V(t)`. It can replace the running-average baseline in `M(t)`. ADR `0003` names this "learned value" in its memory options. It comes after steps 1 to 7 work.

## Measurements

The change is good only if these results come true. Use the same seeds as a run without predictive coding, and at least 2 seeds for each setting.

- The prediction error falls during a life. This shows that the agent learns a world model.
- The food-v1 skill is higher than in the runs with starting weights only.
- In sparse food (decay 1%), agents live longer than 50 steps in the arena.
- A knockout test: the same genomes with `eta_p = eta_f = 0` eat less food.

## Alternatives considered

- **Only `M(t)`, with starting weights (ADR `0003`).** This is the current plan, and it is the baseline for this ADR. It is not rejected. This ADR waits for its results.
- **Only the learned value (step 7).** A value gives a signal before a reward, but it predicts one number, not the full view. It learns slower than a prediction of the full input. Keep it as the later step.
- **A world model trained with backpropagation.** It learns well, but it is not local. The project uses local rules only (ADR `0003`). Rejected.
- **Contrastive predictive coding (CPC).** It needs negative samples and batches. An agent has one stream of experience. Rejected.
- **Prediction error as curiosity.** The agent gets a reward for a large prediction error, so it explores. This can make agents look for noise instead of food. Keep it as a later option, not part of this decision.

## Consequences

### Positive

- The weights get a learning signal on every step, not only when the agent eats.
- The hidden layer can learn how the view moves when the agent moves. Food patches and seasons (ADR `0003` curriculum stages 1 and 2) need this kind of model.
- The update is local: an error times an activity. It agrees with the project rule that all learning is local.
- Older genomes and snapshots act as before, because the gates start at zero.

### Negative and risks

- **More state for each agent.** `P` has 83 by 36 values (32 hidden neurons and 4 actions in, 83 inputs out), and `Q` has 32 by 83 values. That is about 5,700 more values for each agent in the carry, and more compute for each step.
- **The world model can overwrite the instinct.** Large `eta_f` can move `w1` away from the inherited starting weights. Evolution must find a good balance.
- **Theory covers only linear networks.** The brain uses `tanh`, so there is no guarantee that the hidden layer learns a useful model.
- **Results can change with the seed.** Other studies found that evolved plasticity rules differ between seeds. Each comparison needs several seeds.
- **A static solver can hide the effect.** Evolution can find inherited weights that forage with no learning (Larsen and others, 2026). Compare each result with the same genomes and all learning off.
- **Two changes at the same time hide the cause.** Do not start this work until the runs with starting weights are complete and recorded.

## Implementation and experimental results (2026-12-02)

Implemented steps 1 to 7 cleanly inside `GrowingBrain` (`brains/growing.py`, leaving `brains/hebbian.py` unchanged) behind `GROW_PREDICTIVE = False` (`--grow-predictive` in `evolutionary_neural_networks.es`):

- **Carry state:** plastic prediction matrix `pc_P` `(N_in, M)` starting at zero, feedback matrix `pc_Q` `(H_max, N_in)` starting at `N(0, 1 / sqrt(N_in))`, last prediction `pc_x_hat`, step MSE `pc_err_mse`, and hidden activity EMA `pc_h_act`.
- **Genome scalars (6):** `pc_log_eta_p`, `pc_log_eta_f`, `pc_log_eta_q`, `pc_log_decay`, `pc_log_homeo`, and `pc_logit_target`. Causal knockouts `pc_off(params)` and `learning_off(params)` disable all PC learning rates, decay, and homeostasis.
- **Local updates on each step:** `err = clip(x - pc_x_hat, -2, 2)`. A delta rule updates `P` (`eta_p * outer(err, state_prev)`), and local loop alignment updates `Q` (`eta_q * outer(h_prev, err)`). Only hidden weights receive `dw_h = eta_f * outer(Q @ err, last_pre)`. Output rows still learn only from `M(t)`, and hidden weights scale slowly toward `sigmoid(pc_logit_target)`.
- **Verification:** `test_adr4_predictive_coding_loop_alignment_and_knockout` (`tests/python/test_growing.py`) checks default-off parity, error drop, and loop alignment. It also tests hidden-only updates, homeostasis, `pc_off` freeze, fast-against-slow parity, and the ES CLI.

### Paired 600-generation ES runs

All runs use `growing` (`H_max = 32`, `population = 256`, `elites = 32`, `mut_std = 0.05`, `GROW_COST_SYNAPSE = 0.0002`, `GROW_COST_NEURON = 0.002`, `--crossover-rate 0.5 --crossover-overlap 0.3`) paired against same-seed no-PC baselines. Evaluations use top-8 elites on held-out seeds `0..31` via `experiments/ablate_pc.py` and `experiments/test_plasticity_dropin.py`.

| Run (600 gens, seed) | `patch-v3` | Unseen `water-64-v2` | `food-v1` (steps) | `cue-rand-v1` | `flip-v1` | Conns / hid |
|---|---:|---:|---:|---:|---:|---:|
| `patch-v3` s0 no-PC (`es-grow-patch3-xover50`) | **1,135.2** | 740.5 | — | — | — | 56.6 / 18.9 |
| `patch-v3` s0 + PC (`es-grow-patch3-xover50-pc-s0`) | 1,127.2 | **772.6** | 54.7 (66.7) | — | — | 94.1 / 20.0 |
| `patch-v3` s1 no-PC (`es-grow-patch3-s1-xover50`) | **1,195.0** | 740.8 | — | — | — | 73.0 / 21.4 |
| `patch-v3` s1 + PC (`es-grow-patch3-xover50-pc-s1`) | 1,011.1 | **772.2** | 100.7 (95.6) | — | — | 67.4 / 16.1 |
| `mixed3` s0 no-PC (`es-grow-mixed3-xover50`) | **974.8** | **849.3** | **380.1** | **56.8** | **102.3** | 61.6 / 16.5 |
| `mixed3` s0 + PC (`es-grow-mixed3-xover50-pc-s0`) | 860.0 | 607.8 | 213.4 (159.9) | 38.1 | 83.4 | 45.5 / 14.9 |

On `mixed3`, final mean share fell from `3.27%` (no-PC) to `2.56%` (+PC, `-21.7%`). Only `water-v3` was higher (`742.7` against `656.6`), and turning `pc_off` raised `water-v3` further to `769.7`.

### Check against the four ADR 0004 measurements

1. **Within-life prediction error and loop alignment (PASS).** Strictly within full-episode survivors (`alive` at step 399), `pc_err_mse` fell by `41%` to `44%` from steps `1..50` to steps `200..400` in all three runs. Local loop alignment also drove `cos(Q, P_h^T)` from near zero at step 1 to `+0.63`..`+0.97` at step 399 with zero weight transport:
   - `patch-v3` s0 (200/256 survivors): `0.0442 -> 0.0247` (`-44.1%`), `cos(Q, P_h^T)`: `0.0015 -> +0.870`.
   - `patch-v3` s1 (192/256 survivors): `0.0396 -> 0.0231` (`-41.7%`), `cos(Q, P_h^T)`: `0.0106 -> +0.969`.
   - `mixed3` s0 on `patch-v3` (182/256 survivors): `0.0274 -> 0.0162` (`-41.0%`), `cos(Q, P_h^T)`: `-0.0020 -> +0.628` (`+0.774` on `food-v1`).
2. **Higher held-out score than matched no-PC baselines (FAIL).** Two-seed `patch-v3` mean dropped `-8.2%` (`1,069.2` against `1,165.1`). `mixed3` dropped `-21.7%` in mean share (`food-v1`: `213.4` against `380.1`, `-43.9%`; `cue-rand-v1`: `38.1` against `56.8`; `flip-v1`: `83.4` against `102.3`; unseen `water-64-v2`: `607.8` against `849.3`). Both `patch-v3` PC seeds gained `+4.3%` on unseen `water-64-v2` (`772.6` and `772.2` against `740.5` and `740.8`). However, seed 1 scored even higher with `pc_off` (`779.6`), pointing to evolutionary regularization instead of online world-model use.
3. **Sparse-food survival over 50 steps (FAIL as a PC effect).** Evolved agents lived `159.9` steps on `food-v1` in `mixed3` (`66.7` and `95.6` zero-shot from `patch-v3`). Yet `pc_off` increased `food-v1` survival and food in all three runs (`159.9 -> 164.5` steps / `+11.8` food on `mixed3`; `+0.6` and `+4.0` food on `patch-v3` s0 and s1).
4. **Causal knockout (`pc_off` eats less food) (FAIL).** Across all 12 checkpoint-arena evaluations, `pc_off` was near zero and inconsistent in sign (higher on 6 of 12, lower on 6 of 12):

| Checkpoint | Arena | `full` | `pc_off` (`delta`) | `hebb_off` | `learning_off` |
|---|---|---:|---:|---:|---:|
| `patch-v3` s0 + PC | `patch-v3` | 1,126.9 | 1,133.9 (`+7.0`) | 734.0 | 824.5 |
| `patch-v3` s0 + PC | `water-64-v2` | 772.6 | 745.3 (`-27.2`) | 499.3 | 566.1 |
| `patch-v3` s1 + PC | `patch-v3` | 1,011.1 | 1,005.4 (`-5.8`) | 703.4 | 708.4 |
| `patch-v3` s1 + PC | `water-64-v2` | 772.2 | 779.6 (`+7.4`) | 511.7 | 508.1 |
| `mixed3` s0 + PC | `food-v1` | 213.4 | 225.2 (`+11.8`) | 241.9 | 202.9 |
| `mixed3` s0 + PC | `patch-v3` | 860.0 | 843.0 (`-17.0`) | 503.2 | 617.0 |
| `mixed3` s0 + PC | `water-v3` | 742.7 | 769.7 (`+27.0`) | 536.2 | 544.6 |
| `mixed3` s0 + PC | `cue-rand-v1` | 38.1 | 33.8 (`-4.4`) | 50.8 | 50.2 |
| `mixed3` s0 + PC | `flip-v1` | 83.4 | 82.8 (`-0.7`) | 65.9 | 52.8 |
| `mixed3` s0 + PC | `water-64-v2` | 607.8 | 594.8 (`-13.0`) | 534.9 | 593.3 |

On the unseen mid-life reversal drop-in test (`experiments/test_plasticity_dropin.py`), `mixed3` s0 + PC also showed zero post-reversal adaptation (`reversal-cue-v1` post food `0.78` live against `0.98` `freeze_at_200`; `reversal-flip-v1` total food `69.5` live against `75.3` `pc_off`).

### Diagnosis and verdict

Two failure modes predicted in "Negative and risks" explain the gap between strong local error minimization and negative task performance:

- **Instinct erosion:** With `M(t)` Hebbian off (`hebb_off`), PC alone scored `-90.5` under static `learning_off` on `patch-v3` s0 (`734.0` against `824.5`). On `mixed3` `patch-v3`, `hebb_off` dropped `-113.8` under `learning_off` (`503.2` against `617.0`). Unsupervised hidden-weight drift overwrites inherited steering unless `M(t)` continuously counteracts it.
- **Sensory-to-task mismatch:** Background scrolling of the 9 by 9 grid dominates the 83 raw input channels in `P [h, a]`. Sparse task variables (poison colour, axis flip, or rare food) contribute a tiny fraction of the MSE. Meanwhile, PC adds `30%` to `56%` wall-clock compute (`15.0` to `23.3` min against `11.5` to `14.9` min) and extra evolutionary variance.

**Decision:** Keep `GROW_PREDICTIVE = False` by default and mark ADR `0004` rejected for default training. Keep the `--grow-predictive` flag and `ablate_pc.py` harness for future follow-ups. Step 8 scalar value prediction (TD error on energy change, not all 81 pixels) remains an open option.
