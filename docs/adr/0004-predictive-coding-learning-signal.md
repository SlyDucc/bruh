---
type: ADR
title: "0004: predictive coding as a dense learning signal for Hebbian agents"
description: "Proposes a local prediction error that changes the Hebbian weights on every step, in addition to the sparse energy signal M(t)."
status: proposed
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

- **Status:** Proposed
- **Date:** 2026-12-01
- **Changes:** Adds a learning option to ADR `0003` ("Memory" and "Global signal `M(t)`"). It does not replace a decision in ADR `0003`.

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
