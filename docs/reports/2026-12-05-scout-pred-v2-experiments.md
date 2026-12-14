---
type: Reference
title: "Scout predator arena report (2026-12-05)"
description: "Report on the scout and predator arena experiments (v2), with held-out evaluation and causal controls."
status: deprecated
tags:
  - report
  - arena
  - ablation
---

# Scout predator arena report (2026-12-05)

> **Historical record.** This report describes the legacy 2D system that [ADR 0015](../adr/0015-retire-legacy-2d-jaxlife-stack.md) retired. Its code paths no longer exist.
> It stays because ADRs cite it as evidence. Do not act on it without checking the current code.

This report gives the results of 6 evolution runs on the 1-predator `scout-pred-v2` arena (ADR `0005`).
The runs test whether broad architecture changes or more inputs let referential signaling evolve.
No run adds hand-wired network pathways.

All runs use `GrowingBrain`, population `256`, `32` elites, `8` training seeds, `mut_std = 0.05`, crossover `0.5` (overlap `0.3`), size costs `0.0002 / 0.002`, and `--death-fitness-penalty 200`.
All scores are the mean food for each agent on the held-out seeds `0` to `31`, with the top `8` genomes of `genomes-best.npz`.
The ablations come from `experiments/ablate_social.py`.

---

## Summary

1. **No run evolved referential signaling.** For receivers (`role1`), the largest drop with shuffled messages is `+10.0` food (`dense`), which is noise for a score of about `700`.
2. **More social inputs gave a call-presence effect only.** In `wide`, zeroed messages cut receiver food by `30.4`, but shuffled messages did not (`-4.5`). Receivers react when a call is present, not to what the call says.
3. **Broad architecture changes made evolution faster, not more social.**
   - `dense` (`64` hidden neurons, `64` starting connections) reached `725.7` in `600` generations. The base run needed `1,000` generations for `718.9`.
   - A second `dense` seed was also ahead of the base run at generation `400` (`539.4` against `387.1` validation), but by less than seed `0` (`624.6`).
   - `hrm4` (`4` phasic and tonic hormones) reached `720.3` in `600` generations with only `27.6` synapses. With learning off, it fell to `43.8`, so its foraging depends on online plasticity.
4. **Group training is necessary for the peer role.** The solo control (`ctrl-s32`) always plays the slot `0` scout, so it never trains with `3` by `3` vision. In the group arena, its peers die near step `59` and eat `57.1` food.

---

## Run matrix

| # | Run directory | Change from base | Gens | Time | Held-out food (`learning_off`) | Synapses / hidden |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 1 | `es-grow-scout-pred2-s0-1000` | base (continued from gen `400`) | 1,000 | 52 m + 37 m | `718.9` (`551.2`) | `85.1` / `17.9` |
| 2 | `es-grow-scout-pred2-ctrl-s32` | solo control, `32` seeds | 1,000 | 87 m | `1,139.3` solo (`765.8`) | `99.9` / `20.5` |
| 3 | `es-grow-scout-pred2-wide-s0` | `scout-pred-v2-wide`: `3` view agents, `4` message channels | 1,000 | 100 m | `655.0` (`543.8`) | `91.3` / `29.6` |
| 4 | `es-grow-scout-pred2-dense-s0` | `--grow-hidden-max 64 --grow-init-conns 64` | 600\* | 93 m | `725.7` (`617.9`) | `116.3` / `13.8` |
| 5 | `es-grow-scout-pred2-hrm4-s0` | `--grow-hormones 4 --grow-hormones-phasic`, hormone cost `0.0002` | 600 | 53 m | `720.3` (`43.8`) | `27.6` / `1.3` |
| 6 | `es-grow-scout-pred2-dense-s1` | as run 4, seed `1` | 400 | 64 m | `527.1` (`425.0`) | `116.5` / `14.0` |

\*Run 4 stops at the generation `600` checkpoint, to make time for runs 5 and 6. Its score comes from `ablate_social.py`.

Validation food (top `8`) at the same generation:

| Gen | base | `wide` | `dense` | `hrm4` | `dense` seed 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | `75.5` | `117.3` | `273.6` | `222.6` | `178.6` |
| 200 | `205.0` | `237.7` | `506.6` | `418.1` | `351.1` |
| 300 | `343.9` | `376.6` | `592.8` | `577.9` | `528.9` |
| 400 | `387.1` | n/a | `624.6` | `641.7` | `539.4` |
| 600 | `597.6` | n/a | `705.8` | `829.7` | n/a |
| 1,000 | `692.1` | n/a | n/a | n/a | n/a |

---

## Social ablations

| Run | Scout `role0` food (alive) | Receiver `role1` food (alive) | `role1` `msg_zero` / `msg_shuffled` drop | `I(msg; pred)` | `msg_std` | Social-input edges | Same genome solo |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| base | `932.1` (`320.6`) | `647.9` (`266.9`) | `+6.2` / `+2.1` | `0.066` | `0.483` | `3.75` | `829.7` |
| `wide` | `847.1` | `591.0` (`239.0`) | `+30.4` / `-4.5` | `0.068` | `0.406` | `7.88` | `698.9` |
| `dense` | `812.5` (`277.7`) | `696.8` (`262.0`) | `-14.7` / `+10.0` | `0.024` | `0.542` | `9.00` | `811.2` |
| `hrm4` | `783.0` (`229.6`) | `699.3` (`252.4`) | `0.0` / `+0.1` | `0.033` | `0.589` | `0.00` | `724.7` |
| `dense` seed 1 | `606.5` (`281.8`) | `500.7` (`262.1`) | `-22.1` / `+3.5` | `0.077` | `0.811` | `9.63` | `444.0` |
| `ctrl-s32` in the group | `810.0` (`238.8`) | `57.1` (`59.3`) | `-75.3` / `+4.5` | `0.120` | `0.460` | `5.75` | `1,188.7` |

- **Groups seldom beat solo agents.** `4` of the `5` group genomes eat less for each agent in the group than alone (base `718.9` against `829.7`). With `1` predator, the other agents compete for food more than they help against the predator. Only `dense` seed `1` eats more in the group (`527.1` against `444.0`), and its messages do not cause this gain.
- **Untrained social inputs are harmful.** The solo control never hears messages in training, but it has `5.75` social-input edges. In the group, zeroed messages raise its food by `107.6`.
- **Hormones removed the social pathway.** The `hrm4` genomes have `0` social-input edges and `1.25` hidden neurons. They still send loud messages (`msg_std = 0.589`, `14.3` edges to message outputs), but no agent reads them.

---

## Interpretation

More inputs and more starting structure make the search faster, but the reward does not depend on communication.
Message content is not selected because:

- With `1` predator, the scout and the peers are rarely in danger at the same time (`2` of `13` deaths were near the predator in the earlier replays).
- Group food for each agent is lower than solo food, so the arena rewards spreading out more than listening.

The next experiments should change the world so that a call is worth more, and keep the brain generic:

- A food or danger source that only the scout can see and that is worth more when the group goes there.
- A predator that is fatal to peers but that peers cannot see until it is next to them.
- `dense` and `hrm4` together, because both gave faster early search by different routes.
