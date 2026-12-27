---
type: Explanation
title: "Agent loop and learning"
description: "Explains the sense, think, act, and effect loop, limited vision, growing brain plasticity, messaging, carry, and evolution across generations."
status: active
tags:
  - agents
  - brains
  - learning
  - evolution
generated:
  by: human+agent
  at: "2026-12-27T06:08:00Z"
stale_after: "2027-06-27"
---

# Agent loop and learning

This document follows one agent step from senses to effects.
It also separates learning within a life from evolution across generations.
Within-life learning changes weights and carries.
When lifetime growth is on, it also changes active synapses.
Evolution changes genomes.

The project aims to evolve agents that learn during their lives.
[ADR 0013](../adr/0013-matter-evolution-curriculum.md) describes plasticity and the learning control.
Stage 1 runs with plasticity and skips the control by default.

```text
sense_all -> BrainObs -> GrowingBrain -> logits -> commands -> Sim
    -> physics ticks -> burial and body effects -> reward_delta
    -> next step BrainObs
```

## The step in one pass

One step runs in `scenarios/world/step.py:step_world`.
Senses read cells and bodies first.
The world applies one brain per body with `torch.vmap`.
Dead bodies emit zero logits.

Dead carries stay frozen.
Actions resolve next, one body at a time in a drawn order.

Physics ticks then run on the acted cells.
Default steps run 4 physics ticks.
Burial resolution runs after physics.
Body effects run last.
The world computes `reward_delta` for the next step from the changes in body state.
The `born` flag reads false in this layer.

This layer creates no bodies.

## Senses: a small forward patch

Each body senses one 9 by 9 by 9 patch.
The patch center shifts two cells forward from the body.
Rotation turns world axes into a facing frame.
The body cell sits at patch index `(2, 4, 4)`.
`sense_all` in `sim_adapter/agents/senses.py` returns three arrays.

| Output | Shape | Holds |
| :--- | :--- | :--- |
| `spatial` | `(54, 10)` per body | 27 near cells and 27 pooled far cells |
| `scalar` | `(16,)` per body | Body state, facing, carry, and oxygen |
| `aim` | `(10,)` per body | The ten channels at the aim cell |

Near cells keep full patch detail.
Far cells pool each 3 by 3 by 3 block into one row.
Far pooling averages visible cells only.
Ten channels describe each cell in order.
Channels 1 to 3 hold catalog color scaled to 0 to 1.
Channel 4 holds state scaled by one third.

Channel 5 holds log density scaled by 0.1.
Channel 6 holds tanh-scaled temperature.
Channel 7 holds light.
Channel 8 holds tanh odor.
Channel 9 holds tanh sound.

Channel 10 marks live bodies except the sensing body.

Dead bodies read zero in every output.
Out-of-grid patch cells read zero values.

With `BodyConfig.vision_rays`, 27 forward rays replace the pooled far cells.
Each ray reports the first cell that it hits within `vision_range` cells.
The output shapes stay the same.

Vision stays limited.
Visual channels need a forward field of view.
Cells behind the eye plane read zero values.
Line of sight steps from the eye cell to each target.
Exact gate tables decide each sight line.

A cell counts as see-through only at transparency over 0.25.

The eye cell always counts as clear.
Odor and sound channels stay unmasked.
Temperature and presence stay at visible cells and touch cells.
Touch cells see the six face neighbors of the eye cell.

The scalar vector summarizes the body itself.
It holds energy and health fractions of their maxima.
Body temperature and grounded state follow.
Facing one-hot values follow.
Inventory fill fraction follows.
Six values describe the top filled inventory slot.

The oxygen fraction closes the vector.
Carried values read zero for an empty slot.

## Actions: thirteen logits

The adapter in `scenarios/world/brain_io.py` decodes 13 logits per body by default.
Vocal configs read one extra logit per extra channel.
Logit 0 turns the body.
Logits 1 and 2 move forward, back, side, or back-side.
The larger absolute value picks the move axis.

Move intent needs absolute value over 0.33.

Logit 3 climbs or jumps.
Logit 4 pitches aim up or down.
Logit 5 yaws aim left or right.
Logit 6 emits a signal.
Logits 7 to 12 choose one interact action.
Choices run none, eat, pick up, place, dig, and push.

Argmax picks the choice.
A tie goes to the first maximum. Equal scores for all six choices give `none`.

An earlier body in drawn order wins contested cells.
Two bodies cannot enter one cell.
Two bodies cannot take one cell payload.
Interact actions target one aim step from the body.
Eat accepts an edible target with hardness at most 15 or an edible held item when the target is empty.
Eat gains catalog energy and loses catalog toxicity.

Pickup needs carryable matter and one free slot.
Pickup stores material, temperature, age, burn, and moisture.
Place writes the top carried item into an empty target.
Dig needs hardness at most 60.
Push needs mass at most 30 and an empty destination.

Every living body pays a life cost each step.
Default life cost measures 0.25 energy.
Move costs 0.35 only on an actual cell change.

A turn costs 0.05, and each eat choice costs 0.1.

A full dig costs the `dig_energy` of the material, spread over its `dig_steps`.
Most materials cost 0.5, and wood costs 15.
Push costs 0.5 on success.
Pickup and place charge no action cost.
Signal costs 0.1 times absolute logit value.

`BodyConfig` in `sim_adapter/fields.py` sets the body costs.
The [material tables](../reference/matter-materials.md) give the cost per dig action.

## The growing brain in matter mode

`GrowingBrain` in `brains/growing/brain.py` runs in matter mode from `BrainObs`.
`matter_brain_config` in `brains/io.py` builds the config.

The default brain uses a shared 10 × 2 matrix to read each of 54 spatial cells.
These 108 visual values and 16 scalar readings give the brain 124 current inputs.
With the retina off, the brain reads all 540 spatial values and the 16 scalar readings.

Each row of the weight matrix `w` computes the drive for one hidden node or output.
Each column supplies either a current input or a node value from the previous step.
This lets a node read its own previous value.

| Part of the default matrix | Calculation | Size |
| :--- | :--- | ---: |
| Rows | 64 hidden slots + 13 outputs | 77 |
| Columns | 124 current inputs + 77 previous values | 201 |
| Possible connections | 77 × 201 | 15,477 |

The 13 outputs give six motion and aim values, one signal, and six scores for the interaction choice.
The eligibility trace has the same shape as `w`.
The initial population starts with 16 active input-to-output connections and no active hidden nodes per brain.
All outputs stay active. Mutation changes `node_mask` and `conn_mask` within the current capacity.
Hebbian learning can change the active recurrent weights and the shared retinal weights during a life.

### How the brain grows in depth

A new growing brain starts with two residual layers by default.
In lifetime runs, `experiments/evolve/stage2.py` uses `--auto-grow` to widen the matrices and add two more layers.
With 124 sensory inputs and 13 action outputs, the first two expansions give these shapes.

| Hidden slots | Recurrent matrix `w` | Residual layers | Matrix per layer | Total residual weights |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 77 × 201 | 2 | 77 × 77 | 11,858 |
| 96 | 109 × 233 | 4 | 109 × 109 | 47,524 |
| 144 | 157 × 281 | 6 | 157 × 157 | 147,894 |

At the first expansion, the 13 output rows and columns move from indices 64 through 76 to indices 96 through 108.
Both original layers keep the weights between those outputs and the original hidden slots.

The recurrent matrix reads the senses and the previous state.
Each residual layer reads only the current drive `h` for the hidden slots and outputs.
With matrix `W` and gate `g`, the layer adds `g * tanh(W @ h)` to `h`.
The brain masks inactive slots between layers so they cannot relay signals.
Hormone gain, bias, exploration noise, and the final `tanh` follow the last layer.

`BrainConfig.residual_layers` stores the layer count `L` under `GROW_RESIDUAL_LAYERS` in checkpoints.
Checkpoints without this field load with zero layers. For `L > 0`, the genome has two top-level arrays.
With `m` hidden slots and outputs combined, `layer_w` has shape `(L, m, m)` and `layer_gate` has shape `(L,)`.

Each new matrix starts as an identity and its gate starts at zero.
At fixed width, the zero gate preserves the parent's computation.
Moving the outputs during expansion can change which noise samples they receive.

Gaussian mutation changes the matrices and gates. Crossover takes each matrix and its gate from the same parent.
The layers stay fixed during a life and add no recurrent steps or Hebbian updates.
[Proposed ADR 0037](../adr/0037-grow-residual-layers.md) explains how expansion preserves earlier layers.

## Other brains for comparison

`make_brain` in `brains/registry.py` returns the brain that `BrainConfig.architecture` names.
The brains in `brains/sequence/` keep their inherited weights fixed in life.
They adapt with the activity that a GRU, an LSTM, or a transformer carries from step to step.
So they also read the learning signal and their last action as inputs.

The brain `gru_memory` adds one plastic vector in `brains/sequence/memory.py`.
It learns to predict the learning signal from the cell in front of the body.
The units read the prediction for the cell that is in front now.

The function `learning_off` in `brains/registry.py` picks the control for each brain.
For these brains, it clears the carried activity on each step and stops memory writes.

## Learning within one life

Each active connection learns with a three-factor rule.
An eligibility trace holds recent pre and post activity.
Decay shrinks weights toward zero.
With `inherit_decay` on, decay moves synapse and retina weights toward their inherited values instead.
An Oja term limits runaway growth.

```text
e_ij <- trace * e_ij + A_i post_i pre_j + B_i pre_j + C_i post_i + D_i + E_i noise_i pre_j
w_ij <- clip((1 - decay) * w_ij + eta * M(t) * e_ij, -W_MAX, W_MAX)
```

The genome holds `A` to `E` per neuron.
The genome also holds `eta`, `trace`, and `decay`.
With `inherit_decay` on, `(1 - decay) * w_ij` becomes `w_ij + decay * (w0_ij - w_ij)`.
The Oja term does not change, so an active neuron still pulls its weights toward zero.
`M(t)` is the global learning signal.
The world supplies net energy and health change as `reward_delta`.
The brain nets out expected step cost from its own action.
An ordinary walking step gives `M(t) = 0`.

Food gives a positive signal.
Poison and harm give a negative signal.
Walking alone never erodes steering weights.

Optional modules add learning mechanisms.
Flags turn each module on or off.
The table lists current matter defaults, not a list of mechanisms that the architecture requires or rejects.
When an optional module is off, the other learning mechanisms remain available.

| Module | Matter default | Effect |
| :--- | :--- | :--- |
| Retina plasticity | on | Four shared weights learn from `M(t)` |
| Hormones | 4 channels | Slow signals modulate gain, bias, and plasticity |
| Phasic hormones | on | Surprise reads release minus tonic level |
| Lifetime growth | off | RigL grows and prunes connections within a life |
| Predictive coding | off | Hidden neurons predict the next input |
| STDP | off | Trace adds a post-change times pre term |
| Input rules | off | Each kind of input has its own offsets to `A` through `E` |

By default, all connections into a neuron share its `A` through `E`.
With `GROW_INPUT_RULES` on, the genome also holds `rule_offset`, one set of five offsets per neuron and kind of input.
The five kinds are far sight, near sight, the aimed cell, body senses, and neurons.
The trace of a connection uses the shared value plus the offset for the kind of its source.
Only salience heads give the brain the aimed cell as an input, so its offsets have no effect without them.
Offsets start at zero, and mutation changes them.
The learning rate, trace, and decay stay shared.

Hormone channels stay unlabeled.
Neurons release hormones by evolved weights.
`M(t)` also releases hormones.
Receptors change gain, bias, plasticity, and noise.
Phasic receptors read the release surprise.
No channel names a food, poison, or danger signal.

Evolution discovers any meaning a channel gains.

[ADR 0006](../adr/0006-evolved-artificial-hormones.md) requires two controls for a run with hormones.
Compare a run with hormones against a run with `GROW_HORMONES=0` on the same seeds.
Also evaluate the same evolved genome with `hormones_off` from `brains.growing`.
This helper sets all hormone emission and receptor weights to zero.
It leaves the other learning mechanisms available.
The general `learning_off` control cannot isolate the effect of hormones.

When lifetime growth is on, RigL tracks a causal score per candidate synapse.
A score over the threshold turns a synapse on at weight zero.
A synapse that stays weak for enough steps becomes inactive.
[ADR 0003](../adr/0003-growing-hebbian-agents-and-environment.md) gives evolution control of the growth and pruning parameters.

`matter_brain_config` currently sets `lifetime_rigl` to `False`, while bare `BrainConfig` defaults to `True`.
With RigL off, weights can learn during life, but the active synapse structure stays fixed until the next generation.
This default prevents evolution from selecting lifetime growth in those runs.
An earlier 2D foraging experiment found little benefit from RigL, but it does not establish its value in the 3D world.
Use `GROW_LIFETIME_RIGL=True` in a matter config to test lifetime growth.

Predictive coding has a different status.
[ADR 0004](../adr/0004-predictive-coding-learning-signal.md) rejects it as a default because the measured 2D agents predicted inputs better but performed worse on tasks.
The code retains `GROW_PREDICTIVE` for experiments.
This result does not reject predictive learning in general or establish its value in the 3D world.

A larger brain costs an agent no energy.
`experiments/evolve/stage1.py` can subtract a cost for each active hidden neuron from the fitness score (`--neuron-cost`).
The default is zero.

## Messages and carried items

Signal uses logit 6.
A signal needs absolute logit over 0.2.
With no vocal channels, a signal adds sound at the body cell.
Sound amplitude reads absolute logit times the signal amplitude.

Stored signal vectors stay zero then.

Vocal configs store a signal vector per body.
Each channel past the first adds one logit.
Each channel past the first adds scalar inputs too.
Listeners read heard channels in scalar senses.
Hearing weights sources by distance.
Sources past twice hearing radius give no weight.

Heard values pass through `tanh`.
Direction reads an energy-weighted mean vector.
Passive sound cells play no part in vocal hearing.

Carry uses inventory slots on each body.
`BodyConfig.inventory_size` defaults to 1.
Stage configs hold more slots for building tasks.
Pickup fills the first free slot.
Place writes the top filled slot.

Scalars expose the top filled slot only.

Full inventory detail stays out of brain inputs.

## Evolution across generations

A genome holds brain structure and learning rule values.
Mutation adds Gaussian noise to continuous leaves.
Mutation also adds and deletes connections.
Mutation adds, splits, and deletes hidden neurons.
`mutate_growing` in `brains/mutate/mutation.py` applies these operations.
The optional limit in `brains/mutate/effect.py` shrinks the noise of a child that acts too differently from its parent.

Crossover moves each hidden neuron as one unit.

Hormone columns move with the neuron unit.
A Jaccard overlap gate checks structural compatibility.
Incompatible parents fall back to a copy of parent one.
Default overlap threshold measures 0.3.

Matter scripts use `scenarios/evolution/evolve.py:evolve_population`.
Matter evolution keeps elites unchanged.

Remaining slots become mutated children of random elites.
Callers pass structure-aware mutation for brain genomes.

Held-out seeds score final genomes.
Training seeds rotate across generations.

The matter curriculum has six stages.
Stage 1 tests forage in a seeded ecosystem.
Stage 2 tests forage under a mid-life change.
Stage 3 tests tool and terrain use.
Stage 4 tests building on a step-up ledge.
Stage 5 tests cooperation on heavy matter.

Stage 6 tests communication with signal muted control.
Each stage opens after physics gates pass.
[ADR 0013](../adr/0013-matter-evolution-curriculum.md) records pass bars per stage.

[ADR 0011](../adr/0011-intelligence-roadmap.md) records the five-axis profile.

Stage 1 runs a fixed-weight knockout control only when you ask for it.
The Stage 2 lifetime task has none, and the other stages always run one.

`learning_off` freezes plasticity and decay.
It also stops growth, pruning, retina, and predictive coding.
It zeroes STDP and all hormone emission and receptors.
It keeps starting weights, masks, and retention.
Exploration noise stays live in the knockout.

Plastic scores beat knockout scores only with real learning.
The gap measures causal value of learning within a life.

## Related decisions

- [ADR 0003: growing Hebbian agents](../adr/0003-growing-hebbian-agents-and-environment.md)
- [ADR 0004: predictive coding learning signal](../adr/0004-predictive-coding-learning-signal.md)
- [ADR 0006: evolved artificial hormones](../adr/0006-evolved-artificial-hormones.md)
- [ADR 0011: intelligence roadmap](../adr/0011-intelligence-roadmap.md)
- [ADR 0013: matter evolution curriculum](../adr/0013-matter-evolution-curriculum.md)
