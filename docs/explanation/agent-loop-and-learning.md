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
  at: "2026-12-29T10:19:00Z"
stale_after: "2027-06-29"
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

## Local senses

Each body senses one 9 by 9 by 9 patch.
The patch center shifts two cells forward from the body.
Rotation turns world axes into a facing frame.
The body cell sits at patch index `(2, 4, 4)`.
`sense_all` in `sim_adapter/agents/senses.py` returns three arrays.

| Output | Shape | Holds |
| :--- | :--- | :--- |
| `spatial` | `(54, 10)` per body | 27 near cells and 27 pooled far cells |
| `scalar` | `(16,)` per body | Body state, facing, carry, and oxygen |
| `aim` | `(10,)` per body | The ten channels one cell ahead before the action |

Near cells keep full patch detail.
Each far reading covers three cells in depth and three in height.
For sight and touch, the left and right bands each cover four columns.
The center band covers only the column straight ahead.
This lets the brain distinguish a target one cell left from one cell right.

Each band averages the cells that the body can see or touch for that channel.
Odor and sound still use three equal bands of three columns each.

For color, each far band excludes air when the body sees another material.
An isolated fruit keeps its color.
A fruit and a rock in the same band both contribute to the average.
If the body sees only air, it sees the color of air.
A fully blocked band gives zero for color.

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

The visual channels in the patch use a forward field of view.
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

## Forward camera

The forward camera samples a 129 × 129 view of the world in front of the body.
The middle pixel looks straight ahead. Each axis spans 180 degrees.
Each ray stops at the first occupied cell, the first material that is not empty, or the edge of the world.
The local patch and the `vision_range` setting do not limit these rays.

The camera sees color, texture and distance. The brain receives no material names or food labels.

Eight filters in the genome score each hit.
Each filter has three color weights, one weight for inverse distance, and a bias.
Color values range from −1 to 1 and include the effect of moisture. A live body looks magenta.
Distance is the distance between cell centers.
The same filters apply to all pixels.

The camera splits the view into left, center, and right sectors of 43 columns each.
For each filter in each sector, it keeps the hit with the highest positive score.
Ties favor the pixel closest to the sector center, then the first pixel in row order.
A ray that misses contributes nothing. A distant object can win with one pixel.

Each winner contributes strength, strength times yaw, strength times pitch, and strength divided by distance.
Strength is the hyperbolic tangent of the score. Yaw and pitch use 90 degrees as one unit.
Positive yaw points right and positive pitch points up. A filter with no winner contributes four zeros.

The filters give the brain 3 × 8 × 4 = 96 values. The motor and value readouts keep these same inputs.

New projected brains also receive an 8 × 8 grid from the same rays. Each tile spans 17 × 17 rays.
Adjacent tiles share one boundary row or column. The camera stores four bytes per ray until it finishes the grid.
The grid has 256 values in row order, starting at the top left. Each tile supplies four values.

1. Mean change between adjacent columns.
2. Mean change between adjacent rows.
3. Brightness range across visible hits, with brightness equal to `(red + 2 × green + blue) / 4`.
4. Mean proximity of visible hits.

For each pair, the camera takes the largest absolute change in red, green, blue, or proximity.
If either ray misses, only the proximity change counts. The camera gives misses zero proximity.
A hit at distance `d` has proximity `(1 + round(254 / (1 + d))) / 255`.
An empty tile gives four zeros. The grid adds no material labels or extra rays.

The grid samples the same 16 × 16 patterns as the 3D viewer.
Each ray reads the pattern where it first enters a block.
For more distant blocks, the camera averages groups of 2 × 2, 4 × 4 or 8 × 8 pixels to limit false edges.
At 29 cells and beyond, the grid uses the material color with moisture.

Patterns change brightness in the grid.
The 96 filter values and the color queries still use the material color with moisture.
The pattern stays with the material when a task changes its color or energy value.
This gives agents a second way to distinguish materials in tasks that randomize colors.
Use `textures=False` with `camera_features` or `camera_query` to compare the grid with flat colors.

The optional `camera_query` call also compares two colors per body with the same visible hits.
For each color, divide its RGB channels by the largest channel. Three zeros turn off that cue.
The camera scales each hit the same way. A hit matches when each channel differs by less than 0.04.

Each sector reports the nearest match per cue, with the same pixel order for ties.
The four values are a match flag and the cell offsets forward, up and right from the body.
A miss gives four zeros. These results stay separate from the 96 filter values.

## The growing brain in matter mode

`GrowingBrain` in `brains/growing/brain.py` runs in matter mode from `BrainObs`.
`matter_brain_config` in `brains/io.py` builds the config.

The default brain uses a shared 10 × 2 matrix to read each of 54 spatial cells.
These 108 local visual values and 16 scalar readings give the brain 124 local inputs.
With the retina off, the brain reads all 540 spatial values and the 16 scalar readings.

The default growing brain has one hidden layer of 256 neurons.
The input projection reads 553 values in this order.

| Columns, starting at 0 | Values |
| :--- | :--- |
| 0 to 255 | [Forward camera grid](#forward-camera) |
| 256 to 363 | Local retina |
| 364 to 379 | Scalar readings |
| 380 to 443 | Previous memory values. Inactive slots contribute zero. |
| 444 to 456 | Previous action outputs |
| 457 to 552 | [Forward camera filter peaks](#forward-camera) |

The hidden layer transforms the 256 projected features before the readout.
Only the 77 memory and action values return to the projection on the next step.

| Matrix | Default shape | Role |
| :--- | :--- | :--- |
| Projection `input_w` | 256 × 553 | Computes `h = tanh(input_w @ inputs + input_bias)` |
| Bias `input_bias` | 256 | Sets one offset per feature. Each offset starts at zero. |
| Hidden layer `layer_w[0]` | 256 × 256 | Computes `h = tanh(layer_w[0] @ h)` with the initial gate open |
| Readout `w` | 77 × 256 | Maps the features to the drive for each memory slot and output |

Evolution changes the camera filters, the projection, its bias, and the hidden weights.
Crossover takes each filter and its weights in all three sectors from the same parent.
Genomes that predate the bias load with zero bias.
During a life, Hebbian learning changes active readout weights and retinal weights.
With [plastic layers](#plastic-layers), the agent can also change the filters and both dense matrices.

The retina keeps a reading of the cell ahead until Sim resolves the action.
If the agent eats, the material it consumed replaces this reading, even for food from inventory.
At the next decision, the retina adds the reading to its trace before it applies the reward.
The reading cannot change the action that produced it.

The eligibility trace has the same shape as `w`.
The default genome starts with 16 active connections from features to outputs and no active memory slots.
All outputs stay active. Mutation changes `node_mask` and `conn_mask` within the current capacity.

### How the brain grows in depth

Each hidden layer has a 256 × 256 matrix `W` and a scalar gate `g`.
It computes `h = (1 - g) * h + g * tanh(W @ h)`.
A fresh brain starts with random hidden weights and open gates (`g = 1`).
When evolution adds a layer, it starts with an identity matrix and a closed gate (`g = 0`).
This preserves the parent's features until mutation changes the gate.
Gaussian mutation can change the matrix and open the gate in the same child.

The first layer and all extra layers stay fixed during a life.
The brain still updates the state and learns once per step.
Crossover takes each shared matrix and its gate from the same parent.
The parent that supplies the depth also supplies any layers beyond the shared depth.

Evolution can try one extra layer when training fitness levels off near a peak after sustained gains.
For example, suppose each block of 64 generations has a constant score.
Block scores of `0, 1, 2, 3` still show progress, so training continues without a trial.
Scores of `0, 1, 1, 1` qualify for a trial. Scores of `0, 0, 0, 0` show no gain.

The trial compares siblings with the same ordinary mutations in the same slot among the same peers.
The deeper sibling needs a gain after cost on both extra batches of training worlds.
The result says which sibling did better on those worlds. Either sibling could improve with more training.
The winner then has to earn a place among the elites before it can pass the layer on.

A child with two or more layers can lose one. Memory expansion preserves depth.
The projection gains one column and the readout gains one row per new slot.
The default hidden layers stay 256 × 256 as memory grows.
[Proposed ADR 0038](../adr/0038-project-observations-and-state.md) explains the fixed feature width.

Checkpoints store the batch capacity in `GROW_HIDDEN_LAYERS` and each genome's depth in `layer_count`.
Both counts exclude the projection. A genome at depth 3 uses the projection and three square matrices.
Only the second and third hidden layers cost training fitness, even if the batch holds space for more.
[Proposed ADR 0037](../adr/0037-grow-residual-layers.md) explains how selection charges each genome.

Checkpoints keep their saved width. A 128-wide brain still uses 128 × 128 hidden layers.
A checkpoint without `GROW_CAMERA` keeps its original inputs.

Older projected checkpoints counted the projection in `GROW_RESIDUAL_LAYERS` and `layer_count`.
The loader subtracts one from each count and keeps all weights.
Older checkpoints without `GROW_PROJECTION_WIDTH` keep their direct recurrent matrix.
Their residual layers apply `h = h + g * tanh(W @ h)` to the readout drive.
An older genome without `layer_count` uses all its saved layers. Checkpoints that predate layers start at depth zero.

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
By default, the world supplies the change in energy plus a weighted change in health as `reward_delta`.
It adds back the expected cost of life and actions.
By default, `M(t) = tanh(reward_delta / 8)` after the first decision.
An ordinary walking step gives `M(t) = 0`. Decay and the Oja term still apply.

The Stage 2 ecosystem instead uses energy after each step minus energy before it.
Walking costs energy, so a step without a meal can give a negative signal.
The agent feels only the energy it can store when a meal fills its reserve.

Optional modules add learning mechanisms.
Flags turn each module on or off.
The table lists the matter defaults.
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
| TD value | off | Learn from the difference between predicted and observed returns |
| Plastic layers | off | Give earlier visual features and actions credit through local traces |

By default, all connections into a neuron share its `A` through `E`.
With `GROW_INPUT_RULES` on, the genome also holds `rule_offset`, one set of five offsets per neuron and kind of input.
The five kinds are far sight, near sight, the front cell, body senses, and neurons.
The trace of a connection uses the shared value plus the offset for the kind of its source.

Each projected feature takes the kind of input with the largest absolute weighted contribution on this step.
If a layer's transformed term outweighs the value it keeps, the strongest contributor to that term supplies the kind.
Only salience heads give the front cell a separate input. Its offsets have no effect without those heads.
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

The [layer cost](../how-to/run-matter-evolution-stages.md#control-brain-growth) affects selection only.
A larger brain costs an agent no energy.
`experiments/evolve/stage1.py` can subtract a cost for each active hidden neuron from the fitness score (`--neuron-cost`).
The default is zero.

### Delayed reward

With `--td-value`, one neuron predicts future reward from the current observation.
It reads spatial channels, scalar senses and optional camera features.
It divides the vector by its length when the length exceeds one, then adds a constant input of one.
The initial weights start at zero and can evolve.

The signal for the previous decision includes the actual action costs.
It keeps the passive cost of life out of the calculation.
For example, with no other changes and zero predictions, a missed bite gives `tanh(-0.1 / 8)`.
The food score and the physical energy costs stay the same.
In the Stage 2 ecosystem, `reward_delta` already includes all costs, so `action_cost` in this formula is zero.

```text
V(x) = tanh(w · x)
r = (reward_delta - action_cost) / 8
M(t) = tanh(r + 0.99 V(x_t) - V(x_previous))
w <- clip(w + eta_v M(t) e_previous / max(1, length(e_previous)), -4, 4)
e <- x_t + 0.99 × 0.96 e_previous
```

Both predictions use the same weights before the update. The starting value learning rate is 0.05.
The first observation starts a trace without changing weights.
Once a view predicts food, reaching that view can give a positive signal before a bite.
See [ADR 0011](../adr/0011-intelligence-roadmap.md) for the reason to predict future reward.

### Plastic layers

With `--plastic-layers`, a new brain starts with one connection from every feature to every action.
Each decision adds independent noise to the projection and each open hidden layer before `tanh`.
For each connection, the brain records the noise at the receiving neuron times the sending value.
It divides this term by the sum of squared inputs, with a minimum divisor of one.

Each trace keeps a fraction of its previous value and adds the current term.
The starting fraction is 0.95. The initial readout rule uses only the noise term `E`.
Evolution can change all five coefficients.
The signal scales the previous trace before the agent records the current decision.

The camera also tries small changes to its filter weights and keeps a trace of those changes.
The camera takes the current view before the brain processes feedback, so filter updates affect the next frame.
Closed hidden layers pass their inputs through without adding noise.
All weight changes and traces start fresh in each life. The genome keeps its inherited weights.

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
With plastic layers, the noise on each projection, hidden and readout weight scales with the matrix width.
The standard deviation is `mut_std` divided by the square root of the number of input columns.
The value neuron uses the same scaling for its weights.

Mutation also adds and deletes connections.
Mutation adds and deletes memory neurons.
`mutate_growing` in `brains/mutate/mutation.py` applies these operations.
The optional limit in `brains/mutate/effect.py` shrinks the noise of a child that acts too differently from its parent.

Crossover moves each memory neuron with its readout row, feedback column, and hormone weights.
A Jaccard overlap gate checks structural compatibility.
Incompatible parents fall back to a copy of parent one.
Default overlap threshold measures 0.3.

Matter scripts use `scenarios/evolution/evolve.py:evolve_population`.
Elites skip mutation and keep their depth when memory expands.

Remaining slots become mutated children of random elites.
Callers pass structure-aware mutation for brain genomes.

Held-out seeds score final genomes.
Training seeds rotate across generations.

The matter curriculum has six stages.
Stage 1 tests forage in a seeded ecosystem.
Stage 2 swaps the energy values of seeds and fruit during each life.

In both ecosystems a plant bite costs 1 energy plus the usual costs.
A plant can produce more fruit while it stays alive. Each fruit that reaches age 80 becomes one seed.

Stage 3 tests tool and terrain use.
Stage 4 tests building on a step-up ledge.
Stage 5 tests cooperation on heavy matter.

Stage 6 tests communication with signal muted control.
Each stage opens after physics gates pass.
[ADR 0013](../adr/0013-matter-evolution-curriculum.md) records pass bars per stage.

[ADR 0011](../adr/0011-intelligence-roadmap.md) records the five-axis profile.

Stage 1 runs a fixed-weight knockout control only when you ask for it.
The Stage 2 ecosystem and lifetime tasks keep learning on and leave `stage2_pass` unset.
The earlier Stage 2 classic task and the other stages run the control.

`learning_off` freezes plasticity and decay.
It also stops growth, pruning, retina, predictive coding, value learning and layer updates.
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
