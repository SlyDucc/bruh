---
type: ADR
title: "0003: growing Hebbian agents in a growing environment"
description: "Records the first ideas and open options for Hebbian agents that grow, pay energy for their size, and live in an environment that gets harder."
status: draft
tags:
  - architecture
  - hebbian
  - neuromodulation
  - neurogenesis
  - curriculum
  - jaxlife
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: jaxlife
    title: "JaxLife (vendor/jaxlife, commit 28d97fe)"
    resource: https://github.com/luchris429/jaxlife
  - id: backpropamine
    title: "Backpropamine: training self-modifying neural networks with differentiable neuromodulated plasticity"
    resource: https://arxiv.org/abs/2002.10585
  - id: hebbian-random-networks
    title: "Meta-Learning through Hebbian Plasticity in Random Networks"
    resource: https://arxiv.org/abs/2007.02686
  - id: lndp
    title: "Evolving Self-Assembling Neural Networks: From Spontaneous Activity to Experience-Dependent Learning"
    resource: https://arxiv.org/abs/2406.09787
stale_after: "2027-05-30"
---

# ADR 0003: growing Hebbian agents in a growing environment

- **Status:** Draft. All options in this record stay open. The record collects first ideas, not decisions.
- **Date:** 2026-11-30

## Context

The project starts from a few ideas:

- The environment becomes more complex as the agents learn.
- The agent networks become larger over time.
- A larger network costs more energy.
- The networks use Hebbian plasticity with a global signal. Neurogenesis is an option.
- All connections start masked, with weight zero. A connection becomes active only if the agent needs it, and each active connection costs energy. Activation can be an inherited trait, a lifetime plasticity process, or both.

JaxLife (`vendor/jaxlife`) is the starting point for the world:

- Each agent has an energy budget. It pays `LIFE_COST` each step and a cost for each action, gains energy from terrain, and dies at zero energy.
- Reproduction costs energy. The child receives the parent weights plus Gaussian noise (`MUTATION_STD`). Selection comes from survival and reproduction, not from a fitness function.
- All agents share one brain type (`LSTMBrain`): attention over nearby entities, terrain encoders, and an LSTM with hidden size `HSIZE`. Evolution changes weights only.
- Environment difficulty comes from fixed configuration values: map type, terrain energy and costs, weather speed, and bot count.
- JAX compiles each step for fixed array shapes, and `vmap` runs all agents with the same shapes.

The [papers reference](../reference/hebbian-global-signaling-papers.md) lists related work.

### Current leaning for the first experiment

These choices are not decisions yet:

- **World:** Food appears at random cells and stays until an agent eats it. Bots, hitting, messages, terrain changes, and weather are off.
- **Global signal:** `M(t)` is the change in agent energy from the previous step.
- **Weights:** All weights start at zero. The way to start activity from zero is still open (see the options).
- **Baseline:** JaxLife's evolved LSTM brain lives in the same world as the Hebbian agents.
  - Both kinds share one population and compete for the same agent slots. A child has the brain type of its parent, so survival and reproduction decide the share of each kind.
  - Both kinds see each other and interact through the same observations and actions.
  - The baseline pays only the normal JaxLife living costs. It pays no energy cost for its size.

### Stage 1 prototype

The code has a first Hebbian brain (`brains/hebbian.py`, brain type `hebbian`). It is a prototype to test the current leaning. It is not a decision.

- **Network:** 83 inputs (the food in the 9 by 9 view, the log energy, and a bias), 32 hidden neurons, and 4 outputs (`x_move`, `y_move`, `eat`, `reproduce`). There are no masks and no energy cost for size.
- **Weights:** The weights are in the agent state that JaxLife makes new at each birth. All weights start at zero in each life.
- **Genome:** Only the learning rule, about 190 values. (Since 2026-12-01 the genome also holds starting weights. See "Inherited starting weights".) Each neuron has the coefficients A, B, C, D, and E. Each layer has a learning rate, a trace decay, a weight decay, and a noise size.
- **Rule:** `e = trace * e + A post pre + B pre + C post + D + E noise pre`, and `w = clip((1 - decay) w + eta M(t) e)`. The E term is node perturbation.
- **Start from zero:** Each neuron adds noise to its input. The noise starts the activity, and the B, D, and E terms can change weights while all weights are zero. The noise is different for each neuron, so the hidden neurons do not stay identical.
- **Global signal:** `M(t) = tanh((dE - baseline) / 8)`, where `dE` is the energy change from the previous step and `baseline` is its running average.

- **Reproduction (since the first results):** An agent can have a child only with at least 96 energy (`REPRODUCE_THRESHOLD`, 3 times the start energy). The parent pays 48 (`REPRODUCE_COST`), and the child starts with 32. So a birth always takes energy out of the world. JaxLife's own cost scales with the number of agents, and with few agents a birth made energy. On the step after a birth, `M(t)` is `+1`, the largest value. The birth cost is not a foraging loss, and a birth is the result that evolution rewards.

Stages 2 to 4 are now in the code in `brains/growing.py` (brain type `growing`, leaving `brains/hebbian.py` unchanged). See "Growing Hebbian brain: stages 2 to 4".

#### First results (2026-11-30)

The runs had 64 agents on a 64 by 64 map for 50,000 steps. The scores are food-v1 scores on 32 seeds, 16 agents of each type. These are single runs, so the results are not final.

| Agents | Food in the arena | Skill |
| :--- | ---: | ---: |
| Random | 9.2 | 0.000 |
| Hebbian, not evolved | 11.9 | 0.004 |
| LSTM, not evolved | 18.2 | 0.015 |
| Hebbian, evolved alone | 22.2 | 0.025 |
| LSTM, evolved alone | 25.5 | 0.030 |
| Hebbian, evolved in the mixed run | 15.9 | 0.011 |
| Greedy | 616.5 | 1.000 |

- **Learning during life works.** With the learning rate set to zero, the evolved Hebbian agents eat 7.6 food. With learning, they eat 30.2. The difference is 22.6 ± 10.7 (95% interval, 8 agents and 8 seeds, paired). The food for each step alive goes up with age. It is 0.35 in steps 0 to 25, 0.72 in steps 50 to 100, and 1.17 after step 100. Agents that live longer can be better from the start, so this increase is only partly caused by learning.
- **Evolution of the rule helps a little.** Evolved rules eat about twice as much as rules that are not evolved. The evolved Hebbian agents are not better than the evolved LSTM agents.
- **The mixed population is not a fair test.** The LSTM agents died out by step 512 in both runs. In the first 256 steps, the LSTM agents ate more food for each agent (0.20 against 0.10). But the Hebbian agents had 35 times more children. The exploration noise makes the `reproduce` output positive in about half of the steps.
- **The world does not choose good foragers.** In all runs each agent eats about 1.8 to 2.0 energy for each step. That is the food that appears in each step (4 items of 32 energy) divided by 64 agents. The population stays at its limit, so foraging skill decides little.
- **The fix to `M(t)` (no signal after a reproduce request) has no effect that these runs can measure.** The food is 22.2 against 25.5, and the intervals overlap.
- **The arena ends lives early.** Agents other than greedy die after 50 to 63 steps of the 400. This is too short to see much learning during life.

#### Results with scarce food (2026-11-30)

Food changed from 4 to 1 new item for each step (32 energy). Reproduction did not change yet (JaxLife's cost). The runs had 50,000 steps, and the scores use 32 seeds.

| Agents | Food in the arena | Skill |
| :--- | ---: | ---: |
| Hebbian alone | 21.2 ± 7.7 | 0.023 |
| LSTM alone | 16.4 ± 4.2 | 0.015 |
| LSTM in the mixed run | 28.3 ± 12.1 | 0.031 |

- **No score went up during the runs.** The skill at each snapshot stayed between 0.005 and 0.09, with no trend.
- **The mixed run changed direction.** The Hebbian agents died out by step 1,000, and the LSTM agents stayed. In both food settings, the first 1,000 steps decided the result, before evolution had time to act.
- **Learning during life still helps, but less:** 9.6 ± 6.2 more food than with a zero learning rate (8 agents, 8 seeds).
- **Reproduction made energy.** The parent paid 32 times the part of the agent slots that were full, about 20 energy with 40 agents. The child started with 32. Each birth added about 12 energy to the world, so the best plan was to reproduce as often as possible. This result caused the change to the reproduction rules (see the stage 1 section).

#### Results with the new reproduction rules (2026-11-30)

The rules: a child needs 96 parent energy, and the parent pays 48 for a child that starts with 32. Food was 1 item for each step. The runs had 50,000 steps.

| Run | Agents (mean) | Births for each step | Age at death | Food in the arena (32 seeds) | Skill |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Hebbian alone | 17 | 0.07 | 250 | 11.4 ± 6.2 | 0.007 |
| LSTM alone | 23 | 0.10 | 200 | 32.4 ± 9.9 | 0.041 |
| Mixed (11 Hebbian, 9 LSTM) | 20 | 0.09 | 220 | LSTM 41.6 ± 10.1 | 0.053 |

- **The two brain types now live together** in the mixed run, and neither dies out early. The Hebbian agents eat more food each (1.65 against 1.23 for each step), but fewer of them fit in the world.
- **The population goes up and down in cycles, and often dies out.** Each run had 25 to 28 chunks of 256 steps with an extinction, until near the end of the run. A cycle takes 2,000 to 3,000 steps:
  1. While the population is small, food that nobody eats collects on the map.
  2. A few agents get much energy and have children. In the LSTM run near step 31,000, the population went from 5 to 57 in about 1,000 steps.
  3. The population eats the collected food faster than new food comes, and most agents die together (57, then 21, 7, and 2).
  4. Often the last agents die. JaxLife then adds 16 random agents, and the evolved genomes are lost.
- **So evolution starts again every few thousand steps.** This is a probable cause of the flat scores. The final scores show mostly how long ago the last restart was, not what the brain can learn.
- **Possible fixes, not made yet:**
  - More food: slightly more than all 64 agents use when they move at full speed (about 88 energy for each step). The population then cannot eat faster than food comes.
  - After an extinction, start again from the last evolved agents, not from random agents.

#### Results with food decay (2026-12-01)

Food now goes away: in each step, each cell loses a part of its food (`FOOD_DECAY`). All runs used the Hebbian brain alone, 64 agent slots, a 64 by 64 map, and 50,000 steps.

| Decay | Food items for each step | Threshold and cost | Chunks with an extinction | Agents (mean) | Births for each step | Age at death |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | 1 | 96, 48 | 25 | 17 | 0.065 | 242 |
| 1% | 1 | 96, 48 | 200 | 12 | 0 | 54 |
| 0.1% | 1 | 96, 48 | 199 | 8 | 0 | 76 |
| 0.1% | 1 | 64, 40 | 199 | 8 | 0.002 | 73 |
| 0.1% | 1 | 48, 36 | 196 | 8 | 0.011 | 71 |
| 0.1% | 2 | 96, 48 | 71 | 6 | 0.010 | 222 |
| 0.1% | 2 | 48, 36 | 34 | 10 | 0.070 | 129 |
| 0.1% | 4 | 96, 48 | 1 | 36 | 0.116 | 318 |
| 0.1% | 4 | 48, 36 | 1 | 56 | 0.438 | 129 |

- **Decay stops the collection of food, but with 1 item for each step the agents starve.** Without decay, food collects on some cells up to 64 energy, and an agent that moves almost at random can live there. With decay, the food is thin, and the agents eat less than they use. A lower threshold for reproduction did not help.
- **With 4 items for each step and 0.1% decay, the cycles stop.** The only extinction is at the start. With the threshold 96 and the cost 48, the population stays at 30 to 40 of 64. So the share of food that an agent finds still decides if it has children. With the threshold 48 and the cost 36, the population stays near its limit, and almost all agents have children.
- **The new defaults:** 4 items for each step, 0.1% decay, threshold 96, cost 48.
- **The food-v1 skill stays between 0 and 0.04** in all runs.
- **A long run with the new defaults** had no extinction after the start. It ran to step 500,000 with 4 items, threshold 96, and cost 48, from step 50,000. The population went from about 36 to 41 agents. The agents ate 73 of the 128 energy that comes in each step (65 at the start). The mean food-v1 skill for each 50,000 steps was about 0.01 before step 250,000, and about 0.02 after it. The food in the arena went from about 15 to about 20. This is a small improvement, measured on 8 seeds for each snapshot. It is far from a graduation test of 0.3.

## Options under consideration

### How much of JaxLife to keep

- Keep the world (terrain, energy, bots, reproduction) and replace only the agent brain.
- Change the world more, for example new resources or new actions.
- Build a new world and use JaxLife only as a reference.

### Network size in JAX

- **Masked network with a fixed maximum size (`N_MAX`):** Masks mark the active neurons and synapses. Shapes stay fixed, so `vmap` and `jit` work. Memory and compute scale with `N_MAX`, not with the active size.
- **A small set of size buckets:** Agents in each bucket share one shape. Growth moves an agent to a larger bucket.
- **True variable-size networks:** No wasted memory, but JAX cannot `vmap` different shapes.

### Plasticity rule

A common form is a three-factor rule:

```text
dw_ij = eta * M(t) * (A * pre_i * post_j + B * pre_i + C * post_j + D)
```

- Rule coefficients for each synapse (Najarro and Risi), for each neuron, for a small number of rule types, or one rule for all synapses.
- Plastic weights only, or fixed weights plus plastic weights (Backpropamine).
- Bounds on the weights: clipping, normalization, decay, or Oja's term (`- post_j^2 * w_ij`, as in GHL).
- Competition between neurons in a layer: soft winner-take-all (as in GHL). Competition also makes neurons that start from zero become different.
- Eligibility traces: a decaying memory of `pre_i * post_j` for each synapse, so that a later energy change can reach the synapses that caused it.
- Start from zero weights: the `B`, `C`, and `D` terms, a few connections active at birth, or a short phase of spontaneous activity (LNDP). With one shared rule and zero weights, all hidden neurons stay identical.

### Global signal `M(t)`

- A modulator output of the network (Backpropamine).
- The change in agent energy, or another direct reward.
- A mix: the energy change is an input, and the network computes `M(t)`.
- More than one global signal, for example one for learning and one for growth.
- The GHL form: the update size comes from the local Hebbian term, and the global signal gives only the direction: `dw_ij = eta * sign(G_ij) * |Hebb_ij|`. GHL takes `G_ij` from backpropagation. With a scalar `M(t)`, this form becomes a reward-modulated Hebbian rule.
- A direction for each neuron without backpropagation:
  - **Several modulators with evolved receptors:** The network outputs K modulators. Each neuron has an evolved receptor vector in the genome that sets its response to each modulator.
  - **Random feedback learning signals (feedback alignment, DFA, e-prop):** An error or reward-prediction signal goes from the outputs to each hidden neuron. It goes through fixed random weights.

### Energy cost for size

- A cost for each active neuron, for each active synapse, or for each plasticity update.
- A cost for compute in each step.
- A one-time cost when the network grows, a cost in each step, or both.

### When the network grows

- Between generations, through mutation at reproduction.
- During the lifetime, through neurogenesis and structural plasticity (LNDP).
- Both.
- New neurons only, new synapses only, or both. Pruning of neurons and synapses.

### How a masked connection becomes active

- **Inherited:** The genome holds the mask at birth. Mutation switches entries on and off (as in NEAT).
- **During the lifetime:** Each inactive synapse collects a growth score, for example a running mean of `pre_i * post_j * M(t)`. This is the Hebbian term that the synapse would get if it existed. The synapse becomes active when the score passes a threshold `theta_grow` (a Hebbian form of RigL). An active weight starts at zero.
- **Pruning:** An active synapse whose weight stays near zero for a long time becomes inactive again (as in SET and RigL).
- **Evolved balance:** The genome holds `theta_grow`, the growth rate, and the pruning rule. A high `theta_grow` gives inherited growth only. Evolution can then choose between inherited and lifetime growth.

### How the environment gets harder

- From population performance, for example when the mean lifespan stays higher than a threshold.
- On a fixed schedule over time.
- Through the agents, which can already change terrain in JaxLife.
- The values to change: terrain energy, terrain costs, weather speed, bot count, map size, or new environment features.

### Curriculum: one new difficulty at a time

The user's plan (2026-12-01): get a checkpoint that does one thing well. Then add one more source of difficulty, and continue from that checkpoint.

1. **Graduation test for each stage.** Choose the test before the run. Example: food-v1 skill of 0.3 or more in 3 snapshots in a row, on 32 seeds. The best snapshot of the stage is its checkpoint.
2. **No lost skills.** Each later stage runs the benchmarks of the earlier stages again.
3. **Transplant.** A new option takes the genomes from a checkpoint and puts them in a world with a different config. (`--load` now loads the world config too.) A Hebbian genome has one rule for each neuron, not for each connection, so new inputs do not change the genome size. New outputs need new rule values. The LSTM cannot take new inputs without new or padded weights.
4. **Before stage 0 can pass**, the population cycles must stop (see "Results with the new reproduction rules" and the handoff of 2026-11-30).

A possible order of stages:

| Stage | New difficulty | Skill that it tests |
| :--- | :--- | :--- |
| 0 | Food at random cells that stays (now) | Foraging |
| 1 | Food in patches | Search, and staying near good areas |
| 2 | Patches that move, or seasons | Adaptation during life, where plasticity can do better than fixed weights |
| 3 | Terrain with different movement costs | Route choice |
| 4 | Agents can hit or push other agents | Competition |
| 5 | Messages | Communication |
| Later | Farming: agents increase how fast food grows on a cell (JaxLife's `terrain_energy_gain` action) | Investment for a delayed reward |
| Later | Predators: a separate population that gets energy from the agents it catches (JaxLife's `hit` action, or bots) | Escape, and two populations that evolve against each other |

Network growth (masks, an energy cost for size, new neurons) can come at the stage where the brain needs more capacity.

Design rules for the later stages:

- **Fixed maximum sizes for observations and actions.** JAX needs fixed shapes. The vectors can have space for all planned features from the start, with zeros in the unused parts. Then a checkpoint can go to each later stage. Hebbian weights start at zero, so a new sensor has no effect until the rule learns to use it.
- **Energy stays the only currency.** Food, farming, a hit, and a caught prey all change energy, so `M(t)` and selection work the same in all stages.
- **Delayed rewards need more than the current traces.** Farming pays many steps after the work. The traces now reach back about 8 steps. See "Memory".
- **Predators bring their own cycles.** Predator and prey populations go up and down (Lotka-Volterra). A crash of one species stops its evolution. So the fixes for the cycles are more important with predators. These fixes are food that goes away, restarts from evolved agents, and a minimum population for each species.
- **A benchmark for each new skill.** Examples: a farming arena where planting pays back over a long life, and a predator arena that measures survival.

### Memory

Before 2026-12-01, the brain had this memory:

- The plastic weights. They keep what an agent learns for the rest of its life, and they decay slowly.
- The eligibility traces, about 8 steps back.
- No state in the network: it is feedforward.

Options to add memory. Each one starts off (zero weights or an unused neuron), so a checkpoint keeps its behavior until evolution uses the new part.

| Option | What it keeps | How | New genome values |
| :--- | :--- | :--- | :--- |
| Recurrent connections | Recent events, as activity | The hidden layer's last output goes back in as more inputs, with the same plasticity rule | One more rule block |
| Leaky neurons | Slow averages, for example recent food | `h = (1 - a) h + a tanh(...)`, with `a` evolved for each neuron (continuous-time or liquid neurons) | One value for each neuron |
| Fast and slow weights | Recent events and long-term habits | Two plastic copies of each weight with different decay rates, added together | A rate and a decay for each layer |
| Longer or more traces | Which actions came before a late reward | Evolve longer traces, or keep a short and a long trace | One or two values for each layer |
| Learned value (temporal-difference error) | How good the current state is, before a reward comes | One neuron learns to predict future energy. `M(t)` becomes `reward + gamma V(next) - V(now)`, like dopamine. The credit moves back over long delays, and the rule stays local. | The value neuron's rule, and `gamma` |
| External memory | What the agent writes | Memory values that the agent writes and reads, or marks on the terrain. JaxLife has self messages and a terrain bit. | None (new outputs and inputs) |

Which memory each kind of task needs:

- Where things are (food patches, the way back): recurrent connections or leaky neurons.
- Late rewards (farming): a learned value. Long traces alone also give credit to all the unrelated actions between the work and the reward.
- Habits over a full life: fast and slow weights.

A possible order: leaky neurons and recurrent connections for stages 1 and 2. Then the learned value before farming. Then the other options when a stage needs them.

#### Sparser food and restarts from evolved agents (2026-12-01)

- In the runs with 4 items and 0.1% decay, the map held about 12 energy for each cell. Food was on 70% of the cells. The food-v1 arena has about 2 for each cell, on 6% of the cells. The world did not choose good foragers: agents that walk at random find food. The agents from these runs live about 46 steps in the arena, as long as random agents. The food-v1 skill stayed at about 0.03 for 1,000,000 steps. The mutation size was 0.01 or 0.03, with 2 seeds each.
- Faster decay (0.2%, 0.4%, 1%) on the best population killed it within about 2,000 steps. After each extinction, JaxLife added random agents, so the evolved genomes were lost.
- **Change:** after an extinction, the food world now adds mutated children of the agents that lived longest (`RESEED` "evolved", `--reseed`). A dead agent keeps its genome and its age at death in its slot, so these genomes are available at an extinction.
- **Fault 1:** the ranking also held agents from long ago. A few agents that lived long by luck stayed at the top, and each refill copied them again. Now the ranking holds only the agents since the last refill.
- **Fault 2:** with 1% decay, no agent had a child. So a generation was the 16 refilled agents, and all 16 were parents. There was no selection. In 2 runs of 1,000,000 steps, the mean age at death fell from 47 to 36 steps. The skill fell to about 0.003 in both runs.
- **Change:** now only the 4 agents that lived longest are parents, each with 4 children (`RESEED_PARENTS`, `--reseed-parents`).
- **Result with 4 parents:** the runs used 1% decay, 2 seeds, 1,000,000 steps, and a mutation size of 0.01 for each run. The skill was about 2% of the greedy brain, better than with no selection. But the mean age at death still fell, from 61 to 45 steps and from 56 to 31 steps. There were thousands of generations, so selection had time to act. The code is correct: dead agents do not age, and children start with a new carry. So age at death is mostly luck: the place of the child and the food near it. Selection on this noisy value cannot keep the genomes good against mutation.
- **Conclusion:** selection inside the world is too noisy with 16 agents. This agrees with "Lessons from studies of evolved plasticity". Each genome needs its own fitness score, such as the food it eats in the arena on several seeds.

#### Inherited starting weights (added 2026-12-01)

- **Why:** stage 1 tested if learning alone can make a forager: each life started with zero weights, and the genome held only the rule. The runs say no. A newborn knows nothing, and in sparse food it dies after about 50 steps, before it learns. In dense food, an agent that walks at random lives, so evolution cannot see which rule is better. The food-v1 skill stayed at about 0.03 for more than 2,000,000 steps.
- **Change:** the genome now also holds starting weights `w1_0` (hidden by inputs) and `w2_0` (outputs by hidden). On its first step, an agent takes these weights, and then the rule changes them during its life. Mutation changes them like the rule. So agents can inherit an instinct, and learning can improve it (the Baldwin effect). The recurrent weights still start at zero.
- **Fresh genomes** get starting weights with a standard deviation of 0.1. **Older genomes** get zero starting weights, which is the old start from zero. A check on the step 2,200,000 snapshot gave the same food and steps alive as before for 16 agents on 8 seeds.
- **Cost:** the genome grows from about 390 to about 3,170 values. The size now depends on the number of inputs. So a transplant to a world with more inputs must add zero weights for the new inputs.

#### Leaky neurons and recurrent connections (added 2026-12-01)

The Hebbian brain now has both (`brains/hebbian.py`):

- **Recurrent connections:** the last output of the hidden layer goes back into the hidden layer through plastic weights `wr`. The weights start at zero in each life. They change with their own rule block `lr`: A to E for each hidden neuron, and a rate, trace, and decay.
- **Leaky neurons:** `h = retain h_prev + (1 - retain) tanh(w1 x + wr h_prev + noise)`. The genome has one `retain` value for each hidden neuron. The brain clips it to the range from 0 to 0.95, so a neuron keeps its activity for at most about 20 steps.
- **New genomes** get a random `lr` rule, and `retain` values from 0 to 0.9.
- **Older genomes start with the memory off:** `retain` is 0 and the A to E values of `lr` are 0, so `wr` stays at zero. `snapshot.load` and `snapshot.load_genomes` add these values to snapshots and genome files from before the memory. A check on the step 2,000,000 snapshot used 16 agents on 8 food-v1 seeds. It gave the same food, steps alive, and energy as the old brain. Mutation then changes the memory values in the children, so evolution can turn the memory on.
- The genome grows from about 190 to about 390 values for each agent.

Related work:

- Ba and others (2016): fast weights.
- Hasani and others (2021): liquid time-constant networks.
- Miconi and others (2018, 2019): differentiable plasticity and neuromodulation, trained with backpropagation.
- Fremaux and Gerstner (2016): three-factor rules, also in the temporal-difference form.

### Lessons from studies of evolved plasticity (2026-12-01)

Sources: the scime atlas page on synaptic plasticity rules. The reference list has the papers, in "Evolved plasticity rules in agents" and "Plasticity rules fit to data". An AI made the summaries on the site, so check the papers before you use their numbers.

- **Learning pays when the world changes during a life.** Bell and others (2024) found that an evolved rule beat a fixed rule only when connections changed during life. Najarro and Risi (2020) found the same with a damaged leg. The food world does not change during a life, so evolution has no reason to make learning useful. This agrees with the flat skill in all runs. Learning can matter in the curriculum stages with food patches that move, and with seasons.
- **Successful studies give each genome its own fitness score.** Shen and others (2025), Najarro and Risi (2020), and Bell and others (2024) test each genome on the task, often on many episodes. In the food world, selection is indirect. An agent has children if it gets 96 energy. The population has 16 to 40 agents, and luck has a large effect. This selection is weak and noisy.
- **An evolved plastic network can be a static solver.** Larsen and others (2026) found that evolved plastic networks often do equally well with plasticity off. With inherited starting weights, this can also happen here. Each result must show the score with plasticity off.
- **The rule needs a term that depends on the weight.** Mehta and others (2024) found that rules with only a reward factor push weights in one direction until they saturate. Bell and others (2024) found a form of Oja's rule. The Hebbian brain has no such term, and its weights reach the clip at 4. The recurrent weights did in the memory run.
- **Results change with the seed.** The scime atlas lists this as an open problem. Each comparison needs 2 or more seeds.

Changes that follow from these lessons, in order:

1. **A frozen-plasticity score.** The benchmark also scores each genome with all learning rates at 0. The difference shows what learning adds to the instinct. This is a small change in `bench/`.
2. **Direct selection to start foraging.** Evolution strategies score each genome in the food-v1 arena, with food eaten as the fitness. The best foragers then go into the open world. Shen and others (2025) and Najarro and Risi (2020) used this kind of selection.
3. **A weight-dependent term in the rule.** Add an Oja term, `- F_i post_i^2 w_ij`, with `F` evolved for each neuron. Older genomes get `F = 0`, so they act as before.
4. **Worlds that change during a life.** Test learning in the curriculum stages with moving food patches or seasons. Compare each genome with and without plasticity.

### Direct selection in the arena (2026-12-01)

The `es` command (`src/evolutionary_neural_networks/es/`) gives each genome its own fitness: the mean food that it eats alone in the food-v1 arena on 8 training seeds. Each generation keeps the 32 best of 256 genomes and fills the rest with their mutated children. The training seeds are new in each generation and are never the benchmark seeds. JaxLife patch `0004` makes the arena about 15 times faster, with the same results.

Results with a mutation size of 0.03:

| Start | Generations | Food-v1 skill, best | Food-v1 skill, top 8 |
| :--- | ---: | ---: | ---: |
| Fresh genomes | 810 | 1.59 | 1.49 |
| Best population of the open world | 480 | 0.07 | 0.05 |

- **The skill passes the graduation bar of 0.3.** The best genomes eat more food than the greedy brain. They live for 364 of 400 steps on average. A check with the full arena (without patch `0004`) gave the same skill.
- **The genomes are static solvers.** With all learning rates and weight decays at 0, the skill stays the same (1.38 to 1.60 for the 8 genomes). Evolution made the learning rates small: the hidden layer rate went from 0.1 to about 0.003. The inherited starting weights do the foraging. The world of the arena does not change during a life, so learning has no value there. This agrees with "Lessons from studies of evolved plasticity".
- **The open-world population did not improve.** Its genomes started with zero starting weights and with learning rules that evolved for the open world. Fresh genomes with random starting weights were a better start.
- **Next:** test learning in worlds that change during a life, for example food patches that move. Compare each genome with learning on and off. Then put arena-selected genomes into the open world.

### Food in patches (added 2026-12-01)

- **The food world:** `FOOD_PATCHES` K > 0 puts new food near K patch centers (`world/food.py`). `FOOD_PATCH_RADIUS` sets the spread. With `FOOD_PATCH_MOVE_EVERY` T > 0, each center jumps to a random new place every T steps on average. The centers are in the base terrain, which this map does not use for anything else. So the world state keeps its structure, and older snapshots can go into a world with patches.
- **The benchmark `patch-v1`:** the same arena as food-v1, with 2 patches that jump every 100 steps on average, and 1% food decay. It covers curriculum stages 1 and 2 in one arena: an agent must search, stay at a patch, and find it again after a jump.
- **Learning on and off:** arena selection now also scores the best genomes with all learning off. A difference shows what learning adds.

### Lakes (added 2026-12-01)

- **The food world:** `WATER_BODIES` L > 0 adds L lakes, each made of a few discs with a mean radius of `WATER_RADIUS` cells. This is an early form of curriculum stage 3 (terrain and route choice). A water cell has a move cost of 2 in the terrain, and land has 1. No food stays on water. `world/setup.py` stops an agent from moving onto water: the agent slides along the shore or stays. Agents start on land.
- **What the agents see:** all brains see the move-cost field in their view. For a water cell, the Hebbian brain gets a food input of minus one. The number of inputs stays the same, so the genomes from the other arenas fit. Where there is no water, they act as before.
- **The benchmark `water-v1`:** `patch-v1` with 3 lakes of mean radius 3 cells.
- **A weak reference in the patch arenas:** the greedy brain stands still when it sees no food. On 128 seeds, it ate nothing on 63% of the `patch-v1` seeds and on 52% of the `water-v1` seeds. Its mean food was 175 in `patch-v1` and 225 in `water-v1`. So in these arenas, a skill of 1 is not a ceiling, and skill values on 32 seeds have a large spread. A greedy brain that searches when it sees no food would be a better reference. That change needs new benchmark names, because it also changes the food-v1 reference.

### Patch distance, new defaults, and the first patch-v1 runs (2026-12-01)

- **Minimum distance:** with `FOOD_PATCH_MIN_DISTANCE` D > 0, no patch center starts or lands closer than D cells to another center. A center takes the first of 64 random cells that is far enough. If no cell is far enough, it takes the cell farthest from the other centers.
- **New defaults for the open world:** 8 patches, radius 3, a jump every 500 steps on average, and a minimum distance of 12 cells. Configs without these keys (older snapshots) keep random food.
- **Benchmarks:** `patch-v1` and `water-v1` keep a minimum distance of 0, so their results do not change. `patch-v2` and `water-v2` use a minimum distance of 10 cells.
- **Arena selection on `patch-v1`** (600 generations each, mutation size 0.03, scores on the 32 benchmark seeds):

| Start | Skill, top 8 | Skill, top 8, learning off |
| :--- | ---: | ---: |
| Fresh genomes | 0.55 | 0.27 |
| The food-v1 genomes of `runs/best-es-fresh-810` | 0.86 | 0.80 |

The values are the means of the last 10 checks. Single checks vary by up to 0.4. These runs used the benchmark seeds for their progress scores, so the values are a little too high (fixed in `f83d644`). The genomes are in `runs/best-patch-fresh-600` and `runs/best-patch-from-food-600`.

- **What this shows:** with fresh genomes, the weight updates during a life add about 0.3 skill. With the food-v1 genomes, the inherited weights do most of the work. The agy agent found a confounder: `learning_off` also keeps the recurrent weights at 0 for the whole life, because they have no inherited start. Its ablation study is to separate the causes.
- **Arena selection on `patch-v2`** (600 generations each, mutation size 0.03). The search used validation seeds for its progress scores. The table gives the food of the top 8 genomes on the 32 benchmark seeds, which the search did not use:

| Start | Food | Food, learning off |
| :--- | ---: | ---: |
| Fresh genomes | 206 | 157 |
| `runs/best-patch-from-food-600` (static solver) | 306 | 285 |
| References: random 2, greedy 180, forager 806 | | |

The fresh genomes use learning (about 30% more food). The genomes that started as a static solver stay one. Both eat more than the greedy brain, but only 25% to 40% of the food of the scripted forager. The genomes are in `runs/best-patch2-fresh-600` and `runs/best-patch2-from-patch1-600`.

### Plasticity ablations on patch-v1 and food-v1 (2026-12-01)

`experiments/ablate_plasticity.py` tested the top 8 genomes of `runs/es-patch-fresh-20261201-140006` (on `patch-v1`, benchmark seeds `0` to `31` and unseen validation seeds `100,000` to `100,031`), `runs/es-patch-from-food-20261201-140006` (`patch-v1`, seeds `0` to `31`), and `runs/best-es-fresh-810` (`food-v1`, seeds `0` to `31`).

| Arm (`es-patch-fresh`, top 8) | `patch-v1` seeds `0..31` (food / skill) | Unseen val seeds `100k+` (food / skill) |
| :--- | ---: | ---: |
| Full (`l1`, `l2`, `lr`, `retain`, noise) | 77.6 / 0.612 | 87.4 / 0.410 |
| `learning_off` | 13.9 / 0.109 | 18.0 / 0.084 |
| `learning_off`, `retain` 0 | 12.2 / 0.096 | 26.3 / 0.123 |
| `decay_only` (`M = 0`) | 15.1 / 0.118 | 20.5 / 0.096 |
| Only `l1` / only `l2` / only `lr` | 17.2 / 39.9 / 31.2 | 20.9 / 83.3 / 38.7 |
| `noise_off` (learning on) | 102.8 / 0.812 | 93.5 / 0.438 |
| `learning_off` + `noise_off` | 18.4 / 0.144 | 21.0 / 0.098 |
| Frozen weights from same seed (`t = 50` / `100` / `200`) | 36.5 / 24.8 / 13.8 | 33.9 / 50.1 / 13.4 |
| Frozen `wr` only from same seed (`t = 50` / `100` / `200`) | 29.5 / 19.9 / 14.2 | 9.0 / 13.0 / 19.8 |
| Transplanted weights from another seed (`t = 50` / `100` / `200`) | 36.8 / 7.0 / 3.3 | 44.4 / 11.9 / 6.8 |
| Transplanted `wr` only from another seed (`t = 50` / `100` / `200`) | 41.9 / 42.6 / 25.9 | 47.2 / 41.2 / 35.6 |
| Yoked `M(t)` from another seed | 34.4 / 0.271 | 31.5 / 0.148 |
| Negated `M(t)` / constant `-0.5` / constant `+0.5` | 7.4 / 12.3 / 0.6 | 17.5 / 9.5 / 0.9 |

- **Real online `M(t)` adaptation in `es-patch-fresh`, split into two parts:**
  - **Self-assembly (about a third of the gain):** transplanted weights at `t = 50` (36.8 and 44.4 food) beat `learning_off` (13.9 and 18.0). Transplanted `wr` (41.9 to 47.2) and yoked `M(t)` from another seed (34.4 and 31.5) do too. Weight changes have high cross-seed cosine similarity (`+0.51` to `+0.88`).
  - **Contingent online adaptation (about two thirds of the gain):** full learning beats yoked `M(t)` on both seed sets (`-0.341 ± 0.273` on seeds `0` to `31`; `-0.262 ± 0.219` on unseen seeds). It also beats all frozen and transplanted arms. Yoked `M(t)` gets almost no food in the second half (`34.2 -> 0.3` and `30.9 -> 0.6`), while live learning keeps eating (`61.1 -> 16.5` and `72.9 -> 14.4`). Output-layer plasticity (`l2`) and recurrence (`lr`) drive this gain. `l1`, weight decay, and `retain` do not.
- **Exploration noise is not needed for this learning.** With `noise_off`, `es-patch-fresh` rises to 102.8 food (skill 0.812, `+0.200 ± 0.193` on seeds `0` to `31`) and 93.5 food on unseen seeds. With both learning and noise off, food still drops to 18.4 and 21.0. So the `A` to `D` terms drive the updates, not the `E` noise term.
- **The two static solvers confirm two different lessons:**
  - `es-patch-from-food` is a static solver: `learning_off` (72.7 food, skill 0.574) and `learning_off` + `noise_off` (106.8 food, skill 0.843) beat `full` (68.4 food, skill 0.540). So a fixed deterministic network can still beat the plastic network on `patch-v1`.
  - `best-es-fresh-810` on `food-v1` needs leaky memory, not plasticity. `learning_off` keeps 905.0 of 917.1 food (skill 1.473 against 1.493). With `retain = 0` as well, food falls to 377.5 (skill 0.608, `-0.885 ± 0.165`).
- **Implication for the next benchmark:** a static solver still reaches skill 0.843 on `patch-v1`. A strict test of lifetime plasticity needs an unobservable rule flip per episode and mid-life, where no fixed-weight policy can beat chance. Examples are a food-against-poison cue flip or a movement-axis flip.

### Primary scoring without greedy skill (2026-12-01)

`skill = (food - random) / (greedy - random)` is now deprecated. Evolved agents already beat `greedy` on `food-v1` (917 against 616.5). On patch arenas, `greedy` stands still when it sees no food and eats nothing on more than half the seeds. On `cue-v1`, `greedy` eats poison. Dividing by `greedy` also puts `greedy`'s per-seed luck into every score.

- **Primary scores:** `food` eaten and `food_share = food / food_spawned`. `food_spawned` is the total edible food energy spawned in the arena over `steps`, including initial food (half of the items on `cue-v1`, because half are poison). Neither metric depends on a reference brain.
- **New scripted reference (`forager`):** chases rich visible food (`food / (1 + 0.8 * dist)`), pauses briefly after a patch clears, sweeps diagonally when no food is visible, and slides around water. On `cue-v1` and `flip-v1`, it adapts from observations alone in 1 bite or 1 step. All benchmarks report `forager` for context, without dividing by it.
- **Compatibility:** benchmark names stay the same. Results and logs keep the old `skill` fields (marked deprecated) and add `food_share` and `forager`. Adding `forager` at the end of `REFERENCE_BRAINS` leaves the PRNG keys and scores of all older brains unchanged (`food-v1` greedy stays 616.5; `patch-v1` greedy stays 126.6).

| Benchmark (32 seeds `0..31`) | Budget | `random` | `greedy` | `forager` (share, alive) |
| :--- | ---: | ---: | ---: | ---: |
| `food-v1` | 14,848 | 7.2 (0.0%) | 616.5 (4.2%) | 1,398.1 (9.4%, 400) |
| `patch-v1` | 13,824 | 0.2 (0.0%) | 126.6 (0.9%) | 442.2 (3.2%, 132) |
| `water-v1` | 13,824 | 4.7 (0.0%) | 258.1 (1.9%) | 615.7 (4.5%, 187) |
| `patch-v2` | 13,824 | 2.1 (0.0%) | 179.9 (1.3%) | 805.5 (5.8%, 203) |
| `water-v2` | 13,824 | 10.9 (0.1%) | 234.4 (1.7%) | 694.7 (5.0%, 219) |
| `cue-v1` | 14,848 | 10.5 (0.1%) | 68.6 (0.5%) | 1,271.9 (8.6%, 388) |
| `flip-v1` | 14,848 | 14.8 (0.1%) | 93.2 (0.6%) | 1,353.5 (9.1%, 400) |

### Rule-flip benchmarks: cue-v1 and flip-v1 (2026-12-01)

Both mechanics live in `world/food.py` and `world/setup.py` behind config keys (`FOOD_CUES`, `FOOD_CUE_FLIP_EVERY`, `FOOD_POISON_RATIO`, `MOTOR_FLIP`, `MOTOR_FLIP_EVERY`), off by default so older worlds act as before. Hidden per-episode rules live in `base_terrain.bits` row 2, so `WorldState` keeps its structure and no brain sees the rule in `obs`.

- **`cue-v1` (food against poison reversal):** equal Type A (`+food/food_max` in the Hebbian view) and Type B (`-food/food_max`) items (128 initial, 2 for each step). Each seed picks 50/50 which type is food (`+32`) and which is poison (`-1x eat_gain`, reported `eat_gain = 0`), and swaps them at step 200.
- **`flip-v1` (movement-axis flip):** `food-v1` with random per-episode movement signs `(sx, sy)` in `{-1, +1}^2`, negated at step 200.

Baseline scores on 32 seeds `0..31` (top 8 genomes for evolved checkpoints, 14,848 edible budget):

| Brain | `cue-v1` food (share, 1st -> 2nd) | `flip-v1` food (share, 1st -> 2nd) |
| :--- | ---: | ---: |
| `random` | 10.5 (0.1%, 10.5 -> 0.0) | 14.8 (0.1%, 14.8 -> 0.0) |
| `greedy` (blind) | 68.6 (0.5%, 65.4 -> 3.2) | 93.2 (0.6%, 91.8 -> 1.4) |
| `forager` (adaptive) | 1,271.9 (8.6%, 538.6 -> 733.3) | 1,353.5 (9.1%, 565.7 -> 787.8) |
| `food-v1` static (`best-es-fresh-810`), learning on / off | 52.0 / 42.6 (0.4% / 0.3%, 2nd: 0.0) | 199.9 / 179.5 (1.3% / 1.2%) |
| `patch-v1` learner (`best-patch-fresh-600`), learning on / off | 13.4 / 13.0 (0.1% / 0.1%, 2nd: 0.0) | 49.1 / 30.8 (0.3% / 0.2%) |

Both benchmarks separate adaptive agents from static solvers. The 917-food `food-v1` static solver falls to 52.0 food (0.0 in the second half) on `cue-v1` and 199.9 food on `flip-v1`.

### Arenas on a 64 by 64 map (2026-12-01)

- **Why:** the 32 by 32 arenas are small. The map wraps after about 4 views across. So an agent soon crosses its own path, and a patch that jumps often lands near its old place.
- **Change:** `food-64`, `patch-64`, `water-64`, `cue-64`, and `flip-64` are the newest 32 by 32 arenas on a 64 by 64 map, with the same food density. The 32 by 32 arenas stay for comparisons with older results.
- **Speed:** the minimum distance between patch centers made `patch-64` 6 times slower than `patch-v2`. Two changes fixed it, with the same results. The placement loop over the centers is now unrolled. And the setup of lakes and centers for an older snapshot runs once at load time (`RandomFood.prepare`), not on every step. Now a generation of 2,048 arenas takes 1.3 s on `patch-v2` and 3.2 s on `patch-64`.
- **Baselines** (food on 32 seeds; the evolved values are the top 8 genomes of `runs/best-patch2-from-patch1-600`):

| Arena | Greedy | Forager | Evolved |
| :--- | ---: | ---: | ---: |
| `patch-v2` | 180 | 806 | 306 |
| `patch-64` | 293 | 847 | 362 |
| `water-v2` | 234 | 695 | 293 |
| `water-64` | 257 | 690 | 236 |

### Oja term and mild poison (2026-12-01)

- **Why:** in `cue-v1`, the arena searches of the agy agent stayed at about 20 food after 600 generations (the forager gets 1,272). Each poison bite costs as much energy as a food item gives, so an agent that eats both types gains nothing. Evolution then has no small steps to climb. A learner also must reverse its rule at step 200. But the Hebbian rule has no term that makes an old weight smaller when nothing reinforces it.
- **Oja term:** after each step, each weight into neuron i shrinks by `eta F_i post_i^2` times its size. Evolution sets `F_i` for each neuron, and fresh genomes start with `F = 0.1`. Weights of active neurons cannot grow to the clip, and a weight that is no longer reinforced fades. The term does not depend on `M(t)`. Older genomes get `F = 0`, which turns it off. A check on `patch-v2` gave the same food as before for the genomes of `runs/best-patch2-from-patch1-600`.
- **Mild poison:** `cue-mild-v1` and `cue-mild-64` are `cue-v1` and `cue-64` with `FOOD_POISON_RATIO` 0.25. A poison bite costs a quarter of the energy that the item shows. On 32 seeds, greedy eats 148 food on `cue-mild-v1` and 69 on `cue-v1`. The forager eats 859 and 1,272. It finds poison from a drop in energy, so it reacts later when poison is mild.

### Rule-flip arena runs and ablations (2026-12-01)

Direct arena selection (`es`, mutation size 0.03) ran on `cue-v1`, `flip-v1`, `cue-64`, and `flip-64` (held-out seeds `0..31`, top 8 genomes):

| Run | Arena | Gens | Top 8 food (share) | Learning off | `forager` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `es-cue-fresh-20261201-1509` | `cue-v1` | 600 | 20.9 (0.1%) | 12.3 | 1,271.9 |
| `es-cue-from-patch1-20261201-1509` | `cue-v1` | 600 | 33.7 (0.2%) | 29.5 | 1,271.9 |
| `es-flip-fresh-20261201-1530` | `flip-v1` | 600 | 51.3 (0.3%) | 50.1 | 1,353.5 |
| `es-flip-from-patch1-20261201-1531` | `flip-v1` | 600 | 99.3 (0.7%) | 75.4 | 1,353.5 |
| `es-cue64-from-food-20261201-1556` | `cue-64` | 400 | 81.6 (0.1%) | 63.3 | 1,347.7 |
| `es-flip64-from-food-20261201-1556` | `flip-64` | 400 | 214.3 (0.4%) | 171.8 | 1,417.2 |

- **None of the six runs evolved online rule adaptation.** Even warm-starting from the 917-food `food-v1` solver (`best-es-fresh-810`) stalled flat.
- **Per-rule breakdown:** `cue-from-patch1` eats only on `+1` seeds (49.6 vs 7.3 on `-1`) and dies after the step-200 flip (`0.1` in half 2). `flip-from-patch1` is a static one-axis forager: it scores 141.9 and 160.8 when `sx = +1`, and 12.2 and 13.0 when `sx = -1`. `flip-fresh` found the mirror one-axis tactic (`sy = -1`: 65.4 and 83.9 vs 19.3 and 25.1).
- **Ablations confirm no contingent plasticity:** on `flip-v1` (`es-flip-from-patch1`), cross-seed transplanted weights at `t = 50` match live learning (95.7 vs 99.3, `cos(dw2) = +0.95..+0.99`). On `cue-64`, `decay_only` matches live learning (75.7 vs 81.6, `cos(dw1) = +0.99..+1.00`). On `flip-64`, `learning_off_noise_off` matches live learning (199.6 vs 214.3, `-14.7 +/- 25.9`). Leaky memory (`retain`) accounts for the real drop in all three runs.

### Random-appearance cue arenas: cue-rand-v1 and cue-rand-64 (2026-12-01)

`FOOD_CUE_RANDOM` (`world/food.py`, `world/setup.py`) gives each episode two fresh item colours `c_A` and `c_B` so no fixed appearance carries across lives.

- **Design:** each episode draws `c_A, c_B` uniformly from `[-1, -0.25] U [0.25, 1]` with `|c_A - c_B| >= 0.5`. Keeping `|c| >= 0.25` prevents near-zero colours from hiding food in the single-channel Hebbian input (`colour * amount / food_max`, still 83 inputs). Because JaxLife clips `terrain.energy_gain` to `[0, 2]`, occupied cells store `1.0 + 0.5 * c` in `[0.5, 1.5]` (empty is `0.0`), and `cue_grid` decodes it back to `[-1, 1]`. Hidden colours and polarity live in `base_terrain.bits` row 2 (columns 0 and 4 to 6), unobservable in `obs`.
- **Benchmarks:** `cue-rand-v1` (32 by 32) and `cue-rand-64` (64 by 64) use mild poison (`FOOD_POISON_RATIO` 0.25) and no mid-life swap (`FOOD_CUE_FLIP_EVERY` 0). `ForagerBrain` tastes one item, infers from its energy change whether that colour is food or poison, and locks onto the edible colour from `obs` alone.

Baseline scores on 32 seeds `0..31` (top 8 genomes for evolved checkpoints):

| Brain | `cue-rand-v1` food (share, alive) | `cue-rand-64` food (share, alive) |
| :--- | ---: | ---: |
| `random` | 13.2 (0.1%, 50) | 7.9 (0.0%, 44) |
| `greedy` | 132.3 (0.9%, 159) | 111.2 (0.2%, 135) |
| `forager` | 1,318.9 (8.9%, 400) | 1,344.2 (2.3%, 400) |
| `best-es-fresh-810` (on / off) | 70.2 / 75.5 (0.5% / 0.5%, 69) | 27.9 / 22.6 (0.0% / 0.0%, 49) |
| `best-patch-fresh-600` (on / off) | 15.3 / 17.6 (0.1% / 0.1%, 37) | 12.7 / 11.6 (0.0% / 0.0%, 35) |
| `best-patch2-fresh-600` (on / off) | 14.5 / 14.1 (0.1% / 0.1%, 41) | 8.9 / 9.7 (0.0% / 0.0%, 36) |
| `best-patch2-from-patch1-600` (on / off) | 25.1 / 21.3 (0.2% / 0.1%, 44) | 20.2 / 18.7 (0.0% / 0.0%, 42) |

- **Arena selection on `cue-rand-v1`** (600 generations each, mutation size 0.03, held-out seeds `0..31`, top 8):
  - `runs/es-cuerand-fresh-20261201-1645` (fresh, Oja on): **24.5** food (0.2% share, rank0 26.9) vs **21.8** learning off.
  - `runs/es-cuerand-from-patch1-20261201-1645` (from `best-patch-fresh-600`): **26.8** food (0.2% share, rank0 33.6) vs **13.4** learning off.
  - Both stayed flat for all 600 generations, far under blind `greedy` (132.3) and `forager` (1,318.9). Across all eight rule-flip and cue searches (`cue-v1`, `flip-v1`, `cue-64`, `flip-64`, and `cue-rand-v1`), the current `HebbianBrain` and arena ES did not evolve online rule association.

### One-bite cue-learning diagnosis (2026-12-01)

`experiments/diagnose_one_bite.py` and `experiments/diagnose_arena_cue.py` isolated why `HebbianBrain` and arena ES stalled on all cue arenas.

1. **The 3-factor rule and arena ES bind colour to reward in isolation.** On a 2-choice 1-bite task (chance 0.50), unmodified `HebbianBrain` reached **0.911** (`0.833` pre-flip, `0.989` post-flip). Learning off scored `0.500`. That run used fixed `+1/-1`, 4 travel steps, and full poison. Zeroing negative travel `M(t)` raised it to **0.999**. On random colours (`[-1, -0.25] U [0.25, 1]`), unmodified `HebbianBrain` reached **0.940** (0 travel) and **0.998** (4 travel, `0.487` off). Arena truncation ES (`32` of `256`, `8` seeds, mutation 0.03) also solved it from scratch (`0.711` pre, `0.687` post, `0.501` off). Adding `d_energy` and `last_action` inputs or raising seeds to 64 showed no missing synthetic capability.
2. **Why the real 2D arena breaks it (three causes):**
   - **Spatial non-sharing and motor credit mismatch:** `w1` has 81 separate pixel weights, and `w2` has separate rows for `x_move`, `y_move`, and `eat`. A single bite at `(0, 0)` cannot update the other 80 visual cells or idle movement axes.
   - **Negative `M(t)` travel erosion:** `baseline` starts at `-LIFE_COST` (`-0.25`) and rises after eating (`+0.26`). Normal walking (`dE` around `-0.6`) then drives `M(t) < 0` on every step, eroding plastic steering weights (`w2[my, 1]` fell from `+1.74` to `+0.46` in 15 steps) and cross-wiring `w2[eat, x_grad]`.
   - **Static single-polarity local optimum:** even with 5 fixed spatial features and OpenAI-ES on real `cue-v1`, all four arms chose static `+1` chasing. They scored 194 to 229 food (`h2` near 0). Changing fitness to `mean(log1p(food))` still hit the same ridge (265 to 302 on `+1`, 0.5 on `-1`). Even forcing `min(pos, neg) + 0.5 * h2` on `cue-mild-v1` kept all three arms at 20.9 to 35.2 food (`h2` 0.0 to 1.9).
3. **Minimal proposed brain change — a weight-shared plastic cell-valence receptor:** apply a shared 6-weight receptor (`v(cell) = tanh(phi(colour) @ w_val)` over 6 RBFs) to all 81 cells before `w1`. Update `w_val` locally from 3-factor `M(t)` at the center cell when eating, with homeostatic decay toward `w_val_0`.
   - **Proof of concept (`experiments/diagnose_arena_cue.py --mode valence`):** the test prepended this 6-weight receptor to unmodified `runs/best-es-fresh-810/genomes.npz` (zero retraining, 32 seeds). `cue-mild-v1` jumped to **452.8** ON (`228.5 -> 224.4` across the step-200 swap) vs **63.9** OFF. `cue-rand-v1` jumped to **558.5** ON vs **71.1** OFF, and `cue-rand-64` jumped to **429.5** ON vs **74.2** OFF. `cue-v1` rose to **115.6** ON vs **28.4** OFF. With clean spatial steering, it reached **707.6** on `cue-rand-v1` and **613.9** on `cue-rand-64` (vs 173.0 and 183.6 OFF).
   - **Next:** if approved, evolve `w_val_0`, `eta_val`, `decay_val`, and `abcde_val` inside `HebbianBrain`. Keep the 83-input downstream shape, and default older genomes to identity pass-through.

### Growing Hebbian brain: stages 2 to 4 (2026-12-01)

A new brain type `growing` (`src/evolutionary_neural_networks/brains/growing.py`) adds stages 2 to 4 while leaving `brains/hebbian.py` unchanged.

- **Stage 2 (masked CTRNN, size cost, and gene-free `M(t)`):** the network is a fixed-max-size CTRNN (`N_in` inputs, `H_max = 64` hidden slots, 4 outputs). Its `68 x 151` weight matrix lets arbitrary cycles and self-loops run with no topological sort. Genomes start with 0 hidden neurons and 8 active `input -> output` connections (`GROW_INIT_CONNS`). Binary masks (`conn_mask`, `node_mask`) stay strictly `{0, 1}` under Gaussian weight mutation (`es/search.py` mutator hook). Connection add (`GROW_MUT_ADD_CONN` 0.25) and delete (`GROW_MUT_DEL_CONN` 0.15) mutations flip mask entries. Each step deducts `GROW_COST_SYNAPSE * active_conns + GROW_COST_NEURON * active_hidden` energy (0 turns the cost off). To stop walking from eroding weights, `GrowingBrain` computes exact step cost (`last_cost`) on step `t`. On step `t + 1`, `net_dE = (energy - last_energy) + last_cost`, so walking gives `M(t) = 0` with no extra genes.
- **Stage 3 (lifetime Hebbian RigL growth and pruning):** inactive synapses between active endpoints track a causal running mean of `pre * post * M(t)` (`grow_score`, decay `sigmoid(logit_grow_decay)`). When `|grow_score| > exp(log_theta_grow)`, the synapse turns on at weight `0` for the rest of the life. Active synapses that stay under `exp(log_prune_thresh)` for `exp(log_prune_steps)` steps turn off. Evolution controls these genes, so a large `log_theta_grow` turns lifetime growth off. `learning_off` sets learning rates, decays, Oja terms, and pruning off, and sets `log_theta_grow` to `+inf`.
- **Stage 4 (neuron split, speciation, and mixed-arena ES):** add-neuron mutation (`GROW_MUT_ADD_NEURON` 0.08) splits an active edge `A -> B` into `A -> h_new -> B`. It sets `w_in = alpha`, `w_out = clip(w_old / alpha)`, `retain = 0`, and `abcde = 0`, keeping the parent's behavior. Delete-neuron mutation (`GROW_MUT_DEL_NEURON` 0.04) deletes a hidden neuron and its incident edges. `select_elites` (`es/search.py`) reserves `--speciate-reserve` slots (default 4 for `growing`) for each `(active_hidden, active_conns // 4)` structure bin. `es` accepts comma-separated `--benchmark` lists (mean `food_share`) and `--held-out` for one-shot final scoring.

Verification runs (`mut_std` 0.05, size costs `0.0002` per synapse and `0.002` per hidden neuron, `--speciate-reserve 4`, stopped early after checking growth and learning):

- **`runs/es-grow-patch2-20261201-1851`** (`patch-v2`, stopped at gen 320): size grew from `10.0` connections and `2.6` hidden neurons (gen 10) to `22.6 / 7.5` (gen 200). At gen 300 it reached `39.6 / 15.5` with peak validation `75.2` ON against `19.4` OFF (`rank0` `88.6`). At gen 320 it had `40.6 / 15.9` (`val 36.6` ON against `23.0` OFF; median `theta_grow` 0.439, `prune_thresh` 0.0101, `prune_steps` 18.0).
- **`runs/es-grow-mixed-20261201-1851`** (`food-v1,patch-v2,water-v2,cue-rand-v1,flip-v1`, stopped at gen 130): size grew from `11.4 / 0.9` (gen 10) to `32.9 / 7.5` (gen 50) and `44.9 / 11.0` (gen 100). At gen 130 it reached `50.8 / 15.6` with validation `mean_share` `0.11%` ON against `0.07%` OFF. Median evolved RigL genes were `theta_grow` 0.274, `prune_thresh` 0.0094, and `prune_steps` 162.6.

Held-out benchmark comparison on seeds `0..31` (top 8 genomes, food and `food_share`, learning ON / OFF):

| Run (brain, gens, size) | `patch-v2` ON / OFF | `cue-rand-v1` ON / OFF | `water-64` (unseen) ON / OFF |
| :--- | ---: | ---: | ---: |
| `forager` (reference) | 805.5 (5.83%) | 1,318.9 (8.88%) | 690.3 (1.25%) |
| `es-grow-patch2` (`growing`, 320, 41 conns / 16 hid) | 11.2 (0.08%) / 3.8 (0.03%) | 12.7 (0.09%) / 14.8 (0.10%) | 17.8 (0.03%) / 8.6 (0.02%) |
| `es-grow-mixed` (`growing`, 130, 51 conns / 16 hid) | 2.9 (0.02%) / 2.9 (0.02%) | 24.0 (0.16%) / 16.6 (0.11%) | 4.4 (0.01%) / 5.6 (0.01%) |
| `best-patch2-fresh-600` (`hebbian`, 600, 3,808 weights) | 205.7 (1.49%) / 157.3 (1.14%) | 14.5 (0.10%) / 14.1 (0.10%) | 161.0 (0.29%) / 141.3 (0.26%) |
| `best-patch2-from-patch1-600` (`hebbian`, 600, 3,808 weights) | 305.9 (2.21%) / 284.8 (2.06%) | 25.1 (0.17%) / 21.3 (0.14%) | 235.5 (0.43%) / 245.9 (0.44%) |
| `es-cuerand-fresh-20261201-1645` (`hebbian`, 600, 3,808 weights) | 8.5 (0.06%) / 12.1 (0.09%) | 24.6 (0.17%) / 21.8 (0.15%) | 8.4 (0.02%) / 16.9 (0.03%) |

- **What works:** under positive energy cost, networks grow from 8 to 40–51 synapses and 0 to 16 hidden neurons. They keep evolved RigL growth active and show a clear plasticity gap (`es-grow-patch2`: `75.2` against `19.4` on validation at gen 300). On seeds `0..31`, `es-grow-patch2` scores `11.2` against `3.8` on `patch-v2` and `17.8` against `8.6` on unseen `water-64`. `es-grow-mixed` matches 600-gen `hebbian` on `cue-rand-v1` (`24.0` against `16.6` OFF) with ~75 times fewer weights.
- **Two bottlenecks found:** first, starting with 8 random connections on 81 inputs leaves newborns nearly blind for 150–200 generations. The `68 x 151` carry also makes each generation about 3 times slower than `hebbian`. Second, on sparse `patch-v2`, an all-zero batch (gen 317) ties all 256 genomes at `0.0`. Random tie-breaking then overwrites the best elites (`75.2` validation at gen 300 dropped to `36.6` at gen 320). On `cue-rand-v1`, neither dense `hebbian` nor sparse `growing` solves random-colour association without spatial sharing.

### Winnable patch/water arenas (v3) and 600-gen growing runs (2026-12-02)

An audit of all 14 arenas with `forager` on seeds `0..31` and 64 training seeds confirmed why `patch-v2` had zero-fitness generations.
On `patch-v2`, `water-v2`, `patch-64`, and `water-64`, about half of seeds (`14/32` to `16/32` benchmark, `26/64` to `37/64` training) spawn out of patch view. On those seeds `forager` starves at step 26 with `0` food.
`food-*`, `flip-*`, and `cue-rand-*` passed 96 of 96 seeds (`min_alive = 400`).
`cue-mild-*` has full uniform food density, though `ForagerBrain`'s fixed `-3.0` poison threshold misses mild `-2.6` bites.

- **Winnable arenas (`world/setup.py`, `bench/arena.py`):** added `START_NEAR_FOOD = 3` (off by default, leaving `v1`/`v2` unchanged). It spawns the agent on an empty land cell 1 to 3 cells from a rich patch (`>= 96` energy in 3 by 3). All four new arenas (`patch-v3`, `water-v3`, `patch-64-v2`, `water-64-v2`) passed 96 of 96 seeds (`min_alive >= 193`, `min_food >= 179.6`, `still = 0`).
- **ES fixes (`es/search.py`, `es/__main__.py`):** `_rank_population` keeps prior elites ahead of tied children while breaking child ties randomly. Searches now save peak-validation elites to `genomes-best.npz` next to `genomes.npz`. `ArenaSearch.food` caps chunk size to `min(batch, jobs)`, giving a 5 times speedup on 5-arena mixed runs (`10.7 -> 2.2 s/gen`).

600-generation runs (`growing` with `--grow-hidden-max 32`, `mut_std` 0.05, size costs `0.0002 / 0.002`, `--speciate-reserve 4`; `hebbian` fresh baseline with `mut_std` 0.03, zero size cost). Held-out seeds `0..31`, top 8 elites from `genomes-best.npz` (gen 590 for all three new runs):

| Run (brain, active size) | `patch-v3` ON / OFF | `cue-rand-v1` ON / OFF | `water-64-v2` (unseen) ON / OFF |
| :--- | ---: | ---: | ---: |
| `greedy` / `forager` | 472.3 / 1,615.3 | 132.3 / 1,318.9 | 480.6 / 1,456.4 |
| `es-grow-patch3` (`growing`, 58 conns / 11 hid) | 935.8 (6.8%) / 571.0 (4.1%) | 17.9 (0.1%) / 16.9 (0.1%) | 571.5 (1.0%) / 428.4 (0.8%) |
| `es-grow-mixed3` (`growing`, 48 conns / 10 hid) | 704.9 (5.1%) / 649.5 (4.7%) | 77.4 (0.5%) / 82.0 (0.6%) | 622.1 (1.1%) / 581.8 (1.1%) |
| `es-hebb-patch3` (`hebbian`, 3,808 weights) | 1,078.8 (7.8%) / 1,023.0 (7.4%) | 24.7 (0.2%) / 32.7 (0.2%) | 705.2 (1.3%) / 638.7 (1.2%) |
| `best-patch2-from-patch1-600` (`hebbian`, 3,808) | 1,076.3 (7.8%) / 1,057.9 (7.7%) | 25.1 (0.2%) / 21.3 (0.1%) | 700.4 (1.3%) / 670.4 (1.2%) |
| `es-cuerand-fresh-20261201-1645` (`hebbian`, 3,808) | 54.7 (0.4%) / 32.8 (0.2%) | 24.6 (0.2%) / 21.8 (0.2%) | 49.1 (0.1%) / 26.8 (0.1%) |

- **Growth, efficiency, and real plasticity:** `es-grow-patch3` grew from 8 to 58 synapses (`14.1` `in->out`, `32.0` `in->hid`, `5.4` `hid->hid`, `5.2` `hid->out`, `0.9` motor feedback; `11.4` hidden). It climbed about 1.8 times faster in episodes than `es-hebb-patch3` (`733` at gen 200 against `326`), reaching `935.8` (`rank0` `1,013.0`) with 66 times fewer weights. Ablation on `genomes-best.npz` showed `rigl_off = 935.5` (evolution raised `theta_grow` from `0.25` to `0.80`, turning lifetime RigL off), `oja_off = 937.7`, `noise_off = 919.4` (`616.0` on `water-64-v2`), and `no_hebb_drive = 534.5`. So three-factor `A` to `E` Hebbian plasticity drives the `+365` food gain, while `es-hebb-patch3` settled into a static solver (`1,078.8` against `1,023.0` OFF).
- **Generalist mixed brain:** `es-grow-mixed3` (48 synapses, 10 hidden) transferred better to unseen `water-64-v2` (`622.1`, `rank0` `695.5`) than specialist `es-grow-patch3` (`571.5`). It also scored `452.5` on `food-v1`, `500.8` on `water-v3`, `96.0` on `flip-v1`, and `77.4` on `cue-rand-v1` (3 times 600-gen `es-cuerand-fresh`, though still static on `cue-rand-v1` without spatial weight sharing).

#### Evolved translation-invariant plastic retina and mid-life reversal learning (2026-12-02)

To solve the 81-pixel spatial non-sharing bottleneck without hardcoding valence rules, the project added an optional 4-weight evolved plastic retina (`GROW_RETINA = False`, `--grow-retina`, `retina_off`) to `GrowingBrain`. Each grid cell gives four local channels (`[food, food * cue, food * (2 * cue^2 - 1), water]`) projected through one shared weight vector `ret_w` (`tanh(u @ ret_w)`). A local three-factor rule updates `ret_w` from `M(t)` and the center-cell eligibility trace `ret_e`, with all starting weights and signs (`ret_w0`, `ret_a`, `ret_b`, `ret_eta`, `ret_trace`, `ret_decay`) evolved from scratch.

A 2 by 2 matrix of 600-generation runs (`growing`, `H_max = 32`, `--crossover-rate 0.5`, seed 0) tested mid-life reversal pressure with and without `--grow-retina`. `revmix` mixes 5 arenas including `reversal-cue-v1` and `reversal-flip-v1`, while `revcue` trains on `reversal-cue-v1` alone. All scores use held-out seeds `0..31` and top-8 elites via `experiments/test_plasticity_dropin.py` and `experiments/ablate_phasic_stdp.py`:

| Run | `reversal-cue-v1` total (`pre` / `post`) | `freeze_at_200` `post` | `post` ratio (`live / freeze`) | `post_poison_frac` (`live` against `freeze`) | Unseen `cue-rand-v1` (`live` / `off`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `es-grow-revmix-ctrl-s0` (best, no retina) | 74.7 (71.7 / 3.0) | 2.9 | 1.04x | 0.707 against 0.717 | — |
| `es-grow-revmix-retina-s0` (best, +retina) | 79.2 (76.3 / 3.0) | 3.1 | 0.95x | 0.704 against 0.696 | 84.6 / 62.8 (`retina_off` 75.4) |
| `es-grow-revcue-ctrl-s0` (no retina) | 105.2 (86.0 / 19.2) | 10.8 | 1.78x | 0.405 against 0.521 | 71.6 / 102.2 |
| `es-grow-revcue-retina-s0` (+retina) | **161.8** (107.9 / **53.9**; `rank0` **199.2**) | 15.9 | **3.39x** | **0.390** against 0.632 | **109.4** / 29.1 (`rank0` **148.1**; `retina_off` 46.1) |

Key findings:

- **First causally proven online mid-life reversal learning:** In `es-grow-revcue-retina-s0`, `live` and `freeze_at_200` share the exact same pre-reversal trajectory (`107.9` food, `25.4%` alive at step 200). After the step-200 rule inversion, live plasticity raised post-reversal food by `3.39` times (`53.9` against `15.9`). It also doubled post-reversal survival (`27.9` against `14.6` steps) and dropped `post_poison_frac` by `24.2` percentage points (`0.632 -> 0.390`).
- **Both pressure and spatial weight sharing matter:** In 5-arena `revmix`, non-cue navigation dominated fitness (`revmix-retina` hit `3.62%` peak share, `patch-v3 = 1,019.7`, `water-v3 = 932.2`, unseen `water-64-v2 = 817.2`, with `-62.3` `retina_off` on `food-v1`), so evolution kept slow `ret_eta = 0.016`. Under 100% reversal pressure (`revcue`), evolution raised `ret_eta` 31 times to `0.50` (`ret_trace = 0.15`, `ret_decay = 0.024`). Without the retina, `revcue-ctrl` achieved weaker reversal (`19.2` against `10.8`) and failed zero-shot transfer to unseen `cue-rand-v1` (`71.6` live against `102.2` off). With the retina, `revcue-retina` transferred zero-shot to unseen `cue-rand-v1` (`109.4` live against `46.1` `retina_off` and `29.1` `learning_off`).

### Metrics

- Difficulty level, active network size (mean and spread), mean energy, mean lifespan, and population size.

## Known risks

- A difficulty that goes up too fast can kill the population. JaxLife resets only when zero agents are alive (`ONLY_RESET_WHEN_NO_AGENTS`).
- If the size cost is too high, networks stay small. If the cost is too low, size has no effect.
- Hebbian weights without bounds can diverge.
- With zero weights and one shared rule, hidden neurons stay identical and some may never become active.
- One scalar global signal assigns credit slowly, and more slowly as the network grows. Several modulators or random feedback signals can help.
- Evolution can find static solvers: inherited weights that do the task, with plasticity that adds nothing. Always compare a score with plasticity off.

## Next steps

1. Stop the population cycles. Done on 2026-12-01 with 0.1% food decay and 4 food items for each step. See "Results with food decay". Since 2026-12-01, a restart after an extinction also uses evolved agents.
2. Get a stage 0 checkpoint that passes the graduation test. Done on 2026-12-01 with direct selection in the arena (skill 1.5). The checkpoint is a static solver: learning adds nothing. See "Direct selection in the arena".
3. Add the transplant option, then stage 1. The code has the leaky neurons and recurrent connections since 2026-12-01.
4. Change the status to `proposed`, and write the chosen options as decisions.
