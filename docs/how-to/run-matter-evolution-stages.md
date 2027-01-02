---
type: How-To
title: "How to run matter evolution stages"
description: "Shows how to smoke-test, run, and read the matter evolution stages and the Gate 5 speed check."
status: active
tags:
  - matter
  - evolution
  - stages
  - gate-5
generated:
  by: human+agent
  at: "2027-01-02T10:05:02Z"
stale_after: "2027-06-30"
---

# How to run matter evolution stages

Each stage evolves plastic `GrowingBrain` genomes in the 3D material world.
Stage 1 teaches foraging.
Later stages add change, tool use, building, step-up building, and communication.
Read [How to use the physics sandbox](use-the-physics-sandbox.md) to inspect a world in a browser.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.
- Use the CPU for smoke runs. For a GPU, [build with CUDA](../../README.md#cuda-physics) and pass `--device cuda`.

## Check the gates before training

[ADR 0012](../adr/0012-material-world.md) puts environment complexity before agent training.
[ADR 0013](../adr/0013-matter-evolution-curriculum.md) opens each curriculum stage only after its world physics gates pass.
Run the world health, speed, and relevant scripted-agent gates in the gate section of this guide.
Check the full results against the pass bars in those ADRs, not the smoke results.
Gate 5 requires 600 generations in at most 20 minutes on an RTX 5080 at the specified workload.

For a new task, check that the scripted agent gains from the behavior that evolution must discover.
For example, Stage 3 needs a working interaction chain, Stage 4 needs building to pay, and communication needs an oracle-against-mute check.
If a gate fails, improve the environment or task before more training.
Smoke runs and diagnostic runs can help find defects, but they do not establish that a stage passes.

## Smoke-test a stage on the CPU

1. Run the Stage 1 smoke check:

   ```bash
   .venv/bin/python experiments/evolve/stage1.py --smoke --no-write
   ```

2. Check that the script completes both generations.
3. Expect `stage1_pass` to stay `null`. The default check skips the learning control.

A smoke run checks the pipeline. Use a full run to measure learning.
Stage 2, Stage 3, Stage 4, Step-Up, and Comm each accept `--smoke` and `--no-write` too.
Pass `--no-write` to print results without files.
Omit `--no-write` to write the result files.

## Run a stage

1. Pick the stage file from the stage table.
2. Run the file with a new `--out-dir` for each run.
3. Read `summary.json` when the run ends.

```bash
.venv/bin/python experiments/evolve/stage1.py --out-dir runs/stage1-run2
```

```bash
timeout 30m .venv/bin/python experiments/evolve/stage1.py --device cuda --out-dir runs/stage1-gpu1
```

[ADR 0013](../adr/0013-matter-evolution-curriculum.md) requires one local GPU job at a time, under `timeout`.
The example uses a 30-minute timeout. Choose a duration that fits your run and GPU budget.

## Stage progression

| Stage | Script | Task | Extra flags |
| :--- | :--- | :--- | :--- |
| Stage 1 | `experiments/evolve/stage1.py` | Forage in a seeded ecosystem world | None |
| Stage 2 | `experiments/evolve/stage2.py` | Forage as food values change | `--food-interval`, `--extra-food-density` |
| Stage 3 | `experiments/evolve/stage3.py` | Dig, flood, and irrigate in solo depth worlds | `--init-genome` |
| Stage 4 dam gate task | `experiments/evolve/stage4.py` | Build a dam in solo rotated worlds | `--breach-width`, `--bricks`, `--inventory-size`, `--init-genome` |
| Stage 4 Step-Up | `experiments/evolve/stage4_stepup.py` | Climb a ledge by placing a brick | `--ledge-height`, `--bricks`, `--inventory-size`, `--init-genome` |
| Comm | `experiments/evolve/comm.py` | Listen or co-evolve a signal meaning | `--mode`, `--trials`, `--choice-weight`, `--val-seeds`, `--init-genome` |

In new Stage 1 and Stage 2 ecosystem runs, eating a plant costs 1 energy plus the usual action and life costs.
Eating a plant stops it from producing more fruit.
The bite gives no food credit and adds no toxicity. The minimum reserve is zero.

Each fruit that reaches age 80 leaves one seed in its cell. Eating the fruit first prevents that seed.
Stage 1 keeps seeds at 40 energy and fruit at 60.

Earlier Stage 1 runs used the catalog value of 20 for plants.
Their scores do not compare directly with new ones.
Use `--init-population` to carry the genomes into the new task without the old scores.

All stages accept `--init-genome FILE`.
Pass `best_genome.npz` or `last_genome.npz` from the prior stage.
Slot 0 then starts from that genome.
The script fills the rest of the population with mutated children.
To keep the full population, see [Continue evolution](#continue-evolution).

```bash
.venv/bin/python experiments/evolve/stage2.py --init-genome runs/stage1-run1/best_genome.npz --out-dir runs/stage2-run2
```

Comm accepts `--mode listener` or `--mode coev`.
The default mode is `listener`.
Comm defaults differ from the other stages.
Comm uses `--steps 60`, `--trials 6`, `--physics-ticks 1`, and `--grid 16 10 16`.
The fruit has no odor, and rock screens hide it from the doorways.
The scout can only signal. It cannot move or use its hands, because its noise or its body could also show the food side.
Thus the listener gets the food side only from the signal.
The first chamber that the listener enters decides the trial. A wrong choice ends the trial without food.
`--choice-weight` adds 20 fitness for each correct choice. One fruit adds 60.
Comm writes to `runs/comm-c1a-listener` in listener mode.
Comm writes to `runs/comm-c1b-coev` in coev mode.

Pass `--out-dir` to choose a different folder.

## Common flags

The first table shows the Stage 1 defaults of the shared flags. Other stages change some defaults.
Comm has no `--agents-per-world`. The second table shows flags that only Stage 1 has, unless a row says otherwise.
Run `--help` on the stage file for the full list.

| Flag | Stage 1 default | Meaning |
| :--- | :--- | :--- |
| `--device` | `cpu` | Run on the CPU, `cuda`, or a specific GPU such as `cuda:1` |
| `--init-genome` | off | Build the population from one genome |
| `--init-population` | off | Start a new task with all saved genomes |
| `--resume-population` | off | Continue the saved population with its selection history |
| `--pop` | `64` | Genomes in each generation |
| `--agents-per-world` | `4` | Genomes that share one world per seed |
| `--elites` | `8` | Unchanged genomes kept per generation |
| `--mut-std` | `0.05` | Mutation noise size |
| `--seeds` | `4` | Training seeds for each genome |
| `--eval-seeds` | `4` | Held-out seeds for each eval |
| `--eval-every` | `10` | Generations between evals |
| `--steps` | `4000` | Agent steps per episode |
| `--physics-ticks` | `1` | Physics ticks per agent step |
| `--fluid-flow` | off | Use [ADR 0020](../adr/0020-fluid-flow.md) face flow for training, baselines, and evaluation |
| `--grid X Y Z` | `32 16 32` | Grid size |
| `--gens` | `60` | Total generations, including any completed before a resume |
| `--seed` | `0` | Master seed |
| `--survival-weight` | `0.05` | Weight of the survival term in fitness |
| `--out-dir` | `runs/stage1` | Result folder |
| `--smoke` | off | Short check with a small population |
| `--no-write` | off | Print results and write no files |

### Stage 1 flags

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--environment` | `ecosystem` | Environment type, or a comma list that world seeds cycle through ([ADR 0024](../adr/0024-environment-types-and-extended-worlds.md)) |
| `--region-side` | `16` | Width in cells of each `patchwork` region; 8 or more |
| `--region-biomes` | all | Comma list of biomes that `patchwork` regions draw from |
| `--spawn` | `spread` | Space starts along the safe site list, group them (`cluster`), or sample them (`random`) |
| `--selection` | `generation` | `generation` sorts by the fitness of each generation; `memory` uses rank scores, a fitness memory for elites, and random placement ([ADR 0026](../adr/0026-selection-under-noisy-fitness.md)) |
| `--lcb-weight` | `0.15` | Uncertainty penalty `mean - w/sqrt(count)` for `--selection memory` elites (`0` disables) |
| `--holdout-seeds` | `0`, or `8` with `--selection memory` | Holdout worlds evaluated once on the winning checkpoint after selection ends. No selection step reads this score. Stage 2 has it too, with default `0` |
| `--holdout-every-eval` | off | Score holdout worlds on each fresh validation checkpoint instead of only at the end |
| `--with-knockout` | off | Also evaluate `learning_off` controls during validation and holdout (required for `stage1_pass`) |
| `--eval-mode` | `clone` | `clone` tiles the candidate across groups; `shared` evaluates the full population together in one world per seed |
| `--eval-grid X Y Z` | same as `--grid` | Grid size for `--eval-mode shared` |
| `--vision-rays` | off | 27 forward rays replace the pooled far cells. Stage 2 has it too |
| `--vision-range` | `24` | Ray length in cells. Stage 2 has it too |
| `--eat-cost` | `BodyConfig` value | Energy for each eat choice. Stage 2 has it too |
| `--inherit-decay` | as in the starting file, else off | Synapse and retina weights decay toward their inherited values and not toward zero. Stage 2 has it too |
| `--retina-channels` | `2` | Output channels of the retina |
| `--evolve-retina` | off | Mutation can add, delete, and tune retina channels |
| `--retina-init-channels` | `2` | Active channels at the start with `--evolve-retina` |
| `--salience-far-heads` | `0` | Attention heads over the 27 far slots; `0` disables |
| `--salience-near-heads` | `0` | Attention heads over the 27 near slots; `0` disables |
| `--no-salience-far-rays` | on without `--vision-rays` | Read the far slots as patch cells and not as rays |
| `--init-conns` | `16` or all with `--plastic-layers` | Active readout connections to the outputs in a new genome |
| `--td-value` | saved setting or off | Learn from reward prediction errors and include action costs |
| `--plastic-layers` | saved setting or off | Adapt camera filters, projection and hidden layers during a life |
| `--architecture` | as in the starting file, else `growing` | Brain of a new population. Every stage has it |
| `--input-rules` | as in the starting file, else off | Give each neuron a separate learning rule for each kind of input. Stage 2 has it too |
| `--mutation-effect` | `0` | Limit on how far mutation noise can move the actions of a child; `0` disables. Stage 2 has it too |
| `--initial-energy` | `BodyConfig` value | Energy of each agent at the start of an episode |
| `--extra-food-density` | `0` | Extra food cells on dry ground per interior column. Scores with it do not compare with scores without it |
| `--food-weight` | `1` | With `0`, survival counts as a fraction of `--steps`. Memory selection accepts `0` or `1` |
| `--neuron-cost` | `0` | Cost per active memory slot. Memory selection needs `0` |
| `--mut-add-conn`, `--mut-del-conn`, `--mut-add-neuron`, `--mut-del-neuron` | brain config values | Chance of each structural mutation |
| `--finalists`, `--finalist-seeds` | `0` | Compare the elites and the best children with the champion on new worlds |
| `--paired-gate` | off | Compare all genomes with the champion on the training worlds, with no second round |
| `--champ-se-gate` | `2.5` | Paired t value that a challenger needs to replace the champion |
| `--min-swap-worlds` | `96` | Worlds that a challenger needs to replace the champion. Very strong evidence needs fewer |
| `--checkpoint-metric` | `alive` for memory selection with zero food weight, else `food` | Validation score |
| `--eval-groups` | `--pop` / `--agents-per-world` | Copies of each world in `clone` validation. `1` is faster and noisier, so do not use it to judge `stage1_pass` |
| `--skip-baselines` | off | Skip the random, blind, and scripted baselines. Cannot be used with `--with-knockout` |

### Rank Stage 1 genomes by survival

To give credit for every step alive, even if an agent never eats, run Stage 1 with these options.

```bash
.venv/bin/python experiments/evolve/stage1.py --selection memory --food-weight 0 --survival-weight 1 \
  --out-dir runs/stage1-survival
```

For each seed, memory selection ranks genomes by `survival_weight * alive_steps / steps`.
Use a finite, positive `--survival-weight` and keep `--neuron-cost 0`.
The runner still shuffles placement and keeps rank scores for elites.

In this mode, `--checkpoint-metric` defaults to `alive`. The highest `eval_alive_frac` wins.
The final line shows this fraction and `holdout_alive_frac` when available.
With `--eval-mode shared`, `eval_competitive_rank` also measures survival.
Pass `--checkpoint-metric food` to choose by food gain without changing training ranks.
To switch an existing population to survival, use [`--init-population`](#continue-evolution) to start with fresh scores.

### Protect the champion

By default, one lucky generation can replace the best genome.
With `--paired-gate` or `--finalists`, the champion keeps its place until a challenger beats it on the same worlds over many generations.
Both options need `--selection generation` and refuse `--resume-population`, because the saved population does not hold the evidence.

With `--elites 1`, only the champion stays for the next generation.
A challenger needs enough worlds to win in one generation.
Use at least 16 worlds, or the value of `--min-swap-worlds` if it is smaller.
Set `--seeds` for `--paired-gate` and `--finalist-seeds` for `--finalists`.
To let a challenger collect evidence over several generations, keep at least two elites.

### Keep inherited weights

A run with `--inherit-decay` saves the option in the brain config of each checkpoint.
Later stages and the viewer then use it without the flag.
To turn it off for a saved genome or population, pass `--no-inherit-decay`.
A resumed run keeps the saved setting and refuses a different one.
The option needs floating-point weights and fixed wiring during each life.

### Credit earlier actions

For a new growing brain in Stage 1 or 2, pass `--td-value --plastic-layers` to use both options.
You can also use either option alone.
The world still scores food with the same metric.

- `--td-value` uses the [error in a prediction of future reward](../explanation/agent-loop-and-learning.md#delayed-reward).
  The signal includes the cost of the last action. A missed bite costs the value of `--eat-cost`.
- `--plastic-layers` needs the input projection. A new 256-wide brain starts with 3,328 links to its 13 actions.
  Stage 1 accepts `--init-conns` to set a different count.
  The brain stores a weight change and a trace for each connection in the projection and hidden layers.
  Each agent needs about 1.1 MiB more memory for these two arrays with the default shapes.

Use `--no-td-value` or `--no-plastic-layers` to disable an option when you start from a saved brain.
Starting from a checkpoint keeps its wiring. A resumed run keeps both saved settings.

### Train movement and interaction together

Use the joint trainer to fit one policy for both agents in each ecosystem.
The growing brain keeps its inherited genome and learns during life.
Its recurrent state receives the previous motor command.
It scores moves together with the actions it could take at nearby cells.

The trainer updates turning, movement, jumping, aim, interaction, and sound together after each batch.
The reward on each step is the change in energy, including costs and the step that kills an agent.
The default discount factor is `0.99`.

Run the following commands from the repository root.
Use a new output directory for each stage.
Omit `--device cuda` to use the CPU.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.train \
  --device cuda --stage 1 --seed 20263100 --out runs/joint-stage1
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.train \
  --device cuda --stage 2 --seed 20263996 --start runs/joint-stage1/b14 --out runs/joint-stage2
```

Stage 1 starts with a new brain unless you pass a projected growing genome with `--start`.
A genome file starts new action values.
A checkpoint directory transfers both `body.npz` and `values.npz`.

The joint Stage 1 trainer keeps the original color memory by default.
In Stage 2, each agent learns an energy estimate for each action and sensory cue during its life.
It compares outcomes with similar movements without an interaction.
The agent remembers the color, physical state, and density of what it consumed.
It learns separate estimates for missed bites and uses movement outcomes to predict which cell it can reach.

The agent uses these estimates when it chooses both movement and interaction.
The batch fit accounts for the estimate at the current and next decisions to count each energy change once.
Each new life starts with empty tables.
The checkpoint saves the learning rate and the action weights.

Use `--lifetime-rate` to set how much of each prediction error the agent learns from an observation.
Choose a value greater than zero and at most one.
The joint trainer uses the saved rate unless you supply this option.
Without a saved rate, Stage 2 uses `0.8`. You can also set a rate in Stage 1.

When you transfer a policy, the fit keeps the starting weights for choices it has no data for.
Use `--transfer-ridge` to change how strongly the fit favors the starting weights.
The default is `0.05`. A value of `0` uses the same fit as a new policy.

Each stage collects its own experience.
Each plant costs one energy unit in both stages.
Stage 2 swaps seed and fruit values every 100 steps.

Each command runs 14 batches of 64 worlds, with two agents per world.
The first six batches use standard food density.
The next eight add `0.05` to food density.
Use `--extra-food-density 0` to keep the usual food supply.

Both `foraging.train` and `foraging.evolve` use `--habitat ecosystem` by default.
The separate [Stage 1 script](#stage-1-flags) calls this option `--environment`.
Pass `--habitat groves` for one habitat or `--habitat groves,valleys` for a mix.
The world seed modulo the list length chooses the entry, starting at zero.
In this mix, even seeds use `groves` and odd seeds use `valleys`.

Repeat a name to give it more weight.
Keep the same list when you continue training on that mix.
See [Compare habitats](#compare-habitats) for a test of one checkpoint across layouts.

Choose starting positions with `--spawn` in either trainer or the comparison.

| Layout | How Sim places a pair |
| :--- | :--- |
| `spread` (default) | Use the first and last safe sites. The agents can start beyond hearing range. |
| `cluster` | Choose a site from the world seed and place the other agent nearby. |
| `random` | Draw two distinct safe sites uniformly from the world seed. Distance varies across worlds. |

Read `history.jsonl` for changes in action weights and validation scores.
The final checkpoint plays 256 separate holdout worlds per food density.
Open the `standard` or `rich` recording in the training viewer.

To inspect the first three worlds, open `trace.npz` in that directory.
Use `fields` to find `alive` in `frames`. Keep steps where the agent started alive.
This includes its last step and skips any padding.

When either trainer evaluates a mix, it adds the first world from each habitat missing from those traces.
Match the `habitats` and `seeds` arrays by row in `trace.npz`.
For a single habitat the trace has no `habitats` array.

For a mix, look for `by-habitat.json` next to `scores.npz` in each validation or holdout directory.
For example, `groves.worlds` counts the worlds in `groves` and `groves.scores` gives their results.
A habitat with zero worlds has `null` scores.
Validation still gives each world equal weight within a food density.

### Evolve a pair of foragers

Start with the [joint Stage 2 checkpoint](#train-movement-and-interaction-together).
Use the same command to continue from a checkpoint that already has call or movement weights.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.evolve \
  --device cuda --start runs/joint-stage2/b14 --out runs/pairs --generations 96 --seed 20267481
```

Two agents share the inherited policy.
Each agent keeps its own brain state and learns from its own energy changes.
The policy can use recent movement and the predicted outcome of each move to adjust steering, jumps, and interactions.

It can send either sign or stay silent.
The other agent can hear the call and its direction at the next decision if both agents live and stay in range.
The `--explore` value sets the base probability of a random choice for movement and for interaction.
Mutations explore the choice of calls.

Add `--context` to let each agent use its own estimates for nearby objects and the object it carries.
A cue combines color, physical state, and density.
An agent can use the outcome of one action to guide another action on a similar object.
It remembers the estimate even when a full energy reserve limits the immediate gain.

The agent tracks how often it gains energy over short and long periods.
These histories, recent movement, and object estimates can affect the choice of call.
They can also affect how the agent steers when it hears a call from a given direction.
Each agent keeps its own history.
New context weights start at zero. A checkpoint keeps these weights when you omit `--context`.

Use `--blocks` to choose which weights can mutate each generation.
For example, `--blocks send listen tools motion` repeats a cycle of four generations.
Only the active group changes its weights and mutation variances.

| Group | Weights that can change |
| --- | --- |
| `send` | Choice of call or silence |
| `listen` | Responses to calls in steering and, with `valuation`, interactions |
| `speech` | Both `send` and `listen` |
| `tools` | Interactions with objects |
| `motion` | Movement, turning, and jumps |
| `senses` | Movement scores from local readings at possible landing cells |
| `sight` | Movement scores from locations that match remembered colors |
| `valuation` | How the body's condition affects the value of each predicted interaction |
| `explore` | Separate probabilities for random movement and random interaction |
| `places` | Movement and turning from personal memories of energy gains and losses |
| `health` | How a health deficit affects decisions |
| `all` | All groups together (default) |

Use `--blocks senses` to add 60 movement weights. You can omit `--context`.
The agent compares each visible landing cell with its current cell.
Its energy, health, temperature, and oxygen affect how it weighs local readings and learned cue values.
It scales each difference by the estimated chance of reaching that cell.
Hidden cells and cells outside the local view contribute zero.

New weights start at zero. The `all` group updates them only if the policy already has them.
Use `--blocks senses motion` to alternate between the two sets of movement weights.

Use `--blocks sight send listen` to let an agent use its own memories in the forward camera.
This option includes the local readings from `senses`.
Each agent chooses up to two distinct colors from its past interactions.
It gives priority to the largest estimated energy changes of either sign.
It uses the most recent estimate to break a tie.

The camera reports the nearest visible match for each color in each sector.
Two objects of the same color can have different effects.

The `sight` group changes how these observations affect movement and turning.
The `send` and `listen` groups change how the same observations affect calls and steering in response to calls.
The ordinary camera features stay available.
A checkpoint keeps the new weights even when you omit `sight` in a later run.

Use `--camera-prior` with `sight` or a checkpoint with camera weights to learn one initial color.
The trainer first runs the current policy for `--duration` steps on the first training worlds.
For each body, it reads the two colors and signed effects that the camera would use next.
It limits the contribution of each body and gives zero weight to a missing observation.
It keeps the color with the strongest average effect of either sign.

The training estimate can replace the weaker camera query.
The agent's own memory of the same color takes priority, even for a zero effect.
Each agent starts with empty personal tables for interactions and movement.
A checkpoint keeps the training estimate on later runs.

Use `--blocks valuation listen` to let each agent adjust interaction scores for its own condition and recent calls.
This option includes the local readings from `senses`.
The agent estimates how much energy it could gain and how much of that gain its reserve could hold.
The `valuation` group uses the agent's energy, health, and recent gains to weigh these estimates.

The `listen` group uses the sign and strength of current and recent calls.
It can change the score of each interaction and use past results for objects that the agent recognizes.
The costs of actions and the reward calculation stay the same.

Use `--blocks explore motion tools` to evolve when an agent tries a random action.
Each agent uses its energy, health, load, recent movement, recent energy changes, and any call it hears.
It also compares its two highest scores for movement and then for interaction at the chosen move.
The two sets of weights adjust the odds of a random choice separately.
The call choice still uses the highest score.

The new weights start at zero and preserve the base probability.
A checkpoint keeps the weights when you omit the group.
With `--explore 0` the agent always chooses the highest scores.
With `--explore 1` it always samples both movement and interaction.
Both settings keep lifetime learning active.

Use `--blocks places` to add place memory. This option is off by default.
Each agent starts with an empty memory and learns from its own signed energy change on each step, including costs.
Each of its 12 entries pairs a gain or loss with the position at the end of that step.
The agent tracks the relative positions from its actual movement along x and z.

The agent can weigh each memory by age, distance, and its current energy.
It gets no map, calendar, or preset route. Different heights in one column count as the same place.
A past gain does not tell the agent whether food remains there.

The 16 place weights start at zero. Use `--blocks places motion listen` to train these groups in turn.
Checkpoints keep the weights in `values.npz` under `place_weights`.
The default `all` group can update existing place weights. It does not add them to an older policy.

The trainer collects snapshots from ordinary lives in standard and rich ecosystems.
Each snapshot includes the world, both memories, random streams, and the clock for food values.
The trainer samples across reserve levels and keeps lives with one survivor.
Candidates start from the same snapshots.
Each round compares candidates with the current policy.
Later rounds compare fewer candidates on more starts.

Use `--blocks health` to train responses to injury.
Even if many agents lose health during a life, injuries can affect only a small share of their decisions.
An ordinary sample of snapshots can miss these decisions.

Only existing weights that multiply the fraction of health missing can change in this group.
They affect movement, interaction and, where available, local sensing, valuation and exploration.
At full health, these terms are zero. With the same inputs, memory and random draw, the decision stays the same.
The world, inputs and reward stay the same. Each agent still learns from its own signed change in energy.

In `health` rounds, regular snapshots with at least one injured living agent share half the sampling weight equally.
The trainer gives the other half to all regular snapshots in the usual proportions.
A snapshot with an injured agent can receive weight from both parts.
If no snapshot qualifies, the trainer keeps the usual weights.
In `history.jsonl`, `injured_starts` counts the available snapshots with injuries for each food density.

Use `--listen-at-receipt` to include extra snapshots in the `listen` rounds.
In each `--stride` interval, the trainer saves the first step when either agent hears a call.
It saves the state before either agent acts on that step.
It omits a duplicate if the call arrives at the start of the interval.

The trainer gives the extra snapshots half the sampling weight and the regular snapshots the other half.
It draws without replacement when enough snapshots exist for all rounds.
If no extra snapshots exist, the trainer uses only regular snapshots.
Each `receipts` entry in `history.jsonl` gives the number of extra snapshots available in each food density.
Validation and holdout still start at birth.

Use `--selection` to choose how the trainer ranks the population in each round.
Both modes give each agent the same signed reward on each step, including the step when it dies.
The reward equals energy after the step minus energy before it.

- `return` (default) sums the discounted energy changes of both agents.
- `live-reserve` uses the same calculation but sets each dead agent's reserve to zero for scoring.
  If an agent dies with energy left, the trainer subtracts that amount at the discount for the step of death.
  For example, at a discount of `0.5`, death on the second step with `20` energy lowers the score by `10`.
  The two scores agree if no agent dies with energy left.

The trainer updates the weights toward finalists that beat the current policy in the last round.
If no finalist beats it, the trainer keeps the current weights.

Read `history.jsonl` to find the best generation, including generation zero.
Validation starts each pair at birth.
The trainer chooses the highest mean reserve after the first food change, with equal weight for each food density.
It divides by the maximum possible reserve over those steps and counts dead agents as zero.
The winner plays separate holdout worlds once.
Use `--holdout-worlds 0` to defer that check.

Open the winning recording in the training viewer to follow each agent's calls, meals, and energy.
In `scores.npz`, `plant_losses` counts plants that agents ate or destroyed by digging.
`plant_pushes` counts plants that agents moved.
The summary gives rates per 1,000 live steps.
The fraction `mutual` counts worlds in which each agent heard at least one call.
That fraction alone cannot show whether a call helped either agent.

### Compare calls on holdout worlds

Use `--holdout-worlds 0` during evolution to save the holdout worlds for this comparison.
Choose the checkpoint from `validation.generation` in `runs/pairs/summary.json`.
Replace `g0096` with that generation directory.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.compare \
  --device cuda --start runs/pairs/g0096 --baseline runs/joint-stage2/b14 --out runs/pair-comparison
```

The comparison starts at world seed 31000 by default.
If you used the first 256 worlds during development, add `--holdout-offset 256 --holdout-worlds 512`.
This compares the checkpoint on seeds 31256 through 31767.
Each world keeps its original physics key, including in the viewer.
Choose the checkpoint before you check those worlds.

Each policy starts in the same worlds with the same random keys at each food density.
`deaf` blocks hearing but permits calls and their costs.
`mute` also stops calls.
`reverse` reverses the direction of received calls, and `invert` changes their sign.
The optional `--baseline` runs a second checkpoint unchanged.

Add `--policies-only` to run only the live pair and any baseline.
This option saves the actions of each policy in its own recording.
In the viewer, load the same world number from `standard/live` and `standard/baseline` to compare their paths.
The agents still learn and can use any calls their policy supports.
With `--baseline`, read `live_minus.baseline` for the paired difference. Without a baseline, `live_minus` is empty.

If `--start` has no voice weights, use `--policies-only` or `--baseline`.
You cannot combine `--policies-only` with `--mismatched` or `--replies`.
A comparison of whole policies alone cannot show whether hearing helped.

Add `--partner runs/other-pairs/g0096` to put `--start` in slot 0 and the other checkpoint in slot 1.
Swap the two paths and use a new output directory to check both starting positions.
Both agents act, learn from their own outcomes, and use the same call controls.
The baseline still uses two copies of its own checkpoint.

Both partners need voice weights, the same inherited genome, fitted action weights, and lifetime learning rate.
Their optional feedback, response, exploration, and place weights must match in shape and presence.
The evolved weights can differ between partners.
The command rejects unknown arrays in `values.npz` during a mixed comparison.

Add `--mismatched` to test whether hearing the current partner helps more than hearing an unrelated pair.
This option needs a checkpoint with voice weights.
Each donor uses the same habitat, starting layout, policies, food density, and interval as its holdout world.
The donor's seed gives it a separate map and initial positions.
Each listener hears what the corresponding donor heard at that step, then silence after the donor dies.
The listeners still move, learn, and pay for their own calls.

A listener can hear a donor call even when its actual partner is out of range.
The same offset applies to the separate sequence of donor worlds.
Check `donor_seeds` and `donor_keys` in `pairing.npz` to match each donor to its holdout row.

Read `live_minus` in the comparison's `summary.json` for the live score minus each control score.
For example, a positive `meals` difference against `deaf` means that agents ate more when they could hear.
`both_fed` gives the fraction of worlds where both agents ate.

`shorter_life` gives the average number of steps that both agents started alive.
It includes the step when an agent dies.
`both_finished` gives the fraction of worlds where both agents survived the last step.
Both measures include agents that never ate.
A `both_finished` difference of 0.05 means that the live pair's completion rate was 5 percentage points higher.

Each `ci95` gives a 95% bootstrap interval for one difference.
Each draw keeps both agents and all policies together for each world seed.
Open `standard/live` or `rich/live` in the viewer to inspect the live pair.

### Change the grid and the seasons

The two-agent commands `foraging.train`, `foraging.evolve`, and `foraging.compare` accept the same world options.
The default grid is 32 × 16 × 32 with constant sunlight.
Use `--grid 64 16 64` to give both agents one continuous world with four times the floor area.
The middle number is the height. Use even dimensions.
The evaluator reduces the number of worlds in each batch as the grid grows.

Set `--season-steps 960` for a year of 960 agent steps. Each year, winter moves across the map toward increasing x.
Sunlight at a site falls to one quarter of full strength and then recovers.
When the sun is too weak for growth, plants and seeds stop aging. Shade alone does not stop aging.
Fruit still decays to seed. Spring can bring new growth where plants or seeds remain.
The season does not add food or show the agents where to go.

Use `--spawn random` to vary the starting season. With `spread`, both agents can start near the winter edge.
Run for several years. The life pass runs every two physics ticks, so a one-step or two-step year can hide the change.
This example compares the same checkpoint and seeds for four years in each world.

```bash
for year in 0 960
do
  .venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.compare \
    --device cuda --start runs/pairs/g0096 --out "runs/valleys-year-$year" \
    --habitat valleys --spawn random --grid 64 16 64 --season-steps "$year" \
    --steps 3840 --interval 100 --holdout-worlds 32 --extra-food-density 0 --mismatched --replies
done
```

Use the **Light** overlay to inspect sunlight. Compare both sets of scores without another simulation.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.habitats \
  --vary season-steps runs/valleys-year-0 runs/valleys-year-960 --out runs/seasons.json
```

Check `standard.layouts_verified`. The command compares the reset keys and the initial layouts in the recordings.
A missing layout digest gives `false`. Different layouts stop the comparison.
Read `standard.vs_reference.960.live.reserve` for the change in living reserve.
Read `standard.vs_reference.960.live_minus.deaf.reserve` for the change in the effect of hearing.
Compare meals, time alive together, and living energy reserves on the same seeds.
The moving season also reduces average sunlight. A difference can reflect both the timing and the amount of light.
To check the effect of size, repeat the simulation on another grid and use new output directories.
Pass `--vary grid` and compare two directories with the same daylight cycle.
In `valleys`, the initial food supply scales with area. In `ecosystem`, the initial amount stays fixed.

### Train with wind and changes to the terrain

Start with a [pair of foragers](#evolve-a-pair-of-foragers) that has personal memory and call weights.
Use a new output directory.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/pairs/g0096 --out runs/winter \
  --generations 32 --worlds 12 --archive-worlds 4 --validation 64 --holdout 128
```

Two agents share each world for up to two years.
The default habitat is `wind_plain`. Crops and loose wood rise at most one cell from the flat ground.
Use `--compacted-soil` to give the ground the mass and hardness of rock. Loose wood stays movable.

On the plain, the default year has 320 steps. Cooling starts after the first quarter.
The temperature stays at its minimum for the middle quarter. Warming ends after the third quarter.

Use `--summer-steps 80` to give the agents 160 warm steps before cooling and keep the same 160 steps of cold.
For 160 warm steps and 140 steps of cold, use `--period 280 --summer-steps 90`.
By default, the daylight cycle lasts for the full year, including the extra warm steps.
Use `--daylight-period` to set a separate cycle in steps. Use zero to keep the sky light constant.

For hot days, set `--high` to the peak air temperature in degrees Celsius.
The air starts at `--low`, rises to the peak for the middle quarter, then cools.
With `--high`, the default night temperature is 20 degrees Celsius.

For three hot days during one regional daylight cycle, use these options with the seasonal trainer.

```text
--habitat valleys --period 320 --years 3 --daylight-period 960 --low 20 --high 30 --solar-peak 0.75
```

The solar input rises from zero to `--solar-peak` on the weather clock and falls to zero at night.
Sim multiplies it by the light that reaches each body.
Overhead materials and the regional daylight cycle affect this light.
At the water surface a body receives the light at that surface. Deeper water reduces the light.
Solar heat costs no energy and uses the same light field as plant growth.

By default, wind reverses each year. A solid block or loose soil can protect either agent downwind at the same height.
Use `--wind-turn-steps 10` for a quarter turn every 10 steps. The wind then reaches all four sides in 40 steps.
The map seed sets the initial direction, the time of the first turn, and the direction of rotation.
This clock continues through the change of year.

Each decision uses the current terrain. A block that falls or breaks can leave an agent exposed.
The energy values of fruit and seeds can change in spring and autumn.

New seasonal runs use `--heat-model exchange-v5`.
The [Sim heat update](https://github.com/SlyDucc/sim/pull/34) transfers heat between bodies and cells.
When two bodies occupy the same cell, both use the same air temperature before the transfer.

Each agent can sense local wind speed and direction relative to its body after the first step.
An older agent starts with zero weights for these inputs. Evolution can change the weights.
Wind speeds up the transfer in air. It does not lower the outdoor temperature.

Wind can pass around both ends of a barrier and over the top.
A single adjacent block in open air halves the wind speed. Wider and taller barriers give more protection.

A roof blocks vertical air exchange, but a draft can enter through an open side.
At 9 m/s or more, the draft replaces 75 percent of the air in one step. At 4.5 m/s, it replaces half that amount.
In a closed room, the wall material affects how fast heat escapes.

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--low` | `-30` | Minimum outdoor temperature in degrees Celsius on the plain |
| `--high` | Off | Peak air temperature in degrees Celsius for hot days |
| `--solar-peak` | `0` | Peak body temperature gain per step in full sunlight, in degrees Celsius |
| `--daylight-period` | Weather year | Steps per regional daylight cycle |
| `--wind-speed` | `9` | Outdoor wind speed in metres per second |
| `--wind-turn-steps` | `0` | Steps per quarter turn. Zero keeps the annual reversal |
| `--reach` | `3` | Distance in cells that a windbreak can protect on the plain |
| `--insulation` | `0.25` | Fraction of still air heat transfer blocked, from 0 to 1 |
| `--heat-per-energy` | `1` | Body temperature increase per unit of energy spent on heat |
| `--max-shiver` | `0.5` | Maximum energy per step for automatic shivering |
| `--max-active` | `0` | Maximum energy per step for voluntary heating |

Maintenance already uses energy. Shivering replaces part of the heat that the body loses.
Use a positive `--max-active` to let the policy spend more of its remaining energy on heat.

The agent uses its body, local wind, last energy change, and neural activity to choose its effort.
A new set of weights starts at zero effort. The agent can spend energy even in warm air.
Use `--max-shiver 0 --max-active 0` to keep only maintenance heat. Use `--heat-per-energy 0` to stop all three sources.

The viewer uses the heat model from the recording.
Use `--heat-model exchange-v4` to repeat the earlier transfer in agent order.
Use `--heat-model exchange-v3` for the earlier shivering rule that depends only on body temperature.

Use `--heat-model exchange-v2` to repeat the wind rule without air renewal under a roof.
Use `--heat-model exchange-v1` to repeat the original wind rule, which checks one line upwind.
Use `--heat-model legacy` to set the temperature of air and crops at each step.
The viewer uses the legacy rule for recordings without a heat model.

Each agent starts with an empty memory of earlier actions.
It compares the changes in its energy, health, and temperature with its predictions.
The initial rule uses only the energy difference to adjust the scores of earlier moves and interactions.
Evolution can change that rule. A dig or a placement gives no bonus. Digging costs energy.

Use `--credit-mode energy` for a rule that uses the signed change in energy on each step.
It can change the scores of the current action and earlier actions in the same life.
Use `--inventory-mask` to exclude a placement with empty hands or a pickup with a full inventory.
Use `--context-mutation 2` to vary one group of inputs or outputs in alternate offspring.

Use `--mobility-gain` to let a continuous agent slow down or stop in response to body and wind signals.
A full stop also cancels a jump. Slower movement keeps the jump height, aim and turn.
Use `--mobility-gain recenter` to adjust one new response when both parent and child always stop or always move at
full speed on the sampled inputs. The adjustment changes the child's bias. The parent keeps its weights.

Use `--mobility-gain maxout` for two movement scores. The higher score sets the speed, between zero and one.
Use `--mobility-gain sampled` to check the second score on recent inputs before you test the child.
If the speed stays the same on every input, the trainer tries new responses to a varying body or wind signal.
The trainer uses the same child slot. It keeps the other controls and the parent's weights.

Use `--heat-mutation` with a positive `--max-active` to let a child try a new heating response.
The trainer samples body and wind inputs from up to 256 live decisions on the most recent fresh training maps.
It draws one or two varying inputs and a range of effort from this sample. The child keeps the other controls.
The movement and heat changes share the existing child slots. Neither change uses a target action.

Use `--place-memory` to let each agent remember up to 12 energy changes and their relative positions.
The agent tracks these positions with its own horizontal displacement. It has no map of food locations.
Use `--handling-memory` to remember the site and age of the last successful release.
The agent tracks its own displacement in three dimensions. The memory stays at the release site if the item moves.

Use `--conditional-actions` to let body and nearby cell inputs affect interactions.
The response can differ between an empty and a full hand. One set of weights changes which interaction wins.
Another set can change the direction of that interaction without changing the movement or the interaction itself.

Use `--aim-mutations 2` to give two children a new set of direction scores for one random interaction each.
This option turns on `--conditional-actions`. Each child keeps the response to its senses and the difference
between an empty and a full hand. The mutation can change which direction wins even if the parent has
a strong preference for one direction.

These children use slots 4 and 6 in the existing group. More mutations use the next even slots in order.
Leave room at the end for two wiring changes if you use `--wiring-edits` and for a donor if you use
`--fresh-archive` without `--incumbent-parent`. The default is zero aim mutations.

New movement, memory and interaction inputs start with zero weights. A later run inherits the saved weights.
The weights can change across generations. The contents of each memory start empty at birth.

The trainer compares each child with the current parent on fresh maps.
The score averages energy over both lives and counts zero after death.
The archive keeps parents with different numbers of completed digs and placements on a separate set of maps.

Use `--fresh-archive` to keep different behaviors on the fresh maps and test a donor again in one child slot.
Use `--archive-worlds 0` without `--fresh-archive` to omit the archive.
Use `--score-from 240` to start the average after 240 steps. The agents still learn and spend energy from birth.

Read `validation.json` to compare checkpoints with generation zero.
By default, the checkpoint with the highest validation score plays the holdout maps once.
Open `runs/winter/winner` in **Training** to replay those lives.
Use `trace.json` to check the first agent's path, meals, and edits.

The examples in `history.jsonl` cycle through fresh map positions and both agents.
Read `trace.seed` and `trace.slot` to identify each example. The `first` field gives the first map in the batch.
The `placements` count excludes empty attempts and crops. A placement alone does not show that an agent learned to build.

For each new heat recording, `seasonal/live.npz` includes the `heat` array.
Its axes are world, step, agent, and field. The `heat_fields` list in `seasonal/manifest.json` gives the column order.
The summary reports mean totals per agent over a life.
Read `shiver_energy` for the automatic cost and `net_heat_loss_degrees` for the signed transfer to the environment.

For voluntary heating, `heating` records the effort and the actual cost. Read `active_energy` for the total cost.
The `winters` list gives the number of agents alive at thaw and the time in cover at peak cold.
For hot days, `heatwaves` gives the peak core temperature and the number of steps that exceed the safe temperature.

With solar heating, `solar` gives the input in full light and the absorbed heat in degrees per step.
Read `solar_fields` for the field names and `solar_gain_degrees` for the mean total absorbed per agent.
Add the solar gain to `generated_degrees` and subtract `net_heat_loss_degrees` for the change in body temperature.
These totals exclude rounding.

### Keep learning across seasonal maps

Use `--continual` to keep action and steering changes from all lives, including evaluation.
Each live step uses the change in energy after costs. Each new agent starts with empty private memory.
The trainer uses new maps for each generation and each evaluation.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/pairs/g0096 --out runs/continual \
  --continual --continuous --generations 40 --children 6 --worlds 24 \
  --validation 32 --holdout 96 --every 8 --wiring-edits 4
```

Read `online.jsonl` for the reserve of the policy that entered each map.
Each row gives the generation, phase, map seed, and one score for both partners together.
The agents learn on every live step. Maps in the same batch start from the same inherited weights.
The shared weights change after the batch.

Use `incoming_reserve` in `history.jsonl` to compare training batches before selection.
The field `online_reserve` gives the mean across all `online_maps` so far, including validation.
Read `online_final.online_reserve` in `summary.json` for the mean after the last test.
The stream describes the changing policy. Use `online_final.selection_reserve` for the last test alone.

The highest score after the `--margin` adjustment nominates a challenger if it beats the current parent.
The challenger takes one child slot for the next four generations. Both policies keep learning.
Each map gives one difference in reserve between the two policies. The nomination maps contribute no confirmation scores.

The challenger must win more than half of the later batches.
Its mean advantage must also exceed two standard errors across the later maps.
The trainer makes this decision once, after all four batches. An unfinished comparison keeps the current parent.
Use `--confirmation-batches` to change the count and `--confirmation-margin` to change the number of standard errors.

Each policy uses the average update across all agents, including agents that died and policies that lost.
Only columns with the same meaning across brains share changes.

Each body uses its full update during its life.
With `--consolidation inverse-sqrt`, the default for continual runs, the trainer scales the average change between batches.
It divides the new map count by the total map count through this batch.
The square root of that ratio gives the fraction of the change that each policy inherits.
For example, after 192 maps, the next 24 maps contribute a third of their average update.

Read `learning.fraction` and `learning.total_maps` to check each update.
This count includes earlier runs with a saved map count. The field `online_reserve` covers the current run only.
Use `--consolidation constant` for the full average update after every batch.
Add `--confirmation-batches 0` to repeat the earlier training method.

Read `confirmation.event` in `history.jsonl` to distinguish a nomination from a promotion.
Check `learning.steps` for the total number of live steps across all policies.
Validation and holdout scores have no role in promotion.
Open `runs/continual/final` to inspect the last evaluation. Start the next run from `runs/continual/final/after`.

Keep `stream.json` with the two weight files in the `after` directory. It stores the map count and next seed.
The next continual run starts its default ranges after the largest seed in the stream.
For older checkpoints without this file, choose new map ranges with `--train-start`, `--validation-start`,
and `--holdout-start`. Explicit ranges override the saved position and can repeat earlier maps.

### Extend lives on the wind plain

Use `--survival` to favor longer lives on fresh maps.
Start with a pair that can forage. The example gives each pair two 320-step years at first.

It uses a mild winter of −18 °C. The survival default is −25 °C.
Voluntary heating can cost 0.2 energy per step, and shivering can cost another 0.25.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/pairs/g0096 --out runs/long-lives \
  --survival --continuous --inventory-mask --inventory-size 2 --conditional-actions \
  --mobility-gain maxout --context-mutation 1.8 --heat-mutation --max-active 0.2 --max-shiver 0.25 \
  --side 20 --compacted-soil --subsoil-saturation 0.9 --low -18 --period 320 \
  --years 2 --max-years 16 --advance-at 0.4 --outcrop-cover 0.8 --harvest-every 16 --harvest-jitter 6 \
  --generations 120 --every 20 --worlds 20 --children 8 --validation 64 --holdout 160
```

The ground has scattered rock shelves with open sides. Each shelf has an 80% chance to appear by default.

The plain uses the catalog values for seeds and fruit. Plants still cost one energy unit to eat.
Each harvest adds up to two fruit to free sites on soil. These sites stay in place for the full life.

The extra harvest stops at peak cold. Existing food can still grow, fall, or decay.
Use `--harvest-every 0` for native growth alone.

Each body remembers its last release and where it gained energy, warmed up, or felt the wind drop.
New memory inputs start with zero weights. Evolution can change their effect on the brain and actions.
A second trace lets an energy change affect earlier actions for longer.
The agent learns from energy after each step minus energy before it. A placement gives no bonus.

The trainer uses continual learning. Selection and confirmation use `lifespan_pct` in place of reserve.
For each map, the trainer averages the percentage of scheduled steps each agent lived through.
Read `survival` in `validation.json` for the fraction of individual agents still alive at the end.
Compare these values at the same `years` and `outcrop_cover`.

After a training interval, the default requirement is 40% survival on new validation maps.
When a cohort meets it, the next generation gets twice as many years, up to `--max-years`.
The default sequence is 2, 4, 8, and 16 years. Each increase lowers the shelf probability by a third of its initial value.

The trainer keeps the learned weights and clears the archive and any pending comparison.
An agent keeps its body, inventory, private memory, and terrain across winters.
Open `final` in the viewer to check whether a survivor used its own blocks and left cover to find food.
The placement count alone cannot show this.

### Test shelters and heat from wood

Add these options to the survival command to expose all four sides of a shelter during a cold spell.
The costs of voluntary heating and shivering stay the same. Each unit of energy supplies less heat.

```text
--low -40 --heat-per-energy 0.6 --wind-turn-steps 10 --outcrop-cover 0
```

For larger shelters, use `--caves --outcrop-cover 1` in place of `--outcrop-cover 0`.
The rock chambers have an open entrance and two cells of headroom.
The inside is three to four cells wide and four to six cells deep. Native materials can leave gaps in the walls.
To keep the same probability of caves, set `--max-years` equal to `--years`.

Use `--embers 4` to start up to four existing pieces of wood burning on each map.
The default is zero. Each agent can pick up a burning log and place it near fuel.
Sim models the spread of fire and the change in air temperature.

Burning material looks orange in the camera and in the viewer.
The near sensors, held items and meal feedback keep the color of the material.
The color gives no information about the remaining burn time.

The `burning_wood` report counts pickups, placements and time next to burning wood.
Check the replay to see if a new log caught fire or a body stayed warm.

In `validation.json`, each winter's `enclosure` report groups steps by the number of solid side walls, from zero to four.
`roofed_steps` counts steps with a solid block directly overhead.
`higher_ceiling_steps` counts a ceiling two cells overhead with no solid roof in between.
`enclosed_bodies` counts bodies with four solid sides and a low roof.
`longest_stay` measures consecutive steps inside at one position.

`enclosed_steps_with_powders` also allows loose material such as ash to block the wind.
The map boundary does not count. These readings describe occupancy. They do not affect selection or identify the builder.

### Train a pair to reach an orchard

Use the seasonal trainer to put fruit on a rock plateau two cells high.
The first command gives the agents one step against the cliff.
The second uses the selected genome for both agents and starts with a bare cliff.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/winter/winner --out runs/climb \
  --side 16 --period 320 --years 1 --footholds 1 --generations 48 \
  --train-start 1100000 --archive-start 1130000 --validation-start 1131000 --holdout-start 1132000

.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/climb/winner --out runs/build \
  --side 16 --period 480 --years 1 --footholds 0 --separate --score-from 400 --generations 96 \
  --train-start 1200000 --archive-start 1230000 --validation-start 1231000 --holdout-start 1232000
```

One agent can jump from the other agent's back.
Use `--separate` to put a rock ridge between their starting areas.
Agents can still stack bricks to cross the ridge and use a step that the other agent built.

Use `--lowland 2` to put two seeds on the lower floor.
When fruit decays, a seed can fall against the cliff and give an agent a step.

To test access through building, add `--fixed-orchard` to the second command.
It keeps fruit on the plateau, stops fruit from dropping seeds and makes soil and bricks as hard and heavy as rock.
This control uses the [Stage 4 material settings](../adr/0013-matter-evolution-curriculum.md) and needs zero lowland seeds.

Each step still gives the agent its change in energy.
The second run ranks genomes by mean energy reserve from steps 401 through 480.
Even a stationary agent spends its starting energy in 400 steps.
Dead agents count as zero.

The `reserve` field covers the whole life. The `selection_reserve` field covers the scoring interval.

In `validation.json`, compare `reached_plateau` and `ate_on_plateau` for counts of individual agents.
The `worlds_fed_on_plateau` field counts each map once.
Inspect a recording to see whether the agent stood on a block it placed before it climbed.

### Change food values at irregular intervals

Use the same pair and a new directory for each run.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --continuous --start runs/pairs/g0096 --out runs/variable-food \
  --habitat groves,valleys --low 20 --crops 10 90 --crop-window 90 170 \
  --credit-mode energy --inventory-mask --mobility-gain --place-memory
```

Each world assigns 90 energy units to fruit or seeds and 10 to the other crop.
After 90 to 170 steps, the world draws the values again. Either crop can keep the higher value.
The simulation uses the world seed for each interval and each draw. The weather and the appearance of the crops stay on their usual cycles.

Compare the first meals after a change with meals after the same value occurs again.
Check both directions of change. An agent with little space in its energy reserve can gain the same amount from both crops.
A higher reserve alone does not show that the agent learned the new values.

Omit `--crop-window` to use the seasonal schedule. Use `--native-food` alone to keep the catalog values of fruit and seeds.
None of these options change the energy value of a plant.

### Mix regular maps with raised orchards

Use `--map-mix` with four integer weights. To keep the same proportions in every set, use complete cycles.
Each generation in this example gives every candidate two cycles of 20 fresh maps.

| Maps per cycle | Type | Food and terrain |
|---:|---|---|
| 10 | `ecosystem` | The usual seasonal ecosystem |
| 5 | `cliff` | A raised orchard at one edge, loose bricks and the rest of the ecosystem |
| 3 | `slope` | The same layout as a cliff for that seed, with two adjacent stone steps |
| 2 | `strict` | The fixed orchard with a ridge, no starting step and no food on the lower floor |

Use `--apron-width 2` to start with two rows clear of loose bricks at the foot of the wall on strict maps.
The default width is one row. The other map types keep their original layouts.
For a run with only the fixed orchard, combine this option with `--footholds 0 --fixed-orchard --separate`.

The seed chooses the map type. Both agents start outside the raised orchard.
They can forage elsewhere on a cliff or slope map.
The map type appears in the viewer. The brain gets the usual observations.
Each candidate sees the same starting positions, weather and crop values as the other candidates for that seed.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.seasonal \
  --device cuda --start runs/build/winner --out runs/mixed \
  --map-mix 10 5 3 2 --side 32 --period 480 --years 2 --score-from 400 \
  --generations 96 --worlds 40 --children 5 --archive-worlds 20 --every 12 \
  --seed 74106 --validation 200 --holdout 640 --margin 1.5 --sigma 0.004 --readout 0.016 \
  --train-start 2100000 --archive-start 2130000 --validation-start 2131000 --holdout-start 2132000
```

Selection uses mean energy reserve across all fresh maps in the scoring interval.
The archive uses a separate set of maps. The trainer chooses a checkpoint on validation maps.
Look under `holdout.by_map` in `summary.json` for survival and energy on each type.
Check the number of maps with a meal on the plateau alongside ordinary survival.
A meal on the plateau alone does not show how the agent climbed.

Add `--harvest-every 120` to give cliff and slope orchards four harvests per 480-step year.
Harvests start after 60 steps and repeat every 120 steps. They leave regular maps and strict orchards unchanged.

Each harvest adds two fruit to empty cells on the original high ground before the agents look around.
It uses soil first, then the rock rim if necessary. If fewer than two sites are free, it fills only those sites.
Bodies, crops and structures stay in place. Fruit ages and decays as usual.

Use `--harvest-jitter 40` with that interval to shift each harvest by up to 40 steps in either direction.
The seed sets the dates and the site order. Each candidate sees the same dates on the same map.
The viewer uses the saved settings. Without `--harvest-every`, only the ecosystem supplies new crops.

Use `upper_crop_meals` to count positive meals that target a seed or fruit on the plateau while the eater is there.
`returned_for_crop` counts agents that leave the plateau area between two such meals.
`foraged_between_visits` counts those that also eat a crop outside the area during that time.
These counts do not change selection.

### Use continuous movement

Add `--continuous` to a seasonal training command. Start from a joint checkpoint and use a new output directory.
A checkpoint with continuous controls keeps them when you resume training.
Older checkpoints keep the original movement unless you add the option.

The agent first chooses a movement and an interaction. A second matrix adjusts the movement and aim.
It reads the camera, body sensors, recent motion, position within the cell, and the chosen action.
The matrix starts at zero. Evolution changes its weights.

During each life, the agent also tries small changes to its controls.
The difference between the latest energy change and its recent average adjusts the weights for that life.

The agent can turn through part of a quarter turn and combine forward and sideways movement.
A jump can cover part of a cell. Digging can take part of a stroke.
Eating, picking up an item, placing it, and pushing still act on one target cell.
The grid and the number of physics ticks stay the same.

Continuous agents have rounded tops and bottoms.
The capsule is 0.7 cells wide and 0.9 cells high. Its straight section is 0.2 cells high.

The body can slide along walls, rest on edges, and land on other agents.
The camera and the viewer use the same shape. The agent can reach 0.65 cells beyond its surface.

The viewer checks each recorded pose when it plays a seasonal run.
New continuous recordings include `"motion_model": "capsule-v1"` in `seasonal/manifest.json`.
An older recording without this field uses the original cell contacts during playback.
When you resume training from its weights, the new run uses capsules.

In `seasonal/live.npz`, the last column of `command` gives dig effort for these runs.
The first three columns of `pose` give the offsets after each step.
For a capsule, add the x and z offsets to the horizontal center of the cell at `end_x` and `end_z`.
Add the y offset to `end_y` to find the bottom of the body.

### Compare habitats

In [patchy habitats](../reference/matter-guide.md#world-generation), rock can hide a food patch from one agent.
An agent can hear a partner up to 24 cells away, even through rock.
The call gives the caller's direction. The listener still has to find a route.
Both agents can forage and call. Each call costs energy.

Use one habitat per comparison. Choose a checkpoint with voice weights before you open the holdout worlds.
Replace `g0096` with the [winning generation](#compare-calls-on-holdout-worlds).
This example uses random starts and the standard food supply on seeds 32024 through 32151.
Increase `--holdout-offset` if you used those seeds during development.

```bash
for habitat in ecosystem groves valleys washes
do
  .venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.compare \
    --device cuda --start runs/pairs/g0096 --out "runs/check-$habitat" \
    --habitat "$habitat" --spawn random --holdout-offset 1024 --holdout-worlds 128 \
    --extra-food-density 0 --mismatched --replies
done
```

Keep the same spawn option across habitats.
Each habitat uses the same seeds and reset keys. Terrain and starting positions can differ.
To check transfer, keep one habitat such as `washes` out of training and checkpoint selection.
Call counts alone [can mislead](https://arxiv.org/abs/1903.05168).

In each `summary.json`, check `standard.live_minus.deaf.shorter_life`.
A positive `delta` means both agents stayed alive together longer on average with hearing.
If `ci95` includes zero, the direction of that effect remains uncertain.
Check the same measure against `mismatched` to see whether calls from the actual partner helped.
Each interval covers one habitat. To compare habitats, pair results by seed.

Check `both_finished` under `standard.scores.live` and `standard.scores.deaf`.
If both equal 1, every pair reached the time limit. That comparison cannot show a survival gain.

[Load a recording](../reference/http-apis.md#foraging-recordings) from `runs/check-groves/standard/live`.
In **Training**, pause when **Heard** shows a call. **Source** points toward the caller.
Press **Step** to see what the listener does next. Follow its route and check **Meals** and **ΔE**.

### Compare habitats on the same seeds

Use the saved comparisons to measure changes across habitats. Choose the habitats before you read the scores.
The first directory sets the reference. This example keeps `washes` separate for a transfer check.

```bash
.venv/bin/python -m evolutionary_neural_networks.scenarios.foraging.habitats \
  runs/check-ecosystem runs/check-groves runs/check-valleys --out runs/habitats.json
```

The command checks the recorded settings, source versions, checkpoint hashes, seeds, and reset keys.
For older comparisons without checkpoint hashes, `checkpoint_identity` shows `paths`.
In that case, check that each checkpoint kept the same contents.
The command reads saved scores. It does not run the simulation.

- `standard.mean.live_minus.deaf.reserve` shows the effect of hearing on mean energy reserve.
  Each habitat gets the same weight. Multiply `delta` by 100 for percentage points.
- `standard.vs_reference.valleys.live.shorter_life` measures the change in time alive together from ecosystem to valleys.
- `standard.vs_reference.valleys.live_minus.deaf.shorter_life` measures how the effect of hearing changed.
  A positive value means hearing helped more or hurt less in valleys.

Each bootstrap draw uses the same seed list in every habitat and control. Both agents stay together.
Each `ci95` applies to one comparison. If you added food, read `rich` separately from `standard`.
Omit `--out` to print the report. Use a new filename to save it.

### Check for replies

Add `--replies` to the comparison command for a checkpoint with voice weights.
At the first call that either agent hears, compare the listener's command with its command in `deaf`.
Count a triggered reply only if one agent hears the call, replies immediately, and stays silent in `deaf`.

The extra `miss_reply` run blocks the first return that reaches a caller one step after the partner heard it.
Only that caller misses the sound and its direction for that step.
If both agents receive a return together, the world seed modulo two chooses the listener to block.
The agents still issue their own commands and pay their costs.

Read `standard.replies` in `summary.json` and `rich.replies` if you used extra food.
For a first call with one listener, compare that listener's output in both runs.
`first_sign_changes` counts worlds where the listener calls with opposite signs in `live` and `deaf`.
These worlds never count toward `triggered_replies` because the listener also called in `deaf`.

`two_way` counts worlds where the triggered reply reaches the caller and changes its next command.
It excludes simultaneous opening calls and later exchanges.
Both agents can hear on the return step because the control changes only one listener.
`two_way_changes` separates motion, aim, interaction verb, voice, and actual displacement.

`single_listener_two_way` counts the subset with one listener on each of the two steps.
Check `single_listener_two_way_changes.displacement` to see how often the reply changed the caller's actual movement.
A different motion command can still leave the caller in the same cell.

Open `standard/replies.json` or `rich/replies.json` for each world seed, including silent worlds.
Decision numbers start at one and agent slots start at zero.
Use `live_minus.miss_reply` to check for a benefit across all worlds, including later returns.
A change in a command alone cannot show that a reply helped.

### Separate learning rules by input

With `--input-rules`, a neuron can learn differently from far sight, near sight, the front cell, the body, and neurons.
A genome or population from a run without the option starts with zero offsets, so its learning rule does not change at the start.
Checkpoints save the option, so later stages use it without the flag.
To turn it off, pass `--no-input-rules`. This removes the saved offsets.
A resumed run keeps the saved setting and refuses a different one.
See [Learning within one life](../explanation/agent-loop-and-learning.md#learning-within-one-life).

### Control brain growth

Every stage checks memory use for the `growing` brain. Older commands with `--auto-grow` still work.
A new brain starts with 64 memory slots and
[one hidden layer](../explanation/agent-loop-and-learning.md#how-the-brain-grows-in-depth)
of 256 neurons. The input projection and the readout are separate from the hidden layer count.
The comparison brains skip growth and layer costs.

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--hidden-layers N` | Saved capacity or `1` | Number of square hidden matrices in Stages 1 and 2 |
| `--camera`, `--no-camera` | Saved setting or on | Use the forward camera with 96 filter peak values |
| `--camera-grid`, `--no-camera-grid` | Saved setting or on with the camera | Add 256 edge, contrast, and depth inputs |
| `--direct-readout` | Off | Start a new brain without a projection or hidden layers in Stages 1 and 2 |
| `--growth-patience` | `10` | Consecutive generations near memory capacity before expansion |
| `--layer-window` | `64` | Generations per block of training fitness. Use at least `2` |
| `--mut-add-layers` | `0.02` | Chance that a child of an eligible parent proposes a layer |
| `--mut-del-layers` | `0.01` | Chance of losing one layer if depth exceeds one and the child skips the trial |
| `--layer-cost` | Depends on the score | Training fitness per layer beyond the first |

Use `--hidden-layers 0` for the projection alone or `--hidden-layers 2` for two 256 × 256 matrices after it.
The alias `--residual-layers` uses the same count. The viewer offers **Hidden layers** for fresh runs in these stages.
A fresh brain uses each hidden matrix from its first step.

The default 256 × 553 projection includes the [camera](../explanation/agent-loop-and-learning.md#forward-camera).
Use `--no-camera-grid` for 297 inputs with filter peaks alone.
Use `--no-camera` for 201 inputs or to match the senses of comparison brains.

Older checkpoints keep their width and input layout.
Use `--camera` with `--init-genome` or `--init-population` to add the camera to an older projected brain.
Use `--camera-grid` to add the grid to a brain with a camera.
The extra columns start at zero so the old policy can change through mutation.
A resumed population keeps its camera settings.

Seasonal training adds the grid to older founders by default.
Use `--no-camera-grid` to keep a founder with filter peaks alone.
Replay uses the saved layout. Rebuild the native bindings before you run a brain with the grid.

When at least 80% of genomes use at least 90% of their memory slots, the growth counter advances.
Otherwise it resets. Once the counter reaches `--growth-patience`, the next generation gets 50% more slots.
The first expansion gives 96 slots. Expansion preserves each genome's depth.

A fresh run needs four complete blocks before it can test a layer.
At the default window size, use `--gens 257` or more to include the first possible trial.
The standard runs finish in 60 to 200 generations. Use `--resume-population` to continue where the stage supports it.
A shorter `--layer-window` can mistake a pause in learning for a plateau.

The first chance to test a layer comes after 256 generations at the defaults.
The runner checks for a [plateau after sustained gains](../adr/0037-grow-residual-layers.md#when-to-try-a-layer).
It tests at most one proposal per qualifying block. Pass `--mut-add-layers 0` to skip trials and keep memory growth.

Selection charges each genome for its extra layers, including closed layers. Unused slots add no fitness cost.
A deeper genome increases computation for the batch. The runner releases layers that no elite keeps.

Validation and holdout scores exclude the layer cost. Pass `--layer-cost 0` to skip this charge during training.
The default per layer depends on the score.

- Stage 2 uses `0.001` for the ecosystem and lifetime tasks.
- Stage 1 with `--food-weight 0` and Stage 1 memory selection use `0.001`.
  Memory selection subtracts the cost from the lower confidence bound and stores the original ranks.
- Other scores use `0.001 * max(1, steps * survival_weight)`.
  At the Stage 1 defaults, a genome with three layers pays `2 × 0.2 = 0.4` fitness.

With `--init-genome` or `--init-population`, raising `--hidden-layers` adds the same number of layers to each genome.
These layers start with closed gates to preserve the saved behavior. The option cannot delete saved layers.
Omit the flag to keep the saved layout. Older checkpoints with a direct readout keep it.
Use `--resume-population` with the original settings to restore the saved depths, growth counter, and fitness blocks.
Warm starts and transfers start fresh fitness blocks.
Memory expansion and a deeper child that wins an elite slot also restart the count.

#### Read the growth history

In `history.jsonl`, check the block's last generation for eligibility and the next generation for the trial result.
With the defaults, the first possible pair of rows has `gen` values 255 and 256.

- The runner tracks `fitness_mean`. In Stage 1 memory selection, it tracks `layer_fitness_mean` instead.
  With `--food-weight 0`, every step alive counts. With `--food-weight 1`, only agents that gain food get credit.
  The progress check skips ranks and selection memory.
- `layer_ready` marks a qualifying block. The parent's own training fitness must exceed `layer_threshold`.
- `layer_trial` is `null` without a trial. Otherwise it records `accepted` or `rejected`.
- For a trial, `layer_trial_parent` and `layer_trial_child` identify the respective slots in those two generations.
- `layer_trial_gains` gives the deeper sibling's fitness advantage after cost on each of two extra training batches.
  Both gains must be positive. A tie on either batch keeps the shallower sibling.
- After a win, `layer_trial_selected` tells you whether the deeper child also made the elite group.
  If it missed the cutoff, the runner keeps the existing fitness history.

Check `hidden_capacity`, `capacity_streak`, and `expanded_from` for memory growth.
Compare `layers_min`, `layers_mean`, `layers_max`, and `champion_layers` with the batch capacity `residual_layers`.
The field `layer_cost_mean` gives the mean deduction per genome.

### Limit the effect of mutation

The same mutation noise changes the actions of a large network more than those of a small one.
With `--mutation-effect`, each child gets the largest noise scale from 1, 1/2, down to 1/64 that stays within the limit.
The effect is the root mean square change of the action logits between parent and child.
Both brains see the same recorded observations, with learning on.
A child gets the scale 1/64 when no scale stays within the limit.

The limit applies only to noise. Mutation can still change connections, memory slots, and depth.
No training run has tuned the value. Try `0.1` first.

The limit runs all new children through the recorded steps at the same time, so mutation needs about three times the memory.
With 256 children and 216 hidden slots, its working memory on a CPU rises from 0.69 GB to 1.87 GB.

### Compare brains

Every stage can evolve another brain with `--architecture`: `gru`, `gru_memory`, `lstm`, or `transformer`.
[ADR 0033](../adr/0033-comparison-brains.md) describes them.
A saved genome or population keeps its brain, and a run that asks for a different one stops.

This comparison uses the memory score from the earlier Stage 2 color task.
Run each brain with the same options and the same seeds.
Commit your changes first, because the comparison needs runs from the same code.

```bash
for seed in 0 3000 6000 9000 12000; do
  for brain in growing gru gru_memory lstm transformer; do
    python experiments/evolve/stage2.py --curriculum lifetime --architecture $brain \
      --seed $seed --holdout-seeds 32 \
      --out-dir runs/brains/$brain-$seed
  done
  python experiments/evolve/stage2.py --curriculum lifetime --architecture growing --inherit-decay \
    --seed $seed --holdout-seeds 32 \
    --out-dir runs/brains/growing-inherit-decay-$seed
done
python experiments/analysis/compare_brains.py runs/brains/* --metric final_holdout_memory_score
```

The sixth brain is `growing` with `--inherit-decay`.
Without that option, the synapse and sight weights of the growing brain decay toward zero during a life.
The option changes both, so a difference between the two growing brains does not come from sight alone.
The table shows the score of each seed, the size of each brain, and the run time.
The script stops when two runs differ in another option, in the code, in the kind of device, or in their seeds.
It also stops when a run used uncommitted changes.
Do not compare `best_eval_memory_score`. It is the best of many checks on the worlds that chose the checkpoint, so it favors a brain with erratic scores.
Five seeds show only a difference of about twice the spread between seeds.

For `gru_memory`, the holdout also scores the last champion without writes to its reward memory.
These fields start with `final_holdout_memory_off_`.
A champion that scores as well without the writes does not use its reward memory.

The same `--mut-std` does not move all brains equally far.
One mutation of a fresh genome moves the actions of the transformer about 1.5 to 3 times as far as those of the others.
For a check of this effect, repeat the comparison with one `--mutation-effect` value for all brains.

Only the growing brain uses `--inherit-decay`, `--input-rules`, `--evolve-retina`, and the salience heads.
The growth options, `--scale-connections`, and `--sparse-synapses` also apply only to this brain.

### Stage 2 in the ecosystem

Stage 2 defaults to `--curriculum ecosystem`.
Two agents share a 32 × 16 × 32 world for up to 4,000 steps, with one physics tick per step.
Set `--vision-rays`, `--vision-range`, `--eat-cost`, and `--extra-food-density` to match the Stage 1 run.
The default world has no extra food.

Seeds and fruit exchange values of 40 and 60 energy every 100 steps.
The world seed sets which food starts at 60. The food colors stay the same.
Plants cost 1 energy throughout the episode, including before the first change.

Agents keep their positions, health, energy and memory across each change.
They can act on the next step after a meal. They pay the usual costs and can die.

Set `--food-interval` to the number of steps between changes.
Use a positive integer less than `--steps`.
For runs shorter than 200 steps, the default is half the step count, rounded down.
For example, with `--food-interval 100`, a bite on step 100 has the old value and one on step 101 has the new value.

The brain receives energy after the step minus energy before it.
This includes costs, the energy cap and the step when the agent dies.
For selection, the evaluator averages the fraction of the energy reserve that is full after the first change.
Each remaining step after death counts as zero. Training subtracts the layer cost.
Checkpoint selection uses the mean reserve on the validation worlds before that deduction.

Read these fields together in `history.jsonl`. The `eval_` prefix marks validation results.

- `reached_change_frac` gives the fraction of agents alive at the first change.
- `post_energy_frac` gives the mean reserve fraction after the first change.
- `post_meals` counts seed and fruit meals per agent after the first change.
- `post_best_food_frac` gives the share of those meals worth 60 before costs and the energy cap.
  It reads zero when no agent ate after the change.
- `post_food` sums positive energy gains on meal steps after the change and averages them over agents.
- `net_energy` sums signed energy changes over the whole life and averages them over agents.

A high reserve can come from eating any available food.
These scores alone cannot prove that an agent learned the change.
The task keeps learning on and reports `stage2_pass` as `null`.
Use `--init-population` to move a population to a different task and discard its previous scores.

### Stage 2 color tasks

Use `--curriculum lifetime` for the paired color task.
The evaluator runs both copies of a layout in the same batch, including the final partial batch.
Each pair starts with the same world, genome, random inputs, color schedule, and colors.
Only the hidden rule changes. The safe food in one world is toxic in the other.

One lifetime lasts 4,000 steps by default.
The agent stays alive even after repeated toxic meals or starvation.
Empty food sites refill over time.
The agent receives positive feedback for food and negative feedback for poison.
Its health and energy stay constant, so only the feedback tells the agent which color was food.

An agent that eats wakes on a random free cell, with a random facing.
For the next `--meal-rest` steps (default `16`), it senses the world but cannot act.
It feels the reward only in the first of these steps.
It also cannot carry, dig or push anything in this task.
Thus the way it faces, its place and the objects around it cannot keep the answer.

A brain with no memory makes the same moves in both worlds of a pair, and its memory score is exactly zero.
A brain needs to keep the color and the reward for the full rest.
After the rest, the body can again hold the answer until the next meal.
The score also shows how long a brain remembers: a brain that forgets soon after the rest scores less than one that keeps the colors.

With `--meal-rest 0`, the agent stays in place and can act at once.
An agent can then score with no memory in the brain, because it can turn or drop a carried cue when it feels poison.
Scores with different `--meal-rest` values do not compare.

The default `--color-periods 8` gives eight color pairs in one life.
The colors change at random intervals.
Each interval has a new random assignment of food and poison.
The world, body and brain continue through the change.

Read `eval_memory_score` and `eval_forage_alive_frac` together.
The first meal after each color change gives experience only.
Later meals score +1 for food and −1 for poison.
The score averages the two worlds equally in each interval.
An interval scores zero if either agent has fewer than two meals.
The field `eval_paired_coverage` reports the fraction of intervals with enough meals.

Fitness adds `--forage-weight` (default `0.25`) times the fraction of steps alive in separate Stage 1 worlds.
These worlds use `--forage-steps 1200` by default. They keep the `32 16 32` grid, whatever `--grid` says.
Training subtracts the layer cost from this score. Checkpoint selection uses the score before the deduction.

The lifetime task keeps learning on and reports `stage2_pass` as `null`.
Use `--curriculum classic` for the original single change and its learning-off comparison.
Only that task uses `--pre-weight` and `--survival-weight` in Stage 2.

### Stage 2 growth options

For the ecosystem and lifetime tasks with the growing brain, you can add these options separately or together.

- `--scale-connections` increases connection mutations when more than 64 memory slots are active.
  At 96 active neurons, a child gets a second addition and deletion trial at half the usual probabilities.
  At 128, both trials use the full probabilities.
- `--sparse-synapses` stores weights and traces for active connections.
  It needs floating-point weights and fixed wiring during each life.
  The list grows to a power of two that fits the largest network. Checkpoints keep the dense genome format.

Check `sparse_slots`, `synapse_density`, and `generation_s` as the brain grows.
The hidden layers stay dense even with `--sparse-synapses`. Large networks can exhaust device memory.
A different order of floating-point operations can change the trajectory.

### Stage 4 options

Stage 4 adds `--inventory-size` with default `4`.
Stage 4 adds `--breach-width` with choices `1` and `2` and default `2`.
Stage 4 adds `--bricks` with default `4`.
Step-Up adds `--ledge-height` with choices `2` and `3` and default `2`.

In Step-Up, the fruit never ages into a seed. The agent cannot dig or push the floor soil or the bricks.
Thus the agent gets no food without a placed brick.

Every `--grid` size must stay even and at least 4.

### Score the best genomes again

A few worlds give a noisy score, so a lucky genome can become a parent.
With `--finalists 16`, the Stage 2 ecosystem and lifetime tasks score the best 16 genomes again on new worlds.
Only finalists can become parents. Their fitness is the mean over all their worlds.
`--finalist-seeds` sets the number of new worlds, with default `8`.

Use two first worlds to keep the cost of the default settings.
Both forms run 256 pairs of genome and world seed in each generation.

| Selection | Flags | Cost |
| :--- | :--- | :--- |
| One score | `--seeds 4` | 64 × 4 |
| Finalists | `--seeds 2 --finalists 16 --finalist-seeds 8` | 64 × 2 + 16 × 8 |

The two scores run one after the other, so a generation can take longer on a GPU at the same cost.
In `history.jsonl`, `fitness_finalist_mean` is the mean score of the finalists on the new worlds only.
The field `finalist_swaps` counts the parents that the second score changed.

The field `fitness_best` reads high in both forms, because the same scores choose the best genome.
With finalists, it still includes the score that chose them. Do not compare it between the two forms.
Each generation rotates which worlds come first.

With `--holdout-seeds N`, both tasks score the best checkpoint and the last champion on N worlds after selection ends.
Selection never reads these worlds, and they are the same for all runs.
In `summary.json`, `holdout_` marks the best checkpoint and `final_holdout_` marks the last champion.
To compare two forms of selection, use `final_holdout_fitness_mean`.
Also check `final_holdout_post_best_food_frac` for the ecosystem or `final_holdout_memory_score` for the color task.
If `best_gen` is 0, the best checkpoint can be the starting genome and shows nothing about selection.

## Check the contribution of hormones

Matter brain configs use four hormone channels by default.
[ADR 0006](../adr/0006-evolved-artificial-hormones.md) requires both a same-seed run with `GROW_HORMONES=0` and a causal ablation with `hormones_off`.
Match the task, seed sets, and other settings for the two training runs.
For the ablation, evaluate the same evolved genome with its hormone weights set to zero.
Keep all other learning mechanisms in that ablation.

The stage commands do not expose a hormone flag or automatically run the two hormone controls.
A custom experiment can use `matter_brain_config(GROW_HORMONES=0)` for the matched training run.
Use `brains.growing.hormones_off` for the paired genome evaluation.
These are Python interfaces, not extra command-line flags.
Record both results before attributing a benefit to hormones.
Keep the separate `learning_off` comparison required by [ADR 0013](../adr/0013-matter-evolution-curriculum.md).

## Continue evolution

Use a new output directory for each command. Choose one starting file.

- Use `--init-genome` to start from one champion.
- Use `--init-population` to train the full population on a new task with a compatible brain.
  Keep the same population size. The new run uses the saved brain configuration and all the saved genomes.
  It starts at generation zero with empty selection memory. The fresh genome fraction does not apply.
- Use `--resume-population` to continue the same stage. Repeat the original training options and seed.
  Replace the original starting file option with `--resume-population`. Increase `--gens` to the new total.
  The runner restores the scores and selection memory. It uses the original mutation key for the next transition.
  The new history, best score, and holdout result cover only the new part of the run.

For example, continue a default Stage 1 run from 60 generations to 100 generations.
The new history starts at generation 60 and ends at generation 99.

```bash
.venv/bin/python experiments/evolve/stage1.py --gens 100 \
  --resume-population runs/stage1-run2/population.npz --out-dir runs/stage1-continued
```

## Read the result files

Each stage writes one folder under `runs/`.
A completed run contains six files.

| File | Contents |
| :--- | :--- |
| `run.json` | Stage and arguments, written before setup so that the viewer can show the run |
| `summary.json` | Final pass flags, eval scores, ratios, seed, and elapsed seconds |
| `history.jsonl` | One JSON row per generation with food, fitness, and brain size stats |
| `best_genome.npz` | The best genome of the run for `--init-genome` warm starts |
| `last_genome.npz` | The candidate that the selection mode chose in the final generation |
| `population.npz` | Every genome in the final generation, in slot order, with selection scores and memory |

The runner updates `best_genome.npz` only when the score improves.
It writes the other two archives at the end of the generation loop.
An interrupted run can have a best genome without a final population.

Each archive has a `replay` record in its metadata. See also `manifest.replay` in `summary.json`.
Replay schema 2 records the PyTorch version, device, device model, and thread count.
It also records the default data type, matrix multiplication precision, and deterministic settings.
The `growing_rollout` field records `inductor` for compiled growing brains or `eager` for direct execution.
The Sim fields identify the revision, native library, and multiply-add setting.
Compare these fields and the training arguments before you compare trajectories.
The same checkpoint and seeds can give different results if the device, software version or compiler settings change.

When you resume a population, the runner warns about different settings and continues.
For exact replay of an older archive, keep the original code, library and environment.

To watch a run, start the viewer from the same checkout and open **Training**.
See [Training controls](../reference/http-apis.md#training-controls).

Read `summary.json` first.

Stage 1 scores each safe meal by the positive change in energy after step costs and the energy cap.
A fruit that takes an agent from 140 to 150 earns 10 points. Eating at 150 earns zero.
Training, validation, baselines and holdout sum these gains in the existing food fields.
The world still reports gross food in `food_eaten`. Later stages keep their scoring rules.

Check the run arguments for `food_metric` set to `food_energy_gain` before comparing scores.
For older Stage 1 checkpoints, use `--init-population` to start with fresh scores and selection memory.
You cannot resume those scores with `--resume-population`.

The Stage 1 summary carries `stage1_pass`, `controls_measured`, `eval_mode`, `eval_food_plastic`, and `eval_food_knockout`.
By default Stage 1 skips `learning_off` controls during routine training, sets `eval_food_knockout` and `stage1_pass` to `null`, and records `controls_measured` as `["plastic"]`.
Pass `--with-knockout` to measure both conditions and compute the `stage1_pass` verdict.
The Stage 1 summary also carries `random_food`, `blind_food`, `reactive_food`, and `ratio_vs_random`.
The blind baseline walks and bites without any sense.
Stage 1 stops before training if a baseline fails.

With `--selection memory`, each Stage 1 history row also carries `elite_scores_mean` and `elite_age_max`.
These fields give the mean number of scores in the memory of the elites and the age in generations of the oldest elite.
Each eval row adds `candidate_score_mean` and `candidate_score_count` for the genome that the eval checked.

In memory selection, `fitness_mean` and `fitness_best` report the scores before ranking.
With `--food-weight 0`, these scores measure the weighted fraction of steps alive.
With `--food-weight 1`, they sum food energy gain and the survival term.
At that weight, the runner sets scores with less than `0.01` food gain to zero before it ranks genomes.
Selection uses the rank scores and subtracts the uncertainty penalty and layer cost.

With `--eval-mode shared`, each validation seed places all genomes in one shared world to measure competition.
Each eval row adds `eval_alive_frac`, `eval_competitive_rank`, `eval_pop_food_mean`, `eval_pop_food_best`, and `eval_pop_alive_frac`.
A change in opponents invalidates the cached evaluation even when the candidate genome stays the same.

With holdout worlds, Stage 1 evaluates the winning checkpoint once after selection ends and records `holdout_schedule` as `"end"` plus `best_holdout_food_plastic` in `summary.json`.
Pass `--holdout-every-eval` to score holdout worlds on each fresh validation checkpoint instead and log `holdout_food_plastic` in `history.jsonl`.
The eval seeds choose the saved checkpoint. The holdout worlds, seeds 31000 and up, only report its score.

For the survival command, compare `holdout_alive_frac` in `summary.json` across runs with the same holdout worlds.
For food, compare `best_holdout_food_plastic`. The `stage1_pass` flag still uses the eval food.

Read `history.jsonl` to see progress per generation.
Each row carries `gen`, `elapsed_s`, `food_mean`, and `food_best`.

Stage 1 rows also record the time of each phase in seconds: `train_s`, and on eval rows `validation_s` and optional `holdout_s`.
Each phase has a `_steps_frac` field for the fraction of planned world steps that ran.
A rollout compacts dead worlds into smaller batch buckets as worlds finish.
It stops when every body in the batch is dead, because remaining steps cannot change food or survival.
A row that reuses an earlier eval has no eval times. The summary carries the same fields for the baselines as `baseline_s`.

Compare food scores across runs only on matched evaluation seeds and world settings.
For an evaluation with a learning control, compare both versions of the same genome on held-out seeds.
Keep the inherited weights, masks, recurrence, and exploration noise in the control.
The difference measures the contribution of in-life learning, not the contribution of inherited behavior.
A high food score alone does not show that the agent learns during its life.

The curriculum pass bars come from [ADR 0013](../adr/0013-matter-evolution-curriculum.md).
[ADR 0034](../adr/0034-compare-with-agents-that-lack-the-skill.md) adds the blind and no-dig controls.
The no-dig control runs only when the genome meets every other Stage 3 condition. Otherwise `eval_food_no_dig` is `null`.

| Stage | Acceptance criteria |
| :--- | :--- |
| 1. Forage | Food at least 3 times random and more than the blind baseline; plastic beats learning-off. |
| 2. Forage under change | Post-shift food at least 1.5 times learning-off and 3 times random. |
| 3. Tool and terrain use | Food at least 1.3 times both the reactive and wait-near-water baselines; more food than the same genome with digging off; verified interaction chain; plastic beats learning-off. |
| 4. Building | Food or survival at least 1.5 times the no-place control; plastic beats learning-off. |
| 5. Cooperation | Group food per agent at least 1.5 times solo evaluation; plastic beats learning-off. |
| 6. Communication | Active signal group food at least 1.5 times muted group food; plastic beats learning-off. |

Stage 4 uses the step-up task after the dam task redesign in ADR 0013.
Both building tasks must also verify the building in at least half of the evaluation worlds.
A dam verifies when solid material fills the whole breach for the last half of the life, and at least a quarter of the reservoir water is still outside the pit at the end.
Its scripted builder gate also needs at least twice its no-place food and a higher score than the Stage 3 best genome on eight rotated seeds.
The separate communication listener experiment in ADR 0013 starts after Stage 3 and has its own scripted gate.
The table gives the curriculum pass bars, not a claim that all stages pass or have runnable entry points.

## Replay the Stage 1 face flow evaluation

The [training summary](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-face-51acaae/summary.json) records the configuration and the selected generation.
The [replay script](../../experiments/analysis/stage1_face_holdout.py) loads the saved genome from generation 40.
It uses the same 32 new layouts and random keys for all four conditions.
Each score averages food across eight agents in one world.
The script reads the archived run. Restore it first with `git archive aaebe89 experiments/results/stage1-face-51acaae | tar -x`.

```bash
timeout 30m .venv/bin/python experiments/analysis/stage1_face_holdout.py --device cuda > replay.json
```

Compare `by_seed` in the output with the [recorded scores](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-face-51acaae/holdout.json).
The arrays follow the order in `seeds`.

The [GPU replay](https://github.com/SlyDucc/bruh/blob/aaebe895828195e8bbaa5b15289045745421bada/experiments/results/stage1-face-51acaae/replay.json) reproduced the learning advantage on all 32 layouts.
Those measurements predate the PyTorch port. The two scripted controls matched exactly.
Two runs of the replay script produced identical JSON.
For the evolved genome, food scores differed by about 5 to 10 on layouts 20024, 20030, and 20031.
All other differences were less than 0.0001.

The bootstrap interval measures how the learning benefit varies across layouts for one genome.
Use independent training runs to measure variation across evolution seeds.

## Run Gate 5 and the matter gates

Gate 5 times full evolution generations.
The speed script runs one warmup generation.
The script then times each later generation.
The script projects the time for `--target-gens` generations.

The default target is 600 generations.
The default bar is 20.0 minutes.

```bash
.venv/bin/python experiments/gates/gate5_speed.py --smoke --no-write
```

The smoke check uses pop 16 on an `8 8 8` grid.
Gate 5 uses the Stage 1 sizes by default, with 64 genomes, four agents per world and 4,000 steps.
To repeat the original ADR 0012 workload, add `--pop 256 --agents-per-world 16 --elites 32 --steps 400 --physics-ticks 4`.
Compare the 20-minute target only with that original workload.

Gate 5 writes `matter_gate5.json` in `experiments/results/` by default.
Pass `--out FILE` to choose the report path.
Pass `--no-write` to print the report and skip the file.

The ADR 0012 gate scripts check world health and scripted skills.
Use the same solver for the gates and the stage.
For face flow, add `--fluid-flow` to `ecosystem_gates.py`, `scripted_gates.py`, `gate5_speed.py`, and the stage command.
All four use block movement by default.

Run `experiments/gates/ecosystem_gates.py` with `--smoke` for a tiny CPU check.
Run `experiments/gates/scripted_gates.py` with `--smoke` for a tiny CPU check.
Both scripts accept `--out FILE` and `--no-write`.
Both scripts exit with 1 when a gate fails.
`experiments/gates/ecosystem_gates.py` writes `matter_gates.json` in `experiments/results/` by default.
`experiments/gates/scripted_gates.py` writes `matter_scripted_gates.json` in `experiments/results/` by default.

Pass `--full-adr` to `experiments/gates/ecosystem_gates.py` for 32 seeds and 10000 ticks.

To inspect a habitat without agents, use `--environment` and match the joint trainer's pass schedule.

```bash
.venv/bin/python experiments/gates/ecosystem_gates.py --environment groves --physics-ticks 1 \
  --ticks 4000 --out experiments/results/groves-health.json
```

`--physics-ticks` sets the pass rates for Gates 2 to 4. The default is 4.
`--ticks` sets the duration in physics updates.
Read `evolution.ticks` for the start and end of each window.
Each row of `evolution.materials.fruit` counts fruit cells in one intact world at those times.
Use `evolution.materials.plant` and `evolution.materials.seed` to track the sources of future fruit.

Check `all_pass` and each entry under `gates`.
Gate 1 runs only movement for up to 200 ticks. Each world must keep the same count of each material.

Gate 2 measures the fraction of interior cells whose material differs between the start and end of a window.
In this example it skips the first two intervals of 100 ticks each.
The median and at least half of the remaining measurements must fall between 0.005 and 0.35.

Gate 3 deletes every edible cell before it measures recovery.
With the [default catalog](../reference/matter-materials.md),
this deletes all seed, plant, fruit, and rot cells.
Only seeds produce plants, only plants produce fruit, and only fruit produces seeds.
With this catalog, no food source remains after deletion.
The gate can fail even when food grows in an intact world.

Gate 4 checks three cycles under `gates.gate4_cycles.cycles`.
Water, fire, and plant growth must each complete a cycle in at least half the worlds.
A habitat without ignition can sustain plants and still fail the fire check.

## Troubleshooting

- If the smoke check prints no pass verdict, check `controls_measured`. Stage 1 skips the knockout by default.
- If the run uses the CPU, check the [CUDA installation](../../README.md#cuda-physics) and pass `--device cuda`.
- If GPU memory runs out, free the card or use a smaller population.
- **A later stage starts from scratch:** Pass `--init-genome` with the prior `best_genome.npz` file.
- **Grid sizes fail validation:** Choose even sizes of 4 or more for each axis.
