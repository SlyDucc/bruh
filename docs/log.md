# Knowledge bundle log

This file records chronological updates to the `docs/` Open Knowledge Format (`OKF` v0.2) bundle.

## 2026-11-30

- Created the repository from the general project template.
- Added the `MADR` template `0000`, ADR `0001` (documentation and STE linting), and ADR `0002` (source layout and code style).
- Configured Vale linting with ASD-STE100 rules (`.vale/styles/STE/`), Google style rules (`.vale/styles/Google/`), and the `Project` vocabulary.
- Added the reference list [Hebbian networks with global signaling: papers](reference/hebbian-global-signaling-papers.md).
- Added neuroplasticity and neurogenesis papers to the same reference list.
- Added draft ADR `0003`: first ideas and open options for Hebbian agents. The agents grow, pay energy for their size, and live in a JaxLife world that gets harder.
- Added papers on energy cost of network size, environments that get harder, growing networks, Hebbian rules, and JAX tools to the reference list.
- Added the JaxLife web viewer (`evolutionary_neural_networks.viewer`) and [How to run the JaxLife viewer](how-to/run-the-jaxlife-viewer.md).
- Added JaxLife patch `0002`: children now copy the genome of the agent that reproduced, and each parameter array gets its own mutation noise. Added map zoom and pan to the viewer.
- Added papers on connection growth (NEAT, SET, Deep Rewiring, RigL) and credit assignment without backpropagation (GHL, feedback alignment, DFA, e-prop) to the reference list. Added the masked-connection idea, the current leaning for the first experiment, and GHL-based options to draft ADR `0003`.
- Recorded the baseline in draft ADR `0003`. Evolved JaxLife LSTM agents share one population with the Hebbian agents. They compete for the same slots and pay no size cost.
- Added the food-only world (random food that stays in place) and reference brains (random, still, greedy). Added a population that mixes brain types (JaxLife's LSTM and a placeholder MLP).
- Added JaxLife patch `0003`: per-agent food and death data in the step metrics, and a terrain view that wraps around the map edges.
- Set the food world's movement to 4 times JaxLife's speed at the same cost per step. Set food items to 32 energy, so that foraging can pay.
- Added run metrics for each brain type, run logs, population snapshots, and the food-v1 benchmark. See [How to measure agent performance](how-to/measure-agent-performance.md).
- Added the headless trainer (`evolutionary_neural_networks.train`). It saves snapshots at fixed steps and scores each one on food-v1. See [How to run an evolution](how-to/run-an-evolution.md).
- Made world steps about 25 times faster without a change to JaxLife. `build_world` wraps the agent's `reproduce`, so it makes random genomes only on steps that add random agents. JaxLife made them for every agent slot on every step, which used about 95% of the step time. The world states stay the same.
- Added the experiment dashboard (`evolutionary_neural_networks.dashboard`). It edits experiments in `experiments/`, starts and stops trainer runs, and shows and compares their learning curves. See [How to use the experiment dashboard](how-to/use-the-experiment-dashboard.md).
- Added the stage 1 Hebbian brain (`hebbian`). Weights start at zero in each life. They change with a three-factor rule, with the energy change as the global signal. The genome holds only the rule. See the stage 1 section in ADR `0003`.
- Added the **World** panel to the dashboard run page. It starts the world viewer on a saved step of the run and shows it in the page. Added `--start-paused` to the viewer.
- Added the first stage 1 results to ADR `0003`. Learning during life gives 4 times more food than a zero learning rate. But the world does not choose good foragers. The mixed population favours the Hebbian agents because they reproduce more often.
- Made food scarce in the food world: 1 new food item per step instead of 4. A sweep of 1, 2, and 3 items showed that with 1 item, the population stays at about 42 of 64 agents. So the share of food that each agent finds decides whether it lives and has children. The food-v1 benchmark does not change.
- Changed reproduction in the food world. A child needs at least 96 parent energy. The parent pays 48 for a child that starts with 32, so each birth takes energy out of the world. JaxLife's own cost scaled with the number of agents and made energy when there were few agents. A birth now gives the Hebbian brain `M(t) = +1`.
- Recorded the results with scarce food and with the new reproduction rules in ADR `0003`. With the new rules the populations go up and down in cycles of 2,000 to 3,000 steps and often die out. Each extinction replaces the evolved agents with random agents.
- Added the [handoff of 2026-11-30](explanation/handoff-2026-11-30.md): status, results, the research about population cycles, and the next changes.

## 2026-12-01

- Added the curriculum plan (one new difficulty at a time, up to farming and predators) and the memory options to ADR `0003`. Added a short version to the handoff of 2026-11-30.
- Added food decay to the food world: each step, each cell loses a part of its food (`FOOD_DECAY`, option `--food-decay`). The food-v1 benchmark does not change.
- Tested food decay and the food input in ADR `0003` ("Results with food decay"). The new food world defaults are 4 food items for each step and 0.1% decay. With these, the population stays at 30 to 40 agents and does not die out.
- Added `--save-genomes N` to the benchmark: it saves the genomes of the N scored agents that eat the most food to `genomes.npz`, with the world config. The results now also give the food and skill of each agent. See [How to measure agent performance](how-to/measure-agent-performance.md).
- Added leaky hidden neurons and plastic recurrent connections to the Hebbian brain. Snapshots and genome files from before this change load with the memory off, and these agents act as before. See ADR `0003`, "Leaky neurons and recurrent connections".
- Added `--mut-std` to the trainer. With `--load`, the food and reproduction options now change the config of the snapshot. See [How to run an evolution](how-to/run-an-evolution.md).
- After an extinction, the food world now adds children of the agents that lived longest, not random agents (`--reseed`). Recorded the food density results in ADR `0003`.
- Added inherited starting weights to the Hebbian genome. Older genomes get zero starting weights and act as before. See ADR `0003`, "Inherited starting weights".
- Added proposed ADR `0004`: predictive coding as a dense, local learning signal for the Hebbian brain, after the runs with inherited starting weights.
- Recorded lessons from studies of evolved plasticity (scime atlas) in ADR `0003`. The plan: a frozen-plasticity score, direct selection in the arena, an Oja term, and worlds that change during a life. Added homeostasis to ADR `0004`. Added 8 papers to the reference list.
- Fixed two faults in the restarts after an extinction. The ranking kept agents from long ago, so evolution stopped. Then all agents of a generation were parents, so there was no selection. Now the 4 agents that lived longest since the last refill are the parents (`--reseed-parents`).
- Recorded the results of restarts with 4 parents in ADR `0003`. The skill rose a little, but age at death still fell. Selection inside the world is too noisy, so the next step is direct selection in the arena.
- Added direct selection in the food-v1 arena (`python -m evolutionary_neural_networks.es`). See [How to run an evolution](how-to/run-an-evolution.md).
- Added JaxLife patch `0004`. In the arena, only the living agent acts, and the world does not copy genomes for births. The food-v1 results do not change, and the arena is about 15 times faster. Apply it as the `README.md` file shows.
- Recorded the results of direct selection in the arena in ADR `0003`. Fresh genomes reached a food-v1 skill of 1.5, but learning adds nothing to them.
- Added food in patches (`--food-patches`, `--food-patch-radius`, `--food-patch-move-every`) and the `patch-v1` benchmark with patches that move. Arena selection now also scores the best genomes with learning off. See ADR `0003`, "Food in patches".
- Added lakes that agents cannot enter (`--water-bodies`, `--water-radius`) and the `water-v1` benchmark. See ADR `0003`, "Lakes".
- Fixed the review 001 issues in arena selection, restarts, and patch `0004`. Arena selection now uses separate validation seeds during the search and scores the benchmark seeds `0` to `31` only at the end. It also saves `next_train_seed`, shifts training seeds by `--seed`, logs `skill_rank0`, breaks ties at random, and checks all options. Evolved restarts now reject partial refills, and patch `0004` documents its preconditions. See [How to run an evolution](how-to/run-an-evolution.md).
- New worlds now have 8 moving food patches, with a minimum distance between patch centers (`--food-patch-min-distance`). Added the `patch-v2` and `water-v2` benchmarks, and recorded the first `patch-v1` runs in ADR `0003`.
- Added the plasticity ablation suite (`experiments/ablate_plasticity.py`) and recorded the results in ADR `0003`. In `es-patch-fresh`, about a third of the gain is cross-seed self-assembly and two thirds is contingent online `M(t)` adaptation (`l2` and `lr`, strong with noise off). `es-patch-from-food` is a static solver (106.8 food with learning and noise off), and `best-es-fresh-810` relies heavily on `retain`.
- Replaced greedy-normalized skill with `food` and `food_share` (`food / food_spawned`) as primary scores, added the scripted `forager` reference, and marked `skill` deprecated. Added the `cue-v1` (food against poison reversal) and `flip-v1` (movement-axis flip) benchmarks and their open-world options (`--food-cues`, `--motor-flip`). Recorded all baseline results in ADR `0003` and updated [How to measure agent performance](how-to/measure-agent-performance.md).
- Recorded the `patch-v2` arena runs in ADR `0003`.
- Added arenas on a 64 by 64 map (`food-64`, `patch-64`, `water-64`, `cue-64`, `flip-64`) and made the patch arenas faster. See ADR `0003`, "Arenas on a 64 by 64 map".
- Added an Oja term to the Hebbian rule (off for older genomes) and the mild-poison arenas `cue-mild-v1` and `cue-mild-64`. See ADR `0003`, "Oja term and mild poison".
- Recorded the six `cue-v1`, `flip-v1`, `cue-64`, and `flip-64` arena runs and ablations in ADR `0003`. None evolved online rule adaptation; all fell back to static one-polarity, one-axis, or decay-driven tactics. Updated `experiments/ablate_plasticity.py` to include the Oja term and an `oja_off` arm.
- Added random-appearance cue arenas (`cue-rand-v1`, `cue-rand-64`, and `--food-cue-random`) with per-episode random colours in `[-1, -0.25] U [0.25, 1]` (`|c_A - c_B| >= 0.5`), mild poison (`0.25`), and adaptive `ForagerBrain` colour discovery. Recorded baselines in ADR `0003` and updated [How to measure agent performance](how-to/measure-agent-performance.md).
- Recorded the two 600-generation `cue-rand-v1` arena runs in ADR `0003`. Fresh with Oja reached 24.5 food (21.8 off), and from `best-patch-fresh-600` reached 26.8 (13.4 off). Both stayed far under `greedy` (132.3) and `forager` (1,318.9).
- Added the one-bite cue-learning diagnostics (`experiments/diagnose_one_bite.py`, `experiments/diagnose_arena_cue.py`) and recorded the findings in ADR `0003`. Unmodified `HebbianBrain` and arena ES solve 1-bite association in isolation (0.911 to 0.998 accuracy). In 2D arenas, spatial non-sharing across 81 pixels, negative travel `M(t)` erosion, and the static single-polarity trap stop learning. A 6-weight shared plastic cell-valence receptor jumped unmodified `best-es-fresh-810` to 452.8 on `cue-mild-v1` and 558.5 on `cue-rand-v1` (vs 63.9 and 71.1 off).
- Added the `growing` brain (`brains/growing.py`, leaving `brains/hebbian.py` unchanged) for ADR `0003` stages 2 to 4. It adds a masked CTRNN (`H_max = 64`), gene-free walking-cost `M(t)`, size energy cost, and lifetime Hebbian RigL growth and pruning. It also adds neuron split/delete mutations, light NEAT speciation, mixed-arena ES, and `--held-out` scoring. Recorded verification runs (`es-grow-patch2` gen 320, `es-grow-mixed` gen 130) and `growing` against `hebbian` comparisons in ADR `0003`, and updated [How to run an evolution](how-to/run-an-evolution.md).

## 2026-12-02

- Audited all 14 arenas with `forager` on 96 seeds. Added winnable patch and water arenas (`patch-v3`, `water-v3`, `patch-64-v2`, `water-64-v2`) using `START_NEAR_FOOD = 3`, keeping `v1`/`v2` unchanged.
- Updated `es/search.py` and `es/__main__.py` to keep prior elites on ties and save peak-validation elites to `genomes-best.npz`. Also fixed held-out reference scoring and capped chunk batch size (`min(batch, jobs)`) for a 5 times mixed-arena speedup.
- Recorded 600-generation `growing` (`H_max = 32`) and `hebbian` runs on `patch-v3` and mixed arenas in ADR `0003`. `es-grow-patch3` reached `935.8` ON against `571.0` OFF (`rank0` `1,013.0`, 58 synapses) and `es-grow-mixed3` reached `622.1` on unseen `water-64-v2` and `77.4` on `cue-rand-v1` (48 synapses).
- Added and revised draft [ADR 0005](adr/0005-cooperative-ecosystem-design.md) for a biologically grounded cooperative ecosystem. It defines clonal against mixed fitness stages, JaxLife channel reuse, physical `hit` combat, ES-first sexual crossover, social metrics, matched-input controls, and later cultural transmission.
- Added ADR `0005` step 1 (`GROW_SOCIAL`, `GROW_VIEW_AGENTS`, `GROW_MSG_CHANNELS`, `VISION_RANGE`, `HEAR_RANGE`, all off by default). Wired `obs.agents` neighbour/message inputs and JaxLife `message_other` / `self_message` / `other_message` outputs into `GrowingBrain`, added `sensory_range_rules` in `world/setup.py`, and added `num_alive` (`ACT_SLOTS = num_alive`) multi-agent fast-path support in `bench/arena.py`. Checked exact `patch-v3` parity (`es-grow-patch3`: `935.8`) and 3-agent fast-against-slow parity.
