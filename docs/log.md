# Knowledge bundle log

This file records milestones for the `docs/` Open Knowledge Format (`OKF` v0.2) bundle.
Git history and merged pull requests record each change.
Do not add an entry for each pull request (the [contributing guide](../CONTRIBUTING.md) gives the reason).
Entries before 2026-12-15 record changes one at a time.

## 2026-11-30

- Created the repository from the general project template.
- Added the `MADR` template `0000`, ADR `0001` (documentation and STE linting), and ADR `0002` (source layout and code style).
- Configured Vale linting with ASD-STE100 rules (`.vale/styles/STE/`), Google style rules (`.vale/styles/Google/`), and the `Project` vocabulary.
- Added the reference list [Hebbian networks with global signaling: papers](reference/hebbian-global-signaling-papers.md).
- Added neuroplasticity and neurogenesis papers to the same reference list.
- Added draft ADR `0003`: first ideas and open options for Hebbian agents. The agents grow, pay energy for their size, and live in a JaxLife world that gets harder.
- Added papers on energy cost of network size, environments that get harder, growing networks, Hebbian rules, and JAX tools to the reference list.
- Added the JaxLife web viewer (`evolutionary_neural_networks.viewer`) and `how-to/run-the-jaxlife-viewer.md` (retired in ADR 0015).
- Added JaxLife patch `0002`: children now copy the genome of the agent that reproduced, and each parameter array gets its own mutation noise. Added map zoom and pan to the viewer.
- Added papers on connection growth (NEAT, SET, Deep Rewiring, RigL) and credit assignment without backpropagation (GHL, feedback alignment, DFA, e-prop) to the reference list. Added the masked-connection idea, the current leaning for the first experiment, and GHL-based options to draft ADR `0003`.
- Recorded the baseline in draft ADR `0003`. Evolved JaxLife LSTM agents share one population with the Hebbian agents. They compete for the same slots and pay no size cost.
- Added the food-only world (random food that stays in place) and reference brains (random, still, greedy). Added a population that mixes brain types (JaxLife's LSTM and a placeholder MLP).
- Added JaxLife patch `0003`: per-agent food and death data in the step metrics, and a terrain view that wraps around the map edges.
- Set the food world's movement to 4 times JaxLife's speed at the same cost per step. Set food items to 32 energy, so that foraging can pay.
- Added run metrics for each brain type, run logs, population snapshots, and the food-v1 benchmark. See `how-to/measure-agent-performance.md` (retired in ADR 0015).
- Added the headless trainer (`evolutionary_neural_networks.train`). It saves snapshots at fixed steps and scores each one on food-v1. See `how-to/run-an-evolution.md` (retired in ADR 0015).
- Made world steps about 25 times faster without a change to JaxLife. `build_world` wraps the agent's `reproduce`, so it makes random genomes only on steps that add random agents. JaxLife made them for every agent slot on every step, which used about 95% of the step time. The world states stay the same.
- Added the experiment dashboard (`evolutionary_neural_networks.dashboard`). It edits experiments in `experiments/`, starts and stops trainer runs, and shows and compares their learning curves. See `how-to/use-the-experiment-dashboard.md` (retired in ADR 0015).
- Added the stage 1 Hebbian brain (`hebbian`). Weights start at zero in each life. They change with a three-factor rule, with the energy change as the global signal. The genome holds only the rule. See the stage 1 section in ADR `0003`.
- Added the **World** panel to the dashboard run page. It starts the world viewer on a saved step of the run and shows it in the page. Added `--start-paused` to the viewer.
- Added the first stage 1 results to ADR `0003`. Learning during life gives 4 times more food than a zero learning rate. But the world does not choose good foragers. The mixed population favours the Hebbian agents because they reproduce more often.
- Made food scarce in the food world: 1 new food item per step instead of 4. A sweep of 1, 2, and 3 items showed that with 1 item, the population stays at about 42 of 64 agents. So the share of food that each agent finds decides whether it lives and has children. The food-v1 benchmark does not change.
- Changed reproduction in the food world. A child needs at least 96 parent energy. The parent pays 48 for a child that starts with 32, so each birth takes energy out of the world. JaxLife's own cost scaled with the number of agents and made energy when there were few agents. A birth now gives the Hebbian brain `M(t) = +1`.
- Recorded the results with scarce food and with the new reproduction rules in ADR `0003`. With the new rules the populations go up and down in cycles of 2,000 to 3,000 steps and often die out. Each extinction replaces the evolved agents with random agents.
- Added the handoff of 2026-11-30: status, results, the research about population cycles, and the next changes.

## 2026-12-01

- Added the curriculum plan (one new difficulty at a time, up to farming and predators) and the memory options to ADR `0003`. Added a short version to the handoff of 2026-11-30.
- Added food decay to the food world: each step, each cell loses a part of its food (`FOOD_DECAY`, option `--food-decay`). The food-v1 benchmark does not change.
- Tested food decay and the food input in ADR `0003` ("Results with food decay"). The new food world defaults are 4 food items for each step and 0.1% decay. With these, the population stays at 30 to 40 agents and does not die out.
- Added `--save-genomes N` to the benchmark: it saves the genomes of the N scored agents that eat the most food to `genomes.npz`, with the world config. The results now also give the food and skill of each agent. See `how-to/measure-agent-performance.md` (retired in ADR 0015).
- Added leaky hidden neurons and plastic recurrent connections to the Hebbian brain. Snapshots and genome files from before this change load with the memory off, and these agents act as before. See ADR `0003`, "Leaky neurons and recurrent connections".
- Added `--mut-std` to the trainer. With `--load`, the food and reproduction options now change the config of the snapshot. See `how-to/run-an-evolution.md` (retired in ADR 0015).
- After an extinction, the food world now adds children of the agents that lived longest, not random agents (`--reseed`). Recorded the food density results in ADR `0003`.
- Added inherited starting weights to the Hebbian genome. Older genomes get zero starting weights and act as before. See ADR `0003`, "Inherited starting weights".
- Added proposed ADR `0004`: predictive coding as a dense, local learning signal for the Hebbian brain, after the runs with inherited starting weights.
- Recorded lessons from studies of evolved plasticity (scime atlas) in ADR `0003`. The plan: a frozen-plasticity score, direct selection in the arena, an Oja term, and worlds that change during a life. Added homeostasis to ADR `0004`. Added 8 papers to the reference list.
- Fixed two faults in the restarts after an extinction. The ranking kept agents from long ago, so evolution stopped. Then all agents of a generation were parents, so there was no selection. Now the 4 agents that lived longest since the last refill are the parents (`--reseed-parents`).
- Recorded the results of restarts with 4 parents in ADR `0003`. The skill rose a little, but age at death still fell. Selection inside the world is too noisy, so the next step is direct selection in the arena.
- Added direct selection in the food-v1 arena (`python -m evolutionary_neural_networks.es`). See `how-to/run-an-evolution.md` (retired in ADR 0015).
- Added JaxLife patch `0004`. In the arena, only the living agent acts, and the world does not copy genomes for births. The food-v1 results do not change, and the arena is about 15 times faster. Apply it as the `README.md` file shows.
- Recorded the results of direct selection in the arena in ADR `0003`. Fresh genomes reached a food-v1 skill of 1.5, but learning adds nothing to them.
- Added food in patches (`--food-patches`, `--food-patch-radius`, `--food-patch-move-every`) and the `patch-v1` benchmark with patches that move. Arena selection now also scores the best genomes with learning off. See ADR `0003`, "Food in patches".
- Added lakes that agents cannot enter (`--water-bodies`, `--water-radius`) and the `water-v1` benchmark. See ADR `0003`, "Lakes".
- Fixed the review 001 issues in arena selection, restarts, and patch `0004`. Arena selection now uses separate validation seeds during the search and scores the benchmark seeds `0` to `31` only at the end. It also saves `next_train_seed`, shifts training seeds by `--seed`, logs `skill_rank0`, breaks ties at random, and checks all options. Evolved restarts now reject partial refills, and patch `0004` documents its preconditions. See `how-to/run-an-evolution.md` (retired in ADR 0015).
- New worlds now have 8 moving food patches, with a minimum distance between patch centers (`--food-patch-min-distance`). Added the `patch-v2` and `water-v2` benchmarks, and recorded the first `patch-v1` runs in ADR `0003`.
- Added the plasticity ablation suite (`experiments/ablate_plasticity.py`) and recorded the results in ADR `0003`. In `es-patch-fresh`, about a third of the gain is cross-seed self-assembly and two thirds is contingent online `M(t)` adaptation (`l2` and `lr`, strong with noise off). `es-patch-from-food` is a static solver (106.8 food with learning and noise off), and `best-es-fresh-810` relies heavily on `retain`.
- Replaced greedy-normalized skill with `food` and `food_share` (`food / food_spawned`) as primary scores, added the scripted `forager` reference, and marked `skill` deprecated. Added the `cue-v1` (food against poison reversal) and `flip-v1` (movement-axis flip) benchmarks and their open-world options (`--food-cues`, `--motor-flip`). Recorded all baseline results in ADR `0003` and updated `how-to/measure-agent-performance.md` (retired in ADR 0015).
- Recorded the `patch-v2` arena runs in ADR `0003`.
- Added arenas on a 64 by 64 map (`food-64`, `patch-64`, `water-64`, `cue-64`, `flip-64`) and made the patch arenas faster. See ADR `0003`, "Arenas on a 64 by 64 map".
- Added an Oja term to the Hebbian rule (off for older genomes) and the mild-poison arenas `cue-mild-v1` and `cue-mild-64`. See ADR `0003`, "Oja term and mild poison".
- Recorded the six `cue-v1`, `flip-v1`, `cue-64`, and `flip-64` arena runs and ablations in ADR `0003`. None evolved online rule adaptation; all fell back to static one-polarity, one-axis, or decay-driven tactics. Updated `experiments/ablate_plasticity.py` to include the Oja term and an `oja_off` arm.
- Added random-appearance cue arenas (`cue-rand-v1`, `cue-rand-64`, and `--food-cue-random`) with per-episode random colours in `[-1, -0.25] U [0.25, 1]` (`|c_A - c_B| >= 0.5`), mild poison (`0.25`), and adaptive `ForagerBrain` colour discovery. Recorded baselines in ADR `0003` and updated `how-to/measure-agent-performance.md` (retired in ADR 0015).
- Recorded the two 600-generation `cue-rand-v1` arena runs in ADR `0003`. Fresh with Oja reached 24.5 food (21.8 off), and from `best-patch-fresh-600` reached 26.8 (13.4 off). Both stayed far under `greedy` (132.3) and `forager` (1,318.9).
- Added the one-bite cue-learning diagnostics (`experiments/diagnose_one_bite.py`, `experiments/diagnose_arena_cue.py`) and recorded the findings in ADR `0003`. Unmodified `HebbianBrain` and arena ES solve 1-bite association in isolation (0.911 to 0.998 accuracy). In 2D arenas, spatial non-sharing across 81 pixels, negative travel `M(t)` erosion, and the static single-polarity trap stop learning. A 6-weight shared plastic cell-valence receptor jumped unmodified `best-es-fresh-810` to 452.8 on `cue-mild-v1` and 558.5 on `cue-rand-v1` (vs 63.9 and 71.1 off).
- Added the `growing` brain (`brains/growing.py`, leaving `brains/hebbian.py` unchanged) for ADR `0003` stages 2 to 4. It adds a masked CTRNN (`H_max = 64`), gene-free walking-cost `M(t)`, size energy cost, and lifetime Hebbian RigL growth and pruning. It also adds neuron split/delete mutations, light NEAT speciation, mixed-arena ES, and `--held-out` scoring. Recorded verification runs (`es-grow-patch2` gen 320, `es-grow-mixed` gen 130) and `growing` against `hebbian` comparisons in ADR `0003`, and updated `how-to/run-an-evolution.md` (retired in ADR 0015).

## 2026-12-02

- Audited all 14 arenas with `forager` on 96 seeds. Added winnable patch and water arenas (`patch-v3`, `water-v3`, `patch-64-v2`, `water-64-v2`) using `START_NEAR_FOOD = 3`, keeping `v1`/`v2` unchanged.
- Updated `es/search.py` and `es/__main__.py` to keep prior elites on ties and save peak-validation elites to `genomes-best.npz`. Also fixed held-out reference scoring and capped chunk batch size (`min(batch, jobs)`) for a 5 times mixed-arena speedup.
- Recorded 600-generation `growing` (`H_max = 32`) and `hebbian` runs on `patch-v3` and mixed arenas in ADR `0003`. `es-grow-patch3` reached `935.8` ON against `571.0` OFF (`rank0` `1,013.0`, 58 synapses) and `es-grow-mixed3` reached `622.1` on unseen `water-64-v2` and `77.4` on `cue-rand-v1` (48 synapses).
- Added and revised draft [ADR 0005](adr/0005-cooperative-ecosystem-design.md) for a biologically grounded cooperative ecosystem. It defines clonal against mixed fitness stages, JaxLife channel reuse, physical `hit` combat, ES-first sexual crossover, social metrics, matched-input controls, and later cultural transmission.
- Added ADR `0005` step 1 (`GROW_SOCIAL`, `GROW_VIEW_AGENTS`, `GROW_MSG_CHANNELS`, `VISION_RANGE`, `HEAR_RANGE`, all off by default). Wired `obs.agents` neighbour/message inputs and JaxLife `message_other` / `self_message` / `other_message` outputs into `GrowingBrain`, added `sensory_range_rules` in `world/setup.py`, and added `num_alive` (`ACT_SLOTS = num_alive`) multi-agent fast-path support in `bench/arena.py`. Checked exact `patch-v3` parity (`es-grow-patch3`: `935.8`) and 3-agent fast-against-slow parity.
- Completed ADR `0005` step 2 (`coop-v1` Stage A clonal arena, `coop-v1-ctrl` solo control, clonal group scoring in `es/search.py`, and `experiments/ablate_social.py`). Recorded 600-generation `es-grow-coop1` and `es-grow-coop1-ctrl` results in ADR `0005`. Group training grew a larger visual-recurrent brain (`76.9` synapses and `23.5` hidden neurons against `52.5` and `12.5`) and beat the solo control on `coop-v1` (`1,187.1` against `647.4`). It also beat the solo control on `coop-v1-ctrl` (`1,550.9` against `1,194.1`), with `0.0` message ablation drop.
- Added the 32-seed noise-matched Step 2 control (`es-grow-coop1-ctrl-s32`) in ADR `0005`. Matching `32` agent-lives per genome shrank the Step 2 synapse gap by `76%` to `86%` (`+2.6` to `+5.9`). Group training still kept `+6.1` to `+8.8` more hidden neurons and higher held-out food (`1,187.1` against `859.2` group, `1,550.9` against `1,312.7` solo).
- Completed ADR `0005` step 3 (`pred-v1`, `pred-v1-ctrl`, physical `hit`-based predators in `world/setup.py`, `GROW_CROP_VISION`, and `--group-mode mixed`). Four arena GPU optimizations gave a `4.4` times speedup with `0.00e+00` parity on 6 arenas (`3.05e-05` on `pred-v1`). Recorded 600-generation noise-matched Stage A clonal, Stage B mixed, solo control, and invasion results in ADR `0005`. Stage A evolved restrained combat (`hit_mean = 0.074`, `5.22` predator kills, `1,212.4` food, `+13.5` to `+15.8` synapses over solo control). Stage B evolved constant conspecific hitting (`hit_mean = 0.965`) that invades Stage A (`1,198.5` against `956.8` in `3A + 1B`) and causes a `41%` Tragedy of the Commons (`712.9` food in `4B`). Signaling stayed non-functional because a lone agent can still solo-kill a `24`-HP predator.
- Completed ADR `0005` step 4 ES crossover (`crossover_growing` with Jaccard overlap gating in `brains/growing.py`, `--crossover-rate` and `--crossover-overlap` in `es/search.py` and `es/__main__.py`). Across 4 paired 600-generation runs, `--crossover-rate 0.5` won 3 (`patch-v3` seed 0: `1,135.2` against `894.9`; `patch-v3` seed 1: `1,195.0` against `998.5`; `mixed3`: `3.27%` against `2.61%`, unseen `water-64-v2` `849.3` against `623.5`, `+36%`) and lost 1 (`pred-v1` Stage A: `1,034.7` against `1,170.4`). Open-world mating stays deferred until open-world selection works.
- Added evolved unlabeled artificial hormones (`GROW_HORMONES`, `--grow-hormones`, `hormones_off`, default `0` = off) in `brains/growing.py`, `world/config.py`, and `es/__main__.py`. Recorded draft [ADR 0006](adr/0006-evolved-artificial-hormones.md) and verified literature references (GasNets 1998, Doya 2002, Neal and Timmis 2003, Soltoggio et al. 2008, ANML 2020) in [hebbian-global-signaling-papers.md](reference/hebbian-global-signaling-papers.md). On 5-arena `mixed3` (600 gens, `--grow-hormones 4`), evolved hormones broke the static-solver trap with `70%` fewer synapses (`18.4` against `61.6`). Held-out scores jumped to `187.8` on `cue-rand-v1` (beating `greedy = 132.3`), `259.6` on `flip-v1`, and `654.2` on `food-v1`, with `84%` to `98%` causal drops under `hormones_off`.
- Added `pred-v2` and `pred-v2-ctrl` (`HIT_COST = 1.5`, `PRED_INITIAL_ENERGY = 44.0`, `PRED_REGEN = 4.0`, physical `PRED_CARCASS_FOOD = 256.0` 5-cell meat drop on predator death) and recorded 600-generation noise-matched results in ADR `0005`. Higher `HIT_COST` eliminated `pred-v1`'s Stage B Hawk-Dove collapse (`to_hit_out = 0.0`, `hit_mean = 0.0067`, Stage B `491.2` against Stage A `476.3`). Both Stage A (`+36.8%`) and Stage B (`+25.7%`) showed the first true `group > solo` advantage for identical evolved genomes. Gains came from predator evasion and selfish-herd dilution (`0.0` predator kills; Stag Hunt coordination valley).
- Verified ADR `0006` hormones with a second seed (`hrm4-s1`), within-life polarity and quadrant checks, and fair per-weight costing (`GROW_COST_HORMONE = 0.0002`, `hrm4-costed`). Within-survivor checks showed `cue-rand-v1` was survivor bias plus stronger one-polarity foraging (`299` to `369` on `edible > poison`, `25` to `34` on `edible < poison`), not online colour learning. Fair costing cut active hormone weights (`206.5 -> 120.0`, `138.4` total weights) and still improved peak share (`3.07%`), `water-64-v2` (`563.4`), and 2-quadrant `flip-v1` (`288.3`).
- Completed ADR `0005` step 5 baseline (`GROW_IMITATION`, `culture-v1`, 2-generation `Arena.run_two_gen`, and `experiments/ablate_culture.py`) plus the unseen mid-life reversal drop-in plasticity suite (`reversal-cue-v1`, `reversal-flip-v1`, `experiments/test_plasticity_dropin.py`). On `culture-v1`, cross-fostered newborns ate `+6.0` more than solo orphans (`16.8` against `10.8`), while `imitation_off` (`16.2`) and `learning_off` (`15.9`) showed the gain was spatial local enhancement, not cultural colour learning. On unseen `reversal-flip-v1`, `freeze_at_200` (`103.8` against `live = 93.8`, `learning_off = 56.3`) proved that post-reversal gains came from pre-reversal self-assembly, not mid-life reversal learning.
- Implemented and measured [ADR 0004](adr/0004-predictive-coding-learning-signal.md) (`GROW_PREDICTIVE`, `--grow-predictive`, `pc_off`, and `experiments/ablate_pc.py`) inside `GrowingBrain` (`brains/growing.py`). Across 2 paired 600-generation `patch-v3` seeds and 1 paired `mixed3` run, local predictive coding and loop alignment worked cleanly. Within-survivor `pc_err_mse` fell `41%` to `44%`, and `cos(Q, P_h^T)` rose from near `0` to `+0.63`..`+0.97` with zero weight transport. However, PC failed the task and causal measurements (`patch-v3` 2-seed mean `-8.2%`, `mixed3` share `2.56%` against `3.27%`, `food-v1` `213.4` against `380.1`). Causal `pc_off` deltas stayed near zero across 12 arena tests, and `hebb_off` showed instinct erosion. Marked ADR `0004` rejected as default while keeping `--grow-predictive` optional.
- Added un-hardcoded phasic hormone contrast (`GROW_HORMONES_PHASIC`, `--grow-hormones-phasic`, `phasic_off`) and local differential Hebbian / STDP (`GROW_STDP`, `--grow-stdp`, `stdp_off`) in `brains/growing.py`, with 6 verified papers in [hebbian-global-signaling-papers.md](reference/hebbian-global-signaling-papers.md) and `experiments/ablate_phasic_stdp.py`. On paired 600-generation `mixed3` (`GROW_HORMONES = 4`, `GROW_COST_HORMONE = 0.0002`), `phasic_off` caused a `-45.0` drop on `food-v1` (`581.7` against `536.7`) and `flip-v1` reached `337.0` (`2`-quadrant). However, `stdp_off` had near-zero effect, `cue-rand-v1` stayed one-polarity (`273.6` against `40.3`), `reversal-flip-v1` showed no post-reversal adaptation (`freeze_at_200 = 308.8` against `live = 302.9`), and navigation collapsed (`patch-v3 = 99.4`, `water-64-v2 = 122.0`). Recorded in [ADR 0006](adr/0006-evolved-artificial-hormones.md); both flags stay off by default.
- Added the 4-weight evolved translation-invariant plastic retina (`GROW_RETINA`, `--grow-retina`, `retina_off`) to `brains/growing.py`. Ran a 2 by 2 mid-life reversal matrix (`{revmix, revcue} x {no-retina, +retina}`, 600 gens, seed 0) recorded in [ADR 0003](adr/0003-growing-hebbian-agents-and-environment.md). In `es-grow-revcue-retina-s0`, evolution discovered fast 1-bite retinal plasticity (`ret_eta = 0.50`, `ret_trace = 0.15`, `ret_decay = 0.024`) and achieved the project's first causally proven online mid-life reversal learning. On `reversal-cue-v1`, `live` ate `3.39` times more post-reversal food than `freeze_at_200` (`53.9` against `15.9`, `total 161.8`, `rank0 199.2`) and cut `post_poison_frac` by `24.2` percentage points (`0.632 -> 0.390`). It also transferred zero-shot to unseen `cue-rand-v1` (`109.4`, `rank0 148.1`, dropping to `46.1` under `retina_off` and `29.1` under `learning_off`), whereas `revcue-ctrl` failed transfer (`71.6` against `102.2` off).
- Re-tested ADR 0005 Step 5 (`culture-v1`) with `--grow-retina` and un-hardcoded observational retinal plasticity (`ret_soc_eat_w`, `ret_soc_de_w`, `ret_e_soc`), plus optional peer-death penalties (`DEATH_PENALTY` / `--death-penalty` and `--death-fitness-penalty`) recorded in [ADR 0005](adr/0005-cooperative-ecosystem-design.md). `es-grow-culture1-retina-s0` (400 gens, `12.9` min) jumped `4.25` times over the non-retina baseline (`160.9` held-out, `201.4` best val against `37.9` / `44.5`). It also tripled cross-fostered newborn food (`55.1` live / `66.9` `imitation_off` against `36.8` `retina_off`) and let conspecific demonstrators survive into phase 2 (`19.3` food against `0.0`). Yet `imitation_off` still beat `live` (`66.9` against `55.1`), showing individual 1-bite retinal learning instead of cultural teaching under simultaneous-clone training. Added `DEATH_PENALTY` (world energy drain and negative `M(t)` shock on every survivor when any peer dies) and `--death-fitness-penalty` (ES survival-shortfall penalty) to incentivize keeping every groupmate alive.

## 2026-12-03

- Added bounded stomach cap (`MAX_ENERGY`, `--max-energy`), 1-item per-agent storage slot (`ALLOW_CARRY`, `--allow-carry`, `CARRY_CAPACITY = 32`, `CARRY_MOVE_COST = 0.1`), and `provision-v1` costly-reproduction benchmarks (`MAX_ENERGY = 104`, `REPRODUCE_THRESHOLD = 96`, `REPRODUCE_COST = 76`, `DEATH_PENALTY = 8`). Ran a 17-run overnight evolution and causal ablation suite compiled in [2026-12-03 Overnight Experiments Report](reports/2026-12-03-overnight-experiments.md).
- Overnight milestones: `--grow-retina` solved symmetric both-polarity `cue-rand-v1` (`447.4`; `ed > po 395.5`, `ed < po 493.1`; `4.50` times zero-shot `reversal-cue-v1` over `freeze_at_200`) and replicated `reversal-cue-v1` on seed 1 (`486.8` final; `5.84` times `freeze_at_200`). Phasic+tonic hormones solved all four quadrants of `flip-v1` (`541.2`; `-299.5` under `phasic_off`) and achieved the first `+34.3%` causal online motor-reversal gain over `freeze_at_200` on `reversal-flip-v1` (`521.8`). A 15-synapse brain combined both reversals (`231.2` / `462.6`) plus zero-shot `cue-rand-v1` (`252.8`). Peer-death penalties lifted `pred-v2` clonal food `+48.6%` to `707.7`. Behavioral auditing on `provision1-s1` caught and fixed a simultaneous same-cell `vmap` pickup duplication exploit (`world/setup.py`); clean 2-seed conserved `provision-v1` averaged `1,324.7` against `1,175.5` no-carry (`+12.7%`, with `-41.5` and `-49.8` `carry_off` drops).
- Added information-asymmetry mechanisms for referential signaling: `SCOUT_VISION_RANGE` (`--scout-vision-range`), `ASYM_CUE_POLARITY` (`--asym-cue-polarity`), `SPAWN_MIN_SEP` / `SPAWN_MAX_SEP`, un-hardcoded top-down retinal modulation (`ret_msg_w`, `ret_scent_w` in `brains/growing.py`), two asymmetric benchmarks (`signal-cue-v1`, `scout-pred-v1`), and role-split / polarity-MI diagnostics in `experiments/ablate_social.py`. Fixed a `train_scores` mock-bypass regression in `es/search.py` (`148/148` CPU tests pass).
- Completed 2,000-gen `signal-cue-v1` (`es-grow-signal-cue1-retina-s0-2000`) and 1,000-gen `scout-pred-v1` (`es-grow-scout-pred1-s0`) runs and role-split causal ablations in [ADR 0005](adr/0005-cooperative-ecosystem-design.md). Both runs created large scout-against-peer fitness gaps (`397.5` against `255.7` in `signal-cue-v1`; `745.4` against `444.3` in `scout-pred-v1`). Neither evolved causal referential signaling (`role1` `msg_zero`/`msg_shuffled` drops stayed flat at `-9.0`/`-8.9` and `-2.2`/`-1.1`), isolating the sparse sender-receiver bootstrap valley.

## 2026-12-04

- Added evolution search runs (`log.jsonl`) to the experiment dashboard, and a section about them to `how-to/use-the-experiment-dashboard.md` (retired in ADR 0015).
- Added the arena replay. It shows one benchmark episode of the genomes of an evolution search run. Use the viewer option `--arena` or the **Arena** panel of the dashboard.
- Added the `scout-pred-v2` benchmark (`1` predator) and the death measurements to ADR `0005`. The viewer now shows the scout. Updated `how-to/use-the-experiment-dashboard.md` (retired in ADR 0015).

## 2026-12-05

- Added the `scout-pred-v2-wide` benchmark (`3` view agents, `4` message channels). Recorded 6 `scout-pred-v2` runs in [the `scout-pred-v2` report](reports/2026-12-05-scout-pred-v2-experiments.md) and ADR `0005`. More inputs, more starting structure, and hormones made the search faster, but no run evolved referential signaling.

## 2026-12-08

- Wrote the [architecture overview](explanation/architecture-overview.md): the main parts, the growing brain and its optional modules, the other brains, and the two evolution modes.
- Added ADR `0007`: the experiment dashboard is now small modules around a registry of run kinds, a route table, and native ES modules on the page.

## 2026-12-09

- Added [How to run on a vast.ai box](how-to/run-on-vast-ai.md), with `scripts/pack_remote.sh`, `scripts/setup_remote.sh`, and the pinned `requirements-gpu.txt`.
- Added proposed ADR `0008` for the dashboard: a new visual design, run summary tiles, and SVG charts with hover. It also adds an arena replay view with messages and brain activity, and manual run and arena controls.
- Added a world editor to ADR `0008`. It has brushes for food, poison, water, and land, and tools for patches, predators, and agents. It also has rule and ablation panels, saved maps, and reproducible branches.
- Added map benchmarks to ADR `0008`: a saved map can become a fixed, versioned benchmark. Made visual quality the first priority, with screenshots in each pull request.
- Added ADR `0009`: group code by use, not by language. Moved all frontend files to `src/evolutionary_neural_networks/web/`, next to the dashboard and viewer servers, and added them to the package data. Tests stay in `tests/`.
- Added proposed ADR `0010`: 8 levels of arenas that need more and more communication, from `recruit-v1` to mixed groups. Each level must first pass a test with scripted reference policies (mute against oracle).
- Added the `recruit-v1` replication runs to ADR `0010`. The message result of seed 0 did not repeat on seed 1 or on `recruit-v1-near`. 1 agent alone got about the same food as the best group.
- Added proposed [ADR 0011](adr/0011-intelligence-roadmap.md): a five-axis intelligence profile, diagnosis of the five bottlenecks, an 8-step roadmap, and a 2-week plan. It refines the build order of ADR `0010`.
- Accepted ADR `0011` (a roadmap to higher agent intelligence). It supersedes ADR `0010`. The communication levels of ADR `0010` stay as step 5 of ADR `0011`, in a new order.

## 2026-12-10

- Recorded the build and a 4-seed reference test of the arenas `nut-v1` and `hunt-v1` in ADR `0011` (step 6). The new config `PRED_BEHAVIOR` makes bots that flee or stay still, `HIT_AGENTS` makes hits harmless to agents, and `HIT_MAX` caps the hit.
- Added a pull request section to `AGENTS.md`: every change to `main` goes through a pull request and a merge on GitHub.
- Added papers on selection, emergent communication, and memory within a life to the [paper list](reference/hebbian-global-signaling-papers.md). Each row gives the strength of the evidence and its limits for this project.
- Added `scripts/vast_batch.sh` and a section in [How to run on a vast.ai box](how-to/run-on-vast-ai.md). The script runs a batch on the cheapest RTX 5080, keeps the cost in the budget, and destroys the box at the end.
- Recorded the 32-seed gate of `hunt-v1` and `nut-v1` in ADR `0011` (fail: the map food is too plentiful). Added `hunt-v2`, `nut-v2`, and `nut-v2-pair` with less map food and a larger carcass, and a gate that compares the scripted hunter with the scripted forager.
- Added two-stage seed racing (`--race-seeds S1,S2`, off by default) to arena selection. Stage 1 scores the whole population on `S1` training seeds and keeps the top `64` genomes (or all genomes when the population is smaller). Stage 2 rescores the kept genomes on `S2` training seeds and decides the elites. Stage seeds come from the training seed stream and stay disjoint from held-out seeds `0..31`. Each raced generation logs `stage1_mean` and `stage2_mean` in `log.jsonl`, and `config.json` records the race setting. With the flag off or set to `off`, a tiny search gives the same elites and log rows as before.
- Added the arena replay recording backend of ADR 0008 step 5. `record_episode` in `bench/replay.py` uses the same code path as benchmark scoring. A test compares its food total with the bench score. `dashboard/replays.py` runs one replay job at a time in a child process. It checks free GPU memory first. The routes list files, send a file, send JSON data, and start a job with 202.
- Added the world-editor branch backend (ADR 0008 section 6, slice 1). `bench/edits.py` holds pure edit functions for food, erase, agent move, delete, energy, and add, plus ablation flags. `bench/replay.py` records episodes and runs branches. It re-runs the parent to the start step. It re-keys the RNG with the branch seed. It applies edits between steps. `dashboard/replays.py` adds branch create, control, and state endpoints. A branch runs to the end in a child process. The server stores the branch record as JSON beside the arrays file.
- Fixed the ES seed-racing logs. The `fitness_mean` log field is now the stage-1 mean over the whole population, so raced and unraced runs stay comparable. Mixed-benchmark runs log the actual stage seed totals after the per-benchmark rounding, not the requested counts. The startup line no longer prints `--seeds` when racing ignores it. The ES run view shows a seed-racing tile with the stage seed counts and stage means when a run logs them.
- Added and accepted [ADR 0012](adr/0012-material-world.md): a 3D material world with gravity, modeled on Sandboxels, with building and cooperation from physics. Materials and reactions are catalog data, the physics step is a list of passes, and a performance design keeps the 3D grid fast. The world must pass gates before any training.
- Built matter slice 1 from ADR `0012`: a TOML catalog with 15 materials, validation in `matter/schema.py`, and the `Chemistry` compiler in `matter/chemistry.py`. Catalog rates are per second. The compiler converts rates to per-tick chances and builds reaction and emit tables. Tests cover schema errors, the shipped catalog, unit conversions, and import layers.
- Built matter slice 2 from ADR `0012`: `matter/cells.py` with the frozen grid config and cell fields, the `move` pass in `matter/passes/move.py`, and the pass runner in `matter/step.py`. Movement only exchanges materials inside 2 by 2 by 2 blocks, so each material count stays exact. The runner gives each pass its own key and one shared block phase per tick.
- Built matter slice 5 from ADR `0012`: the `life` pass with top-down light, age chains, and emit rules. Growth needs water in the catalog, and plants spread seeds to air neighbors. The `charge` pass diffuses charge through conductors, and charged metal changes state. The `fields` pass diffuses and decays coarse odor and sound. The catalog adds plant, fruit, rot, wood, metal, and chargedmetal. Tests cover exact light, age, charge, and field values on small grids.
- Built matter slice 3 from ADR `0012`: the `react` pass in `matter/passes/react.py` applies contact reactions inside 2 by 2 by 2 blocks, with one pairing axis per tick. Both cells must meet the temperature, charge, and burning limits of a slot. The catalog adds brick and glass in `land.toml`, with one-way reactions from clay and fire to brick and from sand and fire to glass. The step default passes stay unchanged in this slice.
- Fixed the gas density order: air now has density 1.2, steam 0.6, and smoke stays at 1.0. Hot smoke is near-neutral, but it must stay under air to rise. Fire at 1.0 also rises in air. The density test now checks the gas order and that every gas is lighter than every liquid.
- Fixed the move pass and the step. Per-cell fields (`temp`, `charge`, `burn`, and `age`) now move with their material in every swap, while `light`, `odor`, and `sound` stay in place. Gas cells use a temperature-scaled effective density, so hot air rises and cold air sinks. A gas cell now swaps sideways with any other gas material, not only with a lighter cell. The step takes the tick as a traced int32 scalar. Traced tick loops run as an unrolled scan, so `jax.jit` gives the same cells as the eager loop. ADR `0012` section 3 now shows the phase in the pass signature.
- Added physical units to the matter catalog. Each material now has `heat_capacity` and `transparency`. The compiler adds a heat diffusivity in square meters per second and an `empty` mask for air. It also adds scalar fields for tick time, cell size, heat speedup, geothermal heat, and sky heat. `burn_heat` is now in degrees per second: fire gives 400 and oil gives 150. Tests check the water diffusivity, the empty mask, the scalar defaults, and the transparency range.
- Fixed the life, charge, and fields passes. Light now uses the catalog `transparency` for each material. Sky enters at the top interior row. A clear column stays at 1.0. A solid layer gives 0.0 under it. Emit targets use the `empty` mask. The life pass no longer names air or a solid transmission. Charge and field diffusion now use rates per second from `chem.tick_s`. Odor and sound decay uses half-lives in seconds. At the default tick the values match the old per-tick constants. A new test halves the tick. It checks that decay-only odor stays close after the same seconds.
- Built matter slice 4 from ADR `0012`. The `heat` pass (`matter/passes/heat.py`) conducts heat by conductivity. It also applies phase changes, a geothermal bottom row, and a sky top row. The `fire` pass (`matter/passes/fire.py`) heats neighbors of burning cells. It spreads fire by flammability chance. A burned-out cell becomes its burn product. Tests call the passes directly and through the step runner.
- Fixed the heat and fire passes. The `heat` pass now diffuses by the physical pair share from `diffusivity`, `heat_speedup`, `tick_s`, and `cell_size_m`, clamped to 1/6 per neighbor for stability. The bottom row uses `geo_temp` and the top row uses `sky_temp` from the chemistry scalars. The old `DIFFUSION_RATE`, `GEO_TEMP`, and `SKY_TEMP` constants are gone. The `fire` pass now adds `burn_heat * tick_s` degrees to each neighbor per tick, with `burn_heat` in degrees per second. The old `HEAT_PER_TICK` constant is gone. Tests cover the exact diffusion formula, the clamp on air, a custom geothermal temperature, and agreement between coarse ticks and fine ticks.
- Wired matter slice 6 from ADR `0012`: `matter/step.py` now runs all passes in ADR order by default (move, react, heat, fire, charge, life, fields). The support pass follows in a later slice. A new test runs 8 ticks on an 8 by 8 by 8 grid with air, rock, and water. It checks that material counts stay exact, that fields stay finite, and that the jit result matches the eager result bit for bit.
- Set glass `transparency` to 0.9 in `land.toml` when slice 2 merged into slice 3. Brick keeps the default transparency of 0.0. The catalog compiles with the new field.
- Optimized the life pass. The pass pads the snapshot once per tick, so the need check reads one slice per neighbor. Each emit slot encodes its source cells with one `int8` code, then pads the codes and products once. Targets pull from the padded source in the old batch order. The output stays bit-for-bit the same. New tests check jitted against eager ticks, the up and any tie-breaks, and a flat compile time in a tick loop.
- Rewrote the move pass on corner arrays. Eight corner registers carry material, state, effective density, and spread chance through the rules. A permutation register then moves temp, charge, burn, and age one time at the end. The pass now has no traced rolls and no scatters, and compile time does not grow with the tick count.
- Precomputed `mirror_ok` in the `Chemistry` compiler. The table has shape `(N, N, K_REACT)` and marks a reverse slot that mirrors a two-way slot. Tests check the true and false slots in the shipped catalog.
- Rewrote the move pass on corner arrays. Eight corner registers carry material, state, effective density, and spread chance through the rules. A permutation register then moves temp, charge, burn, and age one time at the end. The pass now has no traced rolls and no scatters, and compile time does not grow with the tick count.
- Rewrote the react pass on corner arrays. One body chooses among the three axis candidates with the traced phase axis. The reverse direction reads the precomputed `mirror_ok` table. Results stay bit-identical to the old pass.
- Changed `matter/step.py` to run traced tick loops as a scan with `unroll=1` (a `fori_loop` stays for a traced tick count) and to accept an optional per-pass `rates` schedule. With no rates, every pass runs on every tick as before. A rate greater than 1 runs its pass only on ticks that are multiples of the rate.
- Set `matter/step.py` to run traced tick loops as a scan with `unroll=1` on all slices. The step now takes an optional per-pass `rates` schedule. Slice 6 defines `DEFAULT_PASS_RATES` as `(1, 2, 2, 2, 2, 8, 2)`. Section 4 and Gate 5 of ADR `0012` now state the corner-array form, the scan rule, and the CPU compile bar.
- Added a `slow` pytest marker for the matter compile-time and rate tests. `pyproject.toml` now registers the marker, and the matter conftest skips slow tests unless you pass `--runslow`.
- Built matter slice 7b from ADR `0012`: `matter/bodies.py` tracks position, facing, energy, health, temperature, grounded state, and one inventory slot per body. It applies contact, thermal, starvation, and burial harm. Its learning signal is zero on an uneventful walk. `matter/actions.py` resolves 13 logits one body at a time in a drawn order. Two bodies cannot take one cell payload, eat one cell twice, or enter one cell. Tests cover gravity, climbing, wading, burial, eating, carrying, digging, pushing, signals, races, and jitted against eager equality.
- Built matter slice 7c from ADR `0012`: `matter/senses.py` encodes one normalized property grid per step. Each body reads one forward-shifted 9 by 9 by 9 slice. The encoder rotates the slice into the facing frame. It returns 27 near cells and 27 pooled far cells per body. It also returns aimed-cell features and a 16-value scalar vector. The encoder masks own-body presence and zeroes dead bodies. It names no material. Tests cover shapes, facing invariance, pooling, masking, inventory scalars, jit equality, and compile time.
- Added `brains/io.py` with `BrainObs`, `BrainAction`, and `matter_brain_config` (13 outputs). `GrowingBrain` now runs in matter mode from a `BrainObs` with a shared spatial encoder, and no JaxLife import. A stored golden trace proves the legacy JaxLife path stays bit-identical.
- Built matter slice 7d from ADR `0012`: `matter/world.py` joins the matter layers with the brain adapter in one agent step. Each step senses, applies one brain per body, resolves agent actions, runs 4 physics ticks, and then burial and body effects. Dead bodies keep their brain state and emit zero logits. A static step count runs as a scan with `unroll=1`, and a traced count runs as a `fori_loop`. Tests cover the jitted against eager rollout, a vmap over worlds, dead body isolation, and compile time.
- Split `matter/schema.py` (416 lines, over the 400 line cap in ADR `0012` section 10) into `matter/schema.py` and `matter/schema_reactions.py`. The material record and its validation stay in `schema.py`. The emit and reaction records and their parsing move to `schema_reactions.py`, which imports the shared helpers from `schema.py`. `schema.py` re-exports the moved record types. Both modules are layer 1. This change does not change behavior.
- Broke the `matter/schema.py` and `matter/schema_reactions.py` import cycle. Shared constants, `CatalogError`, and field helpers moved to the new `matter/schema_base.py` in layer 1. `schema_reactions.py` imports only `schema_base`. `schema.py` imports `schema_base` and `schema_reactions` at the top and re-exports the reaction types. No behavior change. The import-layer test now also checks for import cycles in `matter/`.
- Moved the shared plasticity constants and helpers into the new `brains/plasticity.py`. `brains/hebbian.py` and `brains/reference.py` import and re-export the same names. `brains/growing.py` imports them at the top with no fallback copies. It imports the JaxLife-only grids and action conversion inside the legacy paths only.
- Marked the three brains io tests over 5 seconds as `slow`. The slow conftest moved from `tests/python/matter/` to `tests/python/` so the default run skips them there too.
- Marked the matter tests over 5 seconds as `slow`. Added three small-grid checks to the default run: one finite step, one dead agent step, and material conservation. The default run now takes about 58 seconds.
- Built matter slice 03a from ADR `0012`: `matter/render.py` (layer 7) encodes a `WorldState` and its `Chemistry` into strict JSON payloads for the viewer. It quantizes the temp, light, odor, and sound fields to uint8. It builds the top view excluding the ceiling row. It base64 encodes material and overlay fields in `[z, y, x]` order. Tests cover the palette, quantization, top view, snapshot decoding, agents, and metrics rows.
- Added the matter viewer simulation adapter from ADR `0012` build step 3b. The new files are `viewer/matter_sim.py` and the `viewer/matter.py` command. `viewer/server.py` now serves the chosen page and safe static web files. The old JaxLife viewer files stay unchanged.
- Built the matter viewer frontend. `matter_viewer.html` has side and top canvas views, a depth slider, an overlay picker, a click-to-inspect panel, and an agents table. The ES modules in `web/matter/` decode snapshots, draw both views, and poll status and state. A static test checks file sizes, token-only CSS, and that the legacy viewer stays unmodified.
- Added a WebGL2 3D voxel view to the matter viewer. `web/matter/geom3d.js` packs culled voxel, agent, and selection instances with orbit camera math and a DDA picker. `web/matter/view3d.js` renders them with two instanced passes and falls back to a note when WebGL2 is missing. The 3D panel shares the depth, overlay, and selection state with the 2D views.
- Fixed the matter viewer canvas size, selection outline, and overlay scale. Each 2D canvas is now centered and capped at 60vh height with square pixels. The selected cell now has a thin outline in the text color instead of a solid block. Each overlay tint now maps over the range of the current snapshot with a small span floor, and the legend shows that range.
- Fixed the 3D voxel view instance layout and framing. `geom3d.js` now exports the instance field offsets and stride in float and byte form. `view3d.js` reads the layout from those values, so the color attribute stays inside the buffer. The 3D canvas uses a 16 to 9 aspect ratio capped at 70vh height. The default camera centers on the world and fits its bounding box.
- Made wood, plant, and fruit flammable in the matter catalog. Wood burns for 200 ticks into ash at a rate of 0.3 per second. Plant burns for 40 ticks into ash at a rate of 0.6 per second. Fruit burns for 20 ticks into ash at a rate of 0.05 per second. Tests check the compiled values, one-step ignition, and spread within 400 ticks on the smallest grid, with rock as a control that never ignites.
- Fixed fire heat loss in the matter heat and fire passes. Heat conduction now uses harmonic-mean conductivity with an energy-conserving cap. Burning cells with positive burn heat warm themselves, floored at their start temperature. Seed, plant, fruit, and wood now store burn heat. Soil emits seed and mud emits plant in warm wet ground.
- Added `matter/health.py` (layer 7). It derives health masks from catalog fields alone. It adds material counts, a move conservation check, edible deletion, and cycle detectors for the liquid-gas loop, the burn loop, and the life loop. It also adds windowed health and recovery rollouts that work under `jax.jit` and `jax.vmap`. Tests cover the shipped catalog masks, synthetic cycle transitions, and jitted rollouts. The move conservation test and the jitted rollout test carry the `slow` marker. Their first compiles take about 4 seconds and about 21 seconds per graph on this CPU host.
- Added `matter/health.py` (layer 7). It derives health masks from catalog fields alone. It adds material counts, a move conservation check, edible deletion, and cycle detectors for the liquid-gas loop, the burn loop, and the life loop. It also adds windowed health and recovery rollouts that work under `jax.jit` and `jax.vmap`. Tests cover the shipped catalog masks, synthetic cycle transitions, and jitted rollouts. The move conservation test and the jitted rollout test carry the `slow` marker. Their first compiles take about 4 seconds and about 21 seconds per graph on this CPU host.
- Fixed fire heat loss in the matter heat and fire passes. Heat conduction now uses harmonic-mean conductivity with an energy-conserving cap. Burning cells with positive burn heat warm themselves, floored at their start temperature. Seed, plant, fruit, and wood now store burn heat. Soil emits seed and mud emits plant in warm wet ground.
- Added the seeded ecosystem generator in `scenarios/ecosystem.py`, the Gates 1 to 4 runner in `experiments/matter_gates.py`, and the single-compile catalog sweep in `experiments/matter_sweep.py`. The viewer demo terrain now uses the ecosystem generator.
- Added the Gate 5 speed script (`experiments/matter_gate5_speed.py`) and the shared `scenarios/evolve.py` population step it uses. The script times full generations of `run_steps` rollouts, elite selection, and growing mutation, and projects 600 generations against the 20 minute bar.
- Added ADR `0013`: a six-stage evolution curriculum for plastic `GrowingBrain` agents in the material world. The curriculum runs from foraging to communication. Each stage has a pass bar and a fixed-weight knockout control.
- Added the unclipped `food_eaten` and per-agent `alive` step metrics in `matter/world.py`.
- Added the genome save and load helper in `scenarios/genome_io.py` and the viewer `--genome` replay flag.
- Added the Stage 1 foraging evolution script in `experiments/matter_evolve_stage1.py`.

## 2026-12-11

- Added the scripted baseline agents in `matter/scripted.py`, the Slice 8 task builders and evaluators in `scenarios/scripted_tasks.py`, and the gate runner in `experiments/matter_scripted_gates.py`.
- Fixed Slice 8 depth economics and chain sensing. Sealed a two-deep rock basin with a rock cap and one dry seed. Race-safe chain planting credit, shared far-liquid and far-food sensing, dug-gated berm phase, air-over-soil planting, and ripe-only early harvest.
- Fixed Slice 8 Gate A2 chain sensing and planting. Far-seed scoring now ignores underground blocks. Exploring agents randomize turn direction at walls. Planting uses 26-neighbor liquid adjacency. The planting phase steers back toward far liquid when no liquid is near. The gate runner logs per-link chain counts.
- Added the Stage 2 module in `scenarios/stage2.py`. It also adds the evolution script in `experiments/matter_evolve_stage2.py`. Two cues swap energy and toxicity at a per-seed shift step. Plastic agents must adapt within a life. The script warm-starts from a saved genome. It reports final and best-checkpoint evals.
- Added an A2 trace mode to the Slice 8 gate runner. It prints phase, inventory, and terrace count transitions for failing seeds. The trace shows placed seeds sink when face-adjacent liquid is present. Planting now needs diagonal liquid only.
- Added the Stage 3 module in `scenarios/stage3.py`, shared stage helpers in `scenarios/stage_common.py`, and the evolution script in `experiments/matter_evolve_stage3.py`. Solo rotated depth worlds test tool use. Fitness needs food plus survival only. The rollout checks dug, flooded, and grown chain links. Recorded Stage 1 and Stage 2 results in ADR 0013.
- Fixed powder tunneling in the move pass and added the support pass. Unsupported solids now break by span. Wood, brick, glass, and clay are carryable. Inventory holds three slots with LIFO order. Bodies can reset while cells persist.
- Added Stage 4 building evolution in `experiments/matter_evolve_stage4.py`. Solo rotated dam worlds test building as food plus survival only. Held-out eval ablates placing and plasticity on the same genome. Recorded Stage 3 and Stage 4 results in ADR 0013. Stage 4 failed: placing never emerged (verified `0.00`), so no extra run followed, per the stop rule.
- Added the Stage 4 diagnostic probe in `experiments/diagnose_stage4.py` and retry flags (`--breach-width`, `--bricks`, `--mix-fresh-frac`) in `experiments/matter_evolve_stage4.py`. The probe rejects the reservoir-wall change: wet garden cells halve and the no-place builder out-eats the placing builder. The width-1 retry run (`stage4-run2`) also fails: placed stays `0.00`, so the width-2 run does not start, per the stop rule.
- Added limited vision to `matter/senses.py` and amended ADR 0012 section 6. Visual channels now need a forward field of view and a clear line of sight through catalog transparency higher than `0.25`. Odor, sound, and touch stay unmasked. Far blocks average visible cells only. Input shapes stay `(54, 10)` plus `(16,)`, so saved genomes still load.
- Re-evolved Stage 1 under limited vision. The run passes its bar: plastic `186.5` against knockout `6.4` and random `39.4` at generation `299`. Recorded the result in ADR 0013 and committed the genome under `experiments/results/stage1-limited-vision/`.
- Added the Stage 4 step-up ledge task in `scenarios/step_up.py`, the scripted `StepBuilder` in `matter/scripted_build.py`, and the gate-first check in `experiments/matter_step_up_gate.py`. Fruit sits on an undiggable plateau, so placing pays at once. Amended ADR 0013 with the step-up redesign. The gate runs before any step-up evolution.
- Ran the Stage 4 step-up gate and evolution Run 1. The gate passes: `StepBuilder` food `547.5` with verified `0.75` at height `2`, and `480.0` with verified `0.75` at height `3`. Run 1 (`stage4-stepup-h2`, `200` generations) fails with food `0.0` and verified `0.00` throughout. The best genome never picks up a brick, so the height `3` run did not start, per the stop rule. Recorded both results in ADR 0013.
- Added the read-only code audit at `docs/audit/2026-12-11-code-audit.md`. The audit found bugs in support exactness, react scheduling, and limited-vision line of sight. It found bugs in charge handling, occupancy checks, synapse truncation, and checkpoint saving. It found risks in the learning-off knockout and gate defaults. No source changes exist in this PR.
- Added the hand-written [Matter guide](reference/matter-guide.md) for cells, passes, properties, cycles, senses, and actions. The guide covers all 24 catalog materials and links to the generated matter tables for numbers. The guide also records six audit fixes against current main behavior.
- Added [How to use the physics sandbox](how-to/use-the-physics-sandbox.md). The guide covers the 3D viewer controls, the work plane, the interior cut tools, and headless scene use in tests.
- 2026-12-11: test audit for tests that cannot fail, with mutation probes and surviving-mutation list.
- Completed the `learning_off` knockout in `brains/growing.py`. The knockout
  now zeroes hormone emission and receptor weights and STDP, in addition to plasticity, decay, growth, pruning, the
  retina, and predictive coding. Exploration noise (`log_noise`) stays inherited because noise is not learning.
  `synapse_list` now raises `ValueError` when a concrete genome has more active synapses than `GROW_SYNAPSE_SLOTS`, and
  `prepare` raises the same error. Updated ADR 0013 section 1 item 3 with the exact knockout contract.
- 2026-12-11: ADR 0013 audit-fix re-evaluation table. Old stage genomes re-score lower under the audit-fix code. Plastic still beats knockout on food at every stage.
- 2026-12-11: ADR 0013 communication stage amendment. Multi-trial lives, vocal channel, seed sets, Gate-First.
- Documented unsupported fall and break solids. The generated matter tables now list
  `unsupported` for every material. The matter guide covers rate 1 support, intact column falls, density
  checks for fluid displacement, landing re-support, and burial crush.
- Removed the project name from the docs. The README and `AGENTS.md` now describe the project instead. The
  remote-run folder and archive in [Run on vast.ai](how-to/run-on-vast-ai.md) are now `repo`.

## 2026-12-12

- Added ADR `0014`: one job for each module and function, with hard limits for file size, function size, and complexity.
- Added the code-size checker in `scripts/check_code_size.py` with the JavaScript scan in `scripts/_js_size_scan.py`.
- Added contract tests for the checker in `tests/python/test_code_size.py`.
- Added the one-job limits to the code style notes in `AGENTS.md`.
- Updated [How to use the physics sandbox](how-to/use-the-physics-sandbox.md) for the live sandbox play bar.
  The guide now covers the bottom play bar and instant pause, resume, and reset controls.
  It covers the perf panel and the compile banner. It covers the GPU choice rules with a 0.20 VRAM cap.
  It covers the persistent JAX cache, background warmup, and safe test ports.
- Completed the documentation entry points and OKF cleanup.
  Rewrote `README.md`, `docs/index.md`, and the getting-started tutorial around the 3D material world.
  Moved the 2026-11-30 handoff to `reports/` and added frontmatter and indexes for `reports/` and `audit/`.
  Added `tests/python/test_docs_okf.py` to enforce frontmatter, section indexes, and relative link integrity.
- Added the architecture, physics, agent loop, and performance explanations.
  Rewrote the [architecture overview](explanation/architecture-overview.md) around the 3D material world.
  Added [material world physics](https://github.com/SlyDucc/bruh/blob/a8505e9dcf9dd0ed1b60439cb25425c5ce059ff6/docs/explanation/material-world-physics.md), [agent loop and learning](explanation/agent-loop-and-learning.md), and [performance model](explanation/performance-model.md).
- Added generated project references.
  The generator writes the CLI reference and the package map from help output and module summaries.
  A drift test compares each committed file with a fresh render.
- Added how-to guides for matter evolution stages, tests and checks, and step-speed profiling.
  Marked the JaxLife viewer, evolution, and performance guides as Legacy JaxLife 2D with material-world links.
- Added the one test job at a time rule (`flock /tmp/evolutionary-neural-networks-tests.lock`) to the test how-to guide (PR D2 review).
- Added configuration, HTTP API, and glossary references.
  The [configuration and presets reference](reference/config-and-presets.md) lists GrowingBrain keys, matter constants, and sandbox presets.
  The [HTTP APIs reference](reference/http-apis.md) lists viewer, sandbox, legacy viewer, and dashboard routes.
  The [glossary](reference/glossary.md) defines project terms in alphabetical order.

## 2026-12-12

- Added [ADR 0015: retire the legacy 2D JaxLife stack](adr/0015-retire-legacy-2d-jaxlife-stack.md) and marked ADR `0005`, ADR `0007`, and ADR `0008` as superseded by ADR `0015`.
- Added `brains/mutate.py` with `growing_mutator` and `growing_crosser` that read `BRAIN_N_OUTPUTS`, and pointed the seven matter evolution scripts at the new mutator.
- Added `tests/python/test_growing_brain.py` to prove structural mutation keeps all 13 and 14 matter output neurons active.
- Documented the capped JAX test compile cache in [How to run tests and checks](how-to/run-tests-and-checks.md).
  The setup deletes the oldest entries over the 2 GiB cap at the start of a run.

## 2026-12-13

- Retired the four legacy how-to guides under ADR 0015.
  Deleted `how-to/run-an-evolution.md`, `how-to/measure-agent-performance.md`, `how-to/run-the-jaxlife-viewer.md`, and `how-to/use-the-experiment-dashboard.md` (all retired in ADR 0015).
  This log names the deleted guides in backticks with the retired marker. The log keeps every entry.
- Removed legacy 2D simulator, trainer, benchmark, search, and dashboard references from the living documentation.
  The updated files include `README.md` and `AGENTS.md`.
  The updated guides and references cover the tutorial, the explanations, the HTTP APIs, configuration, and the glossary.
- Regenerated the CLI reference and the package map.
- Regenerated the CLI reference and the package map after merging main into the step-speed branch (PR 86).
- Added `pytest-xdist` to the dev extras and a `world` or `passes` group mark to each test file.
  The groups balance the measured warm times at 57.5 s and 58.3 s, so each canonical fixture compiles on one worker.
  The test setup gives each xdist worker its own compile cache subdirectory and duration report file.
- Documented the `-n 2 --dist loadgroup` test command with warm and cold targets in [How to run tests and checks](how-to/run-tests-and-checks.md).
  A plain `pytest` run with no `-n` flag works as before, and `addopts` stays unset.
- Shared one JAX compile cache directory across all xdist workers.
  The setup sets `jax_compilation_cache_max_size`, so JAX locks each entry and evicts by least recently used order.
  The dev extras now include `filelock`.
  The controller prunes before the workers start, and the per-worker duration report files stay as they are.
- Removed the group mark from every test file that requests no canonical session fixture.
  The documented test command is now `-n 3 --dist loadgroup`.
  See [How to run tests and checks](how-to/run-tests-and-checks.md) and `AGENTS.md`.
  A file with a canonical fixture keeps its group mark.
  That fixture still compiles on one worker only.
  A warm run stays under 60 s.
  A cold run takes about 4 min or less.
  Peak memory stays at about 6 GB or less.
- Gated the static rate schedule to super-step sizes S of 2 or less (`MAX_STATIC_SUPER_STEPS`).
  Larger S uses the runtime-cond fallback with identical results.
  Updated the step-speed benchmark description and regenerated the CLI reference.
- Extracted the shared stage runner for the six evolution experiment scripts.
  The new `scenarios/stage_runner.py` owns the common CLI flags, population init, generation loop, and summary writer.
  Regenerated the package map.

## 2026-12-13

- Moved the experiment scripts into `experiments/evolve/` and `experiments/gates/`.
  The two revalidation scripts stay at the `experiments/` root.
- Moved the remote shell scripts into `scripts/remote/`.
  The generator now lists shell scripts in subfolders too.
- Moved the four repository tests into `tests/python/repo/`.
- Updated paths, imports, and parent indexes for the new folders.
  Regenerated the CLI reference and the package map.
- Locked the code-size allowlist at zero entries.
  The repository gate test now passes `--require-empty` to `scripts/check_code_size.py`, and `pyproject.toml` has no C901 per-file ignores.
- Amended ADR 0009 with the file organization rules and the post-ADR 0015 package layout.
  Families of 3 or more modules become subpackages, test folders mirror the source packages, and folders hold at most 10 files.
- Removed references to local machines and private workflow notes from tracked files.

## 2026-12-13

- Added the MIT `LICENSE` file and `CONTRIBUTING.md`, and linked both from the README.
- Declared the dependencies in `pyproject.toml` and added the `cuda` extra. Made one setup path the same in the README, the getting started tutorial, and `AGENTS.md`.
- Made the default test suite run on the CPU, and documented `JAX_PLATFORMS=cpu` in each test command.
- Set the default output of the stage runners to the ignored `runs/` folder.
- Pointed the living docs at the current source paths, and removed stale notes about PR 74 and missing bench scripts.
- Added a test that fails when a living doc names a repo path that does not exist.

## 2026-12-14

- Added GitHub Actions CI/CD workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, and `.github/workflows/nightly.yml`) and `.github/dependabot.yml`.
- Documented continuous integration in `CONTRIBUTING.md`, fixed a Vale warning in that file, and regenerated `docs/reference/package-map.md`.
- Split `tests/python/conftest.py` into focused modules under `tests/python/_pytest_plugins/`, prefixed three test helper modules, and regenerated `docs/reference/package-map.md`.
- Removed superseded ADR 0008 from `docs/reference/http-apis.md` sources and updated the moved test path in ADR 0014.
- Marked the 2026-12-11 audit snapshots as `deprecated` with `stale_after`, and added a test blocking superseded ADRs as active living-doc sources.
- Stopped CI from saving the JAX compile cache between runs, because a cache from another runner made a bit-exact test fail.
- Added ADR 0016 (`docs/adr/0016-package-import-layers.md`) and `tests/python/repo/test_package_layers.py` to enforce package dependency direction, intra-package layers for `brains/`, `scenarios/`, and `viewer/`, and a global acyclic import graph.
- Updated `docs/explanation/architecture-overview.md` and `docs/adr/index.md` for ADR 0016 and the current `matter/schema/` and `matter/agents/` paths. Regenerated `docs/reference/package-map.md`.
- Raised the viewer speed cap to 60 TPS with a default of 30, and noted that a tick shows only its last step.
- Added the report `docs/reports/2026-12-14-next-steps.md` with the Phase 1 baseline results, the architecture review state, and the next steps.
- Documented how CI chooses checks, compares CPU results, and handles Vale warnings and release dry runs.
- Added the [architecture review](audit/2026-12-14-architecture-review.md) and proposed [ADR 0017](adr/0017-shared-stage-runner.md) for one evolution runner.
- Regenerated `docs/reference/package-map.md` for the run manifest module and its tests.
- Marked the run manifest as done in PR #162 in the next-steps report.
- Updated `docs/reference/package-map.md` for the run directory and sandbox control tests.
- Updated `docs/reference/package-map.md` for the shared stage entry point tests.
- Shared the dam and step-up evaluators for [ADR 0017](adr/0017-shared-stage-runner.md) and updated the package map.
- Moved the Stage 1 foraging evaluator for [ADR 0017](adr/0017-shared-stage-runner.md) and updated the package map.
- Moved the Stage 2 evaluator for [ADR 0017](adr/0017-shared-stage-runner.md) and updated the package map.
- Moved the Stage 3 evaluator for [ADR 0017](adr/0017-shared-stage-runner.md) and updated the package map.
- Moved the communication evaluator for [ADR 0017](adr/0017-shared-stage-runner.md) and updated the package map.
- Removed obsolete shared stage runner helpers for [ADR 0017](adr/0017-shared-stage-runner.md) step 5 and updated the package map.
- Proposed [ADR 0018](adr/0018-domain-boundaries-and-value-types.md): a frozen brain configuration, file I/O at the edges, one sandbox state owner, and agent action events for Stage 3.
- Revised [ADR 0018](adr/0018-domain-boundaries-and-value-types.md) after review: legacy key order, the cache key for other brains, separate checkpoint and summary writes, and qualified Stage 3 action events.
- Marked [ADR 0017](adr/0017-shared-stage-runner.md) as accepted and recorded the completion of the shared runner migration.
- Updated the [physics explanation](https://github.com/SlyDucc/bruh/blob/a8505e9dcf9dd0ed1b60439cb25425c5ce059ff6/docs/explanation/material-world-physics.md), [matter guide](reference/matter-guide.md), and [catalog](reference/matter-materials.md). Only plants release seeds. Only seeds grow into plants. Updated the package map.
- Removed one extra word in the [README](../README.md) disclaimer.
- Proposed [ADR 0019](adr/0019-physics-work-scheduling.md) for physics work in active regions and [ADR 0020](adr/0020-fluid-flow.md) for pressure and motion in liquids and gases. Added both to the [ADR index](adr/index.md).
- Accepted [ADR 0021](adr/0021-rules-with-sources-and-reasons.md): the code is the reference, and each hard rule has a source, a reason, and a review condition. Added rules about rules to `AGENTS.md` and a review section to `CONTRIBUTING.md`. Linked [ADR 0014](adr/0014-one-job-module-and-function-limits.md) to its review.
- Marked [ADR 0018](adr/0018-domain-boundaries-and-value-types.md) as accepted. Its four implementation changes merged.
- Corrected the pass rate default in the [matter guide](reference/matter-guide.md): world steps use the schedule by default.
- Added the reference test harness for [ADR 0019](adr/0019-physics-work-scheduling.md) and updated the package map.

## 2026-12-15

- Audited the `docs/` OKF bundle and the root Markdown files for link integrity, frontmatter conformance, and agreement with the source code.
- Added `rejected` to the `status` enum in [OKF bundle specification](reference/okf-bundle-spec.md). `ADR 0004` uses `status: rejected`, which the previous enum omitted.
- Added status-enum, date-format, and anchor-target contract tests to `tests/python/repo/test_docs_okf.py` so the missing-`rejected` gap and broken `#anchors` cannot recur silently.
- Added the [documentation audit](audit/2026-12-15-documentation-audit.md) recording the scope, the `rejected` defect and its fix, and the checks that passed.

## 2026-12-16

- Added an ADR map, the `matter/` layer table, and workflow advice to `AGENTS.md`.
- Proposed [ADR 0023](adr/0023-size-limit-exceptions.md): guidelines that tell when a file or function can pass the size limits of [ADR 0014](adr/0014-one-job-module-and-function-limits.md).
- Accepted [ADR 0023](adr/0023-size-limit-exceptions.md) with a new decision: the line counts `400` and `60` are review targets, not hard caps. `scripts/check_code_size.py` now prints a `review (ADR 0023)` line for each file or function over a target and does not fail on it. Complexity `12` and the module header stay hard checks. Removed the line caps for each file from the web tests.
- Added training progress charts to the training viewer and the `metrics` action to the [HTTP API reference](reference/http-apis.md#training-controls). Updated the [README](../README.md).
- Gave every viewer mode one dock with **View**, **Metrics**, and **Training** pages next to the 3D view, let `--training` run with `--sandbox`, and updated the [HTTP API reference](reference/http-apis.md#training-controls) and the [README](../README.md).
- Proposed [ADR 0025](adr/0025-shared-large-worlds.md): larger worlds by merging the batch of small worlds into a few shared worlds with the same total cell count. Added the [research notes and cost measurements](reports/2026-12-16-larger-environments.md) and two measurement scripts in `experiments/gates/`.
- Proposed [ADR 0026](adr/0026-selection-under-noisy-fitness.md): rank scores, a fitness memory for elites, random placement, and a separate holdout for selection in the stage runner. Added it to the ADR map in `AGENTS.md`.
- Accepted [ADR 0019](adr/0019-physics-work-scheduling.md) and [ADR 0020](adr/0020-fluid-flow.md) and moved both to the active column of the ADR map in `AGENTS.md`. Sparse movement is opt-in through `move_capacity`. The other passes still use the full grid. The face solver stays off by default behind `--fluid-flow`. No code or default changed.
- Accepted [ADR 0022](adr/0022-survival-costs.md) and [ADR 0024](adr/0024-environment-types-and-extended-worlds.md). Both are complete in the code. ADR 0022 records that low Stage 1 survival is a training problem, not a cost problem.
- Added a first step to [How to add an ADR](how-to/add-an-adr.md): discuss a new design in the **Design** category of GitHub Discussions, then link the discussion from the ADR.
- Tested parallel action rounds for [ADR 0025](adr/0025-shared-large-worlds.md) on the GPU.
  With 256 bodies per world, Gate 5 time fell from 5.98 to 2.19 seconds per generation.
  [Pull request 255](https://github.com/SlyDucc/bruh/pull/255) gives the measurements.

## 2026-12-18

- Accepted [ADR 0028](adr/0028-turn-and-eat-costs.md): turning costs 0.05 energy and each `eat` choice costs 0.1 energy. It amends the body costs of [ADR 0022](adr/0022-survival-costs.md).

## 2026-12-21

- Accepted [ADR 0030](adr/0030-group-passes-by-subject.md): folders named for subjects replace `matter/passes/`. It amends the module paths of [ADR 0012](adr/0012-material-world.md).

## 2026-12-22

- Accepted [ADR 0025](adr/0025-shared-large-worlds.md) and [ADR 0026](adr/0026-selection-under-noisy-fitness.md). Both are partly built and opt-in. No code or default changed. The shared layouts are not in the Stage 1 runner yet, and `generation` stays the default selection mode until paired runs compare it with `memory`.

## 2026-12-23

- Accepted [ADR 0031](adr/0031-follow-a-planted-seed.md): the Stage 3 checker follows a planted seed that water moves. It amends rule 4 of [ADR 0018](adr/0018-domain-boundaries-and-value-types.md).
- Accepted [ADR 0032](adr/0032-pass-rates-do-not-scale-chances.md): a physics pass that skips ticks does not scale its rates. It replaces section 4, point 4 of [ADR 0012](adr/0012-material-world.md). No simulation result changes.

## 2026-12-25

- Accepted [ADR 0033](adr/0033-comparison-brains.md): a stage can evolve a GRU, an LSTM, or a transformer as a comparison. It amends rules 1 and 3 of [ADR 0013](adr/0013-matter-evolution-curriculum.md) for these runs. `GrowingBrain` stays the default, and the curriculum goes on from it.
- Proposed [ADR 0035](adr/0035-stage-1-worlds-reward-the-senses.md): the `sinkholes` world becomes the Stage 1 default, because the senses bring no more food in `ecosystem`. Added the world type, the scripted `CarefulForager`, a patrol walk for `BlindForager`, and `experiments/gates/foraging_gate.py`.
- Tightened the dam check of Stage 4: solid material must fill the whole breach for the last half of the life, and a quarter of the water must stay out of the pit. The dam task now evaluates 32 worlds by default instead of 8. Earlier dam scores do not compare with new ones.

## 2026-12-26

- Updated the [Sim checks](https://github.com/SlyDucc/bruh/blob/a8505e9dcf9dd0ed1b60439cb25425c5ce059ff6/README.md#compare-with-jax) for sealed corners and independent worlds.
  The [benchmark](../README.md#measure-native-performance) and the native flow tests run without the old Git commit.
- Corrected the dam and irrigation layouts. The tests check each gate with and without evaporation.
  The irrigation check tracks changes in liquid water and vapor on both sides of the berm.
