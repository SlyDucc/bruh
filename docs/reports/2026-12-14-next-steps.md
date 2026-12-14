---
type: Reference
title: "Status and next steps (2026-12-14)"
description: "Records the Phase 1 baseline results, the state of the architecture review, and the ordered next steps."
status: active
tags:
  - report
  - handoff
  - next-steps
sources:
  - id: adr-0013
    title: "ADR 0013: matter evolution curriculum"
    resource: ../adr/0013-matter-evolution-curriculum.md
  - id: adr-0016
    title: "ADR 0016: package import layers"
    resource: ../adr/0016-package-import-layers.md
stale_after: "2027-01-14"
---

# Status and next steps (2026-12-14)

This report records where the project stands on 2026-12-14 and what to do next.
It covers the Phase 1 baselines of the [ADR 0013](../adr/0013-matter-evolution-curriculum.md) curriculum, the architecture review, and the open decisions.

## Phase 1 results

All runs use the local GPU, seed 0, population 64, and the stage runners at `main` after PR #147.
Every evaluated generation of every run had `dead_outputs == 0`, so no saved checkpoint has a masked output neuron.
The runners write to the ignored `runs/` folder.

### Gates (scripted agents)

| Gate | Command | Result |
| :--- | :--- | :--- |
| Communication | `python experiments/gates/comm_gate.py` | Pass. Active pair 60.0 food, muted and deaf 37.5, choice accuracy 1.00, 1.00 bit |
| Step-up, height 2 and 3 | `python experiments/gates/step_up_gate.py` | Pass. Step builder 825 food at height 2, no-place agent 0, 0.88 verified builds |
| Stage 3 scripted chain | `python experiments/gates/scripted_gates.py` | Fail. See [Stage 3 scripted chain](#stage-3-scripted-chain) |

### Evolution runs

The genome `runs/clean-stage1-s0/best_genome.npz` starts every run after Stage 1.

| Run | Command flags | Verdict | Key numbers | Time |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1 | `stage1.py --seed 0 --gens 300 --pop 64 --agents-per-world 8 --steps 400` | Pass | Plastic 240.1 food, knockout 19.0, random 25.6 (9.37 times random) | 703 s |
| Stage 2 | `stage2.py --init-genome <stage 1> --seed 0 --gens 150 --pop 64 --agents-per-world 4 --steps 400` | Pass | After the shift: plastic 168.75, knockout 22.5, random 9.4, fixed 26.25, adaptive scripted 168.75 | 461 s |
| Communication listener | `comm.py --mode listener --init-genome <stage 1> --seed 0 --gens 200 --pop 64 --trials 6 --steps 60` | Fail | Food active 90.0, muted 97.5, deaf 90.0. Choice accuracy 0.15 to 0.19. 0.31 bit | 525 s |
| Step-up, height 2 | `stage4_stepup.py --init-genome <stage 1> --ledge-height 2 --seed 0 --gens 200 --pop 64 --agents-per-world 1 --steps 300` | Fail | Evolved food 0.0002, no-place 0.0002, step builder 502.5 | 628 s |

All four runner scripts are in `experiments/evolve/`.

## Why the failures happen

### Communication listener

The listener finds food without the signal.

- Food is the same with the signal (90.0), with a muted speaker (97.5), and with a deaf listener (90.0).
- Choice accuracy is 0.15 to 0.19, less than chance. The agent keeps a fixed side preference.
- The mutual information stays at 0.31 bit from generation 0. That value comes from the scripted speaker. The listener never uses the signal.
- Plasticity matters for the foraging: knockout food is 0.0003.

The fitness rewards food, and food comes without the signal.
So selection puts no pressure on the listener to use the signal.

### Step-up, height 2

Evolution found climbing and then lost it.

- In early generations, a few agents put a block in the apron (up to 0.078 a life).
- Some stood on a step (up to 2%), and some reached the ledge (up to 0.4%). The best food peaked at 15.
- All of these values fell to 0 by the end. No evaluated generation reached the ledge.
- Almost all agents survive on the floor, so food is the only gradient. The rare climbers did not survive selection.

The reward is too sparse for a population of 64.

### Stage 3 scripted chain

The scripted chain agent stops at the first link.

| Gate | Result |
| :--- | :--- |
| A1, reachable interactions | Pass, 7 of 7 detectors |
| A2, chain completion | Fail. Chain agent 0%, random 0%. Berm dug 0 of 16, water in terrace 0, seed placed 0, plant sprouted 0 |
| B, depth food | Fail. Chain agent 0.0, reactive forager 282.5, wait-near-water 47.5 |
| C, food after the shift | Pass. Adaptive 26.3, fixed 15.0 |

The chain agent never digs the berm, so the chain never starts.
Evolution for Stage 3 waits until the scripted chain works.
A separate question stays open: an earlier quick check showed chain completion for agents that cannot complete the chain.
The `stage3_flags` rule can count a berm as dug after passive changes.

## Architecture review

Two outside reviews of `main` found 26 issues. Each claim got a check against the code.

### Done

| Finding | Change | PR |
| :--- | :--- | :--- |
| No CI | Lint, docs, test, and package checks on each pull request. Weekly slow tests, tag releases, and action updates | #148, #159 |
| Catalog path copied into 37 files | One `default_catalog_dir()` in `matter/chemistry.py`. The 6 stage runners keep their copies until the runner merge | #154 |
| Import layers checked only in `matter/` | Layer and cycle checks for all four packages, and [ADR 0016](../adr/0016-package-import-layers.md) | #155 |
| Wire format kept in sync by hand | A key-for-key test between `matter/render.py` and `web/matter/decode.js` | #156 |
| Stale doc paths and superseded sources | Paths fixed, old audits marked deprecated, and a test against superseded ADR sources | #157 |
| `conftest.py` at the size cap with five jobs | Split into three plugin modules, and helper file names made consistent | #158 |

PR #160 also makes the sandbox viewer faster in real time.
One world now runs at about 230 to 449 steps each second, against 103 to 134 before.

### Next, in order

PR #162 adds the run manifest before the Phase 1 fixes so those runs record their inputs.
It changes the summary only. Training, scoring, and checkpoint selection stay the same.
The runner migration and typing changes still wait for the Phase 1 fixes.

1. **Run manifest.** PR #162 records the commit, dirty flag, software versions, devices, command, and configuration hash in each run's `summary.json`. It adds tests for all six scripts.
2. **One stage runner.** Replace the six runner scripts with declarative stage specifications and one runner in `scenarios/`. This change deletes the last 6 catalog path copies. It also makes the `experiments/` label in `AGENTS.md` correct.
3. **Typing.** Add `py.typed` and a scoped pyright check for the core simulation and brain boundaries. Replace the metrics `dict` of `matter/world.py` with a typed record, if the record costs nothing under `jit`.

### Later or rejected

- **Opportunistic:** 13 files are at 390 to 400 lines. The runner merge deletes 6 of them.
  Split `matter/agents/actions.py`, `matter/world.py`, `matter/agents/senses.py`, and `matter/health.py` at natural seams when a change touches them.
- **Deferred:**
  - the two viewer simulation engines (a large change, with risk to the viewer);
  - web module layers and a JavaScript lint (a toolchain for a frontend that has no build step);
  - a lockfile, and new names for the generator scripts.
- **Rejected:** new names for `brains/io.py` and `brains/genome_io.py`. The cost in churn is higher than the gain.

## Open decisions

1. **Communication listener.** Make the uncued strategy pay less (for example, food only on the cued side), add a choice-accuracy term to fitness, or both.
2. **Step-up, height 2.** Choose one or more of these changes:
   - a shaping reward for blocks in the apron or for height;
   - a larger population or more trials;
   - elitism that keeps any genome that reached the ledge;
   - a height-1 stage first.
3. **Stage 3.** Trace the dig attempts of the chain agent (target cell, material, and each term of `dig_cond`). Suspects: the occupancy guard `target_free` and a changed berm material. Then fix the `stage3_flags` rule for dug berms.
4. **Branch protection.** CI runs on every pull request, but `main` does not need the checks to pass. Make `lint`, `docs`, `test`, and `package-smoke` required checks.
5. **Leftovers from the removed 2D stack.** The `BRAIN_IO` key in `brains/growing/brain.py` and its two guard tests, comments in `brains/mutate.py` and `experiments/gates/gate5_speed.py`, the `vendor/` entries in `.gitignore` and `pyproject.toml`, and one line in the papers reference. Delete them or keep them.
