---
type: Reference
title: "Glossary"
description: "Defines project terms in alphabetical order with plain sentences and source pointers."
status: active
tags:
  - glossary
  - terms
  - reference
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
sources:
  - id: adr-0012
    title: "ADR 0012: the material world"
    resource: ../adr/0012-material-world.md
  - id: adr-0013
    title: "ADR 0013: matter evolution curriculum"
    resource: ../adr/0013-matter-evolution-curriculum.md
  - id: adr-0014
    title: "ADR 0014: one job limits"
    resource: ../adr/0014-one-job-module-and-function-limits.md
stale_after: "2027-06-12"
---

# Glossary

This glossary defines project terms in alphabetical order.
Each entry uses plain sentences.
Source pointers name the module that owns the term.


## Allowlist

The allowlist records current code size violations during split work.
It lives in `scripts/code_size_allowlist.json`.
The checker in `scripts/check_code_size.py` compares live violations to the list.

New entries fail the check.
Entries only shrink over time.
The flag `--require-empty` fails when any section holds an entry.

ADR 0014 needs an empty allowlist at the end of the split.
New code never adds entries to the list.

## Body

A body is one rigid agent in the material world.
Bodies are not material cells.
The `Bodies` record in `matter/bodies.py` holds the state.

Each body has a position, a facing, and an alive flag.
Each body also has energy, health, and body temperature.
Each body has a grounded flag and inventory slots.

Bodies stand on non-passable cells.
Bodies wade in liquid cells and gas cells.

## Branch

A branch is a copy of work that grows apart from its start point.
Git branches hold code changes for pull requests.
A replay branch holds one edited episode variant.

The dashboard starts a branch from a replay step.
A branch starts with a branch seed and a list of edits.
The branch re-runs the episode from the start step.

See `dashboard/replays.py` and `bench/replay.py`.

## Brief

A brief is a task document in `.mailbox/`.
A brief states the goal, the owned files, and the exit bars.
A GO mail from the reviewer can amend a brief.

Amendments in the GO mail override the brief text.
Agents do only the work the brief names.
Numbers like 299 in mail names identify the brief.


## Carry slot

A carry slot stores one item for one agent.
The JaxLife food world uses one slot per agent.
Config keys `ALLOW_CARRY` and `CARRY_CAPACITY` control it.

Pickup and drop use the push logit.
A value greater than 0.3 picks up the item.
A value less than minus 0.3 drops the item.

The matter world stores items in body inventory slots.
`BodyConfig.inventory_size` sets the slot count.
The default count is one slot per body.


## Cell

A cell is one position in the material grid.
The `Cells` record in `matter/cells.py` holds cell fields.
Each cell holds one material id and field values.

Fields cover temperature, charge, burn, and age.
Fields also cover light, odor, and sound.
Grid axes use the order `[x, y, z]`.

Gravity acts toward `y` zero.
The senses code also calls one patch cell a voxel.

## Epoch

An epoch is a viewer run counter.
The counter starts at zero.
The counter rises on each reset.

The page drops saved history when the epoch changes.
Sandbox edits carry an epoch value.
The server rejects an edit with a stale epoch.

Status objects report the current epoch.
See `viewer/sim.py` and `viewer/sandbox_sim.py`.

## Gate

A gate is a pass bar test.
A gate must pass before training starts.
ADR 0012 defines Gates 1 to 5 for world physics.

ADR 0013 defines one pass bar per evolution stage.
Gate scripts live under `experiments/`.
A failed gate stops the next stage.

Evolution starts only when the gate passes.

## Genome

A genome holds the evolved parameters of one brain.
The `GrowingBrain` genome holds weights and masks.
It holds plasticity genes and noise genes.

It holds growth genes for lifetime RigL.
Evolution search saves genomes in `.npz` files.
The viewer replays one genome with `--genome`.

Mutation changes genomes between generations.
A newborn starts from a copied parent genome.

## Hormone (neuromodulator)

A hormone is a slow evolved modulator signal.
`GROW_HORMONES` sets the channel count.
Zero channels use the scalar energy signal only.

Each channel has emission and receptor weights.
Receptors have gain, bias, and plasticity genes.
Phasic receptors read release minus tonic level.

ADR 0006 defines the hormone design.
The brain code lives in `brains/growing.py`.

## Margolus phase

The Margolus phase is the shared block phase for one tick.
Passes pair cells inside 2 by 2 by 2 blocks.
The block offset rotates through eight phases.

`run_tick` in `matter/step.py` computes `tick % 8`.
Each pass in the tick uses the same phase value.
No two cells move into the same cell in one tick.

The phase visits each offset over eight ticks.

## OKF

OKF means Open Knowledge Format.
The `docs/` tree is an OKF v0.2 bundle.
Each non-reserved file starts with YAML frontmatter.

The spec lives in [OKF bundle specification](okf-bundle-spec.md).
Section `index.md` files link the documents in a section.
The file `docs/log.md` records bundle changes.


## Playbar

The playbar is the bottom playback bar of the sandbox viewer.
How-to text also spells the term as play bar.
The bar holds pause, resume, and step controls.

The bar holds reset and speed controls.
The bar also holds the physics ticks control.
The frontend code lives in `web/matter/playbar.js`.

The controller code lives in `web/matter/playbar_controller.js`.

## Preset

A preset is a named starter scene.
Presets build cells from catalog material names.
`scenarios/sandbox_presets.py` owns the preset builders.

A preset name chooses one builder function.
The same seed builds the same preset cells.
Presets start with no living agents.

The sandbox preset control loads a preset by name.
See [configuration and presets](config-and-presets.md).

## Slice

A slice is one bounded piece of a larger job.
Matter build slices added one layer at a time.
Each slice owns named files and named tests.

A slice merges through its own pull request.
The senses code also uses slice for a patch.
One body slices one 9 by 9 by 9 patch per step.

See `matter/senses.py` for the patch meaning.

## Snapshot

A snapshot is a saved copy of world state at one version.
Viewer state JSON is one snapshot form.
The state route returns 204 for a known version.

Viewer save writes snapshot files under the log dir.
Training saves periodic snapshots for scoring.
Sandbox snapshot stores one scene in memory.

The restore action reloads the stored scene.

## Stage

A stage is one level of a staged curriculum.
ADR 0013 defines six matter evolution stages.
Stage 1 covers foraging.

Later stages cover building and communication.
Each stage has a pass bar and a knockout control.
ADR 0003 also uses stage for brain growth steps.

Stage 2 adds the growing brain structure.
Stage 3 adds lifetime growth and pruning.

## Step and tick

A tick is one run of all physics passes.
`run_tick` in `matter/step.py` runs one tick.
A step is one full agent cycle in the matter world.

One step senses and applies brains.
One step resolves actions for every body.
One step then runs `physics_ticks` ticks.

The default is 4 ticks per step.
In the legacy JaxLife world, one step is one world update.

## Voxel

A voxel is one cell shown as a cube in 3D.
The matter grid renders each solid cell as a voxel.
The senses patch also holds voxels per cell position.

Line of sight tests walk voxel to voxel.
The sandbox ray picker targets one voxel cell.
The 3D viewer code lives in `web/matter/geom3d.js`.

