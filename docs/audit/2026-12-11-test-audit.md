---
type: Reference
title: "Test audit, 2026-12-11"
description: "Read-only audit of the test suites covering coverage gaps, slow tests, and flaky tests."
status: deprecated
tags:
  - audit
  - tests
stale_after: "2026-12-14"
---

# Test audit, 2026-12-11

> **Historical record.** This page describes the code on its date. Much of it no longer applies.
> The code is the reference. Do not act on the findings or next steps here without checking the code first.

This document audits tests that pass to pass.
No source changes accompany this document.
The audit covered matter passes, senses and actions, brains and ES.
It also covered scenarios and stage scripts, viewer and web code, and cross-cutting rules.
Probes ran on CPU with `JAX_PLATFORMS=cpu`.
Auditors used no timeout wrappers.

`main` at `aa7ae93` forms the base.
The base includes merged sandbox PR #64 and guide PR #63.
The base does not include the in-flight audit-fix batch.
Some findings name code that batch already changes.
Each such row says so.

## Method

Auditors read every test in their slice.
Auditors marked each weak test with `file:line` and a reason.
Auditors then ran mutation probes in throwaway worktrees.

Each probe applied one small deliberate mutation to production code.
Each probe ran only the relevant test file.
Each probe reverted the mutation after the run.
A mutation that no test catches is a surviving mutation.

A surviving mutation proves a cannot-fail gap with evidence.

Totals: `581` test functions and `624` collected items.
Default runs skip `39` slow items in `15` files.
No `xfail` markers exist in the suite.
No unconditional permanent skips exist in the suite.

## Findings

Severity `cannot-fail` means wrong behaviour passes by construction.
Severity `weak` means tests pin only part of the behaviour.
Severity `note` means a sound test with a stated blind spot.

| Severity | Test | Location | Why it cannot fail |
| :--- | :--- | :--- | :--- |
| cannot-fail | `test_limited_vision_wall_occludes_fruit` | `test_senses.py:359` | Assert ends in `or True`. Odor difference is never checked. Fixed later in audit-fix batch. |
| cannot-fail | whole `test_wire.py` file | `test_wire.py:70,99,136` | All 3 tests are slow-marked. Default runs skip them. Two asserts fail under `--runslow` today. |
| cannot-fail | `test_snapshot_payload_keeps_alive_agents_and_is_strict_json` | `test_viewer.py:48` | `y`, `age`, `action`, `bots` never asserted. Wrong `y` source passes. |
| cannot-fail | `test_sandbox_http_api_roundtrip` cell checks | `test_sandbox_server.py:354` | Numeric cell fields never asserted. Zeroed fields pass. |
| cannot-fail | `test_server_routes` query handling | `test_viewer.py:100` | No garbage `v` or `since` value is ever sent. Wrong fallback passes. |
| cannot-fail | sandbox web structure test | `test_sandbox_web.py:59` | Marker strings only. `DRAG_PX = 500` passes. JS never executes. |
| cannot-fail | `test_rollout_dam_flags_follow_breach_cells` | `test_building.py:137` | Test asserts `building_verified` only as False. No positive control exists. |
| cannot-fail | step-up reach tests | `test_step_up.py:116,150` | Both tests discard the verified flag. Food floor has no test. |
| cannot-fail | `test_rollout_flags_turn_true_when_dug_and_flooded` | `test_stage3.py:117` | Test pre-digs and pre-plants. Chain order is untestable there. No negative case. |
| cannot-fail | `test_rollout_smoke_shapes_and_determinism` | `test_scripted_tasks.py:131` | Slow-marked. Asserts shapes only. No behaviour from scripted agents. |
| weak | react chance cases | `test_react.py:6` | Test authors probed positive keys to fire. No eligible pair with a blocking draw exists. |
| weak | heat diffusion exact oracle | `test_heat_fire.py:124` | Exact case uses a uniform bedrock grid. Neighbour term is identical there. |
| weak | `test_measure_health_and_recovery_jit_vmap` | `test_health.py:228` | Slow-marked. Asserts shapes and finiteness only. No expected values. |
| weak | senses reference oracle | `test_senses.py:242` | Reference imports scalar and grid helpers from code under test. Shared bugs pass. |
| weak | place and push occupancy | `test_bodies_actions.py` | Tests pin the move race. Place and push-destination guards have no test. Fixed later in audit-fix batch. |
| weak | charge lifecycle in actions | `test_bodies_actions.py` | Every scenario charge is zero. Clear and move rules are invisible. Fixed later in audit-fix batch. |
| weak | `learning_off` hormone keys | `test_growing.py:1451` | Test asserts only one hormone key to zero. Other keys escape checks. |
| weak | growing plasticity sign | `test_growing.py` | Asserts are parity or not-equal only. A global sign flip passes. |
| weak | STDP rule | `test_growing.py:1462` | Asserts magnitude greater than zero only. Tests leave sign and scale unpinned. |
| weak | ES growing mutator | `test_es.py:36` | Fixture is Hebbian only. Mask invariant never runs at ES layer. |
| weak | stage pass bars in experiments | `experiments/matter_evolve_stage*.py` | No test imports these scripts. Tests leave bars and checkpoint logic untested. |
| weak | train and eval seed disjointness | `experiments/matter_evolve_stage*.py` | No test locks seed bases apart. A modulus change can collide silently. |
| weak | `capacity_metrics` values | `test_stage3.py:147` | Key set and finiteness only. No value oracle exists. |
| weak | shift schedule distribution | `test_stage2.py:103` | One seed in range only. A constant shift passes. |
| weak | sweep flammability scaling | `test_scenarios.py:124` | Expected values use the same conversion under test. Formula bugs pass. |
| weak | JS behaviour tests | web test files | Substring presence only. Inverted logic with same strings passes. |
| note | jit-equals-eager tests | matter test files | About 25 cases compare code against itself. They pin determinism, not correctness. |
| note | perf goldens | `golden_perf3_*.npz` | Born in refactor commit `c0bb13a`. No generator script exists. Provenance rests on author claim. |
| note | `importorskip("world.world")` files | 7 test modules | 159 items vanish silently in a clean checkout without JaxLife linked. |
| note | node syntax tests | 2 web tests | Both skip when node is absent. Node is absent on this host. |

## Surviving mutations

Each row lists one mutation that no test in its slice caught.
`22` mutations survived across all slices.

| Module line | Mutation | Slice |
| :--- | :--- | :--- |
| `matter/passes/react.py:150` | Chance ignored. Eligible pairs always fire. | passes |
| `matter/passes/heat.py:99` | Neighbour conductivity term dropped. | passes |
| `matter/actions.py:240` | Place occupancy guard dropped. | senses/actions |
| `matter/actions.py:265` | Push charge copy dropped. | senses/actions |
| `matter/step.py:87` | Phase shifted by one tick. | senses/actions |
| `matter/world.py:216` | Burial resolve bypassed in `step_world`. | senses/actions |
| `brains/growing.py:254` | One hormone key not zeroed by `hormones_off`. | brains |
| `brains/growing.py:1229` | Dense plasticity update sign flipped. | brains |
| `brains/growing.py:1392` | STDP eligibility sign flipped. | brains |
| `es/search.py:97` | Growing mutator replaced by generic mutator. | brains |
| `scenarios/stage_common.py:73` | Near-cap threshold set to zero. | scenarios |
| `scenarios/building.py:211` | Verified drops its water condition. | scenarios |
| `scenarios/step_up.py:199` | Verified food floor set to zero. | scenarios |
| `scenarios/stage3.py:174` | Growth drops its water precondition. | scenarios |
| `scenarios/sweep_params.py:89` | Plant flammability scaling deleted. | scenarios |
| `scenarios/stage2.py:117` | Shift schedule always at low bound. | scenarios |
| `matter/scripted.py:387` | AdaptiveForager preference inverted. | scenarios |
| `matter/sandbox.py:520` | Cell inspector zeroes numeric fields. | viewer/web |
| `viewer/encode.py:61` | Snapshot `y` read from agent `x`. | viewer/web |
| `web/matter/sandbox_input3d.js:6` | `DRAG_PX` set to 500. | viewer/web |
| `viewer/server.py:58` | Garbage query int returns zero. | viewer/web |
| `matter/senses.py:194` | Transparency compare `>` becomes `>=`. | cross-cutting |

Caught mutations show the suite has real teeth in places.
Support span boundaries caught a flipped comparison in three tests.
Move density order caught a flipped comparison in eight tests.
Elite selection caught an inverted sort in two tests.
These counts suggest coverage is strong at boundaries that tests pin exactly.
Gaps sit where tests assert shapes, key sets, or one-sided outcomes.

## Skip and golden notes

Slow-gated files hide core behaviour from default runs.
Examples: all of `test_wire.py`, move conservation cases, and the legacy golden trace.
No file in this repo invokes `--runslow`.
Auditors did not check external runner flags.

The two perf goldens share one origin commit, `c0bb13a`.
No generator script exists for either file.
No regeneration commit exists for either file.
The inline brains golden has stated pre-change provenance.
That test is slow-gated, so the pin never fires by default.

Drift rewrote one test to match wrong behaviour, without intent.
Commit `574c9c3` added `support_pass` to defaults.
It did not update `test_wire.py`.
The stale pin then hid behind the slow gate.
One assert was born vacuous in commit `e2322ad`.

A later correction in commit `cd07553` fixed a baseline honestly.
That change is a correct oracle fix, not bug-matching.

## Top 10 tests to add or tighten

1. **React negative-chance test.** One eligible pair with a blocking draw.
   Assert material, age, and burn stay unchanged.
   This kills the react chance survivor.
2. **Hand-computed growing plasticity oracle.** Mirror the Hebbian sign test.
   Assert exact sign and size for dense and STDP updates.
   This kills two brain survivors.
3. **Per-key knockout table.** Assert every `learning_off` and `hormones_off` key.
   Pin hormone and STDP state under `learning_off` either way.
   This kills the hormone-key survivor.
4. **Positive verified controls.** Build worlds where every link holds.
   Assert `building_verified` and step-up verified are true.
   Add negative chain-order cases beside them.
5. **Fix stale wire pins and ungate core cases.** Update pass tuples to current defaults.
   Run behavioural slow tests by default or in CI.
6. **Repair the senses `or True` assert.** The audit-fix batch already does this.
   Keep a real presence-behind-wall case with it.
7. **Heat oracle on mixed materials.** Reuse the exact diffusion oracle.
   Pick a pair where the 1/8 cap does not bind.
   Assert exact per-cell temperatures.
8. **Execute pure JS in node tests.** Run packing, picking, and decode helpers.
   Pin numeric literals such as `DRAG_PX = 5`.
   Fail loudly when node is absent here.
9. **Assert cell and snapshot values, not keys.** Check numeric inspector fields.
   Check the full snapshot dict, including `y` and terrain shapes.
10. **Unit-test stage pass bars.** Feed fake evaluator dicts through each bar.
    Assert train and eval seed ranges stay disjoint.
    Note: checkpoint helpers arrive with the audit-fix batch.
