---
type: ADR
title: "0023: when a file or function may pass the size limits"
description: "Proposes review guidelines that tell when a file or function may pass the ADR 0014 size limits and when it must split."
status: proposed
tags:
  - architecture
  - code-style
generated:
  by: human+agent
  at: "2026-12-16T00:00:00Z"
sources:
  - id: adr-0014
    title: "ADR 0014: one job for each module and function"
    resource: docs/adr/0014-one-job-module-and-function-limits.md
  - id: adr-0021
    title: "ADR 0021: rules with sources and reasons"
    resource: docs/adr/0021-rules-with-sources-and-reasons.md
  - id: issue-232
    title: "Proposal: size-limit exception guidelines (new ADR to amend ADR 0014)"
    resource: https://github.com/SlyDucc/bruh/issues/232
stale_after: "2027-06-16"
---

# ADR 0023: When a file or function may pass the size limits

- **Status:** Proposed
- **Date:** 2026-12-16
- **Changes:** Amends [ADR 0014](0014-one-job-module-and-function-limits.md) when a maintainer accepts this record.

## Context

[ADR 0014](0014-one-job-module-and-function-limits.md) sets hard limits: `400` lines for each file, `60` lines for each function, and McCabe complexity `12`.
The allowlist is empty, and `scripts/check_code_size.py --require-empty` enforces the limits with no exceptions.

Some splits that the limits force do not make clearer units.
For example, a split can add a single-use helper that takes 9 arguments and returns a 6-tuple.
The helper exists only to keep a linear pipeline under `60` lines.
`matter/step.py:run_tick` and `matter/agents/bodies.py:apply_body_effects` are each `60` lines (by `ast` length).
Thus each edit to these functions forces a split of this type.

[ADR 0021](0021-rules-with-sources-and-reasons.md) gives this review condition for the values `400`, `60`, and `12`: "Reviews find splits that only satisfy the number."
[Issue 232](https://github.com/SlyDucc/bruh/issues/232) is a maintainer request that reports this condition.

## Decision

This record is a proposal.
It becomes a rule only after a maintainer accepts it (ADR 0021).
Until then, ADR 0014 applies with no change.

McCabe complexity `12` stays the main signal for a split.
This record does not change it.

### Functions over 60 lines

A function can pass `60` lines when a split hides a linear sequence or adds single-use boilerplate:

- A flat, linear pipeline with low branching, for example `run_tick` or `apply_body_effects`.
- A declarative table, schema, or dispatch map, for example `_compile_material_tables`.
- Single-use local setup where a helper needs 6 or more local arrays, masks, or indices as arguments.
- A self-contained test with a long 3D scene fixture.

Split a function over `60` lines when one of these conditions is true:

- The control flow has deep nesting or high McCabe complexity.
- A sub-job has a narrow interface (2 or 3 inputs, 1 output) and a clear name.
- Other code uses the logic again, or the logic needs its own unit test.

### Files over 400 lines

A file can pass `400` lines when it has one cohesive job:

- One state model and the operations that keep its invariants.
- Declarative tables, schemas, and registries.
- A cohesive test suite for one module with shared fixtures.
- A single-algorithm numerical or physics kernel.

Split a file over `400` lines when one of these conditions is true:

- The file holds two jobs with real concept names.
  For example, `senses.py` holds line-of-sight ray tables and observation encoding.
  `world.py` holds state and step, and batched rollouts.
- Its two halves use separate imports and seldom call each other.
- A part has a clean boundary, and other modules import that part directly.

### Practical test

If a split gives two files with real concept names, such as `los.py` and `senses.py`, split the file.
If a split gives `foo_part1.py` or `_foo_helpers.py` only to satisfy a line counter, keep the file whole.

### Open questions for the maintainer

- **Exception mechanism:** The size check can allow an exception in one of three ways.
  The options are a per-file allowlist entry with a reason, an inline marker, or a higher soft limit with review.
  The maintainer chooses one before acceptance.
  Until then, `scripts/check_code_size.py` and `scripts/code_size_allowlist.json` do not change.
- **Hard upper bound:** A new hard upper bound for declarative files, for example `800` lines, is possible.
- **Split plan:** This record can change the planned split of `world.py`, `chemistry.py`, and `health.py` in [issue 230](https://github.com/SlyDucc/bruh/issues/230).

### Changes at acceptance

The pull request that accepts this record also changes these texts:

- The size-limit line in `AGENTS.md`, which says that the allowlist stays empty.
- The size checker entry in the troubleshooting section of `docs/how-to/run-tests-and-checks.md`.

ADR 0021 is an accepted record, and its rule list does not change.
This record becomes the source for each exception to the values `400`, `60`, and `12`.

## Alternatives considered

- **Keep ADR 0014 with no exceptions:** splits that only satisfy the number continue, and ADR 0021 names these splits as the review condition. Rejected.
- **Raise the limits for all code:** large files with two jobs also get past the check. Rejected.
- **Reviewer judgement with no written guideline:** each review applies a different standard. Rejected.

## Consequences

### Positive

- Linear pipelines and declarative tables stay in one readable unit.
- Reviewers have one written test for each exception.
- Splits follow real concepts, not line counts.

### Negative and risks

- Each exception needs reviewer judgement, and a machine cannot check all of it.
- The exception mechanism adds work to `scripts/check_code_size.py` and its tests.
- Without a hard upper bound, a file can grow slowly past the point where one reader can follow it.
