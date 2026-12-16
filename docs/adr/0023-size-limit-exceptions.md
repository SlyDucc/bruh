---
type: ADR
title: "0023: line counts are review targets, not hard caps"
description: "Makes the file and function line counts of ADR 0014 review targets and gives the guidelines that keep files lean."
status: accepted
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

# ADR 0023: Line counts are review targets, not hard caps

- **Status:** Accepted
- **Date:** 2026-12-16
- **Changes:** Amends [ADR 0014](0014-one-job-module-and-function-limits.md). The line counts `400` and `60` become review targets.

## Context

[ADR 0014](0014-one-job-module-and-function-limits.md) set hard limits: `400` lines for each file, `60` lines for each function, and McCabe complexity `12`.
The check `scripts/check_code_size.py --require-empty` failed on each file and each function over a limit, with no exceptions.

Some splits that the limits forced did not make clearer units.
For example, a split can add a single-use helper that takes 9 arguments and returns a 6-tuple.
The helper exists only to keep a linear pipeline under `60` lines.
`matter/step.py:run_tick` and `matter/agents/bodies.py:apply_body_effects` are each `60` lines (by `ast` length).
Thus each edit to these functions forced a split of this type.

[ADR 0021](0021-rules-with-sources-and-reasons.md) gives this review condition for the values `400`, `60`, and `12`: "Reviews find splits that only satisfy the number."
[Issue 232](https://github.com/SlyDucc/bruh/issues/232) is a maintainer request that reports this condition.

The maintainer gave this direction for this record on 2026-12-16:

```text
for adr 23, the goal is for clean code with good architecture, so there should be no hard caps, but files should be kept lean
```

## Decision

The goal is clean code with good architecture.
One job for each file and each function stays the rule ([ADR 0014](0014-one-job-module-and-function-limits.md)).

### 1. Line counts are targets

The values `400` lines for each file and `60` lines for each function are review targets.
They are not hard caps, and no other hard cap on line count replaces them.
Keep files and functions lean: stay under the targets unless a guideline in this record applies.

The check `scripts/check_code_size.py` prints one `review (ADR 0023)` line for each file and each function over a target.
These lines do not fail the check.
The author gives the reason for each new line in the pull request, and the reviewer applies the guidelines in this record.

This record is the source for the line-count values.
[ADR 0021](0021-rules-with-sources-and-reasons.md) is an accepted record, and its rule list does not change.

### 2. Checks that stay hard

This record does not change these checks:

- McCabe complexity at most `12` stays the main signal for a split. The check fails when a function is more complex.
- Each file opens with a one-sentence module header. The check fails when the header is missing.
- The allowlist in `scripts/code_size_allowlist.json` stays empty. It has no entries for line counts.

### 3. Functions over 60 lines

A function can pass `60` lines when a split hides a linear sequence or adds single-use boilerplate:

- A flat, linear pipeline with low branching, for example `run_tick` or `apply_body_effects`.
- A declarative table, schema, or dispatch map, for example `_compile_material_tables`.
- Single-use local setup where a helper needs 6 or more local arrays, masks, or indices as arguments.
- A self-contained test with a long 3D scene fixture.

Split a function over `60` lines when one of these conditions is true:

- The control flow has deep nesting or high McCabe complexity.
- A sub-job has a narrow interface (2 or 3 inputs, 1 output) and a clear name.
- Other code uses the logic again, or the logic needs its own unit test.

### 4. Files over 400 lines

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

### 5. Practical test

If a split gives two files with real concept names, such as `los.py` and `senses.py`, split the file.
If a split gives `foo_part1.py` or `_foo_helpers.py` only to satisfy a line counter, keep the file whole.

The planned splits in [issue 230](https://github.com/SlyDucc/bruh/issues/230) use this test.
A split in that issue that fails the test is not necessary.

## Alternatives considered

- **Keep ADR 0014 with no exceptions:** splits that only satisfy the number continue, and ADR 0021 names these splits as the review condition. Rejected.
- **Raise the limits for all code:** a higher number is still a hard cap, and it forces the same splits at a larger size. Rejected.
- **An allowlist entry or an inline marker for each exception:** each exception keeps a hard cap and adds a record to maintain. The maintainer direction is no hard caps. Rejected.
- **A hard upper bound, for example `800` lines:** this is also a hard cap. Rejected.
- **Reviewer judgement with no written guideline:** each review applies a different standard. Rejected.

## Consequences

### Positive

- Linear pipelines and declarative tables stay in one readable unit.
- Reviewers have one written test for each file and each function over a target.
- Splits follow real concepts, not line counts.

### Negative and risks

- A machine does not stop slow growth. Reviewers must read the `review (ADR 0023)` lines in the check output.
- Each file or function over a target needs reviewer judgement.
- Without a hard upper bound, a file can grow past the point where one reader can follow it. The review condition for this record is that risk: review this record when reviews find files that no guideline here supports.
