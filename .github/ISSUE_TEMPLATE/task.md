---
name: Task
about: A change to make, written so that a person or a coding agent can do it and check it.
title: ""
labels: enhancement
---

<!-- Fill every section. Write "none" when a section does not apply. Delete these comments. -->

## Why

<!-- The problem: what goes wrong today, with evidence, and what it costs if nobody fixes it. -->

## Goal

<!-- One or two sentences: the result, not the method. -->

## Source

<!-- Why this change exists. Link the ADR, issue, or pull request.
     If a person asked for it, quote their words exactly, and do not widen them. -->

## Scope

- **Change:** <!-- files or modules to change -->
- **Do not change:** <!-- files, interfaces, or behavior that must stay the same -->

## Acceptance checks

<!-- Commands that pass when the task is done, each with its expected result.
     A reviewer runs these. Prefer a test name over a description. -->

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/python/<path>::<test>   # expect: passed
```

## Constraints

<!-- Only rules that apply to this task, each with its source (ADR or PR), for example:
     - Seeded randomness only (ADR 0011). -->

## Open questions

<!-- Decisions this issue does not make. A person answers them before the work starts. -->
