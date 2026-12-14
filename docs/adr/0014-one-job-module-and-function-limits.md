---
type: ADR
title: "0014: one job for each module and function"
description: "Sets hard size and complexity limits for every Python and JavaScript file and function."
status: accepted
tags:
  - architecture
  - code-style
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
sources:
  - id: adr-0002
    title: "ADR 0002: source layout and code style"
    resource: docs/adr/0002-source-layout-and-code-style.md
  - id: adr-0009
    title: "ADR 0009: group code by use, and one frontend folder"
    resource: docs/adr/0009-group-code-by-use.md
stale_after: "2027-06-12"
---

# ADR 0014: one job for each module and function

- **Status:** Accepted
- **Date:** 2026-12-12
- **Changes:** Extends [ADR 0002](0002-source-layout-and-code-style.md) with hard limits for file size, function size, and complexity.
- **Review:** [ADR 0021](0021-rules-with-sources-and-reasons.md) records the source of the limit values and the condition for a new review.

## Context

The project keeps one standing rule for all code in `src/`, `tests/`, `scripts/`, and `experiments/`: every file does one job, and every function does one job.
Large files mix several jobs in one place.
Large functions hide control flow and make review hard.
Readers cannot tell the purpose of a file from its structure alone.
The project needs a check that a machine can run on each change.
A written rule alone does not stop new large files from new work.

## Decision

Each tracked `.py` and `.js` file under `src/`, `tests/`, `scripts/`, and `experiments/` meets all limits in the table.

| Limit | Value |
| :--- | :--- |
| Lines per file | At most `400` lines |
| Lines per function | At most `60` lines, with nested functions counted inside the parent function |
| Cyclomatic complexity in Python | McCabe complexity at most `12`, with ruff rule `C901` |
| Module-purpose header | One opening sentence that names the one job of the file |

New and changed files open with one sentence that names the one job of the file.
The sentence ends with a period.
Python files put the sentence in the module docstring.
JavaScript files put the sentence in a leading comment, before any import, export, or code.

The script `scripts/check_code_size.py` scans all tracked Python and JavaScript files.
The script `scripts/_js_size_scan.py` scans JavaScript text for function spans and headers.
The Python scan uses the `ast` module.
The JavaScript scan skips comments and strings, so braces in those places do not count.

The test file `tests/python/repo/test_code_size.py` covers both scans and the allowlist rules.
The live gate test runs the checker over the workspace.
The ruff rule `C901` checks McCabe complexity with `max-complexity = 12` in `pyproject.toml`.

The file `scripts/code_size_allowlist.json` records current violations during the split work.
Each entry holds a cap that matches the live size or the live complexity.
The checker fails on a violation without an entry.
The checker fails on an entry with no live violation, so a fixed file loses its entry in the same change.
The checker fails when the live value exceeds a cap.

A per-file ruff ignore for `C901` exists for a file only when the allowlist holds a `C901` entry for that file.
The flag `--check-base <git-ref>` compares the allowlist with a base revision.
That check rejects new entries and raised caps, so the allowlist only shrinks.
The flag `--require-empty` fails if any allowlist section holds an entry.
The final split makes the allowlist empty and turns that check on for good.

## Alternatives considered

- **Reviewer judgement alone:** reviewers miss slow growth across many small changes. Rejected.
- **A style guide without a machine check:** new files drift past the limits between reviews. Rejected.
- **Line limits without a complexity limit:** a short function can still hold hard control flow. Rejected.

## Consequences

### Positive

- A reader sees the one job of a file from the first sentence.
- Reviewers read each function in one screen.
- Splits keep each change small and safe to review.
- The allowlist shrinks with each split and reaches zero at the end.

### Negative and risks

- Split work takes time across many files.
- Authors feel the limits during active development.
- The JavaScript scan holds a custom lexer, so new syntax can need scan updates.
