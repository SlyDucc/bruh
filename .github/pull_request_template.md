<!-- Fill every section. Write "none" when a section does not apply. Delete these comments. -->

## Why

<!-- The problem this change solves, before anything about the change itself:
     - what goes wrong today, with evidence (a failing command, a wrong doc line with file:line, a measurement);
     - who or what it affects;
     - what happens if this pull request does not merge.
     "Cleanup", "improve", or "refactor" alone is not a reason. -->

## Summary

<!-- One or two sentences: what changes. -->

## Source

<!-- Closes #<issue>, or the ADR or pull request this change carries out. -->

## Changes

<!-- One line for each file or group of files. Name moved and deleted files. -->

## Verification

<!-- The commands you ran and their results. Paste counts, not adjectives:
     "512 passed, 0 failed in 41 s", not "tests pass". Say what you did not run. -->

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup
.venv/bin/ruff format --check . && .venv/bin/ruff check .
.venv/bin/python scripts/check_code_size.py --require-empty
```

## Behavior changes

<!-- Results that change for the same seed and config: simulation output, scores, file formats, CLI flags.
     Write "none" for a pure refactor, and say how you checked that. -->

## Rules

<!-- New hard rules or limits in this change, each with its source and reason (ADR 0021).
     Also name any rule this change followed where its reason did not seem to apply. -->

## Risks

<!-- What can break, and how to undo the change. -->
