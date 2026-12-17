---
type: How-To
title: "How to add an ADR"
description: "Explains how to create and lint a new Architecture Decision Record."
status: active
tags:
  - adr
  - madr
  - okf
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to add an ADR

Create an Architecture Decision Record (`ADR`) for each important architecture choice that is hard to reverse.
Significant process decisions can also use an ADR, as [ADR 0021](../adr/0021-rules-with-sources-and-reasons.md) shows.
Use the [contributing guide](../../CONTRIBUTING.md) for routine process instructions.
Do not write an ADR for each small change or choice that is easy to undo.
Keep each ADR to one decision.

ADR 0021 requires a source, a reason, and a review condition for each hard rule.
A proposed rule from an agent takes effect only after a maintainer accepts it in an ADR or pull request.

## Accepted ADRs do not change

An ADR records one decision at one date.
After acceptance, change an ADR only in these cases:

- **A later ADR replaces it.** The later ADR names the old ADR in its `Changes` line.
  The old ADR gets only a status update, such as `Superseded by 0024`.
- **It was wrong when written.** Correct only the false fact, and name the evidence in the pull request.
- **Its status is wrong.** Change only the status fields.

Do not add sections, rows, review notes, or links to an accepted ADR.

## Steps

1. Open an issue with the `design` label. Collect the options and objections there before you write the ADR.
2. Copy the [ADR template](../adr/0000-adr-template.md) into `docs/adr/`.
3. Name the file `NNNN-short-title.md` with the next four-digit number.
4. Fill in the `OKF` YAML frontmatter with `type: ADR`, `status: proposed`, and a sentence-case `title`.
   Add the design issue to `sources` and link it from `Context`.
5. Write `Context`, `Decision`, `Alternatives considered`, and `Consequences` in active STE prose.
6. Add the ADR number and its paths to [the scope map](../adr/scopes.toml).
7. Run `vale` to check `STE` and Google style rules on the new file.
8. Update `status` to `accepted` in YAML frontmatter and body metadata after review.
9. Close the design issue when the ADR is accepted or rejected.

## Find decisions by path

Use repository paths in `docs/adr/scopes.toml`. List source files and their tests under `[paths]`.
Each entry matches the named file or the whole directory tree. Use `[]` for a decision that applies only to history.

Use `[conventions]` for shared code rules and `[background]` for rejected designs that still have code.
Keep the title and status in the ADR. The lookup skips superseded decisions.

Run `python scripts/adr_context.py AGENTS.md` to check a path. You can pass several paths, including new files.
Run `python scripts/adr_context.py --diff origin/main` to check the branch from the common ancestor.
This includes local edits, new files that Git does not ignore, and both paths of a rename.
