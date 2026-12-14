---
type: How-To
title: "How to add an ADR"
description: "Explains how to create, index, and lint a new Architecture Decision Record."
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
Do not write an ADR for a small change, a process rule, or a choice that is easy to undo.
Put process rules in the [contributing guide](../../CONTRIBUTING.md).
Keep each ADR to one decision.

## Accepted ADRs do not change

An ADR records one decision at one date.
After acceptance, change an ADR only in these cases:

- **A later ADR replaces it.** The later ADR names the old ADR in its `Changes` line.
  The old ADR gets only a status update, such as `Superseded by 0024`, and the matching row in the ADR index.
- **It was wrong when written.** Correct only the false fact, and name the evidence in the pull request.
- **Its status is wrong.** Change only the status fields and the ADR index.

Do not add sections, rows, review notes, or links to an accepted ADR.

## Steps

1. Copy the [ADR template](../adr/0000-adr-template.md) into `docs/adr/`.
2. Name the file `NNNN-short-title.md` with the next four-digit number.
3. Fill in the `OKF` YAML frontmatter with `type: ADR`, `status: proposed`, and a sentence-case `title`.
4. Write `Context`, `Decision`, `Alternatives considered`, and `Consequences` in active STE prose.
5. Add a row to the [ADR index](../adr/index.md).
6. Run `vale` to check `STE` and Google style rules on the new file.
7. Update `status` to `accepted` in YAML frontmatter and body metadata after review.
