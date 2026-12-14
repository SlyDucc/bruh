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

Create an Architecture Decision Record (`ADR`) when a design choice crosses module boundaries or picks major tools.

## Steps

1. Copy the [ADR template](../adr/0000-adr-template.md) into `docs/adr/`.
2. Name the file `NNNN-short-title.md` with the next four-digit number.
3. Fill in the `OKF` YAML frontmatter with `type: ADR`, `status: proposed`, and a sentence-case `title`.
4. Write `Context`, `Decision`, `Alternatives considered`, and `Consequences` in active STE prose.
5. Add a row to the [ADR index](../adr/index.md) and a note to [Knowledge bundle log](../log.md).
6. Run `vale` to check `STE` and Google style rules on the new file.
7. Update `status` to `accepted` in YAML frontmatter and body metadata after review.
