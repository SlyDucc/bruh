---
type: ADR
title: "0001: documentation, OKF, and STE linting"
description: "Combines Open Knowledge Format (OKF v0.2), four document types, MADR ADRs, ASD-STE100, and Google documentation style enforced with Vale."
status: accepted
tags:
  - okf
  - ste
  - google-style
  - vale
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: okf-spec
    title: "Open Knowledge Format (OKF)"
    resource: https://okf.md
  - id: google-style
    title: "Google developer documentation style guide"
    resource: https://developers.google.com/style
stale_after: "2027-05-30"
---

# ADR 0001: documentation, OKF, and STE linting

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

Long-lived projects lose clarity when docs mix tutorials, reference tables, and unstructured prose.
Ambiguous phrasing, passive voice, missing metadata, and inconsistent terms slow down human readers and AI coding agents.

## Decision

Structure `docs/` with **OKF v0.2**, four **document types**, and **MADR ADRs**, and lint prose with **Vale** (`STE` plus `Google` rules):

1. **OKF v0.2 bundle:** Store `docs/` with `index.md` entrypoints, `log.md`, and YAML frontmatter on every concept file.
2. **Document types and MADR:** Split `docs/` into `tutorials/`, `how-to/`, `reference/`, `explanation/`, and `adr/`.
3. **Vale rules:** Enforce ASD-STE100 (`.vale/styles/STE/`), Google style (`.vale/styles/Google/`), and the `Project` vocabulary.
4. **Rule precedence:** ASD-STE100 governs contractions, sentence length, and plain verbs; Google style governs headings, tense, and formatting.

## Alternatives considered

- **Unlinted Markdown docs:** Fast to write, but drifts quickly into long ambiguous sentences and inconsistent naming.
- **Dedicated STE CLI only:** Useful standalone checks, but lacks Google style rules and vocabulary control.

## Consequences

### Positive

- Every document carries machine-readable `OKF` provenance and serves one audience intent.
- Vale flags passive voice, title-case headings, first-person plural pronouns, and misspelled project terms.
- Controlled vocabulary keeps product names, tool names, and module names uniform everywhere.

### Negative and risks

- Authors spend extra effort writing active, sentence-case, STE-compliant prose and YAML frontmatter.
- Contributors must add new technical terms to `.vale/styles/config/vocabularies/Project/accept.txt`.
