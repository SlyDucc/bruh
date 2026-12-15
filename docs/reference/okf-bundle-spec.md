---
type: Reference
title: "OKF bundle specification"
description: "Defines the Open Knowledge Format (OKF v0.2) directory layout, reserved files, and YAML frontmatter schema for this repository."
status: active
tags:
  - okf
  - documentation
  - metadata
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: okf-spec
    title: "Open Knowledge Format (OKF)"
    resource: https://okf.md
stale_after: "2027-05-30"
---

# OKF bundle specification

The `docs/` directory implements an Open Knowledge Format (`OKF` v0.2) bundle.
This structure lets both human contributors and AI coding agents navigate project knowledge predictably.

## Bundle layout and reserved filenames

- **`docs/index.md`:** Bundle root entrypoint carrying `okf_version: "0.2"` in YAML frontmatter.
- **Section directories:** The root index links directly to `adr/`, `tutorials/`, `how-to/`, `reference/`, and `explanation/`.
- **Section guides:** Keep `adr/index.md` for lifecycle rules and `templates/index.md` for template selection.
- **`docs/reports/`:** Dated experiment reports and handoffs, each with `type: Reference` frontmatter, with navigation through the root index.
  Each report states the exact commands, seeds, and result files behind its claims.
- **`docs/audit/`:** Dated read-only code and test audits, each with `type: Reference` frontmatter, with navigation through the root index.
  Each audit names the exact base commit and the slices it covered.
  Line numbers apply to that base commit only.
- **`docs/templates/`:** Starting files for each document type. Each template carries `type: Template`.
- **`docs/log.md`:** Chronological update history for changes across the knowledge bundle.
- **Non-reserved files:** All concept, decision, guide, and reference `.md` files inside `docs/`.

Do not place general concept documents in reserved `index.md` or `log.md` files, and do not keep `README.md` files inside `docs/`.

Browse section directories to find their documents. Do not maintain duplicate document inventories.
Document titles and status live in frontmatter, not in a shared inventory.

## Frontmatter schema

Every non-reserved `.md` file inside `docs/` starts at line 1 with YAML 1.2 frontmatter (`---` delimiters).

| Field | Requirement | Type | Purpose |
| :--- | :--- | :--- | :--- |
| `type` | Required | String | Maps to `ADR`, `Template`, `Tutorial`, `How-To`, `Reference`, or `Explanation`. |
| `title` | Required | String | Sentence-case human title matching the top heading. |
| `description` | Required | String | One-sentence STE summary of the document scope. |
| `status` | Recommended | String | Lifecycle state (`active`, `draft`, `accepted`, `proposed`, `rejected`, `superseded`, or `deprecated`). `rejected` is a terminal MADR decision status for an ADR whose option was evaluated and not adopted; use it instead of `deprecated` or `superseded`. |
| `tags` | Recommended | List of strings | Lowercase topical tags for agent filtering and discovery. |
| `generated` | Recommended | Map (`by`, `at`) | Author source and `RFC 3339` timestamp of the latest revision. |
| `sources` | Optional | List of maps | Upstream citations with `id`, `title`, and `resource` URLs. |
| `stale_after` | Recommended | Date (`YYYY-MM-DD`) | Target date for fresh review against repository changes. |

## Conformance rules

1. Parse `docs/index.md` first when discovering bundle contents.
2. Start every non-reserved document inside `docs/` with valid YAML frontmatter containing a valid `type`, a non-empty `title`, and a non-empty `description`.
3. Quote any YAML scalar string that contains colons or brackets.
4. Keep body prose compliant with [STE and Google style guide](ste-style-guide.md).
