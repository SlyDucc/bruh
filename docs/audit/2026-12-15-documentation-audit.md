---
type: Reference
title: "Documentation audit, 2026-12-15"
description: "Records a point-in-time audit of the documentation bundle: conventions, link and frontmatter integrity, and the OKF status-enum defect that the audit found and fixed."
status: active
tags:
  - audit
  - documentation
  - okf
generated:
  by: human+agent
  at: "2026-12-15T00:00:00Z"
stale_after: "2027-06-15"
---

# Documentation audit, 2026-12-15

This review audits the `docs/` Open Knowledge Format (`OKF` v0.2) bundle and the
root Markdown files for internal consistency, link integrity, frontmatter
conformance, and agreement with the source code.

The review covers [commit `f590dfe`](https://github.com/SlyDucc/bruh/tree/f590dfe7f0d8a47d8483f248bed21916ee86f0cb).
Line numbers below apply to that base commit only.

## Scope and method

The audit combined the committed contract tests with a standalone cross-reference
scan:

- `tests/python/repo/test_docs_okf.py` (frontmatter, section-index links, relative-link
  resolution, and superseded-ADR citation checks).
- `tests/python/repo/test_doc_code_refs.py` (backticked Python paths, named definitions,
  command flags, and sandbox preset names resolve to real code).
- `tests/python/repo/test_living_doc_paths.py` (backticked repo paths in living docs exist).
- A one-off scan for broken in-page `#anchors`, malformed frontmatter dates, undocumented
  `status` values, and stale references to retired modules and scripts.

The committed tests already enforce link resolution, frontmatter presence, and code-path
references, so the audit focused on the gaps those tests leave open.

## Defect found and fixed

### OKF status enum omits `rejected`

`../reference/okf-bundle-spec.md` listed the allowed `status` values as
`active`, `draft`, `accepted`, `proposed`, `superseded`, and `deprecated`.
`../adr/0004-predictive-coding-learning-signal.md` uses `status: rejected`,
which is a terminal MADR decision status for an option that was evaluated and not
adopted (see the 2026-12-02 changelog entry: "Marked ADR 0004 rejected as
default"). The `OKF` spec and the one ADR disagreed.

Fix: added `rejected` to the `status` enum in `../reference/okf-bundle-spec.md`
with a note that it is a terminal MADR status, distinct from `deprecated` and
`superseded`.

### Prevention gap: frontmatter `status` and dates were not validated

`test_docs_okf.py` checked frontmatter `type`, `title`, and `description`, but did
not validate the `status` enum, `generated.at`, or `stale_after` date formats, and
its link check strips `#anchors`, so broken in-page and cross-file anchors passed
silently.

Fix: added three contract tests to `tests/python/repo/test_docs_okf.py`:

- `test_frontmatter_status_values_valid` — every `status` is in the OKF enum
  (now including `rejected`).
- `test_frontmatter_dates_well_formed` — `generated.at` is RFC 3339
  (`YYYY-MM-DDTHH:MM:SSZ`) or `YYYY-MM-DD`, and `stale_after` is `YYYY-MM-DD`.
- `test_markdown_anchor_targets_exist` — every `#anchor` in a Markdown link points
  to a real heading slug in the target document.

## By design, not a defect

- **ADR title vs heading:** every ADR frontmatter title uses the `NNNN: short
  description` form while the top heading adds the `ADR` prefix (for example
  `title: "0004: ..."` and `# ADR 0004: ...`). This matches
  `../adr/0000-adr-template.md`, which prescribes `title: "NNNN: short decision
  title"`. The OKF spec line "title matching the top heading" therefore does not
  apply to ADRs; the ADR template governs ADR titles. No change made.
- **`package-map.md` is intentionally uncommitted** (pull request 185): the
  changelog entries that say "regenerated `docs/reference/package-map.md`" are
  historical. `scripts/gen_project_reference.py --package-map` prints the map to
  stdout. No missing file.

## Checks that passed

- All relative Markdown links resolve, including the `README.md#set-up` anchor from
  `CONTRIBUTING.md`.
- All in-page and cross-file `#anchors` resolve to real headings.
- Frontmatter `type`, `title`, and `description` are present on every non-reserved
  doc; `status` and date fields are well formed.
- The matter catalog holds exactly **24 materials**, matching
  `docs/reference/matter-guide.md`; the guide's per-pass rate tuple
  `(1, 1, 2, 2, 2, 2, 8, 2)` matches `matter/step.py:DEFAULT_PASS_RATES`, and the
  eight passes in the guide match `DEFAULT_PASSES`.
- ADR 0013's "six-stage curriculum" table lists six stages, matching its
  description.
- Living docs (tutorials, how-to, reference, explanation) contain no references to
  retired modules (`evolutionary_neural_networks.train`, `.es`, `.dashboard`) or
  retired JaxLife guides; the only `JaxLife` mentions are bibliography entries in
  `docs/reference/hebbian-global-signaling-papers.md`.
- Code paths cited in `README.md` and `AGENTS.md` (stage runners under
  `experiments/evolve/` and `experiments/gates/`, remote scripts under
  `scripts/remote/`, the viewer module) exist, and `runs/` is gitignored as the
  stage default output directory.

## Files changed

- `../reference/okf-bundle-spec.md` — added `rejected` to the `status` enum.
- `../../tests/python/repo/test_docs_okf.py` — added status, date, and anchor contract tests.
