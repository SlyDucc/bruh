---
type: ADR
title: "0009: group code by use, and one frontend folder"
description: "Puts code next to the code that uses it, not in top-level folders by language, and puts all frontend files in one web folder in the Python package."
status: accepted
tags:
  - architecture
  - layout
  - dashboard
generated:
  by: human+agent
  at: "2026-12-09T00:00:00Z"
stale_after: "2027-06-09"
---

# ADR 0009: group code by use, and one frontend folder

- **Status:** Accepted
- **Date:** 2026-12-09
- **Changes:** Amends [ADR 0002](0002-source-layout-and-code-style.md) (one folder for each language under `src/`) and the static file folders of [ADR 0007](0007-dashboard-module-architecture.md).

## Context

ADR 0002 gives each language its own folder under `src/`.
The frontend had 2 folders: `dashboard/static/` (HTML, CSS, and 17 JavaScript modules) and `viewer/static/index.html`.
The dashboard page shows the viewer page in a frame, so the 2 pages are 1 frontend.

The human owner gave this rule: what uses what is more important than large top-level folders.
A folder for each language puts code far from the code that uses it.

## Decision

1. **Group code by use.** Put code next to the code that uses it. Do not make a top-level folder for a language or a file type.
2. **Tests stay in `tests/`.** This is the only exception. Tests use the package as an installed user does (ADR 0002).
3. **One frontend folder:** `src/evolutionary_neural_networks/web/`. Only the dashboard server and the viewer server use it, and the folder is next to both of them.

   | Path | Contents |
   | :--- | :--- |
   | `web/index.html` | The dashboard page. |
   | `web/viewer.html` | The world and arena viewer page. |
   | `web/css/` | Style sheets. |
   | `web/*.js`, `web/kinds/*.js` | The dashboard ES modules. |

4. Both servers serve files from `web/`. The dashboard server sends only `.html`, `.css`, and `.js` files in `web/`.
5. `pyproject.toml` lists the `web/` files as package data, so a normal install (not only an editable install) has the frontend.

## Alternatives considered

- **`src/js/`, a folder for the language.** This follows ADR 0002, but it puts the frontend far from the 2 servers that use it. Rejected by the rule in this ADR.
- **A `ui/` package with the dashboard, the viewer, and `web/`.** `train/loop.py` uses `viewer/encode.py`, so training would then use a UI package. It also changes each `python -m` command of the dashboard and the viewer. Rejected.
- **`web/` in the `dashboard` package.** The viewer server would then read its page from the dashboard package, but the viewer does not use the dashboard. Rejected.

## Consequences

### Positive

- The frontend is in 1 folder, and its users are next to it.
- A normal install has the frontend files.

### Negative and risks

- Open branches that change `dashboard/static/` must rebase. Git finds the renamed files, but a file that a branch adds in `static/` must move to `web/` by hand.

## Amendment on 2026-12-13: file organization rules

This amendment supersedes the stale parts of the decision earlier in this file.
[ADR 0015](0015-retire-legacy-2d-jaxlife-stack.md) retired the dashboard and the train package.
There is no `dashboard/static/` folder and no `web/viewer.html` page.
The frontend folder now holds `web/matter_viewer.html`, `web/css/`, and `web/matter/` with `sandbox/` and `view3d/` subfolders.

The code-size allowlist reached zero entries in the R10 slice.
`scripts/check_code_size.py --require-empty` fails if any allowlist section holds an entry.
The repository gate test passes `--require-empty`, so the allowlist must stay empty.
[ADR 0014](0014-one-job-module-and-function-limits.md) states the same lock.

The packages are `brains/`, `matter/`, `scenarios/`, and `viewer/`, next to the one `web/` frontend folder.
`brains/` holds the growing brain package, its I/O, mutation, plasticity, and genome file I/O.
`matter/` holds the physics layers in the `catalog/`, `schema/`, `passes/`, `agents/`, `sandbox/`, and `scripted/` subpackages and the root layer modules.
`scenarios/` holds the shared evolution machinery at its root and the task builders in `tasks/`.
`viewer/` holds the server and the `sandbox/` package.

Organization rules for new code:

1. **Families become subpackages.** When one job grows to 3 or more modules, make a subpackage named for that job.
   The `__init__.py` re-exports the public names, so imports from the package keep a stable surface.
   Do not leave flat prefixed siblings such as `sandbox_edits.py` next to `sandbox.py`.
   Do not repeat the family prefix inside the subpackage.
2. **No tiny files and no grab-bag files.** A new module holds one job and is normally 80 to 400 lines.
   Keep a piece under about 60 lines in its caller.
   Do not add `utils.py`, `helpers.py`, or `common.py` in `src/`.
3. **Names say the job.** Use the job name only.
   Do not use numbered parts such as `part1`.
4. **Put code next to its callers.** Do not add a top-level package for a new family.
   Put the subpackage next to its callers.
5. **Tests mirror the source.** Test folders under `tests/python/` mirror the source packages.
   Test file names stay unique across `tests/python/`; keep the prefixes in test names.
   Shared test helpers live in the same folder as the tests that import them.
   Do not add `__init__.py` files in test folders.
6. **Folders stay small.** A folder holds at most 10 files.
   A larger folder needs a sentence of justification in the pull request.
   Each pull request shows the folder tree before and after, with line counts.
