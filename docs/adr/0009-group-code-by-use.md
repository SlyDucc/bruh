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
