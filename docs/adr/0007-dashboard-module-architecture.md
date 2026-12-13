---
type: ADR
title: "0007: dashboard module architecture"
description: "Splits the experiment dashboard into small modules around a run-kind registry, a route table, and native ES modules."
status: superseded
tags:
  - architecture
  - dashboard
generated:
  by: human+agent
  at: "2026-12-08T00:00:00Z"
stale_after: "2027-06-08"
---

# ADR 0007: dashboard module architecture

- **Status:** Superseded by [ADR 0015](0015-retire-legacy-2d-jaxlife-stack.md)
- **Date:** 2026-12-08

## Context

The experiment dashboard (`evolutionary_neural_networks.dashboard`) started as a tool for trainer runs.
Most work now uses evolution search runs (`evolutionary_neural_networks.es`).
The code kept two kinds of runs in a few large files:

- `store.py` had 524 lines. Each read and each action checked `is_es_run(d)` and then used one of two code paths.
- `server.py` sent each request to its handler with a long chain of `if` and `elif` statements.
- `static/index.html` had 687 lines of style, markup, and script. The script checked `d.kind === "es"` in the sidebar, the run view, the viewer, and the compare view.

To add a third kind of run, or to let the dashboard start evolution search runs, a developer had to change all of these places.
Review message 044 in `.mailbox/` lists the features that need this change.

## Decision

Split the dashboard into modules with one job each.
A new kind of run, a new endpoint, or a new view changes one module and one registry line.

### Server

| Module | Job |
| :--- | :--- |
| `files.py` | JSON and JSON-lines files, the incremental tail, run names. |
| `procs.py` | Process checks in `/proc` and detached process launch. |
| `experiments.py` | Saved experiments in `experiments/`. |
| `options.py` | An `OptionSchema` class that makes form fields from an `argparse` parser. The trainer has one instance. |
| `kinds/` | One `RunKind` class for each kind of run (`train.py`, `es.py`), and the `KINDS` registry. |
| `runs.py` | `Runs` finds the kind of a run directory and sends each call to that kind. It keeps the parts that all kinds share, such as notes and log tails. |
| `routes.py` | A table of routes: method, path pattern, and handler function. |
| `server.py` | HTTP only: the security checks, JSON replies, error codes, and static files. |
| `gpu.py` | GPU status from `nvidia-smi`. |

A `RunKind` gives `detect`, `summary`, `detail`, `metrics`, `bench`, `start`, `resume`, and `stop`.
The base class refuses `start`, `resume`, and `stop`, so a kind that only reads runs needs no code for them.

### Page

The page uses native ES modules in `static/js/`, with no build step.
A small router (`router.js`) opens the views by name, so the view modules do not import each other.
Each kind of run has one module in `static/js/kinds/` with the same functions: the run view, the sidebar text, the viewer hint, and the compare series.
The server sends only `.html`, `.css`, and `.js` files from `static/`, and refuses paths outside that folder.

## Alternatives considered

- **Keep the files and add more branches.** This needs no work now, but each new kind of run touches more places. Rejected.
- **A web framework (Flask, FastAPI) on the server.** It adds a dependency to a tool that uses only the standard library and never imports JAX. A route table gives the same clarity. Rejected.
- **A front-end framework with a build step (React, Vite).** It adds Node.js tools to a Python project for a page of 700 lines. Native ES modules give the split with no tools. Rejected.

## Consequences

### Positive

- The dashboard can get evolution search actions (start, stop, continue) and an evolution search option form in `kinds/es.py` and `js/kinds/es.js`, with few other changes.
- Each module is short enough to read in one pass.
- The API and the page do not change, so the existing tests check the split.

### Negative and risks

- The page loads about 15 small files instead of 1. On the loopback address this cost is small.
- The static file route is new code that reads files. Tests check that it refuses paths outside `static/` and other file types.
