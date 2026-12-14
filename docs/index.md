---
okf_version: "0.2"
title: "Knowledge bundle"
description: "Diataxis documentation, ADRs, and specifications for this project."
status: active
tags:
  - okf
  - diataxis
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
---

# Documentation hub

This bundle organizes project documentation with the Diataxis framework and the Open Knowledge Format (`OKF` v0.2).
The project centers on the 3D material world.
Agents with neural-network brains live in a simulated world of physical materials.
They learn during each life and evolve across generations.

Start with the [getting started tutorial](tutorials/getting-started.md), then use the physics sandbox viewer.
Every Markdown file follows ASD-STE100 and Google developer documentation style rules checked with Vale.

## Diataxis quadrants

| Quadrant | Focus | Audience need | Entrypoint |
| :--- | :--- | :--- | :--- |
| Tutorials | Learning-oriented | Follow guided steps from start to finish | [Tutorials index](tutorials/index.md) |
| How-to guides | Task-oriented | Solve one concrete task quickly | [How-to guides index](how-to/index.md) |
| Reference | Information-oriented | Look up interfaces, limits, and rules | [Reference index](reference/index.md) |
| Explanation | Understanding-oriented | Understand system architecture and design trade-offs | [Explanation index](explanation/index.md) |

## Architecture decisions and change log

Record every cross-cutting technical choice in an ADR before you write source code.
Browse the full list in the [ADR index](adr/index.md) and review updates in the [Knowledge bundle log](log.md).

## Reports and audits

Experiment reports live in the [reports index](reports/index.md).
Read-only code and test audits live in the [audit index](audit/index.md).
Start new documents from the [templates index](templates/index.md).

## Documentation standards

Read the [STE and Google style guide](reference/ste-style-guide.md) and the [OKF bundle specification](reference/okf-bundle-spec.md) before you edit documentation.
Follow [How to write STE documentation](how-to/write-ste-documentation.md) to run local lint checks.
Start each new document from a file in the [document templates](templates/index.md) folder.
