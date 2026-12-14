# Architecture decision records

This directory stores Architecture Decision Records (`ADRs`) in `MADR` and `OKF` format.
Each ADR records one major technical choice, its context, and its trade-offs.

## ADR lifecycle

- **Draft:** The record collects ideas and open options. It holds no decisions yet.
- **Proposed:** Authors open the record for review before implementation starts.
- **Accepted:** The project adopts the decision as active architecture guidance.
- **Deprecated:** The decision no longer applies to new source code.
- **Superseded:** A newer ADR replaces this decision and links back to it.

## Index

| ID | Title | Status | Record |
| :--- | :--- | :--- | :--- |
| `0000` | `MADR` template | Template | [ADR template](0000-adr-template.md) |
| `0001` | Documentation, OKF, and STE linting | Accepted | [Documentation, OKF, and STE linting](0001-documentation-and-ste-linting.md) |
| `0002` | Source layout and code style | Accepted | [Source layout and code style](0002-source-layout-and-code-style.md) |
| `0003` | Growing Hebbian agents in a growing environment | Accepted | [Growing Hebbian agents in a growing environment](0003-growing-hebbian-agents-and-environment.md) |
| `0004` | Predictive coding as a dense learning signal | Proposed | [Predictive coding as a dense learning signal](0004-predictive-coding-learning-signal.md) |
| `0005` | Biologically grounded cooperative ecosystem | Superseded by `0015` | [Biologically grounded cooperative ecosystem](0005-cooperative-ecosystem-design.md) |
| `0006` | Evolved unlabeled artificial hormones | Accepted | [Evolved unlabeled artificial hormones](0006-evolved-artificial-hormones.md) |
| `0007` | Dashboard module architecture | Superseded by `0015` | [Dashboard module architecture](0007-dashboard-module-architecture.md) |
| `0008` | Dashboard visual design, run visualization, and manual interaction | Superseded by `0015` | [Dashboard visual design, run visualization, and manual interaction](0008-dashboard-visual-design-and-interaction.md) |
| `0009` | Group code by use, and one frontend folder | Accepted | [Group code by use, and one frontend folder](0009-group-code-by-use.md) |
| `0010` | A curriculum of arenas that need more and more communication | Superseded by `0011` | [A curriculum of arenas that need more and more communication](0010-communication-curriculum.md) |
| `0011` | A roadmap to higher agent intelligence | Accepted | [A roadmap to higher agent intelligence](0011-intelligence-roadmap.md) |
| `0012` | A material world with physics and chemistry | Accepted | [A material world with physics and chemistry](0012-material-world.md) |
| `0013` | Evolution curriculum in the material world | Accepted | [Evolution curriculum in the material world](0013-matter-evolution-curriculum.md) |
| `0014` | One job for each module and function | Accepted | [One job for each module and function](0014-one-job-module-and-function-limits.md) |
| `0015` | Retire the legacy 2D JaxLife stack | Accepted | [Retire the legacy 2D JaxLife stack](0015-retire-legacy-2d-jaxlife-stack.md) |
| `0016` | Package import layers and acyclic dependency direction | Accepted | [Package import layers and acyclic dependency direction](0016-package-import-layers.md) |
| `0017` | One runner for evolution stages | Accepted | [Shared stage runner](0017-shared-stage-runner.md) |
| `0018` | Typed brain configuration, edge I/O, one sandbox owner, and agent action events | Accepted | [Domain boundaries and value types](0018-domain-boundaries-and-value-types.md) |
| `0019` | Reduce physics work in inactive regions | Proposed | [Physics work scheduling](0019-physics-work-scheduling.md) |
| `0020` | Pressure and motion in liquids and gases | Proposed | [Fluid flow](0020-fluid-flow.md) |
| `0021` | Every hard rule has a source, a reason, and a review condition | Accepted | [Rules with sources and reasons](0021-rules-with-sources-and-reasons.md) |
