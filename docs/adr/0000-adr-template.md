---
type: Template
title: "ADR template"
description: "Provides the standard MADR and OKF frontmatter template for project architecture decisions."
status: active
tags:
  - adr
  - template
  - madr
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# ADR 0000: MADR template

Copy this YAML frontmatter and Markdown structure when you open a new Architecture Decision Record (`ADR`).

```yaml
---
type: ADR
title: "NNNN: short decision title"
description: "One-sentence STE summary of the architectural choice."
status: proposed
tags:
  - architecture
generated:
  by: human+agent
  at: "YYYY-MM-DDTHH:MM:SSZ"
stale_after: "YYYY-MM-DD"
---
```

Put this status block directly under the top heading:

```markdown
- **Status:** Proposed
- **Date:** YYYY-MM-DD
- **Changes:** Optional. Name the ADR that this record amends or replaces.
```

## Context

Describe the problem, technical constraints, and forces that drive this choice.
Keep statements factual and specific.

## Decision

State the chosen architecture or design rule in active voice.

## Alternatives considered

List the main alternatives you evaluated and explain why you rejected each option.

- **Option A:** Summary and reason for rejection.
- **Option B:** Summary and reason for rejection.

## Consequences

### Positive

- List benefits and capabilities that this decision gives the project.

### Negative and risks

- List added complexity, limits, or maintenance costs.
