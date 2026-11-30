---
type: How-To
title: "How to write STE documentation"
description: "Shows how to write OKF, STE, and Google style Markdown documentation and lint it with Vale."
status: active
tags:
  - documentation
  - ste
  - google-style
  - okf
  - vale
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
stale_after: "2027-05-30"
---

# How to write STE documentation

Follow these steps to write documentation that satisfies `OKF` v0.2, `ASD-STE100`, and Google style rules.

## Prerequisites

- Read the [STE and Google style guide](../reference/ste-style-guide.md).
- Read the [OKF bundle specification](../reference/okf-bundle-spec.md).
- Install `vale` locally when you run automated checks.

## Steps

1. Choose the right Diataxis quadrant (`tutorials/`, `how-to/`, `reference/`, or `explanation/`).
2. Copy the matching file from [document templates](../templates/index.md), and fill in the `OKF` YAML frontmatter with `type`, `title`, `description`, `status`, `tags`, `generated`, and `stale_after`.
3. Write sentence-case headings and active-voice, present-tense prose addressed to `you`.
4. Keep procedural steps under 20 words and descriptions under 25 words.
5. Keep paragraphs at 6 sentences or fewer.
6. Replace contractions, Latin abbreviations, first-person plural pronouns, and unapproved verbs.
7. Update the folder `index.md` and add a dated entry in [Knowledge bundle log](../log.md).
8. Run Vale across all Markdown folders from the repository root:

```bash
vale README.md AGENTS.md docs
```

9. Fix every `error` and `warning` alert before you commit changes.
