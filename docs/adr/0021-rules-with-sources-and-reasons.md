---
type: ADR
title: "0021: every hard rule has a source, a reason, and a review condition"
description: "Sets how the project writes, checks, and deletes rules in agent instructions, code comments, and documentation."
status: accepted
tags:
  - architecture
  - documentation
  - process
generated:
  by: human+agent
  at: "2026-12-14T00:00:00Z"
sources:
  - id: adr-0001
    title: "ADR 0001: documentation and STE linting"
    resource: docs/adr/0001-documentation-and-ste-linting.md
  - id: adr-0014
    title: "ADR 0014: one job for each module and function"
    resource: docs/adr/0014-one-job-module-and-function-limits.md
  - id: stale-instructions
    title: "Xu and Wu: stale instruction files override the code in coding agents"
    resource: https://www.emergentmind.com/papers/2610.30571
  - id: agents-md-eval
    title: "Gloaguen et al.: are repository-level context files helpful for coding agents?"
    resource: https://arxiv.org/abs/2602.11988
  - id: memory-trap
    title: "The memory trap: language agents overgeneralize from benign interactions"
    resource: https://arxiv.org/pdf/2611.07554
  - id: comment-accuracy
    title: "Kang et al.: inaccurate descriptions in LLM-generated code comments"
    resource: https://arxiv.org/abs/2406.14836
stale_after: "2027-06-14"
---

# ADR 0021: every hard rule has a source, a reason, and a review condition

- **Status:** Accepted
- **Date:** 2026-12-14
- **Changes:** Adds rules for how the project writes rules. Records the sources of the rules in `AGENTS.md` and [ADR 0014](0014-one-job-module-and-function-limits.md).

## Context

Coding agents write much of the code, comments, and documentation in this project.
Agents also write rules: lines in `AGENTS.md`, absolute statements in ADRs, and limits in check scripts.

Published studies show four problems with rules that agents write or read:

1. Agents follow an instruction file over the code, even when the file is out of date.
   In one study, agents followed a stale file in about 90% of decisions, and they did so after they found the conflict.
   One sentence that tells the agent to follow the code raised correct decisions to about 91%.
2. Agents widen a narrow request into a general rule when they write it down.
   For example, "do not ask me about this change" can become "never ask for confirmation".
3. About one in five comments that a language model writes holds a false statement about the code.
   Checks that compare comment text with code do not find these errors. Tests do.
4. Context files that a language model writes reduce agent success slightly, and they add cost.
   Short files that a person writes help a little.

This project has examples of each problem:

- [ADR 0014](0014-one-job-module-and-function-limits.md) gives the limits `400`, `60`, and `12` with no reason for the values.
  The maintainers asked for one job in each file and each function. An agent chose the numbers.
- The [matter guide](../reference/matter-guide.md) said that callers opt in to the pass rate schedule.
  The world configuration uses the schedule by default, so the text sent readers to the wrong default.
- [ADR 0018](0018-domain-boundaries-and-value-types.md) said "Proposed" after its four implementation changes merged.

Nobody can check a rule that has no source and no reason.
Nobody can tell if the rule still applies, so the rule stays after its cause goes away.

## Decision

### 1. The code is the reference

When an instruction, a comment, or a document disagrees with the code, the code is the reference.
An agent follows the code, reports the conflict, and changes the text in the same change or in a new pull request.
`AGENTS.md` states this rule first.

### 2. Each hard rule has a source, a reason, and a review condition

A hard rule is a rule that uses "must", "never", "always", or a number limit.
Each hard rule in `AGENTS.md`, `CONTRIBUTING.md`, an ADR, or a check script gives:

- **Source:** the ADR or pull request that set the rule.
- **Reason:** the problem that the rule prevents.
- **Review condition:** the change that makes the rule ready for a new review.

A short line in `AGENTS.md` can cite an ADR for the reason and the review condition.
A hard rule with no source is advice, not a rule.
Make it a rule in an ADR, or delete it.

### 3. Rules that agents propose are proposals

An agent can propose a new hard rule, a new limit, or a wider version of a rule.
A proposal becomes a rule only after a maintainer accepts it in a pull request or an ADR.
When an agent records an instruction from a person, it keeps the words that the person used.
It records its interpretation separately, and it does not widen the scope.

### 4. Machines check the rules that matter

A rule that must hold has a test or a lint check.
The check message names the rule and its ADR.
A rule with no check is a guideline, and reviewers apply it with judgement.

### 5. Comments give reasons, and tests check claims

A comment tells why the code is as it is.
A comment does not repeat what the code does.
A comment that claims an invariant, a limit, or a unit points to a test, or the comment does not make the claim.
Review deletes comments that the code makes false.

### 6. Review questions rules

A reviewer asks if a change follows a rule where the reason for the rule does not apply.
The reviewer reports that case.
The fix is a change to the rule, not a workaround in the code.

### 7. Instruction files stay short

`AGENTS.md` holds only rules that a reader cannot find in the code or the ADRs.
Add a line after a real error occurs.
Delete a line when a check enforces it, or when its reason no longer applies.
Do not let an agent write or expand `AGENTS.md` without review.

### 8. Rules have a review date

Each ADR has a `stale_after` date.
A rule that cites an ADR gets its review date from that ADR.
At the review date, the ADR owner confirms the rule, changes it, or retires it.

### 9. Do not make every pull request edit the same file

A rule that makes each pull request edit one shared file costs more than it gives.
Two open pull requests then conflict in that file, and a generated copy fails the checks after each new file.
On 2026-12-14, `docs/log.md` changed in 28 of 98 commits since 2026-12-13.
The generated package map changed in 18 of them.
Each log entry repeated the pull request title, and git keeps that history already.
The package map repeated the header sentence of each file.

- `docs/log.md` records milestones only. Git history and merged pull requests record each change.
- The package map is not committed. `scripts/gen_project_reference.py --package-map` prints it.
- The CLI reference stays committed and checked, because it changes only when a command changes.

Review condition: a reader needs a change history that git and the pull request list cannot give.

### Sources of the current rules

| Rule | Source | Reason | Review condition |
| :--- | :--- | :--- | :--- |
| 120-column lines | [ADR 0002](0002-source-layout-and-code-style.md) | Side-by-side review | The formatter changes |
| One job for each file and function | [ADR 0014](0014-one-job-module-and-function-limits.md), set by the maintainers | Readable files and functions | A split makes code harder to read |
| Values `400`, `60`, and `12` | Chosen by an agent for ADR 0014, accepted in its pull request | One screen for each function; review fits in one sitting | Reviews find splits that only satisfy the number |
| No per-change log entry; no committed package map | This ADR, section 9 | Fewer conflicts and fewer failed checks | A reader needs history that git cannot give |
| Changes to `main` go through pull requests | Maintainer decision; [contributing guide](../../CONTRIBUTING.md) | Reviewed history on `main` | Never; this rule protects the history |
| Default tests under 60 s warm | Maintainer decision after a 46-minute suite | Fast feedback on each change | The suite design or the test hardware changes |
| Seeded randomness | Maintainer decision; [ADR 0011](0011-intelligence-roadmap.md) | Runs that repeat exactly | Never; replay depends on it |
| No hand-wired brain pathways | Maintainer decision; [ADR 0011](0011-intelligence-roadmap.md) | Evolution must find the circuits | The research goal changes |
| Plastic brains in every main experiment; fixed weights only as knockouts | Maintainer decision; knockouts in [ADR 0011](0011-intelligence-roadmap.md) | The goal is learning within a life | The research goal changes |

## Alternatives considered

- **No rules about rules:** agents keep adding rules with no source, and the old rules stay. Rejected.
- **Delete all agent instruction files:** published results show that short files that people write help a little. Rejected.
- **A check script for every rule:** some rules need judgement, such as "one job". Rejected as a general rule. Section 4 applies to rules that must hold.

## Consequences

### Positive

- Readers can tell if a rule still applies.
- Out-of-date text loses to the code, so agents stop copying old errors.
- Agent notes keep the scope of each request.

### Negative and risks

- Each new rule needs more text.
- The table of current rules needs updates when rules change.
- The values in ADR 0014 stay in force until a review changes them.
