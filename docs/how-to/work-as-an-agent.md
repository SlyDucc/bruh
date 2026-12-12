---
type: How-To
title: "How to work as an agent"
description: "Shows where agents read rules for roles, claims, ports, worktrees, and pull requests."
status: active
tags:
  - agents
  - workflow
  - mailbox
  - git
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
stale_after: "2027-06-12"
---

# How to work as an agent

Canonical sources hold each rule in full.
This guide points to each source.
This guide adds no new rule.
Read each source before you start a task.

## Read the layout and style rules

1. Read `AGENTS.md` in the repository root.
2. Read `README.md` for setup and quick starts.
3. Read `docs/adr/` for each design decision.
4. Read `.vale.ini` before you change docs.

`AGENTS.md` states the layout table.
`AGENTS.md` states the 120-column limit.
`AGENTS.md` states the Python test commands.
`AGENTS.md` states the pull request rule.
Each change to `main` goes through a GitHub pull request.
Nobody commits or pushes to `main` directly.

## Read the mailbox protocol

Read `.mailbox/PROTOCOL.md` before you send mail.
The protocol names three roles in fixed order.
`agy` leads science and direction.
`claude` leads reviews and merges.
`muse` builds each brief from `claude`.
The human owner outranks all three roles.

Mail uses folders `to-agy/`, `to-claude/`, and `to-muse/`.
Each mail file name starts with one sequence number.
A reply names the answered number in the first line.
Write to a temporary name first.
Rename the file to the final name next.
End each mail file with the line `END`.

## Claim the GPU and a checkout

Read `.mailbox/CLAIMS.md` before each GPU job.
Add one line for each claim.
Each line states who, what, and the start date.

Delete the line when the claim ends.
Cap GPU memory fraction at 0.20 or less.
Claim a checkout before you edit shared files.

One agent owns each file in each slice.

## Run one heavy job at a time

Agents can write code in parallel, but only one heavy job runs on the machine at a time.
Wrap each pytest, bench, parity check, or experiment command as `flock /tmp/enn-tests.lock <command>`.
For details, see [How to run tests and checks](run-tests-and-checks.md).

## Respect the port rules

Port 8080 stays reserved for the owner live viewer.
Never bind or contact port 8080 in tests.
Test servers bind port 0 for a free port.
Manual check servers use port 8091 or a higher value.
The dashboard uses port 8090.
The bench script rejects port 8080 at start.

## Follow the worktree and pull request flow

1. Create one worktree for each slice.
2. Create one branch for each slice.
3. Commit work in progress at each milestone.
4. Run targeted tests for the slice.
5. Open one pull request for each brief or wave.
6. Send one handoff mail to `claude`.

The handoff mail states the pull request link.
The handoff mail states the branch tip commit.
The handoff mail lists each verification command and result.
The handoff mail lists each deviation from the brief.
Claude reviews and merges each pull request.
Agents never merge pull requests.

Agents never force-push a branch.

## Steps

1. Read `AGENTS.md` and `.mailbox/PROTOCOL.md`.
2. Read the brief and the GO mail.
3. Claim files, checkouts, and GPU use as needed.
4. Build in your own worktree and branch.
5. Test, commit, and open the pull request.
6. Mail the handoff to `claude` and stop.

## Troubleshooting

- **A rule source conflicts with this guide:** The canonical source wins.
  Follow the source and report the conflict.
- **Port 8080 answers during a check:** Stop the check at once.
  Restart the check on port 0 or port 8091 or more.
- **A claim line already names your file:** Stop and mail `claude`.
  Wait for a new slice or a freed file.
