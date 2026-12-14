---
type: ADR
title: "0010: a curriculum of arenas that need more and more communication"
description: "Specifies a ladder of benchmark arenas where each level needs messages with more content, and the controls that prove each level needs communication."
status: superseded
tags:
  - architecture
  - signaling
  - benchmark
generated:
  by: human+agent
  at: "2026-12-09T00:00:00Z"
stale_after: "2027-06-09"
---

# ADR 0010: a curriculum of arenas that need more and more communication

- **Status:** Superseded by [ADR 0011](0011-intelligence-roadmap.md)
- **Date:** 2026-12-09
- **Changes:** Continues the signaling work of [ADR 0005](0005-cooperative-ecosystem-design.md).

## Context

`recruit-v1` is the first arena where messages carry information that the receivers use (`es-grow-recruit-v1-dense-s0`, generation 500, top 8 genomes, 32 seeds):

- Peers ate `119.6` with live messages, `93.1` with zeroed messages, and `88.3` with shuffled messages.
- `I(msg; food_dir)` was `0.162` bits, against `0.0004` bits for the shuffled baseline.

The result did not repeat (top 8 genomes, 32 held-out seeds):

| Run | Group food | Peer food | Peer drop, zeroed | Peer drop, shuffled | `I(msg; food_dir)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `recruit-v1`, seed 0 | 769 | 119.6 | 26.5 | 31.4 | 0.16 bits |
| `recruit-v1`, seed 1 | 379 | 9.1 | 1.5 | 2.8 | 0.22 bits |
| `recruit-v1-near`, seed 0 | 510 | 1.2 | −24.1 | −4.5 | 0.49 bits |
| `recruit-v1-ctrl`, 1 agent | 755 | none | none | none | none |

- In seed 1 and in `recruit-v1-near`, the scout eats almost all the food, and the peers starve.
- The messages carry food information in all 3 runs, but only seed 0 evolved receivers that use it. In `recruit-v1-near`, the peers eat more food when the messages are at 0.
- 1 agent alone gets about the same food as the best group of 4.

Thus `recruit-v1` does not reward communication enough. The reference test in this ADR must come before more runs.

In `recruit-v1`, a receiver also senses the direction of each active call (`HEAR_RANGE` in `world/setup.py`).
So a call can mean only "food is here, now". The position of the caller gives the direction, and the message gives the time.
This is about 1 bit of content.

Harder arenas must put the information in a different place from the caller, and must make the information worth more.
The work in ADR 0005 and the literature give 3 conditions for each level:

1. **Valuable:** the group gets much more food or survival with the information.
2. **Not available in a different way:** a receiver cannot see, smell, or copy the information.
3. **Changes in each episode:** a fixed behavior cannot replace the information.

Rules for all levels:

- No hand-wired brain pathways. Levels change only the world, the rules, and the inputs.
- All random values come from the arena seed.
- A level is a benchmark in `bench/arena.py`, or a map benchmark ([ADR 0008](0008-dashboard-visual-design-and-interaction.md)).

## Decision

### Proof that a level needs communication

Before any evolution search on a level, test the level with 2 scripted reference policies:

- `forager-mute`: the hand-written forager, with no messages.
- `forager-oracle`: the same forager, but each agent gets the information that a perfect message would give.

A level is ready only when `forager-oracle` gets at least 1.5 times the group food of `forager-mute` on 32 seeds.
This proves that the world rewards the information before the project uses GPU time on evolution.

After each evolution search, compare with these controls:

| Control | What it is | What it shows |
| :--- | :--- | :--- |
| `-ctrl` | 1 agent, with the same number of agent lives | the gain from a group |
| `-mute` | the same group, with all received messages at 0 during evolution | the gain from messages, with the same inputs |
| `msg_zero` | received messages at 0, on the evolved genomes | use of messages |
| `msg_shuffled` | received messages from a different seed | use of the content, not only of a call |

For each level, the main measure is the `msg_shuffled` drop of the receivers, and the mutual information between messages and the target variable of the level.
A level passes when the `msg_shuffled` drop is more than 15% of receiver food on 2 search seeds, and `-mute` scores less than the full run.

### The levels

Each level adds 1 need. The table gives the content that a message must carry.

| Level | Arena | New need | Content of a message | New code |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `recruit-v1` (exists) | Call others to food | "food here, now" (about 1 bit; the caller position gives the place) | None |
| 2 | `relay-v1` | Pass a call on | "food is in the direction of my call" from agents that heard a call | None (config only) |
| 3 | `lookout-v1` | Tell a place that is far from the caller | direction to food (2 numbers) | Lookout cells |
| 4 | `vocab-v1` | 2 meanings | food call or predator alarm | Reward for a predator escape |
| 5 | `taste-v1` | Tell a lesson | which of 2 food types is poison in this episode | None (config only) |
| 6 | `hunt-v1` | Act at the same time | "come" and then "attack now" | Large prey that needs 3 agents |
| 7 | `where-what-v1` | Combine 2 facts | direction and type of the good patch | Lookout with 2 patches |
| 8 | Mixed groups on levels 3 to 7 | Stay honest without kin | as before, but under conflict | None (`--group-mode mixed`) |

#### Level 2: `relay-v1`

- 8 agents on a 64 × 64 map. `HEAR_RANGE = 10`, so a call reaches only near agents.
- 1 rich patch that moves every 100 steps on average. It makes more food than 8 agents can eat.
- Most agents are more than 10 cells from the first agent that finds the patch. They can get the information only if a near agent calls again.
- Target variable: patch direction, for agents more than `HEAR_RANGE` from the finder.

#### Level 3: `lookout-v1`

- A few **lookout cells** on the map (a terrain feature that all agents see).
- An agent on a lookout cell gets 2 new inputs: the unit direction from itself to the current patch. Other agents get `(0, 0)`.
- The patch is more than `VISION_RANGE` from all lookout cells, so an agent at the patch does not need a lookout.
- Agents start near the lookout cells, as in a nest. The patch is 10 to 16 cells away.
- The caller is at the lookout, not at the food, so the position of the caller does not give the place. The message must carry the direction.
- Any agent can stand on a lookout cell, so a lookout role can evolve with no fixed scout.
- This follows displaced communication in Bernard and others (2023).

#### Level 4: `vocab-v1`

- Food patches as in `recruit-v1`, and 1 predator that kills a slow agent.
- An agent that moves away from the predator at once survives.
- A food call means "come here", and an alarm means "move away from here". Both come from the position of the caller, so only the content tells the 2 apart.
- Target variables: patch direction and predator direction. Measure the mutual information for each one, and the drop when a test swaps the 2 meanings.

#### Level 5: `taste-v1`

- 2 food types with a random polarity in each episode (`FOOD_CUES`, `FOOD_CUE_RANDOM`, `FOOD_POISON_RATIO`). The polarity is not an input for any agent.
- An agent finds the polarity only when it eats. Poison costs energy.
- The first agent that eats poison can tell the others which type to avoid. This is social learning with a signal.
- Target variable: the polarity of the episode.

#### Level 6: `hunt-v1`

- A large prey bot moves away from agents. It has much health and heals quickly, so 1 or 2 agents cannot kill it.
- When 3 agents hit it in the same 5 steps, it dies and leaves much food.
- The agents must call others to the prey and then hit at the same time.
- This fixes the problem of `pred-v1`, where 1 agent could kill a predator alone.

#### Level 7: `where-what-v1`

- 2 patches. 1 is good and 1 is poison, at random in each episode. A lookout shows the direction and the type of each patch.
- Use only 2 message channels, so a message must combine direction and type.
- Test for composition: hold out some pairs of direction and type from the training seeds. A compositional code works on the held-out pairs.

#### Level 8: mixed groups

- Run levels 3 to 7 with `--group-mode mixed` (ADR 0005 Stage B), where group members are not kin.
- Measure if honest signals stay, or if agents hide or fake information (Mitri and others, 2009).

### Help for a level that does not evolve

If a level does not pass after 2 search seeds, try these, in this order. Each one changes only the world or the inputs.

1. **Audible actions:** eating, hitting, and moving make a sound on message channel 0 at the position of the agent. This is a cue that carries information before any signal evolves. The sender can then make the sound stronger (Floreano and others, 2007; Bernard and others, 2023).
2. **Own echo:** an agent hears its own call. Then the message channel is also a memory, and gets content before any agent listens (Mirolli and Parisi).
3. **`MESSAGE_COST = 0` at the start,** then more cost over the generations.
4. **Start from the genomes of the level before.** Use `--genomes` from a run that passed the level before.

### Order of work

1. The `-mute` control (`MUTE_MESSAGES` config flag) and the 2 reference policies.
2. `relay-v1` (config only), and its reference test.
3. `lookout-v1`: lookout cells and inputs, its reference test, and its runs.
4. `taste-v1` (config only).
5. `vocab-v1`, `hunt-v1`, and `where-what-v1`.
6. Mixed groups.

Each level gets 2 search seeds, the `-ctrl` and `-mute` controls, and a record in this ADR.

## Alternatives considered

- **More rounds of `scout-pred` and `signal-cue`.** These arenas did not give content-bearing signals in ADR 0005, because the information was not worth enough. Rejected as the main path.
- **A fixed scout that cannot eat.** ADR 0005 rejected fixed castes. A lookout cell gives the same information to any agent that goes there.
- **Hand-wired message pathways, or a dense communication head.** This breaks the rule that evolution finds the circuits. Rejected.
- **Training with gradients on a communication loss (Eccles and others, 2019).** This changes the method of the project. Rejected.

## Consequences

### Positive

- Each level has a measure of the content that a message must carry, and a test that the world needs it.
- The reference test stops GPU time on levels that do not reward communication.
- The levels use the same tools: `ablate_social.py`, the benchmark registry, and the arena replay of ADR 0008.

### Negative and risks

- Levels 3, 4, 6, and 7 need new world code. Each new rule must keep the fast arena step equal to `World.step`.
- Larger groups (8 agents in `relay-v1`) make each generation slower.
- A level can pass for a reason that is not communication, for example agents that follow each other. The `-mute` control and the shuffled-message test are necessary for each level.
- The `msg_shuffled` test in `recruit-v1` cannot yet tell a timing signal from a content signal. Level 3 is the first clear test of content.
