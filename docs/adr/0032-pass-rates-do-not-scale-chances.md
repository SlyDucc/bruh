---
type: ADR
title: "0032: slower passes do not scale their rates"
description: "Records that each run of a physics pass makes the change for one tick, so a pass that skips ticks acts slower than a pass that runs on every tick."
status: accepted
tags:
  - environment
  - matter
  - physics
generated:
  by: human+agent
  at: "2026-12-23T02:15:00Z"
stale_after: "2027-06-23"
sources:
  - id: design-issue
    title: "Design issue 375: ADR 0032: slower passes do not scale their rates"
    resource: https://github.com/SlyDucc/bruh/issues/375
---

# ADR 0032: Slower passes do not scale their rates

- **Status:** Accepted
- **Implementation:** Complete. The code already works this way. `tests/python/matter/world/test_tick_schedule.py` checks the schedule and the rates.
- **Date:** 2026-12-23
- **Changes:** Replaces section 4, point 4 of [ADR 0012](0012-material-world.md).
- **Discussion:** [Issue 375](https://github.com/SlyDucc/bruh/issues/375)

## Context

A pass is a function that updates the full grid.
`DEFAULT_PASS_RATES` in `matter/step.py` gives each pass a rate. A pass with rate 8 runs on every eighth tick.

[ADR 0012](0012-material-world.md) says that `life` and `support` run on every eighth tick, and that their chances scale up to match.
The code is different in two ways:

- `support` runs on every tick, so that a solid without support falls with no delay.
- No pass scales its chances. The compiler changes each catalog rate per second into a chance for one tick of 0.05 seconds. A slower pass uses that chance unchanged.

All worlds and trained agents use the rates in the code.

## Decision

Keep the physics as it is.

1. **Each run of a pass makes the change for one tick.** This is true for all pass rates.
   It applies to chances, heat, charge, odor, sound, moisture, and the burn and age counters.
2. **A pass with rate `r` acts at `1 / r` of the speed that it has when it runs on every tick.** `burn_ticks` and `max_age` count runs of the pass, so they last `r` times as many ticks.
3. **The default schedule has these effects.** The table is for 4 or more physics ticks in each agent step.

   | Passes | Rate | Speed compared with a run on every tick |
   | :--- | ---: | :--- |
   | `move`, `support` | 1 | Equal |
   | `react`, `heat`, `fire`, `charge`, `fields` | 2 | One half |
   | `life`, `moisture` | 8 | One eighth |

4. **Shorter steps have smaller rates.** `pass_rates_for_ticks` decreases the rates when an agent step has fewer than 4 physics ticks.
   At 1 tick for each step, `life` and `moisture` have rate 2 and all other passes have rate 1.
5. **Tune the catalog for the schedule.** The rule depends on the property:

   | Property | To get a value in real seconds |
   | :--- | :--- |
   | `flammability`, `emit` rates, `burn_heat`, `evap_rate` | Multiply the catalog value by the rate of the pass. |
   | `burn_ticks`, `max_age` | Divide the number of ticks by the rate of the pass. |
   | Reaction rates | No single factor is correct. Rule 6 gives the reason. |

6. **Contact reactions are slower again.** `react` pairs cells along one axis in each run, inside blocks that move.
   It tries two cells that touch on only 1 or 2 of each 8 runs. The number depends on the axis and the position of the cells.
   For one contact, a low rate acts at about one eighth to one quarter of the catalog rate when `react` has rate 1.
   At rate 2, it acts at about one sixteenth to one eighth.

## Alternatives considered

- **Scale the chances in the code:** Catalog rates then agree with real seconds, except for contact reactions. But at 4 ticks for each step, reactions and fire act about 2 times faster, and growth about 8 times faster. Each world needs a new balance, and the scores of saved agents change.
- **Keep the text of ADR 0012:** This has no cost, but a person who tunes the catalog from that text gets the wrong speed.

## Consequences

### Positive

- The record agrees with the code. Results stay the same for the same seed.

### Negative and risks

- A catalog rate per second is correct only for a pass with rate 1, and never for a contact reaction.
- A change to the pass rates also changes the speed of the physics. Measure the world balance again after such a change.
- The number of physics ticks in each agent step changes the pass rates, so it also changes how fast the passes act.
