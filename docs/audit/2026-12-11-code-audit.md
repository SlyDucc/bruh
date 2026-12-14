---
type: Reference
title: "Code audit, 2026-12-11"
description: "Read-only audit of the source code covering matter physics, brains, scenarios, and viewer slices."
status: deprecated
tags:
  - audit
  - code-quality
stale_after: "2026-12-14"
---

# Code audit, 2026-12-11

> **Historical record.** This page describes the code on its date. Much of it no longer applies.
> The code is the reference. Do not act on the findings or next steps here without checking the code first.

This document is a read-only audit. No source changes accompany this document.
The audit covered matter physics, brains, scenarios,
and experiments. It covered the web viewer, tests, cross-cutting rules,
and ADR claims.

Probes ran
on CPU under `timeout 120` with `JAX_PLATFORMS=cpu`. Each finding carries a
severity (`bug`, `risk`, or `cleanup`), `file:line`, concrete evidence, and a
fix size (`S`, `M`, or `L`). Auditors read UNVERIFIED items. Auditors did not execute these items.

`main` at `5af64a1` forms the base. The base includes merged limited-vision PR #60.
Branch: `audit/2026-12-11`. Auditors checked the step-up branch (#61) only where the audit scope touched it (senses, scripted agents, stage scripts).

## Top 10 findings

1. **bug** Support is not exact for span <= 3. Alternating up/side staircases and
   downward chain steps break valid cells. `matter/passes/support.py:73`
   (slices 4, 16).
2. **bug** Default pass rates starve odd x-boundaries in react forever. React runs
   every 2nd tick. Phase `tick % 8` always stays even. Odd x-offset phases never occur.
   `matter/step.py:62,87`, `matter/passes/react.py:176` (slice 3).
3. **bug** Limited-vision LOS leaks through cell corners and past a straight-ahead
   blocker. The single-cell chain deviates from ADR 0012 section 6.
   `matter/senses.py:41-53,196` (slice 7).
4. **bug** Placed cells keep stale charge. Emptied cells keep charge. Push duplicates charge. `matter/actions.py:262` (slice 6).
5. **bug** Eat, dig, pickup, and push do not check target-cell occupancy, unlike
   place. `matter/actions.py:222,232,242,244` (slice 6).
6. **bug** Synapse-list truncation silently drops most of a genome, output rows
   first. The executed brain differs from the counted genome.
   `brains/growing.py:995` (slice 8).
7. **bug** Two-way reactions get two draws in the listed direction and one in
   reverse. Doubling makes one rate asymmetric.
   `matter/passes/react.py:192` (slice 3).
8. **bug** Stage scripts save the best checkpoint but judge the final generation
   (stages 2-4). Stage 1 overwrites best with final. Proven in committed run
   dirs. `experiments/matter_evolve_stage2.py:318` and siblings (slice 12).
9. **risk** `learning_off` freezes weights but leaves hormone gain/bias and noise
   acting. The knockout is not a complete within-life adaptation knockout.
   `brains/growing.py:329,1176` (slices 8, 15).
10. **risk** Toroidal wrap pairs in `to_corners` teleport boundary cells in move
    and react; only the bedrock shell invariant masks it today.
    `matter/cells.py:99` (slices 2, 3).

Runner-up bug: the slow wire test still pins the pre-support 7-pass tuple. The
test fails under `--runslow`. A senses occlusion assert stays vacuous (`or True`).
Slices 5, 14, 16.

## Slice 1: cells, chemistry, catalog

- **bug, S** `burn_ticks`/`max_age` overflow packed uint8 unchecked.
  `matter/schema.py:98,125`; int32 at `matter/chemistry.py:326,331`; uint8 at
  `matter/cells.py:160`. Probe: `burn_ticks=300` ignites to burn 44 and never
  burns out at 256; `max_age=300` never transforms. Shipped catalog safe
  (max 200/85). Fix: validate 0..255 in schema.
- **bug, M** Code accepts negative/NaN/Inf numeric fields for most fields.
  Code checks only density, heat_capacity, transparency, and emit/reaction rates.
  `matter/schema.py:180,188`. Probe: `mass=-5`, `span=-1` (brick breaks to clay
  in support), `viscosity=-1`, NaN density all compile. Fix: per-field range
  and finiteness table in `_parse_material`.
- **risk, S** `compile_catalog` misses NaN and zero tick. `chemistry.py:171`.
  Probe: `cell_size_m=nan`, `tick_s=0` accepted; zero tick zeroes every
  rate-derived chance. Fix: `math.isfinite` plus `tick_s > 0`.
- **risk, S** `Config` validates sizes only via `assert`. `cells.py:41`.
  Probe: `cell_size_m=0`, `tick_s=-1` accepted; under `python -O` an odd size
  silently truncates the odor shape. Fix: `ValueError` with positive/finite checks.
- **risk, S** `initial_cells` assumes `bedrock` exists; schema guarantees only
  `air` first. `cells.py:139`, `schema.py:229`. Probe: air+water catalog
  compiles, then a bare `ValueError` from `tuple.index`. Fix: validate in
  `compile_catalog` or raise a named error.
- **risk, M** Catalog `mass` assumes the default 0.25 m cell and is never
  rescaled. `chemistry.py:311`. Probe: `mass/(density*0.25^3)` is 0.996-1.003 for all non-gases.
  At 0.5 m cells, wood would exceed push strength. Wood stays pushable. Gas masses break the pattern. Fix: derive mass from density and
  volume, or document the fixed-cell assumption.
- **risk, M** Omitted `hardness` defaults to 0.0 for 14 materials including
  fire and gases, making them diggable and eatable today. Intent UNVERIFIED.
  `schema.py:113`. Fix: explicit hardness per material, or gate in actions.
- **risk, S** Dead `span`: bedrock `span=100` and rock `span=2` have
  `break_into=-1`, so span never takes effect; 100 also exceeds the documented
  exact range (<= 3). `catalog/air.toml:23`, `catalog/land.toml:11`. Fix: drop
  span or add `break_into`.
- **cleanup, S** Many materials rely on silent defaults. Catalogs omit
  heat_capacity for 8 materials. Catalogs omit transparency for 7 materials.
  Catalogs omit viscosity for all non-liquids. Compiled spread chance equals
  0.6321 for 21/24 materials, solids included. `schema.py:118`,
  `chemistry.py:339`. Fix: use explicit TOML values. Liquids need viscosity
  values.
- **cleanup, S** Conflicting rate aliases silently resolved by priority.
  `schema_reactions.py:76,109`. Probe: `rate_per_s=0.0` plus `rate=10.0`
  compiles to chance 0.0. Fix: reject multiple rate keys.
- **cleanup, S** Empty ranges accepted (`temp_min > temp_max` compiles, never
  fires). `schema.py:188`. Fix: validate ordering when a catalog sets both bounds.
- **cleanup, S** Schema reaction-count check ignores mirror fills; error
  attribution lands at compile instead. `schema.py:257` vs `chemistry.py:188`.
  Fix: count mirrors in schema. Related UNVERIFIED: `mirror_ok` recomputed by
  value-equality across slots (`chemistry.py:231`) could cross-mark identical
  distinct reactions; no current-catalog instance.
- **cleanup, S** Dead fields exist. Code parses non-`empty` tags. Code drops
  tags then. `charged_req`/`burning_req` compile to -1 everywhere.
  `chargedmetal` forms a dead end with no back-transition. `chemistry.py:338`, `catalog/life.toml:131`.
  Fix: compile or drop tags; decide the chargedmetal back-transition.
- **cleanup, S** Docstring arithmetic wrong: water heat share is about 0.056,
  not 0.046. `chemistry.py:25`.
- Checked correct: Unknown keys raise. Code does not ignore unknown keys
  silently. N=256 fits uint8 exactly. Code rejects 257. Density ordering
  matches catalog comments. Brick dig/push thresholds behave as coded.
  `Config` and `compile_catalog` defaults agree.

## Slice 2: move pass

- **bug (latent), M** Toroidal wrap-around teleports boundary cells.
  `matter/cells.py:99`, `matter/passes/move.py:103`. Probe on shell-less 8^3:
  sand at `(3,0,3)` ends at `(3,7,3)`; steam/water swap across the wrap; water
  wraps sideways. Only the bedrock shell invariant masks every wrap pair today.
  Fix: mask wrap pairs per axis, or assert/document the shell precondition.
- **risk, M** Move pass grants systematic X-before-Z axis priority. Mirroring
  flips direction within an axis. Mirroring does not flip axis order. The
  pattern contradicts the no-direction-bias claim.
  `move.py:42,129,56`. Probe: water outflow over 60 keys went 35 X, 25 stayed,
  0 Z. Fix: per-block seeded edge/target ordering.
- **risk, S** Dense powder over lighter powder can never sink or slide off a
  pile edge (vertical exclusion plus `supported` formula). `move.py:107,125`.
  Probe: sand over soil stays inverted for 40 ticks while soil over sand slides.
  Fix needs a spec decision against ADR 0012:151.
- **risk, S** NaN temperature poisons gas density comparisons via `jnp.maximum`.
  `move.py:51`. Probe: NaN-temp steam under water did not rise. NaN reachability
  UNVERIFIED. Fix: `nan_to_num` the temp in `_eff_density`.
- **cleanup, S** Odd grid sizes fail with an obscure broadcast error.
  `move.py:199`, `cells.py:43`. Fix: assert even shapes in `move_pass`.
- **cleanup, S** Minor dead/fragile code exists. Code has a redundant SOLID
  check (`move.py:131`). Code hardcodes 3 axes (`move.py:177`). Code assumes a
  single trailing channel (`cells.py:117`, UNVERIFIED, no caller). Packed
  stack promotes dtype silently (`move.py:216`, UNVERIFIED impact).
- Checked correct: Corner round-trip stays exact for phases 0-8, -1, 15.
  A token probe shows exact conservation of material and payloads after 1
  and 8 ticks. Jit equals eager. Determinism holds. Move never reads `span`.

## Slice 3: react, heat, fire passes

- **bug, M** Two-way reactions get two draws in the listed direction, one in
  reverse. `matter/passes/react.py:192` gates on `mirror_ok`, which the compiler
  already filled (`chemistry.py:223,242`). Probe (2000 seeds, fire+oil):
  listed 0.1945 vs reversed 0.0955 at p=0.0952. Affects fire+oil and ash+water.
- **bug (latent), M** React wraps around grid edges via `to_corners` rolls.
  `react.py:176`, `cells.py:99`. Probe: fire@x7 plus water@x0 both became steam in 42/200 seeds at
  phase 3. At phase 0, the count equals 0/200 seeds. The bedrock shell masks it today.
- **bug, M** Default pass rates starve odd x-boundaries in react forever.
  `step.py:62,87`. React runs every 2nd tick; `phase = tick % 8` always stays
  even. The x-offset bit always stays 0. Probe: odd pair (1,2) bricked 0/20 at rate 2 vs 11/20 without rates.
  Even pair (2,3) bricked 16/20.
- **risk, M** Rate-2 passes run at half physics time with per-tick calibration
  and no x-rate compensation. `step.py:94`, `chemistry.py:215`, `heat.py:88`,
  `fire.py:77`. Probe: fire at rate 2 still burns at tick 20. Rate 1 shows smoke
  instead. Neighbor heat equals 39.75 vs 43.0 degrees.
- **risk, L** bfloat16 storage creates heat energy. High-capacity cells can stay
  stuck forever. `heat.py:104,116` vs the conservation claim at
  `heat.py:22`. Probe: one tick created +0.19% interior energy; water at
  exactly 100.0 in air never boiled in 200 ticks.
- **risk, M** Phase changes destroy/create `cap*T` energy (no latent heat).
  `heat.py:113`. Probe: water at 150 degrees to steam dropped total energy
  642,264,000 to 13,212,000. Consistent temp-at-position convention elsewhere,
  but undocumented as an energy sink/source.
- **risk, S/M** Fire neighbor heating is capacity-blind and uncapped for
  non-burning targets. `fire.py:77,81`. Probe: rock with 6 burning neighbors
  gained +120 degrees per tick to 1224 degrees in 10 ticks.
- **risk, S** Auto-ignition reads pre-heating temperature, delaying ignition
  one tick. `fire.py:89`. Fix: use `heated_temp`.
- **risk, M** Air heat transport is per-tick, not per-second, due to the 1/8
  stability clamp. `heat.py:102`. Gas diffusion stays tick-count-based until
  `tick_s` drops under about 0.0007.
- **cleanup, S** Catalog validation gaps confined to custom catalogs:
  `burn_ticks=300` truncates to 44; negative `burn_heat` cools neighbors.
  `schema.py:188`, `fire.py:107`. Shipped values are in range.
- **cleanup, S** Dead requirement paths in the shipped catalog
  (`charged_req`/`burning_req` uniformly -1, `react.py:130`); stale
  `DEFAULT_PASS_RATES` test expectation (`test_wire.py:146`, see slice 14).
- Checked correct: Pairing/merge round-trips hold. Products hold.
  Directionality of shipped reactions holds. Heat formula holds. Strict
  thresholds hold. Fire order holds. Burnout products hold.

## Slice 4: life, support, health passes

- **bug, S** Support schedule `V,H,H,V,H,H,V` misses alternating `H,V,H,V,H`
  paths, contradicting the exact-for-span<=3 claim. `support.py:73` vs
  `support.py:10,58`. Probe: wood staircase with total distance 3 = span breaks
  its last cell to ash; brick span-2 analogue holds. Fix: restructure rounds
  to `V,(H,V)x3,H` or iterate to the span bound. (Same finding as slice 16 F1.)
- **bug, M** Life/support health measurement leaves rate scaling uncompensated.
  `DEFAULT_PASS_RATES` sets life=8 and support=8 as default. Emit chance
  stays per-tick. Age advances 1 per call. `step.py:62`, `chemistry.py:268`,
  `life.py:99,160`, `health.py:308`. Probe: plant age equals 16 with rates=None.
  Plant age equals 2 with rates=(8,) after 16 ticks. Seed emit equals
  0.494/s vs 0.062/s vs catalog 0.5/s.
- **risk, M** Sprout net fallback counts any grower increase. Mud emit-up
  creates a plant over mud. The fallback counts `sprouts=1`. No seed exists
  anywhere.
  `health.py:261`. The plant cycle can complete without germination.
- **risk, M** Evap/condense net fallbacks cancel when opposite neighbor events
  occur in one tick (simultaneous events count 0/0). `health.py:236`.
- **risk, S** Age transform preserves `burn`, unlike every other
  material-changing pass. `life.py:102`. Intent UNVERIFIED.
- **risk, S** `condense_vapor` mask includes `vapor`, although vapor is not
  water's `high_into` product. `health.py:85,54`. Intent UNVERIFIED.
- **risk, S** `max_age > 255` can never transform (age caps at 255) and schema
  sets no bound. `life.py:99`, `schema.py:98,189`. Shipped max is 85.
- **cleanup, S** Shell ground set omits the top row, unlike `cells.py:145`.
  `support.py:70`. No functional effect found.
- **cleanup, S** Support docstring on fall ordering conflicts with the ADR
  move-before-support order. `support.py:9`, `step.py:49`.
- Checked correct: Light column product matches (max error 0.0016). Vertical
  scan matches a sequential reference (200 random columns, 0 mismatches).
  Emit priority rules hold. Single-step age chain semantics hold. No separate rot/vapor pass exists: rot is
  the life age chain and vapor is react creation plus heat condensation.

## Slice 5: step and world

- **bug, S** `_is_traced` misses a traced `n_ticks`. Code chooses the traced
  path only when `cells.material` is a tracer. `step.py:103,128,148`. Probe: jit with a
  closed-over cells and traced count raises `ConcretizationTypeError`, against
  the docstring promise at `step.py:18`. No in-tree closed-over caller found.
- **risk, M** `rate_tick` decoupled from `tick` silently corrupts chunked
  rollouts. `step.py:86`, `world.py:215,245`. Probe: sixteen 1-step chunks
  restarting `rate_start_tick=0` gave age_sum 1024 vs 128 unchunked, same final
  tick. The reset-then-restart sub-case remains UNVERIFIED by direct probe. No
  in-tree caller chunks this way today.
- **risk, S** PRNG fold collisions exist. `fold_in(key, tick*16+idx)` collides
  across ticks if passes exceed 16. Int32 overflow repeats keys at tick 2^28.
  `step.py:89`. Default 8 passes are safe; nothing enforces the bound.
- **risk, S** `born` is always False, including the first step after
  init/reset, against the `BrainObs` contract. `world.py:199`, `brains/io.py:23`.
  Moot today because GrowingBrain gates on its own `started` flag.
- **cleanup, S** `food_eaten` reports float epsilon (~1e-6/step) for idle
  agents from `(energy-cost)-energy+cost` rounding. `world.py:212`. Real eats
  are exact (fruit 60.0). This is the epsilon seen in step-up tests.
- **risk, S** Alive-only means report 0.0 on extinction, indistinguishable from
  a live zero-energy world. `world.py:152`.
- **risk, S** An `np.int64` step count silently changes metrics shape from
  stacked histories to last-step only. `world.py:250`. Traced-count shape
  UNVERIFIED.
- **risk, M** Default spawn stays host-concrete and floor-dependent. Jit reset
  without `spawn_pos` raises. A floor row with too few passable cells raises
  `AssertionError` in init and reset. `world.py:54,134`.
- **cleanup, S** Stale test expectations for default passes/rates (see slice 14
  checked bug). `test_wire.py:73,146` vs `step.py:49,62`.
- Checked correct: Schedule firing patterns hold. Normal-path key uniqueness
  holds. Determinism holds. Vmap/scan equivalence holds with no cross-world
  leakage. Reset basics hold.

## Slice 6: bodies and actions

- **bug, S** Placed cells keep stale charge. Emptied cells keep charge.
  Push duplicates charge. Inventory has no charge field. Inventory cannot
  keep charge by design. `actions.py:262,260,265`, `bodies.py:74`. Probe:
  placing metal on a charge=5 air cell yields chargedmetal next tick.
  Pickup leaves charge trapped in air. Push duplicates charge at source and
  destination.
- **bug, S** Eat/dig/pickup/push do not check target-cell occupancy. Place
  checks occupancy. `actions.py:222,232,242,244`. Probe: A digs, eats, and
  pushes the cell B stands in. The cell changes or teleports. B stays put.
  Pickup of a custom carryable under a body remains UNVERIFIED. Water is not
  carryable in the shipped catalog.
- **bug, M** Burial resolution can double-nudge two bodies into one cell.
  Code computes `can_nudge` for all bodies from one snapshot. `bodies.py:131`.
  Probe: two bodies in one buried cell both move to the higher cell. Crush
  equals 0. Bodies reach this state only from pre-overlapping states.
- **bug, S** `inventory_size=0` crashes every action step: `argmax` on an empty
  row. `actions.py:185,220`. Probe raises `ValueError`. The same crash in
  senses encoding remains UNVERIFIED.
- **risk, S** Eat deletes any soft cell (hardness <= 15) for free and
  dominates dig. Eating fire/water/soil costs life cost only. `actions.py:222,297`.
  Intent UNVERIFIED against ADR 0012 (eat has no food label by design).
- **risk, S** A non-empty target cell shadows eating carried food. Aiming at
  soil/water eats the zero-gain cell. The agent keeps carried fruit. Aiming
  at rock eats nothing. `actions.py:223`. Tests pin the rock case.
- **risk, S** Push moves liquids and gases with no state check, including from
  occupied cells. `actions.py:244`. Intent UNVERIFIED.
- **risk, M** Diagonal aim cuts corners through walls. Yaw in [0.25, 0.33]
  with pitch yields diagonal aims. Aims dig/push/place around wall corners.
  `actions.py:177`. Probe: diagonal dig deletes sand over a rock wall.
  Push moves sand past the corner cell. Developers may intend a
  26-neighborhood aim.
- **risk, M** Jump swallows horizontal intent. `jump_up` outranks horizontal
  whenever the cell higher than the origin cell is free. Agents cannot jump
  gaps. Jump+forward oscillates in place. `actions.py:138`. Agents correctly
  cannot climb a two-high wall.
- **risk, M** Any liquid cell counts as ground. Isolated water pockets
  support walking. Jump in a water column rises one cell per tick
  indefinitely. `actions.py:77`, `bodies.py:116`. Developers may intend
  swimming.
- **risk, S** A body can climb a ledge with another body as stair. The lower
  body counts as ground support. `actions.py:77`. Developers may intend
  cooperative stacking.
- **risk, L** Follow-into-vacated-cell outcomes depend on drawn order. Both
  bodies advance in 3/10 seeds. The follower stays blocked in 7/10 seeds. `actions.py:337`. This
  matches the documented drawn-order contract; a fairness limitation.
- **risk, S** Successful pickup/place/eat costs nothing beyond life cost.
  Failed dig/push costs nothing beyond life cost. Falling also pays full
  move cost per tick. `actions.py:297`.
  Intent status: UNVERIFIED. Tests pin the dig-failure case.
- **risk, S** `apply_actions` alone can return negative health and over-max
  energy (unclamped toxic damage and costs). `actions.py:289,328`. The world
  step clips in the same step. Impact reaches only direct layer-5 callers.
- **risk, M** Move-then-interact in one tick extends reach by one cell.
  Jump+dig-up breaks wood two cells higher than the origin. `actions.py:317`.
  Test-pinned ordering suggests developers design same-tick combos.
- **risk, M** Placing under a falling body creates instant scaffolding and
  grounds it. `actions.py:233`. Likely a building affordance.
- **risk, S** Sparse inventory holes break stack order. Place pops the last
  filled slot. Pickup fills the lowest empty slot. `actions.py:185`.
  Normal contiguous flow is correct.
- **risk, S** Occupancy mask wraps negative scripted positions (pos -1 marks
  the far edge). `bodies.py:97`. Action-maintained positions stay interior.
- **cleanup, S** Popped inventory slots keep stale payloads (only `inv_has`
  clears). `actions.py:283`. Senses mask by `inv_has`, so latent only.
- Checked correct: Push/place destination blocking holds. Non-carryable
  pickup blocking holds. Full-inventory pickup blocking holds. A two-high
  wall stays unclimbable. Same-cell races stay single-winner. Contiguous LIFO
  order holds. Temp/age/burn survive pickup-to-place.

## Slice 7: senses (including limited vision)

- **bug, M** LOS chain leaks through cell corners and misses straight-ahead
  blockers. `senses.py:41-53,196`. The single-cell-per-step chain tests one cell
  per step. Probe: fruit seen past rock pair `(1,1,0)+(1,0,1)` (effect
  +0.00846) while hidden behind `(1,1,1)`; fruit at `(2,1,0)` seen past rock
  straight ahead at `(1,0,0)`. The chain deviates from ADR 0012 section 6.
  Forward-only supercover recount remains UNVERIFIED. Audit probes prove
  forward leaks end to end.
- **risk, M** LOS table is mirror/permutation symmetric (checked, 0 failures).
  The table lacks reversal symmetry. 384/729 targets differ from the reversed
  line.
  Same supercover fix. `senses.py:36-53`.
- **risk, L** Far visible-only mean amplifies sparse visible cells. Occluders
  shrink the denominator. One fruit reads 2.17x stronger with an opaque plane
  behind it. `senses.py:201-204`. ADR 0012 section 6 allows the mean.
  Design biases the mean.
- **risk, S** Code still counts cleared eye-cell presence in the far presence
  denominator. A body higher than the eye reads far presence exactly 0.100
  vs near 1.0. `senses.py:103,201`. Fix: exclude the eye from the denominator.
- **risk, S** Out-of-range body positions silently alias to edge patches.
  `senses.py:177-186`. Physics clips targets, so the invariant likely holds;
  full chain UNVERIFIED.
- **cleanup, S** Redundant slices/rotations (pad sliced twice, patch rotated
  three times). No performance cliff found at plausible sizes. `senses.py:99,180,191`.
- **cleanup, S** Docstring omits masking; `sense_all` docstring says touch
  stays unmasked while temp/presence are touch-masked. `senses.py:9,220`.
- Checked correct: FOV mask covers 567 cells. The mask uses a forward
  half-space with the body row. Touch mask covers the eye plus 6 face
  neighbors. Channel masks follow ADR. Eye index equals 202. Transparency
  threshold stays robust in the shipped catalog. Slice-first gathers stay
  bit-exact at all borders (512 positions x 4 facings vs reference). No
  performance cliff exists. Existing suite: 17 passed.

## Slice 8: growing brain

- **bug, M** Synapse-list truncation silently drops most of the genome, output
  rows first: `nonzero(size=slots)` with no count check. `growing.py:995,1004`.
  Probe: 581 connections with SLOTS=10 keeps 10 `dst=0` entries and zero
  output-row synapses, while `network_size` still counts 581.
- **risk, M** Dense lifetime RigL has no synapse budget or cap. One step can
  sprout every pair over threshold (6 to 30 conns in 2 steps in probe).
  `growing.py:1191,699`. List mode budgets grants correctly (`growing.py:1038`).
- **risk, L** Lifetime hidden-neuron growth stays unreachable. Validity needs
  an active destination. A 0-hidden newborn can never recruit hidden neurons
  during life. `growing.py:1131,1188,803`. Matches the synapse-only docstring;
  severity depends on intent.
- **risk, S** `learning_off` freezes parameters. Probe checks the exact
  freeze. `learning_off` does not zero `log_noise`, hormone gain/bias, or
  `stdp_f`. Actions diverge from hormones-off and noise-off variants in probe. `growing.py:329,1176,1334,1162,361`.
- **risk, S** Unbounded `log_*` mutation can overflow `exp` to inf and
  NaN-poison weights permanently in one step (probe: `log_eta=100`). Reachability
  needs large drift, hence risk. `growing.py:558,1078`. Fix: clip log-scalars.
- **risk, S** ±inf sentinel genes (`learning_off`, `upgrade_genome`) are
  absorbing under mutation and can never evolve back. `growing.py:383,311,329`.
  Eval-only clones run today. Pipeline impact stays latent. Apply the same
  clip fix.
- **risk, M** Lifetime pruning can delete every synapse. `apply` has no
  minimum-connection guard. Probe: 6 conns go to 0 at step 1. `growing.py:1406`.
- **cleanup, S** Birth step applies a decay/Oja tick before the first action
  while other updates are `started`-gated. `growing.py:1229,1261,1359`.
- **cleanup, M** Float-weight path hard-freezes under float32 ulp. Eta=1e-10
  gives exactly zero movement in 20 steps. Level path has no hard floor.
  `growing.py:215,1219`. Impact stays low. Tiny eta stays off by genome choice.
- Checked correct: Mutation caps hidden neurons. Level cap K stays in
  [0,127]. Carry birth contract holds. Reward wiring holds (non-matter
  probe). No bf16 silent freeze occurs. Code never noises masks. Code
  re-zeroes inactive `w0` after mutation.

## Slice 9: brain IO, ES search, mutation, genome IO

Note: `brains/io.py` holds no file I/O, RNG, or mutation (only `BrainObs`,
`BrainAction`, `matter_brain_config`). Genome file findings are from its users
`snapshot.py` and `scenarios/genome_io.py`.

- **bug, S** Flat `step` accepts empty seeds. Flat `step` silently chooses
  on NaN fitness. Race branch checks seeds. Flat branch does not check seeds.
  `_eval_clonal` returns (g, 0). Mean of empty equals NaN. Children still
  mutate. `es/search.py:393,400,295,513`. Probe reproduced the bug end to
  end with warnings. Fix: raise on empty seeds.
- **bug (latent), M** `genome_io` save/load loses data without checks. Key
  collision `{"a/b": x, "a": {"b": y}}` overwrites a leaf. Empty-dict leaves
  drop. Code stores no shapes or dtypes. A tampered leaf loads fine.
  Float64/int64 leaves truncate under default x64-off JAX (`2**40+3 -> 3`).
  `genome_io.py:23,60`.
- **risk, M** Race-path tie protection protects the wrong genomes. Code
  protects rows `index < elites`. Race branch passes `kept_params` in
  stage-1 rank order. `es/search.py:113,408,411,531`.
- **risk, S** Generic `mutate` silently retypes non-float leaves to float32.
  `es/search.py:29`. Current genomes are all float, so latent.
- **risk, S** Mutation/crossover corrupt or crash on prepared genomes (`syn`
  dict: mutate retypes stale wiring, crossover raises `TypeError`).
  `brains/growing.py:537,646,1013,1115`. Reachability from current callers
  UNVERIFIED.
- **risk, S** `crossover_uniform` silently broadcasts shape-mismatched parents.
  `es/search.py:37`. Probe: `(4,)` x `(1,)` yields a child with no error.
- **risk, S** `snapshot.load_genomes` accepts inconsistent files that save
  rejects (row-count and leaf validation missing on load). `snapshot.py:123`
  vs `:105`. Downstream failure mode UNVERIFIED.
- **risk, S** Training-seed blocks collide every 2000 run seeds; seed -1 aliases
  block 1999, contradicting the disjoint-block comment. `es/search.py:558,24`.
- **cleanup, S** `crossover_growing` silently inherits unhandled keys from
  parent 1 only. `growing.py:647`. Latent for future keys.
- **cleanup, S** Fixed template seed `PRNGKey(0)` ignores `--seed`, broadcasting
  identical other-brain params into every evaluation. `es/search.py:226,236`,
  `es/__main__.py:322`.
- **cleanup, S** Resumed runs reuse the opening-population RNG stream (identical
  `--seed` resumes replay identical opening mutations). `es/__main__.py:501,590`.
- **cleanup, S** `matter_brain_config` silently ignores conflicting named args
  and accepts invalid dims. `brains/io.py:70`. Also `Generation.fitness`
  docstring says population order but is input-population indexed.
  `es/search.py:195`.
- Checked correct: Flat-path elite preservation holds. Per-generation and
  per-child RNG splitting holds. No double mutation occurs. Masks stay binary
  under mutation. `select_elites` permutation holds. NaN ranks last. No
  global/time/pid RNG exists in scope.

## Slice 10: evolve core and stage scenarios

Auditors proved no hard bug in the four scope files. Findings list latent
risks only.

- **risk, S** Pinned polarity skips the polarity draw, changing the shift stream
  (198/200 seeds differ). `scenarios/stage2.py:110`. Fix: always draw, then override.
- **risk, S** Pinned `side` skips a draw in stage3 (15/20 seeds differ).
  `scenarios/stage3.py:88`. Same fix.
- **risk, S** Stage2 rollout does not validate traced `init_polarity`/`shift_step`;
  out-of-range shifts silently never flip or flip at step 0. `stage2.py:137`.
- **risk, S** Only `energy`/`toxicity` follow the flipped chemistry. Code
  silently takes any other field difference from chem_a. `stage2.py:138`.
  Now `stage2_chems` guarantees equal fields.
- **risk, S** Stage3 `placed` reads only agent 0; solo contract not enforced in
  the rollout. `stage3.py:175,208`. Fix: assert one agent.
- **risk, S** Default `_mutate` in evolve.py retypes int/bool leaves to
  float32. Elites do not pass through bit-identical for non-float leaves. `evolve.py:28,61`.
  Real callers pass a custom mutator, so latent.
- **risk, S** (caller-adjacent) Stage3 population init keys collide with
  generation-0 train keys (`PRNGKey(seed)` vs `PRNGKey(seed + 10007*0)`, split
  is prefix-stable). Held-out keys do not collide. `matter_evolve_stage3.py:215`,
  `stage_common.py:38`.
- **risk, M** (caller-adjacent) Code repeatedly chooses the best checkpoint
  on held-out eval seeds. Stage 3 chooses by food only. Stage 3 ignores the
  chain gate. `matter_evolve_stage2.py:276`, `matter_evolve_stage3.py:265`.
- **cleanup, S** Tiny `steps` collapse the Stage 2 shift range (`steps=3` gives
  only shift 1). `stage2.py:116`.
- **cleanup, S** Cells and schedule both seed a fresh `default_rng(seed)`; sets
  are disjoint today, so not leakage. `stage2.py:99,82,109`.
- **cleanup, S** `chain_verified` is dug+water+growth only and can be 1.0 with
  `placed=0.0`; the flag name overclaims. `stage3.py:213`.
- **cleanup, S** `pop` comes from the first leaf only. `grouped` lacks product
  validation. Code keys `_BATCH_BUILDERS` by `id()`. Code never evicts
  builders. `evolve.py:46`, `stage_common.py:54,93`.
- Checked correct: Elite order, ties, and NaN ranking hold. Grouped
  row-major assignment holds. `build_batched_states` matches sequential
  builds bit for bit. Stage 2 seed separation holds (train < 10000, eval
  from 20000). Stage 3 rotation invariants hold. Plastic/knockout pairing
  runs in one duplicated launch.

## Slice 11: building, ecosystem, sweep, scripted agents

- **bug, S** Code draws the dam-task seed cell from the dry pool. Code does
  not exclude chosen bricks from the pool. Code writes the seed after bricks.
  The seed overwrites one brick. 20/240 worlds per grid have 3 bricks
  instead of 4. `scenarios/building.py:49,57,119`. Fix: exclude brick cells
  from the dry pool.
- **risk, S** Dam verifier accepts any solid in any breach cell. Plugging 1 of
  2 breach cells earns a pass. The other cell still drains.
  `building.py:169-170,181`.
- **risk, M** `water_retained` checks water on any garden bed. The check does
  not target the dry seed bed that the task story irrigates. Central beds wet
  from direct flow. `building.py:182`.
- **cleanup, S** `water_retained = retained & dam(final)` is stricter than its
  docstring (a dam broken after retention reads not-retained). `building.py:210`.
- **bug, S** ChainAgent phase 0 has no timeout. Empty obs keeps the agent in
  phase 0 at step 500. Phases 1/2 fall back at 180/160. `matter/scripted.py:322`.
- **risk, S** `_breach_scores` accepts air over any solid floor. Dilate26
  includes the lower cell. Agents can place bricks sideways on the spill in
  seal phase. `matter/scripted_build.py:46`, `scripted.py:197`. In-world end
  frequency status: UNVERIFIED. Recorded gates still check 0.625-0.875.
- **risk, M** DamBuilder docstring promises one-slot inventory works per trip.
  Phases stay monotonic. With inventory 1, DamBuilder seals 1 of 2 breach
  cells. DamBuilder harvests forever after that. `scripted_build.py:7,97`.
  Gate uses inventory 4. Impact stays latent.
- **risk, S** `sweep_params` has no validation: negative `heat_speedup` and
  negative `burn_heat_scale` (unclipped, unlike flammability) and negative
  `plant_max_age` all accepted. `scenarios/sweep_params.py:60`. Latent.
- **cleanup, S** Sweep module docstring implies traced use but `float()`/`int()`
  concretize and raise under jit. `sweep_params.py:5,61,100`.
- **cleanup, S** `pond_distance` recomputes `np.nonzero` per column call.
  `ecosystem.py:132`.
- Checked correct: Dam rotations hold on all sides (720 worlds). Ecosystem
  generator invariants hold on 8/12/16/32 grids. Sweep slot wiring holds on
  the shipped catalog. `_AIMABLE` offsets hold. Brick recognizer stays clean
  in-world. Scripted files contain no material name literals. Scoped tests:
  14 passed.

## Slice 12: experiment scripts vs ADR pass bars

Headline: ratio directions and `>=` vs `>` match ADR wording everywhere. The
defects are checkpoint confusion, smoke clobbering, vacuous zero denominators,
and always-zero exit codes.

- **bug, M** Scripts confuse final and best checkpoints. Stages 2-4 save only
  on improvement. Stages 2-4 judge pass on the final generation. Stage 1
  overwrites best with final. Probe shows `stage4-run1` gen 10 and food 45.0 in meta.
  Summary final equals 32.5 in food. Probe shows `stage1-limited-vision`
  gen 299 and food 186.5 in meta. Best equals 314.0 in summary. `matter_evolve_stage2.py:318`, `stage3:304`, `stage4:362`,
  `stage1:312,349`.
- **bug, S** All stage scripts change scale in smoke mode. Smoke mode keeps
  the same `out_dir`. A smoke run overwrites real `best_genome.npz`.
  A smoke run overwrites real `summary.json`. A smoke run appends to real
  history. History carries no smoke marker field. Gate scripts record `"smoke": true`
  but still overwrite the same default JSON. Fix: suffixed out-dir or no-write.
- **bug, S** Stage 3 smoke zeroes baselines. The smoke pass stays vacuous.
  Condition `>= 1.3*0` passes free. Stage 4 smoke zeroes baselines too.
  Stage 4 smoke stays non-vacuous. The no-place arm drives the Stage 4 pass.
  `matter_evolve_stage3.py:189,304`.
- **bug, S** Building-gate food sub-verdict passes at 0 = 0. Code lacks a
  `> 0` guard. Checked and carryover clauses mitigate the overall gate.
  `matter_building_gate.py:180,183,165`.
- **bug, M** `matter_gates` defaults and rules stay weaker than ADR 0012
  gates 1-4. Defaults use 8 seeds x 2000 ticks. ADR gates use 32 x 10000.
  Gate 2 passes on median plus >= 50% of time spans in a user-widenable band.
  Gate 3 uses mean recovery. Gate 4 needs only >= 50% of seeds.
  `matter_gates.py:62,132,167,180,188`, duplicated in `matter_sweep.py:142`.
- **risk, S** Exit code stays 0 on FAIL for stages, matter_gates, and
  gate5. Only scripted-gates and building-gate return 1. A timeout-wrapped
  shell or CI cannot detect failure.
- **risk, M** Gate 5 never checks the ADR CPU compile bar (< 10 s jit, suite
  < 30 s). Code records `compile_eval_s` with no verdict. The projection
  excludes compile time. Timing impact status: UNVERIFIED.
  `matter_gate5_speed.py:196,205,171`.
- **risk, S** Zero denominators make ratios infinite. A guarded pass still
  accepts a trivially positive numerator against zero baselines. Stage 1
  lacks the `plastic > 0` guard. Other stages have the guard.
  `matter_evolve_stage1.py:350`.
- **risk, S** Invented checked-fraction thresholds (0.5) exceed ADR bars in
  strictness. ADR bars specify no fraction. Direction stays fail-safe. Code
  can FAIL a genome that satisfies ADR bars. Intent status: UNVERIFIED.
- **risk, S** Pairing: plastic-vs-knockout pairing uses one launch. Probe
  checks good pairing. No-place and carryover arms rebuild separately.
  Equivalence status: UNVERIFIED. Carryover uses different world keys per
  arm. `matter_building_gate.py:139,84`.
- **risk, S** `limited_vision_reval.py` evaluates Stage 3 on Stage 4 seed base
  40000 instead of 30000, contradicting its own docstring. `:112` vs
  `matter_evolve_stage3.py:40`.
- **risk, S** Aggregate mean ratios can mask per-seed failure; ADR does not
  specify per-seed vs aggregate. UNVERIFIED intent.
- **cleanup, S** Hardcoded `/7.0` detector denominator (now correct,
  fragile). `matter_scripted_gates.py:235`.
- Checked correct: Every ratio direction and strictness matches ADR
  0013:53-58 and 0012:277-283. Held-out seed separation holds. Capacity
  logging holds. Missing `--init-genome` crashes code. No vacuous pass
  occurs. Stage 2 training shaping (`+0.25*pre`) does not affect the
  post-only pass bar.

## Slice 13: web viewer and render

- **bug, S** 3D overlay tint uses payload normalization. 2D views use
  snapshot-renormalized ranges. The scale label uses snapshot-renormalized
  ranges. One uniform world shows mid-ramp in 2D and faint in 3D.
  `web/matter/geom3d.js:135`, `canvas.js:83`, `decode.js:117`, `main.js:118`.
  Fix: use `overlaySnapshotT` in `packInstances`.
- **bug, M (conditional)** `top_y` stays uint8 in render. Code indexes
  `top_y` after wrapping. Y=260 gives `top_y=2`. Code reads the top material
  at y=2. `matter/render.py:92,93`.
  Reachable because config only asserts even and >= 4. Fix: cap Y at 255 or
  send uint16.
- **bug, S** Matter page never retries if the first `/api/info` fetch fails; it
  shows disconnected and returns before starting pollers. `web/matter/main.js:382,396`.
- **risk, S (latent)** JS `overlayIndex` never clamps coarse indices; unreachable
  through the server today (server needs even grid sizes). `web/matter/decode.js:94`.
- **risk, S** Legacy viewer page uses `innerHTML` with server-supplied
  brain/action names and status; markup in a name would execute. Names are
  code-supplied today, so exploitability is low. `web/viewer.html:302,298,382`.
- **cleanup, S** Dead history polling in the matter page (fetched, trimmed,
  never read) and possible duplicate status rows. `web/matter/main.js:341,232,346`.
- **cleanup, S** Render computes `inv_count` and sends `inv_count`. The JS
  decoder drops `inv_count`. An unused list-of-objects branch also exists.
  `render.py:138`, `decode.js:18,16`.
- **cleanup, S** Duplicated helpers (`cross`/`normalize`, `parseColor`/`rgb01`)
  across `view3d.js` and `geom3d.js`.
- **cleanup, L** Two live standalone viewers duplicate decode, polling, and
  status rendering. Behavior diverges across viewers. `web/viewer.js` is a
  third unrelated launcher. The launcher shares the viewer name space.
- Checked correct: Render axis order, quantization, and base64 match the JS
  decoder (asymmetric 4x6x8 probe). Matter web code has no `innerHTML`/`eval`
  sinks. Dashboard interpolations escape with `esc()`. Served static paths
  fail closed on traversal in both servers. Auditors read WebGL
  camera/picking only. Execution status: UNVERIFIED.

## Slice 14: tests

Inventory: 555 test functions; 39 `@pytest.mark.slow` (7%); no unseeded
randomness found; no JS test runner (43 substring-assert static tests).

- **bug, S/M** The slow skip hides a stale default-passes pin. `test_wire.py`
  expects the pre-support 7-pass tuple and old rates. Code has 8 passes.
  Code includes `support_pass`. Failure under `--runslow`:
  `(1, 8, 2, ...) == (1, 2, 2, ...)` at `test_wire.py:146`. Pin fix size: S.
  Re-checking test bodies under new rates needs size M. Status: UNVERIFIED.
- **bug, S/M** Occlusion assert stays vacuous. `assert ... or True` sits at
  `test_senses.py:359`. Probe values equal 0.0 in both cases on the wrong
  channel. Odor stays unmasked by design. Fix S for the equality assert, M for a
  real presence-behind-wall case.
- **risk, M** Actions lack coverage. Tests do not cover move-then-interact
  same-step combos. Every logit spec stays positive. Tests lack negative
  turn, backward/side intent, sub-threshold intent, and negative signal.
  Tests lack all `aim_pitch` cases. Tests lack occupied-target guards.
  Tests lack full-inventory guards. Tests cover only move/pickup/eat races.
  `tests/python/matter/test_bodies_actions.py`.
- **risk, M** Senses lack coverage. Tests cover only straight-ahead occlusion.
  Tests lack diagonal LOS. Tests lack transparency boundary 0.25. Tests lack
  forced-visible eye cell. Tests lack FOV boundary. Tests lack touch
  diagonals. Slice 7 finding 1 shipped green through this gap.
- **risk, M** Tests lack combined-tick interaction tests for support.
  Tests lack combined-tick interaction tests for charge. Construction stops
  the wire test scenario from failing on order/wiring regressions. The
  scenario gives nothing a chance to act. `test_wire.py:3`, `test_support.py`,
  `test_life_fields.py`.
- **risk, S** Unmarked wall-clock compile asserts (< 3 s) sit in the default
  suite. A loaded machine flakes these asserts. `test_senses.py:79`,
  `test_brains_io.py:264`.
- **risk, M** Unmarked compile-heavy tests eat default-suite time. Test_growing
  holds 16 Arena-heavy tests with 0 slow marks. Senses tests run jit-heavy
  in 13/17 tests. Suite holds a 400-tick flammable rollout. Suite holds a
  50-tick 16x12x16 support rollout. Suite runs golden-graph jit tests.
  Suite holds others. Duration status: UNVERIFIED (suite not run).
- **risk, M** Wall-clock polling tests with 10-120 s deadlines, unmarked.
  `test_es.py:389`, `test_replay.py:376`, `test_dashboard.py:61`.
- **risk, L/S** JS tests pin substrings, not behavior. Several asserts use
  weakened `or` alternatives. Only executed-JS check is `node --check`. Code
  skips the check without node. `test_editor_slice2_frontend.py:90,221`.
- **risk, S** Git-diff test is vacuous in a clean tree and hostile to local
  edits. `test_matter_viewer_web.py:82`.
- **cleanup, S** Module-global JIT cache keyed by `id(chem)` makes compile cost
  order-dependent. `test_bodies_actions.py:120`.
- **cleanup, S** Race-fairness assert over 10 fixed seeds is deterministic but
  brittle to JAX stream changes. `test_bodies_actions.py:431`.
- **cleanup, S-M** Conditional asserts that silently skip their subject by cwd
  or checkout contents. `test_growing.py:669`, `test_web_editor.py:26`,
  `test_stage4.py:55`.
- **cleanup, M** Self-comparison density stays high. About 15 jit-equals-eager
  tests cannot catch semantic bugs. The senses reference imports helpers from
  the code under test. Golden `.npz` files have no generator script in repo (provenance risk).
- **cleanup, S** Near-vacuous asserts: `__version__` truthy (`test_smoke.py:5`);
  50-tick support rollout ending in `assert fire_or_ash > 0`
  (`test_support.py:129`).

## Slice 15: cross-cutting

- **risk, M** `learning_off` leaves hormone gain/bias and noise acting.
  Probe shows max logit difference 0.301 vs hormones-off. Weights stay frozen
  in the probe.
  `brains/growing.py:329,1176`. Same finding as slice 8. Effect size on evolved
  genomes UNVERIFIED.
- **risk, S** `stage_common` keys a builder cache by `id()` in a module-global
  dict. GC can recycle an id. Code can return a builder that closes over the
  old brain/config. Closure retention makes this case unlikely. Occurrence
  status: UNVERIFIED. `scenarios/stage_common.py:79,93`.
- **risk, S** Constant template seeds `PRNGKey(0)` recur in search, ES main,
  replay, and score. Fresh genomes in score use a fixed `10_000 + n` sequence,
  so repeated scoring reuses identical genomes. `es/search.py:226`,
  `es/__main__.py:322`, `bench/replay.py:154`, `bench/score.py:91,115`.
- **risk, S** Benchmark agent picks seeded by step (`default_rng(step)`) or
  `default_rng(0)` fallback instead of the run seed. `train/loop.py:122`,
  `bench/score.py:105`.
- **risk, S** Physics code names materials. Cells name `"bedrock"` and
  `"air"`. Fire names `"air"`. Code conflicts with ADR 0012 section 2.
  Docstrings acknowledge the exceptions. Only `"air"` has schema enforcement. `matter/cells.py:139`,
  `matter/passes/fire.py:101`. Same finding as slice 16 F5.
- **cleanup, M** 92 web lines exceed 120 columns across 16 files (worst 290 and
  221 columns). Python is clean: ruff check and format pass on 87 files.
  `web/viewer.js:48`, `web/index.html:27`.
- **cleanup, S** Package cycle `brains` <-> `world` via lazy import.
  `brains/reference.py:66`, `world/setup.py:19`.
- **cleanup, M** Package cycle `bench` <-> `es` via lazy imports.
  `bench/replay.py:118`, `es/search.py:19`.
- **cleanup, M** Training imports viewer encoding; dashboard options import the
  training entrypoint. `train/loop.py:28`, `dashboard/options.py:90`.
- **cleanup, S** Private rotation helpers imported from `stage3` instead of
  `stage_common`. `scenarios/building.py:24`.
- **cleanup, S** `_check_int` implemented four times with different signatures.
  `bench/replay.py:923`, `dashboard/replays.py:103`, `dashboard/viewer_proc.py:48`,
  `viewer/matter_sim.py:119`.
- **cleanup, M** Simulation thread lifecycle duplicated in two viewer sims and
  diverged on seed defaults. `viewer/sim.py:57`, `viewer/matter_sim.py:140`.
- **cleanup, S** Duplicated `/proc` command-line parsing. `dashboard/kinds/es.py:88`,
  `dashboard/procs.py:44`.
- **cleanup, L** Hand-written reference brains remain in the legacy path.
  Legacy hand-wired retina features remain in the legacy path. Whether any
  active config chooses them remains UNVERIFIED (configs outside slice).
  `brains/reference.py:36`, `growing.py:901`.
- Checked clean: No global NumPy RNG exists. No `hash()` code feeds sims. No
  time seeds exist. Matter import-layer test passes (3 tests). Evolved matter
  path shows no hand-wired pathway.

## Slice 16: ADR 0012/0013 claims vs code

- **bug, M/S-doc** Support exactness for span <= 3 fails two ways. Slice 4
  shows the same evidence. Support allows only 2 relaxation rounds. Support
  propagates upward only.
  `support.py:11,73,26` vs ADR `0012:152`.
- **bug, M** Pushes do not sum. ADR needs summed forces >= mass. Code checks
  one body's strength in a sequential loop. Brick/glass/rock can never move,
  even as a group. Stage 5 cooperation rests on this rule. `actions.py:252,337`
  vs ADR `0012:225`, `0013:57`.
- **risk, S-doc/M-code** Rate-8 passes do not scale chances up. ADR 0012:174
  claims full scaling. Emit and ageing run 8x slower than catalog per-second
  rates imply (same rates issue as slices 3 and 4). Developers tuned gates
  on actual behavior.
- **cleanup, S** Stale pass-rates test fails under `--runslow` (same checked
  bug as slices 5 and 14). Code matches the ADR; the test pin is wrong.
- **risk, S** A physics pass names a material. Fire names `"air"` in
  burn-out fallback. Code conflicts with ADR 0012:101. Cells boundary
  construction claims the exception. `fire.py:101`, `cells.py:139`, `cells.py:9`.
- **risk, S-doc/L-data** Shipped catalog has 24 materials. The ADR specifies
  30-50 materials. Several named examples do not exist. Probe: N=24. ADR `0012:125,127`.
- **cleanup, S-doc** Stages 2-4 training fitness differs from the ADR table.
  Stage 2 adds `0.25*pre`. Stages 3-4 add `0.005*alive`. Pass bars use table
  quantities. Verdicts stay unaffected. ADR `0013:54,62`.
- **risk, S-doc/M-code** Gate defaults weaker than ADR section 11 framing
  (same finding as slice 12 B6). ADR `0012:266`.
- **risk, L** Stage 5/6 cooperation and communication lack an evaluator.
  Stage 5/6 cooperation and communication lack a signal-mute switch. ADR 0013:83 already
  notes the wait. Slice 9 is in. Slice 10 stays partial per the push
  finding. ADR `0013:57`, `0012:284`.
- **cleanup, M/S-doc** ADR size limits exceeded: `scripted.py` 408 lines;
  several functions over 60 lines. ADR `0012:254`.
- Checked holding: Pass order and rates match ADR 0012:149,174. Caps hold:
  E_MAX=3 and K_REACT=2. Limited-vision spec points hold except the LOS chain
  granularity in slice 7. Stage 1 fitness stays unclipped and non-toxic.
  Stage 1-4 pass bars match ADR 0013:53-56 in code. Knockout via
  `learning_off` holds on held-out seeds. Scripted gates A1/A2/B/C match ADR
  0012:277-283. Building gate matches ADR 0012:277-283. Import-layer test
  passes. State dtypes and shapes match documentation. Scoped Python holds
  the 120-column limit. Code contains no `sys.path` edits. ADR 0013 result
  numbers spot-match committed summaries.
- UNVERIFIED: Gate 5 GPU/compile bars need GPU. Auditors lack full
  32-seed/10000-tick gate runs. Auditors lack individual pass physics beyond
  order/rates/support/fire-naming. Auditors lack proof for hardware/runtime
  claims in ADR results. Whether developers intend rate slowdowns as tuning
  remains open.

## Method notes

- The audit ran read-only in parallel. Probes ran CPU-only
  under `timeout 120`. No GPU job ran for this audit.
- Line numbers refer to `main` at `5af64a1` in the audit worktree.
- Duplicate findings across slices carry cross-references. This audit does
  not repeat duplicates with new text. The top-10 list deduplicates duplicates.
- This audit includes no fixes. Each bug finding needs a separate fix change.
