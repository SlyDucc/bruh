"""Pure edit functions for arena branches (ADR 0008 section 6, slices 1-2).

An *edit* is a JSON-able dict with a ``kind`` and a ``step`` (the branch runner reads ``step``; these
functions ignore it). ``apply_edit(state, edit, config)`` takes a JaxLife world state and returns a new
one; the input is never mutated and no edit draws a random value, so a branch (parent, start step, seed,
edits) always re-runs to the same result. The dashboard server imports only ``KINDS`` and
``validate_edit`` from here, so this module must not import JAX at module level (the server never imports
JAX); JAX is imported lazily inside ``apply_edit``.

State and coordinates: ``state`` is a ``WorldState`` (``terrain.energy_amt`` food per cell, indexed
``[x, y]``; ``agent_states`` per agent). Cells are ``[x, y]`` pairs in cell units, wrapped into
``0 .. MAP_SIZE - 1`` is *not* done: an out-of-range cell is a ``ValueError``. Agent positions are set to
the centre of the cell, ``(cell + 0.5) * CELL_SIZE`` pixels.

Kinds (slices 1-2):
  food         {cells, amount} or {cells, amounts}: add food (clamped to ``0 .. FOOD_MAX_PER_CELL``);
               water cells are skipped (no food on water). A negative amount removes food.
  erase        {cells, target?}: food (and poison, which the cue arenas store as food cells with a cue
               gain) goes to 0 on those cells, cue gain included.
  agent_move   {agent, cell}: move an agent to a land cell. Moving onto water raises ``ValueError``.
  agent_delete {agent}: the agent dies (not alive, energy 0).
  agent_energy {agent, energy}: set energy, clamped at 0 from below; 0 kills the agent. A dead agent
               set to a positive energy stays dead.
  agent_add    {cell, rank, energy?, slot?, genome}: revive the first dead slot (or ``slot``) with the
               genome for ``rank``. ``genome`` is the per-agent genome tree, resolved by the branch
               runner from the rank (see ``bench/replay.py``); the stored edit keeps only the rank.
  ablation     {messages?, hormones?, plasticity?}: a branch-config flag (``messages`` is "zero",
               "shuffle" or "off"; ``hormones``/``plasticity`` true means turn that system off from this
               step). ``apply_edit`` is a no-op for it: the step runner consumes it (see ``bench/replay.py``).
  poison       {cells, amount?} or {cells, amounts?}: add poison items (only in ``FOOD_CUES`` arenas).
               ``amount`` defaults to ``FOOD_AMOUNT``. A poison cell holds food energy with the poison cue
               gain (type B, or type A when the episode polarity is -1; the random-colour codes when
               ``FOOD_CUE_RANDOM``). Switching a cell's type drops its old amount first.
  water        {cells}: make cells water (``move_cost`` = ``WATER_MOVE_COST``; food and cue gain cleared).
               Refuses a cell with a living agent on it. The branch runner turns on the water rules for a
               branch that paints water (see ``bench/replay.py``).
  land         {cells}: make water cells land again (``move_cost`` 1); cells that are already land keep
               their other terrain costs.
  patch_move   {patch, cell}: move a food patch center (only in arenas with ``FOOD_PATCHES`` > 0). Centers
  patch_add    {cell}: add a patch center after the active ones; fails when the bits row has no free slot.
  patch_delete {patch}: delete a center; the last active center takes its index. Centers live in
               ``base_terrain.bits`` row 0; the active count is ``bits[1, 1]`` (0 = the config count,
               -1 = no patches, > 0 = that many) and the runner syncs the map's patch count from it.
  predator_move   {predator, cell}: move a predator (only when the config has predators). Predators may
  predator_add    {cell, slot?, energy?}: revive the first off-map predator (or ``slot``) at a cell with
               ``PRED_INITIAL_ENERGY`` (or ``energy``), a zero respawn timer, and heading +x.
  predator_delete {predator}: kill a predator (not alive, energy 0). The predator rules may respawn it
               after ``PRED_RESPAWN_STEPS``; that lifecycle is the arena's own, not an edit effect.
               stand on water: bot movement is not water-blocked, agents are.
  rules        {changes}: change world rules from this step. Only keys the step reads *per step* are
               allowed: ``cue_polarity`` (+1/-1, only with ``FOOD_CUES``; ``apply_edit`` stores it in
               ``bits[2, 0]``), ``food_spawn_rate`` (new food items per step), ``food_decay`` (share of a
               cell's food lost per step) and ``message_cost`` (energy per message). ``hear_range`` is
               rejected: the hearing wrapper captures the range when the world is built, so no value set
               mid-branch could take effect. The runner consumes the non-polarity keys (see
               ``bench/replay.py``), as for ``ablation``.

Invariants kept here: no negative food, no food above ``FOOD_MAX_PER_CELL``, no food on water, no agent
placed on water. Unknown kinds and malformed edits raise ``ValueError``.
"""

from evolutionary_neural_networks.bench.edits_apply import _water_mask, apply_edit
from evolutionary_neural_networks.bench.edits_validate import (
    _AGENT_KINDS,
    _PATCH_KINDS,
    _PREDATOR_KINDS,
    KINDS,
    RULE_CHANGE_KEYS,
    _agent,
    _cells,
    _check_cells,
    _index,
    _number,
    _one_cell,
    _validate_rules,
    validate_edit,
)

__all__ = [
    "KINDS",
    "RULE_CHANGE_KEYS",
    "_AGENT_KINDS",
    "_PATCH_KINDS",
    "_PREDATOR_KINDS",
    "_agent",
    "_cells",
    "_check_cells",
    "_index",
    "_number",
    "_one_cell",
    "_validate_rules",
    "_water_mask",
    "apply_edit",
    "validate_edit",
]
