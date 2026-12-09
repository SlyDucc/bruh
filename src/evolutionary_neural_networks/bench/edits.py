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

from __future__ import annotations

import copy

KINDS = frozenset(
    {
        "food",
        "erase",
        "agent_move",
        "agent_delete",
        "agent_energy",
        "agent_add",
        "ablation",
        "poison",
        "water",
        "land",
        "patch_move",
        "patch_add",
        "patch_delete",
        "predator_add",
        "predator_move",
        "predator_delete",
        "rules",
    }
)
_AGENT_KINDS = frozenset({"agent_move", "agent_delete", "agent_energy"})
_PATCH_KINDS = frozenset({"patch_move", "patch_add", "patch_delete"})
_PREDATOR_KINDS = frozenset({"predator_add", "predator_move", "predator_delete"})
RULE_CHANGE_KEYS = frozenset({"cue_polarity", "food_spawn_rate", "food_decay", "message_cost"})


def _cells(edit: dict) -> list[tuple[int, int]]:
    raw = edit.get("cells")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{edit.get('kind')} edit needs a non-empty 'cells' list")
    cells = []
    for c in raw:
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            raise ValueError(f"cell must be an [x, y] pair, not {c!r}")
        x, y = c
        if not isinstance(x, int) or isinstance(x, bool) or not isinstance(y, int) or isinstance(y, bool):
            raise ValueError(f"cell coordinates must be integers, not {c!r}")
        cells.append((x, y))
    return cells


def _one_cell(edit: dict) -> tuple[int, int]:
    if "cell" in edit:
        return _cells({"kind": edit.get("kind"), "cells": [edit["cell"]]})[0]
    if "x" in edit and "y" in edit:
        return _cells({"kind": edit.get("kind"), "cells": [[edit["x"], edit["y"]]]})[0]
    raise ValueError(f"{edit.get('kind')} edit needs 'cell' [x, y] (or 'x' and 'y')")


def _number(value, name: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {value!r}")
    return value


def _agent(edit: dict) -> int:
    agent = edit.get("agent")
    if not isinstance(agent, int) or isinstance(agent, bool) or agent < 0:
        raise ValueError(f"{edit.get('kind')} edit needs a non-negative integer 'agent', not {agent!r}")
    return agent


def _index(edit: dict, key: str) -> int:
    value = edit.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{edit.get('kind')} edit needs a non-negative integer '{key}', not {value!r}")
    return value


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, not {value!r}")
    return float(value)


def _validate_rules(edit: dict, config: dict | None) -> None:
    changes = edit.get("changes")
    if not isinstance(changes, dict) or not changes:
        raise ValueError("rules edit needs a non-empty 'changes' object")
    unknown = sorted(set(changes) - RULE_CHANGE_KEYS)
    if unknown:
        raise ValueError(
            f"unknown rules change(s) {unknown}; only rules read per step can change mid-branch: "
            f"{sorted(RULE_CHANGE_KEYS)} ('hear_range' is captured when the world is built, so it cannot change)"
        )
    if "cue_polarity" in changes:
        if config is not None and not config.get("FOOD_CUES"):
            raise ValueError("cue_polarity can change only in a FOOD_CUES arena")
        pol = changes["cue_polarity"]
        if isinstance(pol, bool) or pol not in (1, -1, 1.0, -1.0):
            raise ValueError(f"cue_polarity must be 1 or -1, not {pol!r}")
    if "food_spawn_rate" in changes:
        rate = changes["food_spawn_rate"]
        if not isinstance(rate, int) or isinstance(rate, bool) or rate < 0:
            raise ValueError(f"food_spawn_rate must be a non-negative integer, not {rate!r}")
    for key in ("food_decay", "message_cost"):
        if key in changes and _number(changes[key], key) < 0:
            raise ValueError(f"{key} must be 0 or more, not {changes[key]!r}")


def _check_cells(cells: list[tuple[int, int]], size: int | None) -> None:
    if size is None:
        return
    for x, y in cells:
        if not (0 <= x < size and 0 <= y < size):
            raise ValueError(f"cell [{x}, {y}] is outside the {size} x {size} map")


def validate_edit(edit, config: dict | None = None) -> dict:
    """A JSON-safe copy of `edit` (the runtime-only `genome` of an agent_add is dropped), or ValueError.

    With `config` (a world config dict), cell coordinates are also checked against ``MAP_SIZE``.
    """
    if not isinstance(edit, dict):
        raise ValueError(f"an edit must be an object, not {type(edit).__name__}")
    kind = edit.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown edit kind {kind!r}; known kinds: {sorted(KINDS)}")
    if "step" in edit and (not isinstance(edit["step"], int) or isinstance(edit["step"], bool) or edit["step"] < 0):
        raise ValueError(f"edit step must be a non-negative integer, not {edit['step']!r}")
    size = int(config["MAP_SIZE"]) if config and "MAP_SIZE" in config else None
    out = {k: copy.deepcopy(v) for k, v in edit.items() if k != "genome"}
    if kind == "food":
        cells = _cells(edit)
        _check_cells(cells, size)
        if "amounts" in edit:
            if not isinstance(edit["amounts"], (list, tuple)) or len(edit["amounts"]) != len(cells):
                raise ValueError("'amounts' must have one amount per cell")
            for amounts_item in edit["amounts"]:
                _number(amounts_item, "amount")
        elif "amount" not in edit:
            raise ValueError("food edit needs 'amount' (or one 'amounts' entry per cell)")
        else:
            _number(edit["amount"], "amount")
    elif kind == "erase":
        _check_cells(_cells(edit), size)
        if edit.get("target", "both") not in ("food", "poison", "both"):
            raise ValueError(f"erase target must be 'food', 'poison' or 'both', not {edit.get('target')!r}")
    elif kind in _AGENT_KINDS:
        _agent(edit)
        if kind == "agent_move":
            _check_cells([_one_cell(edit)], size)
        if kind == "agent_energy":
            if "energy" not in edit:
                raise ValueError("agent_energy edit needs 'energy'")
            _number(edit["energy"], "energy")
    elif kind == "agent_add":
        _check_cells([_one_cell(edit)], size)
        rank = edit.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
            raise ValueError(f"agent_add edit needs a non-negative integer genome 'rank', not {rank!r}")
        if "energy" in edit:
            _number(edit["energy"], "energy")
    elif kind == "poison":
        cells = _cells(edit)
        _check_cells(cells, size)
        if config is not None and not config.get("FOOD_CUES"):
            raise ValueError("poison edits need a FOOD_CUES arena")
        if "amounts" in edit and (not isinstance(edit["amounts"], (list, tuple)) or len(edit["amounts"]) != len(cells)):
            raise ValueError("'amounts' must have one amount per cell")
    elif kind in ("water", "land"):
        _check_cells(_cells(edit), size)
    elif kind in _PATCH_KINDS:
        if config is not None and not int(config.get("FOOD_PATCHES", 0) or 0) > 0:
            raise ValueError(f"{kind} edits need an arena with FOOD_PATCHES > 0")
        if kind in ("patch_move", "patch_delete"):
            _index(edit, "patch")
        if kind in ("patch_move", "patch_add"):
            _check_cells([_one_cell(edit)], size)
    elif kind in _PREDATOR_KINDS:
        if config is not None and not int(config.get("PREDATORS", 0) or 0) > 0:
            raise ValueError(f"{kind} edits need an arena with predators (PREDATORS > 0)")
        if kind in ("predator_move", "predator_delete"):
            _index(edit, "predator")
        if kind in ("predator_move", "predator_add"):
            _check_cells([_one_cell(edit)], size)
    elif kind == "rules":
        _validate_rules(edit, config)
    elif kind == "ablation":
        if edit.get("messages", "off") not in ("zero", "shuffle", "off"):
            raise ValueError(f"ablation messages must be 'zero', 'shuffle' or 'off', not {edit.get('messages')!r}")
    return out


def _water_mask(terrain, jnp):
    """Cells that are water: move_cost at or above the water cost (land is 1). No water when there are no lakes."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    return terrain.move_cost >= WATER_MOVE_COST


def apply_edit(state, edit: dict, config: dict | None = None):
    """`state` (a WorldState) with `edit` applied; pure, deterministic, and raises ValueError when invalid."""
    import jax
    import jax.numpy as jnp

    genome = edit.get("genome") or edit.get("genome_params")  # validate_edit drops the runtime genome
    edit = validate_edit(edit, config)
    kind = edit["kind"]
    if kind == "ablation":
        return state  # a branch-config flag; the step runner consumes it (bench/replay.py)

    size = int((config or {}).get("MAP_SIZE") or state.terrain.energy_amt.shape[0])
    _check_cells(
        _cells(edit)
        if kind in ("food", "erase", "poison", "water", "land")
        else [_one_cell(edit)]
        if kind in ("agent_move", "agent_add", "patch_move", "patch_add", "predator_move", "predator_add")
        else [],
        size,
    )
    cell_px = float((config or {}).get("CELL_SIZE", 16.0))
    terrain = state.terrain
    agents = state.agent_states
    water = _water_mask(terrain, jnp)

    def place(cell) -> tuple[float, float]:
        x, y = cell
        if bool(water[x, y]):
            raise ValueError(f"cell [{x}, {y}] is water; an agent cannot be placed there")
        return (x + 0.5) * cell_px, (y + 0.5) * cell_px

    if kind == "food":
        cells = _cells(edit)
        amounts = edit["amounts"] if "amounts" in edit else [edit["amount"]] * len(cells)
        max_per_cell = float((config or {}).get("FOOD_MAX_PER_CELL") or float(terrain.max_energy.reshape(-1)[0]))
        energy = terrain.energy_amt
        for (x, y), amount in zip(cells, amounts, strict=True):
            if bool(water[x, y]):
                continue  # no food on water
            new = jnp.clip(energy[x, y] + float(amount), 0.0, max_per_cell)
            energy = energy.at[x, y].set(new)
        return state.replace(terrain=terrain.replace(energy_amt=energy))

    if kind == "erase":
        target = edit.get("target", "both")
        energy, gain = terrain.energy_amt, terrain.energy_gain
        for x, y in _cells(edit):
            if target in ("food", "both"):
                energy = energy.at[x, y].set(0.0)
            if target in ("poison", "both"):
                gain = gain.at[x, y].set(0.0)
        return state.replace(terrain=terrain.replace(energy_amt=energy, energy_gain=gain))

    if kind == "poison":
        bits = state.base_terrain.bits
        polarity = float(bits[2, 0])
        cues = (
            bool((config or {}).get("FOOD_CUES", False))
            if config is not None
            else (polarity != 0.0 or float(jnp.max(terrain.energy_gain)) >= 0.5)
        )
        if not cues:
            raise ValueError("poison edits need a FOOD_CUES arena")
        cue_random = bool((config or {}).get("FOOD_CUE_RANDOM", float(bits[2, 6]) > 0.0))
        if cue_random:
            poison_cue = float(bits[2, 5]) if polarity >= 0 else float(bits[2, 4])
        else:
            poison_cue = 2.0 if polarity >= 0 else 1.0
        cells = _cells(edit)
        default_amt = float((config or {}).get("FOOD_AMOUNT", 32.0))
        amounts = edit["amounts"] if "amounts" in edit else [edit.get("amount", default_amt)] * len(cells)
        max_per_cell = float((config or {}).get("FOOD_MAX_PER_CELL") or float(terrain.max_energy.reshape(-1)[0]))
        energy, gain = terrain.energy_amt, terrain.energy_gain
        for (x, y), amount in zip(cells, amounts, strict=True):
            if bool(water[x, y]):
                continue  # no poison on water
            base_amt = float(energy[x, y]) if float(gain[x, y]) == poison_cue else 0.0
            new = min(max(base_amt + float(amount), 0.0), max_per_cell)
            energy = energy.at[x, y].set(new)
            gain = gain.at[x, y].set(poison_cue if new > 1e-3 else 0.0)
        return state.replace(terrain=terrain.replace(energy_amt=energy, energy_gain=gain))

    if kind in ("water", "land"):
        from evolutionary_neural_networks.world.config import WATER_MOVE_COST

        cells = _cells(edit)
        energy, gain, move = terrain.energy_amt, terrain.energy_gain, terrain.move_cost
        if kind == "water":
            occupied = {
                (int(float(agents.pos_x[i]) // cell_px) % size, int(float(agents.pos_y[i]) // cell_px) % size)
                for i in range(int(agents.alive.shape[0]))
                if bool(agents.alive[i])
            }
            for x, y in cells:
                if (x, y) in occupied:
                    raise ValueError(f"cell [{x}, {y}] has an agent; water cannot be painted under an agent")
                move = move.at[x, y].set(WATER_MOVE_COST)
                energy = energy.at[x, y].set(0.0)
                gain = gain.at[x, y].set(0.0)
        else:
            for x, y in cells:
                if float(move[x, y]) >= WATER_MOVE_COST:
                    move = move.at[x, y].set(1.0)
        return state.replace(terrain=terrain.replace(energy_amt=energy, energy_gain=gain, move_cost=move))

    if kind in _PATCH_KINDS:
        cfg_k = int((config or {}).get("FOOD_PATCHES", 0) or 0)
        base = state.base_terrain
        bits = base.bits
        stored = float(bits[1, 1])
        active = cfg_k if stored == 0.0 else max(0, int(stored)) if stored > 0 else 0
        if stored == 0.0 and cfg_k <= 0:
            raise ValueError(f"{kind} edits need an arena with FOOD_PATCHES > 0 (pass the arena config)")
        if kind == "patch_add":
            if active >= int(bits.shape[1]) // 2:
                raise ValueError(f"patch_add found no free patch slot ({active} centers already on the row)")
            idx = active
            x, y = _one_cell(edit)
            bits = bits.at[0, 2 * idx].set(float(x)).at[0, 2 * idx + 1].set(float(y)).at[1, 1].set(float(idx + 1))
        elif kind == "patch_move":
            idx = _index(edit, "patch")
            if idx >= active:
                raise ValueError(f"patch {idx} does not exist ({active} active patch centers)")
            x, y = _one_cell(edit)
            bits = bits.at[0, 2 * idx].set(float(x)).at[0, 2 * idx + 1].set(float(y))
        else:  # patch_delete: the last active center takes the deleted index
            idx = _index(edit, "patch")
            if idx >= active:
                raise ValueError(f"patch {idx} does not exist ({active} active patch centers)")
            last = active - 1
            if idx != last:
                lx, ly = float(bits[0, 2 * last]), float(bits[0, 2 * last + 1])
                bits = bits.at[0, 2 * idx].set(lx).at[0, 2 * idx + 1].set(ly)
            bits = bits.at[0, 2 * last].set(0.0).at[0, 2 * last + 1].set(0.0)
            bits = bits.at[1, 1].set(float(last) if last > 0 else -1.0)
        bits = bits.at[1, 0].set(1.0)
        return state.replace(base_terrain=base.replace(bits=bits))

    if kind in _PREDATOR_KINDS:
        bots = state.bot_states
        n_bots = int(bots.pos_x.shape[0])
        if n_bots == 0 or (
            config is not None and "PREDATORS" in config and not int(config.get("PREDATORS", 0) or 0) > 0
        ):
            raise ValueError(f"{kind} edits need an arena with predators (PREDATORS > 0)")
        if kind == "predator_delete":
            idx = _index(edit, "predator")
            if idx >= n_bots:
                raise ValueError(f"predator {idx} does not exist (the world has {n_bots} predator slots)")
            upd = bots.replace(alive=bots.alive.at[idx].set(False), energy=bots.energy.at[idx].set(0.0))
            return state.replace(bot_states=upd)
        cx, cy = _one_cell(edit)  # predators may stand on water; bot movement is not water-blocked
        px, py = (cx + 0.5) * cell_px, (cy + 0.5) * cell_px
        if kind == "predator_move":
            idx = _index(edit, "predator")
            if idx >= n_bots:
                raise ValueError(f"predator {idx} does not exist (the world has {n_bots} predator slots)")
            upd = bots.replace(pos_x=bots.pos_x.at[idx].set(px), pos_y=bots.pos_y.at[idx].set(py))
            return state.replace(bot_states=upd)
        slot = edit.get("slot")
        if slot is None:
            free = [i for i in range(n_bots) if not bool(bots.alive[i]) or float(bots.energy[i]) <= 1e-3]
            if not free:
                raise ValueError("predator_add found no off-map predator slot to revive")
            slot = free[0]
        elif (
            not isinstance(slot, int)
            or isinstance(slot, bool)
            or not 0 <= slot < n_bots
            or (bool(bots.alive[slot]) and float(bots.energy[slot]) > 1e-3)
        ):
            raise ValueError(f"predator_add slot {slot!r} is not an off-map predator slot")
        energy = max(0.0, float(edit.get("energy", (config or {}).get("PRED_INITIAL_ENERGY", 24.0))))
        upd = bots.replace(
            alive=bots.alive.at[slot].set(energy > 0.0),
            energy=bots.energy.at[slot].set(energy),
            pos_x=bots.pos_x.at[slot].set(px),
            pos_y=bots.pos_y.at[slot].set(py),
        )
        if upd.memory.shape[0] == n_bots and upd.memory.ndim == 2 and upd.memory.shape[1] >= 4:
            mem = upd.memory.at[slot, 0].set(0.0).at[slot, 2].set(1.0).at[slot, 3].set(0.0)
            upd = upd.replace(memory=mem)
        return state.replace(bot_states=upd)

    if kind == "rules":
        changes = edit.get("changes") or {}
        base = state.base_terrain
        if "cue_polarity" in changes:  # the other keys are consumed by the runner, as for ablation
            return state.replace(base_terrain=base.replace(bits=base.bits.at[2, 0].set(float(changes["cue_polarity"]))))
        return state

    n = int(agents.alive.shape[0])
    if kind in _AGENT_KINDS:
        idx = _agent(edit)
        if idx >= n:
            raise ValueError(f"agent {idx} does not exist (the world has {n} agent slots)")
    if kind == "agent_move":
        px, py = place(_one_cell(edit))
        moved = agents.replace(pos_x=agents.pos_x.at[idx].set(px), pos_y=agents.pos_y.at[idx].set(py))
        return state.replace(agent_states=moved)
    if kind == "agent_delete":
        gone = agents.replace(alive=agents.alive.at[idx].set(False), energy=agents.energy.at[idx].set(0.0))
        return state.replace(agent_states=gone)
    if kind == "agent_energy":
        energy = max(0.0, float(edit["energy"]))
        upd = agents.replace(energy=agents.energy.at[idx].set(energy))
        if energy == 0.0:
            upd = upd.replace(alive=upd.alive.at[idx].set(False))
        return state.replace(agent_states=upd)

    # agent_add: the runner supplies the per-agent genome tree for the stored rank.
    px, py = place(_one_cell(edit))  # placement first: an agent on water is invalid whatever the genome
    if genome is None:
        raise ValueError("agent_add needs the genome for its rank (the branch runner supplies 'genome')")
    slot = edit.get("slot")
    if slot is None:
        dead = jnp.flatnonzero(~agents.alive)
        if dead.shape[0] == 0:
            raise ValueError("agent_add found no dead agent slot to fill")
        slot = int(dead[0])
    elif not isinstance(slot, int) or not 0 <= slot < n or bool(agents.alive[slot]):
        raise ValueError(f"agent_add slot {slot!r} is not a dead slot")
    energy = max(0.0, float(edit.get("energy", (config or {}).get("INITIAL_ENERGY", 32.0))))
    params = jax.tree.map(lambda x, g: jnp.asarray(x).at[slot].set(jnp.asarray(g)), agents.genome_params, genome)
    upd = agents.replace(
        alive=agents.alive.at[slot].set(energy > 0.0),
        energy=agents.energy.at[slot].set(energy),
        pos_x=agents.pos_x.at[slot].set(px),
        pos_y=agents.pos_y.at[slot].set(py),
        genome_params=params,
    )
    if hasattr(upd, "age"):
        upd = upd.replace(age=upd.age.at[slot].set(0.0))
    for field in ("self_message", "other_message"):
        if hasattr(upd, field):
            upd = upd.replace(**{field: getattr(upd, field).at[slot].set(0.0)})
    return state.replace(agent_states=upd)
