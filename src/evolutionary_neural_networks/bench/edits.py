"""Pure edit functions for arena branches (ADR 0008 section 6, slice 1).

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

Kinds (slice 1):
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

Invariants kept here: no negative food, no food above ``FOOD_MAX_PER_CELL``, no food on water, no agent
placed on water. Unknown kinds and malformed edits raise ``ValueError``.
"""

from __future__ import annotations

import copy

KINDS = frozenset({"food", "erase", "agent_move", "agent_delete", "agent_energy", "agent_add", "ablation"})
_AGENT_KINDS = frozenset({"agent_move", "agent_delete", "agent_energy"})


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
        _cells(edit) if kind in ("food", "erase") else [_one_cell(edit)] if kind in ("agent_move", "agent_add") else [],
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
