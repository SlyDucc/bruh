"""Validates branch edit dictionaries against the edit kinds."""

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


def _v_food(edit, config, size):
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


def _v_erase(edit, config, size):
    _check_cells(_cells(edit), size)
    if edit.get("target", "both") not in ("food", "poison", "both"):
        raise ValueError(f"erase target must be 'food', 'poison' or 'both', not {edit.get('target')!r}")


def _v_agent(edit, config, size):
    _agent(edit)
    if edit["kind"] == "agent_move":
        _check_cells([_one_cell(edit)], size)
    if edit["kind"] == "agent_energy":
        if "energy" not in edit:
            raise ValueError("agent_energy edit needs 'energy'")
        _number(edit["energy"], "energy")


def _v_agent_add(edit, config, size):
    _check_cells([_one_cell(edit)], size)
    rank = edit.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        raise ValueError(f"agent_add edit needs a non-negative integer genome 'rank', not {rank!r}")
    if "energy" in edit:
        _number(edit["energy"], "energy")


def _v_poison(edit, config, size):
    cells = _cells(edit)
    _check_cells(cells, size)
    if config is not None and not config.get("FOOD_CUES"):
        raise ValueError("poison edits need a FOOD_CUES arena")
    if "amounts" in edit and (not isinstance(edit["amounts"], (list, tuple)) or len(edit["amounts"]) != len(cells)):
        raise ValueError("'amounts' must have one amount per cell")


def _v_cells(edit, config, size):
    _check_cells(_cells(edit), size)


def _v_patch(edit, config, size):
    kind = edit["kind"]
    if config is not None and not int(config.get("FOOD_PATCHES", 0) or 0) > 0:
        raise ValueError(f"{kind} edits need an arena with FOOD_PATCHES > 0")
    if kind in ("patch_move", "patch_delete"):
        _index(edit, "patch")
    if kind in ("patch_move", "patch_add"):
        _check_cells([_one_cell(edit)], size)


def _v_predator(edit, config, size):
    kind = edit["kind"]
    if config is not None and not int(config.get("PREDATORS", 0) or 0) > 0:
        raise ValueError(f"{kind} edits need an arena with predators (PREDATORS > 0)")
    if kind in ("predator_move", "predator_delete"):
        _index(edit, "predator")
    if kind in ("predator_move", "predator_add"):
        _check_cells([_one_cell(edit)], size)


def _v_rules(edit, config, size):
    _validate_rules(edit, config)


def _v_ablation(edit, config, size):
    if edit.get("messages", "off") not in ("zero", "shuffle", "off"):
        raise ValueError(f"ablation messages must be 'zero', 'shuffle' or 'off', not {edit.get('messages')!r}")


_VALIDATORS = {
    "food": _v_food,
    "erase": _v_erase,
    "agent_move": _v_agent,
    "agent_delete": _v_agent,
    "agent_energy": _v_agent,
    "agent_add": _v_agent_add,
    "poison": _v_poison,
    "water": _v_cells,
    "land": _v_cells,
    "patch_move": _v_patch,
    "patch_add": _v_patch,
    "patch_delete": _v_patch,
    "predator_move": _v_predator,
    "predator_add": _v_predator,
    "predator_delete": _v_predator,
    "rules": _v_rules,
    "ablation": _v_ablation,
}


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
    _VALIDATORS[kind](edit, config, size)
    return out
