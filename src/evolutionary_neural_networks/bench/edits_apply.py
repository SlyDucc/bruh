"""Applies validated branch edits to a world state."""

from __future__ import annotations

import dataclasses

from evolutionary_neural_networks.bench.edits_validate import (
    _agent,
    _cells,
    _check_cells,
    _index,
    _one_cell,
    validate_edit,
)


def _water_mask(terrain, jnp):
    """Cells that are water: move_cost at or above the water cost (land is 1). No water when there are no lakes."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    return terrain.move_cost >= WATER_MOVE_COST


@dataclasses.dataclass
class _ApplyCtx:
    jax: object
    jnp: object
    water: object
    terrain: object
    agents: object
    cell_px: float
    size: int
    genome: object

    def place(self, cell) -> tuple[float, float]:
        x, y = cell
        if bool(self.water[x, y]):
            raise ValueError(f"cell [{x}, {y}] is water; an agent cannot be placed there")
        return (x + 0.5) * self.cell_px, (y + 0.5) * self.cell_px


def _apply_food(state, edit, config, ctx):
    cells = _cells(edit)
    amounts = edit["amounts"] if "amounts" in edit else [edit["amount"]] * len(cells)
    max_per_cell = float((config or {}).get("FOOD_MAX_PER_CELL") or float(ctx.terrain.max_energy.reshape(-1)[0]))
    energy = ctx.terrain.energy_amt
    for (x, y), amount in zip(cells, amounts, strict=True):
        if bool(ctx.water[x, y]):
            continue  # no food on water
        energy = energy.at[x, y].set(ctx.jnp.clip(energy[x, y] + float(amount), 0.0, max_per_cell))
    return state.replace(terrain=ctx.terrain.replace(energy_amt=energy))


def _apply_erase(state, edit, config, ctx):
    target = edit.get("target", "both")
    energy, gain = ctx.terrain.energy_amt, ctx.terrain.energy_gain
    for x, y in _cells(edit):
        if target in ("food", "both"):
            energy = energy.at[x, y].set(0.0)
        if target in ("poison", "both"):
            gain = gain.at[x, y].set(0.0)
    return state.replace(terrain=ctx.terrain.replace(energy_amt=energy, energy_gain=gain))


def _apply_poison(state, edit, config, ctx):
    jnp = ctx.jnp
    terrain = ctx.terrain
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
    poison_cue = (
        (float(bits[2, 5]) if polarity >= 0 else float(bits[2, 4])) if cue_random else (2.0 if polarity >= 0 else 1.0)
    )
    cells = _cells(edit)
    default_amt = float((config or {}).get("FOOD_AMOUNT", 32.0))
    amounts = edit["amounts"] if "amounts" in edit else [edit.get("amount", default_amt)] * len(cells)
    max_per_cell = float((config or {}).get("FOOD_MAX_PER_CELL") or float(terrain.max_energy.reshape(-1)[0]))
    energy, gain = terrain.energy_amt, terrain.energy_gain
    for (x, y), amount in zip(cells, amounts, strict=True):
        if bool(ctx.water[x, y]):
            continue  # no poison on water
        base_amt = float(energy[x, y]) if float(gain[x, y]) == poison_cue else 0.0
        new = min(max(base_amt + float(amount), 0.0), max_per_cell)
        energy = energy.at[x, y].set(new)
        gain = gain.at[x, y].set(poison_cue if new > 1e-3 else 0.0)
    return state.replace(terrain=terrain.replace(energy_amt=energy, energy_gain=gain))


def _apply_water_land(state, edit, config, ctx):
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    terrain = ctx.terrain
    energy, gain, move = terrain.energy_amt, terrain.energy_gain, terrain.move_cost
    if edit["kind"] == "water":
        occupied = {
            (
                int(float(ctx.agents.pos_x[i]) // ctx.cell_px) % ctx.size,
                int(float(ctx.agents.pos_y[i]) // ctx.cell_px) % ctx.size,
            )
            for i in range(int(ctx.agents.alive.shape[0]))
            if bool(ctx.agents.alive[i])
        }
        for x, y in _cells(edit):
            if (x, y) in occupied:
                raise ValueError(f"cell [{x}, {y}] has an agent; water cannot be painted under an agent")
            move = move.at[x, y].set(WATER_MOVE_COST)
            energy = energy.at[x, y].set(0.0)
            gain = gain.at[x, y].set(0.0)
    else:
        for x, y in _cells(edit):
            if float(move[x, y]) >= WATER_MOVE_COST:
                move = move.at[x, y].set(1.0)
    return state.replace(terrain=terrain.replace(energy_amt=energy, energy_gain=gain, move_cost=move))


def _patch_active(state, config, kind):
    cfg_k = int((config or {}).get("FOOD_PATCHES", 0) or 0)
    bits = state.base_terrain.bits
    stored = float(bits[1, 1])
    active = cfg_k if stored == 0.0 else max(0, int(stored)) if stored > 0 else 0
    if stored == 0.0 and cfg_k <= 0:
        raise ValueError(f"{kind} edits need an arena with FOOD_PATCHES > 0 (pass the arena config)")
    return bits, active


def _finish_patch(state, bits):
    return state.replace(base_terrain=state.base_terrain.replace(bits=bits.at[1, 0].set(1.0)))


def _apply_patch_add(state, edit, config, ctx):
    bits, active = _patch_active(state, config, edit["kind"])
    if active >= int(bits.shape[1]) // 2:
        raise ValueError(f"patch_add found no free patch slot ({active} centers already on the row)")
    x, y = _one_cell(edit)
    bits = bits.at[0, 2 * active].set(float(x)).at[0, 2 * active + 1].set(float(y)).at[1, 1].set(float(active + 1))
    return _finish_patch(state, bits)


def _apply_patch_move(state, edit, config, ctx):
    bits, active = _patch_active(state, config, edit["kind"])
    idx = _index(edit, "patch")
    if idx >= active:
        raise ValueError(f"patch {idx} does not exist ({active} active patch centers)")
    x, y = _one_cell(edit)
    return _finish_patch(state, bits.at[0, 2 * idx].set(float(x)).at[0, 2 * idx + 1].set(float(y)))


def _apply_patch_delete(state, edit, config, ctx):
    bits, active = _patch_active(state, config, edit["kind"])
    idx = _index(edit, "patch")
    if idx >= active:
        raise ValueError(f"patch {idx} does not exist ({active} active patch centers)")
    last = active - 1
    if idx != last:
        lx, ly = float(bits[0, 2 * last]), float(bits[0, 2 * last + 1])
        bits = bits.at[0, 2 * idx].set(lx).at[0, 2 * idx + 1].set(ly)
    bits = bits.at[0, 2 * last].set(0.0).at[0, 2 * last + 1].set(0.0).at[1, 1].set(float(last) if last > 0 else -1.0)
    return _finish_patch(state, bits)


def _predator_bots(state, config, kind):
    bots = state.bot_states
    n_bots = int(bots.pos_x.shape[0])
    if n_bots == 0 or (config is not None and "PREDATORS" in config and not int(config.get("PREDATORS", 0) or 0) > 0):
        raise ValueError(f"{kind} edits need an arena with predators (PREDATORS > 0)")
    return bots, n_bots


def _predator_index(edit, bots, n_bots):
    idx = _index(edit, "predator")
    if idx >= n_bots:
        raise ValueError(f"predator {idx} does not exist (the world has {n_bots} predator slots)")
    return idx


def _apply_predator_delete(state, edit, config, ctx):
    bots, n_bots = _predator_bots(state, config, edit["kind"])
    idx = _predator_index(edit, bots, n_bots)
    upd = bots.replace(alive=bots.alive.at[idx].set(False), energy=bots.energy.at[idx].set(0.0))
    return state.replace(bot_states=upd)


def _apply_predator_move(state, edit, config, ctx):
    bots, n_bots = _predator_bots(state, config, edit["kind"])
    idx = _predator_index(edit, bots, n_bots)
    cx, cy = _one_cell(edit)  # predators may stand on water; bot movement is not water-blocked
    px, py = (cx + 0.5) * ctx.cell_px, (cy + 0.5) * ctx.cell_px
    upd = bots.replace(pos_x=bots.pos_x.at[idx].set(px), pos_y=bots.pos_y.at[idx].set(py))
    return state.replace(bot_states=upd)


def _apply_predator_add(state, edit, config, ctx):
    bots, n_bots = _predator_bots(state, config, edit["kind"])
    cx, cy = _one_cell(edit)  # predators may stand on water; bot movement is not water-blocked
    px, py = (cx + 0.5) * ctx.cell_px, (cy + 0.5) * ctx.cell_px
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


def _apply_rules(state, edit, config, ctx):
    changes = edit.get("changes") or {}
    if "cue_polarity" in changes:  # the other keys are consumed by the runner, as for ablation
        base = state.base_terrain
        return state.replace(base_terrain=base.replace(bits=base.bits.at[2, 0].set(float(changes["cue_polarity"]))))
    return state


def _agent_index(edit, agents):
    idx = _agent(edit)
    n = int(agents.alive.shape[0])
    if idx >= n:
        raise ValueError(f"agent {idx} does not exist (the world has {n} agent slots)")
    return idx


def _apply_agent_move(state, edit, config, ctx):
    idx = _agent_index(edit, ctx.agents)
    px, py = ctx.place(_one_cell(edit))
    moved = ctx.agents.replace(pos_x=ctx.agents.pos_x.at[idx].set(px), pos_y=ctx.agents.pos_y.at[idx].set(py))
    return state.replace(agent_states=moved)


def _apply_agent_delete(state, edit, config, ctx):
    idx = _agent_index(edit, ctx.agents)
    gone = ctx.agents.replace(alive=ctx.agents.alive.at[idx].set(False), energy=ctx.agents.energy.at[idx].set(0.0))
    return state.replace(agent_states=gone)


def _apply_agent_energy(state, edit, config, ctx):
    idx = _agent_index(edit, ctx.agents)
    energy = max(0.0, float(edit["energy"]))
    upd = ctx.agents.replace(energy=ctx.agents.energy.at[idx].set(energy))
    if energy == 0.0:
        upd = upd.replace(alive=upd.alive.at[idx].set(False))
    return state.replace(agent_states=upd)


def _apply_agent_add(state, edit, config, ctx):
    jax, jnp, agents = ctx.jax, ctx.jnp, ctx.agents
    n = int(agents.alive.shape[0])
    px, py = ctx.place(_one_cell(edit))  # placement first: an agent on water is invalid whatever the genome
    if ctx.genome is None:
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
    params = jax.tree.map(lambda x, g: jnp.asarray(x).at[slot].set(jnp.asarray(g)), agents.genome_params, ctx.genome)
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


_APPLIERS = {
    "food": _apply_food,
    "erase": _apply_erase,
    "poison": _apply_poison,
    "water": _apply_water_land,
    "land": _apply_water_land,
    "patch_move": _apply_patch_move,
    "patch_add": _apply_patch_add,
    "patch_delete": _apply_patch_delete,
    "predator_move": _apply_predator_move,
    "predator_add": _apply_predator_add,
    "predator_delete": _apply_predator_delete,
    "rules": _apply_rules,
    "agent_move": _apply_agent_move,
    "agent_delete": _apply_agent_delete,
    "agent_energy": _apply_agent_energy,
    "agent_add": _apply_agent_add,
}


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
    ctx = _ApplyCtx(
        jax=jax,
        jnp=jnp,
        water=_water_mask(state.terrain, jnp),
        terrain=state.terrain,
        agents=state.agent_states,
        cell_px=float((config or {}).get("CELL_SIZE", 16.0)),
        size=size,
        genome=genome,
    )
    return _APPLIERS[kind](state, edit, config, ctx)
