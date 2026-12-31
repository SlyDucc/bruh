"""Exchange current frames, commands, observations and learning outcomes with Sim."""

from functools import cache
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter._buffers import Buffers
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies
from evolutionary_neural_networks.sim_adapter.agents.senses import SPATIAL_CHANNELS, sense_all
from evolutionary_neural_networks.sim_adapter.cells import Cells, FluidCells
from evolutionary_neural_networks.sim_adapter.fields import POSE_WIDTH
from evolutionary_neural_networks.tensors import tree_map


class Frame(NamedTuple):
    """The physical part of a world."""

    cells: Cells
    bodies: Bodies
    key: Tensor
    tick: Tensor
    step: Tensor


class Actions(NamedTuple):
    """One physical command per agent, with one explicit interaction choice."""

    motion: Tensor
    interaction: Tensor
    signal: Tensor


class Readings(NamedTuple):
    """The three inputs from bruh's sensor projection."""

    spatial: Tensor
    scalar: Tensor
    aim_features: Tensor


def reset(config, chem, key, spawn_pos=None, cells=None, tick=None) -> Frame:
    return Frame(
        *native.reset(
            config.grid.shape,
            chem,
            config.body,
            config.max_agents,
            key,
            spawn_pos,
            cells,
            tick,
            config.fluid_flow,
            season_ticks=config.season_ticks,
        )
    )


def observe(state, chem, body) -> Readings:
    return Readings(*sense_all(state.cells, state.bodies, chem, body))


def _request(state, actions, chem, body, rates=True, *, season_ticks=0):
    if not isinstance(actions, Actions):
        raise TypeError("expected Actions(motion, interaction, signal)")
    buf = Buffers(
        state.cells.material.shape,
        chem,
        isinstance(state.cells, FluidCells),
        state.bodies.pos.shape[-2],
        body,
        rates,
        season_ticks=season_ticks,
    )
    buf.cells(state.cells)
    buf.bodies(state.bodies)
    buf.clocks(state.key, state.tick, state.step)
    if state.bodies.pose is not None and actions.motion.shape[-1] == 7:
        actions = actions._replace(motion=actions.motion[..., :6])
    buf.actions(actions)
    return buf, Frame(buf.cells(), buf.bodies(), *buf.clocks())


def _clock(buf, tick):
    buf.add("rate_tick", buf.clock(tick), buf.batch, torch.int32)
    buf.workspace(1)


def step(state, actions: Actions, chem, config, rate_tick=None, *, heat=None) -> Frame:
    """Ask Sim for the next frame, omitting the data used only for training."""
    if heat is not None or state.bodies.pose is not None or chem.energy.ndim > 1 or chem.toxicity.ndim > 1:
        return step_with_metrics(state, actions, chem, config, rate_tick, snapshot=False, heat=heat)[0]
    if not 0 <= config.physics_ticks < 2**31:
        raise ValueError(f"invalid tick count {config.physics_ticks}")
    buf, after = _request(state, actions, chem, config.body, config.use_pass_rates, season_ticks=config.season_ticks)
    _clock(buf, state.tick if rate_tick is None else rate_tick)
    buf.call("step", config.physics_ticks)
    return after


@cache
def _markers(kinds, device):
    return torch.zeros(kinds, dtype=torch.float32, device=device), torch.arange(
        1, kinds + 1, dtype=torch.float32, device=device
    )


def _feedback(
    buf,
    chem,
    ticks,
    bodies,
    actions,
    after,
    *,
    actions_only=False,
    snapshot=False,
    record_events=False,
    bite_samples=None,
    legacy_cells=False,
    heat=None,
):
    if not 0 <= ticks < 2**31:
        raise ValueError(f"invalid tick count {ticks}")
    cost = buf.output("cost", buf.rows, torch.float32).zero_()
    food = buf.output("food", buf.rows, torch.float32).zero_()
    kinds = len(chem.names)
    for marker in _markers(kinds, buf.device):
        buf.add("marker", marker, (kinds,), torch.float32)
    key = buf.output("physics_key", (*buf.batch, 2), torch.int32) if actions_only else None
    resolved = (buf.cells(), buf.bodies(), cost) if snapshot else ()
    events = ()
    if record_events:
        types = (torch.bool, torch.bool, torch.int32, torch.int32, torch.int32, torch.uint8, torch.uint8)
        events = tuple(buf.output("event", buf.rows, dtype) for dtype in types)
    if heat is not None:
        buf.heat(heat)
    if bodies.pose is not None:
        shape = (*buf.rows, POSE_WIDTH)
        buf.add("pose", bodies.pose, shape, torch.float32)
        after = after._replace(bodies=after.bodies.replace(pose=buf.output("next pose", shape, torch.float32)))
        effort = actions.motion[..., 6] if actions.motion.shape[-1] == 7 else torch.ones_like(bodies.energy)
        buf.add("effort", effort, buf.rows, torch.float32)
        if resolved:
            saved = resolved[1].replace(pose=buf.output("snapshot pose", shape, torch.float32))
            resolved = (resolved[0], saved, cost)
    if bite_samples is not None:
        if not bite_samples.is_contiguous():
            raise ValueError("bite_samples must be contiguous for in-place recording")
        buf.add("bite_samples", bite_samples, (*buf.rows, SPATIAL_CHANNELS), torch.float32)
    # Keep the four-option native call compatible with recordings from the original cell model.
    flags = int(record_events) | (int(legacy_cells) << 1) | (int(heat is not None) << 2)
    if heat is not None and heat.effort is not None:
        flags |= 8
    buf.call("feedback", int(ticks), actions_only, snapshot, flags)
    return after, food, cost, ((*resolved, events) if events else resolved), key


def step_with_metrics(
    state,
    actions,
    chem,
    config,
    rate_tick=None,
    *,
    record_events=False,
    snapshot=True,
    bite_samples=None,
    legacy_cells=False,
    heat=None,
):
    """Capture costs and meals, replacing rows of bite_samples in place only for agents that consumed an item."""
    buf, after = _request(state, actions, chem, config.body, config.use_pass_rates, season_ticks=config.season_ticks)
    _clock(buf, state.tick if rate_tick is None else rate_tick)
    after, food, cost, resolved, _ = _feedback(
        buf,
        chem,
        config.physics_ticks,
        state.bodies,
        actions,
        after,
        snapshot=snapshot,
        record_events=record_events,
        bite_samples=bite_samples,
        legacy_cells=legacy_cells,
        heat=heat,
    )
    return after, food, cost, resolved


def act(cells, bodies, actions, chem, body_cfg, key, *, record_events=False, bite_samples=None):
    """Pause at the sandbox edit boundary after actions and before physics."""
    clock = key.new_zeros(key.shape[:-1])
    buf, after = _request(Frame(cells, bodies, key, clock, clock), actions, chem, body_cfg)
    _clock(buf, clock)
    after, food, cost, events, physics = _feedback(
        buf, chem, 0, bodies, actions, after, actions_only=True, record_events=record_events, bite_samples=bite_samples
    )
    return (after.cells, after.bodies, cost, *events), food, physics, after.key


def settle(bodies, cells, chem, body_cfg):
    """Resolve body effects after the sandbox advances the edited scene."""
    buf = Buffers(cells.material.shape, chem, isinstance(cells, FluidCells), bodies.pos.shape[-2], body_cfg)
    buf.cells(cells)
    cloned = tree_map(torch.clone, bodies)
    after = buf.bodies(cloned)
    buf.workspace(1)
    if cloned.pose is not None:
        pose = buf.add("pose", cloned.pose, (*buf.rows, POSE_WIDTH), torch.float32)
        after = after.replace(pose=pose)
    buf.call("feedback", -1)
    return after
