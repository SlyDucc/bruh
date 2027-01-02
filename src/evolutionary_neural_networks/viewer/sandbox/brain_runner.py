"""Runs the brains of the living sandbox agents, batched where possible."""

from __future__ import annotations

import logging

import torch

from evolutionary_neural_networks.brains.io import camera_bank
from evolutionary_neural_networks.scenarios.world.brain_io import brain_step, observations
from evolutionary_neural_networks.sim_adapter.agents.actions import n_actions_for
from evolutionary_neural_networks.sim_adapter.agents.camera import camera_features
from evolutionary_neural_networks.tensors import tree_map, tree_stack
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState, SlotBrain

logger = logging.getLogger(__name__)


def _capture_script(apply, args):
    """Replay a scripted controller's many small tensor operations in one CUDA submission."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fixed = tree_map(torch.clone, args)
        apply(*fixed)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        result = apply(*fixed)

    def replay(inputs):
        tree_map(torch.Tensor.copy_, fixed, inputs)
        graph.replay()
        # Slots must keep their own memory when another agent uses this controller.
        return tree_map(torch.clone, result)

    return replay


class SandboxBrainRunner:
    """Turn agent senses into action logits and update each slot's carry. Runs with the step lock held."""

    def __init__(self, state: SandboxState):
        self._state = state
        self._vmap_bad: set = set()
        self._scripts: dict = {}

    def _camera(self, living):
        state = self._state
        filters = None
        grid = False
        for index, slot in living.items():
            bank = camera_bank(slot.params, slot.carry)
            if bank is not None:
                grid = grid or slot.brain.config.camera_grid
                if filters is None:
                    filters = bank.new_zeros((state.capacity, *bank.shape))
                filters[index] = bank
        if filters is None:
            return None
        return camera_features(state.cells, state.bodies, state.chem, state.body_cfg, filters, grid=grid)

    def logits(self, alive, spatial, scalar, aim):
        """Run each kind of brain on its living rows, leaving dead slots with zero logits."""
        living = self._state.living_brains(alive)
        obs = observations((spatial, scalar, aim), self._state.last_reward, self._camera(living))
        groups: dict[tuple, dict[int, SlotBrain]] = {}
        for index, slot in living.items():
            layout = getattr(slot.brain, "config", None) if slot.kind == "genome" else None
            groups.setdefault((slot.kind, type(slot.brain), layout), {})[index] = slot
        logits = spatial.new_zeros((self._state.capacity, n_actions_for(self._state.body_cfg)))
        for key, group in groups.items():
            apply = brain_step(next(iter(group.values())).brain, self._state.body_cfg)
            if len(group) > 1 and key not in self._vmap_bad:
                try:
                    self._batch(apply, group, obs, logits)
                    continue
                except (ValueError, RuntimeError, TypeError):
                    # A custom brain may use an operation that does not support vmap.
                    logger.warning("batched brain step failed for %s; using the per-slot path", key, exc_info=True)
                    self._vmap_bad.add(key)
            for index, slot in group.items():
                row = tree_map(lambda x, i=index: x[i], obs)
                action, carry = self._single(apply, slot, row)
                logits[index] = action.logits
                self._state.update_carry(index, carry)
        return logits

    def _single(self, apply, slot, row):
        args = slot.params, slot.carry, row
        if not row.spatial.is_cuda or slot.kind == "genome":
            return apply(*args)
        key = slot.kind, self._state.body_cfg, row.camera is not None, row.camera_grid is not None
        with torch.cuda.device(row.spatial.device):
            if key not in self._scripts:
                self._scripts[key] = _capture_script(apply, args)
            return self._scripts[key](args)

    def _batch(self, apply, group, obs, logits):
        indices = torch.tensor(list(group), device=logits.device)
        params = tree_stack([slot.params for slot in group.values()])
        carry = tree_stack([slot.carry for slot in group.values()])
        actions, next_carry = torch.vmap(apply)(params, carry, tree_map(lambda x: x[indices], obs))
        logits[indices] = actions.logits
        for row, index in enumerate(group):
            self._state.update_carry(index, tree_map(lambda leaf, i=row: leaf[i], next_carry))
