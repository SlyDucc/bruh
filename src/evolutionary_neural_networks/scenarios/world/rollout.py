"""Run a batch of worlds while keeping the time axis after the world axes (ADR 0012)."""

import os
import sysconfig
import warnings
from dataclasses import dataclass, replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import torch

from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack

from .brain_io import brain_actions, genomes_without_layer_fields, project_inputs, readout_actions
from .state import WorldConfig, WorldState
from .step import step_world

_BLOCK_STEPS = 2
_MIN_REPLAY_STEPS = 64
# Check only at block boundaries to avoid a host synchronization on each CUDA replay.
_EXTINCTION_INTERVAL = 64
_capture_lock = Lock()


@cache
def _can_compile_cuda() -> bool:
    if os.getenv("TORCH_COMPILE_DISABLE") == "1" or os.getenv("TORCHDYNAMO_DISABLE") == "1":
        return False
    includes = [sysconfig.get_path("include"), *os.getenv("CPATH", "").split(os.pathsep)]
    if find_spec("triton") is None or not any(p and (Path(p) / "Python.h").is_file() for p in includes):
        warnings.warn("CUDA brain compilation needs Triton and Python headers. Using eager PyTorch.", stacklevel=2)
        return False
    return True


@cache
def _projected_layout(config: BrainConfig) -> BrainConfig:
    return replace(config, residual_layers=0)


def _compile(function, **kwargs):
    options = {
        "emulate_precision_casts": True,
        "eager_numerics.division_rounding": True,
        "eager_numerics.disable_ftz": True,
    }
    return torch.compiler.compile(function, options=options, isolate_recompiles=True, **kwargs)


@cache
def cuda_kernel(function, *, fullgraph=True):
    """Fuse a tensor-only operation during the warm steps before CUDA graph capture."""
    return _compile(function, fullgraph=fullgraph) if _can_compile_cuda() else function


@cache
def _cuda_policy(config: BrainConfig, slots: int, masked: bool, split: bool):
    """Keep batch-size recompilations local to each growing brain layout and action mask mode."""
    if not split:
        return _compile(brain_actions)

    project = _compile(project_inputs)
    readout = _compile(readout_actions)

    def projected(brain, body, genomes, carry, obs, alive, can_act=None):
        fixed = genomes_without_layer_fields(genomes, alive)
        signals = project(brain, body, fixed, carry, obs, alive)
        signals = brain.mix_layers(genomes, signals)
        return readout(brain, body, fixed, carry, signals, alive, can_act)

    return projected


def growing_rollout_backend(device: torch.device) -> str:
    """Name the numerical path requested for batched growing brains in the replay record."""
    return "inductor" if device.type == "cuda" and _can_compile_cuda() else "eager"


def _growing(brain) -> bool:
    settings = getattr(brain, "config", None)
    return isinstance(settings, BrainConfig) and settings.architecture == "growing"


def rollout_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Use one policy for regular rollouts, paired worlds and the corresponding vision controls."""
    policy = brain_actions
    if alive.is_cuda and _growing(brain) and _can_compile_cuda():
        # Lifetime layer changes need the genome and the same per-agent traces in one call.
        split = (
            bool(brain.config.projection_width)
            and not brain.config.plastic_layers
            and "mix_layers" in vars(type(brain))
        )
        layout = _projected_layout(brain.config) if split else brain.config
        policy = _cuda_policy(layout, getattr(brain, "slots", 0), can_act is not None, split)
    return policy(brain, body, genomes, carry, obs, alive, can_act)


def _empty_metrics(state: WorldState) -> dict:
    worlds = (*state.tick.shape, 0)
    agents = (*worlds, state.bodies.alive.shape[-1])
    energy = state.bodies.energy
    return {
        "alive_count": state.tick.new_empty(worlds),
        "energy_mean": energy.new_empty(worlds),
        "health_mean": energy.new_empty(worlds),
        "reward_delta": energy.new_empty(agents),
        "food_eaten": energy.new_empty(agents),
        "food_energy_gain": energy.new_empty(agents),
        "alive": state.bodies.alive.new_empty(agents),
    }


def _can_replay(state: WorldState, genomes, brain, n_steps: int) -> bool:
    if n_steps < _MIN_REPLAY_STEPS or not state.tick.is_cuda or not state.tick.ndim or torch.compiler.is_compiling():
        return False
    if not vars(type(brain)).get("supports_cuda_graphs", False) or not _growing(brain):
        return False
    if not _can_compile_cuda():
        return False
    with torch.cuda.device(state.tick.device):
        if torch.cuda.is_current_stream_capturing():
            return False
    return all(
        isinstance(x, torch.Tensor) and x.device == state.tick.device and not x.requires_grad
        for x in tree_leaves((state, genomes))
    )


@dataclass
class _Capture:
    """Keep one graph alive so the allocator can reuse its pool on the same stream."""

    stream: torch.cuda.Stream
    previous: torch.cuda.CUDAGraph | None = None


@cache
def _capture(device: torch.device) -> _Capture:
    return _Capture(torch.cuda.Stream(device=device))


def _can_poll(state):
    # An enclosing graph cannot synchronize a device scalar with the host.
    if torch.compiler.is_compiling():
        return False
    if not state.tick.is_cuda:
        return True
    with torch.cuda.device(state.tick.device):
        return not torch.cuda.is_current_stream_capturing()


def _extinct(state, steps, limit):
    return steps < limit and steps % _EXTINCTION_INTERVAL == 0 and not state.bodies.alive.any()


def _replay_blocks(state: WorldState, n_steps: int, block, stop_on_extinction: bool) -> tuple[WorldState, dict]:
    """Warm up on real steps, then reuse their private output buffers for every complete block."""
    blocks, tail = divmod(n_steps, _BLOCK_STEPS)
    caller = torch.cuda.current_stream()
    capture = _capture(state.tick.device)
    stream = capture.stream
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            fixed, first = block(state, _BLOCK_STEPS)
            graph = torch.cuda.CUDAGraph()
            pool = capture.previous.pool() if capture.previous is not None else None
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                after, metrics = block(fixed, _BLOCK_STEPS)
                tree_map(torch.Tensor.copy_, fixed, after)
            finally:
                graph.capture_end()
            capture.previous = graph

            history = [first]
            for _ in range(blocks - 1):
                graph.replay()
                history.append(tree_map(torch.clone, metrics))
                if stop_on_extinction and _extinct(fixed, len(history) * _BLOCK_STEPS, n_steps):
                    break
            else:
                if tail:
                    fixed, last = block(fixed, tail)
                    history.append(last)
            result = fixed, tree_map(lambda *xs: torch.cat(xs, dim=state.tick.ndim), *history)
            for tensor in tree_leaves(result):
                tensor.record_stream(caller)
            return result
    finally:
        caller.wait_stream(stream)


def run_steps(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    n_steps: int,
    rate_start_tick=None,
    *,
    transition=step_world,
    stop_on_extinction: bool = False,
) -> tuple[WorldState, dict]:
    """Return the final state and metrics shaped `(..., steps)` or `(..., steps, agents)`.

    An explicit signed 32-bit clock controls pass rates independently of each world's physical tick.
    With `stop_on_extinction`, return the played prefix at a check with no survivors in the entire batch.
    Use this only when later changes to the empty worlds cannot affect any result.
    An enclosing compilation or CUDA graph capture keeps the full horizon.
    """
    if n_steps <= 0:
        return state, _empty_metrics(state)

    schedule = None
    if rate_start_tick is not None:
        schedule = torch.as_tensor(rate_start_tick, device=state.tick.device).to(torch.int32, copy=True)

    def block(current: WorldState, steps: int, check=False) -> tuple[WorldState, dict]:
        history = []
        for _ in range(steps):
            current, metrics = transition(
                current, genomes, chem, brain, config, rate_tick=schedule, policy=rollout_actions
            )
            history.append(metrics)
            if schedule is not None:
                schedule.add_(config.physics_ticks)
            if check and _extinct(current, len(history), steps):
                break
        return current, tree_stack(history, dim=current.tick.ndim)

    if _can_replay(state, genomes, brain, n_steps):
        # Initial genomes have broadcast fields. Match evolved strides before the policy compiles.
        genomes = tree_map(torch.Tensor.contiguous, genomes)
        with torch.cuda.device(state.tick.device), _capture_lock:
            return _replay_blocks(state, n_steps, block, stop_on_extinction)
    return block(state, n_steps, check=stop_on_extinction and _can_poll(state))
