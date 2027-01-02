"""Run a batch of worlds while keeping the time axis after the world axes (ADR 0012)."""

import os
import sysconfig
import warnings
from collections.abc import Callable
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
def cuda_kernel(function, *, fullgraph=True, dynamic=None):
    """Fuse a tensor-only operation during the warm steps before CUDA graph capture."""
    return _compile(function, fullgraph=fullgraph, dynamic=dynamic) if _can_compile_cuda() else function


def kernel_for(tensor, function):
    """Fuse CUDA tensor operations once, including when a larger compiled function calls them."""
    return cuda_kernel(function) if tensor.is_cuda and not torch.compiler.is_compiling() else function


@cache
def _cuda_policy(config: BrainConfig, slots: int, masked: bool, split: bool):
    """Keep batch-size recompilations local to each growing brain layout and action mask mode."""
    if not split:
        return _compile(brain_actions)

    project = _compile(project_inputs)
    readout = _compile(readout_actions)

    def projected(brain, body, genomes, carry, obs, alive, can_act=None):
        fixed = genomes_without_layer_fields(genomes, alive)
        shared = fixed.pop("shared_projection", None)
        signals = project(brain, body, fixed, carry, obs, alive)
        if shared is None:
            signals = brain.mix_layers(genomes, signals)
        else:
            signals["pre"] = shared.apply(signals["pre"], fixed["input_bias"])
        return readout(brain, body, fixed, carry, signals, alive, can_act)

    return projected


def growing_rollout_backend(device: torch.device) -> str:
    """Name the numerical path requested for batched growing brains in the replay record."""
    return "inductor" if device.type == "cuda" and _can_compile_cuda() else "eager"


def _growing(brain) -> bool:
    settings = getattr(brain, "config", None)
    return isinstance(settings, BrainConfig) and settings.architecture == "growing"


def _split_projection(brain):
    return bool(brain.config.projection_width) and not brain.config.plastic_layers and "mix_layers" in vars(type(brain))


def can_share_projection(brain, device):
    """Input-specific learning rules also need the winning column of each body's weighted input."""
    return device.type == "cuda" and _split_projection(brain) and not brain.config.input_rules and _can_compile_cuda()


def rollout_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Use one policy for regular rollouts, paired worlds and the corresponding vision controls."""
    policy = brain_actions
    if alive.is_cuda and _growing(brain) and _can_compile_cuda():
        # Lifetime layer changes need the genome and the same per-agent traces in one call.
        split = _split_projection(brain)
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
def _capture(device: torch.device, index: int) -> _Capture:
    """Cache an independent stream and pool at each position in the group."""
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


@dataclass(frozen=True)
class Rollout:
    """One independent world batch, with its own step clock, termination decision and brain state."""

    state: WorldState
    genomes: dict | torch.Tensor
    chem: Chemistry
    brain: object
    config: WorldConfig
    n_steps: int
    rate_start_tick: int | torch.Tensor | None = None
    transition: Callable = step_world
    stop_on_extinction: bool = False

    def can_replay(self):
        return _can_replay(self.state, self.genomes, self.brain, self.n_steps)

    def block(self, genomes):
        schedule = None
        if self.rate_start_tick is not None:
            schedule = torch.as_tensor(self.rate_start_tick, device=self.state.tick.device).to(torch.int32, copy=True)

        def play(current, steps, check=False):
            history = []
            for _ in range(steps):
                current, metrics = self.transition(
                    current, genomes, self.chem, self.brain, self.config, rate_tick=schedule, policy=rollout_actions
                )
                history.append(metrics)
                if schedule is not None:
                    schedule.add_(self.config.physics_ticks)
                if check and _extinct(current, len(history), steps):
                    break
            return current, tree_stack(history, dim=current.tick.ndim)

        return play


class _Replay:
    """Use real steps to warm up and keep the inputs and graph alive on their own stream."""

    def __init__(self, request, capture):
        self.stream = capture.stream
        self.request = request
        # Initial genomes have broadcast fields. Match evolved strides before the policy compiles.
        self.block = request.block(tree_map(torch.Tensor.contiguous, request.genomes))
        self.fixed, first = self.block(request.state, _BLOCK_STEPS)
        self.history = [first]
        self.graph = torch.cuda.CUDAGraph()
        pool = capture.previous.pool() if capture.previous is not None else None
        self.graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            after, self.metrics = self.block(self.fixed, _BLOCK_STEPS)
            tree_map(torch.Tensor.copy_, self.fixed, after)
        finally:
            self.graph.capture_end()
        capture.previous = self.graph

    def enqueue(self):
        # Submit each independent stream's work before checking for survivors on any of them.
        for _ in range(len(self.history), self.request.n_steps // _BLOCK_STEPS):
            self.graph.replay()
            self.history.append(tree_map(torch.clone, self.metrics))
            if len(self.history) * _BLOCK_STEPS % _EXTINCTION_INTERVAL == 0:
                break

    def complete(self):
        steps = len(self.history) * _BLOCK_STEPS
        if self.request.stop_on_extinction and _extinct(self.fixed, steps, self.request.n_steps):
            return True
        remaining = self.request.n_steps - steps
        if remaining >= _BLOCK_STEPS:
            return False
        if remaining:
            self.fixed, last = self.block(self.fixed, remaining)
            self.history.append(last)
        return True

    def result(self, caller):
        data = tree_map(lambda *xs: torch.cat(xs, dim=self.fixed.tick.ndim), *self.history)
        for tensor in tree_leaves((self.fixed, data)):
            tensor.record_stream(caller)
        return self.fixed, data


def _advance(replays):
    active = replays
    while active:
        for replay in active:
            with torch.cuda.stream(replay.stream):
                replay.enqueue()
        pending = []
        for replay in active:
            with torch.cuda.stream(replay.stream):
                if not replay.complete():
                    pending.append(replay)
        active = pending


def _replay_batches(requests: list[Rollout]):
    device = requests[0].state.tick.device
    with torch.cuda.device(device), _capture_lock:
        caller = torch.cuda.current_stream()
        # Reusing one graph pool across concurrent replays would let them overwrite each other's buffers.
        captures = [_capture(device, i) for i in range(len(requests))]
        replays = []
        try:
            for request, capture in zip(requests, captures, strict=True):
                capture.stream.wait_stream(caller)
                with torch.cuda.stream(capture.stream):
                    replays.append(_Replay(request, capture))
            _advance(replays)
            results = []
            for replay in replays:
                with torch.cuda.stream(replay.stream):
                    results.append(replay.result(caller))
            return results
        finally:
            for capture in captures:
                caller.wait_stream(capture.stream)


def _single(request: Rollout):
    if request.n_steps <= 0:
        return request.state, _empty_metrics(request.state)
    if request.can_replay():
        return _replay_batches([request])[0]
    play = request.block(request.genomes)
    check = request.stop_on_extinction and _can_poll(request.state)
    return play(request.state, request.n_steps, check=check)


def run_batches(requests: list[Rollout]):
    """Run independent batches in input order. Overlap eligible CUDA graphs on the same device."""
    if len(requests) > 1:
        device = requests[0].state.tick.device
        if all(r.state.tick.device == device and r.can_replay() for r in requests):
            return _replay_batches(requests)
    return [_single(r) for r in requests]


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
    request = Rollout(state, genomes, chem, brain, config, n_steps, rate_start_tick, transition, stop_on_extinction)
    return _single(request)
