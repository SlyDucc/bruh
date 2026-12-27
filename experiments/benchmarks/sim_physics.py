"""Time repeated Sim tick batches or full PyTorch generations and check every replay."""

import argparse
import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils._pytree import keystr, tree_flatten_with_path, tree_leaves_with_path

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves, tree_map, tree_stack
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

FIRST_SEED = 1000


def physics(args, chem, grid):
    worlds = [build_ecosystem_cells(grid, chem, FIRST_SEED + w) for w in range(args.worlds)]
    if args.fluid:
        worlds = [enable_flow(cells, chem) for cells in worlds]
    keys = torch.stack([rng.key(FIRST_SEED + w, device="cpu") for w in range(args.worlds)]).to(chem.state.device)
    rates = pass_rates_for_ticks(args.ticks)
    count = args.steps * args.ticks

    def execute(cells, keys):
        return run_ticks(cells, chem, keys, 0, count, rates=rates)

    return (tree_stack(worlds), keys), execute


def generation(args, chem, grid):
    config = WorldConfig(grid=grid, physics_ticks=args.ticks, max_agents=args.agents, fluid_flow=args.fluid)
    brain_cfg = matter_brain_config(architecture=args.architecture)
    brain = make_brain(brain_cfg)
    mutate = make_mutator(brain_cfg)
    states = []
    for w in range(args.worlds):
        seed = FIRST_SEED + w
        cells, spots = build_demo_cells(grid, chem, seed)
        if spots is None or len(spots) < args.agents:
            raise ValueError(f"not enough safe spawns in world {seed}")
        spawn = spots[np.linspace(0, len(spots) - 1, args.agents).round().astype(int)]
        states.append(init_world(config, chem, brain, rng.key(seed), spawn, cells))
    groups = args.worlds // args.seeds
    genomes = random_population(brain, groups * args.agents, 0)

    def broadcast(genes):
        by_group = genes.reshape(groups, 1, args.agents, *genes.shape[1:])
        return torch.broadcast_to(by_group, (groups, args.seeds, *by_group.shape[2:])).reshape(
            args.worlds, args.agents, *genes.shape[1:]
        )

    def evolve(state, genes, key):
        batch = tree_map(broadcast, genes)
        final, metrics = run_steps(state, batch, chem, brain, config, args.steps, rate_start_tick=0)
        score = metrics["reward_delta"].sum(dim=1) + final.bodies.energy
        fitness = score.reshape(groups, args.seeds, args.agents).mean(dim=1).reshape(-1)
        children = evolve_population(genes, fitness, key, args.elites, 0.05, mutate_fn=mutate)
        return fitness, final.tick, children

    return (tree_stack(states), genomes, rng.key(12345)), evolve


def _storage(value):
    """Preserve all bits in the archive, including tensors whose dtype NumPy lacks."""
    return as_numpy(value.view(torch.uint16) if value.dtype == torch.bfloat16 else value)


def check_replay(result, previous, name):
    actual, layout = tree_flatten_with_path(result)
    expected, previous_layout = tree_flatten_with_path(previous)
    if layout != previous_layout:
        raise ValueError(f"{name} changed the output structure")
    for (path, x), (_, y) in zip(actual, expected, strict=True):
        field = keystr(path)
        if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
            raise ValueError(f"{name} unexpected shape, dtype or device in {field}")
        x = x.detach().cpu()
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} nonfinite value in {field}")
        a, b = _storage(x), _storage(y)
        if a.tobytes() != b.tobytes():
            raw = np.dtype(f"u{a.itemsize}")
            diff = a.view(raw) != b.view(raw)
            i = tuple(map(int, np.argwhere(diff)[0]))
            raise ValueError(f"Replay changed for {name} {field}{i}: {a[i]} vs {b[i]}, {diff.sum()} differences")


def gpu_status():
    if torch.get_default_device().type != "cuda":
        return None
    query = "name,driver_version,temperature.gpu,power.draw,power.limit,clocks.sm,utilization.gpu"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv"], text=True).strip()


def build_info(binary):
    commands = binary.parent / "compile_commands.json"
    info = {"path": binary, "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    if commands.is_file():
        for row in json.loads(commands.read_text()):
            source = Path(row["file"])
            if source.suffix in {".cpp", ".cu"}:
                compiler = shlex.split(row["command"])[0]
                version = subprocess.check_output([compiler, "--version"], text=True).strip()
                info["/".join(source.parts[-2:])] = {"command": row["command"], "version": version}
    return info


def save_inputs(inputs, path):
    leaves = tree_leaves_with_path(inputs)
    arrays = {keystr(key): _storage(value) for key, value in leaves}
    np.savez(path, allow_pickle=False, **arrays)
    return {"path": path, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "leaves": len(arrays)}


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def profile(args, execute, inputs):
    """Export a trace of one full workload and report GPU kernel and transfer activity."""
    directory = Path(args.profile)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "native.trace.json"
    cuda = torch.device(args.device).type == "cuda"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler:
        with torch.profiler.record_function("native"):
            execute(*inputs)
            synchronize(args.device)
    profiler.export_chrome_trace(str(path))
    if not cuda:
        return {"path": path}
    events = json.loads(path.read_text())["traceEvents"]
    kernels = sum(event.get("cat") == "kernel" for event in events)
    if not kernels:
        raise ValueError("missing GPU kernel activity for native")
    copies = {}
    for event in events:
        if event.get("cat") == "gpu_memcpy":
            key = event["name"]
            copies[key] = copies.get(key, 0) + int(event["args"]["bytes"])
    return {"path": path, "native": {"kernels": kernels, "cuda_memcpy_bytes": copies}}


def run(args, report):
    chem = compile_catalog()
    workload = generation if args.scope == "generation" else physics
    inputs, execute = workload(args, chem, Config(*args.grid))
    if args.scope == "generation":
        states, genomes, _ = inputs
        bodies = args.worlds * args.agents
        population = bodies // args.seeds
        report["population"] = population
        report["genome_bytes"] = sum(x.nbytes for x in tree_leaves(genomes)) // population
        report["carry_bytes"] = sum(x.nbytes for x in tree_leaves(states.brain_carry)) // bodies
    report["inputs"] = save_inputs(inputs, args.out.with_suffix(".inputs.npz"))
    reference = execute(*inputs)
    report["native"] = {
        "output_bytes": sum(x.nbytes for x in tree_leaves(reference)),
        "samples_ms": [],
        "allocations": [],
    }
    if args.scope == "generation":
        ticks = as_numpy(reference[1])
        np.testing.assert_array_equal(ticks, args.steps * args.ticks)
        report["native"]["end_ticks"] = ticks.tolist()
    elif torch.equal(reference.material, inputs[0].material):
        raise ValueError("No material changes in native physics")
    for _ in range(args.warmup):
        check_replay(execute(*inputs), reference, "native")
    synchronize(args.device)
    if args.profile:
        report["trace"] = profile(args, execute, inputs)
        return
    measure(args, report, execute, inputs, reference)


def measure(args, report, execute, inputs, reference):
    """Time from the host call to final completion. Exclude checks and allocator queries."""
    cuda = torch.device(args.device).type == "cuda"
    native_report = report["native"]
    report["start_gpu"] = gpu_status()
    for _ in range(args.reps):
        if cuda:
            before = torch.cuda.memory_stats(args.device)["allocation.all.allocated"]
        start = time.monotonic_ns()
        result = execute(*inputs)
        synchronize(args.device)
        elapsed = (time.monotonic_ns() - start) / 1e6
        if cuda:
            after = torch.cuda.memory_stats(args.device)["allocation.all.allocated"]
            native_report["allocations"].append(after - before)
        native_report["samples_ms"].append(elapsed)
        check_replay(result, reference, "native")
        del result
        if args.scope == "generation":
            report.setdefault("gpu_after_round", []).append(gpu_status())
    report["end_gpu"] = gpu_status()
    report["memory"] = torch.cuda.memory_stats(args.device) if cuda else None
    samples = native_report["samples_ms"]
    q1, median, q3 = statistics.quantiles(samples, method="inclusive")
    native_report.update(median_ms=median, iqr_ms=q3 - q1, range_ms=[min(samples), max(samples)])
    if args.scope == "generation":
        native_report["generations_per_sec"] = 1000 / median
        native_report["world_steps_per_sec"] = args.worlds * args.steps * 1000 / median
    print(f"native median {median:.3f} ms, IQR {q3 - q1:.3f} ms, range {min(samples):.3f}..{max(samples):.3f} ms")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["generation", "physics"], default="physics")
    parser.add_argument("--architecture", choices=ARCHITECTURES, help="brain for --scope generation (default: growing)")
    parser.add_argument("--grid", type=int, nargs=3, default=[32, 16, 32])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--elites", type=int, default=8)
    parser.add_argument("--ticks", type=int, default=1)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--fluid", action="store_true")
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    parser.add_argument("--profile")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.worlds, args.agents, args.seeds, args.ticks, args.steps, args.warmup) < 1 or args.reps < 5:
        parser.error("positive sizes and at least five repetitions required")
    if args.scope == "generation":
        args.architecture = args.architecture or "growing"
        if args.worlds % args.seeds or not 0 < args.elites < args.worlds * args.agents // args.seeds:
            parser.error("require whole seed groups and a population larger than the elite count")
    elif args.architecture is not None:
        parser.error("--architecture requires --scope generation")
    return args


def main():
    args = parse_args()
    with torch.device(args.device):
        benchmark(args)


def benchmark(args):
    start = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings = native.replay_settings()
    backend = torch.device(args.device).type
    report = {
        "workload": vars(args),
        "first_seed": FIRST_SEED,
        "rates": pass_rates_for_ticks(args.ticks),
        "backend": backend,
        "device": torch.cuda.get_device_name(args.device) if backend == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "precision": torch.get_float32_matmul_precision(),
        "sim": settings,
        "platform": platform.platform(),
        "load": os.getloadavg(),
        "cores": os.cpu_count(),
        "sample": "host wall ms including final wait, excludes setup, replay checks and warmup",
        "quartiles": "inclusive",
        "errors": [],
        "binary": build_info(native.library_path()),
        "cpu": next(
            (
                line.split(":")[-1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", "runtime default"),
        "boundary": "All samples reuse the same initial tensors and keys.",
    }
    try:
        run(args, report)
    except Exception as error:
        report["errors"].append(str(error))
        raise
    finally:
        report["wall_s"] = time.monotonic() - start
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
