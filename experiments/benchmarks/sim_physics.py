"""Time native rollouts or generations and optionally compare them with the historical JAX implementation."""

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells
from sim import native
from sim.cells import Config
from sim.chemistry import compile_catalog
from sim.fluids.flow import enable_flow
from sim.step import pass_rates_for_ticks, run_ticks

FIRST_SEED = 1000


def reference_info():
    """Identify the exact external code used for this comparison, including local edits."""
    root = Path(native.reference_module("step").__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"path": root, "sha256": digest.hexdigest()}


def stack(items):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *items)


def physics(args, chem, grid):
    worlds = [build_ecosystem_cells(grid, chem, FIRST_SEED + w) for w in range(args.worlds)]
    if args.fluid:
        worlds = [enable_flow(cells, chem) for cells in worlds]
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(FIRST_SEED, FIRST_SEED + args.worlds))
    rates = pass_rates_for_ticks(args.ticks)
    count = args.steps * args.ticks

    def build():
        return jax.vmap(lambda c, k: run_ticks(c, chem, k, 0, count, rates=rates))

    return (stack(worlds), keys), build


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
        states.append(init_world(config, chem, brain, jax.random.PRNGKey(seed), spawn, cells))
    groups = args.worlds // args.seeds
    genomes = random_population(brain, groups * args.agents, 0)

    def broadcast(genes):
        by_group = genes.reshape(groups, 1, args.agents, *genes.shape[1:])
        return jnp.broadcast_to(by_group, (groups, args.seeds, *by_group.shape[2:])).reshape(
            args.worlds, args.agents, *genes.shape[1:]
        )

    def build():
        def evaluate(state, genes):
            final, metrics = run_steps(state, genes, chem, brain, config, args.steps, rate_start_tick=0)
            return metrics["reward_delta"].sum(axis=0) + final.bodies.energy, final.tick

        def evolve(state, genes, key):
            score, ticks = jax.vmap(evaluate)(state, jax.tree.map(broadcast, genes))
            fitness = score.reshape(groups, args.seeds, args.agents).mean(axis=1).reshape(-1)
            children = evolve_population(genes, fitness, key, args.elites, 0.05, mutate_fn=mutate)
            return fitness, ticks, children

        return evolve

    return (stack(states), genomes, jax.random.PRNGKey(12345)), build


def difference(left, right, name):
    """Validate the contract and return the first change in values, if any."""
    first = None
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise ValueError(f"{name} changed the output structure")
    for (path, x), y in zip(jax.tree.leaves_with_path(left), jax.tree.leaves(right), strict=True):
        a, b = np.asarray(x), np.asarray(y)
        field = jax.tree_util.keystr(path)
        if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{name} unexpected shape, dtype or nonfinite value in {field}")
        if first is None and a.tobytes() != b.tobytes():
            raw = np.dtype(f"u{a.itemsize}")
            diff = a.view(raw) != b.view(raw)
            i = tuple(map(int, np.argwhere(diff)[0]))
            first = f"{name} {field}{i}: {a[i]} vs {b[i]}, {diff.sum()} differences"
    return first


def gpu_status():
    if jax.default_backend() != "gpu":
        return None
    query = "name,driver_version,temperature.gpu,power.draw,power.limit,clocks.sm,utilization.gpu"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv"], text=True).strip()


def build_info(binary):
    commands = binary.parent / "compile_commands.json"
    info = {"path": binary, "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    if commands.is_file():
        for row in json.loads(commands.read_text()):
            source = Path(row["file"]).name
            if source in ("simulation.cpp", "simulation.cu", "environment.cpp", "environment.cu", "ffi.cpp"):
                compiler = shlex.split(row["command"])[0]
                version = subprocess.check_output([compiler, "--version"], text=True).strip()
                info["/".join(Path(row["file"]).parts[-2:])] = {"command": row["command"], "version": version}
    return info


def save_inputs(inputs, path):
    leaves = jax.tree.leaves_with_path(inputs)
    arrays = {jax.tree_util.keystr(key): np.asarray(value) for key, value in leaves}
    np.savez(path, allow_pickle=False, **arrays)
    return {"path": path, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "leaves": len(arrays)}


def trace_counts(directory, names):
    """Count GPU activity inside each synchronized range, excluding duplicate host launch records."""
    path = max(Path(directory).rglob("*.trace.json.gz"), key=lambda p: p.stat().st_mtime_ns)
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    devices = {
        e["pid"] for e in events if e.get("name") == "process_name" and e["args"]["name"].startswith("/device:GPU:")
    }
    counts = {}
    for name in names:
        marker = next(e for e in events if e.get("name") == name and "dur" in e)
        start = marker["ts"]
        copies = {}
        kernels = 0
        for event in events:
            if event.get("pid") not in devices or not start <= event.get("ts", -1) < start + marker["dur"]:
                continue
            details = event.get("args", {})
            kernels += int("kernel_details" in details)
            if "memcpy_details" in details:
                match = re.search(r"\bsize:(\d+)", details["memcpy_details"])
                if not match:
                    raise ValueError("missing transfer size in GPU trace")
                key = event["name"]
                copies[key] = copies.get(key, 0) + int(match.group(1))
        if not kernels:
            raise ValueError(f"missing GPU kernel activity for {name}")
        counts[name] = {"kernels": kernels, "cuda_memcpy_bytes": copies}
    return counts


def check_replay(result, previous, name):
    if change := difference(result, previous, name):
        raise ValueError(f"Replay changed for {change}")


def check_outputs(args, outputs, initial, report):
    for name, result in outputs.items():
        if args.scope == "generation":
            np.testing.assert_array_equal(result[1], args.steps * args.ticks)
            report[name]["end_ticks"] = np.asarray(result[1]).tolist()
        elif np.array_equal(result.material, initial.material):
            raise ValueError(f"No material changes in {name} physics")
    if args.compare_jax:
        change = difference(outputs["jax"], outputs["native"], "JAX vs Sim")
        report["parity"] = change is None
        if change:
            report["first_difference"] = change
            print(f"Historical result differs. Timing Sim alone. {change}", flush=True)
            return ["native"]
    return list(outputs)


def run(args, report):
    chem = compile_catalog()
    workload = generation if args.scope == "generation" else physics
    inputs, build = workload(args, chem, Config(*args.grid))
    jax.block_until_ready(inputs)
    if args.scope == "generation":
        states, genomes, _ = inputs
        bodies = args.worlds * args.agents
        population = bodies // args.seeds
        report["population"] = population
        report["genome_bytes"] = sum(x.nbytes for x in jax.tree.leaves(genomes)) // population
        report["carry_bytes"] = sum(x.nbytes for x in jax.tree.leaves(states.brain_carry)) // bodies
    report["inputs"] = save_inputs(inputs, args.out.with_suffix(".inputs.npz"))
    names = ["jax", "native"] if args.compare_jax else ["native"]
    executables = {}
    outputs = {}
    for name in names:
        print(f"Compiling {name}", flush=True)
        start = time.monotonic()
        with native.reference() if name != "native" else contextlib.nullcontext():
            fn = build()
            lowered = jax.jit(fn).lower(*inputs)
            execute = lowered.compile()
        elapsed = time.monotonic() - start
        hlo = lowered.as_text()
        operations = ("sim_step", "bruh_observe") if args.scope == "generation" else ("sim_ticks",)
        if any((f"custom_call @{op}(" in hlo) != (name == "native") for op in operations):
            raise RuntimeError(f"wrong executable for {name}")
        executables[name] = execute
        stats = execute.memory_analysis()
        report[name] = {
            "compile_s": elapsed,
            "temp_bytes": stats.temp_size_in_bytes if stats else None,
            "output_bytes": stats.output_size_in_bytes if stats else None,
            "samples_ms": [],
            "allocations": [],
        }
        outputs[name] = jax.block_until_ready(execute(*inputs))
        for _ in range(args.warmup):
            check_replay(jax.block_until_ready(execute(*inputs)), outputs[name], name)
    names = check_outputs(args, outputs, inputs[0], report)
    if args.profile:
        with jax.profiler.trace(args.profile):
            for name in names:
                with jax.profiler.TraceAnnotation(name):
                    jax.block_until_ready(executables[name](*inputs))
        if jax.default_backend() == "gpu":
            report["trace"] = trace_counts(args.profile, names)
        return
    measure(args, report, names, executables, inputs, outputs)


def measure(args, report, names, executables, inputs, reference):
    """Alternate the order in each pair, synchronizing before recording a sample."""
    report["start_gpu"] = gpu_status()
    device = jax.devices()[0]
    for repetition in range(args.reps):
        order = names if repetition % 2 == 0 else names[::-1]
        report["order"].append(order)
        for name in order:
            execute = executables[name]
            before = device.memory_stats()
            with (
                jax.transfer_guard_host_to_device("disallow_explicit"),
                jax.transfer_guard_device_to_host("disallow_explicit"),
            ):
                start = time.monotonic_ns()
                result = jax.block_until_ready(execute(*inputs))
                elapsed = (time.monotonic_ns() - start) / 1e6
            if before is not None:
                after = device.memory_stats()
                report[name]["allocations"].append(after["num_allocs"] - before["num_allocs"])
            report[name]["samples_ms"].append(elapsed)
            check_replay(result, reference[name], name)
        if args.scope == "generation":
            report.setdefault("gpu_after_round", []).append(gpu_status())
    report["end_gpu"] = gpu_status()
    report["memory"] = jax.devices()[0].memory_stats()
    for name in names:
        samples = report[name]["samples_ms"]
        q1, median, q3 = statistics.quantiles(samples, method="inclusive")
        report[name].update(median_ms=median, iqr_ms=q3 - q1, range_ms=[min(samples), max(samples)])
        if args.scope == "generation":
            report[name]["generations_per_sec"] = 1000 / median
            report[name]["world_steps_per_sec"] = args.worlds * args.steps * 1000 / median
        print(f"{name} median {median:.3f} ms, IQR {q3 - q1:.3f} ms, range {min(samples):.3f}..{max(samples):.3f} ms")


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
    parser.add_argument("--compare-jax", action="store_true", help="Time the historical code only if its outputs match")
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
    if native._library is None:
        raise SystemExit("Build the Sim bindings before benchmarking")
    start = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "workload": vars(args),
        "first_seed": FIRST_SEED,
        "rates": pass_rates_for_ticks(args.ticks),
        "reference": reference_info() if args.compare_jax else None,
        "backend": jax.default_backend(),
        "device": jax.devices()[0].device_kind,
        "jax_version": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "x64": jax.config.x64_enabled,
        "partitionable": jax.config.jax_threefry_partitionable,
        "precision_flags": os.environ.get("XLA_FLAGS", ""),
        "platform": platform.platform(),
        "load": os.getloadavg(),
        "cores": os.cpu_count(),
        "order": [],
        "parity": None,
        "sample": "host wall ms including final wait, excludes setup, compilation, replay checks and warmup",
        "quartiles": "inclusive",
        "errors": [],
        "binary": build_info(Path(native._library._name)),
        "cpu": next(
            (
                line.split(":")[-1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", "runtime default"),
        "boundary": "Device-resident inputs and outputs. Transfer guards cover each synchronous sample.",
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
