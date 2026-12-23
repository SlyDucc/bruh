"""Count the GPU launches of a Stage 1 step from its compiled GPU program, on a computer without a GPU."""

import re
from pathlib import Path

import jax
from check_stage1 import BUDGET, check, inputs, stage1_world
from jax.experimental import topologies
from jax.sharding import make_single_device_sharding

from evolutionary_neural_networks.matter.step import pass_rates_for_ticks, rate_cycle_period
from evolutionary_neural_networks.matter.world import run_steps

HERE = Path(__file__).resolve().parent
# These instructions only name or view memory. Every other instruction starts work on the GPU.
FREE = {"parameter", "constant", "tuple", "get-tuple-element", "bitcast", "after-all"}


def computations(hlo: str) -> tuple[dict[str, list[str]], str]:
    """Return the instruction lines of each computation in the module text, and the name of the entry."""
    found, name, entry = {}, "", ""
    for line in hlo.splitlines():
        if header := re.match(r"(ENTRY )?%?([\w.\-]+) .*\{$", line):
            name = header[2]
            found[name] = []
            entry = name if header[1] else entry
        elif line.startswith(" ") and " = " in line:
            found[name].append(line)
    return found, entry


def launches(found: dict[str, list[str]], name: str) -> int:
    """Return the kernels, copies and library calls that one run of a computation starts.

    A loop counts its body once for each trip. A branch counts its longest side.
    """
    total = 0
    for line in found[name]:
        op = re.search(r"[\])}] ([a-z][\w\-]*)\(", line)[1]
        if op in FREE:
            continue
        if op == "while":
            trips = re.search(r'known_trip_count":\{"n":"(\d+)"', line)
            if trips is None:
                raise ValueError(f"A loop without a fixed trip count has no fixed cost: {line.strip()[:120]}")
            total += int(trips[1]) * launches(found, re.search(r"body=%?([\w.\-]+)", line)[1])
        elif op == "call":
            total += launches(found, re.search(r"to_apply=%?([\w.\-]+)", line)[1])
        elif op == "conditional":
            sides = re.search(r"branch_computations=\{(.*?)\}", line)
            sides = sides[1].split(", ") if sides else re.findall(r"(?:true|false)_computation=(%?[\w.\-]+)", line)
            total += 1 + max(launches(found, side.lstrip("%")) for side in sides)
        else:
            total += 1
    return total


def compile_for_gpu(fn, *args) -> str:
    """Return the optimized GPU program of `fn` as text. The A100 description replaces the device."""
    target = (HERE / "a100.txtpb").read_text()
    device = topologies.get_topology_desc("a100", "cuda", topology="1x1x1", target_config=target).devices[0]
    placed = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=make_single_device_sharding(device)), args
    )
    return jax.jit(fn).lower(*placed).compile().as_text()


def main():
    args, cfg, chem, brain = stage1_world()
    worlds = BUDGET["holdout"]["worlds_per_launch"]
    batch = jax.tree.map(lambda x: jax.ShapeDtypeStruct((worlds, *x.shape), x.dtype), inputs(cfg, chem, brain))
    # The slower passes skip steps, so only a whole cycle of the pass rates shows the mean step.
    steps = rate_cycle_period(pass_rates_for_ticks(args.physics_ticks))
    run = jax.vmap(lambda state, genomes: run_steps(state, genomes, chem, brain, cfg, steps, rate_start_tick=0))
    check("gpu", launches_per_step=launches(*computations(compile_for_gpu(run, *batch))) / steps)


if __name__ == "__main__":
    main()
