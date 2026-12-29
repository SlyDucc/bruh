"""Compare finished runs of one stage that differ only in brain and seed, and print a Markdown table.

Example: `python experiments/analysis/compare_brains.py runs/brains/* --metric final_holdout_memory_score`.
It refuses runs with other settings, uncommitted or other code, or another kind of device, because such a difference
can explain a score.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome
from evolutionary_neural_networks.brains.registry import make_brain, network_size
from evolutionary_neural_networks.tensors import tree_leaves

MAY_DIFFER = ("architecture", "inherit_decay", "residual_layers", "direct_readout", "seed", "out_dir")


def _numbers(tree) -> int:
    return sum(leaf.numel() for leaf in tree_leaves(tree))


def load_run(folder: Path, metric: str) -> dict:
    """Read the score, settings, and brain size of one finished run."""
    summary = json.loads((folder / "summary.json").read_text())
    if not isinstance(summary.get(metric), int | float):
        numeric = sorted(key for key, value in summary.items() if isinstance(value, int | float))
        raise ValueError(f"{folder} has no number {metric!r}; choices: {', '.join(numeric)}")
    manifest = summary["manifest"]
    if not manifest["commit"] or manifest["dirty"]:
        raise ValueError(f"{folder} did not run from committed code, so its code is unknown")
    genome, config, meta = load_genome(folder / "best_genome.npz")
    brain = make_brain(config)
    connections, hidden = network_size(genome, config.n_outputs)
    arguments = manifest["config"]["arguments"]
    layers = arguments.get("residual_layers")
    options = " --inherit-decay" if config.inherit_decay else ""
    if arguments.get("direct_readout"):
        options += " --direct-readout"
    elif layers is not None:
        flag = "--hidden-layers" if "GROW_HIDDEN_LAYERS" in manifest["config"].get("brain", {}) else "--residual-layers"
        options += f" {flag} {layers}"
    settings = {key: value for key, value in arguments.items() if key not in MAY_DIFFER}
    return {
        "folder": str(folder),
        "brain": config.architecture + options,
        "seed": summary["seed"],
        "score": float(summary[metric]),
        "hours": summary["elapsed_s"] / 3600,
        "genome": _numbers(genome),
        "connections": int(connections),
        "hidden": int(hidden),
        "state": _numbers(brain.initialize_carry(rng.key(0), None)),
        "settings": {
            **settings,
            "stage": meta["stage"],
            "commit": manifest["commit"],
            "device": sorted({device["kind"] for device in manifest["devices"]}),
        },
    }


def check_fair(runs: list[dict]) -> None:
    """Stop when two runs differ in more than brain and seed, or when the brains did not see the same seeds."""
    first = runs[0]
    for run in runs[1:]:
        names = first["settings"].keys() | run["settings"].keys()
        changed = sorted(n for n in names if first["settings"].get(n) != run["settings"].get(n))
        if changed:
            raise ValueError(f"{run['folder']} and {first['folder']} differ in {', '.join(changed)}")
    seeds = defaultdict(list)
    for run in runs:
        seeds[run["brain"]].append(run["seed"])
    if len({tuple(sorted(used)) for used in seeds.values()}) > 1 or any(len(set(s)) < len(s) for s in seeds.values()):
        raise ValueError(f"each brain needs one run for each of the same seeds, not {dict(seeds)}")


def table(runs: list[dict], metric: str) -> str:
    """Return one row for each brain: the score of each seed, then the size of its best genomes."""
    groups = defaultdict(list)
    for run in sorted(runs, key=lambda run: run["seed"]):
        groups[run["brain"]].append(run)
    lines = [
        f"| Brain | Mean {metric} | By seed | Genome numbers | Connections | Hidden | State numbers | Hours |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for brain, group in groups.items():
        mean = {key: np.mean([run[key] for run in group]) for key in ("score", "connections", "hidden", "hours")}
        by_seed = ", ".join(f"{run['seed']}: {run['score']:.3f}" for run in group)
        lines.append(
            f"| {brain} | {mean['score']:.3f} | {by_seed} | {group[0]['genome']} | {mean['connections']:.0f} "
            f"| {mean['hidden']:.0f} | {group[0]['state']} | {mean['hours']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="folders of finished runs")
    parser.add_argument("--metric", required=True, help="number in summary.json to compare")
    args = parser.parse_args(argv)
    runs = [load_run(folder, args.metric) for folder in args.runs]
    check_fair(runs)
    print(table(runs, args.metric))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
