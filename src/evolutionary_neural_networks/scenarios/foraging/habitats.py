"""Compare grid sizes, seasonal cycles or habitats by resampling the same seeds across all controls."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from evolutionary_neural_networks.scenarios.environments import ENVIRONMENTS
from evolutionary_neural_networks.scenarios.foraging import compare, paired
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem
from evolutionary_neural_networks.scenarios.foraging.evolve import settings

AXES = ("habitat", "grid", "season-steps")


def _policies(manifest, arguments):
    paths = {name: arguments[name] for name in ("start", "partner", "baseline") if arguments[name] is not None}
    if "policy_sha256" not in manifest:
        return "paths", paths
    hashes = manifest["policy_sha256"]
    if hashes.keys() != paths.keys():
        raise ValueError("Checkpoint hashes must cover each selected policy")
    for files in hashes.values():
        if set(files) != {"body.npz", "values.npz"} or any(len(bytes.fromhex(h)) != 32 for h in files.values()):
            raise ValueError("Expected both checkpoint SHA-256 digests")
    return "sha256", hashes


def _read_run(path, vary):
    manifest = json.loads((path / "manifest.json").read_text())
    config = manifest["config"]
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(encoded.encode()).hexdigest() != manifest["config_sha256"]:
        raise ValueError(f"{path}: configuration hash mismatch")
    arguments = config["arguments"]
    habitat = arguments["habitat"]
    if habitat not in ENVIRONMENTS:
        raise ValueError(f"{path}: expected one known habitat")
    identity, policies = _policies(manifest, arguments)
    field = vary.replace("-", "_")
    excluded = {field, "out", "start", "partner", "baseline"}
    common = {key: value for key, value in arguments.items() if key not in excluded}
    keys = ("commit", "dirty", "replay", "python_version", "numpy_version", "torch_version")
    source = {key: manifest[key] for key in keys}
    shared = dict(
        arguments=common, source=source, brain=config["brain"], checkpoint_identity=identity, policies=policies
    )
    value = arguments[field]
    name = "x".join(map(str, value)) if vary == "grid" else str(value)
    return name, value, shared, json.loads((path / "summary.json").read_text())


def _check_index(path, expected):
    with np.load(path / "pairing.npz") as index:
        if set(index.files) != expected.keys():
            raise ValueError(f"{path}: unexpected pairing fields")
        for key, values in expected.items():
            saved = index[key]
            if saved.dtype != values.dtype or not np.array_equal(saved, values):
                raise ValueError(f"{path}: different pairing in {key}")


def _modes(summary, args, policies):
    modes = {"live"}
    if "baseline" in policies:
        modes.add("baseline")
    if getattr(args, "policies_only", False):
        if args.mismatched or args.replies:
            raise ValueError("--policies-only cannot be combined with --mismatched or --replies")
        return sorted(modes)
    if "deaf" in summary["scores"] or "partner" in policies or args.mismatched or args.replies:
        modes.update(("deaf", "mute", "reverse", "invert"))
    if args.mismatched:
        modes.add("mismatched")
    if args.replies:
        modes.add("miss_reply")
    if modes == {"live"}:
        raise ValueError("A comparison without controls requires --policies-only")
    return sorted(modes)


def _check_contrasts(path, samples, saved):
    # Shuffling a control's rows can preserve every mean but change the paired intervals.
    for mode, changes in saved.items():
        expected = paired.difference(samples["live"], samples[mode])
        if changes.keys() != expected.keys():
            raise ValueError(f"{path}: missing or unexpected paired measures for {mode}")
        for metric, result in expected.items():
            for key in ("delta", "ci95"):
                actual = np.asarray(changes[metric][key])
                target = np.asarray(result[key])
                if actual.shape != target.shape or not np.allclose(actual, target, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"{path}: paired {key} disagrees with {mode} scores for {metric}")


def _samples(path, summary, env, modes, seeds, draws):
    layout = dict(
        habitat=summary["habitat"],
        spawn=summary["spawn"],
        grid=tuple(summary.get("grid", CONFIG.grid.shape)),
        season_steps=summary.get("season_steps", 0),
    )
    if layout != env.layout or summary["density"] != env.density:
        raise ValueError(f"{path}: summary disagrees with comparison settings")
    if set(summary["scores"]) != set(modes) or set(summary["live_minus"]) != set(modes) - {"live"}:
        raise ValueError(f"{path}: missing or unexpected control in summary")
    samples = {}
    hashes = summary.get("scores_sha256")
    if hashes is not None and set(hashes) != set(modes):
        raise ValueError(f"{path}: missing or unexpected control in score hashes")
    for mode in modes:
        file = path / mode / "scores.npz"
        if hashes is not None and hashes[mode] != hashlib.sha256(file.read_bytes()).hexdigest():
            raise ValueError(f"{path}: {mode} score file changed")
        with np.load(file) as scores:
            estimates = paired.estimates(scores, env, seeds, draws)
        saved = summary["scores"][mode]
        for metric, values in estimates.items():
            if not np.isclose(values[0], saved[metric], rtol=1e-10, atol=1e-12):
                raise ValueError(f"{path}: {mode} scores disagree with summary for {metric}")
        samples[mode] = estimates
    _check_contrasts(path, samples, summary["live_minus"])
    return samples


def _average(groups):
    # The first value is observed. Every later index uses the same resampled worlds across habitats.
    reference = next(iter(groups.values()))
    mean = {}
    for mode, metrics in reference.items():
        if any(group.keys() != reference.keys() or group[mode].keys() != metrics.keys() for group in groups.values()):
            raise ValueError("Different controls or measures across habitats")
        mean[mode] = {key: np.mean([group[mode][key] for group in groups.values()], axis=0) for key in metrics}
    return mean


def _scores(samples):
    point = {mode: {key: float(v[0]) for key, v in estimates.items()} for mode, estimates in samples.items()}
    changes = {mode: paired.difference(samples["live"], values) for mode, values in samples.items() if mode != "live"}
    return dict(scores=point, live_minus=changes)


def _effect(samples, mode):
    control = samples[mode]
    return {key: values - control[key] for key, values in samples["live"].items() if key in control}


def _changes(group, reference):
    effects = {
        mode: paired.difference(_effect(group, mode), _effect(reference, mode)) for mode in group if mode != "live"
    }
    return dict(live=paired.difference(group["live"], reference["live"]), live_minus=effects)


def _summarize(groups, vary="habitat"):
    mean = _average(groups)
    reference = next(iter(groups))
    changes = {name: _changes(group, groups[reference]) for name, group in groups.items() if name != reference}
    by = "by_habitat" if vary == "habitat" else "by_setting"
    return {
        "mean": _scores(mean),
        by: {name: _scores(group) for name, group in groups.items()},
        "vs_reference": changes,
    }


def _same_layout(runs, level, index):
    """Changing daylight must leave both starting positions and all materials in place."""
    reference = None
    checked = True
    for path, _, _ in runs.values():
        with np.load(path / level / "live" / "foraging-replay.npz") as saved:
            if not np.array_equal(saved["world_seeds"], index["seeds"]) or not np.array_equal(
                saved["world_keys"], index["keys"]
            ):
                raise ValueError(f"{path}: recording order or reset keys differ")
            if "layout_sha256" not in saved.files:
                checked = False
                continue
            digest = saved["layout_sha256"]
            if digest.shape != (len(index["seeds"]), 32) or digest.dtype != np.uint8:
                raise ValueError(f"{path}: invalid layout digest")
            if reference is not None and not np.array_equal(digest, reference):
                raise ValueError(f"{path}: seasonal comparison has different starting layouts")
            reference = digest
    return checked


def _scenario(args, density, vary, value):
    layout: dict[str, Any] = dict(
        grid=getattr(args, "grid", CONFIG.grid.shape),
        habitat=getattr(args, "habitat", None),
        season_steps=getattr(args, "season_steps", 0),
    )
    layout[vary.replace("-", "_")] = value
    return Ecosystem(args.steps, args.interval, density, spawn=args.spawn, **layout)


def report(paths, *, vary="habitat"):
    """Combine matched comparisons. The first directory is the reference for paired changes."""
    if vary not in AXES:
        raise ValueError(f"Unknown comparison setting {vary!r}")
    if len(paths) < 2:
        raise ValueError("Supply at least two comparison directories")
    runs = {}
    records = [_read_run(path, vary) for path in paths]
    reference, _, shared, first = records[0]
    args = argparse.Namespace(**shared["arguments"])
    levels = dict(settings(args))
    for path, (name, value, recorded, summary) in zip(paths, records, strict=True):
        if recorded != shared or summary.keys() != levels.keys():
            raise ValueError(f"{path}: checkpoints, settings, or source differ from the reference")
        if name in runs:
            raise ValueError(f"Duplicate {vary} {name}")
        runs[name] = path, value, summary
    modes = _modes(first["standard"], args, shared["policies"])
    _, _, index = compare.pairing(args)
    for path, _, _ in runs.values():
        _check_index(path, index)
    count = len(index["seeds"])
    draws = np.random.default_rng(args.bootstrap_seed).integers(count, size=(args.draws, count))
    labels = {"habitats": list(runs)} if vary == "habitat" else {"vary": vary, "settings": list(runs)}
    result: dict[str, Any] = dict(**labels, reference=reference, **shared)
    for level, density in levels.items():
        groups = {}
        for name, (path, value, summary) in runs.items():
            env = _scenario(args, density, vary, value)
            groups[name] = _samples(path / level, summary[level], env, modes, index["seeds"], draws)
        result[level] = _summarize(groups, vary)
        if vary == "season-steps":
            result[level]["layouts_verified"] = _same_layout(runs, level, index)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="One compare directory per setting, reference first")
    parser.add_argument("--vary", choices=AXES, default="habitat", help="Only this world setting may differ")
    parser.add_argument("--out", type=Path, help="New JSON file. Defaults to standard output.")
    args = parser.parse_args(argv)
    try:
        text = json.dumps(report(args.directories, vary=args.vary), indent=2, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x") as output:
                output.write(text)
        else:
            print(text, end="")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
