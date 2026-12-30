"""Estimate differences between policies by resampling whole two-agent worlds together."""

import numpy as np

from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem


def estimates(scores, env: Ecosystem, seeds, draws):
    """Return the observed value followed by its bootstrap replicates for each measure."""
    if not np.array_equal(scores["seeds"], seeds) or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Scores must match the unique holdout seeds in order")

    def rows(field):
        values = scores[field]
        if values.shape != (len(seeds), CONFIG.max_agents) or not np.isfinite(values).all():
            raise ValueError(f"Invalid per-agent scores for {field}")
        return values

    def means(worlds):
        return np.concatenate(([worlds.mean()], worlds[draws].mean(axis=1)))

    result = {name: means(rows(name).mean(axis=1)) for name in ("meals", "alive", "net", "reserve")}
    result["reserve"] /= (env.steps - env.interval) * CONFIG.body.max_energy
    result["both_fed"] = means(rows("fed").all(axis=1))
    result["shorter_life"] = means(rows("alive").min(axis=1))
    result["both_finished"] = means(rows("finished").all(axis=1))
    if "heard" in scores:
        result["mutual"] = means((rows("heard") > 0).all(axis=1))
    # Pool the event counts and exposure within each draw so a short life gets no extra weight.
    for name in ("plants", "plant_losses", "plant_pushes"):
        result[name + "_rate"] = 1000 * means(rows(name).mean(axis=1)) / np.maximum(1, result["alive"])
    return result


def difference(live, control):
    """Give pointwise percentile intervals for the paired changes from control to live."""
    result = {}
    for name, values in live.items():
        if name in control:
            delta = values - control[name]
            result[name] = dict(delta=float(delta[0]), ci95=np.quantile(delta[1:], [0.025, 0.975]).tolist())
    return result
