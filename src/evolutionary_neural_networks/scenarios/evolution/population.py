"""Transfer a final cohort or continue selection from its last evaluated generation."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.utils._pytree import tree_leaves_with_path

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_archive, load_init_genome
from evolutionary_neural_networks.brains.growing import add_input_rules
from evolutionary_neural_networks.brains.growing.config import add_residual_layers
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_with_elites
from evolutionary_neural_networks.scenarios.evolution.layer_trial import LayerTrials
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves


@dataclass(frozen=True)
class Population:
    genomes: dict
    config: BrainConfig
    state: dict


def population_state(gen, index, fitness, selection) -> dict:
    """Capture selection values before the transition to the next generation."""
    return {
        "kind": "population",
        "gen": gen,
        "champion_index": int(index),
        "fitness": as_numpy(fitness, dtype=np.float32).tolist(),
        "memory": selection.snapshot(),
    }


BRAIN_OPTIONS = ("architecture", "inherit_decay", "input_rules")


def with_brain_options(args, genomes, config: BrainConfig) -> tuple[dict | None, BrainConfig]:
    """Set the brain options that the run asks for. An option at None keeps the saved setting.

    `genomes` is one genome, a batch, or None. It gains or loses the rule offsets to match the config.
    """
    asked = {name: getattr(args, name, None) for name in BRAIN_OPTIONS}
    if genomes is not None and asked["architecture"] not in (None, config.architecture):
        raise ValueError(f"A {config.architecture} genome cannot start a run with a {asked['architecture']} brain")
    # A resumed run can have grown past the depth that it started with.
    layers = None if getattr(args, "resume_population", None) else getattr(args, "residual_layers", None)
    if getattr(args, "direct_readout", False):
        if genomes is not None and (config.projection_width or config.architecture != "growing"):
            raise ValueError("--direct-readout cannot change a saved brain's layout")
        if genomes is None:
            asked["projection_width"] = 0
            layers = 0
    if genomes is None and asked["architecture"] not in (None, "growing"):
        asked["projection_width"] = 0
        if layers is None:
            layers = 0
    asked["residual_layers"] = layers
    config = replace(config, **{name: value for name, value in asked.items() if value is not None})
    if genomes is not None and config.input_rules:
        genomes = add_input_rules(genomes)
    elif genomes is not None:
        genomes = {key: leaf for key, leaf in genomes.items() if key != "rule_offset"}
    if genomes is not None and layers is not None and config.architecture == "growing":
        genomes = add_residual_layers(genomes, layers)
    return genomes, config


def stage_start(args, default_config):
    """Use the saved brain layout for both batched and single-genome starts."""
    saved = getattr(args, "population", None)
    if saved is not None:
        return None, saved.config
    return with_brain_options(args, *load_init_genome(getattr(args, "init_genome", None), default_config))


# Archives without these options ran with these values.
_OPTIONS_OFF = {
    "mutation_effect": 0.0,
    "finalists": 0,
    "finalist_seeds": 0,
    "initial_energy": None,
    "extra_food_density": 0.0,
    "food_weight": 1.0,
    "neuron_cost": 0.0,
    "mut_add_conn": None,
    "mut_del_conn": None,
    "mut_add_neuron": None,
    "mut_del_neuron": None,
    "paired_gate": False,
    "champ_se_gate": 2.5,
    "min_swap_worlds": 96,
    "checkpoint_metric": "food",
    "meal_rest": 0,
    "eval_groups": None,
    "residual_layers": None,
    "direct_readout": False,
    "skip_baselines": False,
}


def _check_resume(state, config, args):
    if type(state.get("gen")) is not int or not 0 <= state["gen"] < args.gens - 1:
        raise ValueError("--gens must exceed the number of completed generations")
    scores = np.asarray(state.get("fitness"), dtype=np.float32)
    if scores.shape != (args.pop,) or not np.isfinite(scores).all() or not isinstance(state.get("memory"), dict):
        raise ValueError("Invalid population selection state")
    ignored = {
        "smoke",
        "device",
        "init_genome",
        "init_population",
        "resume_population",
        "gens",
        "out_dir",
        "no_write",
        "mix_fresh_frac",
        "auto_grow",
        *BRAIN_OPTIONS,  # The saved brain config holds them, also for archives from before an option.
    }
    for name in BRAIN_OPTIONS:
        if getattr(args, name, None) not in (None, getattr(config, name)):
            raise ValueError(f"Changed {name} on resume. Use --init-population to start a new curriculum.")
    if state["arguments"].get("food_metric") != args.food_metric:
        raise ValueError("Food metric changed. Use --init-population to discard old fitness and selection memory.")
    for key, old in {**_OPTIONS_OFF, **state["arguments"]}.items():
        if key in ignored:
            continue
        current = getattr(args, key, None)
        if isinstance(current, tuple):
            current = list(current)
        if old != current:
            raise ValueError(f"Changed {key} on resume. Use --init-population to start a new curriculum.")


def load_population(path, args) -> Population:
    """Validate all genome leaves against the saved brain before running any worlds."""
    genomes, config, state = load_archive(path)
    if state.get("kind") != "population" or not isinstance(state.get("arguments"), dict):
        raise ValueError("Expected population.npz from a completed stage")
    if state["arguments"].get("pop") != args.pop:
        raise ValueError("Set --pop to the saved population size")
    if args.resume_population is not None:
        _check_resume(state, config, args)
    # The archive sorts its keys, while a new brain can create them in any order.
    expected = dict(tree_leaves_with_path(make_brain(config).init(rng.key(0), None, None)))
    actual = dict(tree_leaves_with_path(genomes))
    if actual.keys() != expected.keys():
        raise ValueError("Population leaves do not match the saved brain")
    for name, ref in expected.items():
        arr = actual[name]
        if arr.shape != (args.pop, *ref.shape) or arr.dtype != ref.dtype:
            raise ValueError("Invalid population leaf shape or dtype")
    if "node_mask" in genomes and not (genomes["node_mask"][:, -config.n_outputs :] > 0.5).all():
        raise ValueError("Population has masked output neurons")
    genomes, config = with_brain_options(args, genomes, config)
    assert genomes is not None
    return Population(genomes, config, state)


class Evolution:
    """Apply the same generation transition at a restart and inside the stage loop."""

    def __init__(self, args, mutate_fn, selection):
        self.seed = args.seed
        self.selection = selection
        self.saved = args.population if args.resume_population is not None else None
        if self.saved is not None:
            selection.restore(self.saved.state["memory"], args.pop)

        self.elites = args.elites
        self.mut_std = args.mut_std
        self.mutate = mutate_fn
        self.layers = LayerTrials(args, self.saved)

    def start(self, genomes):
        if self.saved is None:
            return 0, genomes
        state = self.saved.state
        gen = state["gen"]
        return gen + 1, self.advance(gen, self.saved.genomes, state["fitness"])

    def advance(self, gen, genomes, scores):
        device = tree_leaves(genomes)[0].device
        key = rng.key(self.seed + 555_000 + gen, device=device)
        fitness = torch.as_tensor(scores, dtype=torch.float32, device=device)
        children, elite_idx = evolve_with_elites(
            genomes, fitness, key, self.elites, self.mut_std, self.mutate, prepare_children=self.layers.mutation
        )
        self.selection.advance(elite_idx)
        return children
