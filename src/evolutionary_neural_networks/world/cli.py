"""Command-line options for building a world, shared by the viewer and the trainer."""

from __future__ import annotations

import argparse
import dataclasses

from evolutionary_neural_networks.world.cli_args import DEFAULT_FOOD_BRAINS as DEFAULT_FOOD_BRAINS
from evolutionary_neural_networks.world.cli_args import JAXLIFE_OPTIONS as JAXLIFE_OPTIONS
from evolutionary_neural_networks.world.cli_args import WORLD_RULE_KEYS as WORLD_RULE_KEYS
from evolutionary_neural_networks.world.cli_args import (
    _add_carry_args,
    _add_food_args,
    _add_grow_args,
    _add_jaxlife_args,
    _add_repro_args,
    _add_reseed_args,
    _add_source_args,
    _add_water_cue_args,
)
from evolutionary_neural_networks.world.cli_args import _FlagRuleOption as _FlagRuleOption
from evolutionary_neural_networks.world.cli_args import (
    _RuleOption as _RuleOption,
)


@dataclasses.dataclass
class WorldSetup:
    """A world built from the options, ready to step."""

    config: dict
    world: object  # JaxLife World
    food: bool
    brain_types: tuple[str, ...]
    shares: dict[str, float] | None  # MixedBrain shares; None for a plain JaxLife brain
    initial_state: object | None  # world state from --load, else None
    meta: dict  # the loaded snapshot's meta, else {}


def add_world_args(p: argparse.ArgumentParser) -> None:
    _add_source_args(p)
    _add_food_args(p)
    _add_water_cue_args(p)
    _add_grow_args(p)
    _add_repro_args(p)
    _add_carry_args(p)
    _add_reseed_args(p)
    _add_jaxlife_args(p)


def _food_settings(args) -> dict:
    food_settings = {
        "FOOD_INITIAL_CELLS": args.food_initial,
        "FOOD_SPAWN_PER_STEP": args.food_spawn,
        "FOOD_AMOUNT": args.food_amount,
        "FOOD_DECAY": args.food_decay,
        "FOOD_PATCHES": args.food_patches,
        "FOOD_PATCH_RADIUS": args.food_patch_radius,
        "FOOD_PATCH_MOVE_EVERY": args.food_patch_move_every,
        "FOOD_PATCH_MIN_DISTANCE": args.food_patch_min_distance,
        "WATER_BODIES": args.water_bodies,
        "WATER_RADIUS": args.water_radius,
        "FOOD_CUES": args.food_cues or args.food_cue_random,
        "FOOD_CUE_RANDOM": args.food_cue_random,
        "FOOD_CUE_FLIP_EVERY": args.food_cue_flip_every,
        "FOOD_POISON_RATIO": args.food_poison_ratio,
        "MOTOR_FLIP": args.motor_flip,
        "MOTOR_FLIP_EVERY": args.motor_flip_every,
        "GROW_HIDDEN_MAX": args.grow_hidden_max,
        "GROW_INIT_CONNS": args.grow_init_conns,
        "GROW_COST_SYNAPSE": args.grow_cost_synapse,
        "GROW_COST_NEURON": args.grow_cost_neuron,
        "GROW_MUT_ADD_CONN": args.grow_mut_add_conn,
        "GROW_MUT_DEL_CONN": args.grow_mut_del_conn,
        "GROW_MUT_ADD_NEURON": args.grow_mut_add_neuron,
        "GROW_MUT_DEL_NEURON": args.grow_mut_del_neuron,
        "REPRODUCE_THRESHOLD": args.reproduce_threshold,
        "REPRODUCE_COST": args.reproduce_cost,
        "RESEED": args.reseed,
        "RESEED_PARENTS": args.reseed_parents,
    }
    return food_settings


def _loaded_config(args):
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.world.setup import parse_shares

    loaded = snapshot.load(args.load)
    config = dict(loaded["config"])
    food = "FOOD_AMOUNT" in config
    given = sorted(getattr(args, "given_rules", None) or ())
    if given and not food:
        raise ValueError("--food-*, --reproduce-* and --reseed options need a food world snapshot")
    for dest in given:
        config[WORLD_RULE_KEYS[dest]] = getattr(args, dest)
    genome = loaded["world_state"].agent_states.genome_params
    mixed = isinstance(genome, dict) and "type" in genome
    # A mixed population needs the same brain types in the same order; the shares only matter for
    # agents made from scratch. Older snapshots have no shares, so they get equal shares.
    shares = (loaded.get("shares") or dict.fromkeys(loaded["brain_types"], 1.0)) if mixed else None
    if mixed and args.brains:
        asked = parse_shares(args.brains)
        if list(asked) != list(loaded["brain_types"]):
            raise ValueError(f"--brains must name {loaded['brain_types']} in that order for this snapshot")
        shares = asked
    return config, food, shares, loaded


def _prepare_initial_state(world, config, loaded, food):
    initial_state = loaded["world_state"] if loaded else None
    if initial_state is not None and food:  # lakes and patch centers for a snapshot from a world without them
        import jax

        initial_state = world.terrain.terrain.prepare(initial_state, jax.random.PRNGKey(int(config["INIT_RNG"])))
    return initial_state


def world_from_args(args: argparse.Namespace) -> WorldSetup:
    """Builds the world that the options describe. Raises ValueError for bad options."""
    from evolutionary_neural_networks.world.config import food_world_config, jaxlife_config
    from evolutionary_neural_networks.world.setup import build_world, parse_shares

    if not 0.0 <= args.food_decay < 1.0:
        raise ValueError("--food-decay must be from 0 to less than 1")
    if args.reseed_parents < 1:
        raise ValueError("--reseed-parents must be at least 1")
    overrides = {k: getattr(args, k) for k in JAXLIFE_OPTIONS}
    food = args.world == "food"
    brains = args.brains or (DEFAULT_FOOD_BRAINS if food else None)
    shares = parse_shares(brains) if brains else None
    loaded = None
    if args.load:
        config, food, shares, loaded = _loaded_config(args)
    elif food:
        overrides.pop("num_bots")
        config = food_world_config(food=_food_settings(args), **overrides)
    else:
        config = jaxlife_config(**overrides)
    world = build_world(config, food=food, shares=shares)
    initial_state = _prepare_initial_state(world, config, loaded, food)
    mixed_world = hasattr(world.agent.network, "names")
    brain_types = tuple(world.agent.network.names) if mixed_world else (str(config["BRAIN"]),)
    return WorldSetup(
        config=config,
        world=world,
        food=food,
        brain_types=brain_types,
        shares=shares if mixed_world else None,
        initial_state=initial_state,
        meta=dict(loaded.get("meta") or {}) if loaded else {},
    )
