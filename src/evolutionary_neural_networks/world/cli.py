"""Command-line options for building a world, shared by the viewer and the trainer."""

from __future__ import annotations

import argparse
import dataclasses

from evolutionary_neural_networks.world.config import DEFAULTS, FOOD_DEFAULTS, REPRODUCTION_DEFAULTS

JAXLIFE_OPTIONS = (
    "seed",
    "num_agents",
    "num_bots",
    "map_size",
    "cell_size",
    "hsize",
    "brain",
    "terrain_init",
    "mut_std",
)
DEFAULT_FOOD_BRAINS = "lstm=0.5,mlp=0.5"
# Food world options that --load can change, and their config keys. They change only how food and births work,
# not what agents see or what their genomes look like, so a saved population can continue in the new world.
WORLD_RULE_KEYS = {
    "food_spawn": "FOOD_SPAWN_PER_STEP",
    "food_amount": "FOOD_AMOUNT",
    "food_decay": "FOOD_DECAY",
    "food_patches": "FOOD_PATCHES",
    "food_patch_radius": "FOOD_PATCH_RADIUS",
    "food_patch_move_every": "FOOD_PATCH_MOVE_EVERY",
    "food_patch_min_distance": "FOOD_PATCH_MIN_DISTANCE",
    "water_bodies": "WATER_BODIES",
    "water_radius": "WATER_RADIUS",
    "food_cues": "FOOD_CUES",
    "food_cue_random": "FOOD_CUE_RANDOM",
    "food_cue_flip_every": "FOOD_CUE_FLIP_EVERY",
    "food_poison_ratio": "FOOD_POISON_RATIO",
    "motor_flip": "MOTOR_FLIP",
    "motor_flip_every": "MOTOR_FLIP_EVERY",
    "grow_cost_synapse": "GROW_COST_SYNAPSE",
    "grow_cost_neuron": "GROW_COST_NEURON",
    "grow_mut_add_conn": "GROW_MUT_ADD_CONN",
    "grow_mut_del_conn": "GROW_MUT_DEL_CONN",
    "grow_mut_add_neuron": "GROW_MUT_ADD_NEURON",
    "grow_mut_del_neuron": "GROW_MUT_DEL_NEURON",
    "reproduce_threshold": "REPRODUCE_THRESHOLD",
    "reproduce_cost": "REPRODUCE_COST",
    "max_energy": "MAX_ENERGY",
    "allow_carry": "ALLOW_CARRY",
    "carry_capacity": "CARRY_CAPACITY",
    "carry_move_cost": "CARRY_MOVE_COST",
    "scout_vision_range": "SCOUT_VISION_RANGE",
    "asym_cue_polarity": "ASYM_CUE_POLARITY",
    "death_penalty": "DEATH_PENALTY",
    "reseed": "RESEED",
    "reseed_parents": "RESEED_PARENTS",
}


class _RuleOption(argparse._StoreAction):
    """Stores the value and remembers that it was given, so --load can apply it over the snapshot's config."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        given = set(getattr(namespace, "given_rules", None) or ())
        namespace.given_rules = given | {self.dest}


class _FlagRuleOption(argparse._StoreTrueAction):
    """Stores True and remembers that it was given, so --load can turn a rule on."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        given = set(getattr(namespace, "given_rules", None) or ())
        namespace.given_rules = given | {self.dest}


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
    p.add_argument(
        "--world",
        choices=("food", "jaxlife"),
        default="food",
        help="food: random static food, only move/eat/reproduce (default); jaxlife: the original world",
    )
    p.add_argument(
        "--brains",
        default=None,
        help=f"brain types and their share of new random agents, e.g. {DEFAULT_FOOD_BRAINS} "
        f"(default for --world food: {DEFAULT_FOOD_BRAINS}; for --world jaxlife: JaxLife's --brain only)",
    )
    p.add_argument(
        "--load",
        default=None,
        help="start from a saved snapshot (.pkl); its config replaces the world options, except the food and "
        "reproduction options (--food-spawn, --food-amount, --food-decay, --reproduce-*, --reseed) that are given",
    )
    food = FOOD_DEFAULTS
    p.add_argument("--food-initial", type=int, default=food["FOOD_INITIAL_CELLS"], help="cells with food at the start")
    p.add_argument(
        "--food-spawn",
        action=_RuleOption,
        type=int,
        default=food["FOOD_SPAWN_PER_STEP"],
        help="new food items per step",
    )
    p.add_argument(
        "--food-amount", action=_RuleOption, type=float, default=food["FOOD_AMOUNT"], help="energy in one food item"
    )
    p.add_argument(
        "--food-decay",
        action=_RuleOption,
        type=float,
        default=food["FOOD_DECAY"],
        help="share of each cell's food that goes away each step (0 to 1; 0 turns decay off)",
    )
    p.add_argument(
        "--food-patches",
        action=_RuleOption,
        type=int,
        default=food["FOOD_PATCHES"],
        help="0: food appears at random cells; K: new food appears near K patch centers (default: 8 moving patches)",
    )
    p.add_argument(
        "--food-patch-radius",
        action=_RuleOption,
        type=float,
        default=food["FOOD_PATCH_RADIUS"],
        help="with --food-patches: spread of the food around a center (standard deviation, in cells)",
    )
    p.add_argument(
        "--food-patch-move-every",
        action=_RuleOption,
        type=float,
        default=food["FOOD_PATCH_MOVE_EVERY"],
        help="with --food-patches: each center jumps to a new place every this many steps on average (0: never)",
    )
    p.add_argument(
        "--food-patch-min-distance",
        action=_RuleOption,
        type=float,
        default=food["FOOD_PATCH_MIN_DISTANCE"],
        help="with --food-patches: the least distance between two patch centers, in cells (0: none)",
    )
    p.add_argument(
        "--water-bodies",
        action=_RuleOption,
        type=int,
        default=food["WATER_BODIES"],
        help="lakes that agents cannot enter and where no food grows (0: none)",
    )
    p.add_argument(
        "--water-radius",
        action=_RuleOption,
        type=float,
        default=food["WATER_RADIUS"],
        help="with --water-bodies: the mean radius of a lake, in cells",
    )
    p.add_argument(
        "--food-cues",
        action=_FlagRuleOption,
        default=food["FOOD_CUES"],
        help="two item types (+1 and -1 in Hebbian view); one is food and one is poison",
    )
    p.add_argument(
        "--food-cue-random",
        action=_FlagRuleOption,
        default=food["FOOD_CUE_RANDOM"],
        help="with --food-cues: draw two random item colours in [-1, -0.25] U [0.25, 1] (>= 0.5 apart) per episode",
    )
    p.add_argument(
        "--food-cue-flip-every",
        action=_RuleOption,
        type=float,
        default=food["FOOD_CUE_FLIP_EVERY"],
        help="with --food-cues: swap food and poison every this many steps (0: never)",
    )
    p.add_argument(
        "--food-poison-ratio",
        action=_RuleOption,
        type=float,
        default=food["FOOD_POISON_RATIO"],
        help="with --food-cues: energy lost per unit of poison eaten, as a multiple of eat_gain",
    )
    p.add_argument(
        "--motor-flip",
        action=_FlagRuleOption,
        default=food["MOTOR_FLIP"],
        help="multiply movement (x, y) by per-episode random signs in {-1, +1}^2",
    )
    p.add_argument(
        "--motor-flip-every",
        action=_RuleOption,
        type=float,
        default=food["MOTOR_FLIP_EVERY"],
        help="with --motor-flip: negate both movement axes every this many steps (0: never)",
    )
    p.add_argument(
        "--grow-hidden-max",
        type=int,
        default=food["GROW_HIDDEN_MAX"],
        help="growing brain: fixed max hidden neuron slots for JAX vmap",
    )
    p.add_argument(
        "--grow-init-conns",
        type=int,
        default=food["GROW_INIT_CONNS"],
        help="growing brain: initial active input->output connections at birth",
    )
    p.add_argument(
        "--grow-cost-synapse",
        action=_RuleOption,
        type=float,
        default=food["GROW_COST_SYNAPSE"],
        help="growing brain: energy cost per step per active synapse (0 disables)",
    )
    p.add_argument(
        "--grow-cost-neuron",
        action=_RuleOption,
        type=float,
        default=food["GROW_COST_NEURON"],
        help="growing brain: energy cost per step per active hidden neuron (0 disables)",
    )
    p.add_argument(
        "--grow-mut-add-conn",
        action=_RuleOption,
        type=float,
        default=food["GROW_MUT_ADD_CONN"],
        help="growing brain: probability per child of adding a connection",
    )
    p.add_argument(
        "--grow-mut-del-conn",
        action=_RuleOption,
        type=float,
        default=food["GROW_MUT_DEL_CONN"],
        help="growing brain: probability per child of deleting a connection",
    )
    p.add_argument(
        "--grow-mut-add-neuron",
        action=_RuleOption,
        type=float,
        default=food["GROW_MUT_ADD_NEURON"],
        help="growing brain: probability per child of splitting a connection with a new hidden neuron",
    )
    p.add_argument(
        "--grow-mut-del-neuron",
        action=_RuleOption,
        type=float,
        default=food["GROW_MUT_DEL_NEURON"],
        help="growing brain: probability per child of deleting an active hidden neuron",
    )
    rules = REPRODUCTION_DEFAULTS
    p.add_argument(
        "--reproduce-threshold",
        action=_RuleOption,
        type=float,
        default=rules["REPRODUCE_THRESHOLD"],
        help="food world: energy an agent needs to have a child",
    )
    p.add_argument(
        "--reproduce-cost",
        action=_RuleOption,
        type=float,
        default=rules["REPRODUCE_COST"],
        help="food world: energy the parent pays for a child (more than the child's start energy of 32)",
    )
    p.add_argument(
        "--death-penalty",
        action=_RuleOption,
        type=float,
        default=food["DEATH_PENALTY"],
        help="food world: energy penalty on every surviving agent per peer death (triggers negative M(t) shock; 0 off)",
    )
    p.add_argument(
        "--max-energy",
        action=_RuleOption,
        type=float,
        default=food["MAX_ENERGY"],
        help="food world: maximum agent energy cap (0 uncapped; >= reproduce_threshold when set)",
    )
    p.add_argument(
        "--allow-carry",
        action=_FlagRuleOption,
        default=food["ALLOW_CARRY"],
        help="food world: give each agent 1 storage slot to pick up and drop items (food first, extensible later)",
    )
    p.add_argument(
        "--carry-capacity",
        action=_RuleOption,
        type=float,
        default=food["CARRY_CAPACITY"],
        help="with --allow-carry: max food energy held in one storage slot",
    )
    p.add_argument(
        "--carry-move-cost",
        action=_RuleOption,
        type=float,
        default=food["CARRY_MOVE_COST"],
        help="with --allow-carry: extra movement energy cost per axis while carrying an item",
    )
    p.add_argument(
        "--scout-vision-range",
        action=_RuleOption,
        type=int,
        default=food["SCOUT_VISION_RANGE"],
        help="food world: wider vision radius in cells for slot 0 scout while other agents use VISION_RANGE (0 off)",
    )
    p.add_argument(
        "--asym-cue-polarity",
        action=_FlagRuleOption,
        default=food["ASYM_CUE_POLARITY"],
        help="with --food-cues: give slot 0 private polarity sensing (+1/-1) while peers see 0 (information asymmetry)",
    )
    p.add_argument(
        "--reseed",
        action=_RuleOption,
        choices=("evolved", "random"),
        default=rules["RESEED"],
        help="food world: after an extinction, add children of the longest-lived dead agents (evolved) or new "
        "random agents (random)",
    )
    p.add_argument(
        "--reseed-parents",
        action=_RuleOption,
        type=int,
        default=rules["RESEED_PARENTS"],
        help="food world, --reseed evolved: how many of the longest-lived dead agents are parents of the new agents",
    )
    for name in JAXLIFE_OPTIONS:
        default = DEFAULTS[name]
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)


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
        from evolutionary_neural_networks import snapshot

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
    elif food:
        overrides.pop("num_bots")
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
        config = food_world_config(food=food_settings, **overrides)
    else:
        config = jaxlife_config(**overrides)
    world = build_world(config, food=food, shares=shares)
    initial_state = loaded["world_state"] if loaded else None
    if initial_state is not None and food:  # lakes and patch centers for a snapshot from a world without them
        import jax

        initial_state = world.terrain.terrain.prepare(initial_state, jax.random.PRNGKey(int(config["INIT_RNG"])))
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
