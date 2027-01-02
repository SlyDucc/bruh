"""Load a seasonal founder and preserve learned weights when enabling new sensors and actions."""

from dataclasses import replace

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    conditional,
    credit,
    hand,
    handling,
    mobility,
    places,
    steering,
    thermogenesis,
    wind,
    wiring,
)
from evolutionary_neural_networks.scenarios.foraging.weather import LOSS_MODELS


def _contact(args, agent):
    args.reach_memory = args.reach_memory or agent.reach_memory
    args.hand_alignment = args.hand_alignment or agent.hand_alignment is not None
    if (args.reach_memory or args.hand_alignment) and agent.steering is None:
        raise ValueError("Use --continuous or start with a continuous policy for --reach-memory and --hand-alignment")
    alignment = agent.hand_alignment
    if args.hand_alignment and alignment is None:
        alignment = agent.weights.new_zeros(hand.WIDTH)
    return replace(agent, reach_memory=args.reach_memory, hand_alignment=alignment)


def _movement(args, agent):
    weights = agent.mobility_weights
    if weights is not None and len(weights) == mobility.MAXOUT_WIDTH and args.mobility_gain != "sampled":
        args.mobility_gain = "maxout"
    if args.mobility_gain and weights is None:
        weights = agent.weights.new_zeros(mobility.WIDTH)
    if args.mobility_gain in mobility.PAIRED_MODES:
        weights = mobility.maxout(weights)
    if (args.continuous or args.mobility_gain) and agent.steering is None:
        agent = replace(agent, steering=agent.weights.new_zeros(steering.WIDTH))
    return replace(agent, mobility_weights=weights)


def founder(args):
    agent = checkpoint.with_camera_grid(checkpoint.initialize(0, args.start), args.camera_grid)
    args.inventory_mask = args.inventory_mask or agent.inventory_mask
    agent = replace(agent, inventory_mask=args.inventory_mask)
    if agent.voice is None or agent.lifetime_rate is None:
        raise ValueError("Expected a joint forager with personal memory and voice")
    if args.place_memory and agent.place_weights is None:
        agent = replace(agent, place_weights=agent.weights.new_zeros(places.WIDTH))
    args.handling_memory = args.handling_memory or agent.handling_weights is not None
    if args.handling_memory and agent.handling_weights is None:
        size = handling.width(agent.brain.config.projection_width)
        agent = replace(agent, handling_weights=agent.weights.new_zeros(size))
    args.conditional_actions = args.conditional_actions or agent.conditional_weights is not None
    if args.conditional_actions and agent.conditional_weights is None:
        agent = replace(agent, conditional_weights=agent.weights.new_zeros(conditional.WIDTH))
    agent = _movement(args, agent)
    if args.heat_model in LOSS_MODELS and agent.wind_weights is None:
        agent = replace(agent, wind_weights=agent.weights.new_zeros(wind.width(agent.brain.config.projection_width)))
    if agent.credit_rule is None or (
        args.credit_mode == "energy" and agent.credit_rule.shape[-1] not in credit.ENERGY_WIDTHS
    ):
        agent = replace(agent, credit_rule=credit.initial(agent.weights, args.credit_mode))
    if args.survival:
        agent = replace(agent, credit_rule=credit.extend(agent.credit_rule), handling_weights=handling.extend(agent))
    if args.max_active and agent.heat_weights is None:
        agent = replace(agent, heat_weights=agent.weights.new_zeros(thermogenesis.width(agent.brain.m)))
    return wiring.expand(_contact(args, agent), args.initial_fan_in, args.seed)
