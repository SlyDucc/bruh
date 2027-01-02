"""Declare command line options for seasonal controllers, search, terrain and weather."""

import argparse
import math
from pathlib import Path

from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, validate_habitat
from evolutionary_neural_networks.scenarios.foraging.weather import HEAT_MODELS, Climate

CONTINUAL_ADD_NEURON = 0.40
CONTINUAL_DEL_NEURON = 0.40
CONTINUAL_HIDDEN_COST = 0.0025


def build(description):
    parser = argparse.ArgumentParser(description=description)
    _controls(parser.add_argument_group("Movement, memory and interaction"))
    _search(parser.add_argument_group("Training and selection"))
    _world_options(parser.add_argument_group("Maps and evaluation"))
    _landscape(parser.add_argument_group("Terrain and crops"))
    _weather(parser.add_argument_group("Seasons and heat"))
    return parser


def _controls(parser):
    parser.add_argument(
        "--camera-grid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add 256 spatial inputs to the projection. Use --no-camera-grid to continue a peaks-only checkpoint",
    )
    parser.add_argument(
        "--inventory-size", type=int, default=CONFIG.body.inventory_size, help="Number of items each body can carry"
    )
    parser.add_argument(
        "--continuous", action="store_true", help="Add continuous movement and aiming to the checkpoint"
    )
    parser.add_argument(
        "--mobility-gain",
        nargs="?",
        const=True,
        default=False,
        choices=("recenter", "maxout", "sampled"),
        help="Evolve movement gain. Recenter shifts a saturated response. Maxout also evolves a second score "
        "in a spare focused child and uses the higher score. Sampled retries a draw that leaves every sampled "
        "movement gain unchanged",
    )
    parser.add_argument(
        "--inventory-mask", action="store_true", help="Skip empty-handed placements and pickups with a full inventory"
    )
    parser.add_argument(
        "--heat-mutation",
        action="store_true",
        help="Redraw one child's heating response using a sparse sample of recent body and wind inputs",
    )
    parser.add_argument(
        "--aim-mutations",
        type=int,
        default=0,
        help="Use this many existing children to redraw one random verb's directional preferences per child",
    )
    parser.add_argument(
        "--reach-memory", action="store_true", help="Use the visible cue at the actual continuous hand contact"
    )
    parser.add_argument(
        "--hand-alignment", action="store_true", help="Evolve how strongly each continuous interaction aligns its aim"
    )
    parser.add_argument("--place-memory", action="store_true", help="Start or inherit private memory of visited places")
    parser.add_argument(
        "--handling-memory", action="store_true", help="Remember the relative position and age of the last release"
    )
    parser.add_argument(
        "--conditional-actions",
        action="store_true",
        help="Let body and spatial signals vary each interaction and its aim",
    )


def _probability(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a probability between 0 and 1")
    return value


def brain_options(parser):
    parser.add_argument(
        "--initial-fan-in",
        type=int,
        default=0,
        help="Fill active nodes to at least this many projected inputs once at startup (default keeps the checkpoint)",
    )
    parser.add_argument(
        "--wiring-edits",
        type=int,
        default=0,
        help="Reserve the last two children for up to this many link additions or removals alone (default disabled)",
    )
    for flag, verb, rate in (("add", "add", CONTINUAL_ADD_NEURON), ("del", "remove", CONTINUAL_DEL_NEURON)):
        parser.add_argument(
            f"--mut-{flag}-neuron",
            type=_probability,
            help=f"Chance to {verb} one hidden neuron per full brain mutation ({rate:g} in continual runs, "
            "otherwise use the checkpoint rate)",
        )
    parser.add_argument(
        "--hidden-cost",
        type=float,
        help=f"Energy per active recurrent hidden neuron per live step ({CONTINUAL_HIDDEN_COST:g} in continual runs, "
        "otherwise zero)",
    )


def check_wiring(args):
    if min(args.initial_fan_in, args.wiring_edits) < 0:
        raise ValueError("Use nonnegative fan-in and wiring edits")
    donor = args.fresh_archive and not args.incumbent_parent
    if args.wiring_edits and args.children < 2 + int(donor or bool(args.confirmation_batches)):
        raise ValueError("Reserve two children for wiring edits in addition to any donor reference or confirmation")
    if args.aim_mutations:
        last = args.children - 2 * bool(args.wiring_edits) - int(donor)
        if args.aim_mutations < 0 or 2 + 2 * args.aim_mutations > last:
            raise ValueError("Use a nonnegative aim mutation count that fits the free even child slots from four")


def brain_defaults(args):
    if args.hidden_cost is None:
        args.hidden_cost = CONTINUAL_HIDDEN_COST if args.continual else 0.0
    if args.continual:
        if args.mut_add_neuron is None:
            args.mut_add_neuron = CONTINUAL_ADD_NEURON
        if args.mut_del_neuron is None:
            args.mut_del_neuron = CONTINUAL_DEL_NEURON


def learning_options(parser):
    parser.add_argument(
        "--consolidation",
        choices=("constant", "inverse-sqrt"),
        help="Carry the full average or scale by the square root of the new map share (continual default inverse-sqrt)",
    )
    parser.add_argument(
        "--confirmation-batches",
        type=int,
        help="Compare one nominee on this many later training batches before promotion (continual default 4, 0 skips)",
    )
    parser.add_argument(
        "--confirmation-margin",
        type=float,
        default=2.0,
        help="Standard errors to subtract from the paired confirmation gain (default 2)",
    )


def learning_defaults(args):
    if args.consolidation is None:
        args.consolidation = "inverse-sqrt" if args.continual else "constant"
    if args.confirmation_batches is None:
        args.confirmation_batches = 4 if args.continual else 0
    if not args.continual and (args.confirmation_batches or args.consolidation != "constant"):
        raise ValueError("Confirmation and consolidation require --continual")
    if args.confirmation_batches < 0 or args.confirmation_batches == 1:
        raise ValueError("Use zero or at least two confirmation batches")
    if not math.isfinite(args.confirmation_margin) or args.confirmation_margin < 0:
        raise ValueError("Use a finite nonnegative confirmation margin")


def _search(parser):
    parser.add_argument("--start", type=Path, required=True, help="A joint forager with personal memory and voice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=74005)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument(
        "--continual",
        action="store_true",
        help="Use energy credit and carry action and steering updates from all lives, including evaluation",
    )
    parser.add_argument(
        "--survival",
        action="store_true",
        help="Learn on every map, rank by lifespan and extend successful lives on the wind plain",
    )
    parser.add_argument("--children", type=int, default=8)
    parser.add_argument(
        "--incumbent-parent",
        action="store_true",
        help="Mutate the incumbent every generation. Keep archive records without drawing or rechecking donors.",
    )
    learning_options(parser)
    parser.add_argument("--sigma", type=float, default=0.02)
    brain_options(parser)
    parser.add_argument(
        "--credit-mode",
        choices=("inherit", "energy"),
        default="inherit",
        help="Keep the checkpoint learning rule or use current and delayed energy credit",
    )
    parser.add_argument("--readout", type=float, default=0.08)
    parser.add_argument(
        "--context-mutation",
        nargs="?",
        type=float,
        default=0.0,
        const=4.0,
        help="Interleave changes in a single sensory response or action bias (off by default, scale 4 if set)",
    )
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--score-from", type=int, default=0, help="Ignore initial steps when ranking by energy reserve")


def _landscape(parser):
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--habitat", type=validate_habitat)
    parser.add_argument("--subsoil-saturation", type=float, help="Clay water fraction from 0 to 1 under a flat plain")
    parser.add_argument("--subsoil-width", type=int, help="Clay strip width in cells, defaults to the full plain")
    parser.add_argument("--compacted-soil", action="store_true", help="Give the ground the hardness and mass of rock")
    parser.add_argument(
        "--map-mix",
        nargs=4,
        type=int,
        metavar=("REGULAR", "CLIFF", "SLOPE", "STRICT"),
        help="Relative shares of ecosystems, raised orchards, orchards with steps and fixed bare cliffs",
    )
    parser.add_argument(
        "--harvest-every", type=int, help="Fruit interval on raised orchards or warm plains (16 in survival, else 0)"
    )
    parser.add_argument("--harvest-jitter", type=int, default=0, help="Vary each harvest by up to this many steps")
    parser.add_argument("--footholds", type=int, help="Orchard steps present at birth. Zero leaves a bare cliff.")
    parser.add_argument(
        "--tall-ledge-fraction",
        type=_probability,
        default=0.0,
        help="Probability of a three-cell ledge on each strict map or terrace. Other maps keep their original terrain.",
    )
    parser.add_argument(
        "--apron-width",
        type=int,
        choices=(1, 2),
        default=1,
        help="Clear one or two rows of loose bricks below the cliff on strict maps only",
    )
    parser.add_argument("--separate", action="store_true", help="Start on opposite sides of a ridge below the orchard")
    parser.add_argument("--lowland", type=int, default=0, help="Seeds on the lower floor of the seasonal orchard")
    parser.add_argument("--fixed-orchard", action="store_true", help="Use the Stage 4 fruit and terrain controls")
    food = parser.add_mutually_exclusive_group()
    food.add_argument("--crops", nargs=2, type=float, help="Vary crop energy between these values (default 20 and 80)")
    food.add_argument("--native-food", action="store_true", help="Keep the catalog values for fruit and seeds")
    parser.add_argument(
        "--crop-window", nargs=2, type=int, metavar=("MIN", "MAX"), help="Redraw food values after a random duration"
    )


def _weather(parser):
    parser.add_argument("--period", type=int, help="Seasonal cycle before adding extra summer steps")
    parser.add_argument("--summer-steps", type=int, default=0, help="Extra steps before each weather cycle starts")
    parser.add_argument(
        "--daylight-period", type=int, help="Steps per regional daylight cycle, 0 for constant light (default one year)"
    )
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--max-years", type=int, help="Last horizon for --survival (default at least 16)")
    parser.add_argument(
        "--advance-at", type=_probability, help="Fraction surviving a fresh validation to extend lives (default 0.4)"
    )
    parser.add_argument(
        "--outcrop-cover", type=_probability, help="Initial fraction of rock shelves retained in survival (default 0.8)"
    )
    parser.add_argument("--caves", action="store_true", help="Use hollow outcrops with an open entrance in survival")
    parser.add_argument("--embers", type=int, default=0, help="Start up to this many existing logs burning per plain")
    parser.add_argument("--low", type=float, help="Winter minimum in °C, or night temperature with --high")
    parser.add_argument(
        "--high", type=float, help="Use a daytime peak at this many °C with nights at --low (default 20)"
    )
    parser.add_argument(
        "--solar-peak",
        type=float,
        default=0.0,
        help="Peak solar heating in degrees of body temperature per step in full sunlight",
    )
    parser.add_argument("--reach", type=int)
    parser.add_argument("--heat-model", choices=HEAT_MODELS, default=Climate.heat_model)
    parser.add_argument("--wind-speed", type=float, default=Climate.wind_speed, help="Outdoor wind speed in m/s")
    parser.add_argument(
        "--wind-turn-steps", type=int, default=0, help="Steps per quarter turn of the wind (0 for annual reversal)"
    )
    parser.add_argument(
        "--insulation", type=float, default=Climate.insulation, help="Fraction of still-air conductance blocked"
    )
    parser.add_argument(
        "--heat-per-energy", type=float, default=Climate.heat_per_energy, help="Body degrees per metabolic energy unit"
    )
    parser.add_argument("--max-shiver", type=float, help="Maximum extra energy spent per cold step")
    parser.add_argument(
        "--max-active", type=float, help="Energy at full voluntary heating effort (0.2 in survival, else 0)"
    )


def _world_options(parser):
    parser.add_argument(
        "--world-streams",
        type=int,
        default=1,
        help="Overlap independent training batches on CUDA. Extra streams use more memory.",
    )
    parser.add_argument("--worlds", type=int, default=12, help="Fresh paired training worlds per generation")
    parser.add_argument("--archive-worlds", type=int, help="Fixed MAP-Elites training panel (default 4, zero to omit)")
    parser.add_argument(
        "--fresh-archive", action="store_true", help="Use fresh training maps and recheck donors in one child slot"
    )
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--holdout", type=int, default=128)
    parser.add_argument("--train-start", type=int)
    parser.add_argument("--archive-start", type=int, default=840000)
    parser.add_argument("--validation-start", type=int)
    parser.add_argument("--holdout-start", type=int)
