"""Define each evolution stage once: its names, option defaults, body, and world layout (ADR 0017).

The stage scripts, the viewer, and the web page read these definitions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, REGION_SIDE, EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.building import DAM, STEP_UP, BuildingTask
from evolutionary_neural_networks.scenarios.evaluation.foraging import spawn_pos
from evolutionary_neural_networks.scenarios.evaluation.foraging_race import FINALIST_PLACEMENT_OFFSET
from evolutionary_neural_networks.scenarios.evolution.placement import slot_order
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.stage_common import PLANT_ENERGY, sensing_body
from evolutionary_neural_networks.scenarios.tasks.comm import build_comm_cells
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig

__all__ = ["CLASSIC_STEPS", "STAGES", "Stage", "stage_from_summary"]

CLASSIC_STEPS = 400  # Episode length of the Stage 2 `classic` curriculum.


@dataclass(frozen=True, kw_only=True)
class Stage:
    """One evolution stage. Options are plain mappings from an option name to its value.

    `id` names the script in `experiments/evolve/` and the stage in saved runs, so it must not change.
    `summary_key` finds the stage of a run that did not save it (see `stage_from_summary`).
    `estimates` replace `defaults` for saved runs that did not record an option. When you change or add a default,
    put the value that older runs used in `estimates`, or their replays change without an error.
    `layout(grid, chem, options, seed, index, gen)` returns the cells, spawns, and masks of train world `index`.
    Replays use `body` and `layout`. The evaluators build the same worlds themselves, and
    `tests/python/viewer/test_replay_matches_training.py` compares the two.
    """

    id: str
    title: str
    summary_key: str
    defaults: Mapping
    smoke: Mapping
    layout: Callable
    body: Callable[[Mapping], BodyConfig] = sensing_body
    estimates: Mapping = field(default_factory=dict)
    modes: tuple[str, ...] = ()
    clones: bool = False  # Every agent of a world runs the same genome.
    warm_start: bool = True  # The viewer offers to start from a saved genome.
    smoke_suffix: str = ""

    def settings(self, saved: Mapping) -> dict:
        """Return the options of a saved run, and fill in the options that it did not record."""
        if self.id == "stage2" and saved.get("curriculum") == "ecosystem":
            return {**self.defaults, **saved}
        # Old communication summaries hold the step count under another name.
        renamed = {"steps": saved["steps_per_trial"]} if "steps_per_trial" in saved else {}
        return {**self.defaults, **self.estimates, **renamed, **saved}

    def groups(self, options: Mapping, genomes: int) -> int:
        """Return the number of worlds that `genomes` genomes fill for each train seed."""
        return genomes if self.clones else genomes // options["agents_per_world"]


def _foraging_layout(grid, chem, options, seed, index, gen):
    worlds = EnvironmentMix.from_options(
        options["environment"],
        options["region_side"],
        options["region_biomes"],
        extra_food_density=options.get("extra_food_density", 0.0),
    )
    cells = worlds.build(grid, chem, seed)
    count = options["agents_per_world"]
    spawn = spawn_pos(cells, chem, count, options["spawn"], seed)
    race = options.get("finalists") and options.get("finalist_seeds")
    if options.get("selection") == "memory" or options.get("paired_gate") or race:
        placement_seed = options["seed"]
        if race and index >= options["seeds"]:
            placement_seed += FINALIST_PLACEMENT_OFFSET
        spawn = spawn[slot_order(placement_seed, gen, seed, count)]
    return cells, spawn, {}


def _adaptation_layout(grid, chem, options, seed, index, gen):
    if options["curriculum"] == "ecosystem":
        worlds = EnvironmentMix.from_options("ecosystem", extra_food_density=options["extra_food_density"])
        cells = worlds.build(grid, chem, seed)
        return cells, spawn_pos(cells, chem, options["agents_per_world"]), {}
    return (*build_stage2_cells(grid, chem, seed, options["agents_per_world"]), {})


def _digging_layout(grid, chem, options, seed, index, gen):
    return build_stage3_cells(grid, chem, seed, index % 4)


def _building_layout(task: BuildingTask, grid, chem, options, seed, index, gen):
    size = {task.dimension: options[task.dimension]}
    return task.build_cells(grid, chem, seed, index % 4, n_bricks=options["bricks"], **size)


def _comm_layout(grid, chem, options, seed, index, gen):
    return build_comm_cells(grid, chem, seed, index % 4, (index + gen) % 2)


def _building_body(options: Mapping) -> BodyConfig:
    return BodyConfig(inventory_size=options["inventory_size"], allow_place=True)


def _comm_body(options: Mapping) -> BodyConfig:
    return BodyConfig(signal_channels=2, allow_signal=True, allow_hear=True)


_SHARED = {
    "pop": 64,
    "elites": 8,
    "mut_std": 0.05,
    "seeds": 4,
    "eval_seeds": 8,
    "eval_every": 10,
    "physics_ticks": 4,
    "survival_weight": 0.005,
    "grid": [16, 10, 16],
    "gens": 200,
    "seed": 0,
}
_SOLO = {**_SHARED, "agents_per_world": 1, "steps": 500}
_SOLO_SMOKE = {
    "pop": 4,
    "agents_per_world": 1,
    "elites": 2,
    "seeds": 2,
    "eval_seeds": 2,
    "eval_every": 1,
    "steps": 20,
    "gens": 2,
    "physics_ticks": 1,
}
_GROUP_SMOKE = {**_SOLO_SMOKE, "pop": 8, "agents_per_world": 4, "grid": [8, 8, 8]}

_DEFINITIONS = (
    Stage(
        id="stage1",
        title="1 · Foraging",
        summary_key="stage1_pass",
        defaults={
            **_SHARED,
            "pop": stage1_defaults.POP,
            "agents_per_world": stage1_defaults.AGENTS_PER_WORLD,
            "elites": stage1_defaults.ELITES,
            "seeds": stage1_defaults.SEEDS,
            "eval_seeds": stage1_defaults.EVAL_SEEDS,
            "steps": stage1_defaults.STEPS,
            "physics_ticks": stage1_defaults.PHYSICS_TICKS,
            "survival_weight": 0.05,
            "grid": list(stage1_defaults.GRID),
            "gens": 60,
            "environment": DEFAULT_ENVIRONMENT,
            "region_side": REGION_SIDE,
            "region_biomes": "",
            "spawn": "spread",
            "food_metric": "food_energy_gain",
            "plant_energy": PLANT_ENERGY,
        },
        estimates={"agents_per_world": 8, "steps": 400, "physics_ticks": 4, "plant_energy": None},
        smoke={**_GROUP_SMOKE, "seeds": 1, "eval_seeds": 1},
        layout=_foraging_layout,
        warm_start=False,
    ),
    Stage(
        id="stage2",
        title="2 · Changing food values",
        summary_key="stage2_pass",
        defaults={
            **_SHARED,
            "agents_per_world": 2,
            "steps": 4000,
            "grid": list(stage1_defaults.GRID),
            "physics_ticks": stage1_defaults.PHYSICS_TICKS,
            "gens": 150,
            "curriculum": "ecosystem",
            "plant_energy": PLANT_ENERGY,
            "food_interval": 100,
            "extra_food_density": 0.0,
            "color_periods": 8,
            "meal_rest": 0,
        },
        estimates={
            "steps": CLASSIC_STEPS,
            "curriculum": "classic",
            "plant_energy": None,
            "agents_per_world": 4,
            "grid": [20, 10, 20],
            "physics_ticks": 4,
            "meal_rest": 0,
        },
        smoke=_GROUP_SMOKE,
        layout=_adaptation_layout,
    ),
    Stage(
        id="stage3",
        title="3 · Digging",
        summary_key="stage3_pass",
        defaults=_SOLO,
        smoke={**_SOLO_SMOKE, "grid": [12, 8, 12]},
        layout=_digging_layout,
    ),
    Stage(
        id="stage4",
        title="4 · Dam building",
        summary_key="stage4_pass",
        # The food of one dam world is mostly 0 or one plant (40), so 8 worlds decide the food bar by luck.
        defaults={
            **_SOLO,
            "eval_seeds": 32,
            "inventory_size": 4,
            "breach_width": 2,
            "bricks": 4,
            "mix_fresh_frac": 0.0,
        },
        estimates={"eval_seeds": 8},
        smoke={**_SOLO_SMOKE, "grid": [14, 8, 14]},
        layout=partial(_building_layout, DAM),
        body=_building_body,
    ),
    Stage(
        id="stage4_stepup",
        title="4 · Step up",
        summary_key="ledge_height",
        defaults={
            **_SOLO,
            "mut_std": 0.06,
            "steps": 300,
            "grid": [14, 10, 14],
            "inventory_size": 4,
            "ledge_height": 2,
            "bricks": 14,
            "mix_fresh_frac": 0.5,
        },
        smoke={**_SOLO_SMOKE, "grid": [12, 10, 12]},
        layout=partial(_building_layout, STEP_UP),
        body=_building_body,
        smoke_suffix="-smoke",
    ),
    Stage(
        id="comm",
        title="Communication",
        summary_key="mode",
        defaults={
            **_SHARED,
            "mut_std": 0.06,
            "steps": 60,
            "physics_ticks": 1,
            "mode": "listener",
            "trials": 6,
            "val_seeds": 8,
            "choice_weight": 20.0,
            "mix_fresh_frac": 0.5,
        },
        estimates={"agents_per_world": 2},
        smoke={
            "pop": 4,
            "elites": 2,
            "seeds": 2,
            "val_seeds": 2,
            "eval_seeds": 2,
            "eval_every": 1,
            "steps": 20,
            "trials": 2,
            "gens": 2,
            "grid": [14, 10, 14],
        },
        layout=_comm_layout,
        body=_comm_body,
        modes=("listener", "coev"),
        clones=True,
        smoke_suffix="-smoke",
    ),
)

STAGES: dict[str, Stage] = {stage.id: stage for stage in _DEFINITIONS}


def stage_from_summary(summary: Mapping) -> str | None:
    """Return the stage id of a summary that does not name its stage, or None."""
    # Both building stages write `stage4_pass`, so the later step-up stage must be checked first.
    return next((stage.id for stage in reversed(_DEFINITIONS) if stage.summary_key in summary), None)
