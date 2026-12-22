"""Scenario task families: terrain, gates, stages, comms, and building tasks."""

from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells, material_id

from .building import build_building_cells, dam_standing, make_building_rollout
from .comm import (
    build_comm_cells,
    comm_chem,
    food_side_draw,
    make_comm_rollout,
    signal_mutual_info_bits,
)
from .scripted_tasks import (
    batched_params,
    build_adaptation_task,
    build_depth_task,
    build_reachable_task,
    chain_completed,
    chain_parts,
    init_state,
    interaction_detectors,
    make_trace_fn,
    mean_food,
    phase_chems,
    post_shift_food,
)
from .stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    init_population_from_genome,
    make_stage2_rollout,
    stage2_chems,
)
from .stage3 import build_stage3_cells, make_stage3_rollout, stage3_flags
from .step_up import build_step_up_cells, make_step_up_rollout, step_up_chem

__all__ = [
    "batched_params",
    "build_adaptation_task",
    "build_building_cells",
    "build_comm_cells",
    "build_depth_task",
    "build_ecosystem_cells",
    "build_reachable_task",
    "build_stage2_cells",
    "build_stage3_cells",
    "build_step_up_cells",
    "chain_completed",
    "chain_parts",
    "comm_chem",
    "dam_standing",
    "draw_shift_schedule",
    "food_side_draw",
    "init_population_from_genome",
    "init_state",
    "interaction_detectors",
    "make_building_rollout",
    "make_comm_rollout",
    "make_stage2_rollout",
    "make_stage3_rollout",
    "make_step_up_rollout",
    "make_trace_fn",
    "material_id",
    "mean_food",
    "phase_chems",
    "post_shift_food",
    "signal_mutual_info_bits",
    "stage2_chems",
    "stage3_flags",
    "step_up_chem",
]
