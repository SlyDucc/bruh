"""Initialize sandbox scenes from Sim's world presets."""

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world, world_presets
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASSES, pass_rates_for_ticks
from evolutionary_neural_networks.viewer.sandbox.agent_kinds import AGENT_KINDS as AGENT_KINDS
from evolutionary_neural_networks.viewer.sandbox.agent_kinds import make_sandbox_agent as make_sandbox_agent
from evolutionary_neural_networks.viewer.sandbox.scene_io import Scene, empty_bodies

PRESET_NAMES: tuple[str, ...] = (
    "empty",
    "ecosystem",
    "building",
    "step_up",
    "water_cycle",
    "fire_cycle",
    "plant_cycle",
    "support_collapse",
    "powder_flow",
    "comm",
    "wetland",
    "arid",
    "forest",
    "highlands",
    "patchwork",
    "groves",
    "valleys",
    "washes",
)


def available_presets() -> list[str]:
    """Keep the sandbox order and omit layouts the linked Sim library cannot build."""
    supported = world_presets()
    return [name for name in PRESET_NAMES if name in supported]


def build_preset_scene(
    name: str,
    grid: Config,
    chem: Chemistry,
    seed: int = 42,
    max_agents: int = 8,
    physics_ticks: int = 4,
) -> Scene:
    """Start a seeded scene with empty agent slots and all physics passes enabled."""
    choices = available_presets()
    if name not in choices:
        raise ValueError(f"unknown sandbox preset {name!r}; choices: {sorted(choices)}")
    seed = int(seed)
    return Scene(
        cells=generate_world(grid, chem, seed, preset=name).cells,
        bodies=empty_bodies(int(max_agents), BodyConfig()),
        seed=seed,
        tick=0,
        step=0,
        pass_enabled=(True,) * len(DEFAULT_PASSES),
        pass_rates=pass_rates_for_ticks(physics_ticks),
        agent_kinds=(),
        physics_ticks=int(physics_ticks),
        rng_key=rng.key(seed),
        preset=name,
    )
