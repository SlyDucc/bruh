"""Owns the sandbox world: cells, bodies, agent slots, random key, pass settings, and undo history."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.agents.bodies import Bodies, BodyConfig, compute_grounded
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config, FluidCells, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASSES, pass_rates_for_ticks
from evolutionary_neural_networks.tensors import as_numpy, updated
from evolutionary_neural_networks.viewer.limits import MAX_SEED, check_int
from evolutionary_neural_networks.viewer.sandbox.body_slots import place_body, resize_bodies
from evolutionary_neural_networks.viewer.sandbox.edit_history import EditHistory
from evolutionary_neural_networks.viewer.sandbox.scene_io import PASS_NAMES, Scene, apply_edit, empty_bodies
from evolutionary_neural_networks.viewer.sandbox.settings import (
    DEFAULT_CAPACITY_FLOOR,
    DEFAULT_PHYSICS_TICKS,
    MAX_PHYSICS_TICKS,
    SandboxSimConfig,
)
from evolutionary_neural_networks.viewer.saved_genome import load_saved_genome, resolve_physics_ticks


class SlotBrain(NamedTuple):
    """The brain of one agent slot."""

    kind: str
    brain: Any
    params: Any
    carry: Any


class SandboxState:
    """The one owner of the world. Other modules read its properties and change it through its methods.

    It knows nothing of threads: callers hold the step lock of `StepGate` around each change.
    """

    def __init__(self, config: SandboxSimConfig, *, chem: Chemistry | None = None):
        """Build the preset or empty initial scene."""
        saved = None if config.genome_path is None else load_saved_genome(config.genome_path)
        saved_flow = None if saved is None else saved.fluid_flow
        self._config = config
        self._fluid_flow = bool(saved_flow if config.fluid_flow is None else config.fluid_flow)
        self._chem = chem if chem is not None else compile_catalog()
        if saved is not None:
            self._chem = saved.chemistry(self._chem)
        self._base_body = BodyConfig() if saved is None else saved.body
        self._loaded_genome = None if saved is None else saved.genome
        self._loaded_cfg = None if saved is None else saved.brain
        self._grid = Config(config.size_x, config.size_y, config.size_z)
        self._capacity = max(int(config.num_agents), DEFAULT_CAPACITY_FLOOR)
        ticks = resolve_physics_ticks(config.physics_ticks, saved, DEFAULT_PHYSICS_TICKS)
        self._start_ticks = self._physics_ticks = check_int(ticks, 1, MAX_PHYSICS_TICKS, "physics_ticks")
        self._pass_enabled: tuple[bool, ...] = (True,) * len(DEFAULT_PASSES)
        self._pass_rates: tuple[int, ...] = pass_rates_for_ticks(self._physics_ticks)
        self._scene_gen = 0
        self._preset: str | None = None
        self._cached_preset: tuple[tuple[str, Config, int], Scene] | None = None
        self._edits = EditHistory()
        self._snapshot: Scene | None = None
        self._brains: dict[int, tuple] = {}
        self._changed_slots: set[int] = set()  # Slots with a new occupant since the current step began.

        seed = check_int(config.seed, 0, MAX_SEED, "seed")
        if config.preset is not None:
            self._apply_scene(self._preset_scene(config.preset, self._grid, seed))
        else:
            self._apply_empty(seed)

    # ----- reads -----

    @property
    def chem(self) -> Chemistry:
        return self._chem

    @property
    def body_cfg(self) -> BodyConfig:
        return self._body_cfg

    @property
    def grid(self) -> Config:
        """The grid that the sandbox started with. A preset or an import can have another shape."""
        return self._grid

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def cells(self) -> Cells:
        return self._cells

    @property
    def bodies(self) -> Bodies:
        return self._bodies

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(size) for size in self._cells.material.shape)

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def step(self) -> int:
        return self._step

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def rng_key(self) -> torch.Tensor:
        return self._rng_key

    @property
    def physics_ticks(self) -> int:
        return self._physics_ticks

    @property
    def pass_enabled(self) -> tuple[bool, ...]:
        return self._pass_enabled

    @property
    def pass_rates(self) -> tuple[int, ...]:
        return self._pass_rates

    @property
    def last_reward(self) -> torch.Tensor:
        """The reward of each slot from the last step, shape `(capacity,)`."""
        return self._last_reward

    @property
    def scene_gen(self) -> int:
        """A count that grows when another world replaces this one. A step that sees it change must not commit."""
        return self._scene_gen

    @property
    def has_genome(self) -> bool:
        return self._loaded_genome is not None

    def agent_kinds(self) -> list[str]:
        """Return the agent kinds that this sandbox can spawn."""
        # Loads on first use: the module pulls in the brain packages.
        from evolutionary_neural_networks.viewer.sandbox.agent_kinds import available_kinds

        return available_kinds(self.has_genome)

    def status(self) -> dict:
        """Return the world fields of the page status."""
        return {
            "step": self._step,
            "tick": self._tick,
            "seed": self._seed,
            "physics_ticks": self._physics_ticks,
            "pass_enabled": list(self._pass_enabled),
            "pass_rates": list(self._pass_rates),
            "undo_depth": self._edits.undo_depth,
            "redo_depth": self._edits.redo_depth,
            "has_snapshot": self._snapshot is not None,
            "preset": self._preset,
            "agent_kinds": self.agent_kinds(),
        }

    # ----- whole scenes -----

    def scene(self) -> Scene:
        """Return the current world as a scene that can be saved or restored."""
        return Scene(
            cells=self._cells,
            bodies=self._bodies,
            seed=self._seed,
            tick=self._tick,
            step=self._step,
            pass_enabled=self._pass_enabled,
            pass_rates=self._pass_rates,
            agent_kinds=tuple(kind or "" for kind in self._kinds),
            physics_ticks=self._physics_ticks,
            rng_key=self._rng_key,
            preset=self._preset,
        )

    def import_scene(self, scene: Scene) -> None:
        """Replace the world with a loaded scene, and take over its fluid solver."""
        self._check_agent_kinds(scene)
        self._apply_scene(scene, imported=True)
        self._forget_past()

    def load_preset(self, name: str, grid: Config, seed: int) -> None:
        self._apply_scene(self._preset_scene(name, grid, seed), preset=name)
        self._forget_past()

    def reset(self, seed: int) -> None:
        """Build the current preset, or the empty world, again from `seed`."""
        if self._preset is not None:
            self._apply_scene(self._preset_scene(self._preset, Config(*self.shape), seed))
        else:
            self._apply_empty(seed)
        self._forget_past()

    def save_snapshot(self) -> None:
        self._snapshot = self.scene()

    def restore_snapshot(self) -> None:
        if self._snapshot is None:
            raise ValueError("no snapshot to restore")
        self._apply_scene(self._snapshot)
        self._edits.clear()  # Those edits belong to the world before the restore.

    def _forget_past(self) -> None:
        self._edits.clear()
        self._snapshot = None

    def _prepare_cells(self, cells: Cells) -> Cells:
        return enable_flow(cells, self._chem) if self._fluid_flow else cells

    def _preset_scene(self, name: str, grid: Config, seed: int) -> Scene:
        """Reuse the last pristine preset before applying the current fluid solver."""
        from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

        key = (name, grid, seed)
        if self._cached_preset is not None and self._cached_preset[0] == key:
            return self._cached_preset[1]
        scene = build_preset_scene(
            name, grid, self._chem, seed=seed, max_agents=self._capacity, physics_ticks=self._start_ticks
        )
        self._cached_preset = (key, scene)
        return scene

    def _check_agent_kinds(self, scene: Scene) -> None:
        """Refuse a scene with a living agent that this sandbox cannot build, before it replaces the world."""
        known = self.agent_kinds()
        alive = as_numpy(scene.bodies.alive, dtype=bool)[: self._capacity]
        for kind, living in zip(scene.agent_kinds or (), alive, strict=False):
            if living and kind == "genome" and not self.has_genome:
                raise ValueError("the scene has a genome agent: start the sandbox with a genome to open it")
            if living and kind and kind not in known:
                raise ValueError(f"unknown agent kind in the scene: {kind!r}")

    def _apply_scene(self, scene: Scene, preset: str | None = None, *, imported: bool = False) -> None:
        bodies = resize_bodies(scene.bodies, self._capacity, self._base_body.inventory_size)
        seed, tick, step = int(scene.seed), int(scene.tick), int(scene.step)
        enabled = [bool(v) for v in (scene.pass_enabled or ())]
        rates = [int(v) for v in (scene.pass_rates or ())]
        size = len(self._pass_enabled)
        if any(rate < 1 or rate > 2**31 - 1 for rate in rates):
            raise ValueError("invalid scene pass rate")
        ticks = int(scene.physics_ticks or 0)
        if imported:
            self._fluid_flow = isinstance(scene.cells, FluidCells)
        self._cells, self._bodies = self._prepare_cells(scene.cells), bodies
        self._body_cfg = replace(self._base_body, inventory_size=bodies.inv_has.shape[1])
        self._seed, self._tick, self._step = seed, tick, step
        self._pass_enabled = tuple((enabled + [True] * size)[:size])
        self._pass_rates = tuple((rates + [1] * size)[:size])
        if 1 <= ticks <= MAX_PHYSICS_TICKS:
            self._physics_ticks = ticks
        self._scene_gen += 1
        self._rng_key = scene.rng_key if scene.rng_key is not None else rng.key(seed)
        self._reset_slots([kind or None for kind in (scene.agent_kinds or ())])
        self._preset = preset if preset is not None else scene.preset

    def _apply_empty(self, seed: int) -> None:
        self._cells = self._prepare_cells(initial_cells(self._grid, self._chem))
        self._body_cfg = self._base_body
        self._bodies = empty_bodies(self._capacity, self._body_cfg)
        self._seed, self._tick, self._step = seed, 0, 0
        self._rng_key = rng.key(seed)
        self._reset_slots()
        self._scene_gen += 1

    # ----- page edits -----

    def edit_cells(self, edit: dict, stroke: str | None) -> None:
        """Apply one brush edit and add it to the undo history. Edits of one `stroke` undo together."""
        cells = apply_edit(self._cells, edit, self._chem)
        self._edits.record(self._cells, cells, stroke)
        self._cells = cells

    def undo(self) -> None:
        self._cells = self._edits.undo(self._cells, self._chem)

    def redo(self) -> None:
        self._cells = self._edits.redo(self._cells, self._chem)

    def set_passes(self, enabled=None, rates=None) -> None:
        """Change pass flags and rates together. Each is a full list, a dict by pass name, or None to keep it."""
        new_enabled = self._pass_enabled if enabled is None else _pass_values(enabled, self._pass_enabled, "enabled")
        new_rates = self._pass_rates if rates is None else _pass_values(rates, self._pass_rates, "rates")
        self._pass_enabled, self._pass_rates = new_enabled, new_rates

    def set_physics_ticks(self, ticks: int) -> None:
        check_int(ticks, 1, MAX_PHYSICS_TICKS, "physics_ticks")
        if self._pass_rates == pass_rates_for_ticks(self._physics_ticks):  # Keep rates that the page changed.
            self._pass_rates = pass_rates_for_ticks(ticks)
        self._physics_ticks = ticks

    # ----- agent slots -----

    def spawn_agent(self, kind: str, pos: tuple[int, int, int], facing: int, slot: int | None = None) -> None:
        """Put a new agent in `slot`, or in the first free slot."""
        alive = as_numpy(self._bodies.alive, dtype=bool)
        if slot is not None:
            check_int(slot, 0, self._capacity - 1, "slot")
            if alive[slot]:
                raise ValueError(f"agent slot {slot} is occupied")
        else:
            free = np.nonzero(~alive)[0]
            if len(free) == 0:
                raise ValueError("no free agent slot")
            slot = int(free[0])
        brain, params = self._make_agent(kind)
        bodies = place_body(self._bodies, slot, pos, facing, self._body_cfg)
        bodies = bodies.replace(grounded=compute_grounded(bodies, self._cells, self._chem))
        self._set_slot(bodies, slot, kind, (brain, params, self._new_carry(brain)))

    def remove_agent(self, slot: int) -> None:
        check_int(slot, 0, self._capacity - 1, "slot")
        self._set_slot(self._bodies.replace(alive=updated(self._bodies.alive, slot, False)), slot, None, None)

    def clear_agents(self) -> None:
        self._bodies = self._bodies.replace(alive=torch.zeros_like(self._bodies.alive))
        self._reset_slots()

    def living_brains(self, alive: np.ndarray) -> dict[int, SlotBrain]:
        """Return the brain of each living slot. A loaded scene has bodies without brains, which are built here."""
        brains = {}
        for slot in np.flatnonzero(alive).tolist():
            kind = self._kinds[slot] or "random"
            if slot not in self._brains:
                brain, params = self._make_agent(kind)
                self._brains[slot] = (brain, params, self._new_carry(brain))
            brains[slot] = SlotBrain(kind, *self._brains[slot])
        return brains

    def update_carry(self, slot: int, carry) -> None:
        brain, params, _ = self._brains[slot]
        self._brains[slot] = (brain, params, carry)

    def _make_agent(self, kind: str) -> tuple:
        from evolutionary_neural_networks.viewer.sandbox.agent_kinds import make_sandbox_agent

        return make_sandbox_agent(kind, self._loaded_genome, self._loaded_cfg, self._body_cfg.vision_rays)

    def _new_carry(self, brain):
        next_key, key = rng.split(self._rng_key)
        carry = brain.initialize_carry(key, None)
        self._rng_key = next_key
        return carry

    def _reset_slots(self, kinds: list[str | None] | None = None) -> None:
        """Reset all agent state outside the bodies when clearing or loading a scene."""
        self._kinds = ((kinds or []) + [None] * self._capacity)[: self._capacity]
        self._brains.clear()
        self._last_reward = torch.zeros_like(self._bodies.energy)

    def _set_slot(self, bodies: Bodies, slot: int, kind: str | None, entry: tuple | None) -> None:
        """Start a fresh reward history whenever a slot changes occupants."""
        self._bodies, self._last_reward = bodies, updated(self._last_reward, slot, 0)
        self._kinds[slot] = kind
        self._changed_slots.add(slot)
        if entry is None:
            self._brains.pop(slot, None)
        else:
            self._brains[slot] = entry

    # ----- stepping -----

    def begin_step(self) -> None:
        """Start to record which slots change occupants during this step."""
        self._changed_slots.clear()

    def store_cells(self, cells: Cells) -> None:
        """Store the cells of an unfinished step, so that a waiting edit applies to them."""
        self._cells = cells

    def store_bodies(self, bodies: Bodies) -> None:
        """Store the bodies of an unfinished step."""
        if bodies.alive.shape != (self._capacity,):
            raise ValueError("unexpected number of body slots")
        self._bodies = bodies

    def finish_physics(self, cells: Cells, ticks: int, next_key: torch.Tensor) -> None:
        """Commit `ticks` physics ticks and the random key for the next step."""
        self._cells = cells
        self._tick += ticks
        self._rng_key = next_key

    def finish_step(
        self,
        cells: Cells,
        ticks: int,
        next_key: torch.Tensor,
        settled: tuple[Bodies, torch.Tensor] | None = None,
    ) -> None:
        """Commit one agent step. `settled` holds the bodies and rewards `(capacity,)`, or None without agents.

        A slot that changed occupants during the step gets no reward, because it would compare two different agents.
        """
        if settled is not None:
            bodies, rewards = settled
            if rewards.shape != (self._capacity,):
                raise ValueError("reward count must match body slots")
            self.store_bodies(bodies)
            for slot in self._changed_slots:
                rewards = updated(rewards, slot, 0)
            self._last_reward = rewards
        self.finish_physics(cells, ticks, next_key)
        self._step += 1


def _pass_values(value, current: tuple, label: str) -> tuple:
    """Return the validated flags (`label` "enabled") or rates of all passes, in `PASS_NAMES` order."""

    def check(item):
        if label != "enabled":
            return check_int(item, 1, 2**31 - 1, "rate")
        if not isinstance(item, bool):
            raise ValueError("enabled entries must be booleans")
        return item

    names = list(PASS_NAMES)
    if isinstance(value, dict):
        out = list(current)
        for name, item in value.items():
            if name not in names:
                raise ValueError(f"unknown pass: {name!r}")
            out[names.index(name)] = check(item)
        return tuple(out)
    if isinstance(value, (list, tuple)):
        if len(value) != len(names):
            raise ValueError(f"{label} must have {len(names)} entries aligned with pass_names")
        return tuple(check(item) for item in value)
    raise ValueError(f"{label} must be a list or an object keyed by pass name")
