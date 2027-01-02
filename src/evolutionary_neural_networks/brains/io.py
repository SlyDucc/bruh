"""Matter brain I/O: each brain reads a `BrainObs` and returns a `BrainAction`."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields
from typing import Any

import torch

from evolutionary_neural_networks.tensors import TensorRecord, tensor_record, tree_map

ARCHITECTURES = ("growing", "gru", "gru_memory", "lstm", "transformer")
CAMERA_FILTERS = 8
CAMERA_SECTORS = 3
CAMERA_INPUTS = CAMERA_SECTORS * CAMERA_FILTERS * 4
GRID_INPUTS = 8 * 8 * 4
N_ACTIONS = 13  # 7 senses/aims/signal + 6 interact choices (none, eat, pick up, place, dig, push)


def camera_noise(genome, carry):
    # Camera weights change the winning pixel. Keep the perturbation smaller than a hidden activation's.
    scale = 0.25 * torch.exp(genome["log_noise"]).clamp_max(1.0)
    return carry["camera_probe"] * scale[..., None, None]


def camera_bank(genome, carry):
    """Apply the very same perturbation that the next brain step will record, including for batched agents."""
    if not isinstance(genome, dict) or "camera_filters" not in genome:
        return None
    bank = genome["camera_filters"]
    if isinstance(carry, dict) and "camera_probe" in carry:
        bank = bank + carry["camera_shift"] + camera_noise(genome, carry)
    return bank


@tensor_record
class BrainObs(TensorRecord):
    """One matter observation: sensed material channels, scalar senses, and the modulator inputs."""

    spatial: torch.Tensor  # (K_cells, C_cell) normalized material property channels per sensed voxel
    scalar: torch.Tensor  # (K_scalar,) body senses including oxygen fraction
    aim_features: torch.Tensor  # (C_cell,) forward cell before the agent turns, moves or changes aim
    reward_delta: torch.Tensor  # () net energy and health change from the last step, supplied by the world
    born: torch.Tensor  # () True on the birth step
    camera: torch.Tensor | None = None  # RGB-D filter peaks, one set per viewing sector
    camera_grid: torch.Tensor | None = None  # Spatial detail for the input projection only

    def with_camera(self, features: torch.Tensor) -> BrainObs:
        """Keep the learned peaks separate so fixed-size motor and value heads retain their inputs."""
        grid = features[..., CAMERA_INPUTS:] if features.shape[-1] > CAMERA_INPUTS else None
        return self.replace(camera=features[..., :CAMERA_INPUTS], camera_grid=grid)

    @classmethod
    def zeros(cls, config: BrainConfig, *, device=None) -> BrainObs:
        """Build a single observation for initialization, including any vocal inputs."""
        return cls(
            spatial=torch.zeros((config.spatial_cells, config.spatial_channels), dtype=torch.float32, device=device),
            scalar=torch.zeros((config.scalar_inputs,), dtype=torch.float32, device=device),
            aim_features=torch.zeros((config.spatial_channels,), dtype=torch.float32, device=device),
            reward_delta=torch.zeros((), dtype=torch.float32, device=device),
            born=torch.zeros((), dtype=torch.bool, device=device),
            camera=torch.zeros(CAMERA_INPUTS, dtype=torch.float32, device=device) if config.camera else None,
            camera_grid=torch.zeros(GRID_INPUTS, dtype=torch.float32, device=device) if config.camera_grid else None,
        )


@tensor_record
class BrainAction(TensorRecord):
    """One matter action: `n_outputs` logits in (-1, 1) from `tanh`."""

    logits: torch.Tensor  # (N_out,)


def brain_result(logits: torch.Tensor, carry, updated):
    """Keep action logits and floating-point state at their declared precision."""
    if logits.dtype == torch.float64:

        def restore(old, new):
            return new.float() if old.dtype == torch.float32 and new.dtype == torch.float64 else new

        updated = tree_map(restore, carry, updated)
        logits = logits.float()
    return BrainAction(logits=logits), updated


@dataclass(frozen=True)
class BrainConfig:
    """Complete brain settings. Bare defaults retain the original growing brain semantics."""

    brain_io: str = "matter"
    architecture: str = "growing"
    spatial_cells: int = 54
    spatial_channels: int = 10
    scalar_inputs: int = 16
    n_outputs: int = N_ACTIONS
    retina_out_channels: int = 2
    hidden_max: int = 64
    init_conns: int = 8
    lifetime_rigl: bool = True
    hormones: int = 0
    hormones_phasic: bool = False
    stdp: bool = False
    synapse_levels: int = 0
    synapse_slots: int = 0
    candidates: int = 32
    retina: bool = False
    retina_evolve: bool = False
    retina_init_channels: int = 2
    salience_far_heads: int = 0
    salience_near_heads: int = 0
    salience_far_rays: bool = True
    predictive: bool = False
    inherit_decay: bool = False
    input_rules: bool = False
    mut_add_conn: float = 0.25
    mut_del_conn: float = 0.15
    mut_add_neuron: float = 0.08
    mut_del_neuron: float = 0.04
    mut_add_retina: float = 0.04
    mut_del_retina: float = 0.04
    residual_layers: int = 0
    projection_width: int = 0
    camera: bool = False
    camera_grid: bool = False
    td_value: bool = False
    plastic_layers: bool = False

    def __post_init__(self):
        if self.brain_io != "matter":
            raise ValueError("BRAIN_IO must be 'matter'")
        for field in fields(self):
            self._validate_field(field.name, field.default)
        if self.synapse_levels > 127:
            raise ValueError("GROW_SYNAPSE_LEVELS must be from 0 to 127")
        if self.synapse_slots and not self.synapse_levels:
            raise ValueError("GROW_SYNAPSE_SLOTS requires GROW_SYNAPSE_LEVELS")
        if self.synapse_levels and (self.predictive or (self.lifetime_rigl and not self.synapse_slots)):
            raise ValueError("GROW_SYNAPSE_LEVELS excludes predictive coding and dense lifetime RigL")
        if self.retina_evolve and not self.retina:
            raise ValueError("GROW_RETINA_EVOLVE requires GROW_RETINA")
        if self.retina_evolve and self.retina_init_channels > self.retina_out_channels:
            raise ValueError("GROW_RETINA_INIT_CHANNELS must be at most BRAIN_RETINA_OUT_CHANNELS")
        if self.inherit_decay and (self.synapse_levels or self.lifetime_rigl):
            raise ValueError("GROW_INHERIT_DECAY excludes GROW_SYNAPSE_LEVELS and GROW_LIFETIME_RIGL")
        self._validate_salience()
        self._validate_architecture()
        if self.plastic_layers and not self.projection_width:
            raise ValueError("GROW_PLASTIC_LAYERS needs an input projection")
        if self.camera and not self.projection_width:
            raise ValueError("GROW_CAMERA needs an input projection")
        if self.camera_grid and not self.camera:
            raise ValueError("GROW_CAMERA_GRID needs GROW_CAMERA")

    @property
    def grid_inputs(self) -> int:
        return GRID_INPUTS if self.camera_grid else 0

    def _validate_salience(self):
        if not (self.salience_far_heads or self.salience_near_heads):
            return
        if not self.retina:
            raise ValueError("GROW_SALIENCE_*_HEADS requires GROW_RETINA")
        if self.retina_evolve:
            raise ValueError("GROW_SALIENCE_*_HEADS excludes GROW_RETINA_EVOLVE")
        if self.spatial_cells != 54:
            raise ValueError("GROW_SALIENCE_*_HEADS requires BRAIN_SPATIAL_CELLS == 54")
        if self.spatial_channels < 8:
            raise ValueError("GROW_SALIENCE_*_HEADS requires BRAIN_SPATIAL_CHANNELS >= 8")

    def _validate_architecture(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"GROW_ARCHITECTURE must be one of {', '.join(ARCHITECTURES)}")
        if self.architecture == "growing":
            return
        on = [name for name in _GROWING_ONLY if getattr(self, name)]
        if on:
            raise ValueError(f"the {self.architecture} brain has no {', '.join(on)}")

    def _validate_field(self, name, default):
        value = getattr(self, name)
        key = _saved_key(name)
        if isinstance(default, float):
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
            if name.startswith("mut_") and value > 1:
                raise ValueError(f"{key} must be a probability")
        elif type(value) is not type(default):
            raise TypeError(f"{key} must be {type(default).__name__}")
        elif type(default) is int:
            minimum = int(
                name
                in {
                    "n_outputs",
                    "init_conns",
                    "retina_out_channels",
                    "retina_init_channels",
                    "spatial_channels",
                    "candidates",
                }
            )
            if value < minimum:
                raise ValueError(f"{key} must be at least {minimum}")

    @classmethod
    def from_dict(cls, saved: dict, *, defaults: BrainConfig | None = None) -> BrainConfig:
        """Overlay only explicitly saved keys before filling in field defaults, and warn about unknown keys."""
        if "GROW_RESIDUAL_LAYERS" in saved:
            saved = _legacy_depth(saved)
        unknown = sorted(set(saved) - set(_FIELDS) - _RETIRED_KEYS)
        if unknown:
            warnings.warn(f"ignoring unknown brain settings: {', '.join(unknown)}", stacklevel=2)
        values = defaults.to_dict() if defaults is not None else {}
        if "GROW_PROJECTION_WIDTH" in saved:
            # Checkpoints from before the camera use every column for local inputs and recurrent state.
            values["GROW_CAMERA"] = False
            values["GROW_CAMERA_GRID"] = False
            values["GROW_TD_VALUE"] = False
            values["GROW_PLASTIC_LAYERS"] = False
        values.update(saved)
        return cls(**{name: values[key] for key, name in _FIELDS.items() if key in values})

    def to_dict(self) -> dict:
        return {key: getattr(self, name) for key, name in _FIELDS.items()}


# Options that change how `GrowingBrain` works, so asking for one with another brain is a mistake.
_GROWING_ONLY = (
    "residual_layers",
    "projection_width",
    "camera",
    "camera_grid",
    "td_value",
    "plastic_layers",
    "inherit_decay",
    "input_rules",
    "retina_evolve",
    "salience_far_heads",
    "salience_near_heads",
    "synapse_levels",
    "predictive",
    "stdp",
)


def _legacy_depth(saved: dict) -> dict:
    """PR 456 included the projection in both the saved capacity and the inherited depth."""
    settings = saved.copy()
    depth = settings.pop("GROW_RESIDUAL_LAYERS")
    if "GROW_HIDDEN_LAYERS" in settings or type(depth) is not int:
        raise ValueError("expected one integer layer count")
    if settings.setdefault("GROW_PROJECTION_WIDTH", 0):
        if depth < 1:
            raise ValueError("a legacy projected genome requires at least one layer")
        depth -= 1
    settings["GROW_HIDDEN_LAYERS"] = depth
    return settings


def _saved_key(name):
    if name == "residual_layers":
        return "GROW_HIDDEN_LAYERS"
    if name == "brain_io":
        return "BRAIN_IO"
    prefix = (
        "BRAIN_"
        if name in {"spatial_cells", "spatial_channels", "scalar_inputs", "n_outputs", "retina_out_channels"}
        else "GROW_"
    )
    return prefix + name.upper()


_FIELDS = {_saved_key(f.name): f.name for f in fields(BrainConfig)}

# Older saved genomes hold these keys. `from_dict` drops them silently, because the matter world charges no such cost.
_RETIRED_KEYS = frozenset({"GROW_COST_SYNAPSE", "GROW_COST_NEURON", "GROW_COST_HORMONE"})


def matter_brain_config(
    spatial_cells: int = BrainConfig.spatial_cells,
    spatial_channels: int = BrainConfig.spatial_channels,
    scalar_inputs: int = BrainConfig.scalar_inputs,
    n_outputs: int = BrainConfig.n_outputs,
    retina_out_channels: int = BrainConfig.retina_out_channels,
    **overrides,
) -> BrainConfig:
    """Build matter settings, accepting established uppercase experiment options."""
    values: dict[str, Any] = dict(
        spatial_cells=spatial_cells,
        spatial_channels=spatial_channels,
        scalar_inputs=scalar_inputs,
        n_outputs=n_outputs,
        retina_out_channels=retina_out_channels,
        lifetime_rigl=False,
        hormones=4,
        hormones_phasic=True,
        retina=True,
    )
    if "GROW_RESIDUAL_LAYERS" in overrides:
        overrides = _legacy_depth(overrides)
        overrides.setdefault("GROW_CAMERA", False)
    aliases = {**_FIELDS, "hidden_layers": "residual_layers"}
    values.update({aliases.get(key, key): value for key, value in overrides.items()})
    if values.get("architecture", BrainConfig.architecture) == "growing":
        values.setdefault("residual_layers", 1)
        values.setdefault("projection_width", 256)
        values.setdefault("camera", bool(values["projection_width"]))
        values.setdefault("camera_grid", values["camera"])
    motor_links = values.get("projection_width", 0) * values["n_outputs"]
    values.setdefault("init_conns", motor_links if values.get("plastic_layers") and motor_links else 16)
    return BrainConfig(**values)
