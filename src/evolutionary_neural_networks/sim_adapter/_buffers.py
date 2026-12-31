"""Validate PyTorch storage and keep contiguous tensors alive while Sim borrows their addresses."""

import ctypes as ct
import math
from functools import cache, lru_cache

import torch
from torch import Tensor

from evolutionary_neural_networks._native import dispatch, function

from .chemistry import Chemistry, catalog_tables, material_names
from .fields import (
    BODY_DEFAULTS,
    HEAT_FIELDS,
    Airflow,
    Bodies,
    BodyConfig,
    Cells,
    FluidCells,
    HeatExchange,
    signal_array,
    signal_width,
)


class _ThermalConfig(ct.Structure):
    _fields_ = [
        ("reach", ct.c_int),
        ("wind_speed", ct.c_float),
        ("insulation", ct.c_float),
        ("heat_per_energy", ct.c_float),
        ("max_shiver", ct.c_float),
        ("airflow", ct.c_uint8),
        ("loss_response", ct.c_bool),
        ("simultaneous", ct.c_bool),
        ("max_active", ct.c_float),
    ]


class _Settings(ct.Structure):
    _fields_ = [
        *(
            (name, ct.c_int)
            for name in ("worlds", "x", "y", "z", "agents", "flow", "rates", "color", "energy", "toxicity")
        ),
        ("options", ct.POINTER(ct.c_double)),
        ("tables", ct.POINTER(ct.c_void_p)),
        ("season_ticks", ct.c_int),
        ("thermal", _ThermalConfig),
    ]


class _Field(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("bytes", ct.c_size_t)]


class _Buffers(ct.Structure):
    _fields_ = [("data", ct.POINTER(_Field)), ("count", ct.c_size_t)]


@cache
def _require_seasons(*, heat=False):
    try:
        size = function("bruh_settings_size", ct.c_size_t)()
        # The original one-byte wind flag and the model number have the same size.
        if heat and function("bruh_airflow_version", ct.c_int)() != Airflow.VENTILATED:
            raise RuntimeError("Incompatible Sim airflow model. Rebuild bruh or check BRUH_LIBRARY.")
        # The loss response switch occupies former padding, so a size check alone cannot detect older bindings.
        if heat and function("bruh_regulation_version", ct.c_int)() != 2:
            raise RuntimeError("Incompatible Sim heat regulation. Rebuild bruh or check BRUH_LIBRARY.")
    except AttributeError:
        size = 0
    if size != ct.sizeof(_Settings):
        raise RuntimeError("Seasonal physics requires a matching Sim adapter. Rebuild bruh or check BRUH_LIBRARY.")


@cache
def _require_solar():
    # Older feedback calls interpret trailing buffers as pose or bite records.
    try:
        version = function("bruh_solar_version", ct.c_int)()
    except AttributeError:
        version = 0
    if version != 1:
        raise RuntimeError("Incompatible Sim solar buffers. Rebuild bruh or check BRUH_LIBRARY.")


def check_season_ticks(ticks):
    if type(ticks) is not int or not 0 <= ticks < 2**31:
        raise ValueError(f"invalid season_ticks {ticks}")
    if ticks:
        _require_seasons()


@cache
def _options(cfg: BodyConfig):
    values = []
    for name in BODY_DEFAULTS:
        value = getattr(cfg, name)
        if type(value) is int and not -(2**31) <= value < 2**31:
            raise ValueError(f"{name} exceeds Sim's index range")
        values.append(value)
    return (ct.c_double * len(values))(*values)


@cache
def _catalog_shapes():
    return {name: (value.shape, torch.from_numpy(value).dtype) for name, value in catalog_tables().items()}


@lru_cache(maxsize=32)
def _tables(chem, batch, device):
    """Pin contiguous task tables together with the pointer array passed to Sim."""
    if chem.names != material_names():
        raise ValueError("catalog names must follow Sim material order")
    tensors = []
    per_world = set()
    for name, (shape, dtype) in _catalog_shapes().items():
        tensor = getattr(chem, name)
        if batch and name in ("color", "energy", "toxicity") and tensor.shape == (*batch, *shape):
            per_world.add(name)
        elif tensor.shape != shape:
            raise ValueError(f"expected {name} shape {shape}, got {tensor.shape}")
        if tensor.device != device or tensor.dtype != dtype:
            raise ValueError(f"expected {name} on {device} as {dtype}, got {tensor.device} {tensor.dtype}")
        # A detached view keeps the allocation alive even if the caller replaces a tensor's storage.
        tensors.append(tensor.contiguous().detach())
    pointers = (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    return pointers, tensors, tuple(k in per_world for k in ("color", "energy", "toxicity"))


def _cell_layout(shape: tuple[int, ...], flow: bool):
    batch = shape[:-3]
    x, y, z = shape[-3:]
    coarse = (*batch, x // 2, y // 2, z // 2)
    fields = {
        "material": (shape, torch.uint8),
        "temp": (shape, torch.bfloat16),
        "charge": (shape, torch.int8),
        "burn": (shape, torch.uint8),
        "age": (shape, torch.uint8),
        "light": (shape, torch.bfloat16),
        "odor": (coarse, torch.bfloat16),
        "sound": (coarse, torch.bfloat16),
        "dig_progress": (shape, torch.uint8),
        "moisture": (shape, torch.uint8),
    }
    if flow:
        faces = ((*batch, 3, x, y, z), torch.float32)
        exchange = ((*batch, x, y - 1, z), torch.float32)
        fields.update(
            pressure_pa=(shape, torch.float32),
            velocity_m_s=faces,
            displacement=faces,
            exchange_m_s=exchange,
            exchange_displacement=exchange,
        )
    return fields


def _body_layout(rows, cfg):
    slots = (*rows, cfg.inventory_size)
    real, flag, byte = (rows, torch.float32), (rows, torch.bool), (slots, torch.uint8)
    return {
        "pos": ((*rows, 3), torch.int32),
        "facing": (rows, torch.int32),
        "energy": real,
        "health": real,
        "body_temp": real,
        "grounded": flag,
        "inv_mat": byte,
        "inv_temp": (slots, torch.bfloat16),
        "inv_age": byte,
        "inv_burn": byte,
        "inv_has": (slots, torch.bool),
        "alive": flag,
        "signal": ((*rows, signal_width(cfg)), torch.float32),
        "oxygen": real,
        "inv_moisture": byte,
    }


_DEFAULT_BODY = BodyConfig()
_OUTPUT = object()


class Buffers:
    """One dispatch on a batch of equally shaped worlds."""

    def __init__(self, shape, chem: Chemistry, flow=False, agents=1, body=_DEFAULT_BODY, rates=True, *, season_ticks=0):
        self.shape = tuple(shape)
        self.batch = self.shape[:-3]
        self.rows = (*self.batch, agents)
        self.body = body
        self.flow = flow
        self.device = chem.state.device
        self.storage: list[Tensor | None] = []
        dims = (math.prod(self.batch), *self.shape[-3:], agents)
        if len(dims) != 5 or not all(0 < n < 2**31 for n in dims):
            raise ValueError(f"invalid world shape {self.shape} with {agents} agents")
        check_season_ticks(season_ticks)
        self.catalog = _tables(chem, self.batch, self.device)
        pointers, _, flags = self.catalog
        self.settings = _Settings(*dims, flow, rates, *flags, _options(body), pointers, season_ticks)

    def add(self, name, value, shape, dtype):
        """Use the same field layout for allocating results and checking caller-owned inputs."""
        if value is _OUTPUT:
            value = torch.empty(shape, dtype=dtype, device=self.device)
        elif not isinstance(value, Tensor):
            raise ValueError(f"expected {name} tensor, got {type(value).__name__}")
        elif value.shape != shape or value.dtype != dtype or value.device != self.device:
            raise ValueError(
                f"expected {name} {shape} {dtype} on {self.device}, got {value.shape} {value.dtype} on {value.device}"
            )
        tensor = value.contiguous()
        self.storage.append(tensor)
        return tensor

    def output(self, name, shape, dtype):
        return self.add(name, _OUTPUT, shape, dtype)

    def heat(self, heat: HeatExchange) -> int:
        """Pack thermal buffers and return the matching feedback flags for bindings/feedback.h."""
        _require_seasons(heat=True)
        if type(heat.reach) is not int or not 0 < heat.reach < min(self.shape[-3], self.shape[-1]):
            raise ValueError("Wind reach must fit inside the map")
        if not isinstance(heat.airflow, Airflow):
            raise ValueError("Expected an Airflow model")
        if type(heat.loss_response) is not bool:
            raise ValueError("Expected a boolean loss response setting")
        if type(heat.simultaneous) is not bool:
            raise ValueError("Expected a boolean simultaneous heat setting")
        if not heat.readings.is_contiguous():
            raise ValueError("Heat readings must be contiguous for in-place recording")
        self.settings.thermal = _ThermalConfig(
            heat.reach,
            heat.wind_speed,
            heat.insulation,
            heat.heat_per_energy,
            heat.max_shiver,
            heat.airflow,
            heat.loss_response,
            heat.simultaneous,
            heat.max_active,
        )
        self.add("outdoor", heat.outdoor, self.batch, torch.float32)
        self.add("direction", heat.direction, self.batch, torch.int32)
        self.add("heat readings", heat.readings, (*self.rows, len(HEAT_FIELDS)), torch.float32)
        if (heat.effort is None) != (heat.active_cost is None):
            raise ValueError("Provide both heating commands and the cost output")
        flags = 4
        if heat.active_cost is not None:
            if not heat.active_cost.is_contiguous():
                raise ValueError("Expected a contiguous output for voluntary heating costs")
            self.add("heating effort", heat.effort, self.rows, torch.float32)
            self.add("heating cost", heat.active_cost, self.rows, torch.float32)
            flags |= 8
        return flags | self._solar(heat)

    def _solar(self, heat: HeatExchange) -> int:
        if heat.solar is None and heat.solar_gain is None:
            return 0
        _require_solar()
        flags = 0
        if heat.solar is not None:
            self.add("solar", heat.solar, self.batch, torch.float32)
            flags |= 16
        if heat.solar_gain is not None:
            if not heat.solar_gain.is_contiguous():
                raise ValueError("Expected a contiguous output for absorbed solar heat")
            self.add("solar gain", heat.solar_gain, self.rows, torch.float32)
            flags |= 32
        return flags

    def optional(self, name, value, shape, dtype):
        if value is None:
            self.storage.append(None)
        else:
            self.add(name, value, shape, dtype)

    def cells(self, source=None) -> Cells:
        if source is not None and isinstance(source, FluidCells) != self.flow:
            raise ValueError("inconsistent fluid fields")
        fields = {}
        for name, (shape, dtype) in _cell_layout(self.shape, self.flow).items():
            value = _OUTPUT if source is None else getattr(source, name)
            if value is None:
                if name not in ("moisture", "dig_progress"):
                    raise ValueError(f"missing {name}")
                value = torch.zeros(shape, dtype=dtype, device=self.device)
            fields[name] = self.add(name, value, shape, dtype)
        return FluidCells(**fields) if self.flow else Cells(**fields)

    def bodies(self, source=None) -> Bodies:
        if source is not None:
            moisture = source.inv_moisture if source.inv_moisture is not None else torch.zeros_like(source.inv_mat)
            source = source.replace(
                signal=signal_array(source, self.body), oxygen=source.oxygen_fraction(), inv_moisture=moisture
            )
        fields = {}
        for name, (shape, dtype) in _body_layout(self.rows, self.body).items():
            value = _OUTPUT if source is None else getattr(source, name)
            fields[name] = self.add(name, value, shape, dtype)
        return Bodies(**fields)

    def clocks(self, key=_OUTPUT, tick=_OUTPUT, step=_OUTPUT):
        return (
            self.add("key", key, (*self.batch, 2), torch.int32),
            self.add("tick", tick, self.batch, torch.int32),
            self.add("step", step, self.batch, torch.int32),
        )

    def actions(self, actions):
        self.add("motion", actions.motion, (*self.rows, 6), torch.float32)
        self.add("interaction", actions.interaction, self.rows, torch.uint8)
        self.add("signal", actions.signal, (*self.rows, signal_width(self.body)), torch.float32)

    def clock(self, value):
        if isinstance(value, int):
            return torch.full(self.batch, ct.c_int32(value).value, dtype=torch.int32, device=self.device)
        return torch.as_tensor(value, dtype=torch.int32, device=self.device).expand(self.batch)

    def workspace(self, kind):
        size = ct.c_size_t()
        call = function("workspace_size", ct.c_char_p, ct.POINTER(_Settings), ct.c_int, ct.POINTER(ct.c_size_t))
        error = call(ct.byref(self.settings), kind, ct.byref(size))
        if error:
            raise ValueError(error.decode())
        self.output("workspace", (size.value,), torch.uint8)

    def call(self, name, *options):
        fn = function(
            "bruh_" + name, ct.c_char_p, ct.c_bool, ct.c_void_p, ct.POINTER(_Settings), _Buffers, ct.POINTER(ct.c_int)
        )
        fields = (_Field * len(self.storage))(
            *((None, 0) if x is None else (x.data_ptr(), x.nbytes) for x in self.storage)
        )
        args = (ct.c_int * len(options))(*options)
        dispatch(fn, self.device, ct.byref(self.settings), _Buffers(fields, len(fields)), args)
