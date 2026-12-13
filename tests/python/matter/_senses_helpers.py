"""Shared builders and frozen reference helpers for the senses test modules."""

import math
from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world

CFG = BodyConfig()
NEAR_CENTER = 13
NEAR_AHEAD = 22


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(chem, placements=None, size=8) -> Cells:
    """Return initial cells with named materials placed by coordinate."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in (placements or {}).items():
        material[coord] = _mid(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _bodies(positions, facing=None, alive=None, inv=None) -> Bodies:
    """Build bodies at fixed positions, with optional fields per body."""
    count = len(positions)
    bodies = Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.asarray(facing or [0] * count, dtype=jnp.int32),
        energy=jnp.full((count,), 100.0, dtype=jnp.float32),
        health=jnp.full((count,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((count,), 20.0, dtype=jnp.float32),
        grounded=jnp.ones((count,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_temp=jnp.zeros((count, 1), dtype=jnp.bfloat16),
        inv_age=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_burn=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_has=jnp.zeros((count, 1), dtype=jnp.bool_),
        alive=jnp.asarray(alive or [True] * count, dtype=jnp.bool_),
    )
    for i, entry in enumerate(inv or [None] * count):
        if entry is None:
            continue
        mat, temp, has = entry
        bodies = bodies.replace(
            inv_mat=bodies.inv_mat.at[i, 0].set(jnp.uint8(mat)),
            inv_temp=bodies.inv_temp.at[i, 0].set(jnp.bfloat16(temp)),
            inv_has=bodies.inv_has.at[i, 0].set(jnp.bool_(has)),
        )
    return bodies


def _reference_rotate(patch, facing):
    """Frozen copy of the pre-perf-2 patch rotation."""
    rot1 = patch.transpose(2, 1, 0, 3)[:, :, ::-1, :]
    rot2 = patch[::-1, :, ::-1, :]
    rot3 = patch.transpose(2, 1, 0, 3)[::-1, :, :, :]
    rot = jnp.where(facing == 0, patch, jnp.where(facing == 1, rot1, jnp.where(facing == 2, rot2, rot3)))
    if patch.shape[-1] > 9:
        rot = rot.at[2, 4, 4, 9].set(jnp.float32(0.0))
    return rot


def _los_flat(cell) -> int:
    """Return the flat patch index for one patch cell coordinate."""
    return cell[0] * 81 + cell[1] * 9 + cell[2]


def _los_voxels(center, delta):
    """Return crossings, event times, traversed voxels, and interior voxels for one cell."""
    crossings = {}
    for axis in range(3):
        if delta[axis] == 0:
            continue
        lo = min(center[axis], center[axis] + delta[axis])
        hi = max(center[axis], center[axis] + delta[axis])
        plane = math.floor(lo) + 1
        while plane < hi:
            t = (Fraction(plane) - center[axis]) / delta[axis]
            crossings.setdefault(t, set()).add(axis)
            plane += 1
    events = sorted(crossings)
    bounds = [Fraction(0), *events, Fraction(1)]
    voxels = []
    for i in range(len(bounds) - 1):
        mid = (bounds[i] + bounds[i + 1]) / 2
        voxels.append(tuple(math.floor(center[c] + delta[c] * mid) for c in range(3)))
    mids = []
    for voxel in voxels[1:-1]:
        if voxel not in mids:
            mids.append(voxel)
    return crossings, events, voxels, mids


def _los_edge_flanks(pre, post, axes):
    """Return the two flanking voxels of one edge-gate crossing."""
    flanks = []
    for a_val in (pre[axes[0]], post[axes[0]]):
        for b_val in (pre[axes[1]], post[axes[1]]):
            cell = list(pre)
            cell[axes[0]] = a_val
            cell[axes[1]] = b_val
            cell = tuple(cell)
            if cell not in (pre, post):
                flanks.append(cell)
    return flanks


def _los_fill_vertex_gate(vtx_gates, idx, vtx_idx, pre, post) -> None:
    """Fill one vertex-gate slot with the six two-step paths through the cube."""
    for j, perm in enumerate(permutations(range(3))):
        p1 = list(pre)
        p1[perm[0]] = post[perm[0]]
        p2 = list(p1)
        p2[perm[1]] = post[perm[1]]
        vtx_gates[idx, vtx_idx, j] = [_los_flat(tuple(p1)), _los_flat(tuple(p2))]


def _reference_los_tables():
    """Exact rational segment-plane LOS tables, built independently here.

    For each patch cell, the center-to-center segment from the eye at
    (2, 4, 4) is walked with fractions.Fraction plane-crossing times.
    Sub-interval midpoints give the interior voxels whose open interior
    the segment traverses. An instant crossing exactly two planes gives
    one edge gate (the two flanking voxels). An instant crossing all
    three planes gives one vertex gate (the six two-step paths through
    the surrounding 2 by 2 by 2 cube). Unused slots pad with flat 202,
    the eye cell, which always reads see-through.
    """
    eye = (2, 4, 4)
    center = (Fraction(5, 2), Fraction(9, 2), Fraction(9, 2))
    interior = np.full((729, 12), 202, dtype=np.int32)
    edge_gates = np.full((729, 4, 2), 202, dtype=np.int32)
    vtx_gates = np.full((729, 4, 6, 2), 202, dtype=np.int32)
    for f in range(9):
        for u in range(9):
            for r in range(9):
                delta = (f - eye[0], u - eye[1], r - eye[2])
                if delta == (0, 0, 0):
                    continue
                crossings, events, voxels, mids = _los_voxels(center, delta)
                idx = _los_flat((f, u, r))
                assert len(mids) <= 12
                for j, voxel in enumerate(mids):
                    interior[idx, j] = _los_flat(voxel)
                edge_idx = 0
                vtx_idx = 0
                for i, t in enumerate(events):
                    pre, post = voxels[i], voxels[i + 1]
                    axes = sorted(crossings[t])
                    if len(axes) == 2:
                        flanks = _los_edge_flanks(pre, post, axes)
                        assert len(flanks) == 2 and edge_idx < 4
                        edge_gates[idx, edge_idx] = [_los_flat(flanks[0]), _los_flat(flanks[1])]
                        edge_idx += 1
                    elif len(axes) == 3:
                        assert vtx_idx < 4
                        _los_fill_vertex_gate(vtx_gates, idx, vtx_idx, pre, post)
                        vtx_idx += 1
    fov = np.broadcast_to(np.arange(9)[:, None, None] >= 2, (9, 9, 9)).copy()
    touch = np.zeros((9, 9, 9), dtype=bool)
    for cell in ((2, 4, 4), (3, 4, 4), (1, 4, 4), (2, 5, 4), (2, 3, 4), (2, 4, 5), (2, 4, 3)):
        touch[cell] = True
    tables = (interior, edge_gates, vtx_gates, fov, touch)
    return tuple(jnp.asarray(table) for table in tables)


def _reference_sense_one(body, padded, cells, chem, cfg, tables):
    """Sense one body with the frozen pre-perf-2 reference implementation."""
    from evolutionary_neural_networks.matter.actions import FWD
    from evolutionary_neural_networks.matter.senses import (
        HALO,
        PATCH_SIZE,
        SPATIAL_CHANNELS,
        _scalar_vector,
    )

    interior_idx, edge_idx, vtx_idx, fov_mask, touch_mask = tables
    pos, facing = body[0], body[1]
    forward = FWD[facing]
    cx, cy, cz = pos[0] + 2 * forward[0], pos[1], pos[2] + 2 * forward[1]
    start = (cx + HALO - 4, cy + HALO - 4, cz + HALO - 4, 0)
    patch = jax.lax.dynamic_slice(padded, start, (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE, SPATIAL_CHANNELS))
    rot = _reference_rotate(patch, facing)
    mat_padded = jnp.pad(cells.material, HALO)
    mat_patch = jax.lax.dynamic_slice(mat_padded, start[:3], (PATCH_SIZE,) * 3)[..., None].astype(jnp.int32)
    rot_mat = _reference_rotate(mat_patch, facing)[..., 0]
    valid_padded = jnp.pad(jnp.ones(cells.material.shape, dtype=jnp.bool_), HALO, constant_values=False)
    valid_patch = jax.lax.dynamic_slice(valid_padded, start[:3], (PATCH_SIZE,) * 3)
    rot_valid = _reference_rotate(valid_patch[..., None].astype(jnp.float32), facing)[..., 0] > 0.5
    see_flat = (chem.transparency[rot_mat] > 0.25).reshape(729).at[202].set(True)
    vis_int = jnp.all(see_flat[interior_idx], axis=-1)
    vis_edge = jnp.all(jnp.any(see_flat[edge_idx], axis=-1), axis=-1)
    vis_vtx = jnp.all(jnp.any(jnp.all(see_flat[vtx_idx], axis=-1), axis=-1), axis=-1)
    vis = (vis_int & vis_edge & vis_vtx).reshape(9, 9, 9) & fov_mask
    touch_or = vis | touch_mask
    ones = jnp.ones((9, 9, 9), dtype=jnp.bool_)
    ch_mask = jnp.stack([vis, vis, vis, vis, vis, touch_or, vis, ones, ones, touch_or], axis=-1)
    near = (rot * ch_mask)[1:4, 3:6, 3:6, :].reshape(27, SPATIAL_CHANNELS)
    eff = (ch_mask & rot_valid[..., None]).astype(jnp.float32)
    num = (rot * eff).reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
    den = eff.reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
    far = jnp.where(den > 0.0, num / jnp.maximum(den, 1.0), 0.0).reshape(27, SPATIAL_CHANNELS)
    spatial = jnp.concatenate([near, far], axis=0)
    scalar = _scalar_vector(body, chem, cfg)
    aim = rot[3, 4, 4, :]
    alive = body[9]
    spatial = jnp.where(alive, spatial, jnp.zeros_like(spatial))
    scalar = jnp.where(alive, scalar, jnp.zeros((16,), dtype=jnp.float32))
    aim = jnp.where(alive, aim, jnp.zeros((SPATIAL_CHANNELS,), dtype=jnp.float32))
    return spatial, scalar, aim


def _reference_sense_all(cells, bodies, chem, cfg):
    """Frozen pre-perf-2 sense_all: property grid, slice, rotate, pool."""
    from evolutionary_neural_networks.matter.senses import build_property_grid

    padded = build_property_grid(cells, bodies, chem)
    agent = (
        bodies.pos,
        bodies.facing,
        bodies.energy,
        bodies.health,
        bodies.body_temp,
        bodies.grounded,
        bodies.inv_mat,
        bodies.inv_temp,
        bodies.inv_has,
        bodies.alive,
    )
    tables = _reference_los_tables()
    return jax.vmap(lambda body: _reference_sense_one(body, padded, cells, chem, cfg, tables))(agent)


def _lv_world(chem, edits):
    """Build a 16x10x16 world with a soil floor plus {(x,y,z): name} edits."""
    cells = initial_cells(Config(16, 10, 16), chem)
    mat = np.array(cells.material)
    mat[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    for (x, y, z), name in edits.items():
        mat[x, y, z] = chem.names.index(name)
    return cells.replace(material=jnp.asarray(mat, jnp.uint8))


def _lv_sense(chem, edits, bodies=None, chem_override=None):
    """Sense one agent at (8,3,8) facing +x in an edited world."""
    cells = _lv_world(chem, edits)
    if bodies is None:
        bodies = _bodies([(8, 3, 8)], facing=[0])
    return sense_all(cells, bodies, chem_override or chem, CFG)


_SENSE_JIT: dict = {}
_STEP_JIT: dict = {}
_LOS_BASE: dict = {}
_LOS_ORIGIN = (5, 6, 6)
_LOS_SIZE = 12
_LOS_FORWARD_BODIES: dict = {}


def _sense_jit(chem: Chemistry):
    """Return one cached jitted spatial sense for this catalog object."""
    fn = _SENSE_JIT.get(id(chem))
    if fn is None:
        fn = jax.jit(lambda c, b: sense_all(c, b, chem, CFG)[0][0])
        _SENSE_JIT[id(chem)] = fn
    return fn


def _step_jit(chem: Chemistry, brain, cfg: WorldConfig):
    """Return one cached jitted world step for this catalog, brain type, and config."""
    key = (id(chem), repr(cfg), type(brain).__name__)
    fn = _STEP_JIT.get(key)
    if fn is None:
        fn = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))
        _STEP_JIT[key] = fn
    return fn


def _los_probe_scenes(chem: Chemistry, delta, blocker):
    """Probe one patch cell's LOS in forward and reversed scenes via light.

    Forward scene: observer at the origin facing +x, light only at the
    target cell. Reversed scene: observer at the target cell facing
    back (-x), light only at the origin cell. The single rock blocker
    sits at the same world cell in both scenes. Returns the pair of
    visibility booleans read from the light channel (near cells read
    directly; far cells read the pooled block, which is nonzero only
    when the one lit cell is visible).
    """
    origin = _LOS_ORIGIN
    target = tuple(origin[c] + delta[c] for c in range(3))
    base = _LOS_BASE.get(id(chem))
    if base is None:
        base = _cells(chem, {}, size=_LOS_SIZE)
        _LOS_BASE[id(chem)] = base
    if blocker is not None:
        bcoord = tuple(origin[c] + blocker[c] for c in range(3))
        rock_id = jnp.asarray(chem.names.index("rock"), dtype=jnp.uint8)
        base = base.replace(material=base.material.at[bcoord].set(rock_id))
    sense = _sense_jit(chem)
    forward_bodies = _LOS_FORWARD_BODIES.get(id(chem))
    if forward_bodies is None:
        forward_bodies = _bodies([origin], facing=[0])
        _LOS_FORWARD_BODIES[id(chem)] = forward_bodies

    def visible(lit, patch_cell, bodies):
        cells = base.replace(light=base.light.at[lit].set(jnp.bfloat16(1.0)))
        spatial = np.asarray(sense(cells, bodies))
        f, u, r = patch_cell
        if 1 <= f <= 3 and 3 <= u <= 5 and 3 <= r <= 5:
            return float(spatial[(f - 1) * 9 + (u - 3) * 3 + (r - 3), 6]) != 0.0
        block = 27 + (f // 3) * 9 + (u // 3) * 3 + (r // 3)
        return float(spatial[block, 6]) != 0.0

    forward = visible(target, (2 + delta[0], 4 + delta[1], 4 + delta[2]), forward_bodies)
    reversed_seen = visible(origin, (2 + delta[0], 4 - delta[1], 4 + delta[2]), _bodies([target], facing=[2]))
    return forward, reversed_seen


class _GenomeLogitBrain:
    """A stub brain whose genome rows are the logits it emits."""

    def initialize_carry(self, key, obs):
        return jnp.zeros((), jnp.int32)

    def apply(self, genome, carry, obs):
        return BrainAction(logits=genome), carry


def _turn_world(chem, edits):
    """Return one agent at (8, 3, 8) facing +x, one physics tick, and turn genomes."""
    brain = _GenomeLogitBrain()
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=1, body=CFG)
    state = init_world(
        cfg,
        chem,
        brain,
        jax.random.PRNGKey(0),
        spawn_pos=np.asarray([(8, 3, 8)], dtype=np.int32),
        cells=_lv_world(chem, edits),
    )
    logits = np.zeros(13, dtype=np.float32)
    logits[0] = 1.0  # turn only; no move, aim, signal, or interact logits set
    genomes = jnp.asarray(np.stack([logits]))
    return cfg, brain, state, genomes


def _sense_first(state, chem):
    """Return the first body spatial sense as a numpy array."""
    return np.asarray(_sense_jit(chem)(state.cells, state.bodies))
