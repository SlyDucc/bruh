// Sandbox 3D geometry: exact DDA ray pick with face normals, work-plane
// and cut-surface targets, ghost instance packing, and voxel packing
// with cut and hidden-material filtering. Pure functions, no DOM.
// Results carry kind "voxel", "plane", or "cut". For plane and cut
// hits, adjacent is the target cell itself: attach paints into it.
import { materialAt } from "../decode.js";
import { INSTANCE_STRIDE, isHiddenMaterial, packInstances } from "../view3d/geom.js";

function isEmptyMat(info, matId) {
  const empty = info && info.palette && info.palette.empty;
  return Boolean(empty && empty[matId]);
}

function inBounds(shape, c) {
  return c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < shape[0] && c[1] < shape[1] && c[2] < shape[2];
}

function isShell(shape, c, showShell) {
  if (showShell) return false;
  return c[0] === 0 || c[1] === 0 || c[2] === 0 || c[0] === shape[0] - 1
    || c[1] === shape[1] - 1 || c[2] === shape[2] - 1;
}

// Exact mirror of the Python ray_pick_voxel DDA. opts: { showShell,
// cutX, cutY, cutZ, hiddenMaterials, plane: { axis, index } | null }.
export function pickVoxelWithFace(origin, dir, snap, info, opts) {
  const shape = snap.shape;
  const o = opts || {};
  const cutX = o.cutX === undefined ? shape[0] - 1 : o.cutX;
  const cutY = o.cutY === undefined ? shape[1] - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? shape[2] - 1 : o.cutZ;
  const plane = o.plane || null;
  let tmin = -Infinity, tmax = Infinity;
  for (let a = 0; a < 3; a++) {
    const d = dir[a];
    if (Math.abs(d) < 1e-12) {
      if (origin[a] < 0 || origin[a] > shape[a]) return null;
    } else {
      let t1 = (0 - origin[a]) / d, t2 = (shape[a] - origin[a]) / d;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
      tmin = Math.max(tmin, t1);
      tmax = Math.min(tmax, t2);
      if (tmin > tmax) return null;
    }
  }
  const start = Math.max(tmin, 0) + 1e-4;
  const p = [origin[0] + dir[0] * start, origin[1] + dir[1] * start, origin[2] + dir[2] * start];
  const cell = [0, 1, 2].map((a) => Math.min(shape[a] - 1, Math.max(0, Math.floor(p[a]))));
  const step = [0, 1, 2].map((a) => (dir[a] > 0 ? 1 : dir[a] < 0 ? -1 : 0));
  const tDelta = [0, 1, 2].map((a) => (step[a] === 0 ? Infinity : Math.abs(1 / dir[a])));
  const tMax = [0, 1, 2].map((a) => {
    if (step[a] > 0) return (cell[a] + 1 - p[a]) * tDelta[a];
    if (step[a] < 0) return (p[a] - cell[a]) * tDelta[a];
    return Infinity;
  });
  let enteredAxis = -1;
  const ctx = { shape, snap, info, o, cutX, cutY, cutZ, plane, cell, step };
  const maxSteps = shape[0] + shape[1] + shape[2] + 5;
  for (let i = 0; i < maxSteps; i++) {
    if (!inBounds(shape, cell)) return null;
    ctx.enteredAxis = enteredAxis;
    const hit = _hitFromStep(ctx);
    if (hit) return hit;
    let axis = 0;
    if (tMax[1] < tMax[axis]) axis = 1;
    if (tMax[2] < tMax[axis]) axis = 2;
    cell[axis] += step[axis];
    tMax[axis] += tDelta[axis];
    enteredAxis = axis;
  }
  return null;
}

function _hitFromStep(ctx) {
  const { shape, snap, info, o, cutX, cutY, cutZ, plane, cell, step, enteredAxis } = ctx;
  const normal = [0, 0, 0];
  if (enteredAxis >= 0) normal[enteredAxis] = -step[enteredAxis];
  const matId = materialAt(snap, cell[0], cell[1], cell[2]);
  const pastCut = cell[0] > cutX || cell[1] > cutY || cell[2] > cutZ;
  const shell = isShell(shape, cell, o.showShell);
  const pickable = !pastCut && !shell && matId >= 0 && !isEmptyMat(info, matId)
    && !isHiddenMaterial(o.hiddenMaterials, matId);
  if (pickable) {
    const adj = [cell[0] + normal[0], cell[1] + normal[1], cell[2] + normal[2]];
    const hasNormal = normal[0] !== 0 || normal[1] !== 0 || normal[2] !== 0;
    const adjacent = hasNormal && inBounds(shape, adj) ? adj : null;
    return { x: cell[0], y: cell[1], z: cell[2], normal, kind: "voxel", adjacent };
  }
  if (plane && !pastCut && !shell && cell[plane.axis] === plane.index) {
    return { x: cell[0], y: cell[1], z: cell[2], normal, kind: "plane", adjacent: cell.slice() };
  }
  if (enteredAxis >= 0 && pastCut && !shell) {
    return { x: cell[0], y: cell[1], z: cell[2], normal, kind: "cut", adjacent: cell.slice() };
  }
  return null;
}

const BRUSH_CACHE = new Map();

// Cached read-only integer brush offsets for the 18 possible brushes.
export function brushOffsets(radius, shapeName) {
  const r = Math.max(0, Math.floor(radius) || 0), key = `${r}:${shapeName}`;
  const cached = BRUSH_CACHE.get(key);
  if (cached) return cached;
  const out = [];
  for (let dz = -r; dz <= r; dz++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (shapeName === "sphere" && dx * dx + dy * dy + dz * dz > r * r) continue;
        out.push(Object.freeze([dx, dy, dz]));
      }
    }
  }
  const frozen = Object.freeze(out);
  BRUSH_CACHE.set(key, frozen);
  return frozen;
}

// Packs brush, box, work-plane, vision, and aim previews directly into one
// exact-sized typed array. The contiguous work plane is one thin cuboid,
// rather than X*Z overlapping instances on every pointer move.
export function packGhostInstances(preview, info) {
  const pv = preview || {}, brush = pv.brush;
  const offsets = brush ? brushOffsets(brush.radius || 0, brush.shape || "cube") : [];
  const visionCount = pv.vision ? pv.vision.length : 0;
  const count = offsets.length + (pv.box ? 1 : 0) + (pv.plane && pv.size ? 1 : 0) + visionCount + (pv.aim ? 1 : 0);
  const out = new Float32Array(count * INSTANCE_STRIDE);
  let cursor = 0;
  function pushCell(x, y, z, sx, sy, sz, color, alpha) {
    out[cursor++] = x; out[cursor++] = y; out[cursor++] = z;
    out[cursor++] = sx; out[cursor++] = sy; out[cursor++] = sz;
    out[cursor++] = color[0]; out[cursor++] = color[1]; out[cursor++] = color[2]; out[cursor++] = alpha;
  }
  if (brush) {
    const color = brush.color || [1, 1, 1], alpha = brush.alpha === undefined ? 0.55 : brush.alpha;
    for (const [dx, dy, dz] of offsets) {
      pushCell(brush.center[0] + dx, brush.center[1] + dy, brush.center[2] + dz,
        1.04, 1.04, 1.04, color, alpha);
    }
  }
  if (pv.box) {
    const b = pv.box;
    const x0 = Math.min(b.x0, b.x1), y0 = Math.min(b.y0, b.y1), z0 = Math.min(b.z0, b.z1);
    const w = Math.abs(b.x1 - b.x0) + 1, h = Math.abs(b.y1 - b.y0) + 1, d = Math.abs(b.z1 - b.z0) + 1;
    pushCell(x0 - 0.02, y0 - 0.02, z0 - 0.02, w + 0.04, h + 0.04, d + 0.04,
      b.color || [1, 1, 1], b.alpha === undefined ? 0.35 : b.alpha);
  }
  if (pv.plane && pv.size) {
    const axis = pv.plane.axis, pos = [0, 0, 0], scale = [...pv.size];
    pos[axis] = pv.plane.index + 0.45; scale[axis] = 0.1;
    pushCell(pos[0], pos[1], pos[2], scale[0], scale[1], scale[2],
      pv.planeColor || [0.65, 0.65, 0.65], pv.planeAlpha === undefined ? 0.16 : pv.planeAlpha);
  }
  if (visionCount) {
    const color = pv.visionColor || [0.4, 0.7, 1], alpha = pv.visionAlpha === undefined ? 0.25 : pv.visionAlpha;
    for (const c of pv.vision) pushCell(c[0], c[1], c[2], 1, 1, 1, color, alpha);
  }
  if (pv.aim) {
    pushCell(pv.aim[0], pv.aim[1], pv.aim[2], 1.1, 1.1, 1.1, pv.aimColor || [1, 0.85, 0.2], 0.8);
  }
  void info;
  return out;
}

// The base packer supports the sandbox cutX and hiddenMaterials options.
export function packSandboxVoxels(snap, info, opts, overlayName, scratch) {
  return packInstances(snap, info, opts, overlayName, scratch);
}
