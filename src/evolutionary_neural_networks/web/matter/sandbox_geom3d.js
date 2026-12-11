// Sandbox 3D geometry: exact DDA ray pick with face normals, work-plane
// and cut-surface targets, ghost instance packing, and voxel packing
// with cut and hidden-material filtering. Pure functions, no DOM.
// Results carry kind "voxel", "plane", or "cut". For plane and cut
// hits, adjacent is the target cell itself: attach paints into it.
import { dequantize, materialAt } from "./decode.js";
import { INSTANCE_STRIDE, makeScratch } from "./geom3d.js";
import { overlayColor } from "./canvas.js";

const STATE_NUM = { solid: 0, powder: 1, liquid: 2, gas: 3 };
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

function stateOf(info, matId) {
  const states = (info && info.palette && info.palette.states) || [];
  const state = states[matId];
  if (typeof state === "number") return state;
  if (typeof state === "string" && state in STATE_NUM) return STATE_NUM[state];
  return 0;
}

function isEmptyMat(info, matId) {
  const empty = info && info.palette && info.palette.empty;
  return Boolean(empty && empty[matId]);
}

// hiddenMaterials may be a Set, an array of ids, or a boolean mask.
function isHidden(hiddenMaterials, matId) {
  if (!hiddenMaterials) return false;
  if (typeof hiddenMaterials.has === "function") return hiddenMaterials.has(matId);
  return Boolean(hiddenMaterials[matId]) || hiddenMaterials.includes(matId);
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
  const maxSteps = shape[0] + shape[1] + shape[2] + 5;
  for (let i = 0; i < maxSteps; i++) {
    if (!inBounds(shape, cell)) return null;
    const normal = [0, 0, 0];
    if (enteredAxis >= 0) normal[enteredAxis] = -step[enteredAxis];
    const matId = materialAt(snap, cell[0], cell[1], cell[2]);
    const pastCut = cell[0] > cutX || cell[1] > cutY || cell[2] > cutZ;
    const shell = isShell(shape, cell, o.showShell);
    const pickable = !pastCut && !shell && matId >= 0 && !isEmptyMat(info, matId)
      && !isHidden(o.hiddenMaterials, matId);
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
    let axis = 0;
    if (tMax[1] < tMax[axis]) axis = 1;
    if (tMax[2] < tMax[axis]) axis = 2;
    cell[axis] += step[axis];
    tMax[axis] += tDelta[axis];
    enteredAxis = axis;
  }
  return null;
}

// Integer brush offsets for a cube or sphere footprint of radius r.
export function brushOffsets(radius, shapeName) {
  const r = Math.max(0, Math.floor(radius) || 0);
  const out = [];
  for (let dz = -r; dz <= r; dz++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (shapeName === "sphere" && dx * dx + dy * dy + dz * dz > r * r) continue;
        out.push([dx, dy, dz]);
      }
    }
  }
  return out;
}

function pushCell(out, x, y, z, sx, sy, sz, color, alpha) {
  out.push(x, y, z, sx, sy, sz, color[0], color[1], color[2], alpha);
}

// Packs ghost preview instances at the shared stride. preview fields:
// brush { center, radius, shape, color, alpha }, box { x0..z1, color,
// alpha }, plane { axis, index } with size [X, Y, Z], vision cells,
// and aim cell. Any subset may be present at once.
export function packGhostInstances(preview, info) {
  const out = [];
  const pv = preview || {};
  if (pv.brush) {
    const b = pv.brush;
    const color = b.color || [1, 1, 1];
    const alpha = b.alpha === undefined ? 0.55 : b.alpha;
    for (const [dx, dy, dz] of brushOffsets(b.radius || 0, b.shape || "cube")) {
      pushCell(out, b.center[0] + dx, b.center[1] + dy, b.center[2] + dz, 1.04, 1.04, 1.04, color, alpha);
    }
  }
  if (pv.box) {
    const b = pv.box;
    const x0 = Math.min(b.x0, b.x1), y0 = Math.min(b.y0, b.y1), z0 = Math.min(b.z0, b.z1);
    const w = Math.abs(b.x1 - b.x0) + 1, h = Math.abs(b.y1 - b.y0) + 1, d = Math.abs(b.z1 - b.z0) + 1;
    pushCell(out, x0 - 0.02, y0 - 0.02, z0 - 0.02, w + 0.04, h + 0.04, d + 0.04,
      b.color || [1, 1, 1], b.alpha === undefined ? 0.35 : b.alpha);
  }
  if (pv.plane && pv.size) {
    const axis = pv.plane.axis, index = pv.plane.index;
    const color = pv.planeColor || [0.65, 0.65, 0.65];
    const alpha = pv.planeAlpha === undefined ? 0.16 : pv.planeAlpha;
    const a = (axis + 1) % 3, b2 = (axis + 2) % 3;
    for (let i = 0; i < pv.size[a]; i++) {
      for (let j = 0; j < pv.size[b2]; j++) {
        const c = [0, 0, 0];
        c[axis] = index; c[a] = i; c[b2] = j;
        const s = [1, 1, 1];
        s[axis] = 0.1;
        const pos = c.slice();
        pos[axis] = index + 0.45;
        pushCell(out, pos[0], pos[1], pos[2], s[0], s[1], s[2], color, alpha);
      }
    }
  }
  if (pv.vision && pv.vision.length) {
    const color = pv.visionColor || [0.4, 0.7, 1];
    const alpha = pv.visionAlpha === undefined ? 0.25 : pv.visionAlpha;
    for (const c of pv.vision) pushCell(out, c[0], c[1], c[2], 1, 1, 1, color, alpha);
  }
  if (pv.aim) {
    pushCell(out, pv.aim[0], pv.aim[1], pv.aim[2], 1.1, 1.1, 1.1, pv.aimColor || [1, 0.85, 0.2], 0.8);
  }
  void info;
  return Float32Array.from(out);
}

function growScratch(scratch, count) {
  const need = Math.max(INSTANCE_STRIDE, count * INSTANCE_STRIDE);
  if (!scratch.opaque || scratch.opaque.length < need) scratch.opaque = new Float32Array(need);
  if (!scratch.translucent || scratch.translucent.length < need) {
    scratch.translucent = new Float32Array(need);
  }
  return scratch;
}

function putInstance(buf, count, px, py, pz, sx, sy, sz, r, g, b, a) {
  const o = count * INSTANCE_STRIDE;
  buf[o] = px; buf[o + 1] = py; buf[o + 2] = pz;
  buf[o + 3] = sx; buf[o + 4] = sy; buf[o + 5] = sz;
  buf[o + 6] = r; buf[o + 7] = g; buf[o + 8] = b; buf[o + 9] = a;
}

// Sandbox voxel packer: same buffers as packInstances, extended with
// cutX and hiddenMaterials filtering so interior cells become visible.
// opts: { showShell, cutX, cutY, cutZ, hiddenMaterials }.
export function packSandboxVoxels(snap, info, opts, overlayName, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const o = opts || {};
  const cutX = o.cutX === undefined ? sizeX - 1 : o.cutX;
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  const box = growScratch(scratch || makeScratch(), sizeX * sizeY * sizeZ);
  const layer = overlayName && overlayName !== "none" && snap.overlays ? snap.overlays[overlayName] : null;
  const colors = (info.palette && info.palette.colors) || [];
  function drawn(x, y, z) {
    if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) return false;
    if (x > cutX || y > cutY || z > cutZ) return false;
    const shell = x === 0 || x === sizeX - 1 || y === 0 || y === sizeY - 1 || z === 0 || z === sizeZ - 1;
    if (!o.showShell && shell) return false;
    const matId = materialAt(snap, x, y, z);
    if (matId < 0 || isEmptyMat(info, matId) || isHidden(o.hiddenMaterials, matId)) return false;
    return true;
  }
  function drawnOpaque(x, y, z) {
    return drawn(x, y, z) && (stateOf(info, materialAt(snap, x, y, z)) < 2);
  }
  let opaqueCount = 0, translucentCount = 0;
  for (let z = 0; z < sizeZ; z++) {
    for (let y = 0; y < sizeY; y++) {
      for (let x = 0; x < sizeX; x++) {
        if (!drawn(x, y, z)) continue;
        const matId = materialAt(snap, x, y, z);
        const state = stateOf(info, matId);
        const opaque = state === 0 || state === 1;
        let keep = false;
        for (const [dx, dy, dz] of DIRS) {
          const nx = x + dx, ny = y + dy, nz = z + dz;
          if (opaque) {
            if (!drawnOpaque(nx, ny, nz)) { keep = true; break; }
          } else if (materialAt(snap, nx, ny, nz) !== matId && !drawnOpaque(nx, ny, nz)) {
            keep = true;
            break;
          }
        }
        if (!keep) continue;
        const base = colors[matId] || [0, 0, 0];
        let r = base[0], g = base[1], b = base[2];
        if (layer) {
          const span = layer.hi - layer.lo || 1;
          const t = (dequantize(layer, x, y, z) - layer.lo) / span;
          const tint = overlayColor(overlayName, t);
          const a = tint[3];
          r = r * (1 - a) + tint[0] * a;
          g = g * (1 - a) + tint[1] * a;
          b = b * (1 - a) + tint[2] * a;
        }
        const alpha = opaque ? 1.0 : state === 2 ? 0.55 : 0.35;
        if (opaque) {
          putInstance(box.opaque, opaqueCount, x, y, z, 1, 1, 1, r / 255, g / 255, b / 255, alpha);
          opaqueCount += 1;
        } else {
          putInstance(box.translucent, translucentCount, x, y, z, 1, 1, 1, r / 255, g / 255, b / 255, alpha);
          translucentCount += 1;
        }
      }
    }
  }
  return { opaque: box.opaque, opaqueCount, translucent: box.translucent, translucentCount };
}
