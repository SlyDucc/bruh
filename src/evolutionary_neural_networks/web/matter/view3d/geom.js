// Pure 3D geometry for the matter viewer: unit cube, visibility rules,
// neighbor face culling, instance packing, camera math, and a DDA voxel
// picker. This module touches no DOM and no WebGL, so it can be checked
// without a browser. Instances use one shared stride of 10 floats:
// [px, py, pz, sx, sy, sz, r, g, b, a]. Unit voxels store a texture
// layer in sx. Capsules use the scale fields for their gaze vector.
import { burningAt, dequantize, materialAt } from "../decode.js";
import { flameColor, overlayColor } from "./color.js";
import { cross, dot, normalize, sub } from "./math.js";

export const INSTANCE_STRIDE = 10;
// Field offsets within one instance, in floats and in bytes. The byte
// values derive from the float offsets, so the two cannot drift apart.
export const INSTANCE_OFFSETS = { pos: 0, scale: 3, color: 6 };
export const INSTANCE_STRIDE_BYTES = INSTANCE_STRIDE * Float32Array.BYTES_PER_ELEMENT;
export const INSTANCE_OFFSETS_BYTES = {
  pos: INSTANCE_OFFSETS.pos * Float32Array.BYTES_PER_ELEMENT,
  scale: INSTANCE_OFFSETS.scale * Float32Array.BYTES_PER_ELEMENT,
  color: INSTANCE_OFFSETS.color * Float32Array.BYTES_PER_ELEMENT,
};

const STATE_NUM = { solid: 0, powder: 1, liquid: 2, gas: 3 };

// Unit cube faces as [normal, four corners]; triangles are (0,1,2) and
// (0,2,3) per face, CCW seen from outside, spanning [0, 1]^3.
const FACES = [
  [[1, 0, 0], [[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]]],
  [[-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]],
  [[0, 1, 0], [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]]],
  [[0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
  [[0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
  [[0, 0, -1], [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]]],
];
export const CUBE_POS = new Float32Array(108);
export const CUBE_NORM = new Float32Array(108);
{
  let v = 0;
  for (const [normal, quad] of FACES) {
    for (const i of [0, 1, 2, 0, 2, 3]) {
      CUBE_POS.set(quad[i], v * 3);
      CUBE_NORM.set(normal, v * 3);
      v += 1;
    }
  }
}

// Numeric material state (0 solid, 1 powder, 2 liquid, 3 gas). The wire
// palette carries numbers; a string state name is accepted as a fallback.
function stateOf(info, matId) {
  const states = (info && info.palette && info.palette.states) || [];
  const state = states[matId];
  if (typeof state === "number") return state;
  if (typeof state === "string" && state in STATE_NUM) return STATE_NUM[state];
  return 0;
}

// hiddenMaterials may be a Set, an array of ids, or a boolean mask.
export function isHiddenMaterial(hiddenMaterials, matId) {
  if (!hiddenMaterials) return false;
  if (typeof hiddenMaterials.has === "function") return hiddenMaterials.has(matId);
  return Boolean(hiddenMaterials[matId]) || hiddenMaterials.includes(matId);
}

// opts: { showShell, cutX, cutY, cutZ, hiddenMaterials }. Clipped, hidden,
// shell-hidden, and empty cells are not drawn.
export function isCellDrawn(snap, info, x, y, z, opts) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) return false;
  const o = opts || {};
  const cutX = o.cutX === undefined ? sizeX - 1 : o.cutX;
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  if (x > cutX || y > cutY || z > cutZ) return false;
  if (!o.showShell && (x === 0 || x === sizeX - 1 || y === 0 || y === sizeY - 1 || z === 0 || z === sizeZ - 1)) {
    return false;
  }
  const matId = materialAt(snap, x, y, z);
  if (matId < 0 || isHiddenMaterial(o.hiddenMaterials, matId)) return false;
  if (info && info.palette && info.palette.empty && info.palette.empty[matId]) return false;
  return true;
}

export function makeScratch() {
  return { opaque: new Float32Array(0), translucent: new Float32Array(0), classes: new Int8Array(0) };
}

export function growScratch(scratch, count) {
  const need = Math.max(INSTANCE_STRIDE, count * INSTANCE_STRIDE);
  if (!scratch.opaque || scratch.opaque.length < need) scratch.opaque = new Float32Array(need);
  if (!scratch.translucent || scratch.translucent.length < need) {
    scratch.translucent = new Float32Array(need);
  }
  if (!scratch.classes || scratch.classes.length < count) scratch.classes = new Int8Array(count);
  return scratch;
}

export function putInstance(buf, count, px, py, pz, sx, sy, sz, r, g, b, a) {
  const o = count * INSTANCE_STRIDE;
  buf[o] = px; buf[o + 1] = py; buf[o + 2] = pz;
  buf[o + 3] = sx; buf[o + 4] = sy; buf[o + 5] = sz;
  buf[o + 6] = r; buf[o + 7] = g; buf[o + 8] = b; buf[o + 9] = a;
}

const PALETTE_CACHE = new WeakMap();

function paletteTables(info) {
  const palette = info && info.palette;
  if (!palette || typeof palette !== "object") {
    return { empty: new Uint8Array(256), opaque: new Uint8Array(256).fill(1),
      alpha: new Float32Array(256).fill(1), colors: new Float32Array(256 * 3) };
  }
  const cached = PALETTE_CACHE.get(palette);
  if (cached) return cached;
  const table = { empty: new Uint8Array(256), opaque: new Uint8Array(256), alpha: new Float32Array(256),
    colors: new Float32Array(256 * 3) };
  const colors = palette.colors || [];
  for (let matId = 0; matId < 256; matId++) {
    table.empty[matId] = info.palette.empty && info.palette.empty[matId] ? 1 : 0;
    const state = info.palette.states ? stateOf(info, matId) : 0, opaque = state === 0 || state === 1;
    table.opaque[matId] = opaque ? 1 : 0;
    table.alpha[matId] = opaque ? 1 : state === 2 ? 0.55 : 0.35;
    const base = colors[matId] || [0, 0, 0];
    table.colors.set(base, matId * 3);
  }
  PALETTE_CACHE.set(palette, table);
  return table;
}

// Packs both viewer and sandbox voxels. A reusable byte-per-cell class
// table replaces repeated materialAt/palette queries for every neighbor.
// Overlay tints are computed at most once per quantized value, not voxel.
export function packInstances(snap, info, opts, overlayName, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape, total = sizeX * sizeY * sizeZ;
  const o = opts || {}, material = snap.material, table = paletteTables(info);
  const box = growScratch(scratch || makeScratch(), total), classes = box.classes;
  classes.fill(-1, 0, total);
  const edge = o.showShell ? 0 : 1;
  const x0 = edge, y0 = edge, z0 = edge;
  const x1 = Math.min(o.cutX === undefined ? sizeX - 1 : o.cutX, sizeX - 1 - edge);
  const y1 = Math.min(o.cutY === undefined ? sizeY - 1 : o.cutY, sizeY - 1 - edge);
  const z1 = Math.min(o.cutZ === undefined ? sizeZ - 1 : o.cutZ, sizeZ - 1 - edge);
  let opaqueCount = 0, translucentCount = 0;
  if (x0 > x1 || y0 > y1 || z0 > z1) {
    return { opaque: box.opaque, opaqueCount, translucent: box.translucent, translucentCount };
  }
  let hidden = null;
  if (o.hiddenMaterials) {
    hidden = new Uint8Array(256);
    for (let id = 0; id < 256; id++) hidden[id] = isHiddenMaterial(o.hiddenMaterials, id) ? 1 : 0;
  }
  const ctx = { sizeX, sizeY, sizeZ, x0, y0, z0, x1, y1, z1, material, classes, table, box,
    burning: snap.burning, hidden, opaqueCount: 0, translucentCount: 0, matId: 0, opaque: false, overlayName };
  _fillCellClasses(ctx);
  const layer = overlayName && overlayName !== "none" && snap.overlays ? snap.overlays[overlayName] : null;
  const layerShape = layer && layer.shape ? layer.shape : snap.shape;
  ctx.layer = layer;
  ctx.shiftX = layerShape[0] === sizeX ? 0 : 1; ctx.shiftY = layerShape[1] === sizeY ? 0 : 1;
  ctx.shiftZ = layerShape[2] === sizeZ ? 0 : 1; ctx.layerX = layerShape[0]; ctx.layerY = layerShape[1];
  ctx.tintReady = layer ? new Uint8Array(256) : null;
  ctx.tintLut = layer ? new Float64Array(256 * 4) : null;
  for (let z = z0; z <= z1; z++) {
    for (let y = y0; y <= y1; y++) {
      let index = (z * sizeY + y) * sizeX + x0;
      for (let x = x0; x <= x1; x++, index++) _packVisibleCell(ctx, index, x, y, z);
    }
  }
  return { opaque: box.opaque, opaqueCount: ctx.opaqueCount,
    translucent: box.translucent, translucentCount: ctx.translucentCount };
}

function _fillCellClasses(ctx) {
  for (let z = ctx.z0; z <= ctx.z1; z++) {
    for (let y = ctx.y0; y <= ctx.y1; y++) {
      let index = (z * ctx.sizeY + y) * ctx.sizeX + ctx.x0;
      for (let x = ctx.x0; x <= ctx.x1; x++, index++) {
        const id = ctx.material[index];
        if (id < 0 || id > 255 || ctx.table.empty[id] || (ctx.hidden && ctx.hidden[id])) continue;
        ctx.classes[index] = ctx.table.opaque[id];
      }
    }
  }
}

function _isExposed(ctx, nx, ny, nz) {
  if (nx < ctx.x0 || nx > ctx.x1 || ny < ctx.y0 || ny > ctx.y1 || nz < ctx.z0 || nz > ctx.z1) {
    if (ctx.opaque || nx < 0 || ny < 0 || nz < 0 || nx >= ctx.sizeX || ny >= ctx.sizeY || nz >= ctx.sizeZ) return true;
    return ctx.material[(nz * ctx.sizeY + ny) * ctx.sizeX + nx] !== ctx.matId;
  }
  const index = (nz * ctx.sizeY + ny) * ctx.sizeX + nx;
  return ctx.opaque ? ctx.classes[index] !== 1 : ctx.classes[index] !== 1 && ctx.material[index] !== ctx.matId;
}

function _packCellColor(ctx, index, x, y, z) {
  const colorAt = ctx.matId * 3;
  let r = ctx.table.colors[colorAt], g = ctx.table.colors[colorAt + 1], b = ctx.table.colors[colorAt + 2];
  if (burningAt(ctx.burning, index)) [r, g, b] = flameColor(r, g, b);
  const layer = ctx.layer;
  if (layer) {
    const q = layer.data[((z >> ctx.shiftZ) * ctx.layerY + (y >> ctx.shiftY)) * ctx.layerX + (x >> ctx.shiftX)];
    if (!ctx.tintReady[q]) {
      const range = layer.range || layer;
      const span = range.hi - range.lo || 1;
      const t = (dequantize(layer, x, y, z) - range.lo) / span;
      ctx.tintLut.set(overlayColor(ctx.overlayName, t), q * 4);
      ctx.tintReady[q] = 1;
    }
    const at = q * 4, a = ctx.tintLut[at + 3];
    r = r * (1 - a) + ctx.tintLut[at] * a;
    g = g * (1 - a) + ctx.tintLut[at + 1] * a;
    b = b * (1 - a) + ctx.tintLut[at + 2] * a;
  }
  return [r, g, b];
}

function _packVisibleCell(ctx, index, x, y, z) {
  const kind = ctx.classes[index];
  if (kind < 0) return;
  ctx.matId = ctx.material[index]; ctx.opaque = kind === 1;
  if (!_isExposed(ctx, x + 1, y, z) && !_isExposed(ctx, x - 1, y, z) && !_isExposed(ctx, x, y + 1, z)
      && !_isExposed(ctx, x, y - 1, z) && !_isExposed(ctx, x, y, z + 1) && !_isExposed(ctx, x, y, z - 1)) return;
  const [r, g, b] = _packCellColor(ctx, index, x, y, z);
  const target = ctx.opaque ? ctx.box.opaque : ctx.box.translucent;
  const count = ctx.opaque ? ctx.opaqueCount : ctx.translucentCount;
  putInstance(target, count, x, y, z, ctx.matId, 1, 1, r / 255, g / 255, b / 255, ctx.table.alpha[ctx.matId]);
  if (ctx.opaque) ctx.opaqueCount += 1; else ctx.translucentCount += 1;
}

// Vertical field of view (45 degrees), shared by the projection in
// cameraViewProj and the default-camera fit below so they cannot drift.
export const CAMERA_FOV = Math.PI / 4;

const CAMERA_MARGIN = 1.05;

// The smallest distance, and the sideways shift, that keep all points inside one pair of frustum planes.
// Each point has an offset from the target across the view and one along it (`depth`).
function fitPlanes(points, tanHalf) {
  let high = -Infinity, low = Infinity;
  for (const { across, depth } of points) {
    high = Math.max(high, across - tanHalf * depth);
    low = Math.min(low, across + tanHalf * depth);
  }
  return { dist: (high - low) / (2 * tanHalf), shift: (high + low) / 2 };
}

// Fit the eight corners of the world box to the frame. The target moves off the box center, because
// perspective makes the near corners reach farther from the center of the frame than the far corners.
export function defaultCamera(shape, aspect) {
  const [sizeX, sizeY, sizeZ] = shape;
  const cam = { yaw: 0.72, pitch: 0.52, dist: 1, tx: sizeX / 2, ty: sizeY / 2, tz: sizeZ / 2 };
  const { fwd, right, up } = cameraBasis(cam), tanHalf = Math.tan(CAMERA_FOV / 2);
  const corners = [];
  for (const x of [-cam.tx, cam.tx]) {
    for (const y of [-cam.ty, cam.ty]) corners.push([x, y, -cam.tz], [x, y, cam.tz]);
  }
  const along = (axis) => corners.map((c) => ({ across: dot(c, axis), depth: dot(c, fwd) }));
  const wide = fitPlanes(along(right), tanHalf * (aspect > 0 && Number.isFinite(aspect) ? aspect : 1));
  const tall = fitPlanes(along(up), tanHalf);
  cam.dist = Math.max(wide.dist, tall.dist) * CAMERA_MARGIN;
  cam.tx += right[0] * wide.shift + up[0] * tall.shift;
  cam.ty += right[1] * wide.shift + up[1] * tall.shift;
  cam.tz += right[2] * wide.shift + up[2] * tall.shift;
  cam.fit = { ...cam, aspect };
  return cam;
}

// Fit the camera to a new frame, unless the person moved it.
export function refitCamera(cam, shape, aspect) {
  const { fit } = cam;
  if (!fit || fit.aspect === aspect) return cam;
  if (["yaw", "pitch", "dist", "tx", "ty", "tz"].some((key) => cam[key] !== fit[key])) return cam;
  return { ...defaultCamera(shape, aspect), shapeKey: cam.shapeKey };
}

// Column-major matrix product a * b.
function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

// General 4x4 inverse for a column-major matrix (adjugate method).
function invert(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return new Float32Array(16);
  det = 1 / det;
  const out = new Float32Array(16);
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

export function cameraBasis(cam) {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const eye = [cam.tx + cam.dist * cp * Math.sin(cam.yaw), cam.ty + cam.dist * sp,
    cam.tz + cam.dist * cp * Math.cos(cam.yaw)];
  const fwd = normalize(sub([cam.tx, cam.ty, cam.tz], eye));
  const right = normalize(cross(fwd, [0, 1, 0]));
  return { eye, fwd, right, up: cross(right, fwd) };
}

// Analytic pinhole ray: no 4x4 inverse is needed on the pointer path.
export function cameraRay(cam, aspect, ndcX, ndcY) {
  const { eye, fwd, right, up } = cameraBasis(cam), tanHalf = Math.tan(CAMERA_FOV / 2);
  const x = ndcX * tanHalf * aspect, y = ndcY * tanHalf;
  return { origin: eye, dir: normalize([fwd[0] + right[0] * x + up[0] * y,
    fwd[1] + right[1] * x + up[1] * y, fwd[2] + right[2] * x + up[2] * y]) };
}

// Pass withInverse=false for rendering, which only needs vp.
export function cameraViewProj(cam, aspect, withInverse = true) {
  const { eye, fwd, right, up } = cameraBasis(cam);
  const view = new Float32Array(16);
  view[0] = right[0]; view[1] = up[0]; view[2] = -fwd[0]; view[3] = 0;
  view[4] = right[1]; view[5] = up[1]; view[6] = -fwd[1]; view[7] = 0;
  view[8] = right[2]; view[9] = up[2]; view[10] = -fwd[2]; view[11] = 0;
  view[12] = -dot(right, eye); view[13] = -dot(up, eye); view[14] = dot(fwd, eye); view[15] = 1;
  const f = 1 / Math.tan(CAMERA_FOV / 2);
  const near = Math.max(0.05, cam.dist * 0.01);
  const far = cam.dist * 20 + 100;
  const proj = new Float32Array(16);
  proj[0] = f / aspect; proj[5] = f;
  proj[10] = (far + near) / (near - far); proj[11] = -1;
  proj[14] = (2 * far * near) / (near - far); proj[15] = 0;
  const vp = multiply(proj, view);
  return { eye, vp, invVp: withInverse ? invert(vp) : null };
}

function applyVec4(m, v) {
  const out = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) out[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
  return out;
}

// World-space pick ray through NDC point (ndcX, ndcY) in [-1, 1]^2. The
// origin is the camera eye; the direction is normalized.
export function screenRay(ndcX, ndcY, invVp, eye) {
  const p1 = applyVec4(invVp, [ndcX, ndcY, -1, 1]);
  const p2 = applyVec4(invVp, [ndcX, ndcY, 1, 1]);
  const a = [p1[0] / p1[3], p1[1] / p1[3], p1[2] / p1[3]];
  const b = [p2[0] / p2[3], p2[1] / p2[3], p2[2] / p2[3]];
  return { origin: [eye[0], eye[1], eye[2]], dir: normalize(sub(b, a)) };
}

// Walks the cells a ray crosses and returns the first truthy visit(cell, step, enteredAxis), or null.
// Slab-tests the world box [0, X] x [0, Y] x [0, Z], then steps cell by cell with the exact
// Amanatides and Woo DDA until the ray leaves the grid. enteredAxis is -1 for the first cell.
export function walkRay(origin, dir, shape, visit) {
  let tmin = -Infinity, tmax = Infinity;
  for (let a = 0; a < 3; a++) {
    const d = dir[a];
    if (Math.abs(d) < 1e-12) {
      if (origin[a] < 0 || origin[a] > shape[a]) return null;
    } else {
      let t1 = (0 - origin[a]) / d;
      let t2 = (shape[a] - origin[a]) / d;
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
    if (cell[0] < 0 || cell[1] < 0 || cell[2] < 0 || cell[0] >= shape[0] || cell[1] >= shape[1] || cell[2] >= shape[2]) {
      return null;
    }
    const hit = visit(cell, step, enteredAxis);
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

// First drawn agent or cell hit by the ray, or null. An agent hit also has its `slot`.
// `agentAt(cell)` returns the agent that the ray hits in that cell (markers.js agentPicker).
export function pickVoxel(origin, dir, snap, info, opts, agentAt = () => null) {
  return walkRay(origin, dir, snap.shape, (cell) => {
    const [x, y, z] = cell, agent = agentAt(cell);
    if (agent) return { x, y, z, slot: agent.slot };
    return isCellDrawn(snap, info, x, y, z, opts) ? { x, y, z } : null;
  });
}
