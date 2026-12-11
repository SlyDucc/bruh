// Pure 3D geometry for the matter viewer: unit cube, visibility rules,
// neighbor face culling, instance packing, camera math, and a DDA voxel
// picker. This module touches no DOM and no WebGL, so it can be checked
// without a browser. Instances use one shared stride of 10 floats:
// [px, py, pz, sx, sy, sz, r, g, b, a] (position, scale, color, alpha).
import { dequantize, materialAt } from "./decode.js";
import { overlayColor } from "./canvas.js";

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

const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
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

function isOpaqueState(info, matId) {
  const state = stateOf(info, matId);
  return state === 0 || state === 1;
}

// opts: { showShell, cutY, cutZ }. Cells above either cut plane, shell
// cells when the shell is hidden, and empty (air) cells are never drawn.
export function isCellDrawn(snap, info, x, y, z, opts) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) return false;
  const o = opts || {};
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  if (y > cutY || z > cutZ) return false;
  if (!o.showShell && (x === 0 || x === sizeX - 1 || y === 0 || y === sizeY - 1 || z === 0 || z === sizeZ - 1)) {
    return false;
  }
  const matId = materialAt(snap, x, y, z);
  if (matId < 0) return false;
  if (info && info.palette && info.palette.empty && info.palette.empty[matId]) return false;
  return true;
}

export function makeScratch() {
  return { opaque: new Float32Array(0), translucent: new Float32Array(0) };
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

function drawnOpaque(snap, info, x, y, z, opts) {
  return isCellDrawn(snap, info, x, y, z, opts) && isOpaqueState(info, materialAt(snap, x, y, z));
}

// Packs voxels into opaque and translucent instance buffers with CPU
// neighbor face culling. Callers run this only when the snapshot or the
// cutaway inputs change, never while the camera moves. The scratch
// buffers are reused across calls and grow only when the grid grows.
export function packInstances(snap, info, opts, overlayName, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const box = growScratch(scratch || makeScratch(), sizeX * sizeY * sizeZ);
  const layer = overlayName && overlayName !== "none" && snap.overlays ? snap.overlays[overlayName] : null;
  const colors = (info.palette && info.palette.colors) || [];
  let opaqueCount = 0;
  let translucentCount = 0;
  for (let z = 0; z < sizeZ; z++) {
    for (let y = 0; y < sizeY; y++) {
      for (let x = 0; x < sizeX; x++) {
        if (!isCellDrawn(snap, info, x, y, z, opts)) continue;
        const matId = materialAt(snap, x, y, z);
        const state = stateOf(info, matId);
        const opaque = state === 0 || state === 1;
        let keep = false;
        for (const [dx, dy, dz] of DIRS) {
          const nx = x + dx, ny = y + dy, nz = z + dz;
          if (opaque) {
            if (!drawnOpaque(snap, info, nx, ny, nz, opts)) { keep = true; break; }
          } else if (materialAt(snap, nx, ny, nz) !== matId && !drawnOpaque(snap, info, nx, ny, nz, opts)) {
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

// Resolves one palette color to [r, g, b] in 0..1. Accepts an [r, g, b]
// array in 0..255 or 0..1 space, or a CSS color string such as "#2456c8"
// or "rgb(36, 86, 200)" (the --s0..--s7 token values from computed style).
function rgb01(color) {
  if (Array.isArray(color) || ArrayBuffer.isView(color)) {
    return [0, 1, 2].map((i) => (Number(color[i]) > 1 ? Number(color[i]) / 255 : Number(color[i]) || 0));
  }
  if (typeof color === "string") {
    const text = color.trim();
    let m = text.match(/^#([0-9a-f]{6})$/i);
    if (m) {
      const n = parseInt(m[1], 16);
      return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
    }
    m = text.match(/^#([0-9a-f]{3})$/i);
    if (m) return [...m[1]].map((ch) => parseInt(ch + ch, 16) / 255);
    m = text.match(/rgba?\(([^)]+)\)/);
    if (m) {
      const parts = m[1].split(",").map((p) => Number(p));
      return [0, 1, 2].map((i) => (parts[i] > 1 ? parts[i] / 255 : parts[i] || 0));
    }
  }
  return [1, 1, 1];
}

// Facing nose offset and scale per facing (0 +x, 1 +z, 2 -x, 3 -z),
// relative to the agent cell corner. The +x entry is the brief example.
const NOSES = [
  [[0.85, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, 0.85], [0.24, 0.24, 0.32]],
  [[-0.17, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, -0.17], [0.24, 0.24, 0.32]],
];

// Packs agent bodies and facing noses (opaque) plus the selected-cell
// highlight (translucent). paletteColors is the resolved --s0..--s7 set.
export function packMarkers(snap, opts, selected, paletteColors, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const o = opts || {};
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  const agents = (snap.agents || []).filter((a) => a && a.alive && a.y <= cutY && a.z <= cutZ);
  const box = growScratch(scratch || makeScratch(), agents.length * 2 + 1);
  let opaqueCount = 0;
  for (const agent of agents) {
    const colors = paletteColors || [];
    const rgb = rgb01(colors[((agent.slot % 8) + 8) % 8]);
    const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    const accent = lum > 0.55 ? [0.05, 0.05, 0.05] : [1, 1, 1];
    putInstance(box.opaque, opaqueCount, agent.x + 0.15, agent.y + 0.05, agent.z + 0.15, 0.7, 0.9, 0.7, rgb[0], rgb[1], rgb[2], 1.0);
    opaqueCount += 1;
    const [off, scale] = NOSES[agent.facing] || NOSES[0];
    putInstance(box.opaque, opaqueCount, agent.x + off[0], agent.y + off[1], agent.z + off[2], scale[0], scale[1], scale[2], accent[0], accent[1], accent[2], 1.0);
    opaqueCount += 1;
  }
  let translucentCount = 0;
  if (selected && selected.x >= 0 && selected.y >= 0 && selected.z >= 0 && selected.x < sizeX && selected.y < sizeY && selected.z < sizeZ) {
    putInstance(box.translucent, 0, selected.x - 0.04, selected.y - 0.04, selected.z - 0.04, 1.08, 1.08, 1.08, 1.0, 0.85, 0.2, 0.35);
    translucentCount = 1;
  }
  return { opaque: box.opaque, opaqueCount, translucent: box.translucent, translucentCount };
}

// Vertical field of view (45 degrees), shared by the projection in
// cameraViewProj and the default-camera fit below so they cannot drift.
export const CAMERA_FOV = Math.PI / 4;

export function defaultCamera(shape, aspect) {
  const [sizeX, sizeY, sizeZ] = shape;
  // Fit the whole world box by its bounding sphere: center at the box
  // center, radius half the box diagonal. The eye distance must put the
  // sphere inside the frustum, so asin(radius / dist) must stay within
  // half the smaller of the vertical and horizontal fields of view. A
  // 1.05 margin keeps the box comfortably inside the frame.
  const radius = 0.5 * Math.sqrt(sizeX * sizeX + sizeY * sizeY + sizeZ * sizeZ);
  const halfV = CAMERA_FOV / 2;
  let half = halfV;
  if (aspect && Number.isFinite(aspect) && aspect > 0) {
    half = Math.min(halfV, Math.atan(Math.tan(halfV) * aspect));
  }
  const dist = (radius / Math.sin(half)) * 1.05;
  return { yaw: 0.72, pitch: 0.52, dist, tx: sizeX / 2, ty: sizeY / 2, tz: sizeZ / 2 };
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function normalize(a) {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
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

// Perspective (45 degree) view-projection for the orbit camera. Returns
// the eye point plus column-major vp and invVp matrices as Float32Array(16).
export function cameraViewProj(cam, aspect) {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const eye = [cam.tx + cam.dist * cp * Math.sin(cam.yaw), cam.ty + cam.dist * sp, cam.tz + cam.dist * cp * Math.cos(cam.yaw)];
  const target = [cam.tx, cam.ty, cam.tz];
  const fwd = normalize(sub(target, eye));
  const right = normalize(cross(fwd, [0, 1, 0]));
  const up = cross(right, fwd);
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
  return { eye, vp, invVp: invert(vp) };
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

// First drawn cell hit by the ray, or null. Slab-tests the world box
// [0, X] x [0, Y] x [0, Z], then steps cell by cell with the exact
// Amanatides and Woo DDA until the ray leaves the grid.
export function pickVoxel(origin, dir, snap, info, opts) {
  const shape = snap.shape;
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
  const maxSteps = shape[0] + shape[1] + shape[2] + 5;
  for (let i = 0; i < maxSteps; i++) {
    if (cell[0] < 0 || cell[1] < 0 || cell[2] < 0 || cell[0] >= shape[0] || cell[1] >= shape[1] || cell[2] >= shape[2]) {
      return null;
    }
    if (isCellDrawn(snap, info, cell[0], cell[1], cell[2], opts)) {
      return { x: cell[0], y: cell[1], z: cell[2] };
    }
    let axis = 0;
    if (tMax[1] < tMax[axis]) axis = 1;
    if (tMax[2] < tMax[axis]) axis = 2;
    cell[axis] += step[axis];
    tMax[axis] += tDelta[axis];
  }
  return null;
}
