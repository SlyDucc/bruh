// WebGL2 instanced voxel renderer. One instanced draw per buffer:
// opaque voxels, agent markers, translucent voxels, selection highlight,
// and the sandbox ghost. Packing is cached so camera motion only
// re-renders. Without WebGL2 this returns { supported: false }.
import {
  CUBE_NORM,
  CUBE_POS,
  INSTANCE_OFFSETS, INSTANCE_OFFSETS_BYTES,
  INSTANCE_STRIDE, INSTANCE_STRIDE_BYTES,
  cameraBasis,
  cameraRay,
  cameraViewProj,
  defaultCamera,
  refitCamera,
  makeScratch,
  packInstances,
  pickVoxel,
} from "./geom.js";
import { parseColor } from "./color.js";
import { agentPicker, packMarkers } from "./markers.js";
import { capsuleMesh } from "./capsule.js";
import { createDynamicBuffers, createProgram, makeMesh, uploadFaces } from "./gl.js";

const VERT = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aInstPos;
layout(location = 3) in vec3 aInstData;
layout(location = 4) in vec4 aInstColor;
uniform mat4 uViewProj;
uniform bool uCapsule;
uniform bool uBlock;
out vec3 vLocal;
flat out vec3 vData;
out vec3 vNorm;
out vec4 vColor;
void main() {
  vNorm = aNorm;
  vColor = aInstColor;
  vLocal = aPos;
  vData = aInstData;
  vec3 world = aInstPos + (uBlock || uCapsule ? aPos : aPos * aInstData);
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FRAG = `#version 300 es
precision mediump float;
uniform bool uCapsule;
uniform bool uBlock;
uniform highp sampler2DArray uFaces;
uniform float uGain;
in vec3 vLocal;
flat in vec3 vData;
in vec3 vNorm;
in vec4 vColor;
out vec4 fragColor;
void main() {
  vec3 lightDir = normalize(vec3(0.55, 0.85, 0.45));
  float diff = max(dot(normalize(vNorm), lightDir), 0.0);
  float lit = 0.42 + 0.58 * diff;
  vec4 color = vColor;
  if (uCapsule) {
    // The gaze ray can meet either rounded end as well as the side.
    float eye = smoothstep(0.93, 0.96, dot(normalize(vLocal), vData));
    color = vec4(mix(vColor.rgb, vec3(vColor.a), eye), 1.0);
  } else if (uBlock && uGain > 0.0) {
    // Match the camera's world axes on both sides of each face.
    vec2 uv = abs(vNorm.y) > 0.5 ? vLocal.xz
      : vec2(abs(vNorm.x) > 0.5 ? vLocal.z : vLocal.x, 1.0 - vLocal.y);
    float tone = texture(uFaces, vec3(uv, vData.x)).r * uGain;
    color.rgb = min(color.rgb * tone, vec3(1.0));
  }
  fragColor = vec4(color.rgb * lit, color.a);
}`;

function bindInstances(s, buf) {
  const gl = s.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  const layout = [
    [2, INSTANCE_OFFSETS.scale - INSTANCE_OFFSETS.pos, INSTANCE_OFFSETS_BYTES.pos],
    [3, INSTANCE_OFFSETS.color - INSTANCE_OFFSETS.scale, INSTANCE_OFFSETS_BYTES.scale],
    [4, INSTANCE_STRIDE - INSTANCE_OFFSETS.color, INSTANCE_OFFSETS_BYTES.color],
  ];
  for (const [loc, size, offset] of layout) {
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, INSTANCE_STRIDE_BYTES, offset);
    gl.vertexAttribDivisor(loc, 1);
  }
}

function upload(s, entry, packed, count) {
  if (!count) return; // a zero draw count already ignores any stale buffer contents
  const gl = s.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, entry.buf);
  gl.bufferData(gl.ARRAY_BUFFER, packed.subarray(0, count * INSTANCE_STRIDE), gl.DYNAMIC_DRAW);
}

function _shapeNow(s) { return (s.info && s.info.shape) || (s.snap && s.snap.shape) || null; }

function _clampCam(s) {
  if (!s.cam) return; s.cam.pitch = Math.min(1.48, Math.max(-1.48, s.cam.pitch));
  const shape = _shapeNow(s), maxDim = shape ? Math.max(shape[0], shape[1], shape[2], 1) : 1;
  s.cam.dist = Math.min(maxDim * 6 + 10, Math.max(2, s.cam.dist));
}

function _ensureSize(s) {
  const canvas = s.canvas, gl = s.gl;
  const rect = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round((rect.width || 640) * dpr)), h = Math.max(1, Math.round((rect.height || 480) * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h); return w / h;
}

function _drawInstanced(s, entry, count) {
  if (!count) return;
  const gl = s.gl;
  gl.uniform1i(s.uBlock, entry === s.dyn.opaque || entry === s.dyn.translucent);
  gl.bindVertexArray(entry.vao);
  gl.drawArraysInstanced(gl.TRIANGLES, 0, entry.vertices, count);
}

function _render(s) {
  if (s.frameId || s.lost) return;
  s.frameId = window.requestAnimationFrame(() => { s.frameId = 0; _drawFrame(s); });
}

function _drawFrame(s) {
  if (s.lost || !s.snap || !s.cam) return;
  const gl = s.gl;
  const frameStart = performance.now();
  const aspect = _ensureSize(s);
  s.cam = refitCamera(s.cam, s.snap.shape, aspect);
  const { vp } = cameraViewProj(s.cam, aspect, false);
  gl.useProgram(s.prog);
  gl.uniformMatrix4fv(s.uViewProj, false, vp);
  const neutral = s.info?.palette?.textures?.neutral;
  gl.uniform1f(s.uGain, neutral && s.overlay === "none" ? 255 / neutral : 0);
  // Clear color tracks the theme token, read fresh on every render so a
  // theme toggle is picked up by the next draw.
  const clear = parseColor(getComputedStyle(document.documentElement).getPropertyValue("--surface-subtle"), [0.96, 0.96, 0.96]);
  gl.clearColor(clear[0], clear[1], clear[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);
  gl.cullFace(gl.BACK);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
  _drawInstanced(s, s.dyn.opaque, s.counts.opaque);
  _drawInstanced(s, s.dyn.mOpaque, s.counts.mOpaque);
  if (s.counts.bodies) {
    gl.uniform1i(s.uCapsule, 1);
    _drawInstanced(s, s.dyn.bodies, s.counts.bodies);
    gl.uniform1i(s.uCapsule, 0);
  }
  gl.depthMask(false);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  _drawInstanced(s, s.dyn.translucent, s.counts.translucent); _drawInstanced(s, s.dyn.mTrans, s.counts.mTrans);
  _drawInstanced(s, s.dyn.ghost, s.ghostCount);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
  gl.bindVertexArray(null);
  const frameEnd = performance.now();
  const intervalMs = s.lastFrameTs ? frameEnd - s.lastFrameTs : frameEnd - frameStart;
  s.lastFrameTs = frameEnd;
  if (s.callbacks && s.callbacks.onFrame) s.callbacks.onFrame(frameEnd - frameStart, intervalMs);
}

function _resetCamera(s) {
  const shape = _shapeNow(s);
  if (shape) s.cam = { ...defaultCamera(shape, _ensureSize(s)), shapeKey: shape.join(",") };
  _clampCam(s); _render(s);
}

function _slotColors() {
  const styles = getComputedStyle(document.documentElement), out = [];
  for (let i = 0; i < 8; i++) out.push(styles.getPropertyValue(`--s${i}`).trim());
  return out;
}

function _setInfo(s, nextInfo) {
  if (!s.lost && s.info?.palette?.textures?.data !== nextInfo?.palette?.textures?.data) {
    uploadFaces(s.gl, s.faces, nextInfo?.palette);
  }
  s.info = nextInfo || null; s.lastSnap = null; s.lastMarkerSnap = null;
  if (s.info && s.info.shape && (!s.cam || s.cam.shapeKey !== s.info.shape.join(","))) {
    s.cam = defaultCamera(s.info.shape, _ensureSize(s)); s.cam.shapeKey = s.info.shape.join(","); _clampCam(s);
  }
  _render(s);
}

function _update(s, nextSnap, nextOpts, nextOverlay, nextSelected) {
  if (!nextSnap) return;
  const shapeChanged = s.snap && s.snap.shape.join(",") !== nextSnap.shape.join(",");
  s.snap = nextSnap; s.opts = nextOpts || {};
  s.overlay = nextOverlay || "none"; s.selected = nextSelected || null;
  if (!s.cam || shapeChanged) {
    s.cam = defaultCamera(s.snap.shape, _ensureSize(s));
    s.cam.shapeKey = s.snap.shape.join(",");
    _clampCam(s);
  }
  if (!s.info) return;
  const opts = s.opts;
  const hiddenKey = opts.hiddenMaterials ? [...opts.hiddenMaterials].sort((a, b) => a - b).join(",") : "";
  const voxelKey = [s.overlay, opts.showShell ? 1 : 0, opts.cutX, opts.cutY, opts.cutZ, hiddenKey].join("|");
  if (s.snap !== s.lastSnap || voxelKey !== s.lastVoxelKey) {
    const packed = (s.sandboxPacker || packInstances)(s.snap, s.info, opts, s.overlay, s.voxelScratch);
    s.counts.opaque = packed.opaqueCount; s.counts.translucent = packed.translucentCount;
    upload(s, s.dyn.opaque, packed.opaque, packed.opaqueCount); upload(s, s.dyn.translucent, packed.translucent, packed.translucentCount);
    s.lastSnap = s.snap;
    s.lastVoxelKey = voxelKey;
  }
  const colors = _slotColors();
  const selKey = s.selected ? `${s.selected.x},${s.selected.y},${s.selected.z}` : "";
  const markerKey = [selKey, opts.cutX, opts.cutY, opts.cutZ, colors.join(",")].join("|");
  if (s.snap !== s.lastMarkerSnap || markerKey !== s.lastMarkerKey) {
    const packed = packMarkers(s.snap, opts, s.selected, colors, s.markerScratch);
    s.counts.bodies = packed.bodyCount;
    upload(s, s.dyn.bodies, packed.bodies, packed.bodyCount);
    s.counts.mOpaque = packed.opaqueCount; s.counts.mTrans = packed.translucentCount;
    upload(s, s.dyn.mOpaque, packed.opaque, packed.opaqueCount); upload(s, s.dyn.mTrans, packed.translucent, packed.translucentCount);
    s.lastMarkerSnap = s.snap;
    s.lastMarkerKey = markerKey;
  }
  _render(s);
}

function _pan(s, dx, dy) {
  if (!s.cam) return;
  const { right, up } = cameraBasis(s.cam), scale = s.cam.dist * 0.0016;
  s.cam.tx += -dx * scale * right[0] + dy * scale * up[0];
  s.cam.ty += -dx * scale * right[1] + dy * scale * up[1];
  s.cam.tz += -dx * scale * right[2] + dy * scale * up[2];
}

function _rayAt(s, clientX, clientY) {
  if (!s.cam) return null;
  const rect = s.canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
  const aspect = s.canvas.width / Math.max(1, s.canvas.height);
  return cameraRay(s.cam, aspect, ndcX, ndcY);
}

function _pickAt(s, clientX, clientY) {
  if (!s.snap || !s.info) return;
  const ray = _rayAt(s, clientX, clientY);
  if (!ray) return;
  const hit = pickVoxel(ray.origin, ray.dir, s.snap, s.info, s.opts, agentPicker(ray.origin, ray.dir, s.snap, s.opts));
  if (hit && s.callbacks && s.callbacks.onPick) s.callbacks.onPick(hit);
}

function _setGhost(s, packed) {
  s.ghostCount = packed && packed.length ? Math.floor(packed.length / INSTANCE_STRIDE) : 0;
  if (s.ghostCount) upload(s, s.dyn.ghost, packed, s.ghostCount);
  _render(s);
}
function _setSandbox(s, packer) {
  s.sandboxOn = Boolean(packer); s.sandboxPacker = packer || null;
  s.lastSnap = null; s.lastMarkerSnap = null; _render(s);
}
function _orbitBy(s, dx, dy) { if (!s.cam) return; s.cam.yaw -= dx * 0.005; s.cam.pitch += dy * 0.005; _clampCam(s); _render(s); }
function _zoomBy(s, factor) { if (!s.cam || !(factor > 0)) return; s.cam.dist *= factor; _clampCam(s); _render(s); }
function _focusAt(s, x, y, z) { if (!s.cam) return; s.cam.tx = x + 0.5; s.cam.ty = y + 0.5; s.cam.tz = z + 0.5; _render(s); }
function _moveTarget(s, dx, dy, dz) { if (!s.cam) return; s.cam.tx += dx; s.cam.ty += dy; s.cam.tz += dz; _render(s); }
function _cameraAxes(s) {
  if (!s.cam) return null;
  const { right, fwd, up } = cameraBasis(s.cam), len = Math.hypot(fwd[0], fwd[2]) || 1;
  return { right, fwdH: [fwd[0] / len, 0, fwd[2] / len], up };
}

function _onContextLost(s, ev) {
  ev.preventDefault();
  s.lost = true;
  if (s.frameId) window.cancelAnimationFrame(s.frameId);
  s.frameId = 0;
}
function _onContextRestored(s) {
  if (!_createResources(s)) return;
  s.lost = false;
  s.ghostCount = 0;
  s.lastSnap = null;
  s.lastMarkerSnap = null;
  if (s.snap && s.info) _update(s, s.snap, s.opts, s.overlay, s.selected);
  else _render(s);
}
function _onWheel(s, ev) {
  ev.preventDefault();
  if (s.sandboxOn) return;
  if (!s.cam) return;
  s.cam.dist *= Math.exp(ev.deltaY * 0.001);
  _clampCam(s);
  _render(s);
}
function _onPointerDown(s, ev) {
  if (s.sandboxOn) return;
  try { s.canvas.setPointerCapture(ev.pointerId); } catch { /* capture is best effort */ }
  s.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (s.pointers.size === 1) {
    s.lastX = ev.clientX;
    s.lastY = ev.clientY;
    s.traveled = 0;
    s.dragMode = ev.button === 2 || ev.shiftKey ? "pan" : "orbit";
  } else if (s.pointers.size === 2) {
    const pts = [...s.pointers.values()];
    s.pinch = { dist: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y),
      cx: (pts[0].x + pts[1].x) / 2, cy: (pts[0].y + pts[1].y) / 2 };
    s.traveled = 99;
  }
}
function _onPointerMove(s, ev) {
  if (s.sandboxOn) return;
  if (!s.pointers.has(ev.pointerId) || !s.cam) return;
  s.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (s.pointers.size === 2 && s.pinch) {
    const pts = [...s.pointers.values()];
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y), cx = (pts[0].x + pts[1].x) / 2, cy = (pts[0].y + pts[1].y) / 2;
    if (s.pinch.dist > 0 && dist > 0) s.cam.dist *= s.pinch.dist / dist;
    _pan(s, cx - s.pinch.cx, cy - s.pinch.cy); s.pinch = { dist, cx, cy }; _clampCam(s); _render(s); return;
  }
  if (s.pointers.size !== 1) return;
  const dx = ev.clientX - s.lastX;
  const dy = ev.clientY - s.lastY;
  s.lastX = ev.clientX;
  s.lastY = ev.clientY;
  s.traveled += Math.abs(dx) + Math.abs(dy);
  if (s.dragMode === "pan") {
    _pan(s, dx, dy);
  } else {
    s.cam.yaw -= dx * 0.005;
    s.cam.pitch += dy * 0.005;
    _clampCam(s);
  }
  _render(s);
}
function _endPointer(s, ev) {
  if (s.sandboxOn) return;
  const wasSingle = s.pointers.size === 1 && s.pointers.has(ev.pointerId);
  s.pointers.delete(ev.pointerId); if (s.pointers.size < 2) s.pinch = null;
  if (wasSingle && s.traveled < 5) _pickAt(s, ev.clientX, ev.clientY);
  if (s.pointers.size === 0) s.traveled = 0;
}

function _createResources(s) {
  const gl = s.gl;
  const prog = createProgram(gl, VERT, FRAG);
  if (!prog) return false;
  s.prog = prog;
  s.uViewProj = gl.getUniformLocation(prog, "uViewProj");
  s.uCapsule = gl.getUniformLocation(prog, "uCapsule");
  s.uBlock = gl.getUniformLocation(prog, "uBlock");
  s.uGain = gl.getUniformLocation(prog, "uGain");
  s.faces = gl.createTexture();
  uploadFaces(gl, s.faces, s.info?.palette);
  const cube = makeMesh(gl, CUBE_POS, CUBE_NORM), body = capsuleMesh();
  const capsule = makeMesh(gl, body.positions, body.normals);
  s.dyn = createDynamicBuffers(gl, cube, capsule, (buf) => bindInstances(s, buf));
  return true;
}

export function createView3D(canvas, callbacks) {
  let gl = null;
  try {
    gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  } catch {
    gl = null;
  }
  if (!gl) return { supported: false };
  const s = { canvas, callbacks, gl,
    info: null, snap: null, opts: {}, overlay: "none", selected: null, cam: null, lost: false,
    lastSnap: null, lastVoxelKey: "", lastMarkerSnap: null, lastMarkerKey: "",
    counts: { bodies: 0, opaque: 0, translucent: 0, mOpaque: 0, mTrans: 0 },
    voxelScratch: makeScratch(), markerScratch: makeScratch(), pointers: new Map(),
    dragMode: "orbit", lastX: 0, lastY: 0, traveled: 0, pinch: null,
    sandboxPacker: null, sandboxOn: false, ghostCount: 0, frameId: 0, lastFrameTs: 0, dyn: null };
  if (!_createResources(s)) return { supported: false };
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("webglcontextlost", (ev) => _onContextLost(s, ev));
  canvas.addEventListener("webglcontextrestored", () => _onContextRestored(s));
  canvas.addEventListener("wheel", (ev) => _onWheel(s, ev), { passive: false });
  canvas.addEventListener("dblclick", () => _resetCamera(s));
  canvas.addEventListener("pointerdown", (ev) => _onPointerDown(s, ev));
  canvas.addEventListener("pointermove", (ev) => _onPointerMove(s, ev));
  canvas.addEventListener("pointerup", (ev) => _endPointer(s, ev));
  canvas.addEventListener("pointercancel", (ev) => _endPointer(s, ev));
  window.addEventListener("resize", () => _render(s));
  return { supported: true, setInfo: (nextInfo) => _setInfo(s, nextInfo),
    update: (snap, opts, overlay, selected) => _update(s, snap, opts, overlay, selected),
    render: () => _render(s), resetCamera: () => _resetCamera(s), resize: () => _render(s),
    setGhost: (packed) => _setGhost(s, packed), setSandbox: (packer) => _setSandbox(s, packer),
    orbitBy: (dx, dy) => _orbitBy(s, dx, dy), panBy: (dx, dy) => _pan(s, dx, dy),
    zoomBy: (factor) => _zoomBy(s, factor), focusAt: (x, y, z) => _focusAt(s, x, y, z),
    moveTarget: (dx, dy, dz) => _moveTarget(s, dx, dy, dz), rayAt: (x, y) => _rayAt(s, x, y),
    cameraAxes: () => _cameraAxes(s) };
}
