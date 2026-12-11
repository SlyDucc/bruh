// WebGL2 instanced voxel renderer. One instanced draw per buffer:
// opaque voxels, agent markers, translucent voxels, selection highlight,
// and the sandbox ghost. Packing is cached so camera motion only
// re-renders. Without WebGL2 this returns { supported: false }.
import {
  CUBE_NORM,
  CUBE_POS,
  INSTANCE_OFFSETS, INSTANCE_OFFSETS_BYTES,
  INSTANCE_STRIDE, INSTANCE_STRIDE_BYTES,
  cameraViewProj,
  defaultCamera,
  makeScratch,
  packInstances,
  packMarkers,
  pickVoxel,
  screenRay,
} from "./geom3d.js";

const VERT = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aInstPos;
layout(location = 3) in vec3 aInstScale;
layout(location = 4) in vec4 aInstColor;
uniform mat4 uViewProj;
out vec3 vNorm;
out vec4 vColor;
void main() {
  vNorm = aNorm;
  vColor = aInstColor;
  vec3 world = aInstPos + aPos * aInstScale;
  gl_Position = uViewProj * vec4(world, 1.0);
}`;

const FRAG = `#version 300 es
precision mediump float;
in vec3 vNorm;
in vec4 vColor;
out vec4 fragColor;
void main() {
  vec3 lightDir = normalize(vec3(0.55, 0.85, 0.45));
  float diff = max(dot(normalize(vNorm), lightDir), 0.0);
  float lit = 0.42 + 0.58 * diff;
  fragColor = vec4(vColor.rgb * lit, vColor.a);
}`;

// Resolves a CSS color (token hex or rgb()) to [r, g, b] in 0..1.
function parseColor(text, fallback) {
  if (typeof text === "string") {
    const value = text.trim();
    let m = value.match(/^#([0-9a-f]{6})$/i);
    if (m) {
      const n = parseInt(m[1], 16);
      return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
    }
    m = value.match(/^#([0-9a-f]{3})$/i);
    if (m) return [...m[1]].map((ch) => parseInt(ch + ch, 16) / 255);
    m = value.match(/rgba?\(([^)]+)\)/);
    if (m) {
      const parts = m[1].split(",").map((p) => Number(p));
      return [0, 1, 2].map((i) => (parts[i] > 1 ? parts[i] / 255 : parts[i] || 0));
    }
  }
  return fallback;
}

function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function normalize(a) {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
}

export function createView3D(canvas, callbacks) {
  let gl = null;
  try {
    gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  } catch (e) {
    gl = null;
  }
  if (!gl) return { supported: false };

  function compile(type, src) {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { gl.deleteShader(shader); return null; }
    return shader;
  }
  const vs = compile(gl.VERTEX_SHADER, VERT);
  const fs = compile(gl.FRAGMENT_SHADER, FRAG);
  let prog = null;
  if (vs && fs) {
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      prog = null;
    }
  }
  if (vs) gl.deleteShader(vs);
  if (fs) gl.deleteShader(fs);
  if (!prog) return { supported: false };
  const uViewProj = gl.getUniformLocation(prog, "uViewProj");

  function makeStatic(data) {
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return buf;
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  makeStatic(CUBE_POS);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  makeStatic(CUBE_NORM);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  const dyn = {};
  for (const name of ["opaque", "translucent", "mOpaque", "mTrans", "ghost"]) dyn[name] = gl.createBuffer();
  gl.bindVertexArray(null);

  let info = null, snap = null, opts = {}, overlay = "none", selected = null;
  let cam = null, lost = false;
  let lastSnap = null, lastVoxelKey = "", lastMarkerSnap = null, lastMarkerKey = "";
  const counts = { opaque: 0, translucent: 0, mOpaque: 0, mTrans: 0 };
  const voxelScratch = makeScratch();
  const markerScratch = makeScratch();
  const pointers = new Map();
  let dragMode = "orbit", lastX = 0, lastY = 0, traveled = 0;
  let pinch = null;
  let sandboxPacker = null, sandboxOn = false, ghostCount = 0;


  function bindInstances(buf) {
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

  function upload(buf, packed, count) { gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, packed.subarray(0, count * INSTANCE_STRIDE), gl.DYNAMIC_DRAW); }

  function shapeNow() { return (info && info.shape) || (snap && snap.shape) || null; }

  function clampCam() {
    if (!cam) return; cam.pitch = Math.min(1.48, Math.max(-1.48, cam.pitch));
    const shape = shapeNow(), maxDim = shape ? Math.max(shape[0], shape[1], shape[2], 1) : 1;
    cam.dist = Math.min(maxDim * 6 + 10, Math.max(2, cam.dist));
  }

  function ensureSize() {
    const rect = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round((rect.width || 640) * dpr)), h = Math.max(1, Math.round((rect.height || 480) * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h); return w / h;
  }

  function drawInstanced(buf, count) {
    if (!count) return; bindInstances(buf); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count);
  }

  function render() {
    if (lost || !snap || !cam) return;
    const aspect = ensureSize();
    const { vp } = cameraViewProj(cam, aspect);
    gl.useProgram(prog);
    gl.uniformMatrix4fv(uViewProj, false, vp);
    // Clear color tracks the theme token, read fresh on every render so a
    // theme toggle is picked up by the next draw.
    const clear = parseColor(getComputedStyle(document.documentElement).getPropertyValue("--surface-subtle"), [0.96, 0.96, 0.96]);
    gl.clearColor(clear[0], clear[1], clear[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.bindVertexArray(vao);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    drawInstanced(dyn.opaque, counts.opaque);
    drawInstanced(dyn.mOpaque, counts.mOpaque);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    drawInstanced(dyn.translucent, counts.translucent); drawInstanced(dyn.mTrans, counts.mTrans);
    drawInstanced(dyn.ghost, ghostCount);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }

  function resetCamera() {
    const shape = shapeNow(); if (shape) cam = defaultCamera(shape, ensureSize());
    clampCam(); render();
  }

  function slotColors() {
    const styles = getComputedStyle(document.documentElement), out = [];
    for (let i = 0; i < 8; i++) out.push(styles.getPropertyValue(`--s${i}`).trim());
    return out;
  }

  function setInfo(nextInfo) {
    info = nextInfo || null; lastSnap = null; lastMarkerSnap = null;
    if (info && info.shape && (!cam || cam.shapeKey !== info.shape.join(","))) {
      cam = defaultCamera(info.shape, ensureSize()); cam.shapeKey = info.shape.join(","); clampCam();
    }
    render();
  }

  function update(nextSnap, nextOpts, nextOverlay, nextSelected) {
    if (!nextSnap) return;
    const shapeChanged = snap && snap.shape.join(",") !== nextSnap.shape.join(",");
    snap = nextSnap; opts = nextOpts || {};
    overlay = nextOverlay || "none"; selected = nextSelected || null;
    if (!cam || shapeChanged) {
      cam = defaultCamera(snap.shape, ensureSize());
      cam.shapeKey = snap.shape.join(",");
      clampCam();
    }
    if (!info) return;
    const voxelKey = [overlay, opts.showShell ? 1 : 0, opts.cutX, opts.cutY, opts.cutZ, opts.hiddenMaterials ? opts.hiddenMaterials.size : 0].join("|");
    if (snap !== lastSnap || voxelKey !== lastVoxelKey) {
      const packed = (sandboxPacker || packInstances)(snap, info, opts, overlay, voxelScratch);
      counts.opaque = packed.opaqueCount; counts.translucent = packed.translucentCount;
      upload(dyn.opaque, packed.opaque, packed.opaqueCount); upload(dyn.translucent, packed.translucent, packed.translucentCount);
      lastSnap = snap;
      lastVoxelKey = voxelKey;
      lastMarkerSnap = null;
    }
    const colors = slotColors();
    const selKey = selected ? `${selected.x},${selected.y},${selected.z}` : "";
    const markerKey = [selKey, opts.cutY, opts.cutZ, colors.join(",")].join("|");
    if (snap !== lastMarkerSnap || markerKey !== lastMarkerKey) {
      const packed = packMarkers(snap, opts, selected, colors, markerScratch);
      counts.mOpaque = packed.opaqueCount; counts.mTrans = packed.translucentCount;
      upload(dyn.mOpaque, packed.opaque, packed.opaqueCount); upload(dyn.mTrans, packed.translucent, packed.translucentCount);
      lastMarkerSnap = snap;
      lastMarkerKey = markerKey;
    }
    render();
  }

  function pan(dx, dy) {
    if (!cam) return;
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const fwd = [-cp * Math.sin(cam.yaw), -sp, -cp * Math.cos(cam.yaw)];
    const right = normalize(cross(fwd, [0, 1, 0])), up = cross(right, fwd), scale = cam.dist * 0.0016;
    cam.tx += -dx * scale * right[0] + dy * scale * up[0];
    cam.ty += -dx * scale * right[1] + dy * scale * up[1];
    cam.tz += -dx * scale * right[2] + dy * scale * up[2];
  }

  function rayAt(clientX, clientY) {
    if (!cam) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const aspect = canvas.width / Math.max(1, canvas.height);
    const { eye, invVp } = cameraViewProj(cam, aspect);
    return screenRay(ndcX, ndcY, invVp, eye);
  }

  function pickAt(clientX, clientY) {
    if (!snap || !info) return;
    const ray = rayAt(clientX, clientY);
    if (!ray) return;
    const hit = pickVoxel(ray.origin, ray.dir, snap, info, { showShell: opts.showShell, cutY: opts.cutY, cutZ: opts.cutZ });
    if (hit && callbacks && callbacks.onPick) callbacks.onPick(hit.x, hit.y, hit.z);
  }

  function setGhost(packed) {
    ghostCount = packed && packed.length ? Math.floor(packed.length / INSTANCE_STRIDE) : 0;
    if (ghostCount) upload(dyn.ghost, packed, ghostCount);
    render();
  }
  function setSandbox(packer) {
    sandboxOn = Boolean(packer); sandboxPacker = packer || null;
    lastSnap = null; lastMarkerSnap = null; render();
  }
  function orbitBy(dx, dy) { if (!cam) return; cam.yaw -= dx * 0.005; cam.pitch += dy * 0.005; clampCam(); render(); }
  function zoomBy(factor) { if (!cam || !(factor > 0)) return; cam.dist *= factor; clampCam(); render(); }
  function focusAt(x, y, z) { if (!cam) return; cam.tx = x + 0.5; cam.ty = y + 0.5; cam.tz = z + 0.5; render(); }
  function moveTarget(dx, dy, dz) { if (!cam) return; cam.tx += dx; cam.ty += dy; cam.tz += dz; render(); }
  function cameraAxes() {
    if (!cam) return null;
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const fwd = [-cp * Math.sin(cam.yaw), -sp, -cp * Math.cos(cam.yaw)];
    const right = normalize(cross(fwd, [0, 1, 0]));
    return { right, fwdH: normalize([fwd[0], 0, fwd[2]]), up: cross(right, fwd) };
  }

  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("webglcontextlost", (ev) => {
    ev.preventDefault();
    lost = true;
  });
  canvas.addEventListener("webglcontextrestored", () => {
    lost = false;
    lastSnap = null;
    lastMarkerSnap = null;
    if (snap && info) update(snap, opts, overlay, selected);
    else render();
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    if (sandboxOn) return;
    if (!cam) return;
    cam.dist *= Math.exp(ev.deltaY * 0.001);
    clampCam();
    render();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => resetCamera());
  canvas.addEventListener("pointerdown", (ev) => {
    if (sandboxOn) return;
    try { canvas.setPointerCapture(ev.pointerId); } catch (e) { /* capture is best effort */ }
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pointers.size === 1) {
      lastX = ev.clientX;
      lastY = ev.clientY;
      traveled = 0;
      dragMode = ev.button === 2 || ev.shiftKey ? "pan" : "orbit";
    } else if (pointers.size === 2) {
      const pts = [...pointers.values()];
      pinch = { dist: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y),
        cx: (pts[0].x + pts[1].x) / 2, cy: (pts[0].y + pts[1].y) / 2 };
      traveled = 99;
    }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (sandboxOn) return;
    if (!pointers.has(ev.pointerId) || !cam) return;
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pointers.size === 2 && pinch) {
      const pts = [...pointers.values()];
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y), cx = (pts[0].x + pts[1].x) / 2, cy = (pts[0].y + pts[1].y) / 2;
      if (pinch.dist > 0 && dist > 0) cam.dist *= pinch.dist / dist;
      pan(cx - pinch.cx, cy - pinch.cy); pinch = { dist, cx, cy }; clampCam(); render(); return;
    }
    if (pointers.size !== 1) return;
    const dx = ev.clientX - lastX;
    const dy = ev.clientY - lastY;
    lastX = ev.clientX;
    lastY = ev.clientY;
    traveled += Math.abs(dx) + Math.abs(dy);
    if (dragMode === "pan") {
      pan(dx, dy);
    } else {
      cam.yaw -= dx * 0.005;
      cam.pitch += dy * 0.005;
      clampCam();
    }
    render();
  });
  function endPointer(ev) {
    if (sandboxOn) return;
    const wasSingle = pointers.size === 1 && pointers.has(ev.pointerId);
    pointers.delete(ev.pointerId); if (pointers.size < 2) pinch = null;
    if (wasSingle && traveled < 5) pickAt(ev.clientX, ev.clientY);
    if (pointers.size === 0) traveled = 0;
  }
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  window.addEventListener("resize", () => render());

  return { supported: true, setInfo, update, render, resetCamera, resize: render,
    setGhost, setSandbox, orbitBy, panBy: pan, zoomBy, focusAt, moveTarget, rayAt, cameraAxes };
}
