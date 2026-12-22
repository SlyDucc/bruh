// Sandbox 3D input for the view3d canvas only: camera, LMB tools,
// fast modifiers, ghost preview, work plane, box drag-height flow.
import { materialAt } from "../decode.js";
import { packGhostInstances, pickVoxelWithFace } from "./geom3d.js";
export const DRAG_PX = 5;
const TOOL_KEYS = { t: "attach", "1": "attach", r: "erase", "2": "erase", b: "box", "3": "box",
  h: "heat", "4": "heat", c: "charge", "5": "charge", i: "inspect", "6": "inspect", g: "spawn", "7": "spawn" };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function _pickOpts(s) {
  const planeAxis = s.state.planeAxis, planeIndex = s.state.planeIndex;
  return { showShell: s.state.showShell, cutX: s.state.cutX, cutY: s.state.cutY, cutZ: s.state.cutZ,
    hiddenMaterials: s.state.hiddenMaterials, agents: s.state.tool === "inspect" && !(s.drag && s.drag.mode !== "edit"),
    plane: s.state.workPlaneOn ? {axis:planeAxis, index:planeIndex} : null };
}
function _hitAt(s, clientX, clientY) {
  const snap = s.ctx.snap(), info = s.ctx.info(); if (!snap || !info) return null;
  const ray = s.view.rayAt(clientX, clientY); if (!ray) return null; s.lastRayDir = ray.dir;
  return pickVoxelWithFace(ray.origin, ray.dir, snap, info, _pickOpts(s));
}
function _effTool(s) {
  let tool = s.state.tool;
  if (s.shiftDown && tool === "attach") tool = "erase"; else if (s.shiftDown && tool === "erase") tool = "attach";
  return { tool, cool: tool === "heat" && s.shiftDown };
}
function _targetCell(hit, tool) {
  if (!hit) return null; if (tool === "attach" || tool === "spawn") return hit.adjacent || [hit.x, hit.y, hit.z];
  return hit.kind === "cut" ? null : [hit.x, hit.y, hit.z]; // The cut hides this cell.
}
function _anchorNormal(s, hit) {
  if (hit && (hit.normal[0] || hit.normal[1] || hit.normal[2])) return hit.normal.slice();
  const n = [0, 0, 0], axis = s.state.planeAxis; n[axis] = s.lastRayDir && s.lastRayDir[axis] < 0 ? 1 : -1; return n;
}
function _boxCoords(s, bs) {
  const a = bs.a, b = bs.b, n = bs.normal;
  const axis = n[0] !== 0 ? 0 : n[1] !== 0 ? 1 : 2;
  const h = s.boxHeight === 0 ? 1 : s.boxHeight, far = a[axis] + (h > 0 ? h - 1 : h + 1) * n[axis];
  const c1 = b.slice(); c1[axis] = far;
  const lo = [0, 1, 2].map((i) => Math.min(a[i], c1[i]));
  const hi = [0, 1, 2].map((i) => Math.max(a[i], c1[i]));
  return { x0: lo[0], y0: lo[1], z0: lo[2], x1: hi[0], y1: hi[1], z1: hi[2] };
}
function _ghostColor(s, tool, cool) {
  const info = s.ctx.info();
  const rgb = info && info.palette && info.palette.colors ? info.palette.colors[s.state.materialId] : null;
  if (tool === "erase" || (tool === "box" && (s.boxState ? s.boxState.erase : s.shiftDown))) return [1, 0.3, 0.25];
  if (tool === "heat") return cool ? [0.35, 0.6, 1] : [1, 0.55, 0.25];
  if (tool === "charge") return [0.3, 0.85, 0.9];
  if (tool === "inspect") return [0.9, 0.85, 0.3];
  return rgb ? [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255] : [0.9, 0.9, 0.9];
}
function _refreshGhost(s) {
  const snap = s.ctx.snap(), info = s.ctx.info(); if (!snap || !info || typeof s.view.setGhost !== "function") return;
  const pv = {};
  if (s.state.workPlaneOn) { pv.plane = { axis: s.state.planeAxis, index: s.state.planeIndex }; pv.size = snap.shape; }
  const { tool, cool } = _effTool(s), col = _ghostColor(s, tool, cool);
  if (s.boxState) {
    pv.box = Object.assign(_boxCoords(s, s.boxState), { color: col, alpha: 0.35 });
  } else if (s.lastHit && tool !== "box") {
    const cell = _targetCell(s.lastHit, tool);
    if (cell) pv.brush = {center: cell, radius: s.state.brushRadius, shape: s.state.brushShape,
      color: col, alpha: 0.55};
  }
  if (s.state.visionCells && s.state.visionCells.length) {pv.vision = s.state.visionCells;pv.aim = s.state.visionAim;}
  s.view.setGhost(packGhostInstances(pv, info));
}
function _brushFields(s) { return { brush_size: s.state.brushRadius, brush_shape: s.state.brushShape,
    include_shell: Boolean(s.state.showShell) }; }
function _editAt(s, op, c, extra) { s.ctx.postEdit(Object.assign({ op, x: c[0], y: c[1], z: c[2] },
    extra || {}, _brushFields(s)), s.drag && s.drag.stroke); }
function _applyToolAt(s, hit) {
  if (!hit) return;
  const { tool, cool } = _effTool(s);
  const tf = cool ? { delta_temp: -Math.round(s.state.tempValue) } : { temp: s.state.tempValue };
  const charge = clamp(Math.round(s.state.chargeValue) || 0, -127, 127);
  if (tool === "attach") { const c = _targetCell(hit, tool);
    if (c) _editAt(s, "paint", c, { material: s.state.materialId }); }
  else if (tool === "erase") _editAt(s, "erase", [hit.x, hit.y, hit.z]);
  else if (tool === "heat") _editAt(s, "heat", [hit.x, hit.y, hit.z], tf);
  else if (tool === "charge") _editAt(s, "charge", [hit.x, hit.y, hit.z], { charge });
  else if (tool === "spawn") {
    const c = _targetCell(hit, tool);
    if (c) s.ctx.postControl({ action: "spawn_agent", x: c[0], y: c[1], z: c[2],
      kind: s.state.agentKind, facing: s.state.facing });
  }
}
function _applyStroke(s, hit) {
  if (!s.drag || !hit) return;
  const { tool } = _effTool(s), cell = _targetCell(hit, tool); if (!cell) return;
  const key = `${tool}:${cell[0]},${cell[1]},${cell[2]}`; if (key === s.drag.strokeKey) return;
  s.drag.strokeKey = key; _applyToolAt(s, hit);
}
function _pickMaterialAt(s, hit) {
  const snap = s.ctx.snap(), info = s.ctx.info(); if (!hit || !snap || !info) return;
  if (hit.kind === "cut") return;
  const matId = materialAt(snap, hit.x, hit.y, hit.z), empty = info.palette && info.palette.empty;
  if (matId >= 0 && !(empty && empty[matId])) s.ctx.onPickMaterial(matId);
}
function _cancelBox(s) { s.boxState = null; s.boxHeight = 1; _refreshGhost(s); }
function _commitBox(s) {
  const snap = s.ctx.snap(); if (!s.boxState || !snap) return;
  const bc = _boxCoords(s, s.boxState), lim = [snap.shape[0] - 1, snap.shape[1] - 1, snap.shape[2] - 1];
  const keys = ["x0", "y0", "z0", "x1", "y1", "z1"], axes = [0, 1, 2, 0, 1, 2];
  keys.forEach((k, i) => { bc[k] = clamp(bc[k], 0, lim[axes[i]]); });
  const edit = Object.assign({ op: "box", include_shell: Boolean(s.state.showShell) }, bc);
  if (!s.boxState.erase) edit.material = s.state.materialId; s.ctx.postEdit(edit);
}
function _boxPointerDown(s, hit) {
  if (s.boxState && s.boxState.phase === "height") { _commitBox(s); s.boxState = null; s.boxHeight = 1; return; }
  if (!hit) return;
  const erase = s.shiftDown;
  const anchor = _targetCell(hit, erase ? "erase" : "attach");
  if (!anchor) return;
  s.boxState = { phase: "footprint", a: anchor.slice(), b: anchor.slice(),
    normal: _anchorNormal(s, hit), erase, lockY: 0 };
  s.boxHeight = 1;
}
function _movePlane(s, delta) {
  const snap = s.ctx.snap(), size = snap ? snap.shape[s.state.planeAxis] : 1;
  s.state.planeIndex = clamp(s.state.planeIndex + delta, 0, size - 1); s.ctx.onPlaneChange(); _refreshGhost(s);
}
function _setPlaneAxis(s, axis) {
  s.state.planeAxis = axis; const snap = s.ctx.snap();
  if (snap) s.state.planeIndex = clamp(s.state.planeIndex, 0, snap.shape[axis] - 1);
  s.ctx.onPlaneChange(); _refreshGhost(s);
}
function _onPointerDown(s, ev) {
  try { s.canvas.setPointerCapture(ev.pointerId); } catch (e) { /* capture is best effort */ }
  s.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (s.pointers.size === 2) {
    const pts = [...s.pointers.values()];
    s.pinch = { dist: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y),
      cx: (pts[0].x + pts[1].x) / 2, cy: (pts[0].y + pts[1].y) / 2 };
    s.drag = null; return;
  }
  if (s.pointers.size !== 1) return; let mode = "edit";
  if (ev.button === 2) mode = ev.shiftKey ? "pan" : "orbit";
  else if (ev.button === 1) mode = "pan";
  else if (ev.button === 0) mode = ev.altKey&&ev.shiftKey ? "pan" : ev.altKey ? "orbit" : s.spaceDown ? "pan" : "edit";
  s.drag = { mode, button: ev.button, alt: Boolean(ev.altKey), startX: ev.clientX, startY: ev.clientY,
    lastX: ev.clientX, lastY: ev.clientY, pendingX: 0, pendingY: 0, strokeKey: "",
    stroke: `${Date.now()}-${Math.random()}` };
  if (!s.boxState || s.boxState.phase !== "height") s.lastHit = _hitAt(s, ev.clientX, ev.clientY);
  if (mode === "edit") {
    const { tool } = _effTool(s);
    if (tool === "box") _boxPointerDown(s, s.lastHit);
    else if (tool !== "inspect" && tool !== "spawn") _applyStroke(s, s.lastHit);
  }
  _refreshGhost(s);
}
function _onPointerMove(s, ev) {
  const camera = Boolean(s.pinch) || Boolean(s.drag && s.drag.mode !== "edit");
  if (s.boxState && s.boxState.phase === "height" && !camera) {
    const axis = s.boxState.normal[0] !== 0 ? 0 : s.boxState.normal[1] !== 0 ? 1 : 2;
    const snap = s.ctx.snap(), maxCells = snap ? snap.shape[axis] : 64;
    let h = 1 - Math.round((ev.clientY - s.boxState.lockY) / 10);
    if (h === 0) h = ev.clientY >= s.boxState.lockY ? -1 : 1;
    s.boxHeight = clamp(h, -maxCells, maxCells); _refreshGhost(s); return;
  }
  s.lastHit = _hitAt(s, ev.clientX, ev.clientY);
  if (s.pointers.has(ev.pointerId)) s.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (s.pinch && s.pointers.size === 2) {
    const pts = [...s.pointers.values()];
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    const cx = (pts[0].x + pts[1].x) / 2, cy = (pts[0].y + pts[1].y) / 2;
    if (s.pinch.dist > 0 && dist > 0) s.view.zoomBy(s.pinch.dist / dist);
    s.view.panBy(cx - s.pinch.cx, cy - s.pinch.cy);
    s.pinch = { dist, cx, cy }; _refreshGhost(s); return;
  }
  if (!s.drag) { _refreshGhost(s); return; }
  const dx = ev.clientX - s.drag.lastX, dy = ev.clientY - s.drag.lastY;
  s.drag.lastX = ev.clientX; s.drag.lastY = ev.clientY;
  const travel = Math.hypot(ev.clientX - s.drag.startX, ev.clientY - s.drag.startY);
  if (s.drag.mode === "orbit" || s.drag.mode === "pan") {
    if (s.boxState) s.boxState.lockY += dy; // Camera drags must not change the box height.
    if (s.spaceDown && s.drag.mode === "pan") s.spaceDragged = true;
    s.drag.pendingX += dx; s.drag.pendingY += dy;
    if (travel >= DRAG_PX) {
      if (s.drag.mode === "orbit") s.view.orbitBy(s.drag.pendingX, s.drag.pendingY);
      else s.view.panBy(s.drag.pendingX, s.drag.pendingY); s.drag.pendingX = 0; s.drag.pendingY = 0;
    }
  } else if (s.boxState && s.boxState.phase === "footprint") {
    const cell = _targetCell(s.lastHit, s.boxState.erase ? "erase" : "attach");
    if (cell) s.boxState.b = cell.slice();
  } else _applyStroke(s, s.lastHit);
  _refreshGhost(s);
}
function _endPointer(s, ev) {
  s.pointers.delete(ev.pointerId); if (s.pointers.size < 2) s.pinch = null;
  if (!s.drag) return;
  const travel = Math.hypot(ev.clientX - s.drag.startX, ev.clientY - s.drag.startY);
  const shortClick = travel < DRAG_PX, hit = s.lastHit;
  if (shortClick && (s.drag.mode === "orbit" || s.drag.mode === "pan")) {
    if (s.boxState) { /* An open box takes no erase or material pick. */ }
    else if (s.drag.button === 2 && _targetCell(hit, "erase")) _editAt(s, "erase", _targetCell(hit, "erase"));
    else if (s.drag.button === 1 || (s.drag.button === 0 && s.drag.alt)) _pickMaterialAt(s, hit);
  } else if (s.drag.mode === "edit") {
    const { tool } = _effTool(s);
    if (tool === "box" && s.boxState && s.boxState.phase === "footprint") {
      Object.assign(s.boxState, { phase: "height", lockY: ev.clientY }); s.boxHeight = 1;
    }
    else if (shortClick && tool === "inspect" && hit) s.ctx.onSelect(hit);
    else if (shortClick && tool === "spawn") _applyToolAt(s, hit);
  } s.drag = null; _refreshGhost(s);
}
function _onPointerCancel(s, ev) { s.pointers.delete(ev.pointerId); s.pinch = null; s.drag = null;
  if (s.boxState && s.boxState.phase === "footprint") _cancelBox(s); }
function _onWheel(s, ev) {
  ev.preventDefault(); if (ev.shiftKey) _movePlane(s, ev.deltaY < 0 ? 1 : -1); // Shift+wheel: work plane
  else s.view.zoomBy(Math.exp(ev.deltaY * 0.001));
}
function _panStepKey(s, k) {
  const axes = s.view.cameraAxes(); if (!axes) return;
  const r = axes.right, f = axes.fwdH;
  if (k === "w" || k === "s") { const t = k === "w" ? 1 : -1; s.view.moveTarget(f[0] * t, 0, f[2] * t); }
  else if (k === "d" || k === "a") { const t = k === "d" ? 1 : -1; s.view.moveTarget(r[0] * t, r[1] * t, r[2] * t); }
  else if (k === "e" || k === "q") s.view.moveTarget(0, k === "e" ? 1 : -1, 0);
}
function _onBlur(s) { s.spaceDown = false; s.shiftDown = false; s.drag = null; s.pinch = null; }
function _onKeyDown(s, ev) {
  const tag = ev.target && ev.target.tagName; if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (ev.key === " ") ev.preventDefault(); // Space always pauses, even when a tool button has focus
  s.shiftDown = Boolean(ev.shiftKey); if (ev.key === "Shift") { _refreshGhost(s); return; }
  if (ev.ctrlKey || ev.metaKey) {
    const ck = ev.key.toLowerCase();
    if (ck === "z") { ev.preventDefault(); s.ctx.postControl({ action: ev.shiftKey ? "redo" : "undo" }); }
    else if (ck === "y") { ev.preventDefault(); s.ctx.postControl({ action: "redo" }); }
    return;
  }
  if (ev.key === "Escape") { _cancelBox(s); return; }
  if (ev.key === "PageUp") { ev.preventDefault(); _movePlane(s, 1); return; }
  if (ev.key === "PageDown") { ev.preventDefault(); _movePlane(s, -1); return; }
  if (ev.key === " ") { ev.preventDefault(); if (!ev.repeat) {s.spaceDown = true; s.spaceDragged = false;} return; }
  const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
  if (TOOL_KEYS[k]) { s.state.tool = TOOL_KEYS[k]; s.ctx.onToolChange(s.state.tool); _refreshGhost(s); return; }
  if (k === "x" || k === "y" || k === "z") { _setPlaneAxis(s, k === "x" ? 0 : k === "y" ? 1 : 2); return; }
  if (k === "p") {
    if (ev.shiftKey) { s.state.workPlaneOn = !s.state.workPlaneOn; s.ctx.onPlaneChange(); _refreshGhost(s); }
    else s.ctx.togglePause();
    return;
  }
  if (k === "v") { s.state.brushShape = s.state.brushShape === "sphere" ? "cube" : "sphere";
    s.ctx.onBrushChange(); _refreshGhost(s); return; }
  if (k === "[" || k === "-" || k === "]" || k === "+" || k === "=") {
    const d = k === "]" || k === "+" || k === "=" ? 1 : -1;
    s.state.brushRadius = clamp(s.state.brushRadius + d, 0, 8); s.ctx.onBrushChange(); _refreshGhost(s); return;
  }
  if (k === "." || ev.key === "ArrowRight") {
    ev.preventDefault(); s.ctx.postControl({ action: "tick", n: ev.shiftKey ? 4 : 1 }); return;
  }
  if (k === "/") { ev.preventDefault(); s.ctx.focusSearch(); return; }
  if (k === "f") {
    if (ev.shiftKey) s.view.resetCamera();
    else {
      const sel = s.ctx.selected();
      const c = s.lastHit ? [s.lastHit.x, s.lastHit.y, s.lastHit.z] : sel ? [sel.x, sel.y, sel.z] : null;
      if (c) s.view.focusAt(c[0], c[1], c[2]);
    }
    return;
  }
  if (k === "w" || k === "a" || k === "s" || k === "d" || k === "q" || k === "e") _panStepKey(s, k);
}
function _onKeyUp(s, ev) {
  const wasShift = s.shiftDown; s.shiftDown = Boolean(ev.shiftKey);
  if (ev.key === "Shift" && wasShift) _refreshGhost(s);
  if (ev.key === " ") { ev.preventDefault(); if (s.spaceDown && !s.spaceDragged) s.ctx.togglePause();
    s.spaceDown = false; }
}
export function attachSandboxInput(view, ctx) {
  const canvas = document.getElementById("view3d");
  if (!canvas || !view || !ctx) return { refreshGhost() {}, cancelBox() {} };
  const s = { canvas, view, ctx, state: ctx.state, pointers: new Map(), drag: null, pinch: null, lastHit: null,
    lastRayDir: null, spaceDown: false, spaceDragged: false, shiftDown: false, boxState: null, boxHeight: 1 };
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("mousedown", (ev) => { if (ev.button === 1) ev.preventDefault(); }); // Middle-drag.
  canvas.addEventListener("auxclick", (ev) => { if (ev.button === 1) ev.preventDefault(); });
  canvas.addEventListener("pointerdown", (ev) => _onPointerDown(s, ev));
  canvas.addEventListener("pointermove", (ev) => _onPointerMove(s, ev));
  canvas.addEventListener("pointerup", (ev) => _endPointer(s, ev));
  canvas.addEventListener("pointercancel", (ev) => _onPointerCancel(s, ev));
  canvas.addEventListener("wheel", (ev) => _onWheel(s, ev), { passive: false });
  window.addEventListener("keydown", (ev) => _onKeyDown(s, ev));
  window.addEventListener("keyup", (ev) => _onKeyUp(s, ev));
  window.addEventListener("blur", () => _onBlur(s));
  _refreshGhost(s);
  return { refreshGhost: () => _refreshGhost(s), cancelBox: () => _cancelBox(s),
    movePlane: (delta) => _movePlane(s, delta), setPlaneAxis: (axis) => _setPlaneAxis(s, axis) };
}
