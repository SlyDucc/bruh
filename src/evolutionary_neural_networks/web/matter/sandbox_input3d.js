// Sandbox 3D input for the view3d canvas only: camera, LMB tools,
// fast modifiers, ghost preview, work plane, box drag-height flow.
import { materialAt } from "./decode.js";
import { packGhostInstances, pickVoxelWithFace } from "./sandbox_geom3d.js";

export const DRAG_PX = 5;
const TOOL_KEYS = { t: "attach", "1": "attach", r: "erase", "2": "erase", b: "box", "3": "box",
  h: "heat", "4": "heat", c: "charge", "5": "charge", i: "inspect", "6": "inspect", g: "spawn", "7": "spawn" };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export function attachSandboxInput(view, ctx) {
  const canvas = document.getElementById("view3d");
  if (!canvas || !view || !ctx) return { refreshGhost() {}, cancelBox() {} };
  const state = ctx.state, pointers = new Map();
  let drag = null, pinch = null, lastHit = null, lastRayDir = null;
  let spaceDown = false, spaceDragged = false, shiftDown = false;
  let boxState = null, boxHeight = 1;

  function pickOpts() {
    const planeAxis = state.planeAxis, planeIndex = state.planeIndex;
    return { showShell: state.showShell, cutX: state.cutX, cutY: state.cutY, cutZ: state.cutZ,
      hiddenMaterials: state.hiddenMaterials, plane: state.workPlaneOn ? {axis: planeAxis, index: planeIndex} : null };
  }
  function hitAt(clientX, clientY) {
    const snap = ctx.snap(), info = ctx.info(); if (!snap || !info) return null;
    const ray = view.rayAt(clientX, clientY); if (!ray) return null;
    lastRayDir = ray.dir;
    return pickVoxelWithFace(ray.origin, ray.dir, snap, info, pickOpts());
  }
  function effTool() {
    let tool = state.tool;
    if (shiftDown && tool === "attach") tool = "erase"; else if (shiftDown && tool === "erase") tool = "attach";
    return { tool, cool: tool === "heat" && shiftDown };
  }
  function targetCell(hit, tool) {
    if (!hit) return null; if (tool === "attach" || tool === "spawn") return hit.adjacent || [hit.x, hit.y, hit.z];
    return [hit.x, hit.y, hit.z];
  }
  function anchorNormal(hit) {
    if (hit && (hit.normal[0] || hit.normal[1] || hit.normal[2])) return hit.normal.slice();
    const n = [0, 0, 0], axis = state.planeAxis; n[axis] = lastRayDir && lastRayDir[axis] < 0 ? 1 : -1; return n;
  }
  function boxCoords(bs) {
    const a = bs.a, b = bs.b, n = bs.normal;
    const axis = n[0] !== 0 ? 0 : n[1] !== 0 ? 1 : 2;
    const h = boxHeight === 0 ? 1 : boxHeight, far = a[axis] + (h > 0 ? h - 1 : h + 1) * n[axis];
    const c1 = b.slice(); c1[axis] = far;
    const lo = [0, 1, 2].map((i) => Math.min(a[i], c1[i]));
    const hi = [0, 1, 2].map((i) => Math.max(a[i], c1[i]));
    return { x0: lo[0], y0: lo[1], z0: lo[2], x1: hi[0], y1: hi[1], z1: hi[2] };
  }
  function ghostColor(tool, cool) {
    const info = ctx.info();
    const rgb = info && info.palette && info.palette.colors ? info.palette.colors[state.materialId] : null;
    if (tool === "erase" || (tool === "box" && (boxState ? boxState.erase : shiftDown))) return [1, 0.3, 0.25];
    if (tool === "heat") return cool ? [0.35, 0.6, 1] : [1, 0.55, 0.25];
    if (tool === "charge") return [0.3, 0.85, 0.9];
    if (tool === "inspect") return [0.9, 0.85, 0.3];
    return rgb ? [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255] : [0.9, 0.9, 0.9];
  }
  function refreshGhost() {
    const snap = ctx.snap(), info = ctx.info(); if (!snap || !info || typeof view.setGhost !== "function") return;
    const pv = {};
    if (state.workPlaneOn) { pv.plane = { axis: state.planeAxis, index: state.planeIndex }; pv.size = snap.shape; }
    const { tool, cool } = effTool(), col = ghostColor(tool, cool);
    if (boxState) {
      pv.box = Object.assign(boxCoords(boxState), { color: col, alpha: 0.35 });
    } else if (lastHit && tool !== "box") {
      const cell = targetCell(lastHit, tool);
      if (cell) pv.brush = {center: cell, radius: state.brushRadius, shape: state.brushShape, color: col, alpha: 0.55};
    }
    if (state.visionCells && state.visionCells.length) { pv.vision = state.visionCells; pv.aim = state.visionAim; }
    view.setGhost(packGhostInstances(pv, info));
  }
  function brushFields() {
    return { brush_size: state.brushRadius, brush_shape: state.brushShape, include_shell: Boolean(state.showShell) };
  }
  function editAt(op, c, extra) {
    ctx.postEdit(Object.assign({ op, x: c[0], y: c[1], z: c[2] }, extra || {}, brushFields()));
  }
  function applyToolAt(hit) {
    if (!hit) return;
    const { tool, cool } = effTool();
    const tf = cool ? { delta_temp: -Math.round(state.tempValue) } : { temp: state.tempValue };
    const charge = clamp(Math.round(state.chargeValue) || 0, -127, 127);
    if (tool === "attach") { const c = targetCell(hit, tool);
      if (c) editAt("paint", c, { material: state.materialId }); }
    else if (tool === "erase") editAt("erase", [hit.x, hit.y, hit.z]);
    else if (tool === "heat") editAt("heat", [hit.x, hit.y, hit.z], tf);
    else if (tool === "charge") editAt("charge", [hit.x, hit.y, hit.z], { charge });
    else if (tool === "spawn") {
      const c = targetCell(hit, tool);
      if (c) ctx.postControl({ action: "spawn_agent", x: c[0], y: c[1], z: c[2],
        kind: state.agentKind, facing: state.facing });
    }
  }
  function applyStroke(hit) {
    if (!drag || !hit) return;
    const { tool } = effTool(), cell = targetCell(hit, tool); if (!cell) return;
    const key = `${tool}:${cell[0]},${cell[1]},${cell[2]}`; if (key === drag.strokeKey) return;
    drag.strokeKey = key; applyToolAt(hit);
  }
  function pickMaterialAt(hit) {
    const snap = ctx.snap(), info = ctx.info(); if (!hit || !snap || !info) return;
    const matId = materialAt(snap, hit.x, hit.y, hit.z), empty = info.palette && info.palette.empty;
    if (matId >= 0 && !(empty && empty[matId])) ctx.onPickMaterial(matId);
  }
  function cancelBox() { boxState = null; boxHeight = 1; refreshGhost(); }
  function commitBox() {
    const snap = ctx.snap(); if (!boxState || !snap) return;
    const bc = boxCoords(boxState), lim = [snap.shape[0] - 1, snap.shape[1] - 1, snap.shape[2] - 1];
    const keys = ["x0", "y0", "z0", "x1", "y1", "z1"], axes = [0, 1, 2, 0, 1, 2];
    keys.forEach((k, i) => { bc[k] = clamp(bc[k], 0, lim[axes[i]]); });
    const edit = Object.assign({ op: "box", include_shell: Boolean(state.showShell) }, bc);
    if (!boxState.erase) edit.material = state.materialId;
    ctx.postEdit(edit);
  }
  function boxPointerDown(hit) {
    if (boxState && boxState.phase === "height") { commitBox(); boxState = null; boxHeight = 1; return; }
    if (!hit) return;
    const erase = shiftDown;
    const anchor = erase ? [hit.x, hit.y, hit.z] : (hit.adjacent || [hit.x, hit.y, hit.z]);
    boxState = { phase: "footprint", a: anchor.slice(), b: anchor.slice(),
      normal: anchorNormal(hit), erase, lockY: 0 };
    boxHeight = 1;
  }
  function movePlane(delta) {
    const snap = ctx.snap(), size = snap ? snap.shape[state.planeAxis] : 1;
    state.planeIndex = clamp(state.planeIndex + delta, 0, size - 1);
    ctx.onPlaneChange(); refreshGhost();
  }
  function setPlaneAxis(axis) {
    state.planeAxis = axis; const snap = ctx.snap();
    if (snap) state.planeIndex = clamp(state.planeIndex, 0, snap.shape[axis] - 1);
    ctx.onPlaneChange(); refreshGhost();
  }
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  // Middle-drag pans: stop the browser's middle-click autoscroll and paste.
  canvas.addEventListener("mousedown", (ev) => { if (ev.button === 1) ev.preventDefault(); });
  canvas.addEventListener("auxclick", (ev) => { if (ev.button === 1) ev.preventDefault(); });
  canvas.addEventListener("pointerdown", (ev) => {
    try { canvas.setPointerCapture(ev.pointerId); } catch (e) { /* capture is best effort */ }
    pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (!boxState || boxState.phase !== "height") lastHit = hitAt(ev.clientX, ev.clientY);
    if (pointers.size === 2) {
      const pts = [...pointers.values()];
      pinch = { dist: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y),
        cx: (pts[0].x + pts[1].x) / 2, cy: (pts[0].y + pts[1].y) / 2 };
      drag = null; return;
    }
    if (pointers.size !== 1) return; let mode = "edit";
    if (ev.button === 2) mode = ev.shiftKey ? "pan" : "orbit";
    else if (ev.button === 1) mode = "pan";
    else if (ev.button === 0) mode = ev.altKey&&ev.shiftKey ? "pan" : ev.altKey ? "orbit" : spaceDown ? "pan" : "edit";
    drag = { mode, button: ev.button, alt: Boolean(ev.altKey), startX: ev.clientX, startY: ev.clientY,
      lastX: ev.clientX, lastY: ev.clientY, pendingX: 0, pendingY: 0, strokeKey: "" };
    if (mode === "edit") {
      const { tool } = effTool();
      if (tool === "box") boxPointerDown(lastHit);
      else if (tool !== "inspect" && tool !== "spawn") applyStroke(lastHit);
    }
    refreshGhost();
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (boxState && boxState.phase === "height") {
      const axis = boxState.normal[0] !== 0 ? 0 : boxState.normal[1] !== 0 ? 1 : 2;
      const snap = ctx.snap(), maxCells = snap ? snap.shape[axis] : 64;
      let h = 1 - Math.round((ev.clientY - boxState.lockY) / 10);
      if (h === 0) h = ev.clientY >= boxState.lockY ? -1 : 1;
      boxHeight = clamp(h, -maxCells, maxCells); refreshGhost(); return;
    }
    lastHit = hitAt(ev.clientX, ev.clientY);
    if (pointers.has(ev.pointerId)) pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (pinch && pointers.size === 2) {
      const pts = [...pointers.values()];
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      const cx = (pts[0].x + pts[1].x) / 2, cy = (pts[0].y + pts[1].y) / 2;
      if (pinch.dist > 0 && dist > 0) view.zoomBy(pinch.dist / dist);
      view.panBy(cx - pinch.cx, cy - pinch.cy);
      pinch = { dist, cx, cy }; refreshGhost(); return;
    }
    if (!drag) { refreshGhost(); return; }
    const dx = ev.clientX - drag.lastX, dy = ev.clientY - drag.lastY; drag.lastX = ev.clientX; drag.lastY = ev.clientY;
    const travel = Math.hypot(ev.clientX - drag.startX, ev.clientY - drag.startY);
    if (drag.mode === "orbit" || drag.mode === "pan") {
      if (spaceDown && drag.mode === "pan") spaceDragged = true;
      drag.pendingX += dx; drag.pendingY += dy;
      if (travel >= DRAG_PX) {
        if (drag.mode === "orbit") view.orbitBy(drag.pendingX, drag.pendingY);
        else view.panBy(drag.pendingX, drag.pendingY); drag.pendingX = 0; drag.pendingY = 0;
      }
    } else if (boxState && boxState.phase === "footprint") {
      const cell = targetCell(lastHit, boxState.erase ? "erase" : "attach");
      if (cell) boxState.b = cell.slice();
    } else applyStroke(lastHit);
    refreshGhost();
  });
  function endPointer(ev) {
    pointers.delete(ev.pointerId); if (pointers.size < 2) pinch = null;
    if (!drag) return;
    const travel = Math.hypot(ev.clientX - drag.startX, ev.clientY - drag.startY);
    const shortClick = travel < DRAG_PX, hit = lastHit;
    if (shortClick && (drag.mode === "orbit" || drag.mode === "pan")) {
      if (drag.button === 2 && hit) editAt("erase", [hit.x, hit.y, hit.z]);
      else if (drag.button === 1 || (drag.button === 0 && drag.alt)) pickMaterialAt(hit);
    } else if (drag.mode === "edit") {
      const { tool } = effTool();
      if (tool === "box" && boxState && boxState.phase === "footprint") {
        Object.assign(boxState, { phase: "height", lockY: ev.clientY }); boxHeight = 1;
      }
      else if (shortClick && tool === "inspect" && hit) { ctx.onSelect(hit.x, hit.y, hit.z); ctx.onInspect(hit); }
      else if (shortClick && tool === "spawn") applyToolAt(hit);
    }
    drag = null; refreshGhost();
  }
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", (ev) => { pointers.delete(ev.pointerId); pinch = null; drag = null; });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault(); if (ev.shiftKey) movePlane(ev.deltaY < 0 ? 1 : -1); // Shift+wheel: work plane
    else view.zoomBy(Math.exp(ev.deltaY * 0.001));
  }, { passive: false });
  function panStepKey(k) {
    const axes = view.cameraAxes(); if (!axes) return;
    const r = axes.right, f = axes.fwdH;
    if (k === "w" || k === "s") { const s = k === "w" ? 1 : -1; view.moveTarget(f[0] * s, 0, f[2] * s); }
    else if (k === "d" || k === "a") { const s = k === "d" ? 1 : -1; view.moveTarget(r[0] * s, r[1] * s, r[2] * s); }
    else if (k === "e" || k === "q") view.moveTarget(0, k === "e" ? 1 : -1, 0);
  }
  window.addEventListener("keydown", (ev) => {
    const tag = ev.target && ev.target.tagName; if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (ev.key === " ") ev.preventDefault(); // Space always pauses, even when a tool button has focus
    shiftDown = Boolean(ev.shiftKey); if (ev.key === "Shift") { refreshGhost(); return; }
    if (ev.ctrlKey || ev.metaKey) {
      const ck = ev.key.toLowerCase();
      if (ck === "z") { ev.preventDefault(); ctx.postControl({ action: ev.shiftKey ? "redo" : "undo" }); }
      else if (ck === "y") { ev.preventDefault(); ctx.postControl({ action: "redo" }); }
      return;
    }
    if (ev.key === "Escape") { cancelBox(); return; }
    if (ev.key === "PageUp") { ev.preventDefault(); movePlane(1); return; }
    if (ev.key === "PageDown") { ev.preventDefault(); movePlane(-1); return; }
    if (ev.key === " ") { ev.preventDefault(); if (!ev.repeat) {spaceDown = true; spaceDragged = false;} return; }
    const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
    if (TOOL_KEYS[k]) { state.tool = TOOL_KEYS[k]; ctx.onToolChange(state.tool); refreshGhost(); return; }
    if (k === "x" || k === "y" || k === "z") { setPlaneAxis(k === "x" ? 0 : k === "y" ? 1 : 2); return; }
    if (k === "p") {
      if (ev.shiftKey) { state.workPlaneOn = !state.workPlaneOn; ctx.onPlaneChange(); refreshGhost(); }
      else ctx.togglePause();
      return;
    }
    if (k === "v") { state.brushShape = state.brushShape === "sphere" ? "cube" : "sphere";
      ctx.onBrushChange(); refreshGhost(); return; }
    if (k === "[" || k === "-" || k === "]" || k === "+" || k === "=") {
      const d = k === "]" || k === "+" || k === "=" ? 1 : -1;
      state.brushRadius = clamp(state.brushRadius + d, 0, 8); ctx.onBrushChange(); refreshGhost(); return;
    }
    if (k === "." || ev.key === "ArrowRight") {
      ev.preventDefault(); ctx.postControl({ action: "tick", n: ev.shiftKey ? 4 : 1 }); return;
    }
    if (k === "/") { ev.preventDefault(); ctx.focusSearch(); return; }
    if (k === "f") {
      if (ev.shiftKey) view.resetCamera();
      else {
        const sel = ctx.selected();
        const c = lastHit ? [lastHit.x, lastHit.y, lastHit.z] : sel ? [sel.x, sel.y, sel.z] : null;
        if (c) view.focusAt(c[0], c[1], c[2]);
      }
      return;
    }
    if (k === "w" || k === "a" || k === "s" || k === "d" || k === "q" || k === "e") panStepKey(k);
  });
  window.addEventListener("keyup", (ev) => {
    const wasShift = shiftDown; shiftDown = Boolean(ev.shiftKey);
    if (ev.key === "Shift" && wasShift) refreshGhost();
    if (ev.key === " ") { ev.preventDefault(); if (spaceDown && !spaceDragged) ctx.togglePause(); spaceDown = false; }
  });
  window.addEventListener("blur", () => { spaceDown = false; shiftDown = false; drag = null; pinch = null; });
  refreshGhost(); return { refreshGhost, cancelBox, movePlane, setPlaneAxis };
}
