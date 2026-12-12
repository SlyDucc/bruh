// Terrain pointer tools for the world editor: tool switching and visibility, the shared
// edit queue, the brush/patch/predator sections, and pointer/key handling on the overlay.
import {
  describeEdit2, isModifiedRules,
  modifiedRulesLabel, nearestPatchIndex, patchAddEdit, patchCenters, patchDeleteEdit, patchMoveEdit,
  poisonEdit, predatorAddEdit, predatorDeleteEdit, predatorMoveEdit, predatorPositions,
  validateEdit2, waterEdit, landEdit,
} from "./edits2.js";
import { cellFromEvent, drawPreview } from "./tools2_preview.js";
import { buildRulesPanel } from "./tools2_dialogs.js";
import { BRUSH_SIZES, TOOL_DEFS, slice2ToolsFor } from "./tools2.js";

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function brushCells(cx, cy, size, mapW, mapH) {
  const r = Math.floor(size / 2);
  const cells = [];
  for (let x = cx - r; x <= cx + r; x++) {
    for (let y = cy - r; y <= cy + r; y++) {
      if (mapW > 0 && (x < 0 || y < 0 || x >= mapW || y >= mapH)) continue;
      cells.push([x, y]);
    }
  }
  return cells;
}

export function toolsSection(s, title) {
  const box = el("div", "editor-section editor2-section");
  box.appendChild(el("div", "group-title", title));
  (s.combined ? s.host.combinedPanel : s.panel).appendChild(box);
  return box;
}

export function setStatus(s, msg) {
  const { combined, host, statusEl } = s;
  if (s.combined && host.setCombinedStatus) host.setCombinedStatus(msg);
  else statusEl.textContent = msg;
}

export function setHint(s, msg) {
  const { combined, host, hint } = s;
  const text = msg || (TOOL_DEFS.find((t) => t.id === s.tool) || {}).hint || "";
  if (s.combined && host.setCombinedHint) host.setCombinedHint(text);
  else hint.textContent = text;
}

export function refreshBrushButtons(s) {
  const { brushButtons } = s;
  brushButtons.forEach((btn, i) => btn.classList.toggle("sel", i === s.brushIndex));
}

export function refreshVisibility(s) {
  const { toolButtons, patchSection, predatorSection, modifiedLabel, queue, host } = s;
  const shown = new Set(slice2ToolsFor(s.replay()));
  for (const [id, btn] of toolButtons) btn.hidden = !shown.has(id);
  patchSection.hidden = !shown.has("patch");
  predatorSection.hidden = !shown.has("predator");
  if (!shown.has(s.tool)) s.tool = shown.has("water") ? "water" : [...shown][0];
  for (const [id, btn] of toolButtons) btn.classList.toggle("sel", id === s.tool);
  // The rules panel lists only keys present in meta.rules; rebuild when the replay changes.
  const r = s.replay();
  if (r !== s.rulesReplay) {
    s.rulesReplay = r;
    buildRulesPanel(s);
  }
  // Modified-rules label from the branch record when the host provides one.
  const record = host.getBranchRecord ? host.getBranchRecord() : null;
  const queuedRules = queue.edits.some((e) => e && (e.kind === "water"
    || (e.kind === "rules" && e.changes && Object.keys(e.changes).length > 0)));
  const modified = queuedRules || isModifiedRules(record) || isModifiedRules(r);
  modifiedLabel.hidden = !modified;
  modifiedLabel.textContent = modifiedRulesLabel(modified ? { modified_rules: true } : null);
}

export function setTool(s, next) {
  const { toolButtons, overlay, rulesSection } = s;
  if (toolButtons.get(next) && toolButtons.get(next).hidden) {
    setStatus(s, "That tool is not available in this arena.");
    return;
  }
  s.tool = next;
  s.pendingPatch = null;
  s.pendingPredator = null;
  s.stroke = null;
  for (const [id, btn] of toolButtons) btn.classList.toggle("sel", id === s.tool);
  overlay.style.cursor = s.tool === "rules" ? "default" : "crosshair";
  overlay.style.pointerEvents = s.tool === "rules" ? "none" : "auto";
  if (s.tool === "rules") {
    rulesSection.classList.add("editor-flash");
    setTimeout(() => rulesSection.classList.remove("editor-flash"), 1200);
  }
  setHint(s);
  drawPreview(s);
}

export function queueEdit(s, edit) {
  const { queue, host } = s;
  const r = s.replay();
  const problem = validateEdit2(edit, r ? r.mapW : 0, r ? r.mapH : 0);
  if (problem) { setStatus(s, `Not queued: ${problem}.`); return false; }
  if (host.pause) host.pause();
  queue.add(edit);
  s.pendingPatch = null;
  s.pendingPredator = null;
  setStatus(s, `Queued: ${describeEdit2(edit)}.`);
  refresh(s);
  drawPreview(s);
  return true;
}

export function undo(s) {
  const { queue } = s;
  if (!queue.undo()) return;
  s.pendingPatch = null;
  s.pendingPredator = null;
  setStatus(s, "Undid the last unapplied edit.");
  refresh(s);
  drawPreview(s);
}

export function redo(s) {
  const { queue } = s;
  if (!queue.redo()) return;
  setStatus(s, "Redid an edit.");
  refresh(s);
  drawPreview(s);
}

export function refresh(s) {
  const { editList, queue, undoBtn, redoBtn, applyBtn, branchInfo, host } = s;
  refreshVisibility(s);
  editList.replaceChildren();
  queue.edits.forEach((edit, i) => {
    const row = el("li", "editor-editrow editor2-editrow");
    row.appendChild(el("span", "editor-edittext editor2-edittext", describeEdit2(edit)));
    const del = el("button", "small danger", "Delete");
    del.type = "button";
    del.title = "Delete this unapplied edit";
    del.onclick = () => { queue.removeAt(i); setStatus(s, "Deleted a queued edit."); refresh(s); drawPreview(s); };
    row.appendChild(del);
    editList.appendChild(row);
  });
  if (!queue.length) editList.appendChild(el("li", "muted", "No edits queued."));
  undoBtn.disabled = !queue.canUndo;
  redoBtn.disabled = !queue.canRedo;
  applyBtn.disabled = s.applying || !queue.length;
  applyBtn.textContent = s.applying ? "Applying..." : (queue.length ? `Apply edits (${queue.length})` : "Apply edits");
  const id = (host.getBranchId && host.getBranchId()) || "";
  branchInfo.textContent = id ? `Editing branch ${id}.` : "Edits will branch from the current replay when applied.";
  if (host.onQueueChange) host.onQueueChange();
}

export function buildBrushSection(s) {
  const brushSection = toolsSection(s, "Brush");
  const brushRow = el("div", "row");
  brushRow.appendChild(el("span", "muted", "size"));
  s.brushButtons = BRUSH_SIZES.map((size) => {
    const btn = el("button", "small editor-brush editor2-brush", String(size));
    btn.type = "button";
    btn.title = `Brush size ${size}`;
    btn.onclick = () => { s.brushIndex = BRUSH_SIZES.indexOf(size); refreshBrushButtons(s); drawPreview(s); };
    brushRow.appendChild(btn);
    return btn;
  });
  const poisonLabel = el("label", "muted", "poison per cell");
  s.poisonAmount = document.createElement("input");
  s.poisonAmount.type = "number";
  s.poisonAmount.value = "1";
  s.poisonAmount.step = "any";
  s.poisonAmount.className = "editor-num editor2-num";
  s.poisonAmount.title = "Poison added per cell by the poison brush";
  brushRow.append(poisonLabel, s.poisonAmount);
  brushSection.appendChild(brushRow);
}

export function buildPatchSection(s) {
  s.patchSection = toolsSection(s, "Patch tool");
  s.patchSection.dataset.toolSection = "patch";
  s.patchMode = document.createElement("select");
  s.patchMode.className = "editor2-select";
  s.patchMode.title = "Patch tool mode: add a centre, move one, or delete one";
  for (const mode of ["add", "move", "delete"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode;
    s.patchMode.appendChild(opt);
  }
  s.patchSection.appendChild(s.patchMode);
}

export function buildPredatorSection(s) {
  s.predatorSection = toolsSection(s, "Predator tool");
  s.predatorSection.dataset.toolSection = "predator";
  s.predatorMode = document.createElement("select");
  s.predatorMode.className = "editor2-select";
  s.predatorMode.title = "Predator tool mode: add, move, or delete a predator";
  for (const mode of ["add", "move", "delete"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode;
    s.predatorMode.appendChild(opt);
  }
  s.predatorSection.appendChild(s.predatorMode);
}

export function nearestPredator(s, cell) {
  const positions = predatorPositions(s.replay(), s.stepNow());
  let best = -1;
  let bestD = Infinity;
  positions.forEach((p, i) => {
    const d = Math.hypot(p[0] - (cell[0] + 0.5), p[1] - (cell[1] + 0.5));
    if (d < bestD) { bestD = d; best = i; }
  });
  return bestD <= 2.5 ? best : -1;
}

export function commitStroke(s) {
  const { poisonAmount } = s;
  if (!s.stroke) return;
  const cells = [...s.stroke.cells].map((s) => s.split(",").map(Number));
  const kind = s.stroke.kind;
  s.stroke = null;
  if (!cells.length) return;
  if (kind === "poison") {
    const amount = Number(poisonAmount.value);
    if (!Number.isFinite(amount)) { setStatus(s, "Not queued: the poison amount must be a number."); return; }
    queueEdit(s, poisonEdit(s.stepNow(), cells, amount));
  } else if (kind === "water") {
    queueEdit(s, waterEdit(s.stepNow(), cells));
  } else {
    queueEdit(s, landEdit(s.stepNow(), cells));
  }
}

export function onPointerDown(s, ev) {
  const { overlay, host, patchMode, predatorMode } = s;
  if (ev.button !== 0 || s.destroyed) return;
  const cell = cellFromEvent(s, ev);
  if (!cell) return;
  ev.preventDefault();
  try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* best-effort */ }
  const r = s.replay();
  if (["poison", "water", "land"].includes(s.tool)) {
    if (host.pause) host.pause();
    s.stroke = { kind: s.tool, step: s.stepNow(), cells: new Set() };
    for (const [x, y] of brushCells(cell[0], cell[1], s.brushSize(), r.mapW, r.mapH)) s.stroke.cells.add(`${x},${y}`);
    drawPreview(s);
  } else if (s.tool === "patch") {
    const mode = patchMode.value;
    if (mode === "add") {
      queueEdit(s, patchAddEdit(s.stepNow(), cell));
    } else if (mode === "delete") {
      const centres = patchCenters(r, s.stepNow());
      const index = nearestPatchIndex(cell, centres);
      if (index < 0) { setStatus(s, "No food patch centre near that cell."); return; }
      queueEdit(s, patchDeleteEdit(s.stepNow(), index, centres[index]));
    } else if (s.pendingPatch === null) {
      const centres = patchCenters(r, s.stepNow());
      const index = nearestPatchIndex(cell, centres);
      if (index < 0) {
        setStatus(s, "No food patch centre near that cell. Click a centre first, then its new cell.");
        return;
      }
      s.pendingPatch = { index, centre: centres[index] };
      setHint(s, `Patch ${index} at [${centres[index][0]}, ${centres[index][1]}] picked. Click the new centre cell (Esc cancels).`);
      drawPreview(s);
    } else {
      queueEdit(s, patchMoveEdit(s.stepNow(), s.pendingPatch.index, cell, s.pendingPatch.centre));
    }
  } else if (s.tool === "predator") {
    const mode = predatorMode.value;
    if (mode === "add") {
      queueEdit(s, predatorAddEdit(s.stepNow(), cell));
    } else if (mode === "delete") {
      const p = nearestPredator(s, cell);
      if (p < 0) { setStatus(s, "No predator near that cell."); return; }
      queueEdit(s, predatorDeleteEdit(s.stepNow(), p));
    } else if (s.pendingPredator === null) {
      const p = nearestPredator(s, cell);
      if (p < 0) { setStatus(s, "No predator near that cell. Click a predator first, then its new cell."); return; }
      s.pendingPredator = p;
      setHint(s, `Predator ${p} picked. Click the destination cell (Esc cancels).`);
      drawPreview(s);
    } else {
      queueEdit(s, predatorMoveEdit(s.stepNow(), s.pendingPredator, cell));
    }
  }
}

export function onPointerMove(s, ev) {
  s.hoverCell = cellFromEvent(s, ev);
  const r = s.replay();
  if (s.stroke && r) {
    const hx = s.hoverCell ? s.hoverCell[0] : -9;
    const hy = s.hoverCell ? s.hoverCell[1] : -9;
    for (const [x, y] of brushCells(hx, hy, s.brushSize(), r.mapW, r.mapH)) {
      s.stroke.cells.add(`${x},${y}`);
    }
  }
  drawPreview(s);
}

export function onPointerUp(s) { commitStroke(s); drawPreview(s); }

export function onKey(s, ev) {
  if (ev.key === "Escape") {
    s.pendingPatch = null;
    s.pendingPredator = null;
    s.stroke = null;
    setHint(s);
    drawPreview(s);
  }
}

export function onPointerLeave(s) {
  s.hoverCell = null;
  drawPreview(s);
}

export function wirePointer(s) {
  const { overlay } = s;
  s.handlePointerDown = (ev) => onPointerDown(s, ev);
  s.handlePointerMove = (ev) => onPointerMove(s, ev);
  s.handlePointerUp = () => onPointerUp(s);
  s.handleKey = (ev) => onKey(s, ev);
  overlay.addEventListener("pointerdown", s.handlePointerDown);
  overlay.addEventListener("pointermove", s.handlePointerMove);
  overlay.addEventListener("pointerup", s.handlePointerUp);
  overlay.addEventListener("pointerleave", () => onPointerLeave(s));
  document.addEventListener("keydown", s.handleKey);
}

export function destroyTools(s) {
  const { overlay, combined, canvasParent, canvasNext, canvas, root, box, wrap } = s;
  s.destroyed = true;
  overlay.removeEventListener("pointerdown", s.handlePointerDown);
  overlay.removeEventListener("pointermove", s.handlePointerMove);
  overlay.removeEventListener("pointerup", s.handlePointerUp);
  document.removeEventListener("keydown", s.handleKey);
  if (combined) {
    overlay.remove();
    return;
  }
  // Restore the host canvas to its original parent: it was moved into `box`, so
  // removing the box alone would take the host map view with it.
  if (canvasParent) {
    if (canvasNext && canvasNext.parentNode === canvasParent) {
      canvasParent.insertBefore(canvas, canvasNext);
    } else {
      canvasParent.appendChild(canvas);
    }
  }
  root.remove();
  box.remove();
  if (wrap) wrap.remove();
}
