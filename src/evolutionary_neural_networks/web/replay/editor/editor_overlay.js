// Editor overlay for the slice-1 world editor: the brush/agent preview canvas, pointer
// and keyboard handling on that overlay, and the step poll that refreshes the compare view.
import { cssVar } from "../../dom.js";
import { BRUSH_SIZES, agentAddEdit, agentDeleteEdit, agentEnergyEdit, agentMoveEdit, brushCells, eraseEdit, foodEdit } from "./edits.js";
import { rgba, TOOLS, setStatus, setHint, refreshBrushButtons, setTool, pauseForEdit, queueEdit, undo, redo } from "./editor_state.js";
import { refresh, refreshCompare, showBranch } from "./editor_panel.js";

export function cellFromEvent(s, ev) {
  const { overlay } = s;
  const r = s.replay();
  if (!r || !r.mapW) return null;
  const rect = overlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = Math.floor(((ev.clientX - rect.left) / rect.width) * r.mapW);
  const y = Math.floor(((ev.clientY - rect.top) / rect.height) * r.mapH);
  if (x < 0 || y < 0 || x >= r.mapW || y >= r.mapH) return null;
  return [x, y];
}

export function agentAt(s, cell, ev) {
  const { overlay } = s;
  const r = s.replay();
  if (!r || !cell) return -1;
  const step = s.stepNow();
  const pos = (r.arrays && r.arrays.positions && r.arrays.positions[step]) || [];
  const aliveRow = (r.arrays && r.arrays.alive && r.arrays.alive[step]) || [];
  const rect = overlay.getBoundingClientRect();
  const pick = Math.max(1.5, rect.width ? (14 / rect.width) * r.mapW : 1.5);
  let best = -1;
  let bestD = Infinity;
  for (let a = 0; a < r.agents; a++) {
    if (!pos[a] || aliveRow[a] === false) continue;
    const d = Math.hypot(pos[a][0] - (cell[0] + 0.5), pos[a][1] - (cell[1] + 0.5));
    if (d < bestD) {
      bestD = d;
      best = a;
    }
  }
  return bestD <= pick ? best : -1;
}

export function syncOverlaySize(s) {
  const { overlay, canvas } = s;
  if (overlay.width !== canvas.width) overlay.width = canvas.width;
  if (overlay.height !== canvas.height) overlay.height = canvas.height;
}

function fillCells(ctx, cells, color, alpha, kx, ky) {
  ctx.fillStyle = rgba(color, alpha);
  for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
}

function strokeCells(ctx, cells, color, kx, ky, width) {
  ctx.strokeStyle = rgba(color, 0.9);
  ctx.lineWidth = width;
  for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
}

function pendingCells(ctx, cells, color, kx, ky, px) {
  // Pending edits (queued, in-stroke, and hover preview): a 15% fill in the edit-kind
  // token with a 1px dashed --text outline, never a series or status color.
  fillCells(ctx, cells, color, 0.15, kx, ky);
  ctx.save();
  ctx.strokeStyle = cssVar("--text");
  ctx.lineWidth = Math.max(1, px);
  ctx.setLineDash([4 * px, 3 * px]);
  for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
  ctx.restore();
}

export function drawPreview(s) {
  const { overlay, canvas, queue } = s;
  if (s.destroyed) return;
  syncOverlaySize(s);
  const ctx = overlay.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const r = s.replay();
  if (!r || !r.mapW || !overlay.width) return;
  const kx = overlay.width / r.mapW;
  const ky = overlay.height / r.mapH;
  const step = s.stepNow();
  const px = canvas.clientWidth ? overlay.width / Math.max(1, canvas.clientWidth) : 1;
  // Queued brush edits at the step on screen stay highlighted until applied.
  for (const edit of queue.edits) {
    if (edit.step !== step || !edit.cells) continue;
    if (edit.kind === "food") pendingCells(ctx, edit.cells, cssVar("--edit-food"), kx, ky, px);
    else if (edit.kind === "erase") pendingCells(ctx, edit.cells, cssVar("--edit-erase"), kx, ky, px);
  }
  if (s.tool === "food" || s.tool === "erase") {
    const cells = s.stroke
      ? [...s.stroke.cells].map((s) => s.split(",").map(Number))
      : s.hoverCell ? brushCells(s.hoverCell[0], s.hoverCell[1], s.brushSize(), r.mapW, r.mapH) : [];
    pendingCells(ctx, cells, cssVar(s.tool === "food" ? "--edit-food" : "--edit-erase"), kx, ky, px);
  } else if (s.tool === "agent_add" && s.hoverCell) {
    strokeCells(ctx, [s.hoverCell], cssVar("--text"), kx, ky, Math.max(1, overlay.width / Math.max(1, r.mapW) / 12));
  }
  if (s.pendingAgent !== null && s.pendingAgent >= 0) {
    const pos = r.arrays && r.arrays.positions && r.arrays.positions[step] && r.arrays.positions[step][s.pendingAgent];
    ctx.strokeStyle = cssVar("--text");
    ctx.lineWidth = Math.max(1.5, kx / 6);
    if (pos) {
      ctx.beginPath();
      ctx.arc(pos[0] * kx, pos[1] * ky, Math.max(kx, ky) * 0.8, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (s.hoverCell) strokeCells(ctx, [s.hoverCell], cssVar("--text"), kx, ky, Math.max(1, overlay.width / Math.max(1, r.mapW) / 12));
  }
}

export function commitStroke(s) {
  const { amountInput } = s;
  if (!s.stroke) return;
  const cells = [...s.stroke.cells].map((s) => s.split(",").map(Number));
  const kind = s.stroke.kind;
  const step = s.stroke.step;
  s.stroke = null;
  if (!cells.length) return;
  if (kind === "food") {
    const amount = Number(amountInput.value);
    if (!Number.isFinite(amount)) {
      setStatus(s, "Not queued: the food amount must be a number.");
      return;
    }
    queueEdit(s, foodEdit(step, cells, amount));
  } else {
    queueEdit(s, eraseEdit(step, cells));
  }
}

export function onPointerDown(s, ev) {
  const { overlay, host, energyInput, rankInput, addEnergyInput } = s;
  if (ev.button !== 0 || s.destroyed) return;
  const cell = cellFromEvent(s, ev);
  if (!cell) return;
  ev.preventDefault();
  try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* pointer capture is best-effort */ }
  const r = s.replay();
  if (s.tool === "food" || s.tool === "erase") {
    pauseForEdit(s);
    s.stroke = { kind: s.tool, step: s.stepNow(), cells: new Set() };
    for (const [x, y] of brushCells(cell[0], cell[1], s.brushSize(), r.mapW, r.mapH)) s.stroke.cells.add(`${x},${y}`);
    drawPreview(s);
  } else if (s.tool === "agent_move") {
    if (s.pendingAgent === null) {
      const a = agentAt(s, cell, ev);
      if (a < 0) {
        setStatus(s, "No agent at that cell. Click an agent first, then its new cell.");
        return;
      }
      s.pendingAgent = a;
      if (host.setSelected) host.setSelected(a);
      setHint(s, `Agent ${a} picked. Click the destination cell (Esc cancels).`);
      drawPreview(s);
    } else {
      queueEdit(s, agentMoveEdit(s.stepNow(), s.pendingAgent, cell));
    }
  } else if (s.tool === "agent_delete" || s.tool === "agent_energy") {
    const a = agentAt(s, cell, ev);
    if (a < 0) {
      setStatus(s, "No agent at that cell.");
      return;
    }
    if (host.setSelected) host.setSelected(a);
    if (s.tool === "agent_delete") {
      queueEdit(s, agentDeleteEdit(s.stepNow(), a));
    } else {
      const energy = Number(energyInput.value);
      if (!Number.isFinite(energy) || energy < 0) {
        setStatus(s, "Not queued: energy must be a number, 0 or more.");
        return;
      }
      queueEdit(s, agentEnergyEdit(s.stepNow(), a, energy));
    }
  } else if (s.tool === "agent_add") {
    const rank = Number(rankInput.value);
    if (!Number.isInteger(rank) || rank < 0) {
      setStatus(s, "Not queued: the genome rank must be a whole number, 0 or more.");
      return;
    }
    queueEdit(s, agentAddEdit(s.stepNow(), cell, rank, addEnergyInput.value));
  }
}

export function onPointerMove(s, ev) {
  s.hoverCell = cellFromEvent(s, ev);
  if (s.stroke && (ev.buttons & 1)) {
    const r = s.replay();
    if (s.hoverCell && r) {
      const cells = brushCells(s.hoverCell[0], s.hoverCell[1], s.brushSize(), r.mapW, r.mapH);
      for (const [x, y] of cells) s.stroke.cells.add(`${x},${y}`);
    }
  }
  drawPreview(s);
}

export function onPointerUp(s) {
  commitStroke(s);
  drawPreview(s);
}

export function onKeyDown(s, ev) {
  const { root, host } = s;
  if (s.destroyed || !document.contains(root)) return;
  const t = ev.target;
  const tag = t && t.tagName ? String(t.tagName).toLowerCase() : "";
  if (tag === "input" || tag === "select" || tag === "textarea" || (t && t.isContentEditable)) return;
  if ((ev.ctrlKey || ev.metaKey) && !ev.altKey) {
    const key = String(ev.key || "").toLowerCase();
    if (key === "z" && ev.shiftKey) {
      ev.preventDefault();
      redo(s);
      return;
    }
    if (key === "z") {
      ev.preventDefault();
      undo(s);
      return;
    }
    if (key === "y") {
      ev.preventDefault();
      redo(s);
      return;
    }
  }
  if (ev.key === "Escape") {
    s.pendingAgent = null;
    s.stroke = null;
    setHint(s);
    drawPreview(s);
    return;
  }
  if (ev.code === "Space" && !host.handlesKeys) {
    ev.preventDefault();
    if (host.togglePlay) host.togglePlay();
    else if (host.isPlaying && host.isPlaying() && host.pause) host.pause();
    return;
  }
  if (ev.key === "[" || ev.key === "]") {
    s.brushIndex = Math.max(0, Math.min(BRUSH_SIZES.length - 1, s.brushIndex + (ev.key === "]" ? 1 : -1)));
    refreshBrushButtons(s);
    drawPreview(s);
    return;
  }
  if (/^[1-9]$/.test(ev.key)) {
    const t2 = TOOLS[Number(ev.key) - 1];
    if (t2) setTool(s, t2.id);
  }
}

export function onPointerLeave(s) {
  s.hoverCell = null;
  drawPreview(s);
}

export function onContextMenu(s, ev) {
  ev.preventDefault();
  s.pendingAgent = null;
  s.stroke = null;
  setHint(s);
  drawPreview(s);
}

export function wireOverlay(s) {
  const { overlay, canvas } = s;
  s.handlePointerDown = (ev) => onPointerDown(s, ev);
  s.handlePointerMove = (ev) => onPointerMove(s, ev);
  s.handlePointerUp = () => onPointerUp(s);
  s.handleKeyDown = (ev) => onKeyDown(s, ev);
  overlay.addEventListener("pointerdown", s.handlePointerDown);
  overlay.addEventListener("pointermove", s.handlePointerMove);
  overlay.addEventListener("pointerup", s.handlePointerUp);
  overlay.addEventListener("pointerleave", () => onPointerLeave(s));
  overlay.addEventListener("click", (ev) => ev.stopPropagation());
  overlay.addEventListener("contextmenu", (ev) => onContextMenu(s, ev));
  document.addEventListener("keydown", s.handleKeyDown);
  s.resizeObs = null;
  if (window.ResizeObserver) {
    s.resizeObs = new ResizeObserver(() => drawPreview(s));
    s.resizeObs.observe(canvas);
  }
}

export function pollEditor(s) {
  const { canvas, host } = s;
  if (!document.contains(canvas)) {
    clearInterval(s.poll);
    document.removeEventListener("keydown", s.handleKeyDown);
    if (s.resizeObs) s.resizeObs.disconnect();
    return;
  }
  const step = s.stepNow();
  const r = s.replay();
  const hasExt = typeof host.getBranchId === "function";
  const ext = hasExt ? host.getBranchId() : "";
  if (r && !ext) {
    s.parentReplay = r;
    s.seenReplay = r;
  }
  let branchChanged = false;
  if (hasExt && ext !== s.currentBranchId && !s.applying) {
    if (ext && s.parentReplay === r && s.seenReplay && s.seenReplay !== r) s.parentReplay = s.seenReplay;
    s.currentBranchId = ext;
    branchChanged = true;
    if (ext) showBranch(s, { id: ext });
    refresh(s);
  }
  if (step !== s.lastStep || branchChanged) {
    s.lastStep = step;
    refreshCompare(s);
    drawPreview(s);
  }
}

export function startPoll(s) {
  s.poll = setInterval(() => {
    if (s.destroyed) return;
    pollEditor(s);
  }, 250);
}

export function destroyEditor(s) {
  s.destroyed = true;
  clearInterval(s.poll);
  if (s.resizeObs) s.resizeObs.disconnect();
  document.removeEventListener("keydown", s.handleKeyDown);
  s.overlay.removeEventListener("pointerdown", s.handlePointerDown);
  s.overlay.removeEventListener("pointermove", s.handlePointerMove);
  s.overlay.removeEventListener("pointerup", s.handlePointerUp);
  if (s.wrap && s.wrap.parentNode) s.wrap.parentNode.replaceChild(s.canvas, s.wrap);
  else {
    if (s.box.parentNode) s.box.parentNode.replaceChild(s.canvas, s.box);
    s.root.remove();
  }
}
