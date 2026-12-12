// Editor state for the slice-1 world editor: the shared tool state, the edit queue
// helpers, and the tool-switch/queue logic the panel, overlay, and apply modules use.
import { api as defaultApi } from "../../api.js";
import { toast as defaultToast } from "../../dom.js";
import {
  BRUSH_SIZES, EditQueue, describeEdit, validateEdit,
} from "./edits.js";
import { describeEdit2 } from "./edits2.js";
import { refresh } from "./editor_panel.js";
import { drawPreview } from "./editor_overlay.js";

export const TOOLS = [
  { id: "select", label: "Select", short: "Select", hint: "Click an agent to select it. No edit is queued." },
  {
    id: "food", label: "Food brush", short: "Food",
    hint: "Drag on the map to paint one food stroke. Pauses first; the stroke queues at this step.",
  },
  { id: "erase", label: "Eraser", short: "Eraser", hint: "Drag on the map to erase food and poison in one stroke." },
  { id: "agent_move", label: "Agent move", short: "Move", hint: "Click an agent, then click the cell to move it to." },
  { id: "agent_delete", label: "Agent delete", short: "Delete", hint: "Click an agent to queue its deletion." },
  {
    id: "agent_energy", label: "Agent energy", short: "Energy",
    hint: "Click an agent to set its energy from the panel (0 deletes it).",
  },
  {
    id: "agent_add", label: "Agent add", short: "Add agent",
    hint: "Click a land cell to add an agent with the genome rank from the panel.",
  },
  {
    id: "ablation_messages", label: "Ablation: messages", short: "Ablate msg",
    hint: "Shows the ablation panel: queue a messages off, zero, or shuffle switch.",
  },
  {
    id: "ablation_systems", label: "Ablation: hormones and plasticity", short: "Ablate sys",
    hint: "Shows the ablation panel: queue hormones or plasticity off.",
  },
];

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function hexRgb(color) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(color || "").trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgba(color, alpha) {
  const rgb = hexRgb(color);
  if (!rgb) return color;
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${Math.max(0, Math.min(1, alpha))})`;
}

export function createEditorState(host) {
  const s = {
    host,
    canvas: host.canvas,
    apiFn: host.api || defaultApi,
    queue: host.sharedQueue || new EditQueue(),
    tool: "select",
    brushIndex: 0,
    pendingAgent: null,
    stroke: null,
    hoverCell: null,
    currentBranchId: (host.getBranchId && host.getBranchId()) || "",
    parentReplay: null,
    seenReplay: null,
    applying: false,
    destroyed: false,
    lastStep: host.getStep ? host.getStep() : 0,
    toolButtons: new Map(),
    brushButtons: [],
  };
  s.announce = (msg, err) => {
    if (host.announce) host.announce(msg, err);
    else defaultToast(msg, err);
  };
  s.replay = () => (host.getReplay ? host.getReplay() : null);
  s.stepNow = () => (host.getStep ? host.getStep() : 0);
  s.brushSize = () => BRUSH_SIZES[s.brushIndex];
  return s;
}

export function setStatus(s, msg) {
  const { statusEl } = s;
  statusEl.textContent = msg;
}

export function setHint(s, msg) {
  const { hint } = s;
  hint.textContent = msg || (TOOLS.find((t) => t.id === s.tool) || {}).hint || "";
}

export function refreshBrushButtons(s) {
  const { brushButtons } = s;
  brushButtons.forEach((btn, i) => btn.classList.toggle("sel", i === s.brushIndex));
}

export function setTool(s, next) {
  const { toolButtons, brushSection, brushButtons, foodSection, agentSection, energyRow, rankRow, ablationSection, overlay, messagesSel, hormonesInput } = s;
  s.tool = next;
  s.pendingAgent = null;
  s.stroke = null;
  for (const [id, btn] of toolButtons) {
    btn.classList.toggle("sel", id === s.tool);
    btn.setAttribute("aria-pressed", String(id === s.tool));
  }
  brushSection.hidden = !(s.tool === "food" || s.tool === "erase");
  foodSection.hidden = s.tool !== "food";
  agentSection.hidden = !(s.tool === "agent_energy" || s.tool === "agent_add");
  energyRow.hidden = s.tool !== "agent_energy";
  rankRow.hidden = s.tool !== "agent_add";
  ablationSection.hidden = !s.tool.startsWith("ablation");
  const passThrough = s.tool === "select" || s.tool.startsWith("ablation");
  overlay.style.pointerEvents = passThrough ? "none" : "auto";
  overlay.style.cursor = s.tool === "food" || s.tool === "erase" ? "crosshair" : "pointer";
  if (s.tool.startsWith("ablation")) {
    ablationSection.classList.add("editor-flash");
    setTimeout(() => ablationSection.classList.remove("editor-flash"), 1200);
    if (s.tool === "ablation_messages") messagesSel.focus();
    else hormonesInput.focus();
  }
  setHint(s);
  drawPreview(s);
}

export function pauseForEdit(s) {
  const { host } = s;
  if (host.pause) host.pause();
}

export function queueEdit(s, edit) {
  const { queue } = s;
  const r = s.replay();
  const problem = validateEdit(edit, r ? r.mapW : 0, r ? r.mapH : 0);
  if (problem) {
    setStatus(s, `Not queued: ${problem}.`);
    return false;
  }
  pauseForEdit(s);
  queue.add(edit);
  s.pendingAgent = null;
  setStatus(s, `Queued: ${describeEdit(edit)}.`);
  refresh(s);
  drawPreview(s);
  return true;
}

export function undo(s) {
  const { queue } = s;
  if (!queue.undo()) return;
  s.pendingAgent = null;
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

export function hasNestedArrays(arrays) {
  if (!arrays || typeof arrays !== "object") return false;
  for (const key of ["positions", "energy", "alive", "food", "food_per_cell", "food_eaten"]) {
    const v = arrays[key];
    if (Array.isArray(v) && v.length && Array.isArray(v[0])) return true;
  }
  return false;
}

export function replayStats(r, step) {
  if (!r || !r.arrays) return null;
  const s = Math.max(0, Math.min(step, Math.max(0, (r.steps || 1) - 1)));
  const aliveRow = r.arrays.alive && r.arrays.alive[s];
  const alive = Array.isArray(aliveRow) && aliveRow.length
    ? aliveRow.filter(Boolean).length
    : (r.agents || 0);
  let food = 0;
  const eaten = r.arrays.foodEaten;
  if (Array.isArray(r.arrays.foodTotal) && Array.isArray(r.arrays.foodTotal[s])) {
    food = r.arrays.foodTotal[s].reduce((sum, v) => sum + (Number(v) || 0), 0);
  } else if (Array.isArray(eaten) && eaten.length) {
    // No cumulative totals: a decreasing column means per-step amounts (sum them),
    // otherwise the row at this step is already the cumulative total.
    let perStep = false;
    for (let t = 1; t <= s && !perStep; t++) {
      const row = eaten[t] || [];
      const prev = eaten[t - 1] || [];
      for (let a = 0; a < row.length; a++) {
        if ((Number(row[a]) || 0) < (Number(prev[a]) || 0) - 1e-9) perStep = true;
      }
    }
    if (perStep) {
      for (let t = 0; t <= s; t++) food += (eaten[t] || []).reduce((sum, v) => sum + (Number(v) || 0), 0);
    } else {
      food = (eaten[s] || []).reduce((sum, v) => sum + (Number(v) || 0), 0);
    }
  }
  const fmt = (v) => String(Math.round(v * 100) / 100);
  return { food: fmt(food), alive: String(alive) };
}

