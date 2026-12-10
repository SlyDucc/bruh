// The world editor toolbar for the arena replay (ADR 0008 section 6, slice 1): food and erase
// brushes, the agent tools (move, delete, set energy, add by genome rank), and the ablation
// panel, mounted to the left of the replay map. Edits queue at the current step while paused
// (pause-to-edit), with brush preview, undo/redo, and an edit list; Apply sends the queue to
// the branch API and switches the view to the branch result. There is no manual agent
// steering: the brains always choose agent actions; the editor only queues world edits.
//
// Host adapter (the replay view passes this in; see mount.js for the replay-view wiring):
//   canvas          the map canvas element (required)
//   container       optional element to put the toolbar in (default: wraps the canvas, toolbar left of it)
//   getReplay()     the normalized replay ({mapW, mapH, agents, arrays, meta}) or null
//   getStep()       current step number
//   isPlaying()     playback state; pause() is called before any edit queues
//   pause()         pause playback
//   togglePlay()    play/pause toggle (used for Space only when handlesKeys is false)
//   setSelected(a)  select an agent in the host view (optional)
//   getSelected()   selected agent (optional)
//   runName         run name for the API paths
//   replayName()    current replay file name (the branch parent)
//   getSeed()       default branch seed (optional)
//   getBranchId()   current branch id when the view already shows a branch (optional)
//   handlesKeys     true when the host already handles Space and arrow keys
//   sharedQueue     optional EditQueue shared with other tools mounted in the same editor
//                   (mount.js passes one queue for slice-1 and terrain edits alike)
//   onQueueChange() optional: called at the end of refresh() so a co-mounted toolset can
//                   redraw its preview and list from the shared queue
//   loadBranchData(id, state)  optional: fetch a branch recording payload {meta, arrays}
//   applyReplay(payload, id)   optional: switch the host view to that recording
//   api(path, body) optional fetch wrapper (default: ../../api.js)
//   announce(msg, err) optional toast (default: dom.js toast)
//
// All page text goes in with textContent; nothing here uses innerHTML. A successful apply
// also dispatches an "enn:branch-ready" CustomEvent (detail {id, state, payload}) on the
// canvas, so a host without applyReplay can still react.
import { api as defaultApi } from "../../api.js";
import { cssVar, toast as defaultToast } from "../../dom.js";
import {
  BRUSH_SIZES, EDIT_KINDS, EditQueue, ablationEdit, agentAddEdit, agentDeleteEdit, agentEnergyEdit,
  agentMoveEdit, brushCells, describeEdit, eraseEdit, foodEdit, validateEdit,
} from "./edits.js";
import { describeEdit2 } from "./edits2.js";

const TOOLS = [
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

function el(tag, className, text) {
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

function rgba(color, alpha) {
  const rgb = hexRgb(color);
  if (!rgb) return color;
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${Math.max(0, Math.min(1, alpha))})`;
}

export function createEditor(host) {
  if (!host || !host.canvas) throw new Error("createEditor needs a host with a map canvas");
  const canvas = host.canvas;
  const apiFn = host.api || defaultApi;
  const announce = (msg, err) => {
    if (host.announce) host.announce(msg, err);
    else defaultToast(msg, err);
  };
  const queue = host.sharedQueue || new EditQueue();
  let tool = "select";
  let brushIndex = 0;
  let pendingAgent = null;
  let stroke = null;
  let hoverCell = null;
  let currentBranchId = (host.getBranchId && host.getBranchId()) || "";
  let parentReplay = null;
  let seenReplay = null;
  let applying = false;
  let destroyed = false;
  let lastStep = host.getStep ? host.getStep() : 0;

  const replay = () => (host.getReplay ? host.getReplay() : null);
  const stepNow = () => (host.getStep ? host.getStep() : 0);
  const brushSize = () => BRUSH_SIZES[brushIndex];

  // --- DOM: toolbar column (tools, panel, edit list), then the canvas box with the preview overlay.
  const root = el("div", "editor");
  const toolsEl = el("div", "editor-tools");
  toolsEl.setAttribute("role", "toolbar");
  toolsEl.setAttribute("aria-label", "World editor tools");
  const toolButtons = new Map();
  TOOLS.forEach((t, i) => {
    const btn = el("button", "editor-tool", `${i + 1} ${t.short}`);
    btn.type = "button";
    btn.setAttribute("aria-pressed", "false");
    btn.title = `${t.label}: ${t.hint} (key ${i + 1})`;
    btn.dataset.tool = t.id;
    btn.onclick = () => setTool(t.id);
    toolButtons.set(t.id, btn);
    toolsEl.appendChild(btn);
  });
  root.appendChild(toolsEl);

  const panel = el("div", "editor-panel");
  const section = (title) => {
    const box = el("div", "editor-section");
    box.appendChild(el("div", "group-title", title));
    panel.appendChild(box);
    return box;
  };

  const brushSection = section("Brush");
  const brushRow = el("div", "row");
  brushRow.appendChild(el("span", "muted", "size"));
  const brushButtons = BRUSH_SIZES.map((size) => {
    const btn = el("button", "small editor-brush", String(size));
    btn.type = "button";
    btn.title = `Brush size ${size}`;
    btn.onclick = () => {
      brushIndex = BRUSH_SIZES.indexOf(size);
      refreshBrushButtons();
      drawPreview();
    };
    brushRow.appendChild(btn);
    return btn;
  });
  brushSection.appendChild(brushRow);
  const foodSection = section("Food brush");
  const amountRow = el("div", "row");
  const amountLabel = el("label", "muted", "amount per cell");
  const amountInput = document.createElement("input");
  amountInput.type = "number";
  amountInput.value = "5";
  amountInput.step = "any";
  amountInput.title = "Food added per cell (a negative amount removes food; a cell holds at most 64)";
  amountInput.className = "editor-num";
  amountRow.append(amountLabel, amountInput);
  foodSection.appendChild(amountRow);

  const agentSection = section("Agent tool");
  const energyRow = el("div", "row");
  const energyInput = document.createElement("input");
  energyInput.type = "number";
  energyInput.value = "50";
  energyInput.min = "0";
  energyInput.step = "any";
  energyInput.className = "editor-num";
  energyInput.title = "Energy for the set-energy tool (0 deletes the agent)";
  energyRow.append(el("span", "muted", "set energy to"), energyInput);
  const rankRow = el("div", "row");
  const rankInput = document.createElement("input");
  rankInput.type = "number";
  rankInput.value = "0";
  rankInput.min = "0";
  rankInput.step = "1";
  rankInput.className = "editor-num";
  rankInput.title = "Genome rank in this run for an added agent (0 = best)";
  const addEnergyInput = document.createElement("input");
  addEnergyInput.type = "number";
  addEnergyInput.min = "0";
  addEnergyInput.step = "any";
  addEnergyInput.className = "editor-num";
  addEnergyInput.placeholder = "default";
  addEnergyInput.title = "Starting energy for an added agent (empty = the arena default)";
  rankRow.append(el("span", "muted", "add genome rank"), rankInput, el("span", "muted", "energy"), addEnergyInput);
  agentSection.append(energyRow, rankRow);

  const ablationSection = section("Ablation");
  ablationSection.dataset.panel = "ablation";
  const messagesRow = el("div", "row");
  const messagesSel = document.createElement("select");
  for (const mode of ["off", "zero", "shuffle"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode === "off" ? "messages off (normal)" : `messages ${mode}`;
    messagesSel.appendChild(opt);
  }
  messagesSel.title = "Received messages from this step: zero them, shuffle them, or leave them";
  messagesRow.append(el("span", "muted", "received messages"), messagesSel);
  const hormonesLabel = el("label", "editor-check");
  const hormonesInput = document.createElement("input");
  hormonesInput.type = "checkbox";
  hormonesLabel.append(hormonesInput, document.createTextNode("hormones off"));
  const plasticityLabel = el("label", "editor-check");
  const plasticityInput = document.createElement("input");
  plasticityInput.type = "checkbox";
  plasticityLabel.append(plasticityInput, document.createTextNode("plasticity off"));
  const queueAblationBtn = el("button", "", "Queue ablation edit");
  queueAblationBtn.type = "button";
  queueAblationBtn.onclick = () => {
    queueEdit(ablationEdit(stepNow(), {
      messages: messagesSel.value,
      hormones: hormonesInput.checked,
      plasticity: plasticityInput.checked,
    }));
  };
  const ablationChecksRow = el("div", "row editor-ablation-checks");
  ablationChecksRow.append(hormonesLabel, plasticityLabel, queueAblationBtn);
  ablationSection.append(messagesRow, ablationChecksRow);

  const branchSection = section("Branch");
  const seedRow = el("div", "row");
  const seedInput = document.createElement("input");
  seedInput.type = "number";
  seedInput.min = "0";
  seedInput.step = "1";
  seedInput.className = "editor-num";
  seedInput.title = "Seed for a new branch: the same seed and edits replay the same branch";
  const hostSeed = host.getSeed ? host.getSeed() : ((replay() && replay().meta && replay().meta.seed) ?? 0);
  seedInput.value = String(Number.isInteger(hostSeed) ? hostSeed : 0);
  seedRow.append(el("span", "muted", "branch seed"), seedInput);
  const undoBtn = el("button", "", "Undo");
  undoBtn.type = "button";
  undoBtn.title = "Undo the last unapplied edit (Ctrl+Z)";
  undoBtn.onclick = () => undo();
  const redoBtn = el("button", "", "Redo");
  redoBtn.type = "button";
  redoBtn.title = "Redo an undone edit (Ctrl+Shift+Z)";
  redoBtn.onclick = () => redo();
  const applyBtn = el("button", "primary", "Apply edits");
  applyBtn.type = "button";
  applyBtn.title = "Send the queued edits: create a branch, or re-run the current branch with them";
  applyBtn.onclick = () => {
    applyEdits().catch((e) => announce(e.message, true));
  };
  const branchActionsRow = el("div", "row editor-branch-actions");
  branchActionsRow.append(undoBtn, redoBtn, applyBtn);
  branchSection.append(seedRow, branchActionsRow);

  const compareSection = section("Parent vs branch");
  compareSection.hidden = true;
  const compareEl = el("div", "editor-compare");
  const compareColumn = (title) => {
    const col = el("div", "editor-compare-col");
    col.appendChild(el("div", "group-title", title));
    const kv = el("div", "kv editor-compare-kv");
    const foodVal = el("div", "", "-");
    const aliveVal = el("div", "", "-");
    kv.append(el("div", "", "Food eaten"), foodVal, el("div", "", "Alive"), aliveVal);
    col.appendChild(kv);
    compareEl.appendChild(col);
    return { foodVal, aliveVal };
  };
  const parentStats = compareColumn("Parent");
  const branchStats = compareColumn("Branch");
  compareSection.appendChild(compareEl);

  const branchInfo = el("div", "muted editor-branch-info");
  const hint = el("div", "muted editor-hint");
  const statusEl = el("div", "editor-status");
  statusEl.setAttribute("role", "status");
  const listTitle = el("div", "group-title", "Queued edits");
  const editList = el("ol", "editor-editlist");
  root.append(panel, branchInfo, hint, statusEl, listTitle, editList);

  const box = el("div", "editor-mapbox");
  const overlay = document.createElement("canvas");
  overlay.className = "editor-preview";
  overlay.style.pointerEvents = "none";
  box.appendChild(overlay);
  let wrap = null;
  if (host.container) {
    host.container.appendChild(root);
    canvas.parentNode.insertBefore(box, canvas);
    box.appendChild(canvas);
    box.appendChild(overlay);
  } else {
    wrap = el("div", "editor-mapwrap");
    canvas.parentNode.insertBefore(wrap, canvas);
    wrap.append(root, box);
    box.appendChild(canvas);
    box.appendChild(overlay);
  }

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  function setHint(msg) {
    hint.textContent = msg || (TOOLS.find((t) => t.id === tool) || {}).hint || "";
  }

  function refreshBrushButtons() {
    brushButtons.forEach((btn, i) => btn.classList.toggle("sel", i === brushIndex));
  }

  function setTool(next) {
    tool = next;
    pendingAgent = null;
    stroke = null;
    for (const [id, btn] of toolButtons) {
      btn.classList.toggle("sel", id === tool);
      btn.setAttribute("aria-pressed", String(id === tool));
    }
    brushSection.hidden = !(tool === "food" || tool === "erase");
    foodSection.hidden = tool !== "food";
    agentSection.hidden = !(tool === "agent_energy" || tool === "agent_add");
    energyRow.hidden = tool !== "agent_energy";
    rankRow.hidden = tool !== "agent_add";
    ablationSection.hidden = !tool.startsWith("ablation");
    const passThrough = tool === "select" || tool.startsWith("ablation");
    overlay.style.pointerEvents = passThrough ? "none" : "auto";
    overlay.style.cursor = tool === "food" || tool === "erase" ? "crosshair" : "pointer";
    if (tool.startsWith("ablation")) {
      ablationSection.classList.add("editor-flash");
      setTimeout(() => ablationSection.classList.remove("editor-flash"), 1200);
      if (tool === "ablation_messages") messagesSel.focus();
      else hormonesInput.focus();
    }
    setHint();
    drawPreview();
  }

  function pauseForEdit() {
    if (host.pause) host.pause();
  }

  function queueEdit(edit) {
    const r = replay();
    const problem = validateEdit(edit, r ? r.mapW : 0, r ? r.mapH : 0);
    if (problem) {
      setStatus(`Not queued: ${problem}.`);
      return false;
    }
    pauseForEdit();
    queue.add(edit);
    pendingAgent = null;
    setStatus(`Queued: ${describeEdit(edit)}.`);
    refresh();
    drawPreview();
    return true;
  }

  function undo() {
    if (!queue.undo()) return;
    pendingAgent = null;
    setStatus("Undid the last unapplied edit.");
    refresh();
    drawPreview();
  }

  function redo() {
    if (!queue.redo()) return;
    setStatus("Redid an edit.");
    refresh();
    drawPreview();
  }

  function refresh() {
    editList.replaceChildren();
    queue.edits.forEach((edit, i) => {
      const row = el("li", "editor-editrow");
      const describe = EDIT_KINDS.includes(edit.kind) ? describeEdit : describeEdit2;
      row.appendChild(el("span", "editor-edittext", describe(edit)));
      const del = el("button", "small danger", "Delete");
      del.type = "button";
      del.title = "Delete this unapplied edit";
      del.onclick = () => {
        queue.removeAt(i);
        setStatus("Deleted a queued edit.");
        refresh();
        drawPreview();
      };
      row.appendChild(del);
      editList.appendChild(row);
    });
    if (!queue.length) {
      editList.appendChild(el("li", "muted", "No edits queued. Paint, click an agent, or queue an ablation."));
    }
    undoBtn.disabled = !queue.canUndo;
    redoBtn.disabled = !queue.canRedo;
    applyBtn.disabled = applying || !queue.length;
    applyBtn.textContent = applying ? "Applying..." : (queue.length ? `Apply edits (${queue.length})` : "Apply edits");
    refreshCompare();
    if (!currentBranchId) branchInfo.textContent = host.replayName && host.replayName()
      ? "Edits will branch from the current replay when applied."
      : "Load a replay to branch from it.";
    if (host.onQueueChange) host.onQueueChange();
  }

  function showBranch(state) {
    if (!state) return;
    const bits = [`branch ${state.id || currentBranchId}`];
    if (state.parent) bits.push(`from ${state.parent}`);
    if (state.start_step !== null && state.start_step !== undefined) bits.push(`starts step ${state.start_step}`);
    if (state.seed !== null && state.seed !== undefined) bits.push(`seed ${state.seed}`);
    if (Array.isArray(state.edits)) bits.push(`${state.edits.length} edits applied`);
    branchInfo.textContent = bits.join(" · ");
  }

  function replayStats(r, step) {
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

  function refreshCompare() {
    const branchReplay = replay();
    const show = Boolean(
      currentBranchId && parentReplay && branchReplay && parentReplay !== branchReplay,
    );
    compareSection.hidden = !show;
    if (!show) return;
    const step = stepNow();
    const parent = replayStats(parentReplay, step);
    const branch = replayStats(branchReplay, step);
    if (parent) {
      parentStats.foodVal.textContent = parent.food;
      parentStats.aliveVal.textContent = parent.alive;
    }
    if (branch) {
      branchStats.foodVal.textContent = branch.food;
      branchStats.aliveVal.textContent = branch.alive;
    }
  }

  function cellFromEvent(ev) {
    const r = replay();
    if (!r || !r.mapW) return null;
    const rect = overlay.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const x = Math.floor(((ev.clientX - rect.left) / rect.width) * r.mapW);
    const y = Math.floor(((ev.clientY - rect.top) / rect.height) * r.mapH);
    if (x < 0 || y < 0 || x >= r.mapW || y >= r.mapH) return null;
    return [x, y];
  }

  function agentAt(cell, ev) {
    const r = replay();
    if (!r || !cell) return -1;
    const step = stepNow();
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

  function syncOverlaySize() {
    if (overlay.width !== canvas.width) overlay.width = canvas.width;
    if (overlay.height !== canvas.height) overlay.height = canvas.height;
  }

  function drawPreview() {
    if (destroyed) return;
    syncOverlaySize();
    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const r = replay();
    if (!r || !r.mapW || !overlay.width) return;
    const kx = overlay.width / r.mapW;
    const ky = overlay.height / r.mapH;
    const step = stepNow();
    const fillCells = (cells, color, alpha) => {
      ctx.fillStyle = rgba(color, alpha);
      for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
    };
    const strokeCells = (cells, color) => {
      ctx.strokeStyle = rgba(color, 0.9);
      ctx.lineWidth = Math.max(1, overlay.width / Math.max(1, r.mapW) / 12);
      for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
    };
    // Pending edits (queued, in-stroke, and hover preview): a 15% fill in the edit-kind
    // token with a 1px dashed --text outline, never a series or status color.
    const px = canvas.clientWidth ? overlay.width / Math.max(1, canvas.clientWidth) : 1;
    const pendingCells = (cells, color) => {
      fillCells(cells, color, 0.15);
      ctx.save();
      ctx.strokeStyle = cssVar("--text");
      ctx.lineWidth = Math.max(1, px);
      ctx.setLineDash([4 * px, 3 * px]);
      for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
      ctx.restore();
    };
    // Queued brush edits at the step on screen stay highlighted until applied.
    for (const edit of queue.edits) {
      if (edit.step !== step || !edit.cells) continue;
      if (edit.kind === "food") pendingCells(edit.cells, cssVar("--edit-food"));
      else if (edit.kind === "erase") pendingCells(edit.cells, cssVar("--edit-erase"));
    }
    if (tool === "food" || tool === "erase") {
      const cells = stroke
        ? [...stroke.cells].map((s) => s.split(",").map(Number))
        : hoverCell ? brushCells(hoverCell[0], hoverCell[1], brushSize(), r.mapW, r.mapH) : [];
      pendingCells(cells, cssVar(tool === "food" ? "--edit-food" : "--edit-erase"));
    } else if (tool === "agent_add" && hoverCell) {
      strokeCells([hoverCell], cssVar("--text"));
    }
    if (pendingAgent !== null && pendingAgent >= 0) {
      const pos = r.arrays && r.arrays.positions && r.arrays.positions[step] && r.arrays.positions[step][pendingAgent];
      ctx.strokeStyle = cssVar("--text");
      ctx.lineWidth = Math.max(1.5, kx / 6);
      if (pos) {
        ctx.beginPath();
        ctx.arc(pos[0] * kx, pos[1] * ky, Math.max(kx, ky) * 0.8, 0, 2 * Math.PI);
        ctx.stroke();
      }
      if (hoverCell) strokeCells([hoverCell], cssVar("--text"));
    }
  }

  function commitStroke() {
    if (!stroke) return;
    const cells = [...stroke.cells].map((s) => s.split(",").map(Number));
    const kind = stroke.kind;
    const step = stroke.step;
    stroke = null;
    if (!cells.length) return;
    if (kind === "food") {
      const amount = Number(amountInput.value);
      if (!Number.isFinite(amount)) {
        setStatus("Not queued: the food amount must be a number.");
        return;
      }
      queueEdit(foodEdit(step, cells, amount));
    } else {
      queueEdit(eraseEdit(step, cells));
    }
  }

  function onPointerDown(ev) {
    if (ev.button !== 0 || destroyed) return;
    const cell = cellFromEvent(ev);
    if (!cell) return;
    ev.preventDefault();
    try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* pointer capture is best-effort */ }
    const r = replay();
    if (tool === "food" || tool === "erase") {
      pauseForEdit();
      stroke = { kind: tool, step: stepNow(), cells: new Set() };
      for (const [x, y] of brushCells(cell[0], cell[1], brushSize(), r.mapW, r.mapH)) stroke.cells.add(`${x},${y}`);
      drawPreview();
    } else if (tool === "agent_move") {
      if (pendingAgent === null) {
        const a = agentAt(cell, ev);
        if (a < 0) {
          setStatus("No agent at that cell. Click an agent first, then its new cell.");
          return;
        }
        pendingAgent = a;
        if (host.setSelected) host.setSelected(a);
        setHint(`Agent ${a} picked. Click the destination cell (Esc cancels).`);
        drawPreview();
      } else {
        queueEdit(agentMoveEdit(stepNow(), pendingAgent, cell));
      }
    } else if (tool === "agent_delete" || tool === "agent_energy") {
      const a = agentAt(cell, ev);
      if (a < 0) {
        setStatus("No agent at that cell.");
        return;
      }
      if (host.setSelected) host.setSelected(a);
      if (tool === "agent_delete") {
        queueEdit(agentDeleteEdit(stepNow(), a));
      } else {
        const energy = Number(energyInput.value);
        if (!Number.isFinite(energy) || energy < 0) {
          setStatus("Not queued: energy must be a number, 0 or more.");
          return;
        }
        queueEdit(agentEnergyEdit(stepNow(), a, energy));
      }
    } else if (tool === "agent_add") {
      const rank = Number(rankInput.value);
      if (!Number.isInteger(rank) || rank < 0) {
        setStatus("Not queued: the genome rank must be a whole number, 0 or more.");
        return;
      }
      queueEdit(agentAddEdit(stepNow(), cell, rank, addEnergyInput.value));
    }
  }

  function onPointerMove(ev) {
    hoverCell = cellFromEvent(ev);
    if (stroke && (ev.buttons & 1)) {
      const r = replay();
      if (hoverCell && r) {
        const cells = brushCells(hoverCell[0], hoverCell[1], brushSize(), r.mapW, r.mapH);
        for (const [x, y] of cells) stroke.cells.add(`${x},${y}`);
      }
    }
    drawPreview();
  }

  function onPointerUp() {
    commitStroke();
    drawPreview();
  }

  function onKeyDown(ev) {
    if (destroyed || !document.contains(root)) return;
    const t = ev.target;
    const tag = t && t.tagName ? String(t.tagName).toLowerCase() : "";
    if (tag === "input" || tag === "select" || tag === "textarea" || (t && t.isContentEditable)) return;
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey) {
      const key = String(ev.key || "").toLowerCase();
      if (key === "z" && ev.shiftKey) {
        ev.preventDefault();
        redo();
        return;
      }
      if (key === "z") {
        ev.preventDefault();
        undo();
        return;
      }
      if (key === "y") {
        ev.preventDefault();
        redo();
        return;
      }
    }
    if (ev.key === "Escape") {
      pendingAgent = null;
      stroke = null;
      setHint();
      drawPreview();
      return;
    }
    if (ev.code === "Space" && !host.handlesKeys) {
      ev.preventDefault();
      if (host.togglePlay) host.togglePlay();
      else if (host.isPlaying && host.isPlaying() && host.pause) host.pause();
      return;
    }
    if (ev.key === "[" || ev.key === "]") {
      brushIndex = Math.max(0, Math.min(BRUSH_SIZES.length - 1, brushIndex + (ev.key === "]" ? 1 : -1)));
      refreshBrushButtons();
      drawPreview();
      return;
    }
    if (/^[1-9]$/.test(ev.key)) {
      const t2 = TOOLS[Number(ev.key) - 1];
      if (t2) setTool(t2.id);
    }
  }

  // True when an arrays object holds nested data rows, not shape numbers ([steps, agents] lists).
  function hasNestedArrays(arrays) {
    if (!arrays || typeof arrays !== "object") return false;
    for (const key of ["positions", "energy", "alive", "food", "food_per_cell", "food_eaten"]) {
      const v = arrays[key];
      if (Array.isArray(v) && v.length && Array.isArray(v[0])) return true;
    }
    return false;
  }

  async function fetchBranchData(encRun, id) {
    try {
      const state = await apiFn(`/api/runs/${encRun}/branches/${encodeURIComponent(id)}/state`);
      if (state && hasNestedArrays(state.arrays || state.data)) return state;
    } catch (_) { /* fall through to the data endpoints */ }
    const paths = [
      `/api/runs/${encRun}/branches/${encodeURIComponent(id)}/data`,
      `/api/runs/${encRun}/replays/${encodeURIComponent(id)}/data`,
    ];
    for (const p of paths) {
      try {
        const payload = await apiFn(p);
        if (payload && hasNestedArrays(payload.arrays || payload.data)) return payload;
      } catch (_) { /* try the next shape */ }
    }
    return null;
  }

  async function applyEdits() {
    if (applying || !queue.length) return;
    applying = true;
    refresh();
    const encRun = encodeURIComponent(host.runName || "");
    const sent = queue.length;
    try {
      pauseForEdit();
      if (!currentBranchId) parentReplay = replay() || parentReplay;
      const edits = queue.toJSON();
      let id = "";
      let state = null;
      if (currentBranchId) {
        const p = `/api/runs/${encRun}/branches/${encodeURIComponent(currentBranchId)}/control`;
        const resp = await apiFn(p, { action: "apply_edits", edits });
        id = (resp && resp.id) || currentBranchId;
        state = (resp && resp.state) || null;
      } else {
        const name = ((host.replayName && host.replayName()) || "").split("/").pop();
        if (!name) throw new Error("no replay is loaded, so there is nothing to branch from");
        const seed = Number(seedInput.value);
        if (!Number.isInteger(seed) || seed < 0) throw new Error("the branch seed must be a whole number, 0 or more");
        const p = `/api/runs/${encRun}/replays/${encodeURIComponent(name)}/branch`;
        const resp = await apiFn(p, { step: queue.minStep(), seed, edits });
        id = (resp && resp.id) || "";
        if (!id) throw new Error("branch creation returned no branch id");
      }
      if (!state) {
        try {
          state = await apiFn(`/api/runs/${encRun}/branches/${encodeURIComponent(id)}/state`);
        } catch (_) {
          state = null;
        }
      }
      queue.clear();
      currentBranchId = id;
      pendingAgent = null;
      showBranch(state || { id });
      let payload = null;
      if (host.loadBranchData) {
        try {
          payload = await host.loadBranchData(id, state);
        } catch (_) {
          payload = null;
        }
      }
      if (!payload) payload = await fetchBranchData(encRun, id);
      const switched = Boolean(payload && host.applyReplay);
      if (switched) host.applyReplay(payload, id);
      canvas.dispatchEvent(new CustomEvent("enn:branch-ready", { detail: { id, state, payload }, bubbles: true }));
      if (switched) {
        setStatus(`Applied ${sent} edit${sent === 1 ? "" : "s"}. Showing branch ${id}.`);
        announce(`Branch ${id} applied; showing the branch result.`);
      } else {
        setStatus(
          `Applied ${sent} edit${sent === 1 ? "" : "s"} as branch ${id}. `
          + "Its recording is not loaded yet (no branch data route answered).",
        );
        announce(`Branch ${id} created from ${sent} edits.`);
      }
    } catch (e) {
      setStatus(`Could not apply the edits (${e.message}). They are still queued.`);
      announce(`Could not apply edits: ${e.message}`, true);
    } finally {
      applying = false;
      refresh();
      drawPreview();
    }
  }

  overlay.addEventListener("pointerdown", onPointerDown);
  overlay.addEventListener("pointermove", onPointerMove);
  overlay.addEventListener("pointerup", onPointerUp);
  overlay.addEventListener("pointerleave", () => {
    hoverCell = null;
    drawPreview();
  });
  overlay.addEventListener("click", (ev) => ev.stopPropagation());
  overlay.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    pendingAgent = null;
    stroke = null;
    setHint();
    drawPreview();
  });
  document.addEventListener("keydown", onKeyDown);
  let resizeObs = null;
  if (window.ResizeObserver) {
    resizeObs = new ResizeObserver(() => drawPreview());
    resizeObs.observe(canvas);
  }
  const poll = setInterval(() => {
    if (destroyed) return;
    if (!document.contains(canvas)) {
      clearInterval(poll);
      document.removeEventListener("keydown", onKeyDown);
      if (resizeObs) resizeObs.disconnect();
      return;
    }
    const s = stepNow();
    const r = replay();
    const hasExt = typeof host.getBranchId === "function";
    const ext = hasExt ? host.getBranchId() : "";
    if (r && !ext) {
      parentReplay = r;
      seenReplay = r;
    }
    let branchChanged = false;
    if (hasExt && ext !== currentBranchId && !applying) {
      if (ext && parentReplay === r && seenReplay && seenReplay !== r) parentReplay = seenReplay;
      currentBranchId = ext;
      branchChanged = true;
      if (ext) showBranch({ id: ext });
      refresh();
    }
    if (s !== lastStep || branchChanged) {
      lastStep = s;
      refreshCompare();
      drawPreview();
    }
  }, 250);

  parentReplay = replay();
  seenReplay = parentReplay;
  refreshBrushButtons();
  setTool("select");
  refresh();
  setHint();
  drawPreview();

  return {
    element: root,
    rail: toolsEl,
    panel,
    setStatus,
    setHintText: (msg) => { hint.textContent = msg || ""; },
    setTool,
    getTool: () => tool,
    queue,
    undo,
    redo,
    applyEdits,
    refresh: () => {
      refresh();
      drawPreview();
    },
    setBranch(id, state) {
      if (id && (!parentReplay || parentReplay === replay()) && seenReplay && seenReplay !== replay()) {
        parentReplay = seenReplay;
      }
      currentBranchId = id || "";
      if (state) showBranch(state);
      else if (currentBranchId) branchInfo.textContent = `branch ${currentBranchId}`;
      refresh();
    },
    getBranchId: () => currentBranchId,
    destroy() {
      destroyed = true;
      clearInterval(poll);
      if (resizeObs) resizeObs.disconnect();
      document.removeEventListener("keydown", onKeyDown);
      overlay.removeEventListener("pointerdown", onPointerDown);
      overlay.removeEventListener("pointermove", onPointerMove);
      overlay.removeEventListener("pointerup", onPointerUp);
      if (wrap && wrap.parentNode) wrap.parentNode.replaceChild(canvas, wrap);
      else {
        if (box.parentNode) box.parentNode.replaceChild(canvas, box);
        root.remove();
      }
    },
  };
}
