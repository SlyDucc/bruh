// World-editor terrain tools (ADR 0008 section 6, step 7): poison, water, and land
// brushes, the patch and predator tools, the rules panel, the new-arena branch
// starter, and the save-map dialog. Mounted beside the slice-1 editor (editor.js);
// edits queue at the current step while paused and apply through the same branch
// routes. This module never steers an agent by hand: brains always choose actions.
//
// Visibility (from the replay meta, see edits2.js):
//   poison brush   only when meta.flags.FOOD_CUES is true
//   patch tool     only when FOOD_PATCHES is above 0
//   predator tool  only when the arena has predators
//   rules panel    inputs only for keys present in meta.rules
// Water and land brushes always show; land preview paints the final land look, and
// water preview paints the final water look, before anything is applied.
//
// Host adapter (the replay view passes this in):
//   canvas          the map canvas element (required)
//   container       element to put the toolbar in (default: a wrapper left of the canvas)
//   getReplay()     normalized replay ({mapW, mapH, agents, arrays, meta}) or null
//   getStep()       current step number
//   pause()         pause playback (called before any edit queues)
//   runName         run name for the API paths
//   replayName()    current replay file name (the branch parent)
//   getBranchId()   current branch id when the view shows a branch (optional)
//   getBranchRecord() branch record/state with modified_rules (optional)
//   getSeed()       default seed for the new-arena starter (optional)
//   getSavedMaps()  saved map names for the starter select (optional, sync array)
//   onBranchCreated(result) optional: a new-arena branch was started
//   api(path, body) optional fetch wrapper (default: ../../api.js)
//   announce(msg, err) optional toast (default: dom.js toast)
//
// Combined mount (mount.js, the replay card): host.combinedRail/combinedPanel/sharedQueue
// put this toolset's buttons and sections into the slice-1 editor's rail and panel, queue
// its edits in the shared queue, and apply through the slice-1 editor's one Apply; its own
// rail, list, and Undo/Redo/Apply row stay unmounted. Without them the toolset mounts its
// own standalone editor (the harness page).
//
// Apply flow: with a branch id, POST .../branches/{id}/control {action: "apply_edits"};
// otherwise POST .../replays/{name}/branch {step, seed, edits}. A successful apply
// dispatches "enn:branch-ready" (detail {id, state}) on the canvas. All page text
// goes in with textContent; nothing here uses innerHTML.
import { api as defaultApi } from "../../api.js";
import { cssVar, toast as defaultToast } from "../../dom.js";
import {
  EditQueue2, RULE_LABELS, currentRules, describeEdit2, hasFoodCues,
  hasFoodPatches, hasPredators, isModifiedRules, landEdit, modifiedRulesLabel,
  nearestPatchIndex, newArenaRequest, patchAddEdit, patchCenters, patchDeleteEdit, patchMoveEdit,
  poisonEdit, predatorAddEdit, predatorDeleteEdit, predatorMoveEdit,
  predatorPositions, ruleKeys, rulesEdit, saveMapRequest, validateEdit2, waterEdit,
} from "./edits2.js";

const BRUSH_SIZES = [1, 3, 5];

// The tool ids shown for a replay meta (pure; tools2.js filters its buttons by this).
export function slice2ToolsFor(replay) {
  const tools = [];
  if (hasFoodCues(replay)) tools.push("poison");
  tools.push("water", "land");
  if (hasFoodPatches(replay)) tools.push("patch");
  if (hasPredators(replay)) tools.push("predator");
  tools.push("rules");
  return tools;
}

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

function brushCells(cx, cy, size, mapW, mapH) {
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

const TOOL_DEFS = [
  { id: "poison", label: "Poison brush", hint: "Drag to paint poison (only in arenas with food cues)." },
  { id: "water", label: "Water brush",
    hint: "Drag to make cells water. Preview shows the final water look; food on those cells is deleted." },
  { id: "land", label: "Land brush", hint: "Drag to make water cells land again. Preview shows the final land look." },
  { id: "patch", label: "Patch tool", hint: "Add, move, or delete a food patch centre (mode below)." },
  { id: "predator", label: "Predator tool", hint: "Add, move, or delete a predator (mode below)." },
  { id: "rules", label: "Rules panel", hint: "Shows the rules panel: queue rule changes from this step." },
];

// Diagonal hatch pattern in the water token, cached as a small canvas stamped per context.
let hatchCache = { color: null, canvas: null };
function hatchPattern(ctx, color) {
  if (hatchCache.color !== color || !hatchCache.canvas) {
    const c = document.createElement("canvas");
    c.width = 8;
    c.height = 8;
    const g = c.getContext("2d");
    if (!g) return color;
    g.strokeStyle = color;
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(-2, 10);
    g.lineTo(10, -2);
    g.stroke();
    hatchCache = { color, canvas: c };
  }
  return ctx.createPattern(hatchCache.canvas, "repeat") || color;
}

export function createSlice2Tools(host) {
  if (!host || !host.canvas) throw new Error("createSlice2Tools needs a host with a map canvas");
  const canvas = host.canvas;
  const apiFn = host.api || defaultApi;
  const announce = (msg, err) => {
    if (host.announce) host.announce(msg, err);
    else defaultToast(msg, err);
  };
  const combined = Boolean(host.combinedRail && host.combinedPanel && host.sharedQueue);
  const queue = combined ? host.sharedQueue : new EditQueue2();
  let tool = "water";
  let brushIndex = 0;
  let stroke = null;
  let hoverCell = null;
  let pendingPatch = null;
  let pendingPredator = null;
  let applying = false;
  let destroyed = false;
  let rulesReplay = null;

  const replay = () => (host.getReplay ? host.getReplay() : null);
  const stepNow = () => (host.getStep ? host.getStep() : 0);
  const brushSize = () => BRUSH_SIZES[brushIndex];
  const encRun = () => encodeURIComponent(host.runName || "");

  const root = el("div", "editor editor2");
  const toolsEl = el("div", "editor-tools editor2-tools");
  toolsEl.setAttribute("role", "toolbar");
  toolsEl.setAttribute("aria-label", "World editor tools");
  const toolButtons = new Map();
  for (const def of TOOL_DEFS) {
    const btn = el("button", "editor-tool editor2-tool", def.label);
    btn.type = "button";
    btn.title = def.hint;
    btn.dataset.tool = def.id;
    btn.onclick = () => setTool(def.id);
    toolButtons.set(def.id, btn);
    (combined ? host.combinedRail : toolsEl).appendChild(btn);
  }
  if (!combined) root.appendChild(toolsEl);

  const panel = el("div", "editor-panel editor2-panel");
  const section = (title) => {
    const box = el("div", "editor-section editor2-section");
    box.appendChild(el("div", "group-title", title));
    (combined ? host.combinedPanel : panel).appendChild(box);
    return box;
  };

  const brushSection = section("Brush");
  const brushRow = el("div", "row");
  brushRow.appendChild(el("span", "muted", "size"));
  const brushButtons = BRUSH_SIZES.map((size) => {
    const btn = el("button", "small editor-brush editor2-brush", String(size));
    btn.type = "button";
    btn.title = `Brush size ${size}`;
    btn.onclick = () => { brushIndex = BRUSH_SIZES.indexOf(size); refreshBrushButtons(); drawPreview(); };
    brushRow.appendChild(btn);
    return btn;
  });
  const poisonLabel = el("label", "muted", "poison per cell");
  const poisonAmount = document.createElement("input");
  poisonAmount.type = "number";
  poisonAmount.value = "1";
  poisonAmount.step = "any";
  poisonAmount.className = "editor-num editor2-num";
  poisonAmount.title = "Poison added per cell by the poison brush";
  brushRow.append(poisonLabel, poisonAmount);
  brushSection.appendChild(brushRow);

  const patchSection = section("Patch tool");
  patchSection.dataset.toolSection = "patch";
  const patchMode = document.createElement("select");
  patchMode.className = "editor2-select";
  patchMode.title = "Patch tool mode: add a centre, move one, or delete one";
  for (const mode of ["add", "move", "delete"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode;
    patchMode.appendChild(opt);
  }
  patchSection.appendChild(patchMode);

  const predatorSection = section("Predator tool");
  predatorSection.dataset.toolSection = "predator";
  const predatorMode = document.createElement("select");
  predatorMode.className = "editor2-select";
  predatorMode.title = "Predator tool mode: add, move, or delete a predator";
  for (const mode of ["add", "move", "delete"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode;
    predatorMode.appendChild(opt);
  }
  predatorSection.appendChild(predatorMode);

  const rulesSection = section("Rules");
  rulesSection.dataset.panel = "rules";
  const rulesBody = el("div", "editor2-rules");
  rulesSection.appendChild(rulesBody);
  const queueRulesBtn = el("button", "", "Queue rules edit");
  queueRulesBtn.type = "button";
  queueRulesBtn.title = "Queue the changed rule values from this step (only keys in this arena)";
  queueRulesBtn.onclick = () => queueRules();
  rulesSection.appendChild(queueRulesBtn);

  const arenaSection = section("New arena branch");
  const seedRow = el("div", "row");
  const seedInput = document.createElement("input");
  seedInput.type = "number";
  seedInput.min = "0";
  seedInput.step = "1";
  seedInput.className = "editor-num editor2-num";
  seedInput.title = "Seed for the new arena (the same seed replays the same branch)";
  const hostSeed = host.getSeed ? host.getSeed() : ((replay() && replay().meta && replay().meta.seed) ?? 0);
  seedInput.value = String(Number.isInteger(hostSeed) ? hostSeed : 0);
  seedRow.append(el("span", "muted", "seed"), seedInput);
  const mapRow = el("div", "row");
  const mapSel = document.createElement("select");
  mapSel.className = "editor2-select editor2-map-select";
  mapSel.title = "Starting terrain: empty, random, or a saved map";
  for (const [value, text] of [["empty", "empty map"], ["random", "random map"]]) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = text;
    mapSel.appendChild(opt);
  }
  const savedNames = host.getSavedMaps ? (host.getSavedMaps() || []) : (host.savedMaps || []);
  for (const name of savedNames) {
    const opt = document.createElement("option");
    opt.value = `saved:${name}`;
    opt.textContent = `saved map: ${name}`;
    mapSel.appendChild(opt);
  }
  mapRow.append(el("span", "muted", "map"), mapSel);
  const startBtn = el("button", "primary", "Start new-arena branch");
  startBtn.type = "button";
  startBtn.title = "POST /api/runs/{run}/branches at step 0 from this seed and map";
  startBtn.onclick = () => startNewArena().catch((e) => announce(e.message, true));
  arenaSection.append(seedRow, mapRow, startBtn);

  const mapSection = section("Save map");
  const saveMapBtn = el("button", "", "Save map at this step...");
  saveMapBtn.type = "button";
  saveMapBtn.title = "Save the terrain at the current step as a named map";
  mapSection.appendChild(saveMapBtn);

  const dialog = document.createElement("dialog");
  dialog.className = "editor2-dialog";
  dialog.appendChild(el("h3", "", "Save map"));
  dialog.appendChild(el("p", "muted", "Saves food, poison, water, and patch centres at the current step."));
  const nameRow = el("div", "row");
  const mapNameInput = document.createElement("input");
  mapNameInput.type = "text";
  mapNameInput.className = "editor2-mapname";
  mapNameInput.title = "Name for the saved map";
  mapNameInput.placeholder = "my-map";
  nameRow.append(el("span", "muted", "name"), mapNameInput);
  const branchNote = el("div", "muted editor2-branch-note");
  const saveRow = el("div", "row");
  const doSaveBtn = el("button", "primary", "Save map");
  doSaveBtn.type = "button";
  const cancelSaveBtn = el("button", "", "Cancel");
  cancelSaveBtn.type = "button";
  cancelSaveBtn.onclick = () => {
    if (typeof dialog.close === "function") dialog.close();
    else dialog.removeAttribute("open");
  };
  saveRow.append(doSaveBtn, cancelSaveBtn);
  dialog.append(nameRow, branchNote, saveRow);
  (combined ? host.combinedPanel : root).appendChild(dialog);
  saveMapBtn.onclick = () => {
    const id = (host.getBranchId && host.getBranchId()) || "";
    branchNote.textContent = id
      ? `At step ${stepNow()} of branch ${id}.`
      : `At step ${stepNow()} of the current replay.`;
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    mapNameInput.focus();
  };
  doSaveBtn.onclick = () => saveMap().catch((e) => announce(e.message, true));

  const undoBtn = el("button", "", "Undo");
  undoBtn.type = "button";
  undoBtn.title = "Undo the last unapplied edit";
  undoBtn.onclick = () => undo();
  const redoBtn = el("button", "", "Redo");
  redoBtn.type = "button";
  redoBtn.title = "Redo an undone edit";
  redoBtn.onclick = () => redo();
  const applyBtn = el("button", "primary", "Apply edits");
  applyBtn.type = "button";
  applyBtn.title = "Send the queued edits to the branch API";
  applyBtn.onclick = () => applyEdits().catch((e) => announce(e.message, true));
  const branchRow = el("div", "row editor2-actions");
  branchRow.append(undoBtn, redoBtn, applyBtn);
  if (!combined) panel.insertBefore(branchRow, arenaSection);

  const modifiedLabel = el("span", "badge badge-modified editor2-modified");
  modifiedLabel.hidden = true;
  const branchInfo = el("span", "muted editor-branch-info editor2-info");
  const headRow = el("div", "row editor2-head");
  headRow.append(branchInfo, modifiedLabel);
  const hint = el("div", "muted editor-hint editor2-hint");
  const statusEl = el("div", "editor-status editor2-status");
  statusEl.setAttribute("role", "status");
  const listTitle = el("div", "group-title", "Queued edits");
  const editList = el("ol", "editor-editlist editor2-editlist");
  if (combined) host.combinedPanel.appendChild(modifiedLabel);
  else root.append(panel, headRow, hint, statusEl, listTitle, editList);

  const canvasParent = canvas.parentNode;
  const canvasNext = canvasParent ? canvas.nextSibling : null;
  const box = el("div", "editor-mapbox editor2-mapbox");
  const overlay = document.createElement("canvas");
  overlay.className = "editor-preview editor2-preview";
  overlay.style.pointerEvents = "auto";
  overlay.style.cursor = "crosshair";
  let wrap = null;
  if (combined) {
    if (canvas.parentNode) canvas.parentNode.appendChild(overlay);
  } else if (host.container) {
    host.container.appendChild(root);
    if (host.skipCanvasWrap && canvas.parentNode) {
      canvas.parentNode.appendChild(overlay);
    } else {
      canvas.parentNode.insertBefore(box, canvas);
      box.appendChild(canvas);
      box.appendChild(overlay);
    }
  } else {
    wrap = el("div", "editor-mapwrap editor2-mapwrap");
    canvas.parentNode.insertBefore(wrap, canvas);
    wrap.append(root, box);
    box.appendChild(canvas);
    box.appendChild(overlay);
  }

  function setStatus(msg) {
    if (combined && host.setCombinedStatus) host.setCombinedStatus(msg);
    else statusEl.textContent = msg;
  }

  function setHint(msg) {
    const text = msg || (TOOL_DEFS.find((t) => t.id === tool) || {}).hint || "";
    if (combined && host.setCombinedHint) host.setCombinedHint(text);
    else hint.textContent = text;
  }

  function refreshBrushButtons() {
    brushButtons.forEach((btn, i) => btn.classList.toggle("sel", i === brushIndex));
  }

  function refreshVisibility() {
    const shown = new Set(slice2ToolsFor(replay()));
    for (const [id, btn] of toolButtons) btn.hidden = !shown.has(id);
    patchSection.hidden = !shown.has("patch");
    predatorSection.hidden = !shown.has("predator");
    if (!shown.has(tool)) tool = shown.has("water") ? "water" : [...shown][0];
    for (const [id, btn] of toolButtons) btn.classList.toggle("sel", id === tool);
    // The rules panel lists only keys present in meta.rules; rebuild when the replay changes.
    const r = replay();
    if (r !== rulesReplay) {
      rulesReplay = r;
      buildRulesPanel();
    }
    // Modified-rules label from the branch record when the host provides one.
    const record = host.getBranchRecord ? host.getBranchRecord() : null;
    const queuedRules = queue.edits.some((e) => e && (e.kind === "water"
      || (e.kind === "rules" && e.changes && Object.keys(e.changes).length > 0)));
    const modified = queuedRules || isModifiedRules(record) || isModifiedRules(r);
    modifiedLabel.hidden = !modified;
    modifiedLabel.textContent = modifiedRulesLabel(modified ? { modified_rules: true } : null);
  }

  function buildRulesPanel() {
    rulesBody.replaceChildren();
    const r = replay();
    const keys = ruleKeys(r);
    if (!keys.length) {
      rulesBody.appendChild(el("div", "muted", "No editable rules in this arena."));
      queueRulesBtn.disabled = true;
      return;
    }
    queueRulesBtn.disabled = false;
    const current = currentRules(r);
    for (const key of keys) {
      const row = el("div", "row editor2-rule-row");
      const label = RULE_LABELS[key] || key.replaceAll("_", " ");
      row.appendChild(el("span", "editor2-rule-key", label));
      if (key === "cue_polarity") {
        const sel = document.createElement("select");
        sel.dataset.ruleKey = key;
        sel.className = "editor2-select editor2-rule-input";
        sel.title = "Food cue polarity: +1 or -1 (only in arenas with food cues)";
        for (const v of ["1", "-1"]) {
          const opt = document.createElement("option");
          opt.value = v;
          opt.textContent = v === "1" ? "+1" : "-1";
          sel.appendChild(opt);
        }
        sel.value = Number(current[key]) < 0 ? "-1" : "1";
        row.appendChild(sel);
      } else if (typeof current[key] === "boolean") {
        const input = document.createElement("input");
        input.dataset.ruleKey = key;
        input.type = "checkbox";
        input.checked = current[key];
        input.className = "editor2-rule-input";
        row.appendChild(input);
      } else {
        const input = document.createElement("input");
        input.dataset.ruleKey = key;
        input.className = "editor-num editor2-num editor2-rule-input";
        input.type = "number";
        input.min = "0";
        input.step = key === "message_cost" ? "0.01" : "0.001";
        if (key === "food_spawn_rate") {
          input.title = "New food items per step (whole items, 0 or more)";
        } else if (key === "food_decay") {
          input.title = "Share of a cell's food lost per step (0 or more)";
        } else if (key === "message_cost") {
          input.title = "Energy charged per message sent (0 or more)";
        }
        input.value = String(current[key]);
        row.appendChild(input);
      }
      row.appendChild(el("span", "muted editor2-rule-current", `current: ${String(current[key])}`));
      rulesBody.appendChild(row);
    }
  }

  function setTool(next) {
    if (toolButtons.get(next) && toolButtons.get(next).hidden) {
      setStatus("That tool is not available in this arena.");
      return;
    }
    tool = next;
    pendingPatch = null;
    pendingPredator = null;
    stroke = null;
    for (const [id, btn] of toolButtons) btn.classList.toggle("sel", id === tool);
    overlay.style.cursor = tool === "rules" ? "default" : "crosshair";
    overlay.style.pointerEvents = tool === "rules" ? "none" : "auto";
    if (tool === "rules") {
      rulesSection.classList.add("editor-flash");
      setTimeout(() => rulesSection.classList.remove("editor-flash"), 1200);
    }
    setHint();
    drawPreview();
  }

  function queueEdit(edit) {
    const r = replay();
    const problem = validateEdit2(edit, r ? r.mapW : 0, r ? r.mapH : 0);
    if (problem) { setStatus(`Not queued: ${problem}.`); return false; }
    if (host.pause) host.pause();
    queue.add(edit);
    pendingPatch = null;
    pendingPredator = null;
    setStatus(`Queued: ${describeEdit2(edit)}.`);
    refresh();
    drawPreview();
    return true;
  }

  function queueRules() {
    const values = {};
    for (const input of rulesBody.querySelectorAll("[data-rule-key]")) {
      values[input.dataset.ruleKey] = input.type === "checkbox" ? input.checked : Number(input.value);
    }
    if ("food_spawn_rate" in values && !Number.isInteger(values.food_spawn_rate)) {
      setStatus("Not queued: food spawn rate must be a whole number, 0 or more (the arena spawns whole food items).");
      return;
    }
    const edit = rulesEdit(stepNow(), values, currentRules(replay()));
    if (!Object.keys(edit.changes).length) {
      setStatus("No rule changed from the arena values, so nothing was queued.");
      return;
    }
    queueEdit(edit);
  }

  function undo() {
    if (!queue.undo()) return;
    pendingPatch = null;
    pendingPredator = null;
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
    refreshVisibility();
    editList.replaceChildren();
    queue.edits.forEach((edit, i) => {
      const row = el("li", "editor-editrow editor2-editrow");
      row.appendChild(el("span", "editor-edittext editor2-edittext", describeEdit2(edit)));
      const del = el("button", "small danger", "Delete");
      del.type = "button";
      del.title = "Delete this unapplied edit";
      del.onclick = () => { queue.removeAt(i); setStatus("Deleted a queued edit."); refresh(); drawPreview(); };
      row.appendChild(del);
      editList.appendChild(row);
    });
    if (!queue.length) editList.appendChild(el("li", "muted", "No edits queued."));
    undoBtn.disabled = !queue.canUndo;
    redoBtn.disabled = !queue.canRedo;
    applyBtn.disabled = applying || !queue.length;
    applyBtn.textContent = applying ? "Applying..." : (queue.length ? `Apply edits (${queue.length})` : "Apply edits");
    const id = (host.getBranchId && host.getBranchId()) || "";
    branchInfo.textContent = id ? `Editing branch ${id}.` : "Edits will branch from the current replay when applied.";
    if (host.onQueueChange) host.onQueueChange();
  }

  async function applyEdits() {
    if (combined && host.combinedApply) return host.combinedApply();
    if (applying || !queue.length) return null;
    applying = true;
    refresh();
    try {
      const edits = queue.toJSON();
      const branchId = (host.getBranchId && host.getBranchId()) || "";
      let result;
      if (branchId) {
        result = await apiFn(`/api/runs/${encRun()}/branches/${encodeURIComponent(branchId)}/control`,
          { action: "apply_edits", edits });
      } else {
        const replayName = host.replayName ? host.replayName() : "";
        if (!replayName) throw new Error("Load a replay or branch before applying edits.");
        result = await apiFn(`/api/runs/${encRun()}/replays/${encodeURIComponent(replayName)}/branch`,
          { step: queue.minStep(), seed: Number(seedInput.value || 0), edits });
      }
      queue.clear();
      setStatus(`Applied. Branch ${result.id || branchId || ""}.`);
      announce(`Branch ${result.id || branchId || ""} started`);
      canvas.dispatchEvent(new CustomEvent("enn:branch-ready",
        { detail: { id: result.id || branchId, state: result.state || result }, bubbles: true }));
      if (host.onBranchCreated) host.onBranchCreated(result);
      refresh();
      drawPreview();
      return result;
    } finally {
      applying = false;
      refresh();
    }
  }

  async function startNewArena() {
    const seed = Number(seedInput.value);
    if (!Number.isInteger(seed) || seed < 0) throw new Error("The new-arena seed must be a whole number, 0 or more.");
    const raw = mapSel.value || "empty";
    const [kind, name] = raw.startsWith("saved:") ? ["saved", raw.slice(6)] : [raw, undefined];
    const body = newArenaRequest(seed, kind, name);
    const result = await apiFn(`/api/runs/${encRun()}/branches`, body);
    setStatus(`New-arena branch ${result.id || ""} started (seed ${seed}, ${kind}${name ? `: ${name}` : ""}).`);
    announce(`New-arena branch ${result.id || ""} started`);
    canvas.dispatchEvent(new CustomEvent("enn:branch-ready",
      { detail: { id: result.id, state: result.state || result, newArena: true }, bubbles: true }));
    if (host.onBranchCreated) host.onBranchCreated(result);
    return result;
  }

  async function saveMap() {
    const name = mapNameInput.value.trim();
    if (!name) throw new Error("Give the map a name first.");
    const branchId = (host.getBranchId && host.getBranchId()) || null;
    const result = await apiFn(`/api/runs/${encRun()}/maps`, saveMapRequest(name, stepNow(), branchId));
    if (typeof dialog.close === "function") dialog.close();
    else dialog.removeAttribute("open");
    setStatus(`Saved map ${result.name || name} at step ${stepNow()}.`);
    announce(`Saved map ${result.name || name}`);
    canvas.dispatchEvent(new CustomEvent("enn:map-saved",
      { detail: { name: result.name || name, step: stepNow(), branch_id: branchId, result }, bubbles: true }));
    if (host.onMapSaved) host.onMapSaved(result);
    return result;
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

  function nearestPredator(cell) {
    const positions = predatorPositions(replay(), stepNow());
    let best = -1;
    let bestD = Infinity;
    positions.forEach((p, i) => {
      const d = Math.hypot(p[0] - (cell[0] + 0.5), p[1] - (cell[1] + 0.5));
      if (d < bestD) { bestD = d; best = i; }
    });
    return bestD <= 2.5 ? best : -1;
  }

  function syncOverlaySize() {
    if (overlay.width !== canvas.width) overlay.width = canvas.width;
    if (overlay.height !== canvas.height) overlay.height = canvas.height;
  }

  // Pending edits draw with a dashed outline and a kind tint (the final look, before
  // applying): water is hatched in --terrain-water, poison is a small critical-coloured
  // X, a patch centre is a --text ring, and a predator is a --text outline triangle.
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
    const textColor = cssVar("--text");
    const waterColor = cssVar("--terrain-water") || cssVar("--s5");
    const dash = Math.max(3, kx / 4);
    const dashedCells = (cells, color) => {
      ctx.save();
      ctx.strokeStyle = rgba(color, 0.95);
      ctx.lineWidth = Math.max(1, kx / 12);
      ctx.setLineDash([dash, dash * 0.7]);
      for (const [x, y] of cells) ctx.strokeRect(x * kx, y * ky, kx, ky);
      ctx.restore();
    };
    const tintCells = (cells, color, alpha) => {
      ctx.fillStyle = rgba(color, alpha);
      for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
    };
    const paintBrush = (cells, kind) => {
      if (!cells.length) return;
      if (kind === "water") {
        tintCells(cells, waterColor, 0.45);
        ctx.save();
        ctx.fillStyle = hatchPattern(ctx, waterColor);
        for (const [x, y] of cells) ctx.fillRect(x * kx, y * ky, kx + 1, ky + 1);
        ctx.restore();
        dashedCells(cells, waterColor);
      } else if (kind === "poison") {
        const crit = cssVar("--status-critical");
        tintCells(cells, crit, 0.18);
        dashedCells(cells, crit);
        ctx.save();
        ctx.strokeStyle = crit;
        ctx.lineWidth = Math.max(1.5, kx / 8);
        const inset = Math.min(kx, ky) * 0.22;
        for (const [x, y] of cells) {
          const x0 = x * kx + inset;
          const x1 = (x + 1) * kx - inset;
          const y0 = y * ky + inset;
          const y1 = (y + 1) * ky - inset;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.moveTo(x1, y0);
          ctx.lineTo(x0, y1);
          ctx.stroke();
        }
        ctx.restore();
      } else if (kind === "land") {
        tintCells(cells, cssVar("--line-strong"), 0.5);
        dashedCells(cells, cssVar("--line-strong"));
      }
    };
    const ringAt = (cell) => {
      ctx.save();
      ctx.strokeStyle = textColor;
      ctx.lineWidth = Math.max(1.5, kx / 8);
      ctx.beginPath();
      ctx.arc((cell[0] + 0.5) * kx, (cell[1] + 0.5) * ky, Math.max(kx, ky) * 0.42, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.restore();
    };
    const triangleAt = (cx, cy, s) => {
      ctx.save();
      ctx.strokeStyle = textColor;
      ctx.lineWidth = Math.max(1.5, kx / 8);
      ctx.beginPath();
      ctx.moveTo(cx, cy - s);
      ctx.lineTo(cx + s, cy + s);
      ctx.lineTo(cx - s, cy + s);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    };
    for (const edit of queue.edits) {
      if (edit.step !== stepNow()) continue;
      if (edit.cells) {
        paintBrush(edit.cells, edit.kind);
      } else if (edit.cell && edit.kind.startsWith("patch")) {
        ringAt(edit.cell);
        if (edit.from) ringAt(edit.from);
      } else if (edit.cell && edit.kind.startsWith("predator")) {
        triangleAt((edit.cell[0] + 0.5) * kx, (edit.cell[1] + 0.5) * ky, Math.max(kx, ky) * 0.7);
      }
    }
    if (tool === "patch") {
      for (const c of patchCenters(r, stepNow())) ringAt(c);
    }
    if (tool === "predator") {
      for (const p of predatorPositions(r, stepNow())) triangleAt(p[0] * kx, p[1] * ky, Math.max(kx, ky) * 0.8);
    }
    if (["poison", "water", "land"].includes(tool)) {
      const cells = stroke
        ? [...stroke.cells].map((s) => s.split(",").map(Number))
        : hoverCell ? brushCells(hoverCell[0], hoverCell[1], brushSize(), r.mapW, r.mapH) : [];
      paintBrush(cells, tool);
      if (tool === "land" && cells.length) {
        setHint(`Land brush: ${cells.length} cell${cells.length === 1 ? "" : "s"} will become land.`);
      }
      if (tool === "water" && cells.length) {
        setHint(`Water brush: ${cells.length} cells will become water (food there is deleted).`);
      }
    } else if (tool === "patch" && hoverCell) {
      dashedCells([hoverCell], textColor);
    } else if (tool === "predator" && hoverCell) {
      triangleAt((hoverCell[0] + 0.5) * kx, (hoverCell[1] + 0.5) * ky, Math.max(kx, ky) * 0.7);
    }
    if (pendingPatch) ringAt(pendingPatch.centre);
    if (pendingPredator !== null && pendingPredator >= 0) {
      const p = predatorPositions(r, stepNow())[pendingPredator];
      if (p) {
        ctx.strokeStyle = textColor;
        ctx.lineWidth = Math.max(1.5, kx / 6);
        ctx.beginPath();
        ctx.arc(p[0] * kx, p[1] * ky, Math.max(kx, ky) * 0.9, 0, 2 * Math.PI);
        ctx.stroke();
      }
      if (hoverCell) dashedCells([hoverCell], textColor);
    }
  }

  function commitStroke() {
    if (!stroke) return;
    const cells = [...stroke.cells].map((s) => s.split(",").map(Number));
    const kind = stroke.kind;
    stroke = null;
    if (!cells.length) return;
    if (kind === "poison") {
      const amount = Number(poisonAmount.value);
      if (!Number.isFinite(amount)) { setStatus("Not queued: the poison amount must be a number."); return; }
      queueEdit(poisonEdit(stepNow(), cells, amount));
    } else if (kind === "water") {
      queueEdit(waterEdit(stepNow(), cells));
    } else {
      queueEdit(landEdit(stepNow(), cells));
    }
  }

  function onPointerDown(ev) {
    if (ev.button !== 0 || destroyed) return;
    const cell = cellFromEvent(ev);
    if (!cell) return;
    ev.preventDefault();
    try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* best-effort */ }
    const r = replay();
    if (["poison", "water", "land"].includes(tool)) {
      if (host.pause) host.pause();
      stroke = { kind: tool, step: stepNow(), cells: new Set() };
      for (const [x, y] of brushCells(cell[0], cell[1], brushSize(), r.mapW, r.mapH)) stroke.cells.add(`${x},${y}`);
      drawPreview();
    } else if (tool === "patch") {
      const mode = patchMode.value;
      if (mode === "add") {
        queueEdit(patchAddEdit(stepNow(), cell));
      } else if (mode === "delete") {
        const centres = patchCenters(r, stepNow());
        const index = nearestPatchIndex(cell, centres);
        if (index < 0) { setStatus("No food patch centre near that cell."); return; }
        queueEdit(patchDeleteEdit(stepNow(), index, centres[index]));
      } else if (pendingPatch === null) {
        const centres = patchCenters(r, stepNow());
        const index = nearestPatchIndex(cell, centres);
        if (index < 0) {
          setStatus("No food patch centre near that cell. Click a centre first, then its new cell.");
          return;
        }
        pendingPatch = { index, centre: centres[index] };
        setHint(`Patch ${index} at [${centres[index][0]}, ${centres[index][1]}] picked. Click the new centre cell (Esc cancels).`);
        drawPreview();
      } else {
        queueEdit(patchMoveEdit(stepNow(), pendingPatch.index, cell, pendingPatch.centre));
      }
    } else if (tool === "predator") {
      const mode = predatorMode.value;
      if (mode === "add") {
        queueEdit(predatorAddEdit(stepNow(), cell));
      } else if (mode === "delete") {
        const p = nearestPredator(cell);
        if (p < 0) { setStatus("No predator near that cell."); return; }
        queueEdit(predatorDeleteEdit(stepNow(), p));
      } else if (pendingPredator === null) {
        const p = nearestPredator(cell);
        if (p < 0) { setStatus("No predator near that cell. Click a predator first, then its new cell."); return; }
        pendingPredator = p;
        setHint(`Predator ${p} picked. Click the destination cell (Esc cancels).`);
        drawPreview();
      } else {
        queueEdit(predatorMoveEdit(stepNow(), pendingPredator, cell));
      }
    }
  }

  function onPointerMove(ev) {
    hoverCell = cellFromEvent(ev);
    const r = replay();
    if (stroke && r) {
      const hx = hoverCell ? hoverCell[0] : -9;
      const hy = hoverCell ? hoverCell[1] : -9;
      for (const [x, y] of brushCells(hx, hy, brushSize(), r.mapW, r.mapH)) {
        stroke.cells.add(`${x},${y}`);
      }
    }
    drawPreview();
  }

  function onPointerUp() { commitStroke(); drawPreview(); }
  function onKey(ev) {
    if (ev.key === "Escape") {
      pendingPatch = null;
      pendingPredator = null;
      stroke = null;
      setHint();
      drawPreview();
    }
  }
  overlay.addEventListener("pointerdown", onPointerDown);
  overlay.addEventListener("pointermove", onPointerMove);
  overlay.addEventListener("pointerup", onPointerUp);
  overlay.addEventListener("pointerleave", () => { hoverCell = null; drawPreview(); });
  document.addEventListener("keydown", onKey);

  refreshBrushButtons();
  refresh();
  setTool(toolButtons.get("poison") && !toolButtons.get("poison").hidden ? "poison" : tool);

  return {
    queue,
    getEdits: () => queue.toJSON(),
    setTool,
    getTool: () => tool,
    refresh,
    drawPreview,
    applyEdits,
    startNewArena,
    saveMap,
    destroy() {
      destroyed = true;
      overlay.removeEventListener("pointerdown", onPointerDown);
      overlay.removeEventListener("pointermove", onPointerMove);
      overlay.removeEventListener("pointerup", onPointerUp);
      document.removeEventListener("keydown", onKey);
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
    },
  };
}
