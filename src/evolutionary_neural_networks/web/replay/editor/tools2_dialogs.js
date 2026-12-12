// Terrain dialogs for the world editor: the rules panel queue, the new-arena starter,
// the save-map dialog, and the standalone Apply path for the terrain toolset.
import {
  RULE_LABELS, currentRules, isModifiedRules, modifiedRulesLabel, newArenaRequest,
  ruleKeys, rulesEdit, saveMapRequest,
} from "./edits2.js";
import { TOOL_DEFS } from "./tools2.js";
import { el, toolsSection, setStatus, setTool, queueEdit, undo, redo, refresh } from "./tools2_pointer.js";
import { drawPreview } from "./tools2_preview.js";

export function buildRulesSection(s) {
  const { queueRulesBtn } = s;
  s.rulesSection = toolsSection(s, "Rules");
  s.rulesSection.dataset.panel = "rules";
  s.rulesBody = el("div", "editor2-rules");
  s.rulesSection.appendChild(s.rulesBody);
  s.queueRulesBtn = el("button", "", "Queue rules edit");
  s.queueRulesBtn.type = "button";
  s.queueRulesBtn.title = "Queue the changed rule values from this step (only keys in this arena)";
  s.queueRulesBtn.onclick = () => queueRules(s);
  s.rulesSection.appendChild(s.queueRulesBtn);
}

export function buildArenaSection(s) {
  const { host, announce } = s;
  s.arenaSection = toolsSection(s, "New arena branch");
  const seedRow = el("div", "row");
  s.seedInput = document.createElement("input");
  s.seedInput.type = "number";
  s.seedInput.min = "0";
  s.seedInput.step = "1";
  s.seedInput.className = "editor-num editor2-num";
  s.seedInput.title = "Seed for the new arena (the same seed replays the same branch)";
  const hostSeed = host.getSeed ? host.getSeed() : ((s.replay() && s.replay().meta && s.replay().meta.seed) ?? 0);
  s.seedInput.value = String(Number.isInteger(hostSeed) ? hostSeed : 0);
  seedRow.append(el("span", "muted", "seed"), s.seedInput);
  const mapRow = el("div", "row");
  s.mapSel = document.createElement("select");
  s.mapSel.className = "editor2-select editor2-map-select";
  s.mapSel.title = "Starting terrain: empty, random, or a saved map";
  for (const [value, text] of [["empty", "empty map"], ["random", "random map"]]) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = text;
    s.mapSel.appendChild(opt);
  }
  const savedNames = host.getSavedMaps ? (host.getSavedMaps() || []) : (host.savedMaps || []);
  for (const name of savedNames) {
    const opt = document.createElement("option");
    opt.value = `saved:${name}`;
    opt.textContent = `saved map: ${name}`;
    s.mapSel.appendChild(opt);
  }
  mapRow.append(el("span", "muted", "map"), s.mapSel);
  const startBtn = el("button", "primary", "Start new-arena branch");
  startBtn.type = "button";
  startBtn.title = "POST /api/runs/{run}/branches at step 0 from this seed and map";
  startBtn.onclick = () => startNewArena(s).catch((e) => announce(e.message, true));
  s.arenaSection.append(seedRow, mapRow, startBtn);
}

export function buildMapSection(s) {
  const { host, announce } = s;
  const mapSection = toolsSection(s, "Save map");
  const saveMapBtn = el("button", "", "Save map at this step...");
  saveMapBtn.type = "button";
  saveMapBtn.title = "Save the terrain at the current step as a named map";
  mapSection.appendChild(saveMapBtn);

  s.dialog = document.createElement("dialog");
  s.dialog.className = "editor2-dialog";
  s.dialog.appendChild(el("h3", "", "Save map"));
  s.dialog.appendChild(el("p", "muted", "Saves food, poison, water, and patch centres at the current step."));
  const nameRow = el("div", "row");
  s.mapNameInput = document.createElement("input");
  s.mapNameInput.type = "text";
  s.mapNameInput.className = "editor2-mapname";
  s.mapNameInput.title = "Name for the saved map";
  s.mapNameInput.placeholder = "my-map";
  nameRow.append(el("span", "muted", "name"), s.mapNameInput);
  s.branchNote = el("div", "muted editor2-branch-note");
  const saveRow = el("div", "row");
  const doSaveBtn = el("button", "primary", "Save map");
  doSaveBtn.type = "button";
  const cancelSaveBtn = el("button", "", "Cancel");
  cancelSaveBtn.type = "button";
  cancelSaveBtn.onclick = () => {
    if (typeof s.dialog.close === "function") s.dialog.close();
    else s.dialog.removeAttribute("open");
  };
  saveRow.append(doSaveBtn, cancelSaveBtn);
  s.dialog.append(nameRow, s.branchNote, saveRow);
  (s.combined ? host.combinedPanel : s.root).appendChild(s.dialog);
  saveMapBtn.onclick = () => {
    const id = (host.getBranchId && host.getBranchId()) || "";
    s.branchNote.textContent = id
      ? `At step ${s.stepNow()} of branch ${id}.`
      : `At step ${s.stepNow()} of the current replay.`;
    if (typeof s.dialog.showModal === "function") s.dialog.showModal();
    else s.dialog.setAttribute("open", "");
    s.mapNameInput.focus();
  };
  doSaveBtn.onclick = () => saveMap(s).catch((e) => announce(e.message, true));
}

export function buildRulesPanel(s) {
  const { rulesBody, queueRulesBtn } = s;
  rulesBody.replaceChildren();
  const r = s.replay();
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

export function queueRules(s) {
  const { rulesBody } = s;
  const values = {};
  for (const input of rulesBody.querySelectorAll("[data-rule-key]")) {
    values[input.dataset.ruleKey] = input.type === "checkbox" ? input.checked : Number(input.value);
  }
  if ("food_spawn_rate" in values && !Number.isInteger(values.food_spawn_rate)) {
    setStatus(s, "Not queued: food spawn rate must be a whole number, 0 or more (the arena spawns whole food items).");
    return;
  }
  const edit = rulesEdit(s.stepNow(), values, currentRules(s.replay()));
  if (!Object.keys(edit.changes).length) {
    setStatus(s, "No rule changed from the arena values, so nothing was queued.");
    return;
  }
  queueEdit(s, edit);
}

export async function applyEdits(s) {
  const { host, queue, canvas, seedInput, combined, apiFn, announce } = s;
  if (s.combined && host.combinedApply) return host.combinedApply();
  if (s.applying || !queue.length) return null;
  s.applying = true;
  refresh(s);
  try {
    const edits = queue.toJSON();
    const branchId = (host.getBranchId && host.getBranchId()) || "";
    let result;
    if (branchId) {
      result = await apiFn(`/api/runs/${s.encRun}/branches/${encodeURIComponent(branchId)}/control`,
        { action: "apply_edits", edits });
    } else {
      const replayName = host.replayName ? host.replayName() : "";
      if (!replayName) throw new Error("Load a replay or branch before applying edits.");
      result = await apiFn(`/api/runs/${s.encRun}/replays/${encodeURIComponent(replayName)}/branch`,
        { step: queue.minStep(), seed: Number(seedInput.value || 0), edits });
    }
    queue.clear();
    setStatus(s, `Applied. Branch ${result.id || branchId || ""}.`);
    announce(`Branch ${result.id || branchId || ""} started`);
    canvas.dispatchEvent(new CustomEvent("enn:branch-ready",
      { detail: { id: result.id || branchId, state: result.state || result }, bubbles: true }));
    if (host.onBranchCreated) host.onBranchCreated(result);
    refresh(s);
    drawPreview(s);
    return result;
  } finally {
    s.applying = false;
    refresh(s);
  }
}

export async function startNewArena(s) {
  const { host, canvas, seedInput, mapSel, apiFn, announce } = s;
  const seed = Number(seedInput.value);
  if (!Number.isInteger(seed) || seed < 0) throw new Error("The new-arena seed must be a whole number, 0 or more.");
  const raw = mapSel.value || "empty";
  const [kind, name] = raw.startsWith("saved:") ? ["saved", raw.slice(6)] : [raw, undefined];
  const body = newArenaRequest(seed, kind, name);
  const result = await apiFn(`/api/runs/${s.encRun}/branches`, body);
  setStatus(s, `New-arena branch ${result.id || ""} started (seed ${seed}, ${kind}${name ? `: ${name}` : ""}).`);
  announce(`New-arena branch ${result.id || ""} started`);
  canvas.dispatchEvent(new CustomEvent("enn:branch-ready",
    { detail: { id: result.id, state: result.state || result, newArena: true }, bubbles: true }));
  if (host.onBranchCreated) host.onBranchCreated(result);
  return result;
}

export async function saveMap(s) {
  const { host, canvas, mapNameInput, dialog, apiFn, announce } = s;
  const name = mapNameInput.value.trim();
  if (!name) throw new Error("Give the map a name first.");
  const branchId = (host.getBranchId && host.getBranchId()) || null;
  const result = await apiFn(`/api/runs/${s.encRun}/maps`, saveMapRequest(name, s.stepNow(), branchId));
  if (typeof dialog.close === "function") dialog.close();
  else dialog.removeAttribute("open");
  setStatus(s, `Saved map ${result.name || name} at step ${s.stepNow()}.`);
  announce(`Saved map ${result.name || name}`);
  canvas.dispatchEvent(new CustomEvent("enn:map-saved",
    { detail: { name: result.name || name, step: s.stepNow(), branch_id: branchId, result }, bubbles: true }));
  if (host.onMapSaved) host.onMapSaved(result);
  return result;
}

export function buildToolsRail(s) {
  const { host } = s;
  s.root = el("div", "editor editor2");
  s.toolsEl = el("div", "editor-tools editor2-tools");
  s.toolsEl.setAttribute("role", "toolbar");
  s.toolsEl.setAttribute("aria-label", "World editor tools");
  s.toolButtons = new Map();
  for (const def of TOOL_DEFS) {
    const btn = el("button", "editor-tool editor2-tool", def.label);
    btn.type = "button";
    btn.title = def.hint;
    btn.dataset.tool = def.id;
    btn.onclick = () => setTool(s, def.id);
    s.toolButtons.set(def.id, btn);
    (s.combined ? host.combinedRail : s.toolsEl).appendChild(btn);
  }
  if (!s.combined) s.root.appendChild(s.toolsEl);
}

export function buildActionRow(s) {
  const { panel, announce } = s;
  s.undoBtn = el("button", "", "Undo");
  s.undoBtn.type = "button";
  s.undoBtn.title = "Undo the last unapplied edit";
  s.undoBtn.onclick = () => undo(s);
  s.redoBtn = el("button", "", "Redo");
  s.redoBtn.type = "button";
  s.redoBtn.title = "Redo an undone edit";
  s.redoBtn.onclick = () => redo(s);
  s.applyBtn = el("button", "primary", "Apply edits");
  s.applyBtn.type = "button";
  s.applyBtn.title = "Send the queued edits to the branch API";
  s.applyBtn.onclick = () => applyEdits(s).catch((e) => announce(e.message, true));
  const branchRow = el("div", "row editor2-actions");
  branchRow.append(s.undoBtn, s.redoBtn, s.applyBtn);
  if (!s.combined) s.panel.insertBefore(branchRow, s.arenaSection);
}

export function buildHeadRow(s) {
  const { host } = s;
  s.modifiedLabel = el("span", "badge badge-modified editor2-modified");
  s.modifiedLabel.hidden = true;
  s.branchInfo = el("span", "muted editor-branch-info editor2-info");
  const headRow = el("div", "row editor2-head");
  headRow.append(s.branchInfo, s.modifiedLabel);
  s.hint = el("div", "muted editor-hint editor2-hint");
  s.statusEl = el("div", "editor-status editor2-status");
  s.statusEl.setAttribute("role", "status");
  const listTitle = el("div", "group-title", "Queued edits");
  s.editList = el("ol", "editor-editlist editor2-editlist");
  if (s.combined) host.combinedPanel.appendChild(s.modifiedLabel);
  else s.root.append(s.panel, headRow, s.hint, s.statusEl, listTitle, s.editList);
}

export function mountCanvas(s) {
  const { host, canvas } = s;
  s.canvasParent = canvas.parentNode;
  s.canvasNext = s.canvasParent ? canvas.nextSibling : null;
  s.box = el("div", "editor-mapbox editor2-mapbox");
  s.overlay = document.createElement("canvas");
  s.overlay.className = "editor-preview editor2-preview";
  s.overlay.style.pointerEvents = "auto";
  s.overlay.style.cursor = "crosshair";
  s.wrap = null;
  if (s.combined) {
    if (canvas.parentNode) canvas.parentNode.appendChild(s.overlay);
  } else if (host.container) {
    host.container.appendChild(s.root);
    if (host.skipCanvasWrap && canvas.parentNode) {
      canvas.parentNode.appendChild(s.overlay);
    } else {
      canvas.parentNode.insertBefore(s.box, canvas);
      s.box.appendChild(canvas);
      s.box.appendChild(s.overlay);
    }
  } else {
    s.wrap = el("div", "editor-mapwrap editor2-mapwrap");
    canvas.parentNode.insertBefore(s.wrap, canvas);
    s.wrap.append(s.root, s.box);
    s.box.appendChild(canvas);
    s.box.appendChild(s.overlay);
  }
}

