// Editor panel for the slice-1 world editor: the tool rail, option sections, edit list,
// and parent-vs-branch compare stats, built into the DOM the overlay draws over.
import { el, TOOLS, refreshBrushButtons, setHint, setStatus, setTool, queueEdit, undo, redo, replayStats } from "./editor_state.js";
import { BRUSH_SIZES, EDIT_KINDS, ablationEdit, describeEdit } from "./edits.js";
import { describeEdit2 } from "./edits2.js";
import { drawPreview } from "./editor_overlay.js";
import { applyEdits } from "./editor_apply.js";

function panelSection(s, title) {
  const box = el("div", "editor-section");
  box.appendChild(el("div", "group-title", title));
  s.panel.appendChild(box);
  return box;
}

function compareColumn(s, title) {
  const col = el("div", "editor-compare-col");
  col.appendChild(el("div", "group-title", title));
  const kv = el("div", "kv editor-compare-kv");
  const foodVal = el("div", "", "-");
  const aliveVal = el("div", "", "-");
  kv.append(el("div", "", "Food eaten"), foodVal, el("div", "", "Alive"), aliveVal);
  col.appendChild(kv);
  s.compareEl.appendChild(col);
  return { foodVal, aliveVal };
}

export function buildEditorDom(s) {
  s.root = el("div", "editor");
  s.panel = el("div", "editor-panel");
  buildToolsRail(s);
  buildBrushSection(s);
  buildFoodSection(s);
  buildAgentSection(s);
  buildAblationSection(s);
  buildBranchSection(s);
  buildCompareSection(s);
  buildCompareSectionB(s);
  buildPanelTail(s);
  mountCanvasBox(s);
}

export function buildToolsRail(s) {
  const { host } = s;
  s.toolsEl = el("div", "editor-tools");
  s.toolsEl.setAttribute("role", "toolbar");
  s.toolsEl.setAttribute("aria-label", "World editor tools");
  s.toolButtons = new Map();
  TOOLS.forEach((t, i) => {
    const btn = el("button", "editor-tool", `${i + 1} ${t.short}`);
    btn.type = "button";
    btn.setAttribute("aria-pressed", "false");
    btn.title = `${t.label}: ${t.hint} (key ${i + 1})`;
    btn.dataset.tool = t.id;
    btn.onclick = () => setTool(s, t.id);
    s.toolButtons.set(t.id, btn);
    s.toolsEl.appendChild(btn);
  });
  s.root.appendChild(s.toolsEl);
}

export function buildBrushSection(s) {
  const { announce } = s;
  s.brushSection = panelSection(s, "Brush");
  const brushRow = el("div", "row");
  brushRow.appendChild(el("span", "muted", "size"));
  s.brushButtons = BRUSH_SIZES.map((size) => {
    const btn = el("button", "small editor-brush", String(size));
    btn.type = "button";
    btn.title = `Brush size ${size}`;
    btn.onclick = () => {
      s.brushIndex = BRUSH_SIZES.indexOf(size);
      refreshBrushButtons(s);
      drawPreview(s);
    };
    brushRow.appendChild(btn);
    return btn;
  });
  s.brushSection.appendChild(brushRow);
}

export function buildFoodSection(s) {
  s.foodSection = panelSection(s, "Food brush");
  const amountRow = el("div", "row");
  const amountLabel = el("label", "muted", "amount per cell");
  s.amountInput = document.createElement("input");
  s.amountInput.type = "number";
  s.amountInput.value = "5";
  s.amountInput.step = "any";
  s.amountInput.title = "Food added per cell (a negative amount removes food; a cell holds at most 64)";
  s.amountInput.className = "editor-num";
  amountRow.append(amountLabel, s.amountInput);
  s.foodSection.appendChild(amountRow);
}

export function buildAgentSection(s) {
  s.agentSection = panelSection(s, "Agent tool");
  s.energyRow = el("div", "row");
  s.energyInput = document.createElement("input");
  s.energyInput.type = "number";
  s.energyInput.value = "50";
  s.energyInput.min = "0";
  s.energyInput.step = "any";
  s.energyInput.className = "editor-num";
  s.energyInput.title = "Energy for the set-energy tool (0 deletes the agent)";
  s.energyRow.append(el("span", "muted", "set energy to"), s.energyInput);
  s.rankRow = el("div", "row");
  s.rankInput = document.createElement("input");
  s.rankInput.type = "number";
  s.rankInput.value = "0";
  s.rankInput.min = "0";
  s.rankInput.step = "1";
  s.rankInput.className = "editor-num";
  s.rankInput.title = "Genome rank in this run for an added agent (0 = best)";
  s.addEnergyInput = document.createElement("input");
  s.addEnergyInput.type = "number";
  s.addEnergyInput.min = "0";
  s.addEnergyInput.step = "any";
  s.addEnergyInput.className = "editor-num";
  s.addEnergyInput.placeholder = "default";
  s.addEnergyInput.title = "Starting energy for an added agent (empty = the arena default)";
  s.rankRow.append(el("span", "muted", "add genome rank"), s.rankInput, el("span", "muted", "energy"), s.addEnergyInput);
  s.agentSection.append(s.energyRow, s.rankRow);
}

export function buildAblationSection(s) {
  const { announce } = s;
  s.ablationSection = panelSection(s, "Ablation");
  s.ablationSection.dataset.panel = "ablation";
  const messagesRow = el("div", "row");
  s.messagesSel = document.createElement("select");
  for (const mode of ["off", "zero", "shuffle"]) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = mode === "off" ? "messages off (normal)" : `messages ${mode}`;
    s.messagesSel.appendChild(opt);
  }
  s.messagesSel.title = "Received messages from this step: zero them, shuffle them, or leave them";
  messagesRow.append(el("span", "muted", "received messages"), s.messagesSel);
  const hormonesLabel = el("label", "editor-check");
  s.hormonesInput = document.createElement("input");
  s.hormonesInput.type = "checkbox";
  hormonesLabel.append(s.hormonesInput, document.createTextNode("hormones off"));
  const plasticityLabel = el("label", "editor-check");
  s.plasticityInput = document.createElement("input");
  s.plasticityInput.type = "checkbox";
  plasticityLabel.append(s.plasticityInput, document.createTextNode("plasticity off"));
  const queueAblationBtn = el("button", "", "Queue ablation edit");
  queueAblationBtn.type = "button";
  queueAblationBtn.onclick = () => {
    queueEdit(s, ablationEdit(s.stepNow(), {
      messages: s.messagesSel.value,
      hormones: s.hormonesInput.checked,
      plasticity: s.plasticityInput.checked,
    }));
  };
  const ablationChecksRow = el("div", "row editor-ablation-checks");
  ablationChecksRow.append(hormonesLabel, plasticityLabel, queueAblationBtn);
  s.ablationSection.append(messagesRow, ablationChecksRow);
}

export function buildBranchSection(s) {
  const { announce, host } = s;
  const branchSection = panelSection(s, "Branch");
  const seedRow = el("div", "row");
  s.seedInput = document.createElement("input");
  s.seedInput.type = "number";
  s.seedInput.min = "0";
  s.seedInput.step = "1";
  s.seedInput.className = "editor-num";
  s.seedInput.title = "Seed for a new branch: the same seed and edits replay the same branch";
  const hostSeed = host.getSeed ? host.getSeed() : ((s.replay() && s.replay().meta && s.replay().meta.seed) ?? 0);
  s.seedInput.value = String(Number.isInteger(hostSeed) ? hostSeed : 0);
  seedRow.append(el("span", "muted", "branch seed"), s.seedInput);
  s.undoBtn = el("button", "", "Undo");
  s.undoBtn.type = "button";
  s.undoBtn.title = "Undo the last unapplied edit (Ctrl+Z)";
  s.undoBtn.onclick = () => undo(s);
  s.redoBtn = el("button", "", "Redo");
  s.redoBtn.type = "button";
  s.redoBtn.title = "Redo an undone edit (Ctrl+Shift+Z)";
  s.redoBtn.onclick = () => redo(s);
  s.applyBtn = el("button", "primary", "Apply edits");
  s.applyBtn.type = "button";
  s.applyBtn.title = "Send the queued edits: create a branch, or re-run the current branch with them";
  s.applyBtn.onclick = () => {
    applyEdits(s).catch((e) => announce(e.message, true));
  };
  const branchActionsRow = el("div", "row editor-branch-actions");
  branchActionsRow.append(s.undoBtn, s.redoBtn, s.applyBtn);
  branchSection.append(seedRow, branchActionsRow);
}

export function buildCompareSection(s) {
  s.compareSection = panelSection(s, "Parent vs branch");
  s.compareSection.hidden = true;
  s.compareEl = el("div", "editor-compare");
}

function buildCompareSectionB(s) {
  s.parentStats = compareColumn(s, "Parent");
  s.branchStats = compareColumn(s, "Branch");
  s.compareSection.appendChild(s.compareEl);
}

export function buildPanelTail(s) {
  s.branchInfo = el("div", "muted editor-branch-info");
  s.hint = el("div", "muted editor-hint");
  s.statusEl = el("div", "editor-status");
  s.statusEl.setAttribute("role", "status");
  const listTitle = el("div", "group-title", "Queued edits");
  s.editList = el("ol", "editor-editlist");
  s.root.append(s.panel, s.branchInfo, s.hint, s.statusEl, listTitle, s.editList);
}

export function mountCanvasBox(s) {
  const { host, canvas } = s;
  s.box = el("div", "editor-mapbox");
  s.overlay = document.createElement("canvas");
  s.overlay.className = "editor-preview";
  s.overlay.style.pointerEvents = "none";
  s.box.appendChild(s.overlay);
  s.wrap = null;
  if (host.container) {
    host.container.appendChild(s.root);
    canvas.parentNode.insertBefore(s.box, canvas);
    s.box.appendChild(canvas);
    s.box.appendChild(s.overlay);
  } else {
    s.wrap = el("div", "editor-mapwrap");
    canvas.parentNode.insertBefore(s.wrap, canvas);
    s.wrap.append(s.root, s.box);
    s.box.appendChild(canvas);
    s.box.appendChild(s.overlay);
  }
}

export function refresh(s) {
  const { editList, queue, undoBtn, redoBtn, applyBtn, branchInfo, host } = s;
  s.editList.replaceChildren();
  queue.edits.forEach((edit, i) => {
    const row = el("li", "editor-editrow");
    const describe = EDIT_KINDS.includes(edit.kind) ? describeEdit : describeEdit2;
    row.appendChild(el("span", "editor-edittext", describe(edit)));
    const del = el("button", "small danger", "Delete");
    del.type = "button";
    del.title = "Delete this unapplied edit";
    del.onclick = () => {
      queue.removeAt(i);
      setStatus(s, "Deleted a queued edit.");
      refresh(s);
      drawPreview(s);
    };
    row.appendChild(del);
    s.editList.appendChild(row);
  });
  if (!queue.length) {
    s.editList.appendChild(el("li", "muted", "No edits queued. Paint, click an agent, or queue an ablation."));
  }
  s.undoBtn.disabled = !queue.canUndo;
  s.redoBtn.disabled = !queue.canRedo;
  s.applyBtn.disabled = s.applying || !queue.length;
  s.applyBtn.textContent = s.applying ? "Applying..." : (queue.length ? `Apply edits (${queue.length})` : "Apply edits");
  refreshCompare(s);
  if (!s.currentBranchId) s.branchInfo.textContent = host.replayName && host.replayName()
    ? "Edits will branch from the current replay when applied."
    : "Load a replay to branch from it.";
  if (host.onQueueChange) host.onQueueChange();
}

export function showBranch(s, state) {
  const { branchInfo } = s;
  if (!state) return;
  const bits = [`branch ${state.id || s.currentBranchId}`];
  if (state.parent) bits.push(`from ${state.parent}`);
  if (state.start_step !== null && state.start_step !== undefined) bits.push(`starts step ${state.start_step}`);
  if (state.seed !== null && state.seed !== undefined) bits.push(`seed ${state.seed}`);
  if (Array.isArray(state.edits)) bits.push(`${state.edits.length} edits applied`);
  s.branchInfo.textContent = bits.join(" · ");
}

export function refreshCompare(s) {
  const { compareSection, parentStats, branchStats } = s;
  const branchReplay = s.replay();
  const show = Boolean(
    s.currentBranchId && s.parentReplay && branchReplay && s.parentReplay !== branchReplay,
  );
  s.compareSection.hidden = !show;
  if (!show) return;
  const step = s.stepNow();
  const parent = replayStats(s.parentReplay, step);
  const branch = replayStats(branchReplay, step);
  if (parent) {
    s.parentStats.foodVal.textContent = parent.food;
    s.parentStats.aliveVal.textContent = parent.alive;
  }
  if (branch) {
    s.branchStats.foodVal.textContent = branch.food;
    s.branchStats.aliveVal.textContent = branch.alive;
  }
}

