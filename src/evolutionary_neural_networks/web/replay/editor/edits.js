// Pure edit builders, validation, and the undoable edit queue for the world editor
// (ADR 0008 section 6, slice 1). No DOM here: editor.js owns the page, this module owns the
// edit objects that go to the branch API, so the shapes stay testable on their own.
//
// Backend contract (dashboard/replays.py + bench/edits.py, slice 1):
//   POST /api/runs/{run}/replays/{name}/branch   {step, seed, edits?} -> {id}
//   POST /api/runs/{run}/branches/{id}/control  {action: "apply_edits", edits: [...]} -> {id, state}
//   GET  /api/runs/{run}/branches/{id}/state    {meta, arrays, edits, parent, start_step, seed}
// Edit kinds: food, erase, agent_move, agent_delete, agent_energy, agent_add, ablation.

export const EDIT_KINDS = ["food", "erase", "agent_move", "agent_delete", "agent_energy", "agent_add", "ablation"];

export const BRUSH_SIZES = [1, 3, 5];

// Cells of a square brush centred on (cx, cy), clipped to the map (the backend rejects
// out-of-range cells, so the editor never sends them). Returned in [x, y] cell units.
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

export function foodEdit(step, cells, amount) {
  return { step, kind: "food", cells: cells.map(([x, y]) => [x, y]), amount };
}

export function eraseEdit(step, cells) {
  return { step, kind: "erase", cells: cells.map(([x, y]) => [x, y]) };
}

export function agentMoveEdit(step, agent, cell) {
  return { step, kind: "agent_move", agent, cell: [cell[0], cell[1]] };
}

export function agentDeleteEdit(step, agent) {
  return { step, kind: "agent_delete", agent };
}

export function agentEnergyEdit(step, agent, energy) {
  return { step, kind: "agent_energy", agent, energy };
}

export function agentAddEdit(step, cell, rank, energy) {
  const edit = { step, kind: "agent_add", cell: [cell[0], cell[1]], rank };
  if (energy !== null && energy !== undefined && energy !== "") edit.energy = Number(energy);
  return edit;
}

// Ablation switches from this step: messages "off" | "zero" | "shuffle", and the
// hormones/plasticity off-switches (only true values are sent).
export function ablationEdit(step, { messages = "off", hormones = false, plasticity = false } = {}) {
  const edit = { step, kind: "ablation", messages };
  if (hormones) edit.hormones = true;
  if (plasticity) edit.plasticity = true;
  return edit;
}

// Mirrors bench/edits.validate_edit (without map bounds when w/h are 0): an error string,
// or null when the edit is sendable. The server validates again; this only fails fast in the page.
export function validateEdit(edit, mapW = 0, mapH = 0) {
  if (!edit || typeof edit !== "object") return "an edit must be an object";
  if (!EDIT_KINDS.includes(edit.kind)) return `unknown edit kind ${String(edit.kind)}`;
  if (!Number.isInteger(edit.step) || edit.step < 0) return "edit step must be a whole number, 0 or more";
  const inMap = ([x, y]) =>
    Number.isInteger(x) && Number.isInteger(y)
    && (!mapW || (x >= 0 && y >= 0 && x < mapW && y < mapH));
  const cellsOk = (cells) => Array.isArray(cells) && cells.length > 0
    && cells.every((c) => Array.isArray(c) && c.length === 2 && inMap(c));
  if (edit.kind === "food") {
    if (!cellsOk(edit.cells)) return "food edits need cells inside the map";
    if (typeof edit.amount !== "number" || !Number.isFinite(edit.amount)) return "food edits need a numeric amount";
  } else if (edit.kind === "erase") {
    if (!cellsOk(edit.cells)) return "erase edits need cells inside the map";
  } else if (edit.kind === "agent_move") {
    if (!Number.isInteger(edit.agent) || edit.agent < 0) return "agent_move needs an agent number";
    if (!cellsOk([edit.cell])) return "agent_move needs a cell inside the map";
  } else if (edit.kind === "agent_delete") {
    if (!Number.isInteger(edit.agent) || edit.agent < 0) return "agent_delete needs an agent number";
  } else if (edit.kind === "agent_energy") {
    if (!Number.isInteger(edit.agent) || edit.agent < 0) return "agent_energy needs an agent number";
    if (typeof edit.energy !== "number" || !Number.isFinite(edit.energy)) return "agent_energy needs a numeric energy";
  } else if (edit.kind === "agent_add") {
    if (!cellsOk([edit.cell])) return "agent_add needs a cell inside the map";
    if (!Number.isInteger(edit.rank) || edit.rank < 0) return "agent_add needs a genome rank, 0 or more";
  } else if (edit.kind === "ablation") {
    if (!["off", "zero", "shuffle"].includes(edit.messages ?? "off")) {
      return "ablation messages must be off, zero, or shuffle";
    }
  }
  return null;
}

// One line for the edit list: what will happen, and at which step.
export function describeEdit(edit) {
  const at = `step ${edit.step}`;
  if (edit.kind === "food") {
    const n = edit.cells.length;
    return `${at}: add ${edit.amount} food to ${n} cell${n === 1 ? "" : "s"}`;
  }
  if (edit.kind === "erase") {
    const n = edit.cells.length;
    return `${at}: erase food and poison on ${n} cell${n === 1 ? "" : "s"}`;
  }
  if (edit.kind === "agent_move") return `${at}: move agent ${edit.agent} to cell [${edit.cell[0]}, ${edit.cell[1]}]`;
  if (edit.kind === "agent_delete") return `${at}: delete agent ${edit.agent}`;
  if (edit.kind === "agent_energy") return `${at}: set agent ${edit.agent} energy to ${edit.energy}`;
  if (edit.kind === "agent_add") {
    return `${at}: add agent (genome rank ${edit.rank}) at cell [${edit.cell[0]}, ${edit.cell[1]}]`;
  }
  if (edit.kind === "ablation") {
    const bits = [`messages ${edit.messages ?? "off"}`];
    if (edit.hormones) bits.push("hormones off");
    if (edit.plasticity) bits.push("plasticity off");
    return `${at}: ablation (${bits.join(", ")})`;
  }
  return `${at}: ${String(edit.kind)}`;
}

// The not-yet-applied edits, with undo and redo. Applied edits leave the queue entirely
// (the branch record on the server is their history), so undo never crosses an apply.
export class EditQueue {
  constructor() {
    this.edits = [];
    this.undoStack = [];
    this.redoStack = [];
  }

  get length() {
    return this.edits.length;
  }

  get canUndo() {
    return this.undoStack.length > 0;
  }

  get canRedo() {
    return this.redoStack.length > 0;
  }

  add(edit) {
    this.edits.push(edit);
    this.undoStack.push({ type: "add", edit });
    this.redoStack.length = 0;
    return edit;
  }

  removeAt(index) {
    if (index < 0 || index >= this.edits.length) return null;
    const [edit] = this.edits.splice(index, 1);
    this.undoStack.push({ type: "remove", edit, index });
    this.redoStack.length = 0;
    return edit;
  }

  undo() {
    const op = this.undoStack.pop();
    if (!op) return false;
    if (op.type === "add") {
      const i = this.edits.lastIndexOf(op.edit);
      if (i >= 0) this.edits.splice(i, 1);
    } else {
      this.edits.splice(Math.min(op.index, this.edits.length), 0, op.edit);
    }
    this.redoStack.push(op);
    return true;
  }

  redo() {
    const op = this.redoStack.pop();
    if (!op) return false;
    if (op.type === "add") {
      this.edits.push(op.edit);
    } else {
      const i = this.edits.indexOf(op.edit);
      if (i >= 0) this.edits.splice(i, 1);
    }
    this.undoStack.push(op);
    return true;
  }

  clear() {
    this.edits.length = 0;
    this.undoStack.length = 0;
    this.redoStack.length = 0;
  }

  // The earliest queued step: the branch start step when creating a branch from a replay.
  minStep() {
    return this.edits.reduce((m, e) => Math.min(m, e.step), Infinity);
  }

  toJSON() {
    return this.edits.map((e) => JSON.parse(JSON.stringify(e)));
  }
}
