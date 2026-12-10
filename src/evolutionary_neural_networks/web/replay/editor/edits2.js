// Pure edit builders, validation, and meta readers for the terrain editor (ADR 0008
// section 6, step 7): poison, water, land, patch, predator, and rules edits, plus the
// new-arena starter and save-map request shapes. No DOM here: tools2.js owns the page,
// this module owns the edit objects, so the shapes stay testable on their own.
//
// Final edit shapes (mirroring the slice-1 conventions in edits.js: {step, kind, ...},
// cells as [x, y] pairs, agent_move-style {cell} destinations):
//   poison:         {step, kind: "poison", cells, amount}
//   water:          {step, kind: "water", cells}
//   land:           {step, kind: "land", cells}
//   patch_move:     {step, kind: "patch_move", patch, from: [x, y], cell: [x, y]}  (patch = centre index)
//   patch_add:      {step, kind: "patch_add", cell: [x, y]}
//   patch_delete:   {step, kind: "patch_delete", patch, cell: [x, y]}  (patch = centre index)
//   predator_add:   {step, kind: "predator_add", cell: [x, y]}
//   predator_move:  {step, kind: "predator_move", predator, cell: [x, y]}
//   predator_delete: {step, kind: "predator_delete", predator}
//   rules:          {step, kind: "rules", changes: {key: value, ...}}  (changed keys only, bench/edits.py)
//
// Backend contract (dashboard/routes.py + dashboard/replays.py create_branch0): the step-0
// `map` value is a plain string, "empty", "random", or a saved map name (routes also accept
// the {kind, name?} object, but the string is the canonical shape create_branch0 takes):
//   POST /api/runs/{run}/branches        {seed, map: "empty" | "random" | savedName}
//   POST /api/runs/{run}/maps            {name, step, branch_id: string | null}
// Branch creation and edit application reuse the slice-1 routes:
//   POST /api/runs/{run}/replays/{name}/branch   {step, seed, edits?} -> {id}
//   POST /api/runs/{run}/branches/{id}/control  {action: "apply_edits", edits: [...]} -> {id, state}
//   GET  /api/runs/{run}/branches/{id}/state    {meta, arrays, edits, parent, start_step, seed, modified_rules?}
//
// Meta fields read (all optional, common aliases accepted):
//   meta.flags.FOOD_CUES, meta.flags.FOOD_PATCHES (count), meta.flags.PREDATORS,
//   meta.rules {KEY: current value}, meta.patch_centers [[x, y], ...],
//   meta.predators / meta.predator_count, arrays.predators [t][p][x, y],
//   meta.modified_rules (or a branch record's modified_rules).

export const EDIT2_KINDS = [
  "poison", "water", "land",
  "patch_move", "patch_add", "patch_delete",
  "predator_add", "predator_move", "predator_delete",
  "rules",
];

export function poisonEdit(step, cells, amount) {
  return { step, kind: "poison", cells: cells.map(([x, y]) => [x, y]), amount };
}

export function waterEdit(step, cells) {
  return { step, kind: "water", cells: cells.map(([x, y]) => [x, y]) };
}

export function landEdit(step, cells) {
  return { step, kind: "land", cells: cells.map(([x, y]) => [x, y]) };
}

export function patchMoveEdit(step, patch, cell, from) {
  const edit = { step, kind: "patch_move", patch, cell: [cell[0], cell[1]] };
  if (Array.isArray(from)) edit.from = [from[0], from[1]];
  return edit;
}

export function patchAddEdit(step, cell) {
  return { step, kind: "patch_add", cell: [cell[0], cell[1]] };
}

export function patchDeleteEdit(step, patch, cell) {
  const edit = { step, kind: "patch_delete", patch };
  if (Array.isArray(cell)) edit.cell = [cell[0], cell[1]];
  return edit;
}

// The index (into meta.patch_centers) of the centre nearest a cell, or -1 when none is near.
export function nearestPatchIndex(cell, centres) {
  let best = -1;
  let bestD = Infinity;
  (centres || []).forEach((c, i) => {
    const d = Math.hypot(c[0] - cell[0], c[1] - cell[1]);
    if (d < bestD) { bestD = d; best = i; }
  });
  return bestD <= 2.5 ? best : -1;
}

export function predatorAddEdit(step, cell) {
  return { step, kind: "predator_add", cell: [cell[0], cell[1]] };
}

export function predatorMoveEdit(step, predator, cell) {
  return { step, kind: "predator_move", predator, cell: [cell[0], cell[1]] };
}

export function predatorDeleteEdit(step, predator) {
  return { step, kind: "predator_delete", predator };
}

// The per-step rule keys bench/edits.py accepts mid-branch (RULE_CHANGE_KEYS).
export const RULE_KEYS = ["cue_polarity", "food_spawn_rate", "food_decay", "message_cost"];

// A rules edit carries only keys whose value differs from meta.rules (the current values);
// the caller builds `values` from the panel inputs, this filters unchanged and unknown keys.
// The backend shape is {kind: "rules", changes: {...}} (bench/edits.py _validate_rules).
export function rulesEdit(step, values, currentRules) {
  const changes = {};
  for (const [key, value] of Object.entries(values || {})) {
    if (!currentRules || !(key in currentRules)) continue;
    if (!RULE_KEYS.includes(key)) continue;
    if (currentRules[key] === value) continue;
    changes[key] = value;
  }
  return { step, kind: "rules", changes };
}

// The starter request for a branch at step 0 of a new arena (ADR 0008 section 6). The
// route passes `map` to Replays.create_branch0 as a plain string name, so send exactly
// that: "empty", "random", or the saved map's name.
export function newArenaRequest(seed, mapKind, mapName) {
  return { seed: Number(seed), map: mapKind === "saved" ? String(mapName) : mapKind };
}

// The save-map request: the terrain at the current step of the current branch (or replay).
export function saveMapRequest(name, step, branchId) {
  return { name: String(name), step, branch_id: branchId || null };
}

function metaOf(replay) {
  return (replay && replay.meta) || {};
}

export function flagOf(replay, name, ...aliases) {
  const meta = metaOf(replay);
  const flags = meta.flags && typeof meta.flags === "object" ? meta.flags : {};
  for (const key of [name, ...aliases]) {
    if (flags[key] !== undefined) return flags[key];
    if (meta[key] !== undefined) return meta[key];
  }
  return undefined;
}

// The poison brush shows only in arenas with food cues (meta.flags.FOOD_CUES).
export function hasFoodCues(replay) {
  return flagOf(replay, "FOOD_CUES", "food_cues") === true;
}

// The patch tool shows only when the arena has food patches (FOOD_PATCHES count above 0).
export function hasFoodPatches(replay) {
  const value = flagOf(replay, "FOOD_PATCHES", "food_patches");
  if (typeof value === "number") return value > 0;
  return value === true;
}

// The predator tool shows only when the arena has predators.
export function hasPredators(replay) {
  const flag = flagOf(replay, "PREDATORS", "predators_present", "HAS_PREDATORS");
  if (flag === true) return true;
  if (typeof flag === "number" && flag > 0) return true;
  const meta = metaOf(replay);
  const count = meta.predator_count ?? meta.num_predators ?? meta.predators;
  if (typeof count === "number" && count > 0) return true;
  const rows = replay && replay.arrays && replay.arrays.predators;
  return Array.isArray(rows) && rows.some((row) => Array.isArray(row) && row.length > 0);
}

// Patch centres as [[x, y], ...] in cell units, from meta or a per-step array.
export function patchCenters(replay, step = 0) {
  const meta = metaOf(replay);
  const direct = meta.patch_centers ?? meta.patches ?? meta.food_patches ?? meta.patchCenters;
  if (Array.isArray(direct) && direct.length && Array.isArray(direct[0])) {
    return direct.filter((c) => Array.isArray(c)).map((c) => [c[0], c[1]]);
  }
  const rows = replay && replay.arrays && (replay.arrays.patch_centers ?? replay.arrays.patches);
  if (Array.isArray(rows) && Array.isArray(rows[step])) {
    return rows[step].filter((c) => Array.isArray(c)).map((c) => [c[0], c[1]]);
  }
  return [];
}

// Predator positions at a step, [[x, y], ...] in cell units.
export function predatorPositions(replay, step = 0) {
  const rows = replay && replay.arrays && replay.arrays.predators;
  if (!Array.isArray(rows) || !Array.isArray(rows[step])) return [];
  return rows[step].filter((p) => Array.isArray(p) && p.length >= 2).map((p) => [p[0], p[1]]);
}

// The rule keys the panel may show: the keys present in meta.rules that the branch
// runner accepts per step (RULE_KEYS), in order. Other recorded keys are not editable.
export function ruleKeys(replay) {
  const rules = metaOf(replay).rules;
  return rules && typeof rules === "object"
    ? Object.keys(rules).filter((k) => RULE_KEYS.includes(k))
    : [];
}

export function currentRules(replay) {
  const rules = metaOf(replay).rules;
  return rules && typeof rules === "object" ? rules : {};
}

// True when applied edits change a rule or add water. An edits list is the evidence:
// a rules edit counts only with non-empty changes, so a branch that changed no rule
// never shows the label. Records without an edits list fall back to modified_rules.
export function isModifiedRules(record) {
  if (!record || typeof record !== "object") return false;
  const meta = record.meta && typeof record.meta === "object" ? record.meta : null;
  const edits = Array.isArray(record.edits) ? record.edits
    : (meta && Array.isArray(meta.edits) ? meta.edits : null);
  if (edits) {
    return edits.some((e) => e && (e.kind === "water"
      || (e.kind === "rules" && e.changes && Object.keys(e.changes).length > 0)));
  }
  if (record.modified_rules === true) return true;
  return Boolean(meta && meta.modified_rules === true);
}

export function modifiedRulesLabel(record) {
  return isModifiedRules(record) ? "Modified rules" : "";
}

// Human labels for the rules panel, keyed by the backend rule names in meta.rules.
export const RULE_LABELS = {
  cue_polarity: "Food cue polarity",
  food_spawn_rate: "Food spawn rate (per step)",
  food_decay: "Food decay (per step)",
  message_cost: "Message cost",
};

// Mirrors bench/edits.validate_edit for these kinds (without map bounds when w/h are 0).
export function validateEdit2(edit, mapW = 0, mapH = 0) {
  if (!edit || typeof edit !== "object") return "an edit must be an object";
  if (!EDIT2_KINDS.includes(edit.kind)) return `unknown edit kind ${String(edit.kind)}`;
  if (!Number.isInteger(edit.step) || edit.step < 0) return "edit step must be a whole number, 0 or more";
  const inMap = ([x, y]) => Number.isInteger(x) && Number.isInteger(y)
    && (!mapW || (x >= 0 && y >= 0 && x < mapW && y < mapH));
  const cellOk = (c) => Array.isArray(c) && c.length === 2 && inMap(c);
  const cellsOk = (cells) => Array.isArray(cells) && cells.length > 0 && cells.every(cellOk);
  const numOk = (v) => typeof v === "number" && Number.isFinite(v);
  if (edit.kind === "poison") {
    if (!cellsOk(edit.cells)) return "poison edits need cells inside the map";
    if (!numOk(edit.amount)) return "poison edits need a numeric amount";
  } else if (edit.kind === "water" || edit.kind === "land") {
    if (!cellsOk(edit.cells)) return `${edit.kind} edits need cells inside the map`;
  } else if (edit.kind === "patch_move") {
    if (!Number.isInteger(edit.patch) || edit.patch < 0) return "patch_move needs a patch centre number";
    if (edit.from !== undefined && !cellOk(edit.from)) return "patch_move needs its current centre inside the map";
    if (!cellOk(edit.cell)) return "patch_move needs a destination cell inside the map";
  } else if (edit.kind === "patch_add") {
    if (!cellOk(edit.cell)) return "patch_add needs a cell inside the map";
  } else if (edit.kind === "patch_delete") {
    if (!Number.isInteger(edit.patch) || edit.patch < 0) return "patch_delete needs a patch centre number";
    if (edit.cell !== undefined && !cellOk(edit.cell)) return "patch_delete needs a cell inside the map";
  } else if (edit.kind === "predator_add") {
    if (!cellOk(edit.cell)) return "predator_add needs a cell inside the map";
  } else if (edit.kind === "predator_move") {
    if (!Number.isInteger(edit.predator) || edit.predator < 0) return "predator_move needs a predator number";
    if (!cellOk(edit.cell)) return "predator_move needs a cell inside the map";
  } else if (edit.kind === "predator_delete") {
    if (!Number.isInteger(edit.predator) || edit.predator < 0) return "predator_delete needs a predator number";
  } else if (edit.kind === "rules") {
    const changes = edit.changes;
    if (!changes || typeof changes !== "object" || Object.keys(changes).length === 0) {
      return "rules edits need at least one changed rule";
    }
    for (const [key, value] of Object.entries(changes)) {
      if (!RULE_KEYS.includes(key)) return `unknown rule change ${key}`;
      if (key === "cue_polarity" && value !== 1 && value !== -1) return "cue_polarity must be 1 or -1";
      if (key === "food_spawn_rate" && (!Number.isInteger(value) || value < 0)) {
        return "food_spawn_rate must be a whole number, 0 or more";
      }
      if (key !== "cue_polarity" && key !== "food_spawn_rate" && (!numOk(value) || value < 0)) {
        return `${key} must be a number, 0 or more`;
      }
    }
  }
  return null;
}

// One line for the edit list: what will happen, and at which step.
export function describeEdit2(edit) {
  const at = `step ${edit.step}`;
  if (edit.kind === "poison") {
    return `${at}: add ${edit.amount} poison to ${edit.cells.length} cell${edit.cells.length === 1 ? "" : "s"}`;
  }
  if (edit.kind === "water") return `${at}: make ${edit.cells.length} cell${edit.cells.length === 1 ? "" : "s"} water`;
  if (edit.kind === "land") return `${at}: make ${edit.cells.length} cell${edit.cells.length === 1 ? "" : "s"} land`;
  if (edit.kind === "patch_move") {
    const from = Array.isArray(edit.from) ? ` [${edit.from[0]}, ${edit.from[1]}]` : "";
    return `${at}: move food patch ${edit.patch}${from} to [${edit.cell[0]}, ${edit.cell[1]}]`;
  }
  if (edit.kind === "patch_add") return `${at}: add food patch at [${edit.cell[0]}, ${edit.cell[1]}]`;
  if (edit.kind === "patch_delete") {
    const cell = Array.isArray(edit.cell) ? ` at [${edit.cell[0]}, ${edit.cell[1]}]` : "";
    return `${at}: delete food patch ${edit.patch}${cell}`;
  }
  if (edit.kind === "predator_add") return `${at}: add predator at [${edit.cell[0]}, ${edit.cell[1]}]`;
  if (edit.kind === "predator_move") {
    return `${at}: move predator ${edit.predator} to cell [${edit.cell[0]}, ${edit.cell[1]}]`;
  }
  if (edit.kind === "predator_delete") return `${at}: delete predator ${edit.predator}`;
  if (edit.kind === "rules") {
    const bits = Object.entries(edit.changes || {}).map(([k, v]) => `${k}=${v}`);
    return `${at}: rules (${bits.join(", ")})`;
  }
  return `${at}: ${String(edit.kind)}`;
}

// The not-yet-applied edits, with undo/redo (same semantics as the slice-1 EditQueue).
export class EditQueue2 {
  constructor() {
    this.edits = [];
    this.undoStack = [];
    this.redoStack = [];
  }

  get length() { return this.edits.length; }
  get canUndo() { return this.undoStack.length > 0; }
  get canRedo() { return this.redoStack.length > 0; }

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
    if (op.type === "add") this.edits.push(op.edit);
    else {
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

  minStep() { return this.edits.reduce((m, e) => Math.min(m, e.step), Infinity); }

  toJSON() { return this.edits.map((e) => JSON.parse(JSON.stringify(e))); }
}
