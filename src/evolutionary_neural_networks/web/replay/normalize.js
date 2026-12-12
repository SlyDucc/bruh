// Replay payload reader: turns the replay JSON ({meta, arrays}) into the canonical shapes the
// replay view draws. The backend contract (ADR 0008 section 5) is:
//
//   GET /api/runs/{run}/replays/{name}/data -> {meta, arrays}
//   meta:   steps, agents, map [w, h] (or map_size), channels, scout_agent (or scout),
//           VISION_RANGE / vision_range, SCOUT_VISION_RANGE, HEAR_RANGE / hear_range,
//           cell_size, selected_agent, activity_agents, brain (optional, see brain.js)
//   arrays (one row per step, agent slot order):
//           positions [t][a][x, y] in cell units, energy [t][a], alive [t][a],
//           last_action [t][a][k] (or a scalar per agent), sent_msgs [t][a][c],
//           heard_msgs [t][a][c], food_per_cell [t][w*h] in [x][y] order,
//           predator_positions [t][p][x, y], food_eaten [t][a] (per step or cumulative),
//           brain_activity [t][a][k] (or [t][k] for one agent), age [t][a] (optional)
//
// Common alias keys are accepted so the view keeps working if the backend shortens a name.

export const ACTION_NAMES = [
  "x_move", "y_move", "push", "eat", "hit", "reproduce", "message_other",
  "terrain_energy_gain", "terrain_move_cost", "terrain_push_cost", "terrain_reproduce_cost",
];

const ALIASES = {
  positions: ["positions", "position", "pos", "agent_positions", "agent_pos"],
  energy: ["energy", "energies"],
  alive: ["alive", "alive_flags", "is_alive"],
  age: ["age", "ages"],
  lastAction: ["last_action", "last_actions", "action", "actions"],
  sent: ["sent_msgs", "sent_messages", "sent", "self_message", "self_messages", "send_msgs"],
  heard: ["heard_msgs", "heard_messages", "heard", "other_message", "other_messages", "received_msgs"],
  food: ["food_per_cell", "food_grid", "terrain_food", "food"],
  predators: ["predator_positions", "predator_pos", "predators", "bot_positions", "bots"],
  foodEaten: ["food_eaten", "foodEaten", "food_per_agent", "food_gained", "eat", "eats"],
  activity: ["brain_activity", "activity", "brain_activities", "activities"],
};

function pick(obj, names) {
  if (!obj || typeof obj !== "object") return undefined;
  for (const n of names) if (obj[n] !== undefined && obj[n] !== null) return obj[n];
  return undefined;
}

export function pickMeta(meta, names) {
  return pick(meta, names);
}

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function num(v, fallback = 0) {
  return isNum(v) ? v : fallback;
}

function matrix(arr) {
  if (!Array.isArray(arr) || !arr.length) return null;
  const cell = (v) => (typeof v === "boolean" ? v : Array.isArray(v) ? v : num(v));
  return arr.map((row) => (Array.isArray(row) ? row.map(cell) : [cell(row)]));
}

// [t][a][k] tensor, or null when the shape is [t][k] / [t][a] scalars (the caller disambiguates).
function tensor(arr) {
  if (!Array.isArray(arr) || !arr.length) return null;
  const first = arr[0];
  if (!Array.isArray(first) || !first.length || !Array.isArray(first[0])) return null;
  return arr.map((row) => row.map((v) => (Array.isArray(v) ? v.map(num) : [num(v)])));
}

function flattenFood(arr, steps, w, h) {
  if (!Array.isArray(arr) || !arr.length) return null;
  const cells = w * h;
  return arr.slice(0, steps).map((row) => {
    if (!Array.isArray(row)) return new Array(cells).fill(0);
    if (row.length && Array.isArray(row[0])) {
      const flat = [];
      for (const line of row) for (const v of Array.isArray(line) ? line : [line]) flat.push(num(v));
      return flat;
    }
    return row.slice(0, cells).map(num);
  });
}

function deriveAge(alive, steps, agents) {
  const age = [];
  const born = new Array(agents).fill(null);
  for (let t = 0; t < steps; t++) {
    const row = [];
    for (let a = 0; a < agents; a++) {
      const on = alive && alive[t] ? alive[t][a] : t === 0;
      if (on && born[a] === null) born[a] = t;
      if (!on) born[a] = null;
      row.push(born[a] === null ? 0 : t - born[a]);
    }
    age.push(row);
  }
  return age;
}

function looksCumulative(mat, steps, agents) {
  if (!mat) return false;
  for (let a = 0; a < agents; a++) {
    for (let t = 1; t < steps; t++) {
      if (num(mat[t] && mat[t][a]) < num(mat[t - 1] && mat[t - 1][a]) - 1e-9) return false;
    }
  }
  return true;
}

function replayDims(meta, raw) {
  let steps = Math.floor(num(pickMeta(meta, ["steps", "n_steps", "T"]), 0));
  if (!steps && Array.isArray(raw.positions)) steps = raw.positions.length;
  if (!steps && Array.isArray(raw.energy)) steps = raw.energy.length;
  if (!steps && Array.isArray(raw.food)) steps = raw.food.length;
  let agents = Math.floor(num(pickMeta(meta, ["agents", "num_agents", "n_agents", "N"]), 0));
  if (!agents && Array.isArray(raw.positions) && Array.isArray(raw.positions[0])) agents = raw.positions[0].length;
  if (!agents && Array.isArray(raw.energy) && Array.isArray(raw.energy[0])) agents = raw.energy[0].length;
  return { steps: Math.max(0, steps), agents: Math.max(1, agents) };
}

function mapDims(meta, raw) {
  const map = pickMeta(meta, ["map", "map_size_xy", "size_xy"]);
  let mapW = 0;
  let mapH = 0;
  if (Array.isArray(map) && map.length >= 2) {
    mapW = Math.floor(num(map[0]));
    mapH = Math.floor(num(map[1]));
  }
  if (!mapW) {
    const ms = Math.floor(num(pickMeta(meta, ["map_size", "mapsize", "world_size_cells"])));
    mapW = ms;
    mapH = ms;
  }
  if ((!mapW || !mapH) && Array.isArray(raw.food) && Array.isArray(raw.food[0])) {
    if (Array.isArray(raw.food[0][0])) {
      mapW = raw.food[0].length;
      mapH = raw.food[0][0].length;
    } else {
      mapW = Math.round(Math.sqrt(raw.food[0].length));
      mapH = mapW;
    }
  }
  return { mapW, mapH };
}

function normalizePositions(raw, meta, steps, agents, mapW, mapH) {
  const positionsIn = tensor(raw.positions) || [];
  let positions = [];
  for (let t = 0; t < steps; t++) {
    const row = [];
    for (let a = 0; a < agents; a++) {
      const p = positionsIn[t] && positionsIn[t][a] ? positionsIn[t][a] : [0, 0];
      row.push([num(p[0]), num(p[1])]);
    }
    positions.push(row);
  }
  const cellSize = num(pickMeta(meta, ["cell_size", "cellSize"]), 0);
  if (cellSize > 1 && mapW) {
    let mx = 0;
    for (const row of positions) for (const p of row) mx = Math.max(mx, p[0], p[1]);
    if (mx > mapW * 1.5 || mx > mapH * 1.5) {
      positions = positions.map((row) => row.map(([x, y]) => [x / cellSize, y / cellSize]));
    }
  }
  return { positions, cellSize };
}

function padAgentMatrix(mat, steps, agents) {
  return mat ? mat.slice(0, steps).map((row) => Array.from({ length: agents }, (_, a) => num(row[a]))) : null;
}

function normalizeAlive(raw, steps, agents) {
  let alive = matrix(raw.alive);
  if (alive) {
    alive = alive.slice(0, steps).map((row) => Array.from({ length: agents }, (_, a) => !!row[a]));
  } else if (raw.energy) {
    const e = matrix(raw.energy);
    alive = (e || []).slice(0, steps).map((row) => Array.from({ length: agents }, (_, a) => num(row[a]) > 0));
  }
  while (alive && alive.length < steps) alive.push(new Array(agents).fill(true));
  return alive;
}

function normalizeAge(raw, alive, steps, agents) {
  const ageMat = matrix(raw.age);
  return ageMat ? padAgentMatrix(ageMat, steps, agents) : deriveAge(alive, steps, agents);
}

function normalizeLastAction(raw, steps, agents) {
  let lastAction = tensor(raw.lastAction);
  if (!lastAction && Array.isArray(raw.lastAction)) {
    const m = matrix(raw.lastAction);
    const perAgent = !!(m && m.length && Array.isArray(m[0]) && m[0].length === agents);
    lastAction = (m || []).slice(0, steps).map((row) =>
      perAgent ? Array.from({ length: agents }, (_, a) => [num(row[a])]) : [row.map(num)],
    );
  }
  if (!lastAction) lastAction = [];
  while (lastAction.length < steps) lastAction.push(Array.from({ length: agents }, () => []));
  return lastAction;
}

function wrapTensor(arr, steps, agents) {
  let t3 = tensor(arr);
  if (!t3 && Array.isArray(arr) && arr.length && Array.isArray(arr[0]) && !Array.isArray(arr[0][0])) {
    t3 = arr.slice(0, steps).map((row) => [row.map(num)]);
    if (agents > 1 && t3.length && t3[0][0].length === agents) {
      t3 = arr.slice(0, steps).map((row) => Array.from({ length: agents }, (_, a) => [num(row[a])]));
    }
  }
  return t3;
}

function padTensor(t3, steps, agents) {
  if (!t3) return null;
  const out = t3.slice(0, steps).map((row) =>
    Array.from({ length: agents }, (_, a) => (row[a] ? row[a] : [])),
  );
  while (out.length < steps) out.push(Array.from({ length: agents }, () => []));
  return out;
}

function foodTotals(raw, steps, agents) {
  const foodKnown = Array.isArray(raw.foodEaten);
  const foodEaten = padAgentMatrix(matrix(raw.foodEaten), steps, agents);
  const cumulative = looksCumulative(foodEaten, steps, agents);
  const eatPerStep = [];
  const eatTotal = [];
  for (let t = 0; t < steps; t++) {
    const sRow = [];
    const tRow = [];
    for (let a = 0; a < agents; a++) {
      const v = foodEaten ? num(foodEaten[t] && foodEaten[t][a]) : 0;
      const prev = t > 0 && foodEaten ? num(foodEaten[t - 1][a]) : 0;
      sRow.push(cumulative ? (t === 0 ? v : Math.max(0, v - prev)) : v);
      let total = v;
      if (!cumulative) {
        total = 0;
        for (let u = 0; u <= t; u++) total += num(foodEaten && foodEaten[u] && foodEaten[u][a]);
      }
      tRow.push(total);
    }
    eatPerStep.push(sRow);
    eatTotal.push(tRow);
  }
  return { foodKnown, eatPerStep, eatTotal };
}

function eatActionMatrix(lastAction, meta, steps, agents) {
  // The JSON route may omit food_eaten; the eat component of last_action then marks eat steps.
  const actionNamesNow = Array.isArray(meta.action_names) && meta.action_names.length
    ? meta.action_names.map(String) : ACTION_NAMES;
  const eatIdx = Math.max(0, actionNamesNow.indexOf("eat"));
  const eatAction = [];
  for (let t = 0; t < steps; t++) {
    const row = [];
    for (let a = 0; a < agents; a++) {
      const vec = lastAction[t] && lastAction[t][a];
      row.push(vec && vec.length > eatIdx ? num(vec[eatIdx]) : 0);
    }
    eatAction.push(row);
  }
  return eatAction;
}

function activityMatrix(raw, steps) {
  let activity = null;
  const actRaw = raw.activity;
  if (Array.isArray(actRaw) && actRaw.length) {
    if (Array.isArray(actRaw[0]) && actRaw[0].length && !Array.isArray(actRaw[0][0])) {
      activity = actRaw.slice(0, steps).map((row) => [row.map(num)]);
    } else {
      activity = actRaw.slice(0, steps).map((row) =>
        Array.isArray(row) ? row.map((v) => (Array.isArray(v) ? v.map(num) : [num(v)])) : [],
      );
    }
  }
  return activity;
}

function scoutIndexOf(meta, agents) {
  // The scout index comes only from the payload metadata (scout_agent, else scout);
  // absent or out of range means no scout, so consumers draw no ring and no "(scout)".
  const scoutRaw = pickMeta(meta, ["scout_agent", "scout", "scout_index", "scoutIndex"]);
  let scout = null;
  if (isNum(scoutRaw)) scout = Math.floor(scoutRaw);
  else if (scoutRaw && typeof scoutRaw === "object") {
    const idx = scoutRaw.index ?? scoutRaw.agent;
    if (isNum(idx)) scout = Math.floor(idx);
  }
  if (scout !== null && (scout < 0 || scout >= agents)) scout = null;
  return scout;
}

function selectedAgentOf(meta, agents, activityAgentsList) {
  const selRaw = pickMeta(meta, ["selected_agent", "selectedAgent"]);
  let selectedAgent = 0;
  if (isNum(selRaw)) selectedAgent = Math.min(Math.floor(selRaw), Math.max(0, agents - 1));
  else if (activityAgentsList && activityAgentsList.length === 1) selectedAgent = activityAgentsList[0];
  return Math.max(0, selectedAgent);
}

function terrainArrays(meta, arrays, raw, steps, mapW, mapH, sent, heard) {
  let channels = Math.floor(num(pickMeta(meta, ["channels", "n_channels", "message_channels"]), 0));
  if (!channels && sent && sent[0] && sent[0][0]) channels = sent[0][0].length;
  if (!channels && heard && heard[0] && heard[0][0]) channels = heard[0][0].length;
  const food = flattenFood(raw.food, steps, mapW, mapH);
  // Optional final-terrain grids when a recording carries them (water mask, poison amounts).
  const poison = flattenFood(pick(arrays, ["poison", "poison_per_cell", "energy_gain"]), steps, mapW, mapH);
  const water = flattenFood(pick(arrays, ["water", "water_mask", "water_cells"]), steps, mapW, mapH);
  const pred3 = tensor(raw.predators);
  const predators = pred3
    ? pred3.slice(0, steps).map((row) => row.filter((p) => p.length >= 2).map((p) => [num(p[0]), num(p[1])]))
    : [];
  return { channels, food, poison, water, predators };
}

export function normalizeReplay(payload) {
  const root = payload && typeof payload === "object" ? payload : {};
  const meta = pick(root, ["meta", "info", "metadata"]) || {};
  const arrays = pick(root, ["arrays", "data"]) || {};
  const raw = {};
  for (const [key, names] of Object.entries(ALIASES)) raw[key] = pick(arrays, names);
  const { steps, agents } = replayDims(meta, raw);
  const { mapW, mapH } = mapDims(meta, raw);
  const { positions, cellSize } = normalizePositions(raw, meta, steps, agents, mapW, mapH);
  const alive = normalizeAlive(raw, steps, agents);
  const energy = padAgentMatrix(matrix(raw.energy), steps, agents);
  const age = normalizeAge(raw, alive, steps, agents);
  const lastAction = normalizeLastAction(raw, steps, agents);
  const sent = padTensor(wrapTensor(raw.sent, steps, agents), steps, agents);
  const heard = padTensor(wrapTensor(raw.heard, steps, agents), steps, agents);
  const { channels, food, poison, water, predators } = terrainArrays(meta, arrays, raw, steps, mapW, mapH, sent, heard);
  const { foodKnown, eatPerStep, eatTotal } = foodTotals(raw, steps, agents);
  const eatAction = eatActionMatrix(lastAction, meta, steps, agents);
  const activity = activityMatrix(raw, steps);
  const activityAgents = pickMeta(meta, ["activity_agents", "activityAgents"]);
  const activityAgentsList = Array.isArray(activityAgents)
    ? activityAgents.map((v) => Math.floor(num(v))).filter((v) => v >= 0 && v < agents)
    : null;
  const scout = scoutIndexOf(meta, agents);
  const selectedAgent = selectedAgentOf(meta, agents, activityAgentsList);
  const hearRangeRaw = pickMeta(meta, ["HEAR_RANGE", "hear_range", "hearing_range"]);
  const visionRaw = pickMeta(meta, ["VISION_RANGE", "vision_range", "vision"]);
  const scoutVisionRaw = pickMeta(meta, ["SCOUT_VISION_RANGE", "scout_vision_range", "scout_vision"]);

  return {
    meta,
    arrays: {
      positions, energy, alive, age, lastAction, sent, heard, food, predators, poison, water,
      foodEaten: eatPerStep, foodTotal: eatTotal, activity,
      eatAction,
    },
    steps,
    agents,
    channels,
    mapW: mapW || 32,
    mapH: mapH || 32,
    scout,
    hearRange: isNum(hearRangeRaw) && hearRangeRaw > 0 ? hearRangeRaw : null,
    visionRange: isNum(visionRaw) && visionRaw > 0 ? visionRaw : null,
    scoutVisionRange: isNum(scoutVisionRaw) && scoutVisionRaw > 0 ? scoutVisionRaw : null,
    cellSize: cellSize || 1,
    selectedAgent,
    activityAgents: activityAgentsList,
    brain: meta.brain && typeof meta.brain === "object" ? meta.brain : null,
    actionNames: Array.isArray(meta.action_names) && meta.action_names.length
      ? meta.action_names.map(String)
      : ACTION_NAMES,
    foodMax: num(pickMeta(meta, ["food_max", "foodMax"]), 0) || null,
    initialEnergy: num(pickMeta(meta, ["initial_energy", "INITIAL_ENERGY"]), 0) || null,
    foodKnown,
  };
}

export function activityForAgent(replay, t, agent) {
  const act = replay.arrays.activity;
  if (!act || !act[t]) return null;
  const row = act[t];
  if (row[agent]) return row[agent];
  if (replay.activityAgents && replay.activityAgents.length === 1 && row[0]) {
    return replay.activityAgents[0] === agent ? row[0] : null;
  }
  if (!replay.activityAgents && row.length === 1 && replay.agents > 1) {
    return agent === replay.selectedAgent ? row[0] : null;
  }
  return null;
}
