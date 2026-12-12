// Panels beside the map: the selected agent's numbers and action bars. The brain graph
// panel lives in panel_brain.js and is re-exported here so existing imports keep working.
import { cssVar, seriesColor } from "../dom.js";
import { rgba } from "./map.js";

export { drawBrain } from "./panel_brain.js";

function fmt(v, d = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "–";
  return Number(v).toFixed(d);
}

function barRow(label, value, signed, ink) {
  const row = document.createElement("div");
  row.className = "replay-bar-row";
  const name = document.createElement("span");
  name.className = "replay-bar-name";
  name.textContent = label;
  const track = document.createElement("div");
  track.className = "replay-bar";
  if (signed) {
    const tick = document.createElement("i");
    tick.className = "replay-bar-center";
    track.appendChild(tick);
  }
  const fill = document.createElement("i");
  fill.style.background = ink;
  if (signed) {
    const c = Math.max(-1, Math.min(1, Number(value) || 0));
    fill.style.left = `${c >= 0 ? 50 : 50 + c * 50}%`;
    fill.style.width = `${Math.abs(c) * 50}%`;
  } else {
    const c = Math.max(0, Math.min(1, Number(value) || 0));
    fill.style.left = "0";
    fill.style.width = `${c * 100}%`;
  }
  track.appendChild(fill);
  const val = document.createElement("span");
  val.className = "replay-bar-value";
  val.textContent = fmt(value);
  row.append(name, track, val);
  return row;
}

function stateRow(label, value) {
  const row = document.createElement("div");
  row.className = "replay-state-row";
  const name = document.createElement("span");
  name.className = "replay-state-name";
  name.textContent = label;
  const val = document.createElement("span");
  val.textContent = fmt(value, 3);
  row.append(name, val);
  return row;
}

function subHead(text) {
  const d = document.createElement("div");
  d.className = "replay-panel-sub";
  d.textContent = text;
  return d;
}

function msgStrip(el, data, step, agent, emptyText) {
  el.replaceChildren();
  const vec = data && data[step] ? data[step][agent] : null;
  if (!vec || !vec.length) {
    const p = document.createElement("div");
    p.className = "muted";
    p.textContent = emptyText;
    el.appendChild(p);
    return;
  }
  const strip = document.createElement("div");
  strip.className = "replay-msg-strip";
  const posColor = cssVar("--s0");
  const negColor = cssVar("--s4");
  vec.forEach((vRaw, c) => {
    const v = Number(vRaw) || 0;
    const cellEl = document.createElement("span");
    cellEl.className = "replay-msg-cell";
    cellEl.title = `channel ${c}: ${fmt(v, 3)}`;
    if (v !== 0) cellEl.style.background = rgba(v > 0 ? posColor : negColor, Math.min(1, Math.abs(v)));
    strip.appendChild(cellEl);
  });
  el.appendChild(strip);
}

function agentStatsRows(replay, agent, step, dead, deadSince) {
  return [
    ["Energy", fmt(replay.arrays.energy?.[step]?.[agent])],
    ["Age", fmt(replay.arrays.age?.[step]?.[agent], 0)],
    ["Food eaten", replay.foodKnown === false ? "–"
      : fmt(replay.arrays.foodTotal?.[step]?.[agent], 1)],
    ["Food this step", replay.foodKnown === false ? "–"
      : fmt(replay.arrays.foodEaten?.[step]?.[agent], 1)],
    ["Position", replay.arrays.positions?.[step]?.[agent]
      ? `${fmt(replay.arrays.positions[step][agent][0], 1)}, ${fmt(replay.arrays.positions[step][agent][1], 1)}`
      : "–"],
    ["State", dead ? `dead since step ${deadSince ?? step}` : "alive"],
  ];
}

function renderAgentActions(els, replay, agent, step, ink) {
  els.actions.replaceChildren();
  const names = replay.actionNames;
  const act = replay.arrays.lastAction?.[step]?.[agent] || [];
  if (!act.length) {
    const p = document.createElement("div");
    p.className = "muted";
    p.textContent = "no action recorded";
    els.actions.appendChild(p);
  } else {
    els.actions.appendChild(subHead("Actions"));
    act.forEach((v, i) => {
      const name = names[i] || `action ${i}`;
      if (name === "energy" || name.startsWith("terrain_")) return;
      const signed = /move|message/.test(name) || Number(v) < 0;
      els.actions.appendChild(barRow(name, v, signed, ink));
    });
    els.actions.appendChild(subHead("State"));
    const energy = replay.arrays.energy?.[step]?.[agent] ?? 0;
    els.actions.appendChild(stateRow("energy", energy));
    act.forEach((v, i) => {
      const name = names[i] || `action ${i}`;
      if (name.startsWith("terrain_")) els.actions.appendChild(stateRow(name, v));
    });
  }
}

// els: {title, stats, actions, sent, heard} containers, all filled through textContent.
export function drawAgentPanel(els, replay, agent, step) {
  const ink = seriesColor(agent);
  els.title.textContent = `Agent ${agent}${agent === replay.scout ? " (scout)" : ""}`;
  const aliveRow = replay.arrays.alive?.[step]?.[agent];
  const dead = aliveRow === false;
  let deadSince = null;
  if (dead) {
    for (let t = 0; t < (replay.arrays.alive?.length || 0); t++) {
      if (replay.arrays.alive[t][agent] === false) {
        deadSince = t;
        break;
      }
    }
  }
  els.stats.replaceChildren();
  for (const [k, v] of agentStatsRows(replay, agent, step, dead, deadSince)) {
    const dt = document.createElement("div");
    dt.textContent = k;
    const dd = document.createElement("div");
    dd.textContent = v;
    els.stats.append(dt, dd);
  }
  for (const el of [els.actions, els.sent, els.heard]) {
    el.classList.toggle("replay-dead", dead);
  }
  renderAgentActions(els, replay, agent, step, ink);
  msgStrip(els.sent, replay.arrays.sent, step, agent, "no sent messages recorded");
  msgStrip(els.heard, replay.arrays.heard, step, agent, "no heard messages recorded");
}
