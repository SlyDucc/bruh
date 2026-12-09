// Panels beside the map: the selected agent's numbers and action bars, and its brain graph.
// The brain panel reads meta.brain from the replay payload. Accepted shapes (the backend
// prompt decides the exact one; these cover the natural spellings):
//   {columns: [{key|label, nodes: [...]}], synapses: [{from, to, weight}]}
//   {groups: [...]} / {layers: [...]}        (same entries, in column order)
//   {inputs|hidden|outputs: [...], synapses: [...]}   (nodes are objects or counts)
//   {nodes: [{id, group|column|kind, label}], synapses: [...]}
//   {input_count, hidden_count, output_count, weights: [[w]]}   (target rows x source cols)
//   weights_by_agent: [[[w]]] indexed by agent, when the brain differs per agent
// Node and synapse endpoints may be ids, global indexes, or {group, index} pairs.
// Activity comes from arrays.brain_activity[step][agent], aligned to nodes in column order.
import { cssVar } from "../dom.js";
import { activityForAgent } from "./normalize.js";
import { rgba } from "./map.js";

const COLUMN_KEYS = ["input", "hidden", "output"];
const SVGNS = "http://www.w3.org/2000/svg";
const MAX_EDGES = 4000;

function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function nodeLabel(n, fallback) {
  if (typeof n === "number") return String(n);
  if (n && typeof n === "object") return String(n.label ?? n.name ?? fallback);
  return String(fallback);
}

function countNodes(spec, key, fallbackLabel) {
  // A column may be a node list, a count, or {count|n|size, label}.
  if (Array.isArray(spec)) {
    return spec.map((n, i) => ({
      node: n,
      label: nodeLabel(n, i),
      id: isObj(n) && n.id !== undefined ? n.id : null,
      active: !(isObj(n) && n.active === false),
      group: isObj(n) && typeof (n.group || n.subgroup) === "string" ? n.group || n.subgroup : "",
    }));
  }
  let count = 0;
  if (typeof spec === "number") count = spec;
  else if (isObj(spec)) count = Number(spec.count ?? spec.n ?? spec.size ?? 0) || 0;
  return Array.from({ length: count }, (_, i) => ({
    node: i,
    label: String(i),
    id: null,
    active: true,
    group: key === "input" && fallbackLabel ? fallbackLabel : "",
  }));
}

function columnsFrom(brain) {
  const cols = brain.columns || brain.groups || brain.layers;
  if (Array.isArray(cols) && cols.length) {
    return cols.map((col, ci) => {
      const key = String((isObj(col) && (col.key || col.kind || col.type || col.name || col.label)) || ci);
      const label = String((isObj(col) && (col.label || col.name || col.key)) || key);
      const spec = isObj(col) ? (col.nodes || col.units || col.neurons || []) : col;
      return { key: key.toLowerCase(), label, nodes: countNodes(spec, key.toLowerCase()) };
    });
  }
  const named = [
    ["input", brain.inputs || brain.input],
    ["hidden", brain.hidden || brain.hidden_nodes || brain.hiddens],
    ["output", brain.outputs || brain.output],
  ].filter(([, v]) => v !== undefined);
  if (named.length) {
    return named.map(([key, spec]) => ({ key, label: key, nodes: countNodes(spec, key) }));
  }
  if (Array.isArray(brain.nodes)) {
    const order = [];
    const byKey = new Map();
    for (const n of brain.nodes) {
      const key = String((isObj(n) && (n.group || n.column || n.kind || n.layer)) || "nodes").toLowerCase();
      if (!byKey.has(key)) {
        byKey.set(key, { key, label: key, nodes: [] });
        order.push(key);
      }
      byKey.get(key).nodes.push(n);
    }
    order.sort((a, b) => {
      const ia = COLUMN_KEYS.indexOf(a);
      const ib = COLUMN_KEYS.indexOf(b);
      return (ia < 0 ? 9 : ia) - (ib < 0 ? 9 : ib);
    });
    return order.map((key) => ({ key, label: byKey.get(key).label, nodes: countNodes(byKey.get(key).nodes, key) }));
  }
  const counts = [
    ["input", brain.input_count ?? brain.n_in ?? brain.num_inputs ?? brain.inputs_count],
    ["hidden", brain.hidden_count ?? brain.n_hidden ?? brain.num_hidden ?? brain.hidden_size],
    ["output", brain.output_count ?? brain.n_out ?? brain.num_outputs ?? brain.outputs_count],
  ].filter(([, v]) => typeof v === "number");
  if (counts.length) {
    return counts.map(([key, spec]) => ({ key, label: key, nodes: countNodes(spec, key) }));
  }
  return null;
}

function resolveEndpoint(ep, allNodes, columns) {
  if (ep === null || ep === undefined) return -1;
  if (Array.isArray(ep)) {
    // [column index, node index] or [global index] forms.
    if (ep.length === 2 && typeof ep[0] === "number" && typeof ep[1] === "number") {
      const col = columns[ep[0]];
      if (col) {
        const hit = allNodes.findIndex((n) => n.col === col.key && n.posInCol === ep[1]);
        if (hit >= 0) return hit;
      }
    }
    return resolveEndpoint(ep[0], allNodes, columns);
  }
  if (isObj(ep)) {
    if (ep.id !== undefined) return resolveEndpoint(ep.id, allNodes, columns);
    const idx = ep.index ?? ep.node ?? ep.i;
    const g = String(ep.group ?? ep.column ?? ep.kind ?? ep.layer ?? "").toLowerCase();
    if (typeof idx === "number" && g) {
      const hit = allNodes.findIndex((n) => n.col === g && n.posInCol === idx);
      if (hit >= 0) return hit;
    }
    if (typeof idx === "number") return idx;
    return -1;
  }
  const byId = allNodes.findIndex((n) => n.id !== null && String(n.id) === String(ep));
  if (byId >= 0) return byId;
  const gi = Number(ep);
  return Number.isInteger(gi) && gi >= 0 && gi < allNodes.length ? gi : -1;
}

function synapsesFrom(brain, agent, allNodes, columns) {
  const list = brain.synapses || brain.edges || brain.links || brain.connections || brain.conns;
  const out = [];
  if (Array.isArray(list)) {
    for (const s of list) {
      if (Array.isArray(s)) {
        const from = resolveEndpoint(s[0], allNodes, columns);
        const to = resolveEndpoint(s[1], allNodes, columns);
        const w = s.length > 2 ? Number(s[2]) : 1;
        if (from >= 0 && to >= 0) out.push({ from, to, w: Number.isFinite(w) ? w : 0, listed: s.length > 2 });
      } else if (isObj(s)) {
        if (s.active === false) continue;
        const from = resolveEndpoint(s.from ?? s.source ?? s.src ?? s.pre ?? s.input, allNodes, columns);
        const to = resolveEndpoint(s.to ?? s.target ?? s.dst ?? s.post ?? s.output, allNodes, columns);
        const wRaw = s.weight ?? s.w ?? s.value ?? s.strength;
        const w = wRaw === undefined ? 1 : Number(wRaw);
        if (from >= 0 && to >= 0) out.push({ from, to, w: Number.isFinite(w) ? w : 0, listed: wRaw !== undefined });
      }
    }
    return out;
  }
  let weights = brain.weights || brain.weight_matrix || brain.w;
  if (Array.isArray(brain.weights_by_agent)) weights = brain.weights_by_agent[agent];
  else if (Array.isArray(weights) && Array.isArray(weights[0]) && Array.isArray(weights[0][0])) {
    weights = weights[agent];
  }
  if (Array.isArray(weights)) {
    // Rows are target computational nodes (hidden, then output); columns are all source nodes.
    const compStart = allNodes.findIndex((n) => n.col !== "input");
    weights.forEach((row, r) => {
      if (!Array.isArray(row)) return;
      const to = compStart + r;
      if (to < 0 || to >= allNodes.length) return;
      row.forEach((wRaw, c) => {
        const w = Number(wRaw);
        if (w && c < allNodes.length) out.push({ from: c, to, w, listed: true });
      });
    });
  }
  return out;
}

export function drawBrain(container, note, replay, agent, step) {
  container.replaceChildren();
  if (!replay.brain) {
    note.textContent = "no brain data in replay";
    return;
  }
  const columns = columnsFrom(replay.brain);
  if (!columns || !columns.length) {
    note.textContent = "no brain data in replay";
    return;
  }
  const allNodes = [];
  for (const col of columns) {
    col.nodes.forEach((n, i) => {
      allNodes.push({ ...n, col: col.key, posInCol: i, global: allNodes.length });
    });
  }
  let edges = synapsesFrom(replay.brain, agent, allNodes, columns);
  edges = edges.filter((e) => (e.listed ? e.w !== 0 : true));
  edges = edges.filter((e) => allNodes[e.from].active && allNodes[e.to].active);
  const shownCols = columns
    .map((col) => ({ ...col, nodes: allNodes.filter((n) => n.col === col.key && n.active) }))
    .filter((col) => col.nodes.length);
  if (!shownCols.length) {
    note.textContent = "no brain data in replay";
    return;
  }
  const alive = new Set(shownCols.flatMap((c) => c.nodes.map((n) => n.global)));
  edges = edges.filter((e) => alive.has(e.from) && alive.has(e.to));
  let truncated = 0;
  if (edges.length > MAX_EDGES) {
    edges = [...edges].sort((a, b) => Math.abs(b.w) - Math.abs(a.w)).slice(0, MAX_EDGES);
    truncated = synapsesFrom(replay.brain, agent, allNodes, columns).length - MAX_EDGES;
  }
  edges.sort((a, b) => Math.abs(a.w) - Math.abs(b.w));

  const activity = activityForAgent(replay, step, agent);
  let actMax = 0;
  if (activity) for (const v of activity) actMax = Math.max(actMax, Math.abs(Number(v) || 0));
  const totalNodes = allNodes.length;
  const actFor = (n) => {
    if (!activity) return null;
    if (activity.length === totalNodes) return Number(activity[n.global]) || 0;
    if (activity.length === alive.size) {
      let i = 0;
      for (const g of [...alive].sort((a, b) => a - b)) {
        if (g === n.global) return Number(activity[i]) || 0;
        i++;
      }
    }
    return null;
  };

  const maxCol = Math.max(...shownCols.map((c) => c.nodes.length), 1);
  const colW = 150;
  const rowGap = 26;
  const nodeR = 9;
  const top = 34;
  const width = Math.max(300, shownCols.length * colW);
  const height = top + maxCol * rowGap + 6;
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "replay-brain-svg");
  svg.setAttribute("role", "img");
  const title = document.createElementNS(SVGNS, "title");
  title.textContent = `Brain of agent ${agent} at step ${step}`;
  svg.appendChild(title);

  const posOf = new Map();
  shownCols.forEach((col, ci) => {
    const label = document.createElementNS(SVGNS, "text");
    label.setAttribute("x", ci * colW + colW / 2);
    label.setAttribute("y", 16);
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("class", "replay-brain-label");
    label.textContent = col.label;
    svg.appendChild(label);
    col.nodes.forEach((n, ri) => {
      posOf.set(n.global, { x: ci * colW + colW / 2, y: top + ri * rowGap + nodeR });
    });
  });

  const maxW = edges.reduce((m, e) => Math.max(m, Math.abs(e.w)), 0) || 1;
  const lineColor = cssVar("--line-strong");
  const accent = cssVar("--accent");
  const bad = cssVar("--status-critical");
  for (const e of edges) {
    const a = posOf.get(e.from);
    const b = posOf.get(e.to);
    if (!a || !b) continue;
    const line = document.createElementNS(SVGNS, "line");
    line.setAttribute("x1", a.x);
    line.setAttribute("y1", a.y);
    line.setAttribute("x2", b.x);
    line.setAttribute("y2", b.y);
    line.setAttribute("stroke", e.w < 0 ? bad : accent);
    line.setAttribute("stroke-width", (0.6 + 2.6 * (Math.abs(e.w) / maxW)).toFixed(2));
    line.setAttribute("opacity", (0.15 + 0.7 * (Math.abs(e.w) / maxW)).toFixed(2));
    const t = document.createElementNS(SVGNS, "title");
    t.textContent = `${allNodes[e.from].label} to ${allNodes[e.to].label}: ${e.w.toFixed(3)}`;
    line.appendChild(t);
    svg.appendChild(line);
  }

  for (const col of shownCols) {
    for (const n of col.nodes) {
      const p = posOf.get(n.global);
      const c = document.createElementNS(SVGNS, "circle");
      c.setAttribute("cx", p.x);
      c.setAttribute("cy", p.y);
      c.setAttribute("r", nodeR);
      const a = actFor(n);
      if (a === null || actMax === 0) {
        c.setAttribute("fill", cssVar("--surface-subtle"));
      } else {
        c.setAttribute("fill", rgba(a < 0 ? bad : accent, 0.12 + 0.88 * Math.min(1, Math.abs(a) / actMax)));
      }
      c.setAttribute("stroke", lineColor);
      const t = document.createElementNS(SVGNS, "title");
      t.textContent = a === null ? `${n.label} (${col.label})` : `${n.label} (${col.label}): ${a.toFixed(3)}`;
      c.appendChild(t);
      svg.appendChild(c);
    }
  }
  container.appendChild(svg);
  const parts = [`${alive.size} active nodes`, `${edges.length + truncated} active synapses`];
  if (truncated > 0) parts.push(`showing the ${MAX_EDGES} strongest`);
  if (!activity) parts.push("no activity for this agent at this step");
  else if (actFor(shownCols[0].nodes[0]) === null) parts.push("activity does not line up with the brain nodes");
  note.textContent = parts.join(" · ");
}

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

function energyFull(replay) {
  if (replay.initialEnergy) return replay.initialEnergy * 2;
  if (!replay._energyMax) {
    let m = 0;
    if (replay.arrays.energy) for (const row of replay.arrays.energy) for (const v of row) m = Math.max(m, v);
    replay._energyMax = m || 1;
  }
  return replay._energyMax;
}

// els: {title, stats, actions, sent, heard} containers, all filled through textContent.
export function drawAgentPanel(els, replay, agent, step) {
  const posColor = cssVar("--status-good");
  const negColor = cssVar("--status-critical");
  els.title.textContent = `Agent ${agent}${agent === replay.scout ? " (scout)" : ""}`;
  els.stats.replaceChildren();
  const stats = [
    ["Energy", replay.arrays.energy ? fmt(replay.arrays.energy[step][agent]) : "–"],
    ["Age", fmt(replay.arrays.age[step] ? replay.arrays.age[step][agent] : null, 0)],
    ["Food eaten", replay.foodKnown === false ? "–"
      : fmt(replay.arrays.foodTotal[step] ? replay.arrays.foodTotal[step][agent] : null, 1)],
    ["Food this step", replay.foodKnown === false ? "–"
      : fmt(replay.arrays.foodEaten[step] ? replay.arrays.foodEaten[step][agent] : null, 1)],
    ["Position", replay.arrays.positions[step] && replay.arrays.positions[step][agent]
      ? `${fmt(replay.arrays.positions[step][agent][0], 1)}, ${fmt(replay.arrays.positions[step][agent][1], 1)}`
      : "–"],
    ["State", replay.arrays.alive[step] && replay.arrays.alive[step][agent] === false ? "dead" : "alive"],
  ];
  for (const [k, v] of stats) {
    const dt = document.createElement("div");
    dt.textContent = k;
    const dd = document.createElement("div");
    dd.textContent = v;
    els.stats.append(dt, dd);
  }

  els.actions.replaceChildren();
  const names = replay.actionNames;
  const act = (replay.arrays.lastAction[step] && replay.arrays.lastAction[step][agent]) || [];
  if (!act.length) {
    const p = document.createElement("div");
    p.className = "muted";
    p.textContent = "no action recorded";
    els.actions.appendChild(p);
  } else {
    const energy = replay.arrays.energy ? replay.arrays.energy[step][agent] : 0;
    els.actions.appendChild(barRow(
      "energy", Math.min(1, (Number(energy) || 0) / energyFull(replay)), false, posColor));
    els.actions.lastChild.querySelector(".replay-bar-value").textContent = fmt(energy);
    act.forEach((v, i) => {
      const signed = !(i >= 7);
      els.actions.appendChild(barRow(
        names[i] || `action ${i}`, v, signed, signed && Number(v) < 0 ? negColor : posColor));
    });
  }

  const msgList = (el, data, emptyText) => {
    el.replaceChildren();
    const vec = data && data[step] ? data[step][agent] : null;
    if (!vec || !vec.length) {
      const p = document.createElement("div");
      p.className = "muted";
      p.textContent = emptyText;
      el.appendChild(p);
      return;
    }
    vec.forEach((v, c) => {
      const row = document.createElement("div");
      row.className = "replay-msg-row";
      const name = document.createElement("span");
      name.textContent = `channel ${c}`;
      const val = document.createElement("span");
      val.textContent = fmt(v, 3);
      row.append(name, val);
      el.appendChild(row);
    });
  };
  msgList(els.sent, replay.arrays.sent, "no sent messages recorded");
  msgList(els.heard, replay.arrays.heard, "no heard messages recorded");
}
