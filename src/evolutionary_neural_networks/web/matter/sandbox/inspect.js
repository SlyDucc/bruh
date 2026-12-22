// Sandbox inspector: cell fields with neighbor reactions, and agent
// senses with the limited-vision overlay pushed into the 3D ghost.
// All dynamic text goes through textContent; no HTML strings are built.

const REFRESH_MS = 200;

function makeEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fmt(value, digits) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits === undefined ? 2 : digits) : "–";
}

function asCell(entry) {
  if (Array.isArray(entry) && entry.length >= 3) return [entry[0], entry[1], entry[2]];
  if (entry && typeof entry === "object" && "x" in entry) return [entry.x, entry.y, entry.z];
  return null;
}

function normalizeVision(raw) {
  const out = [];
  if (!Array.isArray(raw)) return out;
  for (const entry of raw) {
    const cell = asCell(entry);
    if (cell) out.push(cell);
  }
  return out;
}

function addRow(parent, label, value) {
  parent.appendChild(makeEl("span", "", label));
  parent.appendChild(makeEl("b", "", value));
}

function _inspectorDom(root, ctx) {
  const cellBox = makeEl("div", "stats");
  const reactionHost = makeEl("div", "");
  const agentBox = makeEl("div", "stats");
  root.appendChild(makeEl("div", "muted", "Use the Inspect tool (I) on a cell or an agent."));
  root.appendChild(cellBox);
  root.appendChild(reactionHost);
  const slotRow = makeEl("div", "sb-row");
  const slotInput = document.createElement("input");
  slotInput.type = "number";
  slotInput.min = "0"; slotInput.step = "1"; slotInput.value = "0";
  slotRow.appendChild(makeEl("label", "", "Agent slot "));
  slotRow.appendChild(slotInput);
  const sensesBtn = makeEl("button", "", "View senses");
  slotRow.appendChild(sensesBtn);
  root.appendChild(slotRow);
  root.appendChild(agentBox);
  return { cellBox, reactionHost, agentBox, slotInput, sensesBtn, ctx };
}

function _renderReactions(reactionHost, reactions) {
  reactionHost.replaceChildren();
  if (!reactions.length) return;
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const text of ["Dir", "Neighbor", "Prod self", "Prod neighbor", "Chance", "Temp range", "Now"]) {
    headRow.appendChild(makeEl("th", "", text));
  }
  head.appendChild(headRow);
  table.appendChild(head);
  const body = document.createElement("tbody");
  for (const r of reactions) {
    const row = document.createElement("tr");
    const dir = Array.isArray(r.dir) ? `(${r.dir.join(", ")})` : String(r.dir);
    const cells = [dir, String(r.neighbor_name), String(r.prod_self), String(r.prod_neighbor),
      fmt(r.chance, 2), `${fmt(r.temp_lo, 0)}..${fmt(r.temp_hi, 0)}`, r.eligible_now ? "yes" : "no"];
    for (const text of cells) row.appendChild(makeEl("td", "", text));
    body.appendChild(row);
  }
  table.appendChild(body);
  reactionHost.appendChild(table);
}

async function _inspectCell(s, x, y, z) {
  const cellBox = s.cellBox;
  s.cell = [x, y, z];
  const current = () => s.cell[0] === x && s.cell[1] === y && s.cell[2] === z;
  try {
    const res = await fetch(`/api/cell?x=${x}&y=${y}&z=${z}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "cell request failed");
    if (!current()) return;
    cellBox.replaceChildren();
    addRow(cellBox, "Coordinates", `(${data.x}, ${data.y}, ${data.z})`);
    addRow(cellBox, "Material", `${data.material_name} (id ${data.material})`);
    addRow(cellBox, "State", s.ctx.stateNames[data.state] ?? String(data.state));
    addRow(cellBox, "Temp", `${fmt(data.temp)} °C`);
    addRow(cellBox, "Charge", String(data.charge));
    addRow(cellBox, "Burn", fmt(data.burn));
    addRow(cellBox, "Age", fmt(data.age));
    addRow(cellBox, "Light", fmt(data.light, 3));
    addRow(cellBox, "Odor", fmt(data.odor, 3));
    addRow(cellBox, "Sound", fmt(data.sound, 3));
    _renderReactions(s.reactionHost, Array.isArray(data.reactions) ? data.reactions : []);
  } catch (e) {
    cellBox.replaceChildren(makeEl("span", "err", `inspect failed: ${e}`));
  }
}

async function _inspectAgent(s, slot) {
  const agentBox = s.agentBox;
  s.slot = slot;
  try {
    const res = await fetch(`/api/agent_senses?slot=${slot}`);
    const data = await res.json();
    if (s.slot !== slot || !s.ctx.isOpen()) return;
    if (!res.ok) {
      s.slot = undefined; // The server does not know this slot, so do not ask again.
      throw new Error(data.error || "senses request failed");
    }
    agentBox.replaceChildren();
    addRow(agentBox, "Slot", String(data.slot));
    addRow(agentBox, "Alive", data.alive ? "yes" : "no");
    const pos = asCell(data.pos);
    addRow(agentBox, "Pos", pos ? `(${pos.join(", ")})` : "–");
    addRow(agentBox, "Facing", String(data.facing));
    const aim = asCell(data.aim_pos);
    addRow(agentBox, "Aim", aim ? `(${aim.join(", ")})` : "–");
    const scalar = data.scalar && typeof data.scalar === "object"
      ? Object.entries(data.scalar).map(([k, v]) => `${k}=${fmt(v, 2)}`).join(" · ") : "–";
    addRow(agentBox, "Scalar", scalar);
    const touch = normalizeVision(data.touch_cells);
    addRow(agentBox, "Touch cells", `${touch.length}`);
    if (data.last_action && typeof data.last_action === "object") {
      const acts = Object.entries(data.last_action).map(([k, v]) => `${k}=${String(v)}`).join(" · ");
      addRow(agentBox, "Last action", acts || "–");
    }
    s.ctx.onVision(data.alive ? normalizeVision(data.visible_cells) : null, data.alive ? aim : null);
    if (!data.alive) s.slot = undefined; // Another agent can take the slot, so do not follow it.
  } catch (e) {
    agentBox.replaceChildren(makeEl("span", "err", `senses failed: ${e}`));
  }
}

function _clearAgent(s) {
  s.slot = undefined; // Drops an answer that is still on its way.
  s.agentBox.replaceChildren();
  s.ctx.onVision(null, null);
}

function _onSensesClick(s) {
  const slot = Number(s.slotInput.value);
  if (Number.isInteger(slot) && slot >= 0) _inspectAgent(s, slot);
}

// Read the shown cell and agent again after a world change, but with one request at a time for each.
async function _refresh(s) {
  if (s.refreshing || !s.ctx.isOpen()) return;
  s.refreshing = true;
  await Promise.all([s.cell && _inspectCell(s, ...s.cell), s.slot !== undefined && _inspectAgent(s, s.slot)]);
  setTimeout(() => {
    s.refreshing = false;
    if (s.stale) { s.stale = false; _refresh(s); }
  }, REFRESH_MS);
}

export function createInspector(root, ctx) {
  const s = _inspectorDom(root, ctx);
  s.sensesBtn.addEventListener("click", () => _onSensesClick(s));
  return { inspectCell: (x, y, z) => _inspectCell(s, x, y, z),
    inspectAgent: (slot) => { s.slotInput.value = String(slot); return _inspectAgent(s, slot); },
    clearAgent: () => _clearAgent(s), refresh: () => { s.stale = Boolean(s.refreshing); _refresh(s); } };
}
