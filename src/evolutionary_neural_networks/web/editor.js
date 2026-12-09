// The experiment editor: open a saved experiment, and the form for editing, saving, and running one.
import { $, esc, toast } from "./dom.js";
import { api } from "./api.js";
import { state, stopPolling } from "./state.js";
import { go } from "./router.js";
import { renderSidebar, refreshLists } from "./sidebar.js";

// Groups show in this order first; any other group in the schema follows in the order it appears.
const GROUP_ORDER = ["Run", "World", "Benchmark"];
export function openExperiment(name) {
  const e = state.experiments.find((x) => x.name === name);
  if (e) openEditor(structuredClone(e), name);
}
export function fieldInput(f, value) {
  const id = `f-${f.key}`;
  const shown = value === undefined ? "" : value;
  if (f.type === "bool") return `<input type="checkbox" id="${id}" ${value ? "checked" : ""}>`;
  if (f.choices) {
    return `<select id="${id}"><option value="">default (${esc(f.default)})</option>${f.choices.map((c) => `<option ${String(c) === String(shown) ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
  }
  const type = f.type === "int" || f.type === "float" ? "number" : "text";
  const step = f.type === "float" ? "any" : "1";
  return `<input id="${id}" type="${type}" step="${step}" value="${esc(shown)}" placeholder="${esc(f.default ?? "")}">`;
}
export function openEditor(exp, originalName) {
  stopPolling();
  state.view = { kind: "exp", name: originalName };
  renderSidebar();
  const groups = [...new Set([...GROUP_ORDER, ...state.schema.map((f) => f.group)])];
  $("#main").innerHTML = `
    <div class="card">
      <div class="row"><h3 class="grow" style="margin:0">${originalName ? "Edit experiment" : "New experiment"}</h3>
        ${originalName ? `<button class="danger" id="delExp">Delete</button>` : ""}
        <button id="saveCopy" ${originalName ? "" : "hidden"}>Save as copy</button>
        <button id="saveExp">Save</button>
        <button class="primary" id="runExp">Save and run</button></div>
      <div class="fields" style="margin-top:12px">
        <div class="field"><label for="expName">Name</label><input id="expName" value="${esc(exp.name)}" placeholder="lstm-baseline"></div>
        <div class="field" style="grid-column: span 2"><label for="expDesc">Description</label><input id="expDesc" value="${esc(exp.description)}" placeholder="What this experiment tests"></div>
      </div>
      ${groups.map((g) => `<div class="group-title">${esc(g)}</div><div class="fields">${
        state.schema.filter((f) => f.group === g).map((f) => `
          <div class="field ${exp.options[f.key] !== undefined ? "changed" : ""}" title="${esc(f.help)}">
            <label for="f-${f.key}">${esc(f.key)}</label>${fieldInput(f, exp.options[f.key])}</div>`).join("")
      }</div>`).join("")}
      <p class="muted" style="margin:12px 0 0;font-size:12px">An empty field uses the trainer's default (shown in grey). Hover a field for its meaning. Changed fields are blue.</p>
    </div>`;
  const read = () => {
    const options = {};
    for (const f of state.schema) {
      const el = document.getElementById(`f-${f.key}`);
      if (f.type === "bool") { if (el.checked) options[f.key] = true; continue; }
      if (el.value === "") continue;
      options[f.key] = f.type === "int" || f.type === "float" ? Number(el.value) : el.value;
    }
    return { name: $("#expName").value.trim(), description: $("#expDesc").value.trim(), options };
  };
  $("#main").oninput = (ev) => {
    const field = ev.target.closest(".field");
    if (field && ev.target.id.startsWith("f-")) field.classList.toggle("changed", ev.target.type === "checkbox" ? ev.target.checked : ev.target.value !== "");
  };
  const save = async (asCopy = false) => {
    const e = read();
    if (asCopy && e.name === originalName) e.name = `${e.name}-copy`;
    const saved = await api("/api/experiments/save", { ...e, old_name: asCopy ? null : originalName });
    await refreshLists();
    toast(`Saved ${saved.name}`);
    return saved;
  };
  $("#saveExp").onclick = async () => { try { const s = await save(); openExperiment(s.name); } catch (e) { toast(e.message, true); } };
  $("#saveCopy").onclick = async () => { try { const s = await save(true); openExperiment(s.name); } catch (e) { toast(e.message, true); } };
  $("#runExp").onclick = async () => {
    try {
      const s = await save();
      const { run } = await api("/api/runs/start", { experiment: s.name, options: s.options });
      toast(`Started ${run}`);
      await refreshLists();
      go("run", run);
    } catch (e) { toast(e.message, true); }
  };
  const del = $("#delExp");
  if (del) del.onclick = async () => {
    if (!confirm(`Delete experiment ${originalName}? Its runs stay.`)) return;
    try { await api("/api/experiments/delete", { name: originalName }); await refreshLists(); $("#main").innerHTML = `<div class="empty">Deleted.</div>`; state.view = null; renderSidebar(); }
    catch (e) { toast(e.message, true); }
  };
}
