// The experiment editor: open a saved experiment, and the form for editing, saving, and running one.
import { $, esc, toast } from "./dom.js";
import { api } from "./api.js";
import { state, stopPolling } from "./state.js";
import { go } from "./router.js";
import { renderSidebar, refreshLists } from "./sidebar.js";
import { groupedBenchmarkOptions } from "./replay/editor/benchmark.js";

// Groups show in this order first; any other group in the schema follows in the order it appears.
const GROUP_ORDER = ["Run", "Search", "World", "Benchmark", "Growth"];

// The evolution search options (es/__main__.py) and a synthetic generations field for older backends.
const ES_KEYS = new Set([
  "genomes", "snapshot", "brain", "benchmark", "held_out", "population", "elites", "seeds", "generations",
  "mut_std", "steps", "batch", "bench_every", "bench_seeds", "bench_top", "seed", "mem_fraction",
  "grow_hidden_max", "grow_init_conns", "grow_cost_synapse", "grow_cost_neuron", "grow_cost_hormone",
  "mut_add_conn", "mut_del_conn", "mut_add_neuron", "mut_del_neuron", "grow_crop_vision", "grow_hormones",
  "grow_hormones_phasic", "grow_stdp", "grow_no_lifetime_rigl", "grow_synapse_levels", "grow_synapse_slots",
  "grow_candidates", "grow_retina", "grow_predictive", "speciate_reserve", "group_mode", "crossover_rate",
  "crossover_overlap", "death_penalty", "death_fitness_penalty", "max_energy", "allow_carry", "carry_capacity",
  "carry_move_cost", "reproduce_threshold", "reproduce_cost", "scout_vision_range", "asym_cue_polarity",
]);
const GENERATIONS_FIELD = {
  key: "generations", flag: "--generations", type: "int", default: 200,
  help: "generations to run", choices: null, group: "Run",
};
const isFieldList = (v) => Array.isArray(v) && v.length > 0 && v.every((f) => f && typeof f === "object" && typeof f.key === "string");
export function trainSchemaFrom(payload) {
  if (Array.isArray(payload)) return payload;
  if (payload && typeof payload === "object") {
    for (const [k, v] of Object.entries(payload)) if (/train/i.test(k) && isFieldList(v)) return v;
    for (const v of Object.values(payload)) if (isFieldList(v)) return v;
  }
  return [];
}
export function esSchemaFrom(payload) {
  let picked = null;
  if (payload && typeof payload === "object" && !Array.isArray(payload)) {
    const entries = Object.entries(payload).filter(([, v]) => isFieldList(v));
    picked = entries.find(([k]) => /es|evolution/i.test(k))?.[1]
      || entries.find(([, v]) => v.some((f) => f.key === "generations"))?.[1]
      || entries.find(([k]) => !/train/i.test(k))?.[1]
      || null;
  }
  if (picked && picked.some((f) => f.key === "generations")) return picked;
  const filtered = (picked || []).filter((f) => ES_KEYS.has(f.key));
  const merged = filtered.length > 1 ? filtered : trainSchemaFrom(payload).filter((f) => ES_KEYS.has(f.key));
  return merged.some((f) => f.key === "generations") ? merged : [GENERATIONS_FIELD, ...merged];
}
export async function loadEsSchema() {
  try {
    const payload = await api("/api/options");
    state.optionsPayload = payload;
    return esSchemaFrom(payload);
  } catch {
    return esSchemaFrom(state.schema);
  }
}
function runOptions(detail, schema) {
  const args = detail?.config?.args || {};
  const keys = new Set(schema.map((f) => f.key));
  const options = {};
  for (const [k, v] of Object.entries(args)) {
    if (k === "out" || v === null || v === undefined || v === false) continue;
    if (!keys.has(k)) continue;
    options[k] = v;
  }
  return options;
}
export async function openEsStartForm() {
  const schema = await loadEsSchema();
  openEditor({ name: "es-run", description: "", options: {} }, null, { kind: "es", mode: "start", schema });
}
export async function openEsCloneForm(detail) {
  const schema = await loadEsSchema();
  openEditor(
    { name: `${detail.name}-clone`, description: `Based on ${detail.name}`, options: runOptions(detail, schema) },
    null, { kind: "es", mode: "clone", schema, runName: detail.name },
  );
}
export async function openEsContinueForm(detail) {
  const schema = await loadEsSchema();
  const options = runOptions(detail, schema);
  if (options.generations === undefined) options.generations = GENERATIONS_FIELD.default;
  openEditor(
    { name: detail.name, description: "", options },
    detail.name, { kind: "es", mode: "continue", schema, runName: detail.name, detail },
  );
}
export function openExperiment(name) {
  const e = state.experiments.find((x) => x.name === name);
  if (e) openEditor(structuredClone(e), name);
}
const WIDE_KEYS = new Set(["genomes", "snapshot"]);
const humanLabel = (key) => key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
export function fieldInput(f, value, disabled = false) {
  const id = `f-${f.key}`;
  const shown = value === undefined ? "" : value;
  const prefilled = shown === "" && f.default !== undefined && f.default !== null ? f.default : shown;
  const dis = disabled ? " disabled" : "";
  if (f.type === "bool") return `<input type="checkbox" id="${id}"${value ? " checked" : ""}${dis}>`;
  if (f.choices) {
    // The benchmark field (the evolution search form's benchmark select) groups map:* choices
    // under a "Map benchmarks" optgroup; every other choice field stays a flat option list.
    const options = f.key === "benchmark"
      ? groupedBenchmarkOptions(f.choices, shown)
      : f.choices.map((c) => `<option ${String(c) === String(prefilled) ? "selected" : ""}>${esc(c)}</option>`).join("");
    return `<select id="${id}"${dis}><option value="">default (${esc(f.default)})</option>${options}</select>`;
  }
  const type = f.type === "int" || f.type === "float" ? "number" : "text";
  const step = f.type === "float" ? "any" : "1";
  return `<input id="${id}" type="${type}" step="${step}" value="${esc(prefilled)}"${dis}>`;
}
export function openEditor(exp, originalName, formOpts = {}) {
  const kind = formOpts.kind || "train";
  const mode = formOpts.mode || "edit";
  const isEs = kind === "es";
  const isContinue = isEs && mode === "continue";
  const runName = formOpts.runName || originalName || "";
  const schema = formOpts.schema || (isEs ? esSchemaFrom(state.schema) : trainSchemaFrom(state.schema));
  const title = isContinue ? "Continue run"
    : mode === "clone" ? "Clone as new experiment"
    : isEs ? "New evolution search run"
    : originalName ? "Edit experiment" : "New experiment";
  const primaryLabel = isContinue ? "Continue run" : mode === "clone" ? "Start clone" : isEs ? "Start run" : "Save and run";
  const nameLabel = isContinue ? "Run" : isEs ? "Output name" : "Name";
  const note = isEs
    ? "Fields are prefilled with the search defaults. Hover a field for its meaning. Changed fields are bold."
    : "Fields are prefilled with the trainer defaults. Hover a field for its meaning. Changed fields are bold.";
  stopPolling();
  state.view = { kind: "exp", name: originalName };
  renderSidebar();
  // Only groups that have fields in this schema get a heading (no empty Search/Growth in the trainer form).
  const groups = [...new Set([...GROUP_ORDER, ...schema.map((f) => f.group)])]
    .filter((g) => schema.some((f) => f.group === g));
  const isChanged = (f) => {
    const v = exp.options[f.key];
    return v !== undefined && String(v) !== String(f.default ?? "");
  };
  const normalHtml = `
      <div class="fields" style="margin-top:12px">
        <div class="field"><label for="expName">${esc(nameLabel)}</label><input id="expName" value="${esc(exp.name)}" placeholder="lstm-baseline"></div>
        <div class="field wide"><label for="expDesc">Description</label><input id="expDesc" value="${esc(exp.description)}" placeholder="What this experiment tests"></div>
      </div>
      ${groups.map((g) => `<div class="group-title">${esc(g)}</div><div class="fields">${
        schema.filter((f) => f.group === g).map((f) => `
          <div class="field ${WIDE_KEYS.has(f.key) ? "wide " : ""}${isChanged(f) ? "changed" : ""}" title="${esc(f.help)}">
            <label for="f-${f.key}">${esc(humanLabel(f.key))}${f.flag ? ` <code>${esc(f.flag)}</code>` : ""}</label>${fieldInput(f, exp.options[f.key])}</div>`).join("")
      }</div>`).join("")}
      <p class="muted" style="margin:12px 0 0;font-size:12px">${esc(note)}</p>`;
  // Continue summary: detail.step is the last logged generation count (EsKind.summary: the last
  // row's step = generation + 1), so the next generation is step + 1. The genome file mirrors
  // resume() in dashboard/kinds/es.py, which prefers genomes.npz, then genomes-best.npz.
  const contDetail = formOpts.detail || {};
  const contBasenames = (contDetail.genome_files || []).map((fp) => String(fp).split("/").pop());
  const genomeBasename = contBasenames.find((b) => b === "genomes.npz") || contBasenames.find((b) => b === "genomes-best.npz") || "genomes.npz";
  const nextGen = (Number.isFinite(contDetail.step) ? contDetail.step : 0) + 1;
  const continueHtml = `
      <p id="continueSummary" style="margin:12px 0 0"></p>
      <div class="fields" style="margin-top:12px">
        <div class="field"><label for="f-generations">More generations</label><input id="f-generations" type="number" step="1" min="1" value="100"></div>
      </div>
      <details style="margin-top:12px"><summary>Options (from config.json, fixed)</summary>
        <div class="kv" id="continueOptions" style="margin-top:8px"></div>
      </details>`;
  $("#main").innerHTML = `
    <div class="card">
      <div class="row"><h3 class="grow" style="margin:0">${esc(title)}</h3>
        ${!isEs && originalName ? `<button class="danger" id="delExp">Delete</button>` : ""}
        <button id="saveCopy" ${!isEs && originalName ? "" : "hidden"}>Save as copy</button>
        <button id="saveExp" ${isEs ? "hidden" : ""}>Save</button>
        <button class="primary" id="runExp">${esc(primaryLabel)}</button></div>
      ${isContinue ? continueHtml : normalHtml}
      <div class="row" style="margin-top:12px"><button class="primary" id="runExpEnd">${esc(primaryLabel)}</button></div>
    </div>`;
  if (isContinue) {
    $("#continueSummary").textContent = `Resumes ${runName} at gen ${nextGen} from ${genomeBasename}`;
    const kv = $("#continueOptions");
    for (const [k, v] of Object.entries(exp.options || {})) {
      if (k === "generations") continue;
      const keyEl = document.createElement("div");
      keyEl.textContent = k;
      const valEl = document.createElement("div");
      valEl.textContent = typeof v === "object" ? JSON.stringify(v) : String(v);
      kv.append(keyEl, valEl);
    }
  }
  const read = () => {
    const options = {};
    for (const f of schema) {
      const el = document.getElementById(`f-${f.key}`);
      if (!el) continue;
      if (f.type === "bool") { if (el.checked) options[f.key] = true; continue; }
      if (el.value === "") continue;
      options[f.key] = f.type === "int" || f.type === "float" ? Number(el.value) : el.value;
    }
    return { name: $("#expName").value.trim(), description: $("#expDesc").value.trim(), options };
  };
  $("#main").oninput = (ev) => {
    const field = ev.target.closest(".field");
    if (!field || !ev.target.id.startsWith("f-")) return;
    const f = schema.find((x) => x.key === ev.target.id.slice(2));
    const dflt = f ? f.default : undefined;
    const changed = ev.target.type === "checkbox" ? ev.target.checked !== Boolean(dflt) : ev.target.value !== String(dflt ?? "");
    field.classList.toggle("changed", changed);
  };
  const save = async (asCopy = false) => {
    const e = read();
    if (asCopy && e.name === originalName) e.name = `${e.name}-copy`;
    const saved = await api("/api/experiments/save", { ...e, old_name: asCopy ? null : originalName });
    await refreshLists();
    toast(`Saved ${saved.name}`);
    return saved;
  };
  const saveBtn = $("#saveExp");
  if (saveBtn) saveBtn.onclick = async () => { try { const s = await save(); openExperiment(s.name); } catch (e) { toast(e.message, true); } };
  const copyBtn = $("#saveCopy");
  if (copyBtn) copyBtn.onclick = async () => { try { const s = await save(true); openExperiment(s.name); } catch (e) { toast(e.message, true); } };
  const submitRun = async () => {
    try {
      if (isContinue) {
        const generations = Number(document.getElementById("f-generations")?.value);
        if (!Number.isInteger(generations) || generations < 1) { toast("generations must be a whole number of at least 1", true); return; }
        await api(`/api/runs/${encodeURIComponent(runName)}/resume`, { generations, options: { generations } });
        toast("Continuing from the last genomes");
        await refreshLists();
        go("run", runName);
        return;
      }
      if (isEs) {
        const e = read();
        if (!e.name) { toast("Give the run an output name first", true); return; }
        const { run } = await api("/api/runs/start", { experiment: e.name, name: e.name, kind: "es", options: e.options });
        toast(`Started ${run}`);
        await refreshLists();
        go("run", run);
        return;
      }
      const s = await save();
      const { run } = await api("/api/runs/start", { experiment: s.name, options: s.options });
      toast(`Started ${run}`);
      await refreshLists();
      go("run", run);
    } catch (e) { toast(e.message, true); }
  };
  $("#runExp").onclick = submitRun;
  const runEnd = $("#runExpEnd");
  if (runEnd) runEnd.onclick = submitRun;
  const del = $("#delExp");
  if (del) del.onclick = async () => {
    if (!confirm(`Delete experiment ${originalName}? Its runs stay.`)) return;
    try { await api("/api/experiments/delete", { name: originalName }); await refreshLists(); $("#main").innerHTML = `<div class="empty">Deleted.</div>`; state.view = null; renderSidebar(); }
    catch (e) { toast(e.message, true); }
  };
}
