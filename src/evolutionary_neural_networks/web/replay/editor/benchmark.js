// Save-as-benchmark panel (ADR 0008, section 6, step 8): turn a saved map into a map benchmark.
//
// Backend contract (dashboard/routes.py in the step-8 backend branch):
//   POST /api/maps/{name}/benchmark  {source_map?, terrain?, base, rules?}
//     -> {benchmark: "map:<name>-v<N>", committed: false}
//   `name` in the path is the bare map name (no "map:" prefix, no "-v<N>" suffix); the server picks
//   the next free version and writes bench/maps/<name>-v<N>.npz and .json. `committed` is false
//   because the dashboard writes the files but never commits them for the user. `base` must be a
//   plain benchmark (the server rejects a "map:" base), so the base select lists only plain names.
//
// Integration (the replay editor mounts this beside its save-map controls, one call):
//   import { mountSaveAsBenchmark } from "./benchmark.js";
//   mountSaveAsBenchmark(el, { benchmarks, sourceMap, terrain, rules, base, name, onSaved });
// `benchmarks` is the page's benchmark list (strings, or objects with a name); when omitted, the
// list comes from the /api/options schema in page state. `rules` may be an object or a function
// returning the editor's current rule changes. All panel text goes in with textContent.
import { api } from "../../api.js";
import { esc } from "../../dom.js";
import { state } from "../../state.js";

export const MAP_PREFIX = "map:";
export const MAP_GROUP_LABEL = "Map benchmarks";

export function isMapBenchmark(name) {
  return typeof name === "string" && name.startsWith(MAP_PREFIX);
}

export function benchmarkNameOf(choice) {
  if (typeof choice === "string") return choice;
  if (choice && typeof choice === "object") return String(choice.name ?? choice.benchmark ?? choice.value ?? "");
  return choice === null || choice === undefined ? "" : String(choice);
}

// Splits a benchmark list into plain names and map:* names, in list order within each part.
export function splitBenchmarks(list) {
  const plain = [], maps = [];
  for (const choice of list || []) {
    const name = benchmarkNameOf(choice);
    if (!name) continue;
    (isMapBenchmark(name) ? maps : plain).push(name);
  }
  return { plain, maps };
}

// Option HTML for a benchmark select: plain benchmarks as options, map:* entries grouped under a
// "Map benchmarks" optgroup. Values are escaped with esc(), as in editor.js fieldInput.
export function groupedBenchmarkOptions(list, selected) {
  const { plain, maps } = splitBenchmarks(list);
  const opt = (name) =>
    `<option value="${esc(name)}"${String(name) === String(selected ?? "") ? " selected" : ""}>${esc(name)}</option>`;
  const groups = plain.map(opt).join("");
  const mapGroup = maps.length ? `<optgroup label="${esc(MAP_GROUP_LABEL)}">${maps.map(opt).join("")}</optgroup>` : "";
  return groups + mapGroup;
}

// The benchmarks a map may be based on: every non-map name from a page benchmark list.
export function plainBenchmarks(list) {
  return splitBenchmarks(list).plain;
}

// One-line summary of the rule changes a map benchmark carries over its base.
export function rulesSummary(rules) {
  const entries = Object.entries(rules || {});
  if (!entries.length) return "no rule changes";
  return entries.map(([k, v]) => `${k} ${typeof v === "object" ? JSON.stringify(v) : v}`).join(" · ");
}

// The bare map name for the POST path: trims, drops a "map:" prefix and a trailing "-v<N>".
export function normalizeMapName(name) {
  return String(name ?? "").trim().replace(/^map:/, "").replace(/-v[0-9]+$/, "");
}

// Badge text for a saved benchmark, from the backend {benchmark, committed} response.
export function benchmarkBadgeText(result) {
  const benchmark = String(result?.benchmark ?? "");
  if (!benchmark) return "";
  return result.committed === false ? `new benchmark ${benchmark}, not committed` : `new benchmark ${benchmark}`;
}

// The request for POST /api/maps/{name}/benchmark, as a pure value (path plus JSON body).
export function benchmarkRequest(name, { base, rules, sourceMap, terrain } = {}) {
  const body = { base, rules: rules || {} };
  if (terrain !== undefined && terrain !== null) body.terrain = terrain;
  if (sourceMap !== undefined && sourceMap !== null) body.source_map = sourceMap;
  return { path: `/api/maps/${encodeURIComponent(normalizeMapName(name))}/benchmark`, body };
}

// Saves the map as the next version of a map benchmark. `apiFn` is injectable for tests and the
// screenshot harness; it defaults to the dashboard api() wrapper.
export async function saveAsBenchmark(name, opts = {}, apiFn = api) {
  const clean = normalizeMapName(name);
  if (!clean) throw new Error("Give the map a name first");
  if (!opts.base) throw new Error("Choose a base benchmark first");
  const { path, body } = benchmarkRequest(clean, opts);
  return apiFn(path, body);
}

// Benchmark choices already on the page: the benchmark field of the /api/options schema in state,
// or a benchmarks list on the current run detail. Returns [] when neither is present.
export function benchmarksFromPageData() {
  const schema = state?.schema;
  if (Array.isArray(schema)) {
    const field = schema.find((f) => f && f.key === "benchmark" && Array.isArray(f.choices));
    if (field) return field.choices;
  }
  const detail = state?.view?.detail;
  for (const list of [detail?.benchmarks, detail?.config?.benchmarks]) {
    if (Array.isArray(list)) return list;
  }
  return [];
}

// The map terrain hash a run detail provides, under any of the spellings the backend may use.
// Returns "" when the run is not on a map benchmark (or carries no hash).
export function mapHashOf(detail) {
  if (!detail || typeof detail !== "object") return "";
  const candidates = [
    detail.map_hash,
    detail.map_terrain_hash,
    detail.terrain_hash,
    detail.benchmark_hash,
    detail.map?.hash,
    detail.map?.terrain_hash,
    detail.config?.map_hash,
    detail.config?.terrain_hash,
    detail.config?.args?.map_hash,
    detail.config?.args?.map_terrain_hash,
    detail.config?.args?.terrain_hash,
  ];
  for (const value of candidates) {
    if (typeof value === "string" && value) return value;
  }
  return "";
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Mounts the save-as-benchmark panel in `container`. Returns its elements and a setBenchmarks
// refresher. The panel never writes page data with innerHTML: every value goes in as textContent.
export function mountSaveAsBenchmark(container, opts = {}) {
  const prefix = opts.idPrefix || "mapBench";
  const rulesNow = () => (typeof opts.rules === "function" ? opts.rules() : opts.rules);

  const nameInput = document.createElement("input");
  nameInput.id = `${prefix}-name`;
  nameInput.type = "text";
  nameInput.placeholder = "hills";
  if (opts.name) nameInput.value = String(opts.name);

  const baseSelect = document.createElement("select");
  baseSelect.id = `${prefix}-base`;
  const setBenchmarks = (list) => {
    const names = plainBenchmarks(list ?? opts.benchmarks ?? benchmarksFromPageData());
    const wanted = opts.base || baseSelect.value;
    baseSelect.replaceChildren();
    for (const name of names) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      baseSelect.append(option);
    }
    if (wanted && names.includes(String(wanted))) baseSelect.value = String(wanted);
  };
  setBenchmarks(opts.benchmarks);

  const rulesText = el("p", "muted", rulesSummary(rulesNow()));
  rulesText.id = `${prefix}-rules`;
  const badge = el("span", "badge stopped");
  badge.id = `${prefix}-badge`;
  badge.hidden = true;
  const error = el("p", "muted");
  error.id = `${prefix}-error`;
  error.hidden = true;

  const saveButton = el("button", "primary", "Save as benchmark");
  saveButton.type = "button";
  saveButton.onclick = async () => {
    badge.hidden = true;
    error.hidden = true;
    saveButton.disabled = true;
    try {
      const apiFn = opts.apiFn || api;
      const result = await saveAsBenchmark(nameInput.value, {
        base: baseSelect.value,
        rules: rulesNow(),
        sourceMap: opts.sourceMap,
        terrain: opts.terrain,
      }, apiFn);
      badge.textContent = benchmarkBadgeText(result);
      badge.hidden = !badge.textContent;
      if (opts.onSaved) opts.onSaved(result);
    } catch (e) {
      error.textContent = e.message;
      error.hidden = false;
    } finally {
      saveButton.disabled = false;
    }
  };

  const field = (label, control) => {
    const wrap = el("div", "field");
    const lab = el("label", "", label);
    lab.htmlFor = control.id;
    wrap.append(lab, control);
    return wrap;
  };

  const rulesField = el("div", "field");
  const rulesLabel = el("label", "", "Rules");
  rulesLabel.htmlFor = rulesText.id;
  rulesField.append(rulesLabel, rulesText);

  const panel = el("div", "benchmark-panel");
  const fields = el("div", "fields");
  fields.append(field("Benchmark name", nameInput), field("Base benchmark", baseSelect));
  const row = el("div", "row");
  row.append(saveButton, badge);
  panel.append(el("div", "group-title", "Save as benchmark"), fields, rulesField, row, error);
  container.append(panel);
  return { panel, nameInput, baseSelect, rulesText, badge, error, saveButton, setBenchmarks };
}
