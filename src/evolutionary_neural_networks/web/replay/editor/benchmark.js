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

export function formatRuleValue(value) {
  if (value === undefined || value === null) return "—";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

// Rows for the rules kv table (Rule | Base | Map): base values come from `baseRules`, map values
// from the current rule changes. A rule with no known base value shows "—" in the Base column; a
// base rule the map does not change keeps its base value in the Map column.
export function rulesTableRows(baseRules, rules) {
  const base = baseRules || {};
  const current = rules || {};
  const keys = [...Object.keys(base), ...Object.keys(current).filter((k) => !(k in base))];
  return keys.map((key) => ({
    rule: key,
    base: key in base ? formatRuleValue(base[key]) : "—",
    map: formatRuleValue(key in current ? current[key] : base[key]),
  }));
}

export const MAPS_DIR = "src/evolutionary_neural_networks/bench/maps";

// The "<name>-v<N>" stem of a map benchmark ("map:hills-v3" -> "hills-v3").
export function mapBenchmarkStem(name) {
  return String(name ?? "").trim().replace(/^map:/, "");
}

// The two bench/maps files a map benchmark consists of, as project-relative paths.
export function mapFilePaths(benchmark) {
  const stem = mapBenchmarkStem(benchmark);
  return { npz: `${MAPS_DIR}/${stem}.npz`, json: `${MAPS_DIR}/${stem}.json` };
}

// The not-committed warning text for a saved map benchmark (the panel renders the paths as code).
export function uncommittedWarningText(benchmark) {
  const paths = mapFilePaths(benchmark);
  return `⚠ ${benchmark} is not committed — git add ${paths.npz} ${paths.json}`;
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
  // state.schema is the /api/options payload: a field list, or {train: [...], es: [...]}.
  const lists = [];
  if (Array.isArray(schema)) lists.push(schema);
  else if (schema && typeof schema === "object") {
    if (Array.isArray(schema.es)) lists.push(schema.es);
    for (const value of Object.values(schema)) if (Array.isArray(value)) lists.push(value);
  }
  for (const list of lists) {
    const field = list.find((f) => f && f.key === "benchmark" && Array.isArray(f.choices));
    if (field) return field.choices;
  }
  const detail = state?.view?.detail;
  for (const list of [detail?.benchmarks, detail?.config?.benchmarks]) {
    if (Array.isArray(list)) return list;
  }
  return [];
}

// The run's own benchmark name from a run detail, or "" when unknown. The canonical spelling is
// detail.config.args.benchmark (the one the ES run view reads); a comma list yields its first
// entry, and a bare string argument is taken as the name itself.
export function runBenchmarkOf(detail) {
  if (typeof detail === "string") return detail.split(",")[0].trim();
  const candidates = [
    detail?.config?.args?.benchmark,
    detail?.config?.benchmark,
    detail?.benchmark,
    detail?.args?.benchmark,
    detail?.meta?.benchmark,
  ];
  for (const value of candidates) {
    if (Array.isArray(value) && value.length) return runBenchmarkOf(String(value[0]));
    if (typeof value === "string" && value.trim()) return value.split(",")[0].trim();
  }
  return "";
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
    detail.config?.config?.MAP_TERRAIN_HASH,
    detail.config?.config?.terrain_hash,
    detail.config?.config?.map_hash,
    detail.config?.args?.MAP_TERRAIN_HASH,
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
// The Rules section is a kv table (Rule | Base | Map) from opts.baseRules and the current rules;
// after a save with committed === false a warning line under the button names the bench/maps files
// to git add, with the paths as code elements.
export function mountSaveAsBenchmark(container, opts = {}) {
  // Idempotent mount: a review build mounted the editor (and this panel) twice. When the
  // container already holds a panel, hand back its elements instead of adding a second one.
  const existingPanel = container.querySelector?.(".benchmark-panel");
  if (existingPanel) {
    const existingWarning = existingPanel.querySelector(".benchmark-uncommitted");
    return {
      panel: existingPanel,
      nameInput: existingPanel.querySelector("input"),
      baseSelect: existingPanel.querySelector("select"),
      rulesText: existingPanel.querySelector(".benchmark-rules-table"),
      rulesBox: existingPanel.querySelector(".benchmark-rules-table"),
      refreshRules: () => {},
      badge: existingPanel.querySelector(".benchmark-saved"),
      warning: existingWarning,
      uncommitted: existingWarning,
      error: existingPanel.querySelector(".benchmark-error"),
      saveButton: existingPanel.querySelector("button"),
      setBenchmarks: () => {},
    };
  }
  const prefix = opts.idPrefix || "mapBench";
  const rulesNow = () => (typeof opts.rules === "function" ? opts.rules() : opts.rules);
  const baseRulesNow = () =>
    typeof opts.baseRules === "function" ? opts.baseRules(baseSelect.value) : opts.baseRules;

  const nameInput = document.createElement("input");
  nameInput.id = `${prefix}-name`;
  nameInput.type = "text";
  nameInput.placeholder = "hills";
  if (opts.name) nameInput.value = String(opts.name);

  const baseSelect = document.createElement("select");
  baseSelect.id = `${prefix}-base`;
  // Base preselect (blocker: a recruit-v1 run showed coop-v1, the first choice): default to the
  // run's own benchmark, from an explicit base/runBenchmark opt, else the run detail passed in
  // opts.detail, else the page detail. The first choice is the fallback only when the run
  // benchmark is unknown or not a plain benchmark (a map:* name cannot be a base).
  const defaultBase = runBenchmarkOf(opts.base || opts.runBenchmark || opts.detail || state?.view?.detail);
  const setBenchmarks = (list) => {
    const names = plainBenchmarks(list ?? opts.benchmarks ?? benchmarksFromPageData());
    const current = baseSelect.value;
    const wanted = current && names.includes(current) ? current : defaultBase;
    baseSelect.replaceChildren();
    for (const name of names) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      baseSelect.append(option);
    }
    if (wanted && names.includes(String(wanted))) baseSelect.value = String(wanted);
    else if (names.length) baseSelect.value = names[0];
    updateSaveEnabled();
  };

  const rulesBox = el("div", "kv benchmark-rules-table");
  rulesBox.id = `${prefix}-rules`;
  const refreshRules = () => {
    const rows = rulesTableRows(baseRulesNow(), rulesNow());
    rulesBox.replaceChildren();
    for (const head of ["Rule", "Base", "Map"]) {
      rulesBox.append(el("div", "benchmark-rules-head", head));
    }
    if (!rows.length) rulesBox.append(el("div", "", "no rule changes"), el("div", "", "—"), el("div", "", "—"));
    for (const row of rows) {
      rulesBox.append(el("div", "", row.rule), el("div", "", row.base), el("div", "", row.map));
    }
  };

  const badge = el("p", "muted benchmark-saved");
  badge.id = `${prefix}-badge`;
  badge.hidden = true;
  const warning = el("p", "benchmark-uncommitted");
  warning.id = `${prefix}-uncommitted`;
  warning.hidden = true;
  const showUncommitted = (benchmark) => {
    const paths = mapFilePaths(benchmark);
    warning.replaceChildren();
    warning.append(document.createTextNode(`⚠ ${benchmark} is not committed — git add `));
    warning.append(el("code", "", paths.npz), document.createTextNode(" "), el("code", "", paths.json));
    warning.hidden = false;
  };
  const error = el("p", "muted benchmark-error");
  error.id = `${prefix}-error`;
  error.hidden = true;

  const saveButton = el("button", "primary", "Save as benchmark");
  saveButton.type = "button";
  // Save gating (blocker: Save was enabled before anything was set; "hills" is only a placeholder).
  // Enabled only when the name is non-empty, a base is selected, and any configured terrain source
  // resolves to a value. Terrain source follows the existing panel logic in benchmarkRequest: the
  // request sends source_map and terrain only when set, and the backend accepts either one, so a
  // configured source (a value or a function, like opts.rules) must resolve; with no source opt
  // configured, name and base alone gate the button.
  const resolveSourceOpt = (value) => (typeof value === "function" ? value() : value);
  const hasTerrainSource = () => {
    const sourceMap = resolveSourceOpt(opts.sourceMap);
    const terrain = resolveSourceOpt(opts.terrain);
    if (sourceMap === undefined && terrain === undefined) return true;
    const present = (v) => v !== undefined && v !== null && v !== "";
    return present(sourceMap) || present(terrain);
  };
  const updateSaveEnabled = () => {
    const valid = nameInput.value.trim() !== "" && baseSelect.value !== "" && hasTerrainSource();
    saveButton.disabled = !valid;
  };
  saveButton.onclick = async () => {
    badge.hidden = true;
    warning.hidden = true;
    warning.replaceChildren();
    error.hidden = true;
    saveButton.disabled = true;
    try {
      refreshRules();
      const apiFn = opts.apiFn || api;
      const result = await saveAsBenchmark(nameInput.value, {
        base: baseSelect.value,
        rules: rulesNow(),
        sourceMap: resolveSourceOpt(opts.sourceMap),
        terrain: resolveSourceOpt(opts.terrain),
      }, apiFn);
      if (result && result.committed === false && result.benchmark) {
        showUncommitted(String(result.benchmark));
      } else {
        badge.textContent = benchmarkBadgeText(result);
        badge.hidden = !badge.textContent;
      }
      if (opts.onSaved) opts.onSaved(result);
    } catch (e) {
      error.textContent = e.message;
      error.hidden = false;
    } finally {
      updateSaveEnabled();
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
  rulesLabel.htmlFor = rulesBox.id;
  rulesField.append(rulesLabel, rulesBox);

  const panel = el("div", "benchmark-panel");
  const fields = el("div", "fields");
  fields.append(field("Benchmark name", nameInput), field("Base benchmark", baseSelect));
  const row = el("div", "row");
  row.append(saveButton);
  panel.append(el("div", "group-title", "Save as benchmark"), fields, rulesField, row, badge, warning, error);
  container.append(panel);
  nameInput.addEventListener("input", updateSaveEnabled);
  baseSelect.addEventListener("input", updateSaveEnabled);
  baseSelect.addEventListener("change", () => {
    refreshRules();
    updateSaveEnabled();
  });
  setBenchmarks(opts.benchmarks);
  refreshRules();
  updateSaveEnabled();
  return {
    panel, nameInput, baseSelect, rulesText: rulesBox, rulesBox, refreshRules,
    badge, warning, uncommitted: warning, error, saveButton, setBenchmarks,
  };
}
