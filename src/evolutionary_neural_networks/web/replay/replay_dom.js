// Replay DOM for an evolution search run: the replay section markup, element and
// state collection for bindReplay, replay-list parsing, and genome list syncing.
import { $, fmtNum } from "../dom.js";
import { loudness } from "./map.js";

const SPEEDS = [2, 8, 20, 60];
export const RUNNING = new Set(["running", "queued", "pending", "recording", "started", "in_progress", "in progress"]);
export const DONE = new Set(["done", "finished", "succeeded", "success", "complete", "completed"]);
export const FAILED = new Set(["failed", "error", "cancelled", "canceled"]);

const REPLAY_HTML = `
  <details class="card replay-card" id="replayCard">
    <summary class="replay-summary"><span class="replay-summary-title">Arena replay</span>
      <span class="muted" id="replayHeadNote"></span></summary>
    <div class="replay-controls row">
      <label class="muted" for="replayGenome">Genome file</label>
      <select id="replayGenome" title="Genome file of this run"></select>
      <label class="muted" for="replayRank">rank</label>
      <input id="replayRank" type="number" min="0" value="0" title="Rank in the file (0 = best)">
      <label class="muted" for="replaySeed">seed</label>
      <input id="replaySeed" type="number" min="0" value="0" title="Benchmark seed of the episode">
      <button class="primary" id="replayRecord">Record replay</button>
      <span class="muted" id="replayJobState"></span>
    </div>
    <div id="replayList" class="replay-list"></div>
    <div id="replayStatus" class="muted">No replay loaded. Record one, or load one from the list.</div>
    <div id="replayBody" hidden>
      <div class="row replay-branch-head">
        <span id="replayBranchName" class="replay-branch-name"></span>
        <span id="replayModifiedRules" class="badge badge-modified" hidden>Modified rules</span>
        <button id="replayCompare" type="button" hidden>Compare with parent</button>
      </div>
      <div class="replay-main">
        <div id="replayEditorHost" class="replay-editor-host"></div>
        <div class="replay-mapcol">
          <canvas id="replayMap" class="replay-map" title="Click an agent to select it"></canvas>
          <div class="food-legend" aria-hidden="true"><span>food</span>
            <i></i><i></i><i></i><i></i><i></i><span>more</span></div>
          <div class="terrain-legend" aria-label="Map legend">
            <span class="terrain-legend-item"><i class="legend-water"></i>water</span>
            <span class="terrain-legend-item"><i class="legend-poison">✕</i>poison</span>
            <span class="terrain-legend-item"><i class="legend-patch"></i>food patch</span>
            <span class="terrain-legend-item"><i class="legend-predator">△</i>predator</span>
            <span class="terrain-legend-item"><i class="legend-agent"></i>agent</span>
          </div>
          <div class="replay-timeline row">
            <button id="replayPlay" type="button">Play</button>
            <label class="muted" for="replaySpeed">speed</label>
            <select id="replaySpeed" title="Steps per second">${SPEEDS.map((s) =>
              `<option value="${s}"${s === 8 ? " selected" : ""}>${s}/s</option>`).join("")}</select>
            <input id="replayScrub" class="grow" type="range" min="0" max="0" value="0" step="1"
              aria-label="Replay step">
            <span id="replayStepLabel"></span>
            <button id="replayBranch" type="button" aria-expanded="false"
              title="Open the world editor over this map to branch from the current step">Branch from step 0</button>
          </div>
          <div id="replayMarks" class="replay-marks" aria-hidden="true"></div>
          <div class="replay-marks-legend muted" aria-hidden="true">
            <span><i class="replay-mark-legend-death"></i>death</span>
            <span><i class="replay-mark-legend-eat"></i>eat</span>
            <span><i class="replay-mark-legend-call"></i>call</span>
          </div>
          <div class="muted replay-hint">Space plays or pauses · left and right arrows step by 1 ·
            shift with arrows steps by 10 · click an agent on the map to select it</div>
          <canvas id="replayRaster" class="replay-raster"
            title="Sent messages per agent and channel; click to jump to a step"></canvas>
          <div id="replayRasterNote" class="muted"></div>
        </div>
        <div class="replay-side">
          <div class="row"><label class="muted" for="replayAgent">Agent</label>
            <select id="replayAgent"></select></div>
          <h4 id="replayAgentTitle"></h4>
          <div id="replayStats" class="kv replay-stats"></div>
          <h4>Actions at this step</h4>
          <div id="replayActions"></div>
          <h4>Sent messages</h4>
          <div id="replaySent"></div>
          <h4>Heard messages</h4>
          <div id="replayHeard"></div>
          <h4>Brain</h4>
          <div id="replayBrain"></div>
          <div id="replayBrainNote" class="muted"></div>
        </div>
      </div>
      <div id="replayCompareHost"></div>
    </div>
  </details>`;

export function replaySection() {
  return REPLAY_HTML;
}

export function collectEls(card) {
  const q = (sel) => card.querySelector(sel);
  const els = {
    card,
    genome: q("#replayGenome"),
    rank: q("#replayRank"),
    seed: q("#replaySeed"),
    record: q("#replayRecord"),
    jobState: q("#replayJobState"),
    list: q("#replayList"),
    status: q("#replayStatus"),
    headNote: q("#replayHeadNote"),
    body: q("#replayBody"),
    map: q("#replayMap"),
    branch: q("#replayBranch"),
    mapContainer: q(".replay-mapcol"),
    play: q("#replayPlay"),
    speed: q("#replaySpeed"),
    scrub: q("#replayScrub"),
    stepLabel: q("#replayStepLabel"),
    marks: q("#replayMarks"),
    raster: q("#replayRaster"),
    rasterNote: q("#replayRasterNote"),
    agentSel: q("#replayAgent"),
    agentTitle: q("#replayAgentTitle"),
    stats: q("#replayStats"),
    actions: q("#replayActions"),
    sent: q("#replaySent"),
    heard: q("#replayHeard"),
    brain: q("#replayBrain"),
    brainNote: q("#replayBrainNote"),
    editorHost: q("#replayEditorHost"),
    mapContainer: q(".replay-mapcol"),
    branch: q("#replayBranch"),
    branchName: q("#replayBranchName"),
    modifiedRules: q("#replayModifiedRules"),
    compareBtn: q("#replayCompare"),
    compareHost: q("#replayCompareHost"),
    main: q(".replay-main"),
  };
  return els;
}

export function createReplayCtx() {
  const ctx = {
    replay: null,
    step: 0,
    stepFloat: 0,
    playing: false,
    raf: 0,
    lastTs: 0,
    selected: 0,
    wantName: "",
    pendingName: "",
    known: new Set(),
    pollTimer: 0,
    resizeTimer: 0,
    name: "",
    branchId: "",
    branchRecord: null,
    parentPayload: null,
    parentName: "",
    editor: null,
  };
  return ctx;
}

export function entryName(e) {
  if (typeof e === "string") return e;
  if (!e || typeof e !== "object") return "";
  return String(e.name ?? e.file ?? e.filename ?? e.path ?? e.id ?? "");
}

export function entryStatus(e) {
  if (!e || typeof e !== "object") return "";
  return String(e.status ?? e.state ?? "");
}

export function parseList(payload) {
  let items = [];
  let jobs = [];
  if (Array.isArray(payload)) items = payload;
  else if (payload && typeof payload === "object") {
    items = payload.replays || payload.files || payload.items || payload.data || [];
    jobs = payload.jobs || [];
    if (!Array.isArray(items)) items = [];
    if (!Array.isArray(jobs)) jobs = [];
    // A single-job poll response ({job: {...}} or {name, status}) counts as both.
    if (payload.job && typeof payload.job === "object") jobs = [payload.job];
    if (!items.length && !jobs.length && entryName(payload)) items = [payload];
  }
  const seen = new Set();
  const replays = [];
  for (const e of items) {
    const name = entryName(e).split("/").pop();
    if (!name || seen.has(name)) continue;
    seen.add(name);
    replays.push({ name, status: entryStatus(e), raw: e });
  }
  return { replays, jobs };
}

export function expectedName(genomeFile, rank, seed) {
  const base = String(genomeFile || "").split("/").pop().replace(/\.npz$/i, "");
  return base ? `${base}-r${rank}-s${seed}.npz` : "";
}

export function syncReplayGenomes(detail) {
  const sel = $("#replayGenome");
  if (!sel || !detail) return;
  const files = Array.isArray(detail.genome_files) ? detail.genome_files : [];
  const key = files.join("|");
  if (sel.dataset.list !== key) {
    const cur = sel.value;
    sel.dataset.list = key;
    sel.replaceChildren();
    for (const f of files) {
      const opt = document.createElement("option");
      opt.value = String(f);
      opt.textContent = String(f).split("/").pop();
      sel.appendChild(opt);
    }
    if (cur && files.includes(cur)) sel.value = cur;
    const btn = $("#replayRecord");
    if (btn) btn.disabled = !files.length;
    if (!files.length) {
      const st = $("#replayStatus");
      if (st && !sel.dataset.touched) {
        st.textContent = "This run has no genome file yet. The search writes genomes.npz while it runs.";
      }
    }
  }
}

export function buildMarks(replay) {
  const marks = [];
  const seen = new Set();
  const add = (t, kind, label) => {
    const key = `${t}:${kind}`;
    if (seen.has(key)) return;
    seen.add(key);
    marks.push({ t, kind, label });
  };
  for (let t = 0; t < replay.steps; t++) {
    for (let a = 0; a < replay.agents; a++) {
      if (t > 0 && replay.arrays.alive[t - 1] && replay.arrays.alive[t - 1][a]
        && replay.arrays.alive[t] && replay.arrays.alive[t][a] === false) {
        add(t, "death", `step ${t}: agent ${a} died`);
      }
      if (replay.foodKnown && replay.arrays.foodEaten[t] && replay.arrays.foodEaten[t][a] > 1e-9) {
        add(t, "eat", `step ${t}: agent ${a} ate`);
      } else if (!replay.foodKnown && replay.arrays.eatAction[t] && replay.arrays.eatAction[t][a] > 0.5) {
        add(t, "eat", `step ${t}: agent ${a} ate (eat action)`);
      }
      const sent = replay.arrays.sent && replay.arrays.sent[t] ? replay.arrays.sent[t][a] : null;
      if (loudness(sent) > 1e-9) add(t, "call", `step ${t}: agent ${a} called`);
    }
  }
  return marks;
}

