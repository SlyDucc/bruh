// The arena replay section of an evolution search run (ADR 0008 section 5): record a replay
// job from a genome file, poll the replay list, load one replay's data once, and play it back
// with the map, timeline, message raster, agent panel, and brain panel beside it.
import { $, fmtNum, seriesColor, toast } from "../dom.js";
import { api } from "../api.js";
import { state } from "../state.js";
import { normalizeReplay } from "./normalize.js";
import { drawMap, sizeCanvas, loudness } from "./map.js";
import { drawRaster, sizeRaster, rasterSource } from "./raster.js";
import { drawBrain, drawAgentPanel } from "./panels.js";
import { mountReplayEditor } from "./editor/mount.js";
import { openBranchCompare } from "./compare-branch.js";
import { isModifiedRules } from "./editor/edits2.js";

const SPEEDS = [2, 8, 20, 60];
const RUNNING = new Set(["running", "queued", "pending", "recording", "started", "in_progress", "in progress"]);
const DONE = new Set(["done", "finished", "succeeded", "success", "complete", "completed"]);
const FAILED = new Set(["failed", "error", "cancelled", "canceled"]);

export function replaySection() {
  return `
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
}

function entryName(e) {
  if (typeof e === "string") return e;
  if (!e || typeof e !== "object") return "";
  return String(e.name ?? e.file ?? e.filename ?? e.path ?? e.id ?? "");
}

function entryStatus(e) {
  if (!e || typeof e !== "object") return "";
  return String(e.status ?? e.state ?? "");
}

function parseList(payload) {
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

function expectedName(genomeFile, rank, seed) {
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

function buildMarks(replay) {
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

export function bindReplay(detail) {
  const card = $("#replayCard");
  if (!card) return;
  const runName = detail.name;
  const encRun = encodeURIComponent(runName);
  const q = (s) => card.querySelector(s);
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
  let editor = null;
  const view = state.view;
  const alive = () => document.contains(card) && (!view || view.name === runName);

  function drawAll() {
    if (!ctx.replay) return;
    const replay = ctx.replay;
    const maxStep = Math.max(0, replay.steps - 1);
    if (ctx.step > maxStep) ctx.step = maxStep;
    if (ctx.step < 0) ctx.step = 0;
    const stepFloat = ctx.playing ? ctx.stepFloat : ctx.step + 1;
    drawMap(els.map, replay, ctx.step, Math.min(stepFloat, ctx.step + 1), ctx.selected);
    drawRaster(els.raster, replay, ctx.step);
    drawAgentPanel(
      { title: els.agentTitle, stats: els.stats, actions: els.actions, sent: els.sent, heard: els.heard },
      replay, ctx.selected, ctx.step,
    );
    drawBrain(els.brain, els.brainNote, replay, ctx.selected, ctx.step);
    els.stepLabel.textContent = `step ${fmtNum(ctx.step)} / ${fmtNum(Math.max(0, replay.steps - 1))}`;
    if (els.branch) els.branch.textContent = `Branch from step ${ctx.step}`;
    if (document.activeElement !== els.scrub) els.scrub.value = String(ctx.step);
  }

  function setStep(n) {
    if (!ctx.replay) return;
    const max = Math.max(0, ctx.replay.steps - 1);
    ctx.step = Math.max(0, Math.min(max, Math.round(n)));
    ctx.stepFloat = ctx.step;
    drawAll();
  }

  function pause() {
    ctx.playing = false;
    if (ctx.raf) cancelAnimationFrame(ctx.raf);
    ctx.raf = 0;
    els.play.textContent = "Play";
    if (ctx.replay) drawAll();
  }

  function play() {
    if (!ctx.replay || ctx.replay.steps < 2) return;
    if (ctx.step >= ctx.replay.steps - 1) setStep(0);
    ctx.playing = true;
    ctx.stepFloat = ctx.step;
    ctx.lastTs = 0;
    els.play.textContent = "Pause";
    const frame = (ts) => {
      if (!ctx.playing || !alive()) {
        ctx.playing = false;
        return;
      }
      if (!ctx.lastTs) ctx.lastTs = ts;
      const dt = (ts - ctx.lastTs) / 1000;
      ctx.lastTs = ts;
      const speed = Number(els.speed.value) || 8;
      ctx.stepFloat = Math.min(ctx.replay.steps - 1, ctx.stepFloat + dt * speed);
      const cur = Math.floor(ctx.stepFloat);
      const changed = cur !== ctx.step;
      ctx.step = cur;
      if (ctx.stepFloat >= ctx.replay.steps - 1) {
        drawAll();
        pause();
        return;
      }
      if (changed) {
        drawAll();
      } else {
        drawMap(els.map, ctx.replay, ctx.step, ctx.stepFloat, ctx.selected);
      }
      ctx.raf = requestAnimationFrame(frame);
    };
    ctx.raf = requestAnimationFrame(frame);
  }

  function togglePlay() {
    if (ctx.playing) pause();
    else play();
  }

  function resize() {
    if (!ctx.replay || !alive()) return;
    sizeCanvas(els.map, ctx.replay);
    sizeRaster(els.raster, ctx.replay);
    drawAll();
  }

  function renderList(parsed) {
    els.list.replaceChildren();
    const runningJobs = parsed.jobs.filter((j) => RUNNING.has(entryStatus(j).toLowerCase()));
    const failed = [...parsed.jobs].reverse().find((j) => entryStatus(j).toLowerCase() === "failed");
    els.jobState.textContent = runningJobs.length
      ? `recording ${entryName(runningJobs[0]) || "a replay"}…`
      : failed
        ? `last recording failed: ${String(failed.error || "unknown error").split("\n").slice(-1)[0]}`
        : "";
    for (const e of parsed.replays) {
      const row = document.createElement("div");
      row.className = "replay-list-row";
      const name = document.createElement("span");
      name.className = "replay-list-name";
      name.textContent = e.name;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "Load";
      if (ctx.name === e.name) btn.hidden = true;
      btn.onclick = () => loadData(e.name).catch((err) => {
        els.status.textContent = err.message;
      });
      if (e.status) {
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = e.status;
        row.append(name, badge, btn);
      } else {
        row.append(name, btn);
      }
      els.list.appendChild(row);
    }
    return runningJobs.length > 0 || parsed.replays.some((e) => RUNNING.has(e.status.toLowerCase()));
  }

  async function loadList() {
    if (!alive()) return false;
    let parsed;
    try {
      parsed = parseList(await api(`/api/runs/${encRun}/replays`));
    } catch (e) {
      els.status.textContent = `Replay list is not available yet (${e.message}).`;
      return false;
    }
    if (!alive()) return false;
    const wasKnown = new Set(ctx.known);
    for (const e of parsed.replays) ctx.known.add(e.name);
    const busy = renderList(parsed);
    // Re-record race: while a recording for pendingName runs, a file with that name on
    // disk is still the old recording, so never auto-load it; load once its job finishes.
    if (!ctx.pendingName && ctx.wantName
      && parsed.jobs.some((j) => entryName(j).split("/").pop() === ctx.wantName
        && RUNNING.has(entryStatus(j).toLowerCase()))) {
      ctx.pendingName = ctx.wantName;
    }
    let toLoad = "";
    let pendingBusy = false;
    if (ctx.pendingName) {
      const job = [...parsed.jobs].reverse()
        .find((j) => entryName(j).split("/").pop() === ctx.pendingName);
      const st = job ? entryStatus(job).toLowerCase() : "";
      if (!job || RUNNING.has(st)) {
        pendingBusy = true;
      } else if (DONE.has(st)) {
        toLoad = ctx.pendingName;
        ctx.pendingName = "";
      } else if (FAILED.has(st)) {
        ctx.pendingName = "";
        ctx.wantName = "";
        ctx.justRecorded = false;
      } else {
        pendingBusy = true;
      }
    }
    if (!toLoad && !pendingBusy && ctx.wantName) {
      const hit = parsed.replays.find((e) => e.name === ctx.wantName
        && !RUNNING.has(e.status.toLowerCase()));
      if (hit) toLoad = hit.name;
    }
    if (!toLoad && !pendingBusy) {
      const fresh = parsed.replays.find((e) => !wasKnown.has(e.name)
        && !RUNNING.has(e.status.toLowerCase())
        && (ctx.wantName || ctx.justRecorded));
      if (fresh) toLoad = fresh.name;
    }
    if (toLoad) {
      ctx.wantName = "";
      ctx.justRecorded = false;
      loadData(toLoad).catch((err) => {
        els.status.textContent = err.message;
      });
    }
    return busy || pendingBusy;
  }

  function schedulePoll() {
    clearTimeout(ctx.pollTimer);
    ctx.pollTimer = setTimeout(async () => {
      if (!alive()) return;
      const busy = await loadList();
      if (busy && alive()) schedulePoll();
    }, 2000);
  }

  async function loadData(name) {
    const clean = String(name).split("/").pop();
    const candidates = [clean];
    if (clean.endsWith(".npz")) candidates.push(clean.slice(0, -4));
    let lastErr = null;
    for (const cand of candidates) {
      try {
        const payload = await api(`/api/runs/${encRun}/replays/${encodeURIComponent(cand)}/data`);
        if (!alive()) return;
        ctx.branchId = "";
        if (ctx.editor) ctx.editor.setBranch("", null);
        applyReplay(payload, clean);
        return;
      } catch (e) {
        lastErr = e;
      }
    }
    throw lastErr || new Error("could not load the replay");
  }

  function applyReplay(payload, name, branchId) {
    const replay = normalizeReplay(payload);
    if (branchId) {
      if (ctx.replay && payload !== ctx.replayPayload) {
        ctx.parentPayload = ctx.replayPayload || null;
        ctx.parentName = ctx.name || "";
      }
      ctx.branchId = branchId;
      ctx.branchRecord = (payload && payload.meta) || null;
    } else {
      ctx.branchId = "";
      ctx.branchRecord = null;
      ctx.parentPayload = null;
      ctx.parentName = "";
    }
    ctx.replayPayload = payload;
    ctx.replay = replay;
    // Reset the step before pause() can draw: a stale step from the previous
    // (possibly longer) replay would index outside this replay's arrays.
    ctx.step = 0;
    ctx.stepFloat = 0;
    ctx.name = name;
    pause();
    ctx.selected = Math.min(replay.selectedAgent, Math.max(0, replay.agents - 1));
    els.body.hidden = false;
    els.agentSel.replaceChildren();
    for (let a = 0; a < replay.agents; a++) {
      const opt = document.createElement("option");
      opt.value = String(a);
      opt.textContent = a === replay.scout ? `Agent ${a} (scout)` : `Agent ${a}`;
      opt.style.color = seriesColor(a);
      els.agentSel.appendChild(opt);
    }
    els.agentSel.value = String(ctx.selected);
    els.scrub.max = String(Math.max(0, replay.steps - 1));
    els.scrub.value = "0";

    els.marks.replaceChildren();
    const denom = Math.max(1, replay.steps - 1);
    // One tick per pixel bucket per kind, so dense events thin out instead of forming a solid bar.
    const bucketSteps = Math.max(1, Math.ceil(replay.steps / (els.marks.clientWidth || 600)));
    const seenBuckets = new Set();
    for (const m of buildMarks(replay)) {
      const bucket = `${m.kind}:${Math.floor(m.t / bucketSteps)}`;
      if (seenBuckets.has(bucket)) continue;
      seenBuckets.add(bucket);
      const mark = document.createElement("i");
      mark.className = `replay-mark replay-mark-${m.kind}`;
      mark.style.left = `${(100 * m.t) / denom}%`;
      mark.title = m.label;
      els.marks.appendChild(mark);
    }

    const src = rasterSource(replay);
    els.rasterNote.textContent = !replay.steps
      ? "this replay has no steps"
      : src && replay.channels
        ? `${src.label === "sent" ? "Sent" : "Heard"} messages: ${replay.agents} agents`
          + ` × ${replay.channels} channels × ${replay.steps} steps (rows are agent × channel, click to jump)`
        : "no messages recorded in this replay";
    els.raster.hidden = !(src && replay.channels);

    const metaBits = [
      name,
      replay.meta.benchmark ? String(replay.meta.benchmark) : "",
      `${fmtNum(replay.steps)} steps`,
      `${fmtNum(replay.agents)} agents`,
      `${fmtNum(replay.mapW)}×${fmtNum(replay.mapH)} map`,
    ].filter(Boolean);
    els.status.textContent = metaBits.join(" · ");
    els.headNote.textContent = "";
    resize();
    renderListRefresh();
    if (els.branchName) {
      els.branchName.textContent = branchId ? `Branch ${branchId}` : "";
    }
    const modified = isModifiedRules({
      modified_rules: replay.meta.modified_rules,
      meta: replay.meta,
      edits: (payload && payload.edits) || replay.meta.edits,
    });
    if (els.modifiedRules) els.modifiedRules.hidden = !modified;
    if (els.compareBtn) {
      els.compareBtn.hidden = !(branchId && ctx.parentPayload);
    }
    if (!ctx.editor && els.editorHost && els.map) {
      ctx.editor = mountReplayEditor({
        detail, ctx, els, pause, togglePlay, setStep,
        applyReplay: (p, id) => applyReplay(p, id, id),
        loadData,
      });
      if (els.main) els.main.classList.add("has-editor");
      resize();
    } else if (ctx.editor && ctx.editor.refresh) {
      ctx.editor.refresh();
    }
  }

  if (els.compareBtn) {
    els.compareBtn.onclick = () => {
      if (!ctx.branchId || !ctx.parentPayload) return;
      openBranchCompare(els.compareHost, {
        parent: ctx.parentPayload,
        branch: ctx.replayPayload,
        branchRecord: ctx.branchRecord,
        loadParent: () => applyReplay(ctx.parentPayload, ctx.parentName),
        loadBranch: () => applyReplay(ctx.replayPayload, ctx.branchId, ctx.branchId),
      });
    };
  }

  function renderListRefresh() {
    for (const row of els.list.children) {
      const nameEl = row.querySelector(".replay-list-name");
      const btn = row.querySelector("button");
      if (nameEl && btn) {
        const loaded = nameEl.textContent === ctx.name;
        btn.hidden = loaded;
        btn.disabled = false;
        btn.textContent = "Load";
      }
    }
  }

  els.record.onclick = async () => {
    const genome = els.genome.value;
    els.genome.dataset.touched = "1";
    if (!genome) {
      els.status.textContent = "Choose a genome file first.";
      return;
    }
    const rank = Number(els.rank.value);
    const seed = Number(els.seed.value);
    if (!Number.isInteger(rank) || rank < 0 || !Number.isInteger(seed) || seed < 0) {
      els.status.textContent = "Rank and seed must be whole numbers, 0 or more.";
      return;
    }
    els.record.disabled = true;
    ctx.wantName = expectedName(genome, rank, seed);
    ctx.pendingName = ctx.wantName;
    ctx.justRecorded = true;
    els.jobState.textContent = "starting the recording…";
    try {
      const resp = await api(`/api/runs/${encRun}/replays`, {
        genome: String(genome).split("/").pop(), rank, seed,
      });
      const jobName = entryName(resp && resp.job) || entryName(resp);
      if (jobName) ctx.wantName = jobName.split("/").pop();
      ctx.pendingName = ctx.wantName;
      els.jobState.textContent = "recording…";
      toast("Recording the replay; it appears in the list when done.");
    } catch (e) {
      ctx.pendingName = "";
      ctx.justRecorded = false;
      els.jobState.textContent = "";
      els.status.textContent = `Could not start the recording (${e.message}).`;
      toast(e.message, true);
    } finally {
      els.record.disabled = false;
    }
    loadList().then((busy) => {
      if (alive()) schedulePoll();
      void busy;
    });
  };

  els.play.onclick = () => togglePlay();
  els.branch.onclick = () => {
    if (!ctx.replay) return;
    pause();
    if (!ctx.editor) {
      ctx.editor = mountReplayEditor({
        detail, ctx, els, pause, togglePlay, setStep,
        applyReplay: (p, id) => applyReplay(p, id, id),
        loadData,
      });
    } else {
      ctx.editor.element.hidden = !ctx.editor.element.hidden;
    }
    els.branch.setAttribute("aria-expanded", String(!ctx.editor.element.hidden));
    resize();
  };
  els.scrub.addEventListener("input", () => {
    pause();
    setStep(Number(els.scrub.value));
  });
  els.agentSel.addEventListener("change", () => {
    ctx.selected = Number(els.agentSel.value) || 0;
    drawAll();
  });
  els.map.addEventListener("click", (ev) => {
    if (!ctx.replay) return;
    const rect = els.map.getBoundingClientRect();
    if (!rect.width) return;
    const wx = ((ev.clientX - rect.left) / rect.width) * ctx.replay.mapW;
    const wy = ((ev.clientY - rect.top) / rect.height) * ctx.replay.mapH;
    const pos = ctx.replay.arrays.positions[ctx.step] || [];
    let best = -1;
    let bestD = Infinity;
    for (let a = 0; a < ctx.replay.agents; a++) {
      if (!pos[a]) continue;
      if (ctx.replay.arrays.alive[ctx.step] && ctx.replay.arrays.alive[ctx.step][a] === false) continue;
      const d = Math.hypot(pos[a][0] - wx, pos[a][1] - wy);
      if (d < bestD) {
        bestD = d;
        best = a;
      }
    }
    const pick = Math.max(1.5, (14 / rect.width) * ctx.replay.mapW);
    if (best >= 0 && bestD <= pick) {
      ctx.selected = best;
      els.agentSel.value = String(best);
      drawAll();
    }
  });
  els.raster.addEventListener("click", (ev) => {
    if (!ctx.replay || ctx.replay.steps < 2) return;
    const rect = els.raster.getBoundingClientRect();
    if (!rect.width) return;
    pause();
    setStep(Math.round(((ev.clientX - rect.left) / rect.width) * (ctx.replay.steps - 1)));
  });
  card.addEventListener("toggle", () => {
    if (card.open) resize();
  });
  window.addEventListener("resize", () => {
    clearTimeout(ctx.resizeTimer);
    ctx.resizeTimer = setTimeout(resize, 120);
  });

  document.addEventListener("keydown", (ev) => {
    if (!document.contains(card)) return;
    const t = ev.target;
    const tag = t && t.tagName ? String(t.tagName).toLowerCase() : "";
    if (tag === "input" || tag === "select" || tag === "textarea" || (t && t.isContentEditable)) return;
    // Space activates a focused button on keyup, so handling it here too would toggle twice.
    if (tag === "button" || (t && typeof t.closest === "function" && t.closest("button"))) return;
    if (!ctx.replay) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      togglePlay();
    } else if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
      ev.preventDefault();
      pause();
      const delta = (ev.key === "ArrowRight" ? 1 : -1) * (ev.shiftKey ? 10 : 1);
      setStep(ctx.step + delta);
    }
  });

  syncReplayGenomes(detail);
  loadList().then((busy) => {
    if (busy && alive()) schedulePoll();
  });
  return ctx;
}
