// Replay loading for an evolution search run: the replay list and recording poll,
// loading one replay's data, applying it to the view, and the record/compare wiring.
import { fmtNum, seriesColor, toast } from "../dom.js";
import { api } from "../api.js";
import { normalizeReplay } from "./normalize.js";
import { rasterSource } from "./raster.js";
import { isModifiedRules } from "./editor/edits2.js";
import { openBranchCompare } from "./compare-branch.js";
import {
  RUNNING, DONE, FAILED, entryName, entryStatus, parseList, expectedName, buildMarks,
} from "./replay_dom.js";
import { alive, pause, resize } from "./replay_playback.js";

export function renderList(s, parsed) {
  const { ctx, els } = s;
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
    btn.onclick = () => loadData(s, e.name).catch((err) => {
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

export async function loadList(s) {
  const { ctx, els, encRun } = s;
  if (!alive(s)) return false;
  let parsed;
  try {
    parsed = parseList(await api(`/api/runs/${encRun}/replays`));
  } catch (e) {
    els.status.textContent = `Replay list is not available yet (${e.message}).`;
    return false;
  }
  if (!alive(s)) return false;
  const wasKnown = new Set(ctx.known);
  for (const e of parsed.replays) ctx.known.add(e.name);
  const busy = renderList(s, parsed);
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
    loadData(s, toLoad).catch((err) => {
      els.status.textContent = err.message;
    });
  }
  return busy || pendingBusy;
}

export function schedulePoll(s) {
  const { ctx } = s;
  clearTimeout(ctx.pollTimer);
  ctx.pollTimer = setTimeout(async () => {
    if (!alive(s)) return;
    const busy = await loadList(s);
    if (busy && alive(s)) schedulePoll(s);
  }, 2000);
}

export async function loadData(s, name) {
  const { ctx, encRun } = s;
  const clean = String(name).split("/").pop();
  const candidates = [clean];
  if (clean.endsWith(".npz")) candidates.push(clean.slice(0, -4));
  let lastErr = null;
  for (const cand of candidates) {
    try {
      const payload = await api(`/api/runs/${encRun}/replays/${encodeURIComponent(cand)}/data`);
      if (!alive(s)) return;
      ctx.branchId = "";
      if (ctx.editor) ctx.editor.setBranch("", null);
      applyReplay(s, payload, clean);
      return;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("could not load the replay");
}

export function applyReplay(s, payload, name, branchId) {
  const replay = normalizeReplay(payload);
  const { ctx, els } = s;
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
  pause(s);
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
  renderReplayMarks(s, replay);
  applyReplayTail(s, replay, payload, name, branchId);
}

function renderReplayMarks(s, replay) {
  const { els } = s;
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
}

function applyReplayTail(s, replay, payload, name, branchId) {
  const { ctx, els } = s;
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
  resize(s);
  renderListRefresh(s);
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
  if (ctx.editor && ctx.editor.refresh) ctx.editor.refresh();
}

export function renderListRefresh(s) {
  const { ctx, els } = s;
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

export function wireCompare(s) {
  const { ctx, els } = s;
  if (els.compareBtn) {
    els.compareBtn.onclick = () => {
      if (!ctx.branchId || !ctx.parentPayload) return;
      openBranchCompare(els.compareHost, {
        parent: ctx.parentPayload,
        branch: ctx.replayPayload,
        branchRecord: ctx.branchRecord,
        loadParent: () => applyReplay(s, ctx.parentPayload, ctx.parentName),
        loadBranch: () => applyReplay(s, ctx.replayPayload, ctx.branchId, ctx.branchId),
      });
    };
  }
}

function onRecordClick(s) {
  const { ctx, els, encRun } = s;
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
  loadList(s).then((busy) => {
    if (alive(s)) schedulePoll(s);
    void busy;
  });
}

export function wireRecord(s) {
  s.els.record.onclick = () => onRecordClick(s);
}

