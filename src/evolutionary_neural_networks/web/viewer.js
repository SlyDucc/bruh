// The world and arena viewer: buttons, snapshot list, and the status line and iframe.
import { $, esc, fmtNum, toast } from "./dom.js";
import { api } from "./api.js";
import { state } from "./state.js";

// startBody(selected file) -> the /api/viewer/start request. hint: the idle text of the run kind.
export function bindViewerButtons(d, startBody, hint) {
  state.view.viewerHint = hint;
  $("#showWorld").onclick = async () => {
    const snap = $("#snapSel").value;
    if (!snap) return;
    try {
      $("#worldLine").textContent = "Starting the viewer…";
      $("#worldFrame").hidden = true;
      $("#worldFrame").dataset.key = "";
      showViewer(await api("/api/viewer/start", startBody(snap)), d.name);
    } catch (e) { toast(e.message, true); }
  };
  $("#stopWorld").onclick = async () => {
    try { await api("/api/viewer/stop", {}); showViewer(await api("/api/viewer"), d.name); } catch (e) { toast(e.message, true); }
  };
}
export function snapLabel(path) {
  const m = /step0*(\d+)\.pkl$/.exec(path);
  return m ? `step ${fmtNum(+m[1])}` : path.split("/").pop();
}
export function refreshSnapshots(d) {
  const sel = $("#snapSel");
  if (!sel || sel.dataset.list === d.snapshots.join("|")) return;
  const cur = sel.value;
  sel.dataset.list = d.snapshots.join("|");
  sel.innerHTML = [...d.snapshots].reverse().map((s) => `<option value="${esc(s)}">${esc(snapLabel(s))}</option>`).join("");
  if (cur && d.snapshots.includes(cur)) sel.value = cur;
  $("#showWorld").disabled = !d.snapshots.length;
  if (!d.snapshots.length) $("#worldLine").textContent = "No saved world yet. The trainer saves one every snapshot_every steps.";
}
export function showViewer(v, runName) {
  const frame = $("#worldFrame"), line = $("#worldLine");
  if (!frame || state.view?.name !== runName) return;
  if (v === null) { line.textContent = "This dashboard has no world viewer."; $("#showWorld").disabled = true; return; }
  const mine = !!v.snapshot && v.snapshot.startsWith(`runs/${runName}/`);
  $("#stopWorld").hidden = !v.alive;
  if (mine && v.ready) {
    const key = `${v.port}|${v.snapshot}|${v.arena?.rank}|${v.arena?.seed}`;
    if (frame.dataset.key !== key) { frame.src = `http://${location.hostname}:${v.port}/`; frame.dataset.key = key; }
    frame.hidden = false;
    line.textContent = v.arena
      ? `Showing genome ${v.arena.rank} of ${snapLabel(v.snapshot)} in its benchmark arena, seed ${v.arena.seed}. It starts paused; press Resume in the viewer to play the episode. It pauses again at the end of the episode. To see another episode, type a seed in the viewer and press Reset.`
      : `Showing the world at ${snapLabel(v.snapshot)}. It starts paused at the saved state; press Resume in the viewer to play the run on from there.`;
  } else if (mine && v.alive) {
    frame.hidden = true;
    line.textContent = v.arena
      ? "Starting the viewer: loading JAX and the genomes, then it compiles the arena (up to a minute)."
      : "Starting the viewer: loading JAX and the snapshot (a few seconds), then it compiles the world.";
  } else if (v.exit_code !== undefined && v.exit_code !== null) {
    frame.hidden = true;
    line.textContent = `The viewer stopped (exit code ${v.exit_code}). ${v.log ? "Its last output: " + v.log.split("\n").slice(-3).join(" | ") : ""}`;
  } else if (v.alive) {
    frame.hidden = true;
    line.textContent = `The viewer is showing ${v.snapshot}. Choose a step here and click Show world to switch to this run.`;
  } else {
    frame.hidden = true; frame.dataset.key = "";
    if ($("#snapSel").options.length) {
      line.textContent = state.view?.viewerHint;
    }
  }
}
