// Replay playback for an evolution search run: drawing the current step, play/pause
// transport, map and raster picking, and keyboard stepping for the replay view.
import { fmtNum } from "../dom.js";
import { drawMap, sizeCanvas } from "./map.js";
import { drawRaster, sizeRaster } from "./raster.js";
import { drawBrain, drawAgentPanel } from "./panels.js";
import { mountReplayEditor } from "./editor/mount.js";
import { applyReplay, loadData } from "./replay_load.js";

export function alive(s) {
  return document.contains(s.card) && (!s.view || s.view.name === s.runName);
}

export function drawAll(s) {
  const { ctx, els } = s;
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

export function setStep(s, n) {
  const { ctx } = s;
  if (!ctx.replay) return;
  const max = Math.max(0, ctx.replay.steps - 1);
  ctx.step = Math.max(0, Math.min(max, Math.round(n)));
  ctx.stepFloat = ctx.step;
  drawAll(s);
}

export function pause(s) {
  const { ctx, els } = s;
  ctx.playing = false;
  if (ctx.raf) cancelAnimationFrame(ctx.raf);
  ctx.raf = 0;
  els.play.textContent = "Play";
  if (ctx.replay) drawAll(s);
}

export function play(s) {
  const { ctx, els } = s;
  if (!ctx.replay || ctx.replay.steps < 2) return;
  if (ctx.step >= ctx.replay.steps - 1) setStep(s, 0);
  ctx.playing = true;
  ctx.stepFloat = ctx.step;
  ctx.lastTs = 0;
  els.play.textContent = "Pause";
  const frame = (ts) => {
    if (!ctx.playing || !alive(s)) {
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
      drawAll(s);
      pause(s);
      return;
    }
    if (changed) {
      drawAll(s);
    } else {
      drawMap(els.map, ctx.replay, ctx.step, ctx.stepFloat, ctx.selected);
    }
    ctx.raf = requestAnimationFrame(frame);
  };
  ctx.raf = requestAnimationFrame(frame);
}

export function togglePlay(s) {
  if (s.ctx.playing) pause(s);
  else play(s);
}

export function resize(s) {
  const { ctx, els } = s;
  if (!ctx.replay || !alive(s)) return;
  sizeCanvas(els.map, ctx.replay);
  sizeRaster(els.raster, ctx.replay);
  drawAll(s);
}

export function wireTransport(s) {
  const { ctx, els, detail } = s;
  els.play.onclick = () => togglePlay(s);
  els.branch.onclick = () => {
    if (!ctx.replay) return;
    pause(s);
    if (!ctx.editor) {
      ctx.editor = mountReplayEditor({
        detail, ctx, els, pause: () => pause(s), togglePlay: () => togglePlay(s), setStep: (n) => setStep(s, n),
        applyReplay: (p, id) => applyReplay(s, p, id, id),
        loadData: (n) => loadData(s, n),
      });
      if (els.main) els.main.classList.add("has-editor");
    } else {
      ctx.editor.element.hidden = !ctx.editor.element.hidden;
    }
    els.branch.setAttribute("aria-expanded", String(!ctx.editor.element.hidden));
    resize(s);
  };
  els.scrub.addEventListener("input", () => {
    pause(s);
    setStep(s, Number(els.scrub.value));
  });
  els.agentSel.addEventListener("change", () => {
    ctx.selected = Number(els.agentSel.value) || 0;
    drawAll(s);
  });
}

function onMapClick(s, ev) {
  const { ctx, els } = s;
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
    drawAll(s);
  }
}

export function wireMapPick(s) {
  s.els.map.addEventListener("click", (ev) => onMapClick(s, ev));
}

function onRasterClick(s, ev) {
  const { ctx, els } = s;
  if (!ctx.replay || ctx.replay.steps < 2) return;
  const rect = els.raster.getBoundingClientRect();
  if (!rect.width) return;
  pause(s);
  setStep(s, Math.round(((ev.clientX - rect.left) / rect.width) * (ctx.replay.steps - 1)));
}

function onReplayKeyDown(s, ev) {
  const { ctx, card } = s;
  if (!document.contains(card)) return;
  const t = ev.target;
  const tag = t && t.tagName ? String(t.tagName).toLowerCase() : "";
  if (tag === "input" || tag === "select" || tag === "textarea" || (t && t.isContentEditable)) return;
  // Space activates a focused button on keyup, so handling it here too would toggle twice.
  if (tag === "button" || (t && typeof t.closest === "function" && t.closest("button"))) return;
  if (!ctx.replay) return;
  if (ev.code === "Space") {
    ev.preventDefault();
    togglePlay(s);
  } else if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
    ev.preventDefault();
    pause(s);
    const delta = (ev.key === "ArrowRight" ? 1 : -1) * (ev.shiftKey ? 10 : 1);
    setStep(s, ctx.step + delta);
  }
}

export function wireRasterAndKeys(s) {
  const { els, card } = s;
  els.raster.addEventListener("click", (ev) => onRasterClick(s, ev));
  card.addEventListener("toggle", () => {
    if (card.open) resize(s);
  });
  window.addEventListener("resize", () => {
    clearTimeout(s.ctx.resizeTimer);
    s.ctx.resizeTimer = setTimeout(() => resize(s), 120);
  });
  document.addEventListener("keydown", (ev) => onReplayKeyDown(s, ev));
}
