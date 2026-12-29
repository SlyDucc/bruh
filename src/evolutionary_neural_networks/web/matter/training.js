// Manage local evolution jobs separately from the world playback controls.
import { createMonitor } from "./monitor.js";

const $ = id => document.getElementById(id);

async function request(action, fields = {}) {
  const response = await fetch("/api/control", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, ...fields }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function loadLabel() {
  return $("generation").disabled ? "Load replay" : "Load training world";
}

function warmStart() {
  return $("warm").checked && !$("warm-label").hidden && !$("warm").disabled;
}

function updateHiddenLayers() {
  const input = $("hidden-layers");
  input.disabled = input.defaultValue === "" || warmStart();
  input.parentElement.hidden = input.disabled;
}

function worldLabel(seed, habitat) {
  const name = habitat?.replace(/[_-]/g, " ");
  return name ? `seed ${seed} · ${name[0].toUpperCase()}${name.slice(1)}` : `seed ${seed}`;
}

function spawnLabel(run) {
  return run.spawn ? ` · ${run.spawn} spawn` : "";
}

function renderRun(run, reset) {
  const ready = run?.checkpoint != null, recorded = Boolean(run?.recording);
  $("replay").hidden = !ready && !recorded;
  $("generation").disabled = recorded;
  $("generation").parentElement.hidden = recorded;
  if (!$("load-world").disabled) $("load-world").textContent = loadLabel();
  $("warm").disabled = !ready;
  if (reset) $("warm").checked = false;
  updateHiddenLayers();
  $("cancel-training").hidden = !(run?.owned && run.state === "running");
  $("generation-progress").hidden = run?.generation == null || !run.gens;
  if (!run) {
    $("run-progress").textContent = "Start a run to see its progress here.";
    return;
  }
  if (recorded) {
    const kind = run.world_seeds ? "" : "holdout ";
    const count = `${run.seeds} ${kind}${run.seeds === 1 ? "world" : "worlds"}`;
    $("run-progress").textContent = `Recorded actions · ${count}${spawnLabel(run)}`;
    if (reset) {
      const seeds = run.world_seeds ?? Array.from({ length: run.seeds }, (_, i) => run.seed + i);
      const options = seeds.map((seed, i) => {
        const label = worldLabel(seed, run.world_habitats?.[i] ?? run.habitat);
        return new Option(`${i + 1} · ${label}`, i);
      });
      $("world-index").replaceChildren(...options);
    }
    return;
  }
  const details = [run.state, run.stage, run.brain + " brain", "seed " + run.seed];
  if (run.state.includes("interrupted")) details.push("last write " + new Date(run.updated * 1000).toLocaleString());
  if (run.generation != null) {
    details.push(`generation ${run.generation} of ${run.gens - 1}`);
    $("generation-progress").max = run.gens;
    $("generation-progress").value = run.generation + 1;
  }
  if (run.fitness != null) details.push("best fitness " + run.fitness.toFixed(2));
  if (run.log) details.push("See " + run.log);
  if (ready) details.push("checkpoint " + run.checkpoint, run.fluid ? "face solver" : "block solver");
  else if (run.state === "running") details.push("the world is available after the first evaluation");
  $("run-progress").textContent = details.join(" · ");
  if (!ready) return;
  $("generation").max = Math.max(run.generation ?? run.gens - 1, run.checkpoint);
  if (reset) {
    $("generation").value = run.checkpoint;
    $("world-index").replaceChildren(...Array.from({ length: run.seeds }, (_, i) => new Option(i + 1, i)));
  }
}

const monitor = createMonitor(request);

function drawProgress(run) {
  monitor(run, $("compare").value || null).catch(error => { $("training-error").textContent = error.message; });
}

function showRun(run, reset, runs) {
  renderRun(run, reset);
  $("monitor").hidden = Boolean(run?.recording);
  if (run?.recording) return;
  // Only runs of one stage log the same values.
  const others = run ? runs.filter(r => !r.recording && r.stage === run.stage && r.id !== run.id).map(r => r.id) : [];
  const select = $("compare"), chosen = others.includes(select.value) ? select.value : "";
  if (others.join() !== [...select.options].slice(1).map(o => o.value).join()) {
    select.replaceChildren(new Option("No other run", ""), ...others.map(id => new Option(id, id)));
  }
  select.value = chosen;
  select.onchange = () => drawProgress(run);
  $("compare-label").hidden = !others.length;
  drawProgress(run);
}

function renderReconstruction(info) {
  const current = info.replay;
  $("seed").disabled = Boolean(current);
  $("leave-replay").hidden = !current;
  $("checkpoint-controls").hidden = Boolean(current?.recording);
  if (current?.recording) {
    const label = worldLabel(info.seed, current.habitat) + spawnLabel(current);
    $("reconstruction").textContent = `Replaying ${current.id} · ${label} · ${current.steps} recorded steps.`;
    return;
  }
  $("reconstruction").textContent = current
    ? `Viewing ${current.id} · checkpoint ${current.checkpoint} · generation ${current.generation}, ` +
      `world ${current.index + 1}.`
    : info.sandbox ? "Viewing the editor world." : "Viewing the demo world.";
  if (current) {
    $("reconstruction").append(" Each evolved slot uses the saved genome. Play and pause affect playback only.");
  }
}

// The server loads one world at a time, so a load that the person asks for waits for a followed one.
export function createLoader(send) {
  let last = Promise.resolve(), open = 0;
  return {
    busy: () => open > 0,
    load(command) {
      open += 1;
      const answer = last.then(() => send("replay", command));
      last = answer.catch(() => {}).then(() => { open -= 1; });
      return answer;
    },
  };
}

function bindStageFields(stages) {
  for (const { id, title } of stages) $("task").add(new Option(title, id));
  const chosen = () => stages.find(stage => stage.id === $("task").value);
  $("device").add(new Option("CPU", "cpu"));
  $("device").add(new Option("CUDA", "cuda"));
  $("warm").onchange = updateHiddenLayers;
  $("task").onchange = () => {
    if (!$("smoke").checked) $("gens").value = chosen().gens;
    $("warm-label").hidden = !chosen().warm_start;
    $("hidden-layers").defaultValue = chosen().hidden_layers ?? "";
    updateHiddenLayers();
    $("coev").parentElement.hidden = !chosen().coev;
  };
  $("smoke").onchange = () => {
    $("gens").disabled = $("smoke").checked;
    $("gens").value = $("smoke").checked ? chosen().smoke_gens : chosen().gens;
  };
  $("task").onchange();
}

function bindTraining(stages, refresh, switchWorld, loader) {
  bindStageFields(stages);
  $("trainer").onsubmit = async event => {
    event.preventDefault();
    $("train").disabled = true;
    try {
      $("training-error").textContent = "";
      const layers = $("hidden-layers");
      const job = await request("train", {
        from_run: warmStart() ? $("runs").value : null,
        hidden_layers: layers.disabled ? undefined : layers.valueAsNumber,
        stage: $("task").value, seed: $("run-seed").valueAsNumber, gens: $("gens").valueAsNumber,
        smoke: $("smoke").checked, fluid: $("fluid").checked, coev: $("coev").checked, device: $("device").value,
      });
      $("new-run").open = false;
      await refresh(job.id);
    } catch (error) {
      $("training-error").textContent = error.message;
      $("train").disabled = false;
    }
  };
  $("cancel-training").onclick = async () => {
    if (!confirm("Stop training and keep the latest saved checkpoint?")) return;
    try {
      await request("stop_training", { id: $("runs").value });
      await refresh();
    } catch (error) { $("training-error").textContent = error.message; }
  };
  $("leave-replay").onclick = async () => {
    try {
      $("training-error").textContent = "";
      await request("leave_replay");
      await switchWorld();
    } catch (error) { $("training-error").textContent = error.message; }
  };
  $("replay").onsubmit = async event => {
    event.preventDefault();
    $("training-error").textContent = "";
    $("load-world").disabled = true;
    $("load-world").textContent = "Loading world…";
    try {
      const command = { id: $("runs").value, index: Number($("world-index").value) };
      if (!$("generation").disabled) command.generation = $("generation").valueAsNumber;
      await loader.load(command);
      await switchWorld();
      await refresh();
    } catch (error) {
      $("training-error").textContent = error.message;
    } finally {
      $("load-world").disabled = false;
      $("load-world").textContent = loadLabel();
    }
  };
}

export function initTraining(info, hooks = {}) {
  const select = $("runs"), loader = createLoader(request);
  let activeInfo = info;
  let current = activeInfo.replay;
  renderReconstruction(activeInfo);
  async function switchWorld() {
    if (!hooks.onWorldChange) return location.reload();
    const nextInfo = await hooks.onWorldChange();
    if (!nextInfo) return;
    activeInfo = nextInfo;
    current = activeInfo.replay;
    renderReconstruction(activeInfo);
  }
  // Replace the shown world when its run saves a better genome. A paused world stays, so a person can study it.
  async function follow() {
    const run = runs.find(r => r.id === current?.id);
    if (loader.busy() || current?.recording) return;
    if (!$("follow").checked || !run || !(run.checkpoint > current.checkpoint) || !hooks.isPlaying?.()) return;
    const status = await loader.load({ id: run.id, index: current.index, follow: true });
    if (!status.paused) await switchWorld(); // A pause during the load keeps the old world.
  }
  let runs = [], sequence = 0, limitVersion = 0, changingLimit = false, switching = false;
  select.onchange = () => showRun(runs[select.selectedIndex], true, runs);
  async function refresh(preferred) {
    const seq = ++sequence, version = limitVersion;
    try {
      const data = await request("runs");
      if (seq !== sequence) return;
      if (data.revision !== activeInfo.revision) {
        if (!switching) {
          switching = true;
          try { await switchWorld(); } finally { switching = false; }
        }
        return;
      }
      if (!changingLimit && version === limitVersion) {
        unlimited.checked = data.unlimited;
        unlimited.disabled = false;
      }
      const old = runs[select.selectedIndex];
      runs = data.runs.sort((a, b) => Number(b.state === "running") - Number(a.state === "running"));
      const id = preferred ?? old?.id ?? current?.id;
      const options = runs.map(r => (r.state === "running" ? "● " : "") + r.id +
        (r.recording ? " (recording)" : r.legacy ? " (estimated)" : ""));
      if (runs.some((r, i) => select.options[i]?.text !== options[i]) || select.length !== runs.length) {
        select.replaceChildren(...runs.map((r, i) => new Option(options[i], r.id)));
      }
      if (runs.some(r => r.id === id)) select.value = id;
      $("train").disabled = runs.some(r => r.owned && ["running", "stopping"].includes(r.state));
      const selected = runs[select.selectedIndex];
      const changed = old?.habitat !== selected?.habitat || old?.world_seeds?.join() !== selected?.world_seeds?.join();
      showRun(selected, changed || old?.id !== selected?.id || (old?.checkpoint == null && !old?.recording), runs);
      if (!old && current && current.id === selected?.id) {
        if (!current.recording) $("generation").value = current.generation;
        $("world-index").value = current.index;
      }
      await follow();
    } catch (error) { $("training-error").textContent = error.message; }
  }
  const unlimited = $("unlimited");
  unlimited.onchange = async () => {
    unlimited.disabled = true;
    changingLimit = true;
    try {
      $("training-error").textContent = "";
      await request("unlimited", { enabled: unlimited.checked });
    } catch (error) {
      unlimited.checked = !unlimited.checked;
      $("training-error").textContent = error.message;
    } finally {
      changingLimit = false;
      limitVersion++;
      unlimited.disabled = false;
    }
  };
  bindTraining(info.stages, refresh, switchWorld, loader);
  void refresh();
  setInterval(() => refresh(), 5000);
}
