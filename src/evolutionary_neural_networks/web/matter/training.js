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

function renderRun(run, reset) {
  const ready = run?.checkpoint != null;
  $("replay").hidden = !ready;
  $("warm").disabled = !ready;
  if (reset) $("warm").checked = false;
  $("cancel-training").hidden = !(run?.owned && run.state === "running");
  $("generation-progress").hidden = run?.generation == null || !run.gens;
  if (!run) {
    $("run-progress").textContent = "Start a run to see its progress here.";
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
  // Only runs of one stage log the same values.
  const others = run ? runs.filter(r => r.stage === run.stage && r.id !== run.id).map(r => r.id) : [];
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
  $("reconstruction").textContent = current
    ? `Viewing ${current.id} · checkpoint ${current.checkpoint} · generation ${current.generation}, ` +
      `world ${current.index + 1}.`
    : info.sandbox ? "Viewing the editor world." : "Viewing the demo world.";
  $("leave-replay").hidden = !current;
  $("reconstruction").append(" Each evolved slot uses the saved genome. Play and pause affect playback only.");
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

function bindTraining(refresh, switchWorld, loader) {
  const tasks = {
    stage1: ["1 · Foraging", 60], stage2: ["2 · Adaptation", 150], stage3: ["3 · Digging", 200],
    stage4: ["4 · Dam building", 200], stage4_stepup: ["4 · Step up", 200], comm: ["Communication", 200],
  };
  for (const [id, [name]] of Object.entries(tasks)) $("task").add(new Option(name, id));
  $("device").add(new Option("CPU", "cpu"));
  $("device").add(new Option("CUDA", "cuda"));
  $("task").onchange = () => {
    if (!$("smoke").checked) $("gens").value = tasks[$("task").value][1];
    $("warm-label").hidden = $("task").value === "stage1";
    $("coev").parentElement.hidden = $("task").value !== "comm";
  };
  $("smoke").onchange = () => {
    $("gens").disabled = $("smoke").checked;
    $("gens").value = $("smoke").checked ? 2 : tasks[$("task").value][1];
  };
  $("trainer").onsubmit = async event => {
    event.preventDefault();
    $("train").disabled = true;
    try {
      $("training-error").textContent = "";
      const warm = $("warm").checked && !$("warm-label").hidden && !$("warm").disabled;
      const job = await request("train", {
        from_run: warm ? $("runs").value : null,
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
      await loader.load({
        id: $("runs").value, generation: $("generation").valueAsNumber, index: Number($("world-index").value),
      });
      await switchWorld();
      await refresh();
    } catch (error) {
      $("training-error").textContent = error.message;
    } finally {
      $("load-world").disabled = false;
      $("load-world").textContent = "Load training world";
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
    if (loader.busy()) return;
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
      const options = runs.map(r => (r.state === "running" ? "● " : "") + r.id + (r.legacy ? " (estimated)" : ""));
      if (runs.some((r, i) => select.options[i]?.text !== options[i]) || select.length !== runs.length) {
        select.replaceChildren(...runs.map((r, i) => new Option(options[i], r.id)));
      }
      if (runs.some(r => r.id === id)) select.value = id;
      $("train").disabled = runs.some(r => r.owned && ["running", "stopping"].includes(r.state));
      const selected = runs[select.selectedIndex];
      showRun(selected, old?.id !== selected?.id || old?.checkpoint == null, runs);
      if (!old && current && current.id === selected?.id) {
        $("generation").value = current.generation;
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
  bindTraining(refresh, switchWorld, loader);
  void refresh();
  setInterval(() => refresh(), 5000);
}
