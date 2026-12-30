// Keep the chosen run and world stable as the training catalog changes or the user narrows it.
const $ = id => document.getElementById(id);

export function fixedWorlds(run) {
  return Boolean(run?.recording || run?.joint);
}

function label(run) {
  const status = run.state === "running" ? "● " : "";
  const pin = fixedWorlds(run) && run.habitat ? run.habitat + " · " : "";
  const name = run.id.replace(/^experiments\/results\//, "");
  if (run.playback_error) return status + pin + name + " (unavailable)";
  const kind = run.recording || run.recorded_trace ? "recording" : run.joint ? "joint policy" :
    run.legacy ? "estimated" : "";
  return status + pin + name + (kind ? " (" + kind + ")" : "");
}

function matches(run, words) {
  if (!words.length) return true;
  const kind = run.recording || run.recorded_trace ? "recording replay" : run.joint ? "joint policy checkpoint" :
    run.checkpoint != null ? "checkpoint" : "";
  const layout = [run.grid?.join("x"), run.season_steps ? "seasonal " + run.season_steps : ""];
  const fields = [run.id, run.stage, run.habitat, run.state, run.brain, run.spawn, kind, ...layout];
  if (run.playback_error) fields.push("unavailable");
  const text = fields.join(" ").toLowerCase();
  return words.every(word => text.includes(word));
}

export function createRunList(show) {
  const select = $("runs"), search = $("run-query");
  let all = [], visible = [], last;
  function display(preferred) {
    const words = (search.value ?? "").toLowerCase().split(/\s+/).filter(Boolean);
    const id = preferred ?? select.value;
    visible = all.filter(run => matches(run, words));
    $("run-count").textContent = words.length ? visible.length + " of " + all.length : all.length + " runs";
    const same = visible.length === select.options.length && visible.every((run, i) => {
      const option = select.options[i];
      return option.value === run.id && option.text === label(run);
    });
    if (!same) select.replaceChildren(...visible.map(run => new Option(label(run), run.id)));
    if (visible.some(run => run.id === id)) select.value = id;
    select.disabled = !visible.length;
    choose();
  }
  function choose() {
    const run = visible[select.selectedIndex];
    select.title = run?.id ?? "";
    $("run-path").textContent = run?.id ?? "";
    const layout = last?.habitat !== run?.habitat || last?.world_seeds?.join() !== run?.world_seeds?.join();
    const reset = layout || last?.id !== run?.id || (last?.checkpoint == null && !fixedWorlds(last));
    show(run, reset, all);
    if (!run && all.length) $("run-progress").textContent = "No matches. Clear the search to show all runs.";
    last = run;
  }
  select.onchange = choose;
  search.oninput = () => display();
  return (runs, preferred) => {
    all = runs;
    display(preferred);
    return last;
  };
}
