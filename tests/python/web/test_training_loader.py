"""Run the world loader and the new run form of the Training page in Node."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web/matter"

SCRIPT = """
import assert from "node:assert/strict";
globalThis.document = { querySelector: () => ({}) };
const { createLoader } = await import("./training.js");
const sent = [];
const send = (action, command) => new Promise((done, fail) => sent.push({ action, command, done, fail }));
const loader = createLoader(send);
const turn = () => new Promise((done) => setTimeout(done, 0));

const followed = loader.load({ id: "a", follow: true });
const chosen = loader.load({ id: "b" });
await turn();
assert.deepEqual(sent.map((s) => s.command.id), ["a"]);
assert.equal(loader.busy(), true);

sent[0].fail(new Error("no checkpoint"));
await assert.rejects(followed, /no checkpoint/);
await turn();
assert.deepEqual(sent.map((s) => s.command.id), ["a", "b"]);
sent[1].done({ paused: true });
assert.deepEqual(await chosen, { paused: true });
await turn();
assert.equal(loader.busy(), false);
"""

FORM = """
import assert from "node:assert/strict";
const elements = {};
const element = (id) => ({
  id, checked: false, options: [], parentElement: {}, append() {}, replaceChildren() {},
  add(o) { this.options.push(o); this.value ??= o.value; },
});
globalThis.document = { querySelector: () => element(), getElementById: (id) => (elements[id] ??= element(id)) };
globalThis.Option = class { constructor(text, value) { Object.assign(this, { text, value }); } };
globalThis.fetch = () => new Promise(() => {});
const { initTraining } = await import("./training.js");
const stage = { id: "a", title: "A", gens: 90, smoke_gens: 3, warm_start: false, coev: false };
initTraining({ stages: [stage, { ...stage, id: "b", gens: 7, warm_start: true, coev: true, hidden_layers: 1 }] });
const layers = elements["hidden-layers"];
assert.equal(layers.disabled, true);
assert.equal(layers.parentElement.hidden, true);
assert.deepEqual([elements.gens.value, elements["warm-label"].hidden], [90, true]);
elements.task.value = "b";
elements.task.onchange();
const shown = [elements.gens.value, elements["warm-label"].hidden, elements.coev.parentElement.hidden];
assert.deepEqual(shown, [7, false, false]);
assert.equal(layers.defaultValue, 1);
assert.equal(layers.parentElement.hidden, false);
let request;
globalThis.fetch = async (_, options) => {
  request = JSON.parse(options.body);
  return { ok: false, json: () => ({ error: "intercepted" }) };
};
layers.valueAsNumber = 0;
await elements.trainer.onsubmit({ preventDefault() {} });
assert.equal(request.hidden_layers, 0);
elements.runs.value = "saved";
elements.warm.checked = true;
elements.warm.onchange();
assert.equal(layers.disabled, true);
await elements.trainer.onsubmit({ preventDefault() {} });
assert.equal(request.from_run, "saved");
assert.equal("hidden_layers" in request, false);
elements.smoke.checked = true;
elements.smoke.onchange();
assert.equal(elements.gens.value, 3);
process.exit(0);
"""


RECORDING = """
import assert from "node:assert/strict";
const elements = {};
const get = id => elements[id] ??= {
  id, options: [], parentElement: {}, selectedIndex: 0,
  add(o) { this.options.push(o); this.value ??= o.value; },
  replaceChildren(...options) { this.options = options; this.value = options[0]?.value; },
};
globalThis.document = { getElementById: get, querySelector: () => ({}) };
globalThis.Option = class { constructor(text, value) { Object.assign(this, { text, value }); } };
let run = { id: "pair", recording: true, seeds: 2, seed: 31000, checkpoint: null, state: "finished" };
const info = { stages: [{ id: "a", title: "A" }], revision: 1, seed: 31000,
  replay: { id: run.id, recording: true, index: 0, steps: 3 } };
let refresh, loaded;
globalThis.setInterval = fn => { refresh = fn; };
globalThis.fetch = async (url, options) => {
  const cmd = JSON.parse(options.body);
  if (cmd.action === "replay") loaded = cmd;
  else assert.equal(cmd.action, "runs");
  return { ok: true, json: () => ({ revision: info.revision, runs: [run], unlimited: true }) };
};
const { initTraining } = await import("./training.js");
initTraining(info, { onWorldChange: async () => info });
await new Promise(resolve => setTimeout(resolve, 0));
assert.equal(get("training-error").textContent, undefined);
assert.equal(get("replay").hidden, false);
assert.equal(get("generation").disabled, true);
assert.equal(get("warm").disabled, true);
assert.equal(get("checkpoint-controls").hidden, true);
assert.equal(get("monitor").hidden, true);
assert.match(get("run-progress").textContent, /holdout/);
assert.match(get("world-index").options[1].text, /31001/);
get("world-index").value = "1";
await refresh();
await get("replay").onsubmit({ preventDefault() {} });
assert.deepEqual(loaded, { action: "replay", id: "pair", index: 1 });
assert.equal(get("training-error").textContent, "");
run = { ...run, id: "validation", seed: 10019, world_seeds: [10019, 10000] };
await refresh();
assert.doesNotMatch(get("run-progress").textContent, /holdout/);
assert.deepEqual(get("world-index").options.map(o => o.text), ["1 · seed 10019", "2 · seed 10000"]);
get("world-index").value = "1";
await refresh();
await get("replay").onsubmit({ preventDefault() {} });
assert.deepEqual(loaded, { action: "replay", id: "validation", index: 1 });
run = { ...run, seed: 10000, world_seeds: [10000, 10019] };
await refresh();
assert.deepEqual(get("world-index").options.map(o => o.text), ["1 · seed 10000", "2 · seed 10019"]);
run = { ...run, habitat: "groves" };
await refresh();
assert.equal(get("world-index").options[0].text, "1 · seed 10000 · Groves");
run = { ...run, habitat: "valleys,groves", world_habitats: ["valleys", "groves"], spawn: "cluster" };
await refresh();
assert.match(get("run-progress").textContent, /cluster spawn/);
assert.equal(get("world-index").options[0].text, "1 · seed 10000 · Valleys");
assert.equal(get("world-index").options[1].text, "2 · seed 10019 · Groves");
get("world-index").value = "1";
await refresh();
info.seed = 10019;
info.replay = { ...info.replay, id: run.id, index: 1, habitat: "groves", spawn: run.spawn };
await get("replay").onsubmit({ preventDefault() {} });
assert.deepEqual(loaded, { action: "replay", id: "validation", index: 1 });
assert.match(get("reconstruction").textContent, /seed 10019 · Groves · cluster spawn/);
run = { ...run, id: "evolved/g0010", recording: false, joint: true, preview_type: "validation",
  stage: "stage2", grid: [64, 16, 64], season_steps: 960 };
await refresh();
assert.equal(get("load-world").textContent, "Run checkpoint");
assert.equal(get("monitor").hidden, true);
assert.equal(get("warm").disabled, true);
assert.match(get("run-progress").textContent, /2 validation worlds.*64 × 16 × 64.*960 steps per year/);
get("world-index").value = "1";
get("run-query").value = "stage2 Groves 64x16x64 seasonal joint";
get("run-query").oninput();
await refresh();
assert.equal(get("run-count").textContent, "1 of 1");
assert.equal(get("world-index").value, "1");
info.replay = { ...run, index: 1, habitat: "groves", steps: 1920 };
await get("replay").onsubmit({ preventDefault() {} });
assert.deepEqual(loaded, { action: "replay", id: "evolved/g0010", index: 1 });
assert.match(get("reconstruction").textContent, /Running .*validation world.*960 steps per year/);
assert.equal(get("checkpoint-controls").hidden, true);
get("run-query").value = "no matching runs";
get("run-query").oninput();
assert.equal(get("run-count").textContent, "0 of 1");
assert.equal(get("replay").hidden, true);
assert.match(get("run-progress").textContent, /No matches/);
get("run-query").value = "";
get("run-query").oninput();
assert.equal(get("replay").hidden, false);
"""


def _run_in_node(tmp_path: Path, script: str) -> None:
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    (tmp_path / "web/check.js").write_text(script, encoding="utf-8")
    subprocess.run(["node", "check.js"], cwd=tmp_path / "web", check=True, timeout=30)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_a_chosen_world_waits_for_a_followed_one(tmp_path: Path) -> None:
    """A load that a person asks for is not lost while the page follows a run, also when that load fails."""
    _run_in_node(tmp_path, SCRIPT)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_the_new_run_form_shows_the_choices_of_the_stage(tmp_path: Path) -> None:
    """The first stage counts too: the page selects it without a change event."""
    _run_in_node(tmp_path, FORM)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_recordings_keep_the_selected_seed_across_polls(tmp_path: Path) -> None:
    _run_in_node(tmp_path, RECORDING)
