"""Contract tests for the PR 73 live-sandbox web fixes.

One Node contract test per review fix owned by the web slice: epoch
tagging, stale-poll suppression, edits bypassing the optimistic control
machine, ticks-select sync, and the committed-ghost hold until the first
snapshot. Mirrors the harness in test_sandbox_live_web.py and skips only
when node is absent.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

REPO = Path(__file__).resolve().parents[2]
WEB = Path(evolutionary_neural_networks.__file__).parent / "web"
NODE = shutil.which("node")


def run_node(source: str) -> None:
    result = subprocess.run(
        [NODE, "--experimental-default-type=module", "--input-type=module", "-e", source],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


EPOCH_JS = r"""
import assert from "node:assert/strict";
import { createEditQueue, tagEditBatch } from "./src/evolutionary_neural_networks/web/matter/sandbox_edits.js";

// Pure tagging shapes: single edits carry epoch beside their own fields,
// batches carry epoch beside op/edits, null/undefined leave no epoch key.
assert.deepEqual(tagEditBatch([{ op: "paint", x: 1 }], 7), { op: "paint", x: 1, epoch: 7 });
assert.deepEqual(tagEditBatch([{ op: "paint", x: 1 }, { op: "erase", x: 2 }], 7),
  { op: "batch", epoch: 7, edits: [{ op: "paint", x: 1 }, { op: "erase", x: 2 }] });
assert.deepEqual(tagEditBatch([{ op: "paint", x: 1 }], null), { op: "paint", x: 1 });
assert.deepEqual(tagEditBatch([{ op: "paint", x: 1 }, { op: "erase", x: 2 }], undefined),
  { op: "batch", edits: [{ op: "paint", x: 1 }, { op: "erase", x: 2 }] });
assert.ok(!("epoch" in tagEditBatch([{ op: "paint", x: 1 }], null)));

// Pump-time tagging: the epoch is read when the batch is sent, not at push.
let epoch = 3;
const sent = [];
const queue = createEditQueue(async (edit) => { sent.push(edit); }, { delay: 1, getEpoch: () => epoch });
queue.push({ op: "paint", x: 1 });
epoch = 9;
await queue.flush();
assert.deepEqual(sent, [{ op: "paint", x: 1, epoch: 9 }]);
sent.length = 0;
queue.push({ op: "paint", x: 1 });
queue.push({ op: "erase", x: 2 });
await queue.flush();
assert.deepEqual(sent, [{ op: "batch", epoch: 9, edits: [{ op: "paint", x: 1 }, { op: "erase", x: 2 }] }]);

// Null epoch from getEpoch stays untagged, as does the no-getEpoch default.
const sentNull = [];
const queueNull = createEditQueue(async (edit) => { sentNull.push(edit); },
  { delay: 1, getEpoch: () => null });
queueNull.push({ op: "paint", x: 1 });
queueNull.push({ op: "erase", x: 2 });
await queueNull.flush();
assert.deepEqual(sentNull, [{ op: "batch", edits: [{ op: "paint", x: 1 }, { op: "erase", x: 2 }] }]);
const sentDefault = [];
const queueDefault = createEditQueue(async (edit) => { sentDefault.push(edit); }, { delay: 1 });
queueDefault.push({ op: "paint", x: 5 });
await queueDefault.flush();
assert.deepEqual(sentDefault, [{ op: "paint", x: 5 }]);
"""

STALE_POLL_JS = r"""
import assert from "node:assert/strict";
import { createPlaybarController, isStalePoll }
  from "./src/evolutionary_neural_networks/web/matter/playbar.js";

// Pure helper: a poll is stale iff a seq was captured and it has moved on.
assert.equal(isStalePoll(0, 1), true);
assert.equal(isStalePoll(1, 1), false);
assert.equal(isStalePoll(undefined, 3), false);
assert.equal(isStalePoll(2, 0), true);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let releaseStatus, statusCalls = 0;
const statusGate = new Promise((resolve) => { releaseStatus = resolve; });
globalThis.fetch = async (url) => {
  if (url !== "/api/status")
    return { ok: true, json: async () => ({ paused: true, status: "paused", step: 3, tick: 1 }) };
  statusCalls += 1;
  if (statusCalls === 1) {
    await statusGate;
    return { ok: true, json: async () => ({ paused: false, status: "running", step: 0, tick: 0 }) };
  }
  return { ok: true, json: async () => ({ paused: true, status: "paused", step: 4, tick: 2 }) };
};
const playbar = createPlaybarController({}, { autoPoll: false });
const pendingPoll = playbar.pollStatus();
await sleep(5);
await playbar.post({ action: "pause" });
assert.equal(playbar.getStatus().paused, true);
assert.equal(playbar.getStatus().step, 3);
const seqAfterPause = playbar.getControlSeq();
assert.ok(seqAfterPause >= 1, "control post bumps controlSeq");
releaseStatus();
await pendingPoll;
assert.equal(playbar.getStatus().paused, true, "stale poll must not overwrite the pause");
assert.equal(playbar.getStatus().step, 3, "stale poll step ignored");
assert.equal(playbar.onPollStatus({ paused: false, status: "running", step: 9 }, seqAfterPause - 1), false);
assert.equal(playbar.getStatus().step, 3);
await playbar.pollStatus();
assert.equal(playbar.getStatus().step, 4, "fresh poll applies again");
assert.equal(playbar.onPollStatus({ paused: true, status: "paused", step: 5, tick: 2 }), true);
assert.equal(playbar.getStatus().step, 5);
"""


EDIT_BYPASS_JS = r"""
import assert from "node:assert/strict";
import { createControlState, createPlaybarController }
  from "./src/evolutionary_neural_networks/web/matter/playbar.js";

// Pure guard: an edit through applyOptimistic leaves no pending slot, so
// polls still adopt and no rollback coupling exists for edits.
const cs = createControlState({ paused: true, status: "paused", step: 2 });
cs.applyOptimistic({ action: "edit", edit: { op: "paint" } });
assert.equal(cs.getStatus().paused, true);
assert.equal(cs.adoptPoll({ paused: true, status: "paused", step: 3 }), true);
assert.equal(cs.getStatus().step, 3);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let releasePause;
const pauseGate = new Promise((resolve) => { releasePause = resolve; });
globalThis.fetch = async (_url, opts) => {
  const body = JSON.parse(opts.body);
  if (body.action === "pause") {
    await pauseGate;
    return { ok: true, json: async () => ({ paused: true, status: "paused", step: 7, tick: 1 }) };
  }
  return { ok: false, json: async () => ({ error: "edit boom" }) };
};
const playbar = createPlaybarController({}, { autoPoll: false });
const pendingPause = playbar.post({ action: "pause" });
await sleep(5);
assert.equal(playbar.getStatus().paused, true);
await playbar.post({ action: "edit", edit: { op: "paint", x: 1, y: 1, z: 1 } });
assert.equal(playbar.getStatus().paused, true, "failed edit must not roll back pause");
assert.equal(playbar.getStatus().status, "paused");
releasePause();
await pendingPause;
assert.equal(playbar.getStatus().paused, true);
assert.equal(playbar.getStatus().step, 7, "pause reconcile still lands after the edit");

globalThis.fetch = async (_url, opts) => {
  const body = JSON.parse(opts.body);
  if (body.action === "pause") return { ok: false, json: async () => ({ error: "pause boom" }) };
  return { ok: true, json: async () => ({ paused: false, status: "running", step: 1, tick: 0 }) };
};
const second = createPlaybarController({}, { autoPoll: false });
await second.post({ action: "edit", edit: { op: "paint", x: 1, y: 1, z: 1 } });
const pendingSecond = second.post({ action: "pause" });
assert.equal(second.getStatus().paused, true);
await pendingSecond;
assert.equal(second.getStatus().paused, false, "failed pause rolls back");
assert.equal(second.getStatus().step, 1, "edit-adopted status survives the pause rollback");
"""

TICKS_JS = r"""
import assert from "node:assert/strict";
import { syncTicksSelect } from "./src/evolutionary_neural_networks/web/matter/sandbox_live.js";

function fakeSelect(values) {
  return { options: values.map((value) => ({ value })), value: values[0] || "",
    appendChild(option) { this.options.push(option); } };
}
const select = fakeSelect(["1", "2", "4"]);
for (const ticks of [1, 2, 4, 7, 16, 7, 1]) {
  assert.equal(syncTicksSelect(select, ticks), true, `sync ${ticks}`);
  assert.equal(select.value, String(ticks), `value ${ticks}`);
  assert.ok(select.options.some((option) => option.value === String(ticks)), `option ${ticks}`);
}
assert.deepEqual(select.options.map((option) => option.value), ["1", "2", "4", "7", "16"]);
assert.equal(syncTicksSelect(select, null), false);
assert.equal(select.value, "1");
assert.equal(syncTicksSelect(select, undefined), false);
assert.equal(syncTicksSelect(select, "16"), true);
assert.equal(select.value, "16");
assert.equal(syncTicksSelect(null, 7), false);
const empty = fakeSelect([]);
assert.equal(syncTicksSelect(empty, 7), true);
assert.equal(empty.value, "7");
assert.deepEqual(empty.options.map((option) => option.value), ["7"]);
"""


GHOST_JS = r"""
import assert from "node:assert/strict";
import { INSTANCE_STRIDE } from "./src/evolutionary_neural_networks/web/matter/geom3d.js";
import { createSandboxLive } from "./src/evolutionary_neural_networks/web/matter/sandbox_live.js";

let active = [];
const ghosts = [];
const edit = { op: "paint", x: 3, y: 3, z: 3, material: 1, brush_size: 0,
  brush_shape: "cube", include_shell: false };
const info = { shape: [8, 8, 8], palette: { colors: [[0, 0, 0], [200, 100, 50]] } };
const live = createSandboxLive({ view3d: { setGhost(packed) { ghosts.push(packed); } }, info,
  editQueue: { activeEdits: () => active }, getStatus: () => null });
const lastGhost = () => ghosts[ghosts.length - 1];

live.view3d.setGhost(Float32Array.from(Array(10).fill(9)));
assert.equal(lastGhost().length, INSTANCE_STRIDE);
active = [edit];
live.onChange();
assert.equal(lastGhost().length, 2 * INSTANCE_STRIDE);
assert.deepEqual([...lastGhost().subarray(10, 13)], [3, 3, 3]);
active = [];
live.onBatchCommitted(12, [edit]);
assert.equal(lastGhost().length, 2 * INSTANCE_STRIDE, "committed ghost kept after commit");
assert.deepEqual([...lastGhost().subarray(10, 13)], [3, 3, 3]);
live.onChange();
assert.equal(lastGhost().length, 2 * INSTANCE_STRIDE, "still kept before the snapshot");
live.onSnapshot();
assert.equal(lastGhost().length, INSTANCE_STRIDE, "first snapshot clears the committed ghost");
assert.deepEqual([...lastGhost()], Array(10).fill(9));
live.onSnapshot();
assert.equal(lastGhost().length, INSTANCE_STRIDE);
"""


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_epoch_tagging_shape_and_untagged_default_node() -> None:
    run_node(EPOCH_JS)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_stale_poll_suppression_node() -> None:
    run_node(STALE_POLL_JS)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_edit_bypass_optimistic_machine_node() -> None:
    run_node(EDIT_BYPASS_JS)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_ticks_select_sync_shows_real_value_node() -> None:
    run_node(TICKS_JS)


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_committed_ghost_kept_until_snapshot_node() -> None:
    run_node(GHOST_JS)


def test_owned_modules_stay_under_line_caps() -> None:
    caps = {
        "matter/playbar.js": 220,
        "matter/playbar_controller.js": 400,
        "matter/sandbox_edits.js": 100,
        "matter/sandbox_live.js": 200,
        "matter/sandbox_live_preview.js": 400,
        "matter/sandbox_ui.js": 380,
    }
    for name, cap in caps.items():
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < cap, name
    for name in ("matter/playbar_controller.js", "matter/sandbox_live_preview.js"):
        first = next(line for line in (WEB / name).read_text().splitlines() if line.strip())
        assert first.lstrip().startswith("//"), name


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_owned_js_syntax_node_check() -> None:
    for name in (
        "matter/playbar.js",
        "matter/playbar_controller.js",
        "matter/sandbox_edits.js",
        "matter/sandbox_live.js",
        "matter/sandbox_live_preview.js",
        "matter/sandbox_ui.js",
        "matter/main.js",
    ):
        result = subprocess.run([NODE, "--check", str(WEB / name)], capture_output=True, text=True)
        assert result.returncode == 0, f"{name}: {result.stdout}\n{result.stderr}"
