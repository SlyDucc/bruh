"""Run the world loader of the Training page in Node, and check that it sends one load at a time."""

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


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_a_chosen_world_waits_for_a_followed_one(tmp_path: Path) -> None:
    """A load that a person asks for is not lost while the page follows a run, also when that load fails."""
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    (tmp_path / "web/check.js").write_text(SCRIPT, encoding="utf-8")
    subprocess.run(["node", "check.js"], cwd=tmp_path / "web", check=True, timeout=30)
