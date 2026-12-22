"""Run the playbar status text in Node, and check what it says about the end of an episode."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web/matter"

SCRIPT = """
import assert from "node:assert/strict";
import { statusText } from "./playbar.js";
const text = (step, episode_steps, paused = true) =>
  Object.values(statusText({ status: paused ? "paused" : "running", paused, step, episode_steps })).join(" / ");
assert.equal(text(7, 20, false), "running / Step 7 of 20");
assert.equal(text(7, 20), "paused / Step 7 of 20");
assert.equal(text(20, 20), "Episode ended / Step 20 of 20");
assert.equal(text(42, 20), "Episode ended / Step 42"); // The limit came back on after the end of the episode.
assert.equal(text(42, null), "paused / Step 42");
assert.equal(text(42, undefined), "paused / Step 42");
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_status_text_shows_the_end_of_an_episode(tmp_path: Path) -> None:
    """The text shows a limit only while one applies, and says when the episode ended."""
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    (tmp_path / "web/check.js").write_text(SCRIPT, encoding="utf-8")
    subprocess.run(["node", "check.js"], cwd=tmp_path / "web", check=True, timeout=30)
