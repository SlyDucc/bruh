"""Run the sandbox ray pick in Node, and check that the tools reach the visible cells inside a cut."""

import shutil
import subprocess
from pathlib import Path

import pytest

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web/matter"

SCRIPT = """
import assert from "node:assert/strict";
import { pickVoxelWithFace } from "./sandbox/geom3d.js";
const shape = [8, 8, 8], material = new Uint8Array(512).fill(1);
const snap = { shape, material, agents: [] }, info = { palette: { empty: [true, false] } };
const pick = (x, dx, opts) => pickVoxelWithFace([x, 3.5, 3.5], [dx, 0, 0], snap, info, opts);

const face = pick(12, -1, { cutX: 4 });
assert.deepEqual([face.x, face.kind, face.adjacent], [4, "voxel", [5, 3, 3]]);

material.fill(0); // Only air: the ray leaves the visible cells through the cut.
const leave = pick(-4, 1, { cutX: 4 });
assert.deepEqual([leave.x, leave.kind], [5, "cut"]);
assert.equal(pick(12, -1, { cutX: 4 }), null);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed.")
def test_a_ray_reaches_the_cut_face(tmp_path: Path) -> None:
    """A click on a cut face hits the visible cell, and never a hidden cell in front of it."""
    shutil.copytree(WEB, tmp_path / "web")
    (tmp_path / "web/package.json").write_text('{"type": "module"}', encoding="utf-8")
    (tmp_path / "web/check.js").write_text(SCRIPT, encoding="utf-8")
    subprocess.run(["node", "check.js"], cwd=tmp_path / "web", check=True, timeout=30)
