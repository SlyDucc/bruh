"""Check the material order from the server palette through WebGL upload and voxel packing."""

import json
from pathlib import Path

from _node import needs_node, run_in_node

from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.render import palette_info

CHECK = """
import { uploadFaces } from "./view3d/gl.js";
import { packInstances, INSTANCE_OFFSETS, INSTANCE_STRIDE } from "./view3d/geom.js";

let image;
const gl = {
  TEXTURE_2D_ARRAY: 1, R8: 2, RED: 3, UNSIGNED_BYTE: 4,
  bindTexture() {}, pixelStorei() {}, texParameteri() {}, generateMipmap() {},
  texImage3D(...args) { image = args; },
};
uploadFaces(gl, {}, palette);
const { side, data } = palette.textures;
assert.deepEqual(image.slice(0, 9), [1, 0, 2, side, side, palette.names.length, 0, 3, 4]);
assert.deepEqual([...image[9]], [...Buffer.from(data, "base64")]);
assert.equal(image[9].length, side * side * palette.names.length);

const brick = palette.names.indexOf("brick"), water = palette.names.indexOf("water");
const material = Uint8Array.of(brick, water);
const snap = { shape: [2, 1, 1], material };
const pack = () => packInstances(snap, { palette }, { showShell: true }, "none");
const first = pack();
assert.deepEqual([first.opaqueCount, first.translucentCount], [1, 1]);
assert.equal(first.opaque[INSTANCE_OFFSETS.scale], brick);
assert.equal(first.translucent[INSTANCE_OFFSETS.scale], water);
assert.ok(first.translucent[INSTANCE_STRIDE - 1] < 1);

// Equal colors must not cause one texture to replace another.
palette.colors[water] = palette.colors[brick];
const second = packInstances(snap, { palette: { ...palette } }, { showShell: true }, "none");
assert.equal(second.translucent[INSTANCE_OFFSETS.scale], water);
assert.equal(second.translucent[INSTANCE_OFFSETS.color], second.opaque[INSTANCE_OFFSETS.color]);
uploadFaces(gl, {}, null);
assert.deepEqual(image.slice(3, 6), [1, 1, 1]);
assert.deepEqual([...image[9]], [255]);
"""


@needs_node
def test_texture_array_and_material_layers(tmp_path: Path) -> None:
    palette = json.dumps(palette_info(compile_catalog()))
    run_in_node(tmp_path, f"const palette = {palette};\n{CHECK}")
