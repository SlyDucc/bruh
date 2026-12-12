// Agent body, facing-nose, and selection instance packing for the 3D view.
import { rgb01 } from "./color3d.js";
import { growScratch, makeScratch, putInstance } from "./geom3d.js";

// Facing nose offset and scale per facing (0 +x, 1 +z, 2 -x, 3 -z).
const NOSES = [
  [[0.85, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, 0.85], [0.24, 0.24, 0.32]],
  [[-0.17, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, -0.17], [0.24, 0.24, 0.32]],
];
const DARK = [0.05, 0.05, 0.05];
const LIGHT = [1, 1, 1];

export function packMarkers(snap, opts, selected, paletteColors, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const o = opts || {};
  const cutX = o.cutX === undefined ? sizeX - 1 : o.cutX;
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  const agents = snap.agents || [];
  let visible = 0;
  for (const agent of agents) {
    if (agent && agent.alive && agent.x <= cutX && agent.y <= cutY && agent.z <= cutZ) visible += 1;
  }
  const box = growScratch(scratch || makeScratch(), visible * 2 + 1);
  const styles = [];
  for (let slot = 0; slot < 8; slot++) {
    const rgb = rgb01((paletteColors || [])[slot]);
    const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    styles.push({ rgb, accent: lum > 0.55 ? DARK : LIGHT });
  }
  let opaqueCount = 0;
  for (const agent of agents) {
    if (!agent || !agent.alive || agent.x > cutX || agent.y > cutY || agent.z > cutZ) continue;
    const { rgb, accent } = styles[((agent.slot % 8) + 8) % 8];
    putInstance(box.opaque, opaqueCount++, agent.x + 0.15, agent.y + 0.05, agent.z + 0.15,
      0.7, 0.9, 0.7, rgb[0], rgb[1], rgb[2], 1);
    const [off, scale] = NOSES[agent.facing] || NOSES[0];
    putInstance(box.opaque, opaqueCount++, agent.x + off[0], agent.y + off[1], agent.z + off[2],
      scale[0], scale[1], scale[2], accent[0], accent[1], accent[2], 1);
  }
  let translucentCount = 0;
  if (selected && selected.x >= 0 && selected.y >= 0 && selected.z >= 0
      && selected.x < sizeX && selected.y < sizeY && selected.z < sizeZ) {
    putInstance(box.translucent, 0, selected.x - 0.04, selected.y - 0.04, selected.z - 0.04,
      1.08, 1.08, 1.08, 1, 0.85, 0.2, 0.35);
    translucentCount = 1;
  }
  return { opaque: box.opaque, opaqueCount, translucent: box.translucent, translucentCount };
}
