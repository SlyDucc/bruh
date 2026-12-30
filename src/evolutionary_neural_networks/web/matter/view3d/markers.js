// Agent body, cap, facing-nose, and selection instance packing for the 3D view, and agent picking.
import { rgb01 } from "./color.js";
import { growScratch, makeScratch, putInstance } from "./geom.js";

// Body box offset and scale inside the cell. Picking tests the same box that is drawn.
const BODY = [[0.15, 0.05, 0.15], [0.7, 0.9, 0.7]];
// A plain body can look like a block of fruit or plant. No material has a cap, so the cap marks an agent.
const CAP = [[0.28, 0.95, 0.28], [0.44, 0.06, 0.44]];
// Facing nose offset and scale per facing (0 +x, 1 +z, 2 -x, 3 -z).
const NOSES = [
  [[0.85, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, 0.85], [0.24, 0.24, 0.32]],
  [[-0.17, 0.45, 0.38], [0.32, 0.24, 0.24]],
  [[0.38, 0.45, -0.17], [0.24, 0.24, 0.32]],
];
const DARK = [0.05, 0.05, 0.05];
const LIGHT = [1, 1, 1];

function isAgentDrawn(agent, cutX, cutY, cutZ) {
  return Boolean(agent && agent.alive && agent.x <= cutX && agent.y <= cutY && agent.z <= cutZ);
}

function position(agent) {
  const [x, y, z] = agent.pose || [0, 0, 0];
  return [agent.x + x, agent.y + y, agent.z + z];
}

function nose(agent) {
  if (!agent.pose) return NOSES[agent.facing] || NOSES[0];
  const heading = (agent.facing + agent.pose[6] + agent.pose[8]) * Math.PI / 2;
  const pitch = agent.pose[7] * Math.PI / 2;
  const radius = 0.55 * Math.cos(pitch);
  return [[0.38 + radius * Math.cos(heading), 0.43 + 0.55 * Math.sin(pitch), 0.38 + radius * Math.sin(heading)],
    [0.24, 0.24, 0.24]];
}

function bodyEntry(origin, dir, agent) {
  const cell = position(agent);
  let near = 0, far = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    const low = cell[axis] + BODY[0][axis], high = low + BODY[1][axis];
    if (Math.abs(dir[axis]) < 1e-12) {
      if (origin[axis] < low || origin[axis] > high) return null;
      continue;
    }
    const a = (low - origin[axis]) / dir[axis], b = (high - origin[axis]) / dir[axis];
    near = Math.max(near, Math.min(a, b));
    far = Math.min(far, Math.max(a, b));
  }
  if (near > far) return null;
  return origin.map((value, i) => Math.floor(value + (near + 1e-7) * dir[i]));
}

// Returns `at(cell)`: the drawn agent in that cell whose body the ray hits, or null.
export function agentPicker(origin, dir, snap, opts) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const { cutX = sizeX - 1, cutY = sizeY - 1, cutZ = sizeZ - 1 } = opts || {};
  const hits = [];
  for (const agent of snap.agents || []) {
    if (!isAgentDrawn(agent, cutX, cutY, cutZ)) continue;
    const entry = bodyEntry(origin, dir, agent);
    if (entry) hits.push({ entry, agent });
  }
  return (cell) => hits.find(({ entry }) => entry.every((value, i) => value === cell[i]))?.agent || null;
}

export function packMarkers(snap, opts, selected, paletteColors, scratch) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  const o = opts || {};
  const cutX = o.cutX === undefined ? sizeX - 1 : o.cutX;
  const cutY = o.cutY === undefined ? sizeY - 1 : o.cutY;
  const cutZ = o.cutZ === undefined ? sizeZ - 1 : o.cutZ;
  const agents = snap.agents || [];
  let visible = 0;
  for (const agent of agents) {
    if (isAgentDrawn(agent, cutX, cutY, cutZ)) visible += 1;
  }
  const box = growScratch(scratch || makeScratch(), visible * 3 + 1);
  const styles = [];
  for (let slot = 0; slot < 8; slot++) {
    const rgb = rgb01((paletteColors || [])[slot]);
    const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    styles.push({ rgb, accent: lum > 0.55 ? DARK : LIGHT });
  }
  let opaqueCount = 0;
  for (const agent of agents) {
    if (!isAgentDrawn(agent, cutX, cutY, cutZ)) continue;
    const { rgb, accent } = styles[((agent.slot % 8) + 8) % 8];
    const [x, y, z] = position(agent);
    for (const [[off, scale], color] of [[BODY, rgb], [CAP, accent], [nose(agent), accent]]) {
      putInstance(box.opaque, opaqueCount++, x + off[0], y + off[1], z + off[2],
        scale[0], scale[1], scale[2], color[0], color[1], color[2], 1);
    }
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
