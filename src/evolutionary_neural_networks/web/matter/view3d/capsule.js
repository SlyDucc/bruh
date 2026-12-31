// Continuous body geometry shared by the map, WebGL mesh, and analytic ray picker.
export const BODY_RADIUS = 0.35;
export const BODY_HEIGHT = 0.9;
export const HALF_SEGMENT = BODY_HEIGHT / 2 - BODY_RADIUS;

export function bodyCenter(agent) {
  const [x, y, z] = agent.pose;
  return [agent.x + x + 0.5, agent.y + y + BODY_HEIGHT / 2, agent.z + z + 0.5];
}

export function gaze(agent) {
  const heading = (agent.facing + agent.pose[6] + agent.pose[8]) * Math.PI / 2;
  const pitch = agent.pose[7] * Math.PI / 2;
  return [Math.cos(pitch) * Math.cos(heading), Math.sin(pitch), Math.cos(pitch) * Math.sin(heading)];
}

export function capsuleMesh() {
  const positions = [], normals = [], sides = 32, rings = 8;
  const rim = (i, y, radius, up) => {
    const angle = (i % sides) * 2 * Math.PI / sides;
    const x = radius * Math.cos(angle), z = radius * Math.sin(angle);
    return {
      point: [BODY_RADIUS * x, y + BODY_RADIUS * up, BODY_RADIUS * z],
      normal: [x, up, z],
    };
  };
  const add = (a, b, c) => {
    positions.push(...a.point, ...b.point, ...c.point);
    normals.push(...a.normal, ...b.normal, ...c.normal);
  };
  let previous;
  for (const sign of [-1, 1]) {
    for (let ring = 0; ring <= rings; ring++) {
      const latitude = (sign < 0 ? ring - rings : ring) * Math.PI / (2 * rings);
      const radius = Math.abs(latitude) === Math.PI / 2 ? 0 : Math.cos(latitude);
      const next = Array.from({ length: sides }, (_, i) =>
        rim(i, sign * HALF_SEGMENT, radius, Math.sin(latitude)));
      if (previous) {
        // Both equators share their normals with the straight section. Each pole needs one triangle per side.
        for (let i = 0; i < sides; ++i) {
          const j = (i + 1) % sides;
          if (radius) add(previous[i], next[i], next[j]);
          if (previous[i].normal[1] !== -1) add(previous[i], next[j], previous[j]);
        }
      }
      previous = next;
    }
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals) };
}

function sphereEntry(x, y, z, dir, speed2) {
  const [dx, dy, dz] = dir;
  const b = x * dx + y * dy + z * dz;
  const c = x * x + y * y + z * z - BODY_RADIUS ** 2;
  if (c <= 0) return 0;
  const d = b * b - speed2 * c;
  return b >= 0 || d < 0 ? Infinity : (-b - Math.sqrt(d)) / speed2;
}

export function capsuleEntry(origin, dir, agent) {
  const [cx, cy, cz] = bodyCenter(agent);
  const x = origin[0] - cx, y = origin[1] - cy, z = origin[2] - cz;
  const [dx, dy, dz] = dir;
  const a = dx * dx + dz * dz, b = x * dx + z * dz;
  const c = x * x + z * z - BODY_RADIUS ** 2;
  if (c <= 0 && Math.abs(y) <= HALF_SEGMENT) return 0;
  const d = b * b - a * c;
  if (d < 0) return null;
  if (a > 0) {
    const near = (-b - Math.sqrt(d)) / a;
    if (near >= 0 && Math.abs(y + near * dy) <= HALF_SEGMENT) return near;
  }
  const speed2 = a + dy * dy;
  const top = sphereEntry(x, y - HALF_SEGMENT, z, dir, speed2);
  const bottom = sphereEntry(x, y + HALF_SEGMENT, z, dir, speed2);
  const hit = Math.min(top, bottom);
  return Number.isFinite(hit) ? hit : null;
}
