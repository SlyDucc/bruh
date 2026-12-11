// Pure decoding helpers for the matter viewer snapshot payload.
// The server sends base64 uint8 arrays; this module turns them into typed
// arrays and answers per-cell queries. It touches no DOM.

export function decodeBase64Bytes(text) {
  const bin = atob(text);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

// The agents field arrives either as a list of plain objects or as parallel
// arrays keyed by field name. Normalize both shapes to a list of objects.
function normalizeAgents(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) return raw;
  const slots = raw.slot || [];
  return slots.map((slot, i) => ({
    slot,
    alive: raw.alive ? raw.alive[i] : true,
    x: raw.x ? raw.x[i] : 0,
    y: raw.y ? raw.y[i] : 0,
    z: raw.z ? raw.z[i] : 0,
    facing: raw.facing ? raw.facing[i] : 0,
    energy: raw.energy ? raw.energy[i] : 0,
    health: raw.health ? raw.health[i] : 0,
    body_temp: raw.body_temp ? raw.body_temp[i] : 0,
    grounded: raw.grounded ? raw.grounded[i] : false,
    inv_has: raw.inv_has ? raw.inv_has[i] : false,
    inv_mat: raw.inv_mat ? raw.inv_mat[i] : 0,
  }));
}

export function decodeSnapshot(raw) {
  const shape = raw.shape || [0, 0, 0];
  const overlays = {};
  for (const [name, layer] of Object.entries(raw.overlays || {})) {
    overlays[name] = {
      lo: layer.lo,
      hi: layer.hi,
      shape: layer.shape,
      worldShape: shape,
      data: decodeBase64Bytes(layer.data || ""),
    };
  }
  return {
    step: raw.step,
    tick: raw.tick,
    shape,
    material: decodeBase64Bytes(raw.material || ""),
    topMaterial: decodeBase64Bytes(raw.top_material || ""),
    topY: decodeBase64Bytes(raw.top_y || ""),
    overlays,
    agents: normalizeAgents(raw.agents),
  };
}

// Index into an overlay at world cell (x, y, z). A full-resolution layer
// indexes the cell itself; a coarse layer (half resolution per axis) indexes
// the cell shifted right by one bit on each axis that is half size.
export function overlayIndex(overlay, x, y, z) {
  const [sx, sy, sz] = overlay.shape;
  const world = overlay.worldShape || [sx, sy, sz];
  const cx = sx === world[0] ? x : x >> 1;
  const cy = sy === world[1] ? y : y >> 1;
  const cz = sz === world[2] ? z : z >> 1;
  return (cz * sy + cy) * sx + cx;
}

// The exact dequantized value and the normalized 0..1 position of a cell.
export function overlayAt(overlay, x, y, z) {
  const t = overlay.data[overlayIndex(overlay, x, y, z)] / 255;
  return { t, value: overlay.lo + t * (overlay.hi - overlay.lo) };
}

export function dequantize(overlay, x, y, z) {
  return overlayAt(overlay, x, y, z).value;
}

export function materialAt(snap, x, y, z) {
  const [sizeX, sizeY, sizeZ] = snap.shape;
  if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) return -1;
  return snap.material[(z * sizeY + y) * sizeX + x];
}

export function topAt(snap, x, z) {
  const [sizeX, , sizeZ] = snap.shape;
  if (x < 0 || z < 0 || x >= sizeX || z >= sizeZ) return { material: -1, topY: 0 };
  const i = z * sizeX + x;
  return { material: snap.topMaterial[i], topY: snap.topY[i] };
}
