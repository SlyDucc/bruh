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
    ...(raw.pose ? { pose: raw.pose[i] } : {}),
    facing: raw.facing ? raw.facing[i] : 0,
    energy: raw.energy ? raw.energy[i] : 0,
    health: raw.health ? raw.health[i] : 0,
    oxygen: raw.oxygen?.[i] ?? 1,
    body_temp: raw.body_temp ? raw.body_temp[i] : 0,
    grounded: raw.grounded ? raw.grounded[i] : false,
    inv_has: raw.inv_has ? raw.inv_has[i] : false,
    inv_mat: raw.inv_mat ? raw.inv_mat[i] : 0,
    inv_count: raw.inv_count ? raw.inv_count[i] : 0,
  }));
}

// Smallest span a snapshot overlay range may have, in overlay units. The
// floor stops a uniform snapshot (all cells equal) from dividing by zero and
// from amplifying quantization noise into full-scale tint.
export const SPAN_FLOORS = { temp: 1.0, light: 0.05, odor: 0.05, sound: 0.05 };

// The dequantized range of one snapshot layer, widened to the span floor
// around its midpoint when the snapshot span is smaller than the floor.
// Falls back to the payload lo/hi when either is not finite or data is empty.
export function snapshotRange(name, lo, hi, data) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !data || data.length === 0) {
    return { lo, hi };
  }
  let qMin = 255, qMax = 0;
  for (let i = 0; i < data.length; i++) {
    const q = data[i];
    if (q < qMin) qMin = q;
    if (q > qMax) qMax = q;
  }
  const vMin = lo + (qMin / 255) * (hi - lo);
  const vMax = lo + (qMax / 255) * (hi - lo);
  let rLo = Math.min(vMin, vMax);
  let rHi = Math.max(vMin, vMax);
  const floor = SPAN_FLOORS[name] !== undefined ? SPAN_FLOORS[name] : 0.05;
  if (rHi - rLo < floor) {
    const mid = (rLo + rHi) / 2;
    rLo = mid - floor / 2;
    rHi = mid + floor / 2;
  }
  return { lo: rLo, hi: rHi };
}

export function decodeSnapshot(raw) {
  const shape = raw.shape || [0, 0, 0];
  const overlays = {};
  for (const [name, layer] of Object.entries(raw.overlays || {})) {
    const data = decodeBase64Bytes(layer.data || "");
    overlays[name] = {
      lo: layer.lo,
      hi: layer.hi,
      range: snapshotRange(name, layer.lo, layer.hi, data),
      shape: layer.shape,
      worldShape: shape,
      data,
    };
  }
  return {
    step: raw.step,
    tick: raw.tick,
    shape,
    material: decodeBase64Bytes(raw.material || ""),
    burning: raw.burning ? decodeBase64Bytes(raw.burning) : null,
    topMaterial: decodeBase64Bytes(raw.top_material || ""),
    topY: decodeBase64Bytes(raw.top_y || ""),
    overlays,
    agents: normalizeAgents(raw.agents),
    foraging: raw.foraging,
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

// Normalized 0..1 position of a cell within the snapshot range computed at
// decode time, so a narrow snapshot (for example a 20 C world on a broad
// 0..1000 C payload scale) still spans the full tint ramp. Falls back to
// the payload-normalized t when no snapshot range is present.
export function overlaySnapshotT(overlay, x, y, z) {
  const at = overlayAt(overlay, x, y, z);
  const range = overlay.range;
  if (!range || !Number.isFinite(range.lo) || !Number.isFinite(range.hi)) return at.t;
  const span = range.hi - range.lo;
  if (!(span > 0) || !Number.isFinite(at.value)) return at.t;
  return Math.min(1, Math.max(0, (at.value - range.lo) / span));
}

export function burningAt(bits, index) {
  return Boolean(bits && (bits[index >> 3] & (1 << (index & 7))));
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
