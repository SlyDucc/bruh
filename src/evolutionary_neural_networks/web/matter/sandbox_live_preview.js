// Packs queued sandbox edits into ghost instances for the live preview.
// Cell rules mirror the server brush rules in matter/sandbox.py: brush
// offsets clipped to bounds, shell cells skipped unless include_shell,
// box corners order-free, batch flattened. Pure helpers, Node-testable.
const intOf = (value) => {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : null;
};
const isShellCell = (shape, x, y, z) => x === 0 || y === 0 || z === 0
  || x === shape[0] - 1 || y === shape[1] - 1 || z === shape[2] - 1;

export function expandEditCells(edit, shape, maxCells = 2048) {
  const out = [];
  if (!edit || !shape || shape.length < 3) return out;
  const cap = maxCells === undefined || maxCells === null ? 2048 : Math.max(0, Math.trunc(maxCells));
  if (!(cap > 0)) return out;
  const inBounds = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < shape[0] && y < shape[1] && z < shape[2];
  function addBrush(e) {
    const cx = intOf(e.x), cy = intOf(e.y), cz = intOf(e.z);
    if (cx === null || cy === null || cz === null) return;
    const radius = Math.max(0, intOf(e.brush_size ?? 0) || 0);
    const sphere = e.brush_shape === "sphere";
    const includeShell = Boolean(e.include_shell);
    for (let dx = -radius; dx <= radius; dx++) {
      for (let dy = -radius; dy <= radius; dy++) {
        for (let dz = -radius; dz <= radius; dz++) {
          if (out.length >= cap) return;
          if (sphere && dx * dx + dy * dy + dz * dz > radius * radius) continue;
          const x = cx + dx, y = cy + dy, z = cz + dz;
          if (!inBounds(x, y, z)) continue;
          if (!includeShell && isShellCell(shape, x, y, z)) continue;
          out.push([x, y, z]);
        }
      }
    }
  }
  function addBox(e) {
    const fields = ["x", "y", "z"].map((axis) => {
      const a = intOf(e[`${axis}0`]), b = intOf(e[`${axis}1`]);
      return a === null || b === null ? null : [Math.min(a, b), Math.max(a, b)];
    });
    if (fields.some((f) => f === null)) return;
    const includeShell = Boolean(e.include_shell);
    for (let x = fields[0][0]; x <= fields[0][1]; x++) {
      for (let y = fields[1][0]; y <= fields[1][1]; y++) {
        for (let z = fields[2][0]; z <= fields[2][1]; z++) {
          if (out.length >= cap) return;
          if (!inBounds(x, y, z)) continue;
          if (!includeShell && isShellCell(shape, x, y, z)) continue;
          out.push([x, y, z]);
        }
      }
    }
  }
  function addEdit(e) {
    if (!e || out.length >= cap) return;
    if (e.op === "batch") {
      for (const sub of e.edits || []) addEdit(sub);
    } else if (e.op === "paint" || e.op === "erase" || e.op === "heat" || e.op === "charge") {
      addBrush(e);
    } else if (e.op === "box") {
      addBox(e);
    }
  }
  addEdit(edit);
  return out;
}

function editColor(edit, info) {
  const colors = info && info.palette && info.palette.colors;
  if ((edit.op === "paint" || edit.op === "box") && edit.material !== undefined && colors) {
    const rgb = colors[edit.material];
    if (rgb) return [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255];
  }
  if (edit.op === "erase" || edit.op === "box") return [1, 0.3, 0.25];
  if (edit.op === "heat") return Number(edit.delta_temp) < 0 ? [0.35, 0.6, 1] : [1, 0.55, 0.25];
  if (edit.op === "charge") return [0.3, 0.85, 0.9];
  if (edit.op === "spawn") return [1, 0.85, 0.2];
  return [1, 1, 1];
}

function leafEdits(edits, out) {
  for (const edit of edits || []) {
    if (edit && edit.op === "batch") leafEdits(edit.edits, out);
    else if (edit) out.push(edit);
  }
  return out;
}

export function packPendingInstances(edits, info, shape) {
  const values = [];
  for (const edit of leafEdits(edits, [])) {
    const [r, g, b] = editColor(edit, info);
    for (const [x, y, z] of expandEditCells(edit, shape)) {
      values.push(x, y, z, 1.04, 1.04, 1.04, r, g, b, 0.55);
    }
  }
  return Float32Array.from(values); // 10 floats per cell: pos, scale, rgb, alpha
}

export function mergeGhostBuffers(hoverPacked, pendingPacked) {
  const a = hoverPacked && hoverPacked.length ? hoverPacked : new Float32Array(0);
  const b = pendingPacked && pendingPacked.length ? pendingPacked : new Float32Array(0);
  const out = new Float32Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}
