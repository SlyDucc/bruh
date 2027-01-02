// Resolves palette arrays and CSS token colors to [r, g, b] in 0..1.
export function rgb01(color, fallback = [1, 1, 1]) {
  if (Array.isArray(color) || ArrayBuffer.isView(color)) {
    return [0, 1, 2].map((i) => {
      const value = Number(color[i]) || 0;
      return value > 1 ? value / 255 : value;
    });
  }
  if (typeof color === "string") {
    const text = color.trim();
    let match = text.match(/^#([0-9a-f]{6})$/i);
    if (match) {
      const n = parseInt(match[1], 16);
      return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
    }
    match = text.match(/^#([0-9a-f]{3})$/i);
    if (match) return [...match[1]].map((ch) => parseInt(ch + ch, 16) / 255);
    match = text.match(/rgba?\(([^)]+)\)/);
    if (match) {
      const parts = match[1].split(",").map((part) => Number(part));
      return [0, 1, 2].map((i) => (parts[i] > 1 ? parts[i] / 255 : parts[i] || 0));
    }
  }
  return fallback;
}

export function parseColor(text, fallback) {
  return rgb01(text, fallback);
}

// Use the same flame tint as the camera in bindings/senses/camera.h.
export function flameColor(r, g, b) {
  return [0.25 * r + 0.75 * 255, 0.25 * g + 0.75 * 120, 0.25 * b];
}

const RAMPS = {
  temp: { maxAlpha: 0.55, stops: [[41, 76, 200], [240, 180, 60], [200, 40, 30]] },
  light: { maxAlpha: 0.55, stops: [[10, 10, 30], [250, 215, 90]] },
  odor: { maxAlpha: 0.6, stops: [[0, 0, 0], [20, 190, 150]] },
  sound: { maxAlpha: 0.6, stops: [[0, 0, 0], [170, 90, 230]] },
};

function clamp01(t) {
  return Math.min(1, Math.max(0, t));
}

// Shared by the 2D slices and 3D voxels: [r, g, b, alpha] at normalized t.
export function overlayColor(name, t) {
  const ramp = RAMPS[name];
  if (!ramp) return [0, 0, 0, 0];
  const stops = ramp.stops, pos = clamp01(t) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(pos)), frac = pos - i;
  const a = stops[i], b = stops[i + 1];
  const mix = (k) => Math.round(a[k] + (b[k] - a[k]) * frac);
  return [mix(0), mix(1), mix(2), ramp.maxAlpha * clamp01(t)];
}
