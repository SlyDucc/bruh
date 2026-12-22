// The View card of every mode: cut sliders for each axis, the outer shell, and the overlay with its color scale.
import { overlayColor } from "./view3d/color.js";

const AXES = [["cutX", "x"], ["cutY", "y"], ["cutZ", "z"]];
const SCALE_STEPS = 8;

function scaleGradient(name) {
  const colors = [];
  for (let i = 0; i <= SCALE_STEPS; i++) colors.push(`rgba(${overlayColor(name, i / SCALE_STEPS).join(", ")})`);
  return `linear-gradient(to right, ${colors.join(", ")})`;
}

// `onChange` runs after each change of a cut or the shell. The returned `state` is live:
// { cutX, cutY, cutZ, showShell }, with the last visible index of each axis.
export function createVisibility(onChange) {
  const $ = (id) => document.getElementById(id);
  const state = { cutX: 0, cutY: 0, cutZ: 0, showShell: false };
  const shell = $("show-shell"), scale = $("overlay-scale");
  let shapeKey = "";
  const rows = AXES.map(([key, axis]) => ({ key, axis, slider: $(`cut-${axis}`), out: $(`cut-${axis}-readout`) }));

  const show = ({ key, axis, slider, out }) => {
    slider.value = String(state[key]);
    out.textContent = `${axis} = ${state[key]} / ${slider.max}`;
  };
  const reset = () => {
    for (const row of rows) { state[row.key] = Number(row.slider.max); show(row); }
    state.showShell = shell.checked = false;
  };
  for (const row of rows) {
    row.slider.addEventListener("input", () => { state[row.key] = Number(row.slider.value); show(row); onChange(); });
  }
  shell.addEventListener("change", () => { state.showShell = shell.checked; onChange(); });
  $("reset-cuts").addEventListener("click", () => { reset(); onChange(); });

  return {
    state,
    // A new world of the same size keeps the cuts, so a followed training run stays open at the same place.
    fit(shape) {
      if (shapeKey === shape.join()) return;
      shapeKey = shape.join();
      rows.forEach((row, i) => { row.slider.max = String(shape[i] - 1); });
      reset();
    },
    // `low` and `high` are the texts at the ends of the scale. Without a name, the scale is hidden.
    showScale(name, low, high) {
      scale.hidden = !name;
      if (!name) return;
      $("overlay-low").textContent = low;
      $("overlay-high").textContent = high;
      $("overlay-ramp").style.background = scaleGradient(name);
    },
  };
}
