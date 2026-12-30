// Show the moving daylight field measured at the top of the simulated grid.
import { dequantize } from "./decode.js";
import { overlayColor } from "./view3d/color.js";

export function seasonView(snap, period) {
  if (!period || !snap?.overlays.light) return null;
  const [width, height] = snap.shape;
  // The snapshot after action N contains the light used during action N, including the last action of each year.
  const year = Math.floor(Math.max(0, snap.step - 1) / period) + 1;
  const day = snap.step - (year - 1) * period;
  const sky = Array.from({ length: width }, (_, x) => dequantize(snap.overlays.light, x, height - 1, 0));
  const bodies = snap.agents.filter(a => a.alive).map(({ slot, x }) => ({ slot, x, light: sky[x] }));
  return { year, day, sky, bodies };
}

function color(light) {
  const rgb = overlayColor("light", light).slice(0, 3);
  return `rgb(${rgb.join(",")})`;
}

export function renderSeason(container, snap, period) {
  const view = seasonView(snap, period);
  container.hidden = !view;
  if (!view) return;
  const { year, day, sky, bodies } = view;
  const title = container.querySelector("strong");
  title.textContent = `Year ${year} · step ${day} of ${period}`;
  const strip = container.querySelector(".sky-strip");
  strip.style.background = `linear-gradient(to right, ${sky.map(color).join(",")})`;
  const labels = [];
  const markers = bodies.map(({ slot, x, light }, i) => {
    const node = document.createElement("span");
    node.style.left = `${100 * (x + 0.5) / sky.length}%`;
    node.style.top = i % 2 ? "75%" : "25%";
    node.textContent = slot;
    labels.push(`Agent ${slot} · x ${x} · ${Math.round(light * 100)}%`);
    return node;
  });
  strip.replaceChildren(...markers);
  container.querySelector("small").textContent = !snap.step ? "Step once to sample daylight." :
    labels.join("    ") || "No living agents";
}
