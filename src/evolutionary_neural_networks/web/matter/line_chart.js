// Draw one small line chart of named series over generations, with a legend that reads out the hovered generation.
// The page logo gives the SVG namespace, because the JS modules hold no URLs (test_js_has_no_forbidden_constructs).
const NS = document.querySelector("svg").namespaceURI;
const W = 320, H = 120, LEFT = 52, RIGHT = 8, TOP = 8, BOTTOM = 20;

function el(tag, attrs, parent, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  parent?.append(node);
  return node;
}

export const short = value => String(Number(value.toPrecision(3)));

// Rows without a held-out evaluation carry no value, so the readout uses the latest one at or before `index`.
function valueAt(values, index, gens, axis) {
  let measured = index;
  while (measured >= 0 && values[measured] == null) measured--;
  if (measured < 0) return "–";
  const value = short(values[measured]);
  return measured === index ? value : `${value} (${axis.short} ${gens[measured]})`;
}

function extent(series) {
  let low = Infinity, high = -Infinity;
  for (const s of series) {
    for (const v of s.values) {
      if (v == null) continue;
      if (v < low) low = v;
      if (v > high) high = v;
    }
  }
  if (low > 0 && low < high / 2) low = 0;
  if (low === high) [low, high] = [low - 1, high + 1];
  return [low, high];
}

function legend(series) {
  const list = document.createElement("ul");
  const cells = series.map((s, i) => {
    const item = document.createElement("li"), swatch = document.createElement("span");
    const value = document.createElement("b");
    swatch.className = "swatch";
    swatch.style.background = `var(--s${s.slot ?? i})`;
    if (s.dashed) swatch.className += " dashed";
    item.append(swatch, s.name + " ", value);
    list.append(item);
    return value;
  });
  return [list, cells];
}

// `series` is [{ name, values }], each `values` aligned with `gens`, with null where a row has no value.
// `dashed` and `slot` draw a series as the counterpart of the series with that color.
// `axis` names the x-axis unit for aria labels, tick labels, and the hover readout.
export function lineChart(title, gens, series, axis = { unit: "generation", short: "gen" }) {
  const figure = document.createElement("figure"), caption = document.createElement("figcaption");
  const heading = document.createElement("strong"), where = document.createElement("span");
  heading.textContent = title;
  caption.append(heading, where);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title} by ${axis.unit}` });
  const [low, high] = extent(series), first = gens[0], span = Math.max(1, gens.at(-1) - first);
  const x = gen => LEFT + (gen - first) / span * (W - LEFT - RIGHT);
  const y = value => TOP + (high - value) / (high - low) * (H - TOP - BOTTOM);
  for (const tick of [low, (low + high) / 2, high]) {
    el("line", { x1: LEFT, x2: W - RIGHT, y1: y(tick), y2: y(tick), class: "grid" }, svg);
    el("text", { x: LEFT - 6, y: y(tick) + 4, "text-anchor": "end" }, svg, short(tick));
  }
  el("text", { x: LEFT, y: H - 4 }, svg, `${axis.short} ${first}`);
  if (gens.length > 1) el("text", { x: W - RIGHT, y: H - 4, "text-anchor": "end" }, svg, gens.at(-1));
  const cursor = el("line", { y1: TOP, y2: H - BOTTOM, class: "cursor" }, svg);
  series.forEach((s, i) => {
    const points = gens.map((gen, j) => [gen, s.values[j]]).filter(point => point[1] != null);
    const path = points.map(([gen, value]) => `${x(gen).toFixed(1)},${y(value).toFixed(1)}`).join(" ");
    const color = `var(--s${s.slot ?? i})`, kind = s.dashed ? "series dashed" : "series";
    if (points.length > 1) el("polyline", { points: path, stroke: color, class: kind }, svg);
    else if (points.length === 1) {
      const fill = s.dashed ? { class: "series", stroke: color } : { fill: color }; // A ring marks the compared run.
      el("circle", { cx: x(points[0][0]), cy: y(points[0][1]), r: 3, ...fill }, svg);
    }
  });
  const [list, cells] = legend(series);
  const read = (index, hovering) => {
    where.textContent = (hovering ? `${axis.unit} ` : `latest, ${axis.unit} `) + gens[index];
    cursor.setAttribute("x1", x(gens[index]));
    cursor.setAttribute("x2", x(gens[index]));
    cursor.style.visibility = hovering ? "visible" : "hidden";
    series.forEach((s, i) => {
      cells[i].textContent = valueAt(s.values, index, gens, axis);
    });
  };
  svg.onpointermove = event => {
    const box = svg.getBoundingClientRect();
    const gen = first + ((event.clientX - box.left) / box.width * W - LEFT) / (W - LEFT - RIGHT) * span;
    let nearest = 0;
    gens.forEach((g, i) => { if (Math.abs(g - gen) < Math.abs(gens[nearest] - gen)) nearest = i; });
    read(nearest, true);
  };
  svg.onpointerleave = () => read(gens.length - 1, false);
  read(gens.length - 1, false);
  figure.append(caption, svg, list);
  return figure;
}
