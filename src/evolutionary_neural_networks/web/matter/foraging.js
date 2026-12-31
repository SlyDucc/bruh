// Show food, energy, heat and signed calls for the same replay frame.
import { createAgentsTable } from "./agents_table.js";

const $ = id => document.getElementById(id);
const directions = ["Ahead", "Ahead right", "Right", "Back right", "Behind", "Back left", "Left", "Ahead left"];

function direction(forward, right) {
  if (!forward && !right) return "–";
  const sector = Math.round(Math.atan2(right, forward) * 4 / Math.PI);
  return directions[(sector + 8) % 8];
}

function signed(value) {
  if (!value) return "0";
  const amount = Math.abs(value);
  return (value > 0 ? "+" : "−") + (amount < 0.01 ? amount.toPrecision(2) : amount.toFixed(2));
}

export function heatRows(heat, slot, fmt) {
  const body = heat?.bodies[slot];
  if (!body) return [];
  const wind = heat.relative?.[slot];
  const effort = heat.heating?.[slot];
  const solar = heat.solar?.[slot];
  const flow = wind && wind[2] ? " · " + direction(wind[0], wind[1]) : "";
  return [
    ["Outdoors", `${fmt(heat.outdoor, 1)} °C · ${heat.direction} ${fmt(heat.wind_speed, 1)} m/s`],
    ["Cell before transfer", `${fmt(body.local_temp, 1)} °C`],
    ["Local wind", `${fmt(body.wind_speed, 1)} m/s${flow}`],
    ["Wind protection", `${fmt(100 * body.end_lee, 0)}%`],
    ["Insulation", `${fmt(100 * heat.insulation, 0)}%`],
    ["Metabolic heat", `${fmt(body.generated)} °C`],
    ...(solar ? [["Solar gain", `${fmt(solar[1], 3)} °C · ${fmt(solar[0], 3)} °C in full sun`]] : []),
    [body.loss < 0 ? "Heat from cell" : "Heat to cell", `${fmt(Math.abs(body.loss))} °C`],
    ["Shiver cost", `${fmt(body.shiver_cost)} energy`],
    ...(effort ? [["Voluntary heating", `${fmt(effort[0] * 100, 1)}% · ${fmt(effort[1])} energy`]] : []),
  ];
}

export function createForagingPanel(select, fmt) {
  const foragers = createAgentsTable($("foragers"), select);
  const callers = createAgentsTable($("callers"), select);
  return (snap, current) => {
    $("foraging").hidden = !snap?.foraging;
    if (!snap?.foraging) return;
    const { cells, meals, score, energy_delta: delta, food_values: values, calls } = snap.foraging;
    $("food-cells").textContent = String(cells);
    $("food-values").hidden = !values;
    if (values) $("food-values").textContent =
      `Next step · Seed ${values.seed} · Plant ${values.plant} · Fruit ${values.fruit}`;
    foragers.update(snap.agents, current, a => [
      String(a.slot), String(meals[a.slot]), fmt(score[a.slot], 1),
      fmt(a.energy, 1), fmt(delta?.[a.slot], 2), a.alive ? fmt(a.health, 1) : "dead",
    ]);
    $("foraging-calls").hidden = !calls;
    if (!calls) return;
    $("call-timing").textContent = snap.step
      ? `Calls sent at step ${snap.step} · Heard for step ${snap.step + 1}`
      : "Calls · Before the first step";
    callers.update(snap.agents, current, ({ slot }) => [
      String(slot), signed(calls.sent[slot]), signed(calls.heard[slot]),
      direction(calls.forward[slot], calls.right[slot]),
    ]);
  };
}
