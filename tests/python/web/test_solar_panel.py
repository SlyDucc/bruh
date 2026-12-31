"""Check displayed body heat with solar input, night values, and older recordings."""

from _node import needs_node, run_in_node


@needs_node
def test_solar_gain_is_separate_from_paid_heating_and_shown_even_at_night(tmp_path):
    run_in_node(
        tmp_path,
        """
import { heatRows } from "./foraging.js";
const body = { local_temp: 25, wind_speed: 9, end_lee: 0, generated: .25, loss: .1, shiver_cost: 0 };
const heat = { outdoor: 30, direction: "+x", wind_speed: 9, insulation: .25, bodies: [body, body, null] };
const rows = slot => Object.fromEntries(heatRows(heat, slot, (value, n = 2) => value.toFixed(n)));
const old = rows(0);
assert.equal(old["Solar gain"], undefined);
heat.solar = [[.75, .375], [0, 0], [.75, 0]];
assert.equal(rows(0)["Solar gain"], "0.375 °C · 0.750 °C in full sun");
assert.equal(rows(0)["Metabolic heat"], old["Metabolic heat"]);
assert.equal(rows(1)["Solar gain"], "0.000 °C · 0.000 °C in full sun");
assert.deepEqual(rows(2), {});
""",
    )
