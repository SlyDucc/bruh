"""Static checks for the compare view and the SVG chart review fixes (PR 3).

There is no JS test runner in this repo, so these follow the pattern in
test_dashboard.py: read the served web sources and assert the derivations and
behaviors the review requires. The compare test fails on the pre-fix code,
where one mixed array was destructured as if every entry were [title, id].
"""

from pathlib import Path

import evolutionary_neural_networks


def _web(name: str) -> str:
    path = Path(evolutionary_neural_networks.__file__).parent / "web" / name
    return path.read_text()


def test_compare_builds_ids_from_each_entry_shape() -> None:
    src = _web("compare.js")
    # charts entries are [id, opts]; compareCharts entries are [title, id].
    # Each shape is destructured on its own before the ids are combined.
    assert "charts.map(([id]) => id)" in src
    assert "k.compareCharts.map(([, id]) => id)" in src
    assert "Object.fromEntries(ids.map((id) => [id, []]))" in src
    # The bug: destructuring the concatenated mixed array as [, id] took the
    # opts object of a charts entry as the accumulator key.
    assert "all.map(([, id])" not in src
    assert "const all =" not in src


def test_chart_review_fixes_are_present() -> None:
    chart = _web("chart/chart.js")
    chart_css = _web("chart/chart.css")
    es = _web("kinds/es.js")
    train = _web("kinds/train.js")
    compare = _web("compare.js")

    # (2) Horizontal reference lines join the y domain and are never skipped.
    assert "consider(x0, value)" in chart
    assert "value < y0 || value > y1" not in chart
    assert ".random_food" in es
    # (3) Empty charts show one muted line and no axes; -0 ticks become 0.
    assert "No signaling data. Run experiments/ablate_social.py to add it." in es
    assert "Object.is(v, -0)" in chart
    assert "emptyText" in chart
    # (4) Linked hover draws the crosshair line only, within half a step.
    assert "hoverFromLink" in chart
    # (5) Dense series thin out, drawn in reverse legend order.
    assert "1.25" in chart
    assert ".reverse()" in chart
    # (6) Nice y domain, vertical label above the plot, compact ticks.
    assert "niceCeil" in chart
    assert "T - 4" in chart
    assert '"M"' in chart or "'M'" in chart
    # (7) Responsive SVG: no fixed width attribute, host ResizeObserver.
    assert 'setAttribute("width"' not in chart
    assert "ResizeObserver" in chart
    assert "width: 100%" in chart_css
    # (8) Toolbar alignment and trainer reference lines.
    assert "align-items: center" in chart_css
    assert "greedy" in train and "refLines" in train
    assert "markers: true" in train
    assert "markers: true" in compare or "markers: true" in train
    # (9) Sticky table header; the table replaces the SVG.
    assert "position: sticky" in chart_css
    assert "svg.hidden = on" in chart or "svg.hidden = state.tableMode" in chart
    # Cheap minors: blur clears hover, hidden legend drops its inline color,
    # and getRange follows an external link.range reset.
    assert "focusout" in chart or '"blur"' in chart
    assert "link?.range" in chart
