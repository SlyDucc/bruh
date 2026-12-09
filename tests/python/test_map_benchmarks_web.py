"""Map benchmarks frontend (ADR 0008, section 6, step 8): the save-as-benchmark panel, the
"Map benchmarks" grouping in the evolution search form's benchmark select, and the map hash in
the evolution search run view. Static checks in the style of test_dashboard.py; the panel logic
itself is exercised in the browser harness (web/replay/editor/harness8.html).
"""

import pathlib

from evolutionary_neural_networks.dashboard import server as server_module

STATIC = server_module.STATIC_DIR


def _read(rel: str) -> str:
    return (STATIC / rel).read_text()


def test_save_as_benchmark_panel_posts_and_badges() -> None:
    panel = _read("replay/editor/benchmark.js")
    # The backend contract: POST /api/maps/{name}/benchmark with base and rules, answering
    # {benchmark, committed}; the badge says "not committed" while committed is false.
    assert "/api/maps/${encodeURIComponent(normalizeMapName(name))}/benchmark" in panel
    assert "body.source_map = sourceMap" in panel
    assert "body.terrain = terrain" in panel
    assert "new benchmark ${benchmark}, not committed" in panel
    assert "result.committed === false" in panel
    # The base must be a plain benchmark: map:* names are kept out of the base select.
    assert "plainBenchmarks" in panel
    # Panel values go in as textContent, never innerHTML.
    assert "badge.textContent = benchmarkBadgeText(result)" in panel
    assert ".innerHTML" not in panel
    # A bare name is used for the path: no map: prefix, no -v<N> suffix.
    assert 'replace(/^map:/, "").replace(/-v[0-9]+$/, "")' in panel


def test_map_grouping_helper() -> None:
    panel = _read("replay/editor/benchmark.js")
    assert 'MAP_GROUP_LABEL = "Map benchmarks"' in panel
    assert '<optgroup label="${esc(MAP_GROUP_LABEL)}">' in panel
    assert "name.startsWith(MAP_PREFIX)" in panel


def test_es_form_benchmark_select_groups_maps() -> None:
    editor = _read("editor.js")
    assert 'import { groupedBenchmarkOptions } from "./replay/editor/benchmark.js";' in editor
    assert 'f.key === "benchmark"' in editor
    assert "groupedBenchmarkOptions(f.choices, shown)" in editor


def test_es_run_view_shows_map_hash() -> None:
    es = _read("kinds/es.js")
    assert 'import { mapHashOf } from "../replay/editor/benchmark.js";' in es
    assert "const mapHash = mapHashOf(d);" in es
    assert "map hash ${esc(mapHash.slice(0, 12))}" in es
    assert "<div>Map hash</div>" in es


def test_benchmarks_come_from_page_data() -> None:
    panel = _read("replay/editor/benchmark.js")
    assert "benchmarksFromPageData" in panel
    assert 'f.key === "benchmark" && Array.isArray(f.choices)' in panel
    assert "detail?.benchmarks" in panel


def test_harness_exists() -> None:
    harness = _read("replay/editor/harness8.html")
    assert "mountSaveAsBenchmark" in harness
    assert "groupedBenchmarkOptions(BENCHMARKS" in harness
    assert pathlib.Path(STATIC, "replay/editor/benchmark.js").is_file()
