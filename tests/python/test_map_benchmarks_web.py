"""Map benchmarks frontend (ADR 0008, section 6, step 8): the save-as-benchmark panel, the
"Map benchmarks" grouping in the evolution search form's benchmark select, and the map hash in
the evolution search run view. Static checks in the style of test_dashboard.py; the panel logic
itself is exercised in the browser harness (web/replay/editor/harness8.html).
"""

import json
import pathlib
import subprocess
import sys
import threading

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
    assert 'import { mapHashOf, uncommittedWarningText } from "../replay/editor/benchmark.js";' in es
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


def test_editor_benchmark_field_uses_grouped_select() -> None:
    # Finding 1 (frontend half; the /api/options choices come from the backend fix): the benchmark
    # field renders a select whose options come from groupedBenchmarkOptions over the schema
    # choices, so map:* entries sit in the "Map benchmarks" optgroup.
    editor = _read("editor.js")
    assert 'f.key === "benchmark"' in editor
    assert "groupedBenchmarkOptions(f.choices, shown)" in editor
    assert '<select id="${id}">' in editor
    panel = _read("replay/editor/benchmark.js")
    assert "export function groupedBenchmarkOptions" in panel
    assert "splitBenchmarks(list)" in panel
    assert '<optgroup label="${esc(MAP_GROUP_LABEL)}">' in panel


def test_save_as_benchmark_warning_line() -> None:
    # Finding 3 (panel half): under the button, a --status-warning line names the bench/maps files
    # to git add, with the paths as code elements; no pill badge next to the button.
    panel = _read("replay/editor/benchmark.js")
    assert "benchmark-uncommitted" in panel
    assert "is not committed — git add " in panel
    assert "src/evolutionary_neural_networks/bench/maps" in panel
    assert 'el("code", "", paths.npz)' in panel
    assert 'el("code", "", paths.json)' in panel
    assert "result.committed === false" in panel
    assert "showUncommitted(String(result.benchmark))" in panel
    css = _read("css/dashboard.css")
    assert ".benchmark-uncommitted { color: var(--status-warning); }" in css


def test_save_as_benchmark_rules_table() -> None:
    # Finding 4: the Rules section is a kv table with Rule/Base/Map columns from opts.baseRules and
    # the current rules; an unknown base value shows an em dash.
    panel = _read("replay/editor/benchmark.js")
    assert "export function rulesTableRows" in panel
    assert "opts.baseRules" in panel
    assert '"kv benchmark-rules-table"' in panel
    assert '["Rule", "Base", "Map"]' in panel
    assert 'base: key in base ? formatRuleValue(base[key]) : "—"' in panel
    css = _read("css/dashboard.css")
    assert ".benchmark-rules-table { grid-template-columns: max-content 1fr 1fr; }" in css


def test_editor_mount_mounts_save_as_benchmark() -> None:
    # Finding 2: the product editor mount (mount.js) mounts the panel into the editor panel area,
    # with benchmarks from the schema in page state or the caller's passthrough options.
    mount = _read("replay/editor/mount.js")
    assert 'import { benchmarksFromPageData, mountSaveAsBenchmark, runBenchmarkOf } from "./benchmark.js";' in mount
    assert "mountSaveAsBenchmark(container, {" in mount
    assert 'querySelector?.(".editor-panel")' in mount
    assert "benchmarksFromPageData()" in mount
    assert "editor.benchmarkPanel" in mount


def test_es_run_line_warns_when_map_uncommitted() -> None:
    # Finding 3 (run line half) and finding 6: the run line shows the not-committed warning when
    # the detail carries map_uncommitted, and the full hash stays in the Details list.
    es = _read("kinds/es.js")
    assert "export function mapUncommittedWarning" in es
    assert "d.map_uncommitted !== true" in es
    assert "uncommittedWarningText(bench)" in es
    assert "benchmark-uncommitted" in es
    assert "<div>Map hash</div>" in es
    assert "esc(mapHash)" in es


def test_harness_title_has_no_em_dash() -> None:
    harness = _read("replay/editor/harness8.html")
    assert "World editor: save as benchmark" in harness
    assert "World editor —" not in harness


def test_panel_css_fits_narrow_width() -> None:
    # Finding 5 (panel half; the layout fix lands separately): the panel and its controls shrink.
    css = _read("css/dashboard.css")
    assert ".benchmark-panel { min-width: 0; }" in css
    assert ".benchmark-panel input, .benchmark-panel select { width: 100%; min-width: 0; }" in css


def test_save_as_benchmark_preselects_run_benchmark() -> None:
    # Blocker 1 (re-review at 6fa691f): on a recruit-v1 run the Base select showed coop-v1, the first
    # choice. The panel now defaults to the run's own benchmark (detail.config.args.benchmark, passed
    # in from the editor mount) and falls back to the first choice only when that is unknown.
    panel = _read("replay/editor/benchmark.js")
    assert "export function runBenchmarkOf" in panel
    assert "detail?.config?.args?.benchmark" in panel
    assert "const defaultBase = runBenchmarkOf(opts.base || opts.runBenchmark || opts.detail" in panel
    assert "else if (names.length) baseSelect.value = names[0];" in panel
    mount = _read("replay/editor/mount.js")
    assert "runBenchmarkOf(internals.detail)" in mount
    assert "runBenchmark: benchOpts.runBenchmark ?? runBenchmark," in mount
    assert "detail: benchOpts.detail ?? internals.detail," in mount
    assert "base: benchOpts.base ?? internals.benchmarkBase ?? (runBenchmark || undefined)," in mount


def test_save_as_benchmark_save_disabled_until_valid() -> None:
    # Blocker 2: Save was enabled before anything was set ("hills" is only a placeholder). It stays
    # disabled until the name is non-empty, a base is selected, and any configured terrain source
    # resolves (the existing benchmarkRequest logic sends source_map/terrain only when set).
    panel = _read("replay/editor/benchmark.js")
    assert 'nameInput.value.trim() !== ""' in panel
    assert 'baseSelect.value !== ""' in panel
    assert "hasTerrainSource()" in panel
    assert "saveButton.disabled = !valid" in panel
    assert "saveButton.disabled = false" not in panel
    assert 'nameInput.addEventListener("input", updateSaveEnabled)' in panel
    assert 'baseSelect.addEventListener("change"' in panel
    assert "updateSaveEnabled();" in panel


def test_save_as_benchmark_panel_mount_is_idempotent() -> None:
    # Blocker 3 (inherits the PR7 double editor): the 390 px re-review shot shows the whole panel
    # twice. Both mount layers skip when a panel is already present in the host or container.
    panel = _read("replay/editor/benchmark.js")
    assert 'container.querySelector?.(".benchmark-panel")' in panel
    assert "existingPanel" in panel
    mount = _read("replay/editor/mount.js")
    assert 'sharedHost.querySelector(".benchmark-panel")' in mount
    assert "const sharedHost = els.editorHost || panelHost;" in mount


def _git(project: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, text=True)


def _es_detail(tmp_path: pathlib.Path, benchmark: str, terrain_hash: str | None, tracked: bool) -> dict:
    from evolutionary_neural_networks.dashboard.kinds.base import RunContext
    from evolutionary_neural_networks.dashboard.kinds.es import EsKind

    project = tmp_path / "proj"
    maps = project / "src/evolutionary_neural_networks/bench/maps"
    maps.mkdir(parents=True)
    (maps / "hills-v3.npz").write_bytes(b"terrain")
    (maps / "hills-v3.json").write_text("{}")
    _git(project, "init", "-q")
    _git(project, "config", "user.email", "test@example.com")
    _git(project, "config", "user.name", "Test")
    if tracked:
        _git(
            project,
            "add",
            "src/evolutionary_neural_networks/bench/maps/hills-v3.npz",
            "src/evolutionary_neural_networks/bench/maps/hills-v3.json",
        )
    run = tmp_path / "runs" / "run1"
    run.mkdir(parents=True)
    merged = {"MAP_TERRAIN_HASH": terrain_hash} if terrain_hash else {}
    (run / "config.json").write_text(json.dumps({"args": {"benchmark": benchmark}, "source": {}, "config": merged}))
    ctx = RunContext(tmp_path / "runs", project, sys.executable, threading.Lock())
    return EsKind(ctx).detail(run)


def test_es_detail_map_uncommitted_when_untracked(tmp_path: pathlib.Path) -> None:
    detail = _es_detail(tmp_path, "map:hills-v3", "abc123hash", tracked=False)
    assert detail["map_uncommitted"] is True
    assert detail["map_hash"] == "abc123hash"


def test_es_detail_map_committed_when_tracked(tmp_path: pathlib.Path) -> None:
    detail = _es_detail(tmp_path, "map:hills-v3", "abc123hash", tracked=True)
    assert detail["map_uncommitted"] is False
    assert detail["map_hash"] == "abc123hash"


def test_es_detail_no_map_uncommitted_for_plain_benchmark(tmp_path: pathlib.Path) -> None:
    detail = _es_detail(tmp_path, "food-v1", None, tracked=False)
    assert "map_uncommitted" not in detail
    assert "map_hash" not in detail
