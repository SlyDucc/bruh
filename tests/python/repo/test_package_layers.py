"""Repo-wide package and intra-package import-layer tests (ADR 0016)."""

from __future__ import annotations

import ast
from pathlib import Path

from evolutionary_neural_networks.scenarios._moved import MOVED

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "src" / "evolutionary_neural_networks"
ROOT_PKG = "evolutionary_neural_networks"

# Allowed cross-package imports between top-level packages (ADR 0016).
COMMON_MODULES = frozenset({"tensors", "randomness", "_native"})
PACKAGE_ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "_native": frozenset(),
    "tensors": frozenset(),
    "randomness": frozenset({"_native"}),
    "brains": frozenset({"tensors", "randomness"}),
    "sim_adapter": COMMON_MODULES,
    "scenarios": frozenset({"brains", "sim_adapter", "randomness", "tensors"}),
    "viewer": frozenset({"brains", "sim_adapter", "scenarios", "randomness", "tensors"}),
}

# Intra-package layer maps: a module may import its own layer or earlier layers only.
BRAINS_LAYERS: dict[str, int] = {
    f"{ROOT_PKG}.brains": 1,
    f"{ROOT_PKG}.brains.io": 1,
    f"{ROOT_PKG}.brains.plasticity": 1,
    f"{ROOT_PKG}.brains.growing.attention": 2,
    f"{ROOT_PKG}.brains.growing.config": 2,
    f"{ROOT_PKG}.brains.growing.temporal": 2,
    f"{ROOT_PKG}.brains.growing.plastic_layers": 3,
    f"{ROOT_PKG}.brains.growing.shared": 3,
    f"{ROOT_PKG}.brains.growing.step": 3,
    f"{ROOT_PKG}.brains.growing.synapses": 3,
    f"{ROOT_PKG}.brains.growing.synapses_dense": 3,
    f"{ROOT_PKG}.brains.growing.synapses_list": 3,
    f"{ROOT_PKG}.brains.growing.brain": 4,
    f"{ROOT_PKG}.brains.growing": 5,
    f"{ROOT_PKG}.brains.mutate.structure": 6,
    f"{ROOT_PKG}.brains.mutate.effect": 6,
    f"{ROOT_PKG}.brains.mutate.mutation": 6,
    f"{ROOT_PKG}.brains.mutate.crossover": 6,
    f"{ROOT_PKG}.brains.mutate": 6,
    f"{ROOT_PKG}.brains.genome_io": 6,
    f"{ROOT_PKG}.brains.genome_layout": 6,
    f"{ROOT_PKG}.brains.sequence.cores": 2,
    f"{ROOT_PKG}.brains.sequence.memory": 2,
    f"{ROOT_PKG}.brains.sequence.brain": 3,
    f"{ROOT_PKG}.brains.sequence": 4,
    f"{ROOT_PKG}.brains.registry": 7,
}

SCENARIOS_LAYERS: dict[str, int] = {
    f"{ROOT_PKG}.scenarios": 1,
    f"{ROOT_PKG}.scenarios.health": 1,
    f"{ROOT_PKG}.scenarios.health.cycles": 1,
    f"{ROOT_PKG}.scenarios.health.metrics": 1,
    f"{ROOT_PKG}.scenarios.health.reports": 1,
    f"{ROOT_PKG}.scenarios.health.verdicts": 1,
    f"{ROOT_PKG}.scenarios.scripted": 1,
    f"{ROOT_PKG}.scenarios.scripted.agents": 1,
    f"{ROOT_PKG}.scenarios.scripted.build": 1,
    f"{ROOT_PKG}.scenarios.scripted.comm": 1,
    f"{ROOT_PKG}.scenarios.scripted.scoring": 1,
    f"{ROOT_PKG}.scenarios.scripted.steering": 1,
    f"{ROOT_PKG}.scenarios.world": 1,
    f"{ROOT_PKG}.scenarios.world.brain_io": 1,
    f"{ROOT_PKG}.scenarios.world.rollout": 1,
    f"{ROOT_PKG}.scenarios.world.state": 1,
    f"{ROOT_PKG}.scenarios.world.step": 1,
    f"{ROOT_PKG}.scenarios._moved": 1,
    f"{ROOT_PKG}.scenarios.stage_common": 1,
    f"{ROOT_PKG}.scenarios.environments": 3,
    f"{ROOT_PKG}.scenarios.environments.biomes": 2,
    f"{ROOT_PKG}.scenarios.environments.ecosystem": 1,
    f"{ROOT_PKG}.scenarios.environments.extra_food": 1,
    f"{ROOT_PKG}.scenarios.environments.patchwork": 2,
    f"{ROOT_PKG}.scenarios.environments.registry": 3,
    f"{ROOT_PKG}.scenarios.environments.spawn": 1,
    f"{ROOT_PKG}.scenarios.environments.sweep_params": 3,
    f"{ROOT_PKG}.scenarios.tasks": 3,
    f"{ROOT_PKG}.scenarios.tasks.building": 2,
    f"{ROOT_PKG}.scenarios.tasks.comm": 2,
    f"{ROOT_PKG}.scenarios.tasks.grid_ops": 1,
    f"{ROOT_PKG}.scenarios.tasks.adaptation": 3,
    f"{ROOT_PKG}.scenarios.tasks.lifetime": 3,
    f"{ROOT_PKG}.scenarios.tasks.scripted_tasks": 2,
    f"{ROOT_PKG}.scenarios.tasks.stage2": 2,
    f"{ROOT_PKG}.scenarios.tasks.stage3": 2,
    f"{ROOT_PKG}.scenarios.tasks.step_up": 2,
    f"{ROOT_PKG}.scenarios.evolution": 1,
    f"{ROOT_PKG}.scenarios.evolution.capacity": 2,
    f"{ROOT_PKG}.scenarios.evolution.depth": 1,
    f"{ROOT_PKG}.scenarios.evolution.evolve": 1,
    f"{ROOT_PKG}.scenarios.evolution.layer_cost": 1,
    f"{ROOT_PKG}.scenarios.evolution.layer_trial": 2,
    f"{ROOT_PKG}.scenarios.evolution.mutation_probe": 3,
    f"{ROOT_PKG}.scenarios.evolution.paired_race": 1,
    f"{ROOT_PKG}.scenarios.evolution.placement": 1,
    f"{ROOT_PKG}.scenarios.evolution.population": 2,
    f"{ROOT_PKG}.scenarios.evolution.progress": 1,
    f"{ROOT_PKG}.scenarios.evolution.selection": 1,
    f"{ROOT_PKG}.scenarios.runner": 1,
    f"{ROOT_PKG}.scenarios.runner.building_cli": 4,
    f"{ROOT_PKG}.scenarios.runner.chunked_rollout": 1,
    f"{ROOT_PKG}.scenarios.runner.result_writer": 3,
    f"{ROOT_PKG}.scenarios.runner.run_manifest": 1,
    f"{ROOT_PKG}.scenarios.runner.run_record": 1,
    f"{ROOT_PKG}.scenarios.runner.stage1_defaults": 1,
    f"{ROOT_PKG}.scenarios.runner.stage_cli": 4,
    f"{ROOT_PKG}.scenarios.runner.health_cli": 4,
    f"{ROOT_PKG}.scenarios.runner.stage_runner": 3,
    f"{ROOT_PKG}.scenarios.evaluation": 1,
    f"{ROOT_PKG}.scenarios.evaluation.building": 3,
    f"{ROOT_PKG}.scenarios.evaluation.comm": 3,
    f"{ROOT_PKG}.scenarios.evaluation.competitive": 3,
    f"{ROOT_PKG}.scenarios.evaluation.foraging": 3,
    f"{ROOT_PKG}.scenarios.evaluation.foraging_race": 2,
    f"{ROOT_PKG}.scenarios.evaluation.foraging_summary": 3,
    f"{ROOT_PKG}.scenarios.evaluation.lifetime": 4,
    f"{ROOT_PKG}.scenarios.evaluation.rotated": 2,
    f"{ROOT_PKG}.scenarios.evaluation.stage2": 3,
    f"{ROOT_PKG}.scenarios.evaluation.stage3": 3,
    f"{ROOT_PKG}.scenarios.evaluation.vision_ablation": 4,
    f"{ROOT_PKG}.scenarios.foraging": 1,
    f"{ROOT_PKG}.scenarios.foraging.actions": 1,
    f"{ROOT_PKG}.scenarios.foraging.credit": 1,
    f"{ROOT_PKG}.scenarios.foraging.crop_calendar": 1,
    f"{ROOT_PKG}.scenarios.foraging.steering": 1,
    f"{ROOT_PKG}.scenarios.foraging.hand": 1,
    f"{ROOT_PKG}.scenarios.foraging.exploration": 1,
    f"{ROOT_PKG}.scenarios.foraging.weather": 1,
    f"{ROOT_PKG}.scenarios.foraging.wind": 1,
    f"{ROOT_PKG}.scenarios.foraging.sensor": 1,
    f"{ROOT_PKG}.scenarios.foraging.enclosure": 2,
    f"{ROOT_PKG}.scenarios.foraging.handling": 2,
    f"{ROOT_PKG}.scenarios.foraging.conditional": 2,
    f"{ROOT_PKG}.scenarios.foraging.thermogenesis": 2,
    f"{ROOT_PKG}.scenarios.foraging.mobility": 2,
    f"{ROOT_PKG}.scenarios.foraging.variation": 2,
    f"{ROOT_PKG}.scenarios.foraging.wiring": 2,
    f"{ROOT_PKG}.scenarios.foraging.reach": 1,
    f"{ROOT_PKG}.scenarios.foraging.voice": 1,
    f"{ROOT_PKG}.scenarios.foraging.partners": 2,
    f"{ROOT_PKG}.scenarios.foraging.context": 2,
    f"{ROOT_PKG}.scenarios.foraging.memory": 2,
    f"{ROOT_PKG}.scenarios.foraging.places": 2,
    f"{ROOT_PKG}.scenarios.foraging.templates": 2,
    f"{ROOT_PKG}.scenarios.foraging.sight": 2,
    f"{ROOT_PKG}.scenarios.foraging.valuation": 2,
    f"{ROOT_PKG}.scenarios.foraging.refinement": 2,
    f"{ROOT_PKG}.scenarios.foraging.policy": 2,
    f"{ROOT_PKG}.scenarios.foraging.fit": 2,
    f"{ROOT_PKG}.scenarios.foraging.continual": 3,
    f"{ROOT_PKG}.scenarios.foraging.recording": 3,
    f"{ROOT_PKG}.scenarios.foraging.rollout": 3,
    f"{ROOT_PKG}.scenarios.foraging.checkpoint": 3,
    f"{ROOT_PKG}.scenarios.foraging.outcrops": 3,
    f"{ROOT_PKG}.scenarios.foraging.benchmark": 3,
    f"{ROOT_PKG}.scenarios.foraging.mismatched": 3,
    f"{ROOT_PKG}.scenarios.foraging.paired": 3,
    f"{ROOT_PKG}.scenarios.foraging.replies": 3,
    f"{ROOT_PKG}.scenarios.foraging.continuations": 3,
    f"{ROOT_PKG}.scenarios.foraging.search": 3,
    f"{ROOT_PKG}.scenarios.foraging.climate": 4,
    f"{ROOT_PKG}.scenarios.foraging.harvest": 4,
    f"{ROOT_PKG}.scenarios.foraging.mixed_terrain": 4,
    f"{ROOT_PKG}.scenarios.foraging.terraces": 4,
    f"{ROOT_PKG}.scenarios.foraging.seasonal_evaluation": 4,
    f"{ROOT_PKG}.scenarios.foraging.seasonal_options": 4,
    f"{ROOT_PKG}.scenarios.foraging.seasonal_founder": 4,
    f"{ROOT_PKG}.scenarios.foraging.survival": 4,
    f"{ROOT_PKG}.scenarios.foraging.seasonal": 4,
    f"{ROOT_PKG}.scenarios.foraging.diversity": 4,
    f"{ROOT_PKG}.scenarios.foraging.confirmation": 4,
    f"{ROOT_PKG}.scenarios.foraging.online": 4,
    f"{ROOT_PKG}.scenarios.foraging.lineage": 4,
    f"{ROOT_PKG}.scenarios.foraging.plastic_readout": 2,
    f"{ROOT_PKG}.scenarios.foraging.train": 4,
    f"{ROOT_PKG}.scenarios.foraging.evolve": 4,
    f"{ROOT_PKG}.scenarios.foraging.compare": 4,
    f"{ROOT_PKG}.scenarios.foraging.habitats": 4,
    f"{ROOT_PKG}.scenarios.stages": 4,
}

VIEWER_LAYERS: dict[str, int] = {
    f"{ROOT_PKG}.viewer": 1,
    f"{ROOT_PKG}.viewer.render": 1,
    f"{ROOT_PKG}.viewer.sandbox.scene_io": 1,
    f"{ROOT_PKG}.viewer.sandbox.scene_io.edits": 1,
    f"{ROOT_PKG}.viewer.sandbox.scene_io.inspect": 1,
    f"{ROOT_PKG}.viewer.sandbox.scene_io.ray": 1,
    f"{ROOT_PKG}.viewer.sandbox.scene_io.scene": 1,
    f"{ROOT_PKG}.viewer.device": 1,
    f"{ROOT_PKG}.viewer.limits": 1,
    f"{ROOT_PKG}.viewer.saved_genome": 1,
    f"{ROOT_PKG}.viewer.server": 1,
    f"{ROOT_PKG}.viewer.sandbox": 1,
    f"{ROOT_PKG}.viewer.sandbox.agent_kinds": 1,
    f"{ROOT_PKG}.viewer.sandbox.presets": 1,
    f"{ROOT_PKG}.viewer.sandbox.settings": 1,
    f"{ROOT_PKG}.viewer.sandbox.body_slots": 1,
    f"{ROOT_PKG}.viewer.sandbox.edit_history": 1,
    f"{ROOT_PKG}.viewer.sandbox.step_gate": 1,
    f"{ROOT_PKG}.viewer.sandbox.run_control": 1,
    f"{ROOT_PKG}.viewer.sandbox.state": 2,
    f"{ROOT_PKG}.viewer.sandbox.publish": 3,
    f"{ROOT_PKG}.viewer.sandbox.brain_runner": 3,
    f"{ROOT_PKG}.viewer.sandbox.runner": 4,
    f"{ROOT_PKG}.viewer.sandbox.view": 4,
    f"{ROOT_PKG}.viewer.sandbox.loop": 5,
    f"{ROOT_PKG}.viewer.sandbox.controls": 5,
    f"{ROOT_PKG}.viewer.sandbox.sim": 6,
    f"{ROOT_PKG}.viewer.matter_sim": 4,
    f"{ROOT_PKG}.viewer.joint_catalog": 1,
    f"{ROOT_PKG}.viewer.joint_trace": 4,
    f"{ROOT_PKG}.viewer.joint": 4,
    f"{ROOT_PKG}.viewer.runs": 1,
    f"{ROOT_PKG}.viewer.metrics": 1,
    f"{ROOT_PKG}.viewer.replay": 4,
    f"{ROOT_PKG}.viewer.training": 4,
    f"{ROOT_PKG}.viewer.matter": 7,
}

# Old module paths that still import (`scenarios/_moved.py`), so that they count as the module they load.
MOVED_MODULES = {f"{ROOT_PKG}.scenarios.{old}": f"{ROOT_PKG}.scenarios.{new}" for old, new in MOVED.items()}

PACKAGE_LAYER_TABLES: dict[str, dict[str, int]] = {
    "brains": BRAINS_LAYERS,
    "scenarios": SCENARIOS_LAYERS,
    "viewer": VIEWER_LAYERS,
}


def _dotted_name(path: Path) -> str:
    """Return the dotted module name for one Python file under the package root."""
    rel = path.relative_to(PKG_DIR)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ROOT_PKG + ("." + ".".join(parts) if parts else "")


def _top_package(dotted: str) -> str | None:
    """Return the top-level subpackage name, or None for the root package."""
    if not dotted.startswith(ROOT_PKG + "."):
        return None
    return dotted.split(".")[1]


def _imports_of(path: Path, root: Path = PKG_DIR) -> list[str]:
    """Return absolute imported module names for one Python file under `PKG_DIR`."""
    rel = path.relative_to(root)
    pkg_parts = [ROOT_PKG] + ([] if str(rel.parent) == "." else list(rel.parent.parts))
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                if node.module:
                    found.append(".".join(base + node.module.split(".")))
                else:
                    found.extend(".".join(base + [alias.name]) for alias in node.names)
            elif node.module == ROOT_PKG:
                found.extend(f"{ROOT_PKG}.{alias.name}" for alias in node.names)
            elif node.module:
                found.append(node.module)
    return found


def _resolve_internal(target: str, known: set[str]) -> str | None:
    """Resolve an import target to the longest matching internal module name, following moved modules."""
    target = MOVED_MODULES.get(target, target)
    matches = [name for name in known if target == name or target.startswith(name + ".")]
    return max(matches, key=len) if matches else None


def _ancestors(name: str) -> set[str]:
    """Return all strict dotted ancestor package names of `name`."""
    parts = name.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts))}


def test_root_imports_resolve_to_the_named_packages(tmp_path):
    path = tmp_path / "brain.py"
    path.write_text(f"from {ROOT_PKG} import sim_adapter as physics, viewer", encoding="utf-8")
    assert _imports_of(path, tmp_path) == [f"{ROOT_PKG}.sim_adapter", f"{ROOT_PKG}.viewer"]


def test_old_module_paths_resolve_to_the_moved_module() -> None:
    known = {_dotted_name(p) for p in PKG_DIR.rglob("*.py")}
    for old, new in MOVED_MODULES.items():
        assert _resolve_internal(old, known) == new


def test_top_level_packages_match_declared_table() -> None:
    actual = {p.name for p in PKG_DIR.iterdir() if p.is_dir() and (p / "__init__.py").is_file()}
    modules = {p.stem for p in PKG_DIR.glob("*.py") if p.name != "__init__.py"}
    assert modules == COMMON_MODULES
    assert actual | modules == set(PACKAGE_ALLOWED_IMPORTS)


def test_cross_package_dependency_direction() -> None:
    """Cross-package imports keep Sim independent of its clients."""
    modules = sorted(PKG_DIR.rglob("*.py"))
    known = {_dotted_name(p) for p in modules}
    for path in modules:
        src_mod = _dotted_name(path)
        src_pkg = _top_package(src_mod)
        if src_pkg is None:
            continue
        allowed = PACKAGE_ALLOWED_IMPORTS[src_pkg]
        for raw in _imports_of(path):
            if src_pkg == "brains":
                assert raw.split(".")[0] != "sim", f"{src_mod} imports physics via {raw}"
            dst_mod = _resolve_internal(raw, known)
            if dst_mod is None or dst_mod == ROOT_PKG:
                continue
            dst_pkg = _top_package(dst_mod)
            if dst_pkg is None or dst_pkg == src_pkg:
                continue
            assert dst_pkg in allowed, f"{src_mod} imports forbidden package {dst_pkg} via {dst_mod}"
            if dst_pkg == "brains" and src_mod.startswith(
                (f"{ROOT_PKG}.scenarios.world.", f"{ROOT_PKG}.scenarios.scripted.")
            ):
                assert dst_mod == f"{ROOT_PKG}.brains.io", f"{src_mod} imports {dst_mod}"


def test_intra_package_layers_for_brains_scenarios_and_viewer() -> None:
    for pkg, table in PACKAGE_LAYER_TABLES.items():
        pkg_root = PKG_DIR / pkg
        modules = sorted(pkg_root.rglob("*.py"))
        known = {_dotted_name(p) for p in modules}
        assert known == set(table), f"{pkg} layer table drift: missing={known - set(table)}, extra={set(table) - known}"
        for path in modules:
            src_mod = _dotted_name(path)
            own_layer = table[src_mod]
            for raw in _imports_of(path):
                dst_mod = _resolve_internal(raw, known)
                if dst_mod is None:
                    continue
                dst_layer = table[dst_mod]
                assert dst_layer <= own_layer, f"{src_mod} (layer {own_layer}) imports {dst_mod} (layer {dst_layer})"


def test_no_import_cycle_across_entire_package() -> None:
    modules = sorted(PKG_DIR.rglob("*.py"))
    known = {_dotted_name(p) for p in modules}
    graph: dict[str, set[str]] = {name: set() for name in known}
    for path in modules:
        src = _dotted_name(path)
        src_anc = _ancestors(src) | {src}
        for raw in _imports_of(path):
            dst = _resolve_internal(raw, known)
            if dst is None or dst == src:
                continue
            graph[src].add(dst)
            for anc in _ancestors(dst):
                if anc in known and anc not in src_anc:
                    graph[src].add(anc)

    state: dict[str, int] = {}

    def visit(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph[node]):
            if state.get(nxt) == 1:
                cycle = trail[trail.index(nxt) :] + [nxt]
                raise AssertionError("import cycle detected: " + " -> ".join(cycle))
            if nxt not in state:
                visit(nxt, trail + [nxt])
        state[node] = 2

    for node in sorted(graph):
        if node not in state:
            visit(node, [node])
