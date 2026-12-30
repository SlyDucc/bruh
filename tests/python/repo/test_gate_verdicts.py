"""Check the configuration, results and exit codes of the gate and sweep scripts."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments"
BAND = SimpleNamespace(settle_windows=2, activity_lo=0.1, activity_hi=0.3)
CYCLES = ("water", "fire", "plant")


def _script(monkeypatch, path):
    spec = importlib.util.spec_from_file_location(f"verdict_{Path(path).stem}", EXPERIMENTS / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _measured(gates, activity, ratios, left, done):
    """Return the Gate 2 to 4 verdicts of `ecosystem_gates` for one set of measurements."""
    cycles = SimpleNamespace(**dict.fromkeys(gates.CYCLE_EVENT_FIELDS, np.zeros(2)))
    report = SimpleNamespace(activity_per_window=np.array(activity), cycles=cycles)
    recovery = SimpleNamespace(recovery_ratio=ratios, edible_after_delete=left, edible_start=[1], edible_final=[1])
    blocks = (gates._gate2_block(report, BAND), gates._gate3_block(recovery), gates._gate4_block(report))
    return [block["pass"] for block in blocks]


GOOD = {"activity": [[9, 9, 0.2, 0.2], [0, 0, 0.3, 0.9]], "ratios": [0.2, 0.8], "left": [0, 0], "done": [1, 0]}


@pytest.mark.parametrize(
    ("change", "verdicts"),
    [
        ({}, [True, True, True]),
        ({"activity": [[9, 9, 0.1, 0.3], [9, 9, 0.0, 0.4]]}, [True, True, True]),
        ({"activity": [[0.2, 0.2, 0.9, 0.9], [0.2, 0.2, 0.9, 0.9]]}, [False, True, True]),
        ({"ratios": [0.2, 0.7]}, [True, False, True]),
        ({"left": [0, 1]}, [True, False, True]),
        ({"done": [0, 0]}, [True, True, False]),
    ],
)
def test_ecosystem_rules_match_in_the_gates_and_the_sweep(monkeypatch, change, verdicts):
    case = {**GOOD, **change}
    complete = {**dict.fromkeys(CYCLES, [1, 1]), "fire": case["done"]}
    gates = _script(monkeypatch, "gates/ecosystem_gates.py")
    monkeypatch.setattr(gates, "cycles_complete", lambda cycles: complete)
    assert _measured(gates, **case) == verdicts
    sweep = _script(monkeypatch, "analysis/catalog_sweep.py")
    score = sweep._score(case["activity"], case["ratios"], case["left"], complete, BAND)
    assert [score[key] for key in ("gate2_activity", "gate3_recovery", "gate4_cycles")] == verdicts


@pytest.mark.parametrize("passes", [True, False])
def test_ecosystem_gates_exit_with_the_verdict(monkeypatch, passes):
    gates = _script(monkeypatch, "gates/ecosystem_gates.py")
    for name in ("_stack_cells", "compile_catalog", "_print_table", "_evolution_block"):
        monkeypatch.setattr(gates, name, lambda *args: None)
    monkeypatch.setattr(gates, "_run_gate1", lambda *args: (np.array([True, passes]), 0.0))
    monkeypatch.setattr(gates, "_run_health_recovery", lambda *args: (None, None, {}))
    monkeypatch.setattr(gates, "_gate2_block", lambda *args: {"pass": True})
    monkeypatch.setattr(gates, "_gate3_block", lambda *args: {"pass": True})
    monkeypatch.setattr(gates, "_gate4_block", lambda *args: {"pass": True})
    assert gates.main(["--smoke", "--no-write"]) == (0 if passes else 1)


@pytest.mark.parametrize("script", ["gates/ecosystem_gates.py", "analysis/catalog_sweep.py"])
@pytest.mark.parametrize(
    "options",
    [
        ["--activity-lo", "0.4", "--activity-hi", "0.2"],
        ["--activity-lo", "-0.1"],
        ["--settle-windows", "-1"],
        ["--activity-hi", "inf"],
    ],
)
def test_health_commands_reject_invalid_thresholds(monkeypatch, script, options):
    command = _script(monkeypatch, script)
    with pytest.raises(SystemExit) as exc:
        command.parse_args(options)
    assert exc.value.code == 2


def test_health_commands_record_the_effective_thresholds(monkeypatch):
    options = ["--smoke", "--activity-lo", "0.1", "--activity-hi", "0.2", "--settle-windows", "9"]
    sweep = _script(monkeypatch, "analysis/catalog_sweep.py")
    gates = _script(monkeypatch, "gates/ecosystem_gates.py")
    args = sweep.parse_args(options)
    for config in (sweep._sweep_config(args, 1, 0), gates._config_block(gates.parse_args(options), 100)):
        assert (config["activity_lo"], config["activity_hi"], config["settle_windows"]) == (0.1, 0.2, 1)
    report = SimpleNamespace(activity_per_window=[[0, 0.2]])
    assert gates._gate2_block(report, args)["pass"]


def test_ecosystem_gate_schedule_and_environment(monkeypatch):
    from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks, run_ticks

    gates = _script(monkeypatch, "gates/ecosystem_gates.py")
    defaults = gates.parse_args([])
    assert defaults.environment == "ecosystem"
    assert pass_rates_for_ticks(defaults.physics_ticks) == DEFAULT_PASS_RATES
    for bad in (["--physics-ticks", "0"], ["--environment", "unknown"]):
        with pytest.raises(SystemExit):
            gates.parse_args(bad)

    args = gates.parse_args(["--smoke", "--environment", "wetland", "--physics-ticks", "1"])
    result = gates.run_gates(args)
    assert result["config"]["environment"] == "wetland"
    assert result["config"]["physics_ticks"] == 1
    history = result["evolution"]
    assert history["ticks"] == [0, 50, 100]
    chem = gates.compile_catalog()
    keys = gates.rng.split(gates.rng.key(0), 2)
    rates = pass_rates_for_ticks(1)
    for seed in range(2):
        start = gates.build_environment_cells("wetland", gates.Config(*args.grid), chem, seed)
        for index, tick in enumerate(history["ticks"]):
            cells = run_ticks(start, chem, keys[seed], 0, tick, rates=rates)
            expected = np.bincount(cells.material.numpy().ravel(), minlength=len(chem.names))
            actual = [history["materials"][name][seed][index] for name in chem.names]
            np.testing.assert_array_equal(actual, expected)


def test_sweep_ranks_the_best_candidate_first(monkeypatch):
    sweep = _script(monkeypatch, "analysis/catalog_sweep.py")
    for name in ("compile_catalog", "sample_params", "build_ecosystem_cells"):
        monkeypatch.setattr(sweep, name, lambda *args: {})
    keys = [[1, 2.0], [3, 0.5], [3, 1.0], [0, 2.0]]
    monkeypatch.setattr(sweep, "_run_candidate", lambda index, *args: {"run": index, "rank_key": keys[index]})
    args = sweep.parse_args(["--smoke"])
    args.runs, args.max_seconds = 4, 60
    assert [entry["run"] for entry in sweep.run_sweep(args)["results_ranked"]] == [2, 1, 0, 3]


@pytest.mark.parametrize(("change", "code"), [({}, 0), ({"building_verified": 0.69}, 1), ({"food": 39.0}, 1)])
def test_step_up_gate_bar(monkeypatch, tmp_path, change, code):
    gate = _script(monkeypatch, "gates/step_up_gate.py")
    for run in ("stage3-run1", "stage1-limited-vision"):
        path = tmp_path / "experiments/results" / run / "best_genome.npz"
        path.parent.mkdir(parents=True)
        path.touch()
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_evolved", lambda path, worlds: (None, None))
    other = {"food": 20.0, "alive_steps": 9.0, **dict.fromkeys(gate.FLAG_NAMES, 0.0)}
    builder = {**other, "food": 40.0, "building_verified": 0.7, **change}

    def run(chem, roll, grid, height, seeds, steps, agent, genomes, allow_place):
        return builder if isinstance(agent, gate.StepBuilder) and allow_place else other

    monkeypatch.setattr(gate, "_run", run)
    assert gate.main(["--no-write"]) == code


@pytest.mark.parametrize(
    ("verified", "food", "life2", "undrained", "code"),
    [
        (0.5, 15.0, 2.0, 0.4, 0),
        (0.4, 15.0, 2.0, 0.4, 1),
        (0.5, 14.0, 2.0, 0.4, 1),
        (0.5, 15.0, 1.0, 0.4, 1),
        (0.5, 15.0, 2.0, 0.5, 1),  # the water stays without a dam
    ],
)
def test_building_gate_bar(monkeypatch, verified, food, life2, undrained, code):
    gate = _script(monkeypatch, "gates/building_gate.py")
    monkeypatch.setattr(gate, "_build_worlds", lambda *args: ([], np.zeros((1, 3)), None, None))

    def rollout(chem, grid, seeds, steps, allow_place, worlds):
        flags = {"placed": 1.0, "dam_standing": 1.0, "water_retained": 1.0 if allow_place else undrained}
        return {"food": food if allow_place else 10.0, "alive_steps": 5.0, "building_verified": verified, **flags}

    monkeypatch.setattr(gate, "_run_rollout", rollout)
    foods = iter([life2, 1.0])
    monkeypatch.setattr(gate, "_init_states", lambda *args: np.zeros(1))
    monkeypatch.setattr(gate, "_genomes", lambda *args: np.zeros(1))
    monkeypatch.setattr(gate, "run_steps", lambda *args, **kwargs: (np.zeros(1), {}))
    monkeypatch.setattr(gate, "reset_bodies", lambda *args, **kwargs: np.zeros(1))
    monkeypatch.setattr(gate, "_food_total", lambda metrics: next(foods))
    assert gate.main(["--smoke", "--no-write", "--seeds", "1"]) == code


def test_building_gate_sums_the_food_of_each_world(monkeypatch):
    gate = _script(monkeypatch, "gates/building_gate.py")
    food = torch.arange(12.0).reshape(2, 3, 2)  # (worlds, steps, agents)
    assert gate._food_total({"food_eaten": food}).tolist() == [7.5, 25.5]


@pytest.mark.parametrize(("random_done", "passes"), [(0, True), (1, False)])
def test_the_chain_gate_fails_when_a_random_agent_completes_the_chain(monkeypatch, random_done, passes):
    gate = _script(monkeypatch, "gates/scripted_gates.py")
    cells = SimpleNamespace(material=np.zeros(1))
    monkeypatch.setattr(gate, "build_depth_task", lambda *args: (cells, None, None))
    monkeypatch.setattr(gate, "init_state", lambda *args: None)

    def trace(agent, cfg, chem, steps, record):
        food = 3.0 if isinstance(agent, gate.ChainAgent) else 2.0
        done = isinstance(agent, gate.ChainAgent) or bool(random_done)
        return lambda state: ({"food": np.full((steps, 1), food), "done": np.full(steps, done)}, None)

    monkeypatch.setattr(gate, "make_trace_fn", trace)
    monkeypatch.setattr(gate, "chain_parts", lambda hist, *args: {"link": hist["done"][0]})
    result = gate.run_depth(None, 2, 3, gate.REACH_GRID)
    assert (result["gate_a2_pass"], result["gate_b_pass"]) == (passes, True)


@pytest.mark.parametrize(("hits", "passes"), [(6, True), (5, False)])
def test_the_reach_gate_needs_four_fifths_of_the_interactions(monkeypatch, hits, passes):
    gate = _script(monkeypatch, "gates/scripted_gates.py")
    cells = SimpleNamespace(material=np.zeros(1), sound=np.zeros(1))
    monkeypatch.setattr(gate, "build_reachable_task", lambda *args: (cells, None))
    monkeypatch.setattr(gate, "init_state", lambda *args: None)
    monkeypatch.setattr(gate, "make_trace_fn", lambda *args, **kwargs: lambda state: ({}, None))
    monkeypatch.setattr(gate, "interaction_detectors", lambda *args: {str(i): i < hits for i in range(7)})
    assert gate.run_gate_a1(None, 2, 3)["pass"] is passes


@pytest.mark.parametrize("failed", [None, "a1", "a2", "b", "c"])
def test_scripted_gates_exit_with_the_verdict(monkeypatch, failed):
    gate = _script(monkeypatch, "gates/scripted_gates.py")
    monkeypatch.setattr(gate, "compile_catalog", lambda: None)
    monkeypatch.setattr(gate, "run_gate_a1", lambda *args: {"pass": failed != "a1"})
    monkeypatch.setattr(gate, "run_depth", lambda *args: {"gate_a2_pass": failed != "a2", "gate_b_pass": failed != "b"})
    monkeypatch.setattr(gate, "run_adaptation", lambda *args: {"pass": failed != "c"})
    for name in ("_print_gates", "_summary"):
        monkeypatch.setattr(gate, name, lambda *args: None)
    assert gate.main(["--smoke", "--no-write"]) == (0 if failed is None else 1)


@pytest.mark.parametrize(
    ("change", "code"), [({}, 0), ({"food": 14.0}, 1), ({"choice_accuracy": 0.8}, 1), ({"signal_mi_bits": 0.6}, 1)]
)
def test_comm_gate_bar(monkeypatch, change, code):
    gate = _script(monkeypatch, "gates/comm_gate.py")
    for name in ("compile_catalog", "comm_chem"):
        monkeypatch.setattr(gate, name, lambda *args: None)
    control = {"food": 10.0, "choice_accuracy": 0.5, "signal_mi_bits": 0.0, "rows": []}
    active = {"food": 15.0, "choice_accuracy": 0.85, "signal_mi_bits": 0.7, "rows": [], **change}

    def run(chem, grid, seeds, steps, scout, listener, signal, hear):
        return active if signal and hear and type(listener).__name__ == "ScriptedListener" else control

    monkeypatch.setattr(gate, "_run_arm", run)
    assert gate.main(["--no-write"]) == code


def test_the_speed_gate_projects_the_target_run(monkeypatch):
    gate = _script(monkeypatch, "gates/gate5_speed.py")
    monkeypatch.setattr(gate, "emit_report", lambda args, report: report)
    args = gate.parse_args(["--gens", "2", "--target-gens", "600", "--bar-minutes", "20"])
    report = gate._write_report(args, 64, [1.0, 2.0], [0.5, 0.5])
    assert report["movement_backend"] == "cpp"
    assert report["projected_minutes"] == 20.0 and report["meets_bar_on_this_device"]


def test_the_speed_gate_averages_each_genome_over_its_seeds(monkeypatch):
    gate = _script(monkeypatch, "gates/gate5_speed.py")
    monkeypatch.setattr(gate, "_initial_states", lambda *args: None)
    monkeypatch.setattr(gate, "random_population", lambda *args: None)
    args = gate.parse_args(["--pop", "4", "--agents-per-world", "2", "--seeds", "3", "--elites", "1"])
    worlds = torch.tensor([[g * 100.0 + seed, g * 100 + 10 + seed] for g in range(2) for seed in range(3)])
    np.testing.assert_array_equal(gate._setup_run(args).reduce_fitness(worlds), [1, 11, 101, 111])


def test_the_face_holdout_counts_a_gain_when_learning_helps(monkeypatch):
    holdout = _script(monkeypatch, "analysis/stage1_face_holdout.py")
    scores = {"plastic": np.array([5.0, 7.0, 3.0]), "learning_off": np.array([2.0, 4.0, 4.0])}
    result = holdout.summarize({**scores, "random": np.ones(3), "reactive": np.ones(3)}, 4, False)
    assert (result["wins"], result["stage1_pass"]) == (2, True)
    assert result["mean_gain"] == pytest.approx(5 / 3)


def test_speed_gate_separates_cpu_and_cuda_report_names(monkeypatch):
    gate = _script(monkeypatch, "gates/gate5_speed.py")
    with pytest.raises(SystemExit):
        gate.parse_args(["--device", "unknown"])
    assert gate.parse_args(["--device", "cpu"]).out.name == "matter_gate5.json"
    assert gate.parse_args(["--device", "cuda:1"]).out.name == "matter_gate5_cuda.json"


def test_speed_gate_keeps_each_genome_with_its_seed_group(monkeypatch):
    gate = _script(monkeypatch, "gates/gate5_speed.py")
    genomes = {"weights": torch.arange(8).reshape(4, 2)}
    batch = gate.world_genomes(genomes, groups=2, seeds=3, agents=2)
    expected = torch.tensor([[[0, 1], [2, 3]]] * 3 + [[[4, 5], [6, 7]]] * 3)
    torch.testing.assert_close(batch["weights"], expected)
