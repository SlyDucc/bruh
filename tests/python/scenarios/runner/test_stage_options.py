"""Check how the stage scripts turn a command line into run options, and which runs they refuse."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import building, foraging, stage2
from evolutionary_neural_networks.scenarios.runner import stage_cli
from evolutionary_neural_networks.scenarios.runner.run_manifest import plain_arguments

ROOT = Path(__file__).resolve().parents[4]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"options_{name}", ROOT / f"experiments/evolve/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("name", "flags", "message"),
    [
        *((name, ["--elites", "65"], "--elites") for name in ("stage1", "stage2", "stage3", "stage4", "stage4_stepup")),
        *((name, ["--pop", "66", "--agents-per-world", "4"], "multiple") for name in ("stage1", "stage2")),
        *((name, ["--agents-per-world", "2"], "solo-only") for name in ("stage3", "stage4", "stage4_stepup")),
        ("stage1", ["--growth-patience", "0"], "--growth-patience"),
        ("stage1", ["--layer-window", "1"], "--layer-window"),
        ("stage2", ["--mut-add-layers", "1.01"], "--mut-add-layers"),
        ("stage3", ["--mut-del-layers", "-0.1"], "--mut-del-layers"),
        ("stage4", ["--mut-add-layers", "nan"], "--mut-add-layers"),
        *((name, ["--bricks", "0"], "--bricks") for name in ("stage4", "stage4_stepup")),
        *((name, ["--mix-fresh-frac", "1.1"], "--mix-fresh-frac") for name in ("stage4", "stage4_stepup")),
        ("stage4", ["--breach-width", "3"], "--breach-width"),
        ("stage4_stepup", ["--ledge-height", "1"], "--ledge-height"),
        *(("comm", ["--layer-cost", cost], "--layer-cost") for cost in ("-1", "nan", "inf")),
        ("stage1", ["--architecture", "gru", "--residual-layers", "2"], "--architecture growing"),
        ("stage2", ["--hidden-layers", "-1"], "--hidden-layers"),
        ("stage1", ["--camera", "--direct-readout"], "--camera requires"),
        ("stage1", ["--camera-grid", "--no-camera"], "--camera-grid requires"),
        ("stage1", ["--camera-grid", "--direct-readout"], "--camera-grid requires"),
        ("stage1", ["--plastic-layers", "--direct-readout"], "--plastic-layers requires"),
        ("stage2", ["--td-value", "--architecture", "gru"], "--td-value requires"),
        ("stage2", ["--camera", "--architecture", "gru"], "--camera requires"),
        ("stage1", ["--hidden-layers", "1", "--direct-readout"], "--direct-readout"),
        ("stage1", ["--direct-readout", "--architecture", "gru"], "--architecture growing"),
        ("stage2", ["--architecture", "gru", "--scale-connections"], "--architecture growing"),
        ("stage2", ["--curriculum", "classic", "--sparse-synapses"], "--curriculum lifetime"),
        *(("stage2", ["--forage-weight", weight], "--forage-weight") for weight in ("0", "-1", "nan")),
        *(("stage2", ["--finalists", count], "--finalists") for count in ("4", "17", "68", "-4")),
        ("stage2", ["--finalists", "18", "--curriculum", "lifetime"], "--finalists"),
        *(("stage2", ["--food-interval", value], "--food-interval") for value in ("0", "-1", "4000")),
        ("stage2", ["--curriculum", "classic", "--food-interval", "2"], "--food-interval"),
        ("stage2", ["--curriculum", "lifetime", "--extra-food-density", "0.1"], "--extra-food-density"),
        *(("stage2", ["--extra-food-density", value], "--extra-food-density") for value in ("nan", "-0.1", "inf")),
        ("stage2", ["--color-periods", "4"], "--color-periods"),
        ("stage2", ["--forage-steps", "20"], "--forage-steps"),
        ("stage2", ["--meal-rest", "1"], "--meal-rest"),
        ("stage2", ["--finalist-seeds", "8"], "--finalists"),
        ("stage2", ["--finalists", "16", "--finalist-seeds", "0"], "--finalists"),
        ("stage2", ["--finalists", "16", "--curriculum", "classic"], "--curriculum lifetime"),
        ("stage2", ["--holdout-seeds", "-1"], "--holdout-seeds"),
        *(("stage2", ["--meal-rest", rest], "--meal-rest") for rest in ("-1", "250")),
    ],
)
def test_bad_counts_are_usage_errors(name, flags, message, capsys):
    with pytest.raises(SystemExit) as stop:
        _script(name).parse_args(flags)
    assert stop.value.code == 2 and message in capsys.readouterr().err


def test_defaults_that_decide_the_score():
    stage1, stage2_script = _script("stage1"), _script("stage2")
    args = stage1.parse_args([])
    assert (args.survival_weight, args.food_metric) == (0.05, "food_energy_gain")
    ecosystem = stage2_script.parse_args([])
    assert (ecosystem.curriculum, ecosystem.steps, ecosystem.meal_rest) == ("ecosystem", 4000, 0)
    assert (ecosystem.food_interval, ecosystem.grid, ecosystem.agents_per_world) == (100, [32, 16, 32], 2)
    assert (ecosystem.physics_ticks, ecosystem.extra_food_density) == (1, 0)
    assert args.plant_energy == ecosystem.plant_energy == -1
    assert stage2_script.parse_args(["--steps", "80"]).food_interval == 40
    lifetime = stage2_script.parse_args(["--curriculum", "lifetime"])
    assert lifetime.plant_energy is None
    assert (lifetime.steps, lifetime.meal_rest, lifetime.agents_per_world) == (4000, 16, 4)
    assert (lifetime.grid, lifetime.physics_ticks, lifetime.forage_steps, lifetime.forage_weight) == (
        [20, 10, 20],
        4,
        1200,
        0.25,
    )
    classic = stage2_script.parse_args(["--curriculum", "classic"])
    assert (classic.steps, classic.meal_rest) == (400, 0)
    options = stage2_script.parse_args([])
    assert (options.finalists, options.finalist_seeds, options.holdout_seeds) == (0, 0, 0)
    options = stage2_script.parse_args(["--seeds", "2", "--finalists", "16"])
    assert options.pop * options.seeds + options.finalists * options.finalist_seeds == 64 * 4
    assert _script("stage4").parse_args([]).mix_fresh_frac == 0.0
    assert _script("stage4_stepup").parse_args([]).mix_fresh_frac == 0.5


def _started(monkeypatch, module, argv, population=None):
    """Return the stage spec and the options that a command line starts."""
    started = []
    monkeypatch.setattr(stage_cli, "run_stage", lambda spec, options, writer: started.append((spec, options)) or 0)
    monkeypatch.setattr(stage_cli, "FileResultWriter", lambda args, stage, argv: None)
    monkeypatch.setattr(stage_cli, "_record_brain_options", lambda options, args: args)
    monkeypatch.setattr(stage_cli.RunOptions, "population", population)
    module.main(argv)
    return started[0]


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_fresh_foraging_runs_use_the_plant_cost(monkeypatch, stage):
    spec, options = _started(monkeypatch, _script(stage), ["--smoke"])
    ctx = spec.setup(options)
    evaluator = ctx.evaluator if stage == "stage1" else ctx.forage
    chem = evaluator._chem
    assert chem.energy[chem.names.index("plant")] == -1


def test_stage1_starts_with_its_final_holdout_and_hashable_grids(monkeypatch):
    argv = ["--grid", "16", "10", "16", "--eval-grid", "32", "10", "32"]
    spec, options = _started(monkeypatch, _script("stage1"), argv)
    assert spec.finalize is foraging.finalize
    assert (options.grid, options.eval_grid) == ((16, 10, 16), (32, 10, 32))


@pytest.mark.parametrize("name", ["stage1", "stage2", "stage3", "stage4", "stage4_stepup", "comm"])
def test_all_stages_start_with_growth_and_accept_layer_settings(monkeypatch, name):
    script = _script(name)
    recorded = []

    def capture(spec, options, writer):
        recorded.append((options, plain_arguments(writer.args)))
        return 0

    monkeypatch.setattr(stage_cli, "run_stage", capture)
    script.main(["--no-write"])
    defaults, args = recorded.pop()
    assert args["auto_grow"] and args["layer_cost"] is None
    assert defaults.auto_grow and defaults.growth_patience == 10
    assert defaults.layer_window == args["layer_window"] == 64
    assert (defaults.mut_add_layers, defaults.mut_del_layers, defaults.layer_cost) == (0.02, 0.01, None)
    argv = ["--growth-patience", "1", "--mut-add-layers", "0", "--mut-del-layers", "1", "--layer-cost", "0.25"]
    script.main(["--no-write", *argv, "--layer-window", "4"])
    options, args = recorded.pop()
    assert options.layer_window == args["layer_window"] == 4
    assert (args["growth_patience"], args["mut_add_layers"], args["mut_del_layers"], args["layer_cost"]) == (
        1,
        0,
        1,
        0.25,
    )
    assert options.auto_grow and options.growth_patience == 1
    assert (options.mut_add_layers, options.mut_del_layers, options.layer_cost) == (0.0, 1.0, 0.25)


def test_td_and_layer_learning_are_independent_and_accept_explicit_motor_counts(monkeypatch):
    script = _script("stage1")
    default = script.parse_args([])
    assert (default.td_value, default.plastic_layers, default.init_conns) == (None, None, 16)
    _, td = _started(monkeypatch, script, ["--td-value"])
    assert td.td_value and td.plastic_layers is None and td.init_conns == 16
    _, plastic = _started(monkeypatch, script, ["--plastic-layers", "--no-td-value"])
    assert plastic.plastic_layers and not plastic.td_value and plastic.init_conns == 13 * 256
    both = script.parse_args(["--td-value", "--plastic-layers", "--init-conns", "32"])
    assert both.td_value and both.plastic_layers and both.init_conns == 32


def test_classic_stage2_also_grows_and_accepts_the_old_flag():
    parse = _script("stage2").parse_args
    argv = ["--curriculum", "classic", "--layer-cost", "0"]
    options = parse(argv)
    assert options.auto_grow and options.layer_cost == 0
    assert parse([*argv, "--auto-grow"]) == options
    with pytest.raises(SystemExit):
        parse(["--no-auto-grow"])


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
@pytest.mark.parametrize("flags, depth", [([], 1), (["--hidden-layers", "0"], 0), (["--residual-layers", "2"], 2)])
def test_hidden_layers_exclude_the_input_projection(monkeypatch, stage, flags, depth):
    spec, options = _started(monkeypatch, _script(stage), ["--smoke", *flags])
    ctx = spec.setup(options)
    assert (ctx.brain_cfg.residual_layers, ctx.brain_cfg.projection_width) == (depth, 256)
    assert ctx.brain_cfg.camera_grid and ctx.genomes["input_w"].shape == (options.pop, 256, 553)
    assert ctx.brain_cfg.camera and ctx.genomes["camera_filters"].shape == (options.pop, 8, 5)
    assert ctx.genomes["layer_w"].shape == (options.pop, depth, 256, 256)
    assert ctx.genomes["layer_gate"].shape == (options.pop, depth)
    assert (ctx.genomes["layer_gate"] == 1).all()
    assert torch.equal(ctx.genomes["layer_count"], torch.full((options.pop,), depth, dtype=torch.int64))


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_peaks_only_vision_keeps_the_previous_projection(monkeypatch, stage):
    spec, options = _started(monkeypatch, _script(stage), ["--smoke", "--no-camera-grid"])
    ctx = spec.setup(options)
    assert ctx.brain_cfg.camera and not ctx.brain_cfg.camera_grid
    assert ctx.genomes["input_w"].shape == (options.pop, 256, 297)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_local_vision_keeps_the_wide_hidden_layer(monkeypatch, stage):
    spec, options = _started(monkeypatch, _script(stage), ["--smoke", "--no-camera"])
    ctx = spec.setup(options)
    assert not ctx.brain_cfg.camera and "camera_filters" not in ctx.genomes
    assert ctx.genomes["input_w"].shape == (options.pop, 256, 201)
    assert ctx.genomes["layer_w"].shape == (options.pop, 1, 256, 256)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_delayed_learning_reaches_new_populations_in_both_stages(monkeypatch, stage):
    spec, options = _started(monkeypatch, _script(stage), ["--smoke", "--td-value", "--plastic-layers"])
    ctx = spec.setup(options)
    assert ctx.brain_cfg.td_value and ctx.brain_cfg.plastic_layers
    assert ctx.genomes["td_w0"].shape == (options.pop, 1 + 540 + 16 + 96)
    assert ctx.genomes["conn_mask"][:, -13:].all()


def test_stage2_can_still_start_with_a_direct_readout(monkeypatch):
    spec, options = _started(monkeypatch, _script("stage2"), ["--smoke", "--direct-readout"])
    ctx = spec.setup(options)
    assert (ctx.brain_cfg.residual_layers, ctx.brain_cfg.projection_width) == (0, 0)
    assert "input_w" not in ctx.genomes and "layer_w" not in ctx.genomes


@pytest.mark.parametrize("architecture", ["gru", "gru_memory", "lstm", "transformer"])
def test_stage2_comparison_brains_start_without_residual_layers(monkeypatch, architecture):
    spec, options = _started(monkeypatch, _script("stage2"), ["--smoke", "--architecture", architecture])
    ctx = spec.setup(options)
    assert ctx.brain_cfg.architecture == architecture
    assert ctx.brain_cfg.residual_layers == 0
    assert "layer_gate" not in ctx.genomes and "layer_w" not in ctx.genomes


def test_classic_stage2_uses_the_classic_evaluator(monkeypatch):
    spec, _options = _started(monkeypatch, _script("stage2"), ["--curriculum", "classic"])
    assert (spec.train_step, spec.evaluate_best) == (stage2.train_step, stage2.evaluate_best)
    assert spec.build_summary is stage2.build_summary


@pytest.mark.parametrize(("name", "task"), [("stage4", building.DAM), ("stage4_stepup", building.STEP_UP)])
def test_building_scripts_set_up_their_own_task(monkeypatch, name, task):
    module = _script(name)
    monkeypatch.setattr(building, "setup", lambda args, chem, task: task)
    assert module._setup(None) is task


def test_a_population_starts_only_where_it_fits(monkeypatch):
    module = _script("stage2")
    outputs = module.STAGE.n_out

    def start(flag, stage, n_outputs):
        population = SimpleNamespace(config=SimpleNamespace(n_outputs=n_outputs), state={"stage": stage})
        return _started(monkeypatch, module, [flag, "population.npz"], population)

    start("--resume-population", "stage2", outputs)
    start("--init-population", "stage1", outputs)
    with pytest.raises(ValueError, match="original stage"):
        start("--resume-population", "stage1", outputs)
    with pytest.raises(ValueError, match="output count"):
        start("--init-population", "comm", outputs + 1)


@pytest.mark.parametrize("name", ["stage1", "stage2", "stage3", "stage4", "stage4_stepup", "comm"])
def test_all_stages_take_the_same_device_option(name):
    parse = _script(name).parse_args
    assert parse([]).device == str(torch.get_default_device())
    for value in ("cpu", "cuda", "cuda:1"):
        assert parse(["--device", value]).device == value
    for value in ("gpu", "meta", "cpu:1", "cuda:-1"):
        with pytest.raises(SystemExit):
            parse(["--device", value])


def test_device_selection_covers_loading_and_execution_without_leaking(monkeypatch):
    module = _script("stage1")
    devices = []

    def record_device(*args):
        devices.append(torch.empty(0).device.type)

    monkeypatch.setattr(stage_cli.RunOptions, "population", property(record_device))
    monkeypatch.setattr(stage_cli, "_record_brain_options", lambda options, args: args)
    monkeypatch.setattr(stage_cli, "FileResultWriter", record_device)
    monkeypatch.setattr(stage_cli, "run_stage", record_device)
    with torch.device("meta"):
        module.main(["--device", "cpu"])
        assert torch.empty(0).device.type == "meta"
    assert devices == ["cpu", "cpu", "cpu"]
