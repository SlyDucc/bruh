"""Check that the stage scripts and the viewer page take their settings from the stage definitions."""

import runpy
from pathlib import Path

import pytest

from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.viewer import runs

SCRIPTS = Path(__file__).resolve().parents[3] / "experiments/evolve"


@pytest.mark.parametrize("stage", STAGES.values(), ids=STAGES)
def test_the_command_line_uses_the_definition(stage):
    script = runpy.run_path(str(SCRIPTS / f"{stage.id}.py"))
    assert script["STAGE"].name == stage.id
    args = vars(script["parse_args"]([]))
    assert {name: args[name] for name in stage.defaults} == stage.defaults
    # Stage 2 has more smoke settings for its default curriculum.
    flags = ["--smoke", "--curriculum", "classic"] if stage.id == "stage2" else ["--smoke"]
    args = vars(script["parse_args"](flags))
    assert {name: args[name] for name in stage.smoke} == stage.smoke
    assert args["out_dir"].name.endswith(stage.smoke_suffix)


def test_old_runs_keep_the_settings_of_their_time():
    foraging, adaptation = STAGES["stage1"].settings({}), STAGES["stage2"].settings({})
    assert (foraging["agents_per_world"], foraging["steps"], foraging["physics_ticks"]) == (8, 400, 4)
    assert foraging["environment"] == "ecosystem"
    assert (adaptation["curriculum"], adaptation["steps"], adaptation["meal_rest"]) == ("classic", 400, 0)
    assert STAGES["comm"].settings({"steps_per_trial": 33})["steps"] == 33
    assert STAGES["comm"].settings({"steps_per_trial": 33, "steps": 9})["steps"] == 9


def test_the_page_offers_every_stage_with_its_own_choices():
    offers = {offer["id"]: offer for offer in runs.choices()}
    assert list(offers) == list(STAGES)
    assert offers["stage2"]["gens"] == 150 and offers["stage2"]["smoke_gens"] == 2
    assert [name for name, offer in offers.items() if offer["coev"]] == ["comm"]
    assert [name for name, offer in offers.items() if not offer["warm_start"]] == ["stage1"]
