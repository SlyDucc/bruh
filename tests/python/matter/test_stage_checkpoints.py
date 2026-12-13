"""Contract tests for the stage-script checkpoint/verdict rule (brief 221, slice 5).

Each of the five stage evolution scripts must expose two pure helpers:

- ``_checkpoint_key(...) -> tuple``: higher tuple wins; a new checkpoint
  replaces the saved best only when its key is strictly greater (ties keep
  the earlier checkpoint), so a worse final generation never overwrites
  ``best_genome.npz``.
- ``_judge_pass(...) -> bool``: the stage pass bar, judged on the best
  checkpoint metrics (never on the final generation).

Assumed signatures (one per script, matching each script's existing eval
values; the implementer must match these exactly):

- stage1: ``_checkpoint_key(eval_food_plastic)`` and
  ``_judge_pass(best_food, best_knockout, random_food)`` with pass bar
  ``best_food > 0 and best_food >= 3.0 * random_food and best_knockout < best_food``.
- stage2: ``_checkpoint_key(eval_post_plastic)`` and
  ``_judge_pass(best_post, best_knockout_post, random_post)`` with pass bar
  ``best_post > 0 and best_post >= 1.5 * best_knockout_post and best_post >= 3.0 * random_post``.
- stage3: ``_checkpoint_key(ev, ko, baselines)`` and
  ``_judge_pass(ev, ko, baselines)`` where ``ev``/``ko`` are evaluator
  summary dicts and ``baselines`` carries ``reactive_food``/``wait_food``.
  Key is ``(judge_pass(ev, ko, baselines), ev["food"])``.
- stage4 and stage4_stepup: ``_checkpoint_key(ev, no_place, ko)`` and
  ``_judge_pass(ev, no_place, ko)`` with evaluator summary dicts. Key is
  ``(judge_pass(ev, no_place, ko), ev["building_verified"] >= 0.5, ev["food"])``.

Scripts are loaded by file path so a missing helper raises ``AttributeError``.
"""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.xdist_group("passes")

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_FILES = {
    "stage1": REPO_ROOT / "experiments" / "matter_evolve_stage1.py",
    "stage2": REPO_ROOT / "experiments" / "matter_evolve_stage2.py",
    "stage3": REPO_ROOT / "experiments" / "matter_evolve_stage3.py",
    "stage4": REPO_ROOT / "experiments" / "matter_evolve_stage4.py",
    "stage4_stepup": REPO_ROOT / "experiments" / "matter_evolve_stage4_stepup.py",
}


def _load_script(name: str):
    path = SCRIPT_FILES[name]
    spec = importlib.util.spec_from_file_location(f"enn_stage_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _retained_index(keys) -> int:
    """Index kept by the save-best rule: replace only on a strictly greater key."""
    best = 0
    for i in range(1, len(keys)):
        if keys[i] > keys[best]:
            best = i
    return best


def _stage3_ev(food: float, chain_verified: float) -> dict:
    return {
        "food": food,
        "alive_steps": 100.0,
        "berm_dug": 0.0,
        "water_in_terrace": 0.0,
        "irrigated_growth": 0.0,
        "seed_placed": 0.0,
        "plant_sprouted": 0.0,
        "chain_verified": chain_verified,
    }


def _stage4_ev(food: float, alive_steps: float, building_verified: float) -> dict:
    # Superset of the stage4 and stage4_stepup evaluator summary dicts.
    return {
        "food": food,
        "alive_steps": alive_steps,
        "placed": 0.0,
        "placed_in_apron": 0.0,
        "dam_standing": 0.0,
        "step_standing": 0.0,
        "reached_ledge": 0.0,
        "water_retained": 0.0,
        "building_verified": building_verified,
    }


def _check_stage1(s1) -> None:
    """Stage1 scalar helpers: worse finals never replace the best; verdict follows best."""
    # (a) + (b), stage1 scalar helpers: worse final never replaces best;
    # the verdict follows the best checkpoint, not the final generation.
    assert isinstance(s1._checkpoint_key(10.0), tuple) and len(s1._checkpoint_key(10.0)) == 1
    assert s1._checkpoint_key(10.0) > s1._checkpoint_key(1.0)
    assert _retained_index([s1._checkpoint_key(10.0), s1._checkpoint_key(1.0)]) == 0
    assert _retained_index([s1._checkpoint_key(1.0), s1._checkpoint_key(10.0)]) == 1
    assert _retained_index([s1._checkpoint_key(10.0), s1._checkpoint_key(10.0)]) == 0  # tie keeps earlier
    assert s1._judge_pass(10.0, 4.0, 2.0) is True  # best passes
    assert s1._judge_pass(1.0, 0.5, 2.0) is False  # final fails (below 3x random)
    assert s1._judge_pass(1.0, 0.5, 2.0) is False  # best fails even if a later final would pass
    assert s1._judge_pass(10.0, 4.0, 2.0) is True

    # (d) stage1 rejects a zero best food, even with a zero random baseline.
    assert s1._judge_pass(0.0, 0.0, 0.0) is False
    assert s1._judge_pass(0.0, -1.0, 0.0) is False


def _check_stage2(s2) -> None:
    """Stage2 scalar helpers: worse finals never replace the best; verdict follows best."""
    # (a) + (b), stage2 scalar helpers.
    assert isinstance(s2._checkpoint_key(10.0), tuple) and len(s2._checkpoint_key(10.0)) == 1
    assert s2._checkpoint_key(10.0) > s2._checkpoint_key(5.0)
    assert _retained_index([s2._checkpoint_key(10.0), s2._checkpoint_key(5.0)]) == 0
    assert _retained_index([s2._checkpoint_key(5.0), s2._checkpoint_key(10.0)]) == 1
    assert _retained_index([s2._checkpoint_key(10.0), s2._checkpoint_key(10.0)]) == 0  # tie keeps earlier
    assert s2._judge_pass(10.0, 4.0, 2.0) is True  # best passes: >= 1.5x knockout, >= 3x random
    assert s2._judge_pass(5.0, 4.0, 2.0) is False  # final fails the knockout bar
    assert s2._judge_pass(5.0, 4.0, 2.0) is False  # best fails even if a later final would pass
    assert s2._judge_pass(10.0, 4.0, 2.0) is True
    assert s2._judge_pass(0.0, 0.0, 0.0) is False  # post-plastic zero rejected


def _check_stage3(s3) -> None:
    """Stage3 dict helpers: passing beats higher-food failing; verdict follows best."""
    # (a) + (b) + (c), stage3 dict helpers: a passing checkpoint with lower
    # food beats a non-passing checkpoint with higher food, and the verdict
    # follows the best checkpoint rather than the final generation.
    baselines3 = {
        "random_food": 1.0,
        "random_chain_frac": 0.0,
        "reactive_food": 4.0,
        "reactive_chain_frac": 0.0,
        "wait_food": 4.0,
        "wait_chain_frac": 0.0,
        "chain_agent_food": 1.0,
        "chain_agent_chain_frac": 0.0,
    }
    passing3 = _stage3_ev(food=6.0, chain_verified=0.6)  # >= 1.3x reactive/wait (5.2), chain >= 0.5
    ko3 = _stage3_ev(food=2.0, chain_verified=0.0)
    high_food_failing3 = _stage3_ev(food=20.0, chain_verified=0.4)  # fails chain bar
    ko_blocked3 = _stage3_ev(food=6.0, chain_verified=0.6)
    ko_blocked3_ko = _stage3_ev(food=6.0, chain_verified=0.6)  # food not > knockout food
    key_passing3 = s3._checkpoint_key(passing3, ko3, baselines3)
    key_high3 = s3._checkpoint_key(high_food_failing3, ko3, baselines3)
    assert isinstance(key_passing3, tuple) and len(key_passing3) == 2
    assert key_passing3[0] is True and key_passing3[1] == 6.0
    assert s3._judge_pass(passing3, ko3, baselines3) is True
    assert s3._judge_pass(high_food_failing3, ko3, baselines3) is False
    assert s3._judge_pass(ko_blocked3, ko_blocked3_ko, baselines3) is False
    assert key_passing3 > key_high3  # (c) passing wins despite lower food
    keys3 = [key_high3, key_passing3, s3._checkpoint_key(_stage3_ev(30.0, 0.4), ko3, baselines3)]
    assert _retained_index(keys3) == 1  # (a) later higher-food failures never overwrite


def _check_stage4_pair(s4, s4_stepup) -> None:
    """Stage4 dict helpers: passing or verified beats higher-food failing checkpoints."""
    # (a) + (b) + (c), stage4 and stage4_stepup dict helpers.
    passing4 = _stage4_ev(food=10.0, alive_steps=100.0, building_verified=0.8)
    passing4_no_place = _stage4_ev(food=5.0, alive_steps=50.0, building_verified=0.0)  # food ratio 2.0
    ko4_low = _stage4_ev(food=4.0, alive_steps=90.0, building_verified=0.0)
    high_food_failing4 = _stage4_ev(food=50.0, alive_steps=100.0, building_verified=0.2)
    failing4_no_place = _stage4_ev(food=40.0, alive_steps=90.0, building_verified=0.0)  # ratios below 1.5
    verified_failing4 = _stage4_ev(food=10.0, alive_steps=100.0, building_verified=0.9)
    weak_ratio_no_place = _stage4_ev(food=9.0, alive_steps=95.0, building_verified=0.0)  # ratios below 1.5
    for script, label in ((s4, "stage4"), (s4_stepup, "stage4_stepup")):
        key_passing = script._checkpoint_key(passing4, passing4_no_place, ko4_low)
        key_high = script._checkpoint_key(high_food_failing4, failing4_no_place, ko4_low)
        key_verified = script._checkpoint_key(verified_failing4, weak_ratio_no_place, ko4_low)
        assert isinstance(key_passing, tuple) and len(key_passing) == 3, label
        assert key_passing[0] is True and key_passing[1] is True and key_passing[2] == 10.0, label
        assert script._judge_pass(passing4, passing4_no_place, ko4_low) is True, label
        assert script._judge_pass(high_food_failing4, failing4_no_place, ko4_low) is False, label
        assert script._judge_pass(verified_failing4, weak_ratio_no_place, ko4_low) is False, label
        # (c) passing/verified checkpoints beat higher-food non-passing ones.
        assert key_passing > key_high, label
        assert key_verified > key_high, label  # verified element breaks the tie before food
        keys = [key_high, key_passing, script._checkpoint_key(high_food_failing4, failing4_no_place, ko4_low)]
        assert _retained_index(keys) == 1, label  # (a) worse finals never overwrite the best


def test_all_stage_scripts_judge_best_and_never_overwrite_with_worse_final():
    s1 = _load_script("stage1")
    s2 = _load_script("stage2")
    s3 = _load_script("stage3")
    s4 = _load_script("stage4")
    s4_stepup = _load_script("stage4_stepup")
    _check_stage1(s1)
    _check_stage2(s2)
    _check_stage3(s3)
    _check_stage4_pair(s4, s4_stepup)
