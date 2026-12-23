"""Contract tests for the stage evaluator checkpoint/verdict rules.

Stages 1 through 4 share scoring functions in ``scenarios/evaluation/``:

- ``checkpoint_key(...) -> tuple``: higher tuple wins; a new checkpoint
  replaces the saved best only when its key is strictly greater (ties keep
  the earlier checkpoint), so a worse final generation never overwrites
  ``best_genome.npz``.
- ``judge_pass(...) -> bool``: the stage pass bar, judged on the best
  checkpoint metrics (never on the final generation).

Assumed signatures (matching each stage's eval values):

- Stage 1 evaluator: ``checkpoint_key(eval_food_plastic)`` and
  ``judge_pass(best_food, best_knockout, random_food, blind_food)`` with pass bar
  ``best_food >= 3.0 * random_food and best_food > max(0.0, blind_food, best_knockout)``.
- Stage 2 evaluator: ``checkpoint_key(eval_post_plastic)`` and
  ``judge_pass(best_post, best_knockout_post, random_post)`` with pass bar
  ``best_post > 0 and best_post >= 1.5 * best_knockout_post and best_post >= 3.0 * random_post``.
- Stage 3 evaluator: ``checkpoint_key(ev, ko, no_dig_food, baselines)`` and
  ``judge_pass(ev, ko, no_dig_food, baselines)`` where ``ev``/``ko`` are evaluator
  summary dicts, ``no_dig_food`` is None when that control did not run, and
  ``baselines`` carries ``reactive_food``/``wait_food``.
  Key is ``(judge_pass(ev, ko, no_dig_food, baselines), ev["food"])``.
- shared Stage 4 evaluator: ``checkpoint_key(ev, no_place, ko)`` and
  ``judge_pass(ev, no_place, ko)`` with evaluator summary dicts. Key is
  ``(judge_pass(ev, no_place, ko), ev["building_verified"] >= 0.5, ev["food"])``.
"""

from evolutionary_neural_networks.scenarios.evaluation import building as building_eval
from evolutionary_neural_networks.scenarios.evaluation import foraging as foraging_eval
from evolutionary_neural_networks.scenarios.evaluation import stage2 as stage2_eval
from evolutionary_neural_networks.scenarios.evaluation import stage3 as stage3_eval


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


def test_stage1_checkpoint_order() -> None:
    """Stage1 scalar helpers: worse finals never replace the best; verdict follows best."""
    assert isinstance(foraging_eval.checkpoint_key(10.0), tuple) and len(foraging_eval.checkpoint_key(10.0)) == 1
    assert foraging_eval.checkpoint_key(10.0) > foraging_eval.checkpoint_key(1.0)
    assert _retained_index([foraging_eval.checkpoint_key(10.0), foraging_eval.checkpoint_key(1.0)]) == 0
    assert _retained_index([foraging_eval.checkpoint_key(1.0), foraging_eval.checkpoint_key(10.0)]) == 1
    assert _retained_index([foraging_eval.checkpoint_key(10.0), foraging_eval.checkpoint_key(10.0)]) == 0
    assert foraging_eval.judge_pass(10.0, 4.0, 2.0, 5.0) is True
    assert foraging_eval.judge_pass(1.0, 0.5, 2.0, 0.0) is False
    assert foraging_eval.judge_pass(0.0, 0.0, 0.0, 0.0) is False
    assert foraging_eval.judge_pass(0.0, -1.0, 0.0, 0.0) is False
    assert foraging_eval.judge_pass(10.0, None, 2.0, 0.0) is None


def test_stage2_checkpoint_order() -> None:
    """Stage2 scalar helpers: worse finals never replace the best; verdict follows best."""
    assert isinstance(stage2_eval.checkpoint_key(10.0), tuple) and len(stage2_eval.checkpoint_key(10.0)) == 1
    assert stage2_eval.checkpoint_key(10.0) > stage2_eval.checkpoint_key(5.0)
    assert _retained_index([stage2_eval.checkpoint_key(10.0), stage2_eval.checkpoint_key(5.0)]) == 0
    assert _retained_index([stage2_eval.checkpoint_key(5.0), stage2_eval.checkpoint_key(10.0)]) == 1
    assert _retained_index([stage2_eval.checkpoint_key(10.0), stage2_eval.checkpoint_key(10.0)]) == 0
    assert stage2_eval.judge_pass(10.0, 4.0, 2.0) is True
    assert stage2_eval.judge_pass(5.0, 4.0, 2.0) is False
    assert stage2_eval.judge_pass(0.0, 0.0, 0.0) is False


def test_stage3_checkpoint_order() -> None:
    """Stage3 dict helpers: passing beats higher-food failing; verdict follows best."""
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
    passing3 = _stage3_ev(food=6.0, chain_verified=0.6)
    ko3 = _stage3_ev(food=2.0, chain_verified=0.0)
    no_dig3 = 5.0
    high_food_failing3 = _stage3_ev(food=20.0, chain_verified=0.4)
    ko_blocked3 = _stage3_ev(food=6.0, chain_verified=0.6)
    ko_blocked3_ko = _stage3_ev(food=6.0, chain_verified=0.6)
    key_passing3 = stage3_eval.checkpoint_key(passing3, ko3, no_dig3, baselines3)
    key_high3 = stage3_eval.checkpoint_key(high_food_failing3, ko3, no_dig3, baselines3)
    assert isinstance(key_passing3, tuple) and len(key_passing3) == 2
    assert key_passing3[0] is True and key_passing3[1] == 6.0
    assert stage3_eval.judge_pass(passing3, ko3, no_dig3, baselines3) is True
    assert stage3_eval.judge_pass(high_food_failing3, ko3, no_dig3, baselines3) is False
    assert stage3_eval.judge_pass(ko_blocked3, ko_blocked3_ko, no_dig3, baselines3) is False
    assert key_passing3 > key_high3
    keys3 = [key_high3, key_passing3, stage3_eval.checkpoint_key(_stage3_ev(30.0, 0.4), ko3, no_dig3, baselines3)]
    assert _retained_index(keys3) == 1


def test_stage4_checkpoint_order() -> None:
    """Stage4 dict helpers: passing or verified beats higher-food failing checkpoints."""
    passing4 = _stage4_ev(food=10.0, alive_steps=100.0, building_verified=0.8)
    passing4_no_place = _stage4_ev(food=5.0, alive_steps=50.0, building_verified=0.0)
    ko4_low = _stage4_ev(food=4.0, alive_steps=90.0, building_verified=0.0)
    high_food_failing4 = _stage4_ev(food=50.0, alive_steps=100.0, building_verified=0.2)
    failing4_no_place = _stage4_ev(food=40.0, alive_steps=90.0, building_verified=0.0)
    verified_failing4 = _stage4_ev(food=10.0, alive_steps=100.0, building_verified=0.9)
    weak_ratio_no_place = _stage4_ev(food=9.0, alive_steps=95.0, building_verified=0.0)
    key_passing = building_eval.checkpoint_key(passing4, passing4_no_place, ko4_low)
    key_high = building_eval.checkpoint_key(high_food_failing4, failing4_no_place, ko4_low)
    key_verified = building_eval.checkpoint_key(verified_failing4, weak_ratio_no_place, ko4_low)
    assert isinstance(key_passing, tuple) and len(key_passing) == 3
    assert key_passing[0] is True and key_passing[1] is True and key_passing[2] == 10.0
    assert building_eval.judge_pass(passing4, passing4_no_place, ko4_low) is True
    assert building_eval.judge_pass(high_food_failing4, failing4_no_place, ko4_low) is False
    assert building_eval.judge_pass(verified_failing4, weak_ratio_no_place, ko4_low) is False
    assert key_passing > key_high
    assert key_verified > key_high
    keys = [key_high, key_passing, building_eval.checkpoint_key(high_food_failing4, failing4_no_place, ko4_low)]
    assert _retained_index(keys) == 1


def test_pass_bars_include_their_edges() -> None:
    """A score exactly on a limit passes, just below it fails, and a tie with a control fails."""
    stage1 = foraging_eval.judge_pass
    assert [
        stage1(*x)
        for x in (
            (6.0, 5.9, 2.0, 5.9),
            (5.9, 1.0, 2.0, 1.0),
            (6.0, 6.0, 2.0, 1.0),
            (6.0, 1.0, 2.0, 6.0),
        )
    ] == [True, False, False, False]
    stage2 = stage2_eval.judge_pass
    assert [stage2(*x) for x in ((6.0, 4.0, 2.0), (5.9, 4.0, 1.0), (5.9, 1.0, 2.0))] == [True, False, False]
    ko = _stage3_ev(1.0, 0.0)
    for food, chain, reactive, wait, no_dig, passes in (
        (13.0, 0.5, 10.0, 10.0, 12.9, True),
        (12.9, 0.5, 10.0, 1.0, 1.0, False),
        (12.9, 0.5, 1.0, 10.0, 1.0, False),
        (13.0, 0.49, 10.0, 10.0, 1.0, False),
        (13.0, 0.5, 10.0, 10.0, 13.0, False),
        (13.0, 0.5, 10.0, 10.0, None, False),
    ):
        baselines = {"reactive_food": reactive, "wait_food": wait}
        assert stage3_eval.judge_pass(_stage3_ev(food, chain), ko, no_dig, baselines) is passes
    denied, off = _stage4_ev(10.0, 100.0, 0.0), _stage4_ev(1.0, 1.0, 0.0)
    for food, verified, passes in ((15.0, 0.5, True), (14.9, 0.5, False), (15.0, 0.49, False)):
        assert building_eval.judge_pass(_stage4_ev(food, 100.0, verified), denied, off) is passes
