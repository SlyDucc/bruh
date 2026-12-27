"""Check the flags and pass schedule of the stage rollouts on scripted frames."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.tasks import building, scripted_tasks, stage2, step_up
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

CFG = SimpleNamespace(physics_ticks=4)
SPOT, PLATEAU = (1, 1), (0, 0)  # `(x, z)` of the apron cell and the plateau cell


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def _world(material, carried, pos):
    """Return a one-world batch whose step `i` shows frame `i + 1` of the script."""
    frames = (
        torch.as_tensor(material, dtype=torch.uint8)[None],
        torch.as_tensor(carried)[None],
        torch.as_tensor(pos, dtype=torch.int32)[None],
    )
    return _frame(frames, 0)


def _frame(script, step):
    material, carried, pos = script
    agents = (len(material), 1)
    bodies = SimpleNamespace(
        pos=pos[:, step, None],
        inv_has=torch.arange(4)[None, None] < carried[:, step, None, None],
        alive=torch.ones(agents, dtype=torch.bool),
        energy=torch.ones(agents),
    )
    cells = SimpleNamespace(material=material[:, step])
    return SimpleNamespace(cells=cells, bodies=bodies, step=step, script=script)


def _scripted_step(state, genomes, chem, brain, cfg, rate_tick, *, policy):
    """Show the next frame. The food of each step is `genomes`, the meal size."""
    return _frame(state.script, state.step + 1), {"food_eaten": genomes, "alive": state.bodies.alive}


def _mask(cell):
    mask = np.zeros((1, 3, 3), bool)
    mask[0][cell] = True
    return torch.as_tensor(mask)


def _span(steps, first, last):
    """Return a flag for each frame that is on from step `first` through step `last`."""
    return np.isin(np.arange(steps + 1), np.arange(first + 1, last + 2))


STEPS = 20  # The breach must stay shut for the last 10 steps.


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        # Each case changes one part of a dam that verifies. The flags are (placed, standing, retained, verified).
        ({}, (1, 1, 1, 1)),
        ({"second": None}, (1, 0, 1, 0)),  # one brick leaves half of the breach open
        ({"second": (10, 19)}, (1, 1, 1, 1)),
        ({"second": (11, 19)}, (1, 0, 1, 0)),  # shut too late
        ({"second": (5, 18)}, (1, 0, 1, 0)),  # the dam is gone at the end
        ({"filler": "water"}, (1, 0, 1, 0)),  # water in the breach is not a dam
        ({"filler": "soil"}, (1, 0, 1, 0)),  # soil is a powder, and water sinks through it
        ({"filler": "rock"}, (1, 1, 1, 1)),  # any solid shuts the breach
        ({"left": 2}, (1, 1, 1, 1)),
        ({"left": 1}, (1, 1, 0, 0)),  # shut after the water drained into the pit
        ({"carried_after": 1}, (0, 1, 1, 1)),  # the brick did not come from the agent
    ],
)
def test_dam_flags(chem, monkeypatch, change, expected):
    case = {"second": (5, 19), "filler": "brick", "left": 8, "carried_after": 0, **change}
    monkeypatch.setattr(building, "step_world", _scripted_step)
    material = np.zeros((STEPS + 1, 3, 5, 3))
    material[_span(STEPS, 5, 19), 1, 3, 1] = chem.names.index("brick")
    if case["second"]:
        material[_span(STEPS, *case["second"]), 1, 3, 2] = chem.names.index(case["filler"])
    # Eight water cells start behind the breach at x = 0. At the end, `left` of them are there and the pit has the rest.
    water, stays = chem.names.index("water"), np.arange(8).reshape(4, 2) < case["left"]
    material[:-1, 0, 1:5, :2] = water
    material[-1, 0, 1:5, :2] = water * stays
    material[-1, 2, 1:5, :2] = water * ~stays
    carried = np.where(np.arange(STEPS + 1) > 5, case["carried_after"], 1)
    breach, pit = np.zeros((1, 3, 3), bool), np.zeros((1, 3, 3), bool)
    breach[0, 1, 1:] = pit[0, 2] = True
    rollout = building.make_building_rollout(chem, None, CFG, STEPS)
    state = _world(material, carried, np.zeros((STEPS + 1, 3)))
    food, alive, *flags = rollout(state, torch.ones((1, 1)), torch.as_tensor(breach), torch.as_tensor(pit))
    assert [int(flag[0]) for flag in flags] == list(expected)
    assert food[0, 0] == alive[0, 0] == STEPS


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        # Each case changes one part of a chain that verifies. The flags are (placed, standing, reached, verified).
        ({}, (1, 1, 1, 1)),
        ({"carried_after": 1}, (0, 1, 0, 0)),  # the brick did not come from the agent
        ({"arrive": (0, 1)}, (1, 1, 0, 0)),  # on the plateau only before the brick was placed
        ({"height": 4}, (1, 1, 0, 0)),  # inside the plateau columns but below the top
        ({"meal": 14.0}, (1, 1, 1, 0)),  # less food than one fruit
        ({"brick_y": 4}, (1, 0, 1, 0)),  # placed in the upper apron row, with nothing below it
        ({"top_y": 6, "height": 6}, (1, 0, 1, 0)),  # a high ledge needs a step of two bricks
    ],
)
def test_step_up_flags(chem, monkeypatch, change, expected):
    case = {"carried_after": 0, "arrive": (3, 3), "height": 5, "meal": 15.0, "brick_y": 3, "top_y": 5, **change}
    monkeypatch.setattr(step_up, "step_world", _scripted_step)
    material = np.zeros((5, 3, 8, 3))
    material[3:, SPOT[0], case["brick_y"], SPOT[1]] = chem.names.index("brick")
    carried = np.array([1, 1, 1, case["carried_after"], case["carried_after"]])
    pos = np.tile([2, 3, 2], (5, 1))
    pos[_span(4, *case["arrive"])] = [PLATEAU[0], case["height"], PLATEAU[1]]
    rollout = step_up.make_step_up_rollout(chem, None, CFG, 4, case["top_y"])
    state = _world(material, carried, pos)
    _food, _alive, *flags = rollout(state, torch.full((1, 1), case["meal"]), _mask(SPOT), _mask(PLATEAU))
    assert [int(flag[0]) for flag in flags] == list(expected)


def test_step_up_verification_requires_placement_reach_and_food_in_the_same_world(chem, monkeypatch):
    monkeypatch.setattr(step_up, "step_world", _scripted_step)
    material = torch.zeros((4, 2, 3, 8, 3), dtype=torch.uint8)
    material[:, 1, 1, 3, 1] = chem.names.index("brick")
    carried = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 0]])
    positions = torch.tensor([[[2, 3, 2], [0, 5, 0]]]).repeat(4, 1, 1)
    positions[2, 1, 2] = 1
    state = _frame((material, carried, positions), 0)
    meals = torch.tensor([[60.0], [60.0], [60.0], [0.0]])
    rollout = step_up.make_step_up_rollout(chem, None, CFG, 1, 5)
    _, _, placed, standing, reached, verified = rollout(
        state, meals, _mask(SPOT).expand(4, -1, -1), _mask(PLATEAU).expand(4, -1, -1)
    )
    assert placed.tolist() == [True, False, True, True]
    assert standing.all()
    assert reached.tolist() == [True, False, False, True]
    assert verified.tolist() == [True, False, False, False]


def test_step_up_fruit_never_rots(chem):
    chem = chem.replace(max_age=chem.max_age + 7)
    ages = step_up.step_up_chem(chem).max_age
    np.testing.assert_array_equal(np.flatnonzero(ages != chem.max_age), [chem.names.index("fruit")])
    assert ages[chem.names.index("fruit")] == 0


@pytest.mark.parametrize("task", ["building", "step_up", "stage2"])
def test_rollouts_drive_the_pass_rates_by_physics_ticks(chem, monkeypatch, task):
    module = {"building": building, "step_up": step_up, "stage2": stage2}[task]

    def step(state, genomes, chem, brain, cfg, rate_tick, *, policy):
        return state, {"food_eaten": torch.full((1, 1), rate_tick, dtype=torch.float32), "alive": state.bodies.alive}

    monkeypatch.setattr(module, "step_world", step)
    state = _world(np.zeros((1, 3, 5, 3)), [0], np.zeros((1, 3)))
    if task == "stage2":
        chems = stage2.stage2_chems(chem)
        extras, rollout = (torch.zeros(1, dtype=torch.int32),) * 2, stage2.make_stage2_rollout(*chems, None, CFG, 3)
        ticks = rollout(state, torch.zeros((1, 1)), *extras)[1]
    elif task == "building":
        ticks = building.make_building_rollout(chem, None, CFG, 3)(
            state, torch.zeros((1, 1)), _mask(SPOT), _mask(PLATEAU)
        )[0]
    else:
        ticks = step_up.make_step_up_rollout(chem, None, CFG, 3, 5)(
            state, torch.zeros((1, 1)), _mask(SPOT), _mask(PLATEAU)
        )[0]
    assert ticks[0, 0] == 0 + 4 + 8


def test_shift_schedule_covers_the_middle_of_the_life():
    shifts = {stage2.draw_shift_schedule(seed, 20)[1] for seed in range(200)}
    assert shifts == set(range(7, 14))


def test_food_reductions_sum_each_life():
    food = np.array([[1.0, 2.0, 4.0], [0.0, 0.0, 8.0]])
    assert scripted_tasks.mean_food(food) == 7.5
    assert scripted_tasks.post_shift_food(food, 1) == 7.0
    assert scripted_tasks.post_shift_food(food[0], 1) == 6.0


def test_trace_changes_the_chemistry_at_the_shift_step(chem, monkeypatch):
    def step(state, genomes, active, agent, cfg, *, snapshot):
        assert not snapshot
        food = active.energy[chem.names.index("fruit")][None]
        return state, food, torch.broadcast_to(food[:, None] / 60, (1, 13)), ()

    monkeypatch.setattr(scripted_tasks, "advance_world", step)

    first, second = scripted_tasks.phase_chems(chem)
    cfg = SimpleNamespace(max_agents=1, body=None)
    trace = scripted_tasks.make_trace_fn(object(), cfg, first, 4, {"x": torch.zeros(1)}, chem2=second, shift_step=2)
    body = SimpleNamespace(
        pos=torch.zeros((1, 3), dtype=torch.int32),
        inv_has=torch.zeros((1, 1), dtype=torch.bool),
        alive=torch.ones(1, dtype=torch.bool),
    )
    hist, _final = trace(SimpleNamespace(bodies=body))
    np.testing.assert_array_equal(hist["food"][:, 0], [60, 60, 0, 0])
    np.testing.assert_array_equal(hist["logits"][:, 0, 0], [1, 1, 0, 0])


def _life(steps=2, **changes):
    """Return a recorded life of one still agent in an air grid, with the given history fields replaced."""
    hist = {
        "material": np.zeros((steps, 4, 4, 4), np.uint8),
        "food": np.zeros((steps, 1)),
        "inv_has": np.zeros((steps, 1), bool),
        "logits": np.zeros((steps, 1, 13)),
        "sound": np.zeros((steps, 2, 2, 2)),
        "pos": np.zeros((steps, 1, 3), int),
    }
    return {**hist, **changes}


def _detected(chem, **changes):
    life = _life(**changes)
    return scripted_tasks.interaction_detectors(life, np.zeros((4, 4, 4)), np.zeros((2, 2, 2)), chem)


def test_place_and_signal_need_the_matching_choice(chem):
    logits = np.zeros((2, 1, 13))
    dropped = np.array([[True], [False]])
    assert not _detected(chem, inv_has=dropped, logits=logits)["place"]
    logits[:, 0, 7 + 3] = 1.0
    assert _detected(chem, inv_has=dropped, logits=logits)["place"]
    signal = np.zeros((2, 1, 13))
    signal[:, 0, 6] = 1.0
    sound = np.zeros((2, 2, 2, 2))
    for level, heard in ((0.3, False), (0.4, True)):  # Moving alone makes a sound of up to 0.35.
        sound[1, 0, 0, 0] = level
        assert _detected(chem, logits=signal, sound=sound)["signal"] is heard


def test_a_plant_from_the_start_is_no_sprout(chem):
    plant = np.zeros((4, 4, 4), np.uint8)
    plant[1, 1, 1] = chem.names.index("plant")
    meta = {"berm": [(3, 3, 3)], "terrace": (0, 2, 0, 2, 1)}
    hist = _life(material=np.stack([plant, plant]))
    assert not scripted_tasks.chain_parts(hist, plant, meta, chem)["plant_sprouted"]
    assert scripted_tasks.chain_parts(hist, np.zeros_like(plant), meta, chem)["plant_sprouted"]
