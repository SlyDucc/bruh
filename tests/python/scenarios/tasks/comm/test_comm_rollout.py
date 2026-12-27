"""Communication-stage rollout, seed-set, and scripted-agent tests."""

import numpy as np
import pytest
import torch
from _comm_helpers import (
    GRID_MIN,
    _assert_food_seq,
    _assert_rerun_equal,
    _assert_rollout_outputs,
    _comm_setup,
    _CounterListener,
    _fresh_genome,
    _fruit_rgb,
    _make_chem,
    _make_chem_c,
    _matter_obs,
    _mid,
)

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs, matter_brain_config
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedListener, ScriptedPeeker, ScriptedScout
from evolutionary_neural_networks.scenarios.tasks.comm import (
    EVAL_SEED_BASE,
    TRAIN_SEED_MOD,
    VAL_SEED_BASE,
    build_comm_cells,
    food_side_draw,
    make_comm_rollout,
    prepare_trial_scan,
    signal_mutual_info_bits,
    trial_context,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack, updated


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def test_signal_mutual_info_bits_bounds() -> None:
    foods = np.array([0, 0, 1, 1], dtype=np.int32)
    perfect = np.asarray([[0.9, -0.9], [0.9, -0.9], [-0.9, 0.9], [-0.9, 0.9]], dtype=np.float32)
    assert signal_mutual_info_bits(perfect, foods) == pytest.approx(1.0, abs=1e-6)
    constant = np.asarray([[0.9, -0.9]] * 4, dtype=np.float32)
    assert signal_mutual_info_bits(constant, foods) == pytest.approx(0.0, abs=1e-6)
    crossed_foods = np.array([0, 1, 0, 1], dtype=np.int32)
    crossed = np.asarray([[0.9, -0.9], [0.9, -0.9], [-0.9, 0.9], [-0.9, 0.9]], dtype=np.float32)
    assert signal_mutual_info_bits(crossed, crossed_foods) == pytest.approx(0.0, abs=1e-6)
    silent = np.zeros((4, 2), dtype=np.float32)
    assert signal_mutual_info_bits(silent, foods) == pytest.approx(0.0, abs=1e-6)
    per_trial = perfect.reshape(2, 2, 2)  # two worlds of two trials
    assert signal_mutual_info_bits(per_trial, foods.reshape(2, 2)) == pytest.approx(1.0, abs=1e-6)
    for sig in (perfect, constant, crossed, silent):
        mi = signal_mutual_info_bits(sig, foods)
        assert 0.0 <= mi <= 1.0


def test_comm_seed_sets_disjoint() -> None:
    """Train, validation, and held-out seed sets never overlap."""
    assert EVAL_SEED_BASE == 50000
    assert VAL_SEED_BASE == 51000
    assert TRAIN_SEED_MOD == 10000
    eval_set = {EVAL_SEED_BASE + i for i in range(8)}
    val_set = {VAL_SEED_BASE + i for i in range(8)}
    assert eval_set == set(range(50000, 50008))
    assert val_set == set(range(51000, 51008))
    train_set = {
        (seed + gen * seeds + s) % TRAIN_SEED_MOD
        for seed in (0, 7, 12345)
        for gen in range(60)
        for seeds in (8, 16, 64)
        for s in range(seeds)
    }
    assert train_set <= set(range(TRAIN_SEED_MOD))
    assert train_set.isdisjoint(eval_set)
    assert train_set.isdisjoint(val_set)
    assert eval_set.isdisjoint(val_set)


def _run_comm(chem_c, setup, steps_per_trial: int, trials: int):
    """Run one pinned multi-trial comm rollout and return its 9-tuple."""
    rollout = make_comm_rollout(
        chem_c, ScriptedScout(), setup["brain_listener"], setup["wcfg"], steps_per_trial, trials
    )
    return rollout(
        setup["states"],
        setup["scout_genomes"],
        setup["listener_genomes"],
        setup["west"],
        setup["east"],
        setup["food0"],
        setup["rng_keys"],
    )


def test_comm_rollout_food_side_sequence_seeded_and_varies() -> None:
    """Food-side draws are seeded per trial and vary.

    No rollout: the per-trial draw is `comm.food_side_draw`, the
    same production function `scan_body` calls, applied directly
    here. Trial 0 keeps the passed sides; later trials must vary
    across trials and worlds and reproduce bit-identically on a
    rerun. The rollout wiring (production sequence equals this
    draw) is pinned at tiny size in the carry test below.
    """
    worlds, trials = 8, 6
    rng_keys = rng.split(rng.key(12345), worlds)
    food0 = np.tile(np.asarray([0, 1], dtype=np.int32), worlds // 2)

    def draw_sequence():
        seq = np.zeros((worlds, trials), dtype=np.int32)
        seq[:, 0] = food0
        for w in range(worlds):
            for t in range(1, trials):
                seq[w, t] = int(food_side_draw(rng_keys[w], t))
        return seq

    seq = draw_sequence()
    assert seq.shape == (worlds, trials) and seq.dtype == np.int32
    np.testing.assert_array_equal(seq[:, 0], food0)
    assert set(seq.flatten().tolist()) <= {0, 1}
    assert set(seq.flatten().tolist()) == {0, 1}
    assert not bool(np.all(seq == food0[:, None]))
    assert not bool(np.all(seq == seq[0]))
    np.testing.assert_array_equal(draw_sequence(), seq)


def _fresh_carry_rng(setup, brain, w):
    """Return the fresh init carry `rng` leaf for world `w` in `setup`."""
    carry_key = rng.split(setup["init_keys"][w], 2)[0]
    fresh = brain.initialize_carry(rng.split(carry_key, 2)[1], None)
    return np.asarray(fresh["rng"])


def test_listener_brain_carry_evolves_across_applies() -> None:
    """Two steps advance the listener's random key twice."""
    cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    brain, genome = _fresh_genome(cfg, seed=3)
    obs = _matter_obs(20, seed=21)
    carry0 = brain.initialize_carry(rng.key(0), None)
    _act1, carry1 = brain.apply(genome, carry0, obs)
    _act2, carry2 = brain.apply(genome, carry1, obs)
    assert not np.array_equal(np.asarray(carry1["rng"]), np.asarray(carry0["rng"]))
    assert not np.array_equal(np.asarray(carry2["rng"]), np.asarray(carry1["rng"]))


def test_comm_rollout_listener_carry_counter_persists(chem_c: Chemistry) -> None:
    """Default tier: listener carry persists across trials.

    One `trials=2, steps_per_trial=2` rollout on one world (the builder-minimum 14 by 8 by 14 grid) with the 1-field
    `_CounterListener` (`carry["n"] + 1` per apply): the final count is 4 only if the carry survives the trial reset
    (a per-trial reset would leave 2). The food sequence pins the production draw wiring, and a rerun reproduces every
    output leaf for leaf. The `GrowingBrain` check at 2 worlds is the slow test below.
    """
    setup = _comm_setup(chem_c, worlds=1)
    out = _run_comm(chem_c, setup, steps_per_trial=2, trials=2)
    assert "n" in out[8]
    np.testing.assert_array_equal(np.asarray(out[8]["n"]), np.asarray([4], dtype=np.int32))
    _assert_food_seq(setup, out)
    _assert_rollout_outputs(out, worlds=setup["worlds"], steps_per_trial=2, trials=2)
    _assert_rerun_equal(out, _run_comm(chem_c, setup, steps_per_trial=2, trials=2))


def test_completed_world_stops_while_its_neighbor_keeps_playing(chem_c: Chemistry) -> None:
    """The first listener enters the empty chamber immediately. The other waits for the timeout."""
    setup = _comm_setup(chem_c, worlds=2)
    states = setup["states"]
    air = states.cells.material[0, :, 1, :] == _mid(chem_c, "air")
    x, z = np.argwhere(np.asarray(setup["east"][0] & air))[0]
    bodies = states.bodies.replace(pos=updated(states.bodies.pos, (0, 1), torch.tensor([x, 1, z])))
    worlds = {**setup, "states": states.replace(bodies=bodies)}
    out = _run_comm(chem_c, worlds, steps_per_trial=5, trials=1)
    np.testing.assert_array_equal(out[4], [True, False])
    np.testing.assert_array_equal(out[1], [[1, 1], [5, 5]])
    np.testing.assert_array_equal(out[8]["n"], [1, 5])


@pytest.mark.slow
def test_comm_rollout_listener_carry_persists_across_trials(chem_c: Chemistry) -> None:
    """Slow tier: listener carry persists across trials in the rollout.

    Two runs on `GRID_MIN`: `trials=1` (`out1`) and `trials=2` (`out2`), 2 steps per trial. Both carry `rng`
    leaves differ from the fresh init carry, and the two-trial leaf differs from the one-trial leaf for every world (4
    applies vs 2; a per-trial reset would leave both at 2). The food sequence pins the production draw wiring (trial 0
    keeps the passed sides, trial 1 equals `food_side_draw(rng_keys[w], 1)`), and a rerun reproduces every output leaf
    for leaf.

    Fast siblings: `test_comm_rollout_listener_carry_counter_persists`,
    `test_listener_brain_carry_evolves_across_applies` and `test_comm_rollout_food_side_sequence_seeded_and_varies`.
    """
    cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    brain, genome = _fresh_genome(cfg, seed=3)
    setup = _comm_setup(chem_c, worlds=2, listener=brain, genome=genome)
    out1 = _run_comm(chem_c, setup, steps_per_trial=2, trials=1)
    out2 = _run_comm(chem_c, setup, steps_per_trial=2, trials=2)
    final1, final2 = out1[8], out2[8]
    assert "rng" in final2 and np.asarray(final2["rng"]).shape == (2, 2)
    for w in range(setup["worlds"]):
        fresh = _fresh_carry_rng(setup, brain, w)
        assert not np.array_equal(np.asarray(final1["rng"][w]), fresh)
        assert not np.array_equal(np.asarray(final2["rng"][w]), fresh)
        assert not np.array_equal(np.asarray(final2["rng"][w]), np.asarray(final1["rng"][w]))
    _assert_food_seq(setup, out2)
    _assert_rollout_outputs(out2, worlds=setup["worlds"], steps_per_trial=2, trials=2)
    _assert_rerun_equal(out2, _run_comm(chem_c, setup, steps_per_trial=2, trials=2))


def _scout_obs(chem: Chemistry, side: str) -> BrainObs:
    """Return an obs with pure fruit RGB on one near/far half only.

    Near cells are `(3, 3, 3)` in `(forward, up, right)`; far cells
    are pooled `(3, 3, 3)` blocks. The chosen half gets exact fruit
    colour with a solid state channel; the rest gets air colour
    with a gas state channel, so any red-score comparison sees it.
    """
    spatial = np.zeros((54, 10), dtype=np.float32)
    air_rgb = np.asarray(chem.color[_mid(chem, "air")], dtype=np.float32) / 255.0
    spatial[:, 0:3] = air_rgb
    spatial[:, 3] = 1.0
    fruit_rgb = _fruit_rgb(chem)
    near = np.arange(27).reshape(3, 3, 3)
    far = np.arange(27).reshape(3, 3, 3)
    if side == "left":
        near_idx = near[:, :, 0].flatten()
        far_idx = 27 + far[:, :, 0].flatten()
    else:
        near_idx = near[:, :, 2].flatten()
        far_idx = 27 + far[:, :, 2].flatten()
    for idx in np.concatenate([near_idx, far_idx]):
        spatial[idx, 0:3] = fruit_rgb
        spatial[idx, 3] = 0.0
    return BrainObs(
        spatial=torch.as_tensor(spatial),
        scalar=torch.zeros((20,), dtype=torch.float32),
        aim_features=torch.zeros((10,), dtype=torch.float32),
        reward_delta=torch.zeros((), dtype=torch.float32),
        born=torch.zeros((), dtype=torch.bool),
    )


def test_scripted_scout_flip_negates_signal(chem: Chemistry) -> None:
    """Left fruit emits (+0.9, -0.9); flip negates both channels.

    The scout stands in place, so movement logits stay at zero.
    """
    left = _scout_obs(chem, "left")
    right = _scout_obs(chem, "right")
    for scout, obs, want in (
        (ScriptedScout(), left, (0.9, -0.9)),
        (ScriptedScout(), right, (-0.9, 0.9)),
        (ScriptedScout(flip=True), left, (-0.9, 0.9)),
        (ScriptedScout(flip=True), right, (0.9, -0.9)),
    ):
        carry = scout.initialize_carry(rng.key(0), None)
        action, _next = scout.apply(scout.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[6]) == pytest.approx(want[0], abs=1e-6)
        assert float(logits[13]) == pytest.approx(want[1], abs=1e-6)
        np.testing.assert_allclose(logits[0:6], 0.0, atol=1e-6)


def test_scripted_listener_reacts_to_heard_sign() -> None:
    listener = ScriptedListener()
    outs = []
    for heard in (0.5, -0.5):
        scalar = np.zeros((20,), dtype=np.float32)
        scalar[16] = heard
        obs = BrainObs(
            spatial=torch.zeros((54, 10), dtype=torch.float32),
            scalar=torch.as_tensor(scalar),
            aim_features=torch.zeros((10,), dtype=torch.float32),
            reward_delta=torch.zeros((), dtype=torch.float32),
            born=torch.zeros((), dtype=torch.bool),
        )
        carry = listener.initialize_carry(rng.key(0), None)
        action, _next = listener.apply(listener.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[1]) > 0.3
        outs.append(logits)
    assert not np.array_equal(outs[0], outs[1])


def _scripted_life(chem_c, listener, steps_per_trial: int, trials: int, **body):
    """Run a scripted pair on four rotated 14-wide worlds and return the rollout outputs as arrays."""
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2, **body), max_agents=2, physics_ticks=1)
    built = [build_comm_cells(GRID_MIN, chem_c, seed=EVAL_SEED_BASE + w, side=w, food_side=w % 2) for w in range(4)]
    states = []
    for w, (cells, spawn, meta) in enumerate(built):
        state = init_world(wcfg, chem_c, listener, rng.key(w), spawn_pos=spawn, cells=cells)
        facing = torch.as_tensor(meta["init_facing"], dtype=torch.int32)
        states.append(state.replace(bodies=state.bodies.replace(facing=facing)))
    scout = ScriptedScout()
    out = make_comm_rollout(chem_c, scout, listener, wcfg, steps_per_trial=steps_per_trial, trials=trials)(
        tree_stack(states),
        tile_genome(scout.default_params(), 4),
        tile_genome(listener.default_params(), 4),
        torch.as_tensor(np.stack([meta["west_mask"] for _c, _s, meta in built])),
        torch.as_tensor(np.stack([meta["east_mask"] for _c, _s, meta in built])),
        torch.as_tensor([meta["food_side"] for _c, _s, meta in built], dtype=torch.int32),
        rng.split(rng.key(7), 4),
    )
    return [np.asarray(x) for x in out[:8]]


@pytest.mark.slow
def test_only_the_signal_beats_a_random_choice(chem_c: Chemistry) -> None:
    """The listener eats in every trial. The peeker looks into both doorways and still picks a side at random."""
    heard = _scripted_life(chem_c, ScriptedListener(), 40, 6)
    peeked = _scripted_life(chem_c, ScriptedPeeker(), 40, 6)
    assert heard[5].all() and (heard[6] > 1.0).all()
    assert signal_mutual_info_bits(heard[2], heard[7]) == pytest.approx(1.0, abs=0.05)
    # A choice blind to the food side is right in half of the 24 trials, with a standard deviation of 0.1.
    assert 0.2 < peeked[5].mean() < 0.8
    np.testing.assert_array_equal(peeked[5], peeked[6] > 1.0)


class _RestlessScout:
    """Signals, moves, and uses its hands at random with the given strength of every action."""

    def __init__(self, strength):
        self.strength = torch.as_tensor(strength, dtype=torch.float32)

    def initialize_carry(self, key, obs=None):
        return key

    def apply(self, params, carry, obs):
        key, draw = rng.split(carry)
        return BrainAction(logits=self.strength * rng.uniform(draw, (14,), minval=-1.0)), key


def test_the_scout_changes_nothing_but_its_signal(chem_c: Chemistry) -> None:
    """Noise, or a scout that takes out the glass and walks into view, would tell the food side without a signal."""
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=1, side=0, food_side=0)
    listener = _CounterListener()
    state = init_world(wcfg, chem_c, listener, rng.key(0), spawn_pos=spawn, cells=cells)
    signal_only = np.isin(np.arange(14), (6, 13)).astype(np.float32)
    ends = []
    for strength in (np.ones(14), signal_only):
        ctx = trial_context(chem_c, _RestlessScout(strength), listener, wcfg, steps_per_trial=40, trials=1)
        init, scan_body, total = prepare_trial_scan(
            state,
            torch.zeros(1),
            torch.zeros(1),
            torch.as_tensor(meta["west_mask"]),
            torch.as_tensor(meta["east_mask"]),
            torch.tensor(0, dtype=torch.int32),
            rng.key(1),
            ctx,
        )
        carry = init
        for offset in range(total - 1):
            carry, _ = scan_body(carry, offset)
        ends.append(carry)
    for left, right in zip(tree_leaves(ends[0].world), tree_leaves(ends[1].world), strict=True):
        assert torch.equal(left, right)
    assert np.abs(np.asarray(ends[0].signal_sum)).max() > 0.0


def test_a_wrong_first_entry_ends_the_trial(chem_c: Chemistry) -> None:
    """One step from inside each chamber: the empty one ends the trial unpaid, the food one keeps it open."""
    brain = _CounterListener()
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=1, side=0, food_side=0)
    state = init_world(wcfg, chem_c, brain, rng.key(0), spawn_pos=spawn, cells=cells)
    west, east = torch.as_tensor(meta["west_mask"]), torch.as_tensor(meta["east_mask"])
    ctx = trial_context(chem_c, brain, brain, wcfg, steps_per_trial=5, trials=2)
    init, scan_body, _total = prepare_trial_scan(
        state, torch.zeros(1), torch.zeros(1), west, east, torch.tensor(0, dtype=torch.int32), rng.key(1), ctx
    )
    material = np.asarray(cells.material)
    for mask, ended in ((east, True), (west, False)):
        x, z = next((x, z) for x, z in np.argwhere(np.asarray(mask)) if material[x, 1, z] == _mid(chem_c, "air"))
        bodies = init.world.bodies
        inside = init.world.replace(bodies=bodies.replace(pos=updated(bodies.pos, 1, torch.as_tensor([x, 1, z]))))
        after, finished = scan_body(init._replace(world=inside), 0)
        assert not bool(finished)
        trial, correct = int(after.index), bool(after.correct)
        assert (trial, correct) == ((1, False) if ended else (0, True))
        np.testing.assert_array_equal(np.asarray(after.world.bodies.pos[1] == torch.as_tensor(spawn[1])).all(), ended)
        assert not np.asarray(after.trial_correct).any()
