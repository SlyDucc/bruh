"""Communication-stage rollout, seed-set, and scripted-agent tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comm_helpers import GRID_MIN, _fresh_genome, _fruit_rgb, _make_chem, _make_chem_c, _mid

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.scripted_comm import ScriptedListener, ScriptedScout
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.comm import (
    EVAL_SEED_BASE,
    TRAIN_SEED_MOD,
    VAL_SEED_BASE,
    build_comm_cells,
    make_comm_rollout,
    signal_mutual_info_bits,
)
from evolutionary_neural_networks.scenarios.genome_io import tile_genome


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def test_signal_mutual_info_bits_bounds() -> None:
    """Perfect code gives one bit; constant or crossed codes give zero."""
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
    for sig in (perfect, constant, crossed, silent):
        mi = signal_mutual_info_bits(sig, foods)
        assert 0.0 <= mi <= 1.0


def test_comm_seed_sets_disjoint() -> None:
    """Train, validation, and held-out seed sets never overlap (mail 218.3)."""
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


_SETUPS: dict = {}


def _comm_setup(chem_c, worlds: int):
    """Build stacked comm states, genomes, masks, and keys for rollouts.

    States are built per world through `init_world` with the listener
    `GrowingBrain` (its agent-1 carry seeds the rollout listener) and
    meta facing, then stacked with a leading worlds axis. Scout
    genomes are the tiled scripted defaults (possibly empty). The
    build is deterministic per world count, so setups are cached and
    shared between tests (rollouts never mutate their inputs).
    """
    cache_key = (id(chem_c), worlds)
    if cache_key in _SETUPS:
        return _SETUPS[cache_key]
    brain_listener = GrowingBrain(
        matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    )
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    states_list, west_list, east_list, food_list, init_keys = [], [], [], [], []
    for w in range(worlds):
        cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=9200 + w, side=w % 4, food_side=w % 2)
        key_w = jax.random.PRNGKey(9300 + w)
        state = init_world(wcfg, chem_c, brain_listener, key_w, spawn_pos=spawn, cells=cells)
        state = state.replace(bodies=state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32)))
        states_list.append(state)
        west_list.append(np.asarray(meta["west_mask"]))
        east_list.append(np.asarray(meta["east_mask"]))
        food_list.append(int(meta["food_side"]))
        init_keys.append(key_w)
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    _brain_d, genome = _fresh_genome(brain_listener.config, seed=3)
    listener_genomes = tile_genome(genome, worlds)
    scout = ScriptedScout()
    scout_genomes = tile_genome(scout.default_params(), worlds)
    rng_keys = jax.random.split(jax.random.PRNGKey(12345), worlds)
    setup = {
        "brain_listener": brain_listener,
        "wcfg": wcfg,
        "states": states,
        "scout_genomes": scout_genomes,
        "listener_genomes": listener_genomes,
        "west": jnp.asarray(np.stack(west_list)),
        "east": jnp.asarray(np.stack(east_list)),
        "food0": jnp.asarray(food_list, dtype=jnp.int32),
        "rng_keys": rng_keys,
        "init_keys": init_keys,
        "worlds": worlds,
    }
    _SETUPS[cache_key] = setup
    return setup


_ROLLOUTS: dict = {}


def _run_comm(chem_c, setup, steps_per_trial: int, trials: int):
    """Run one pinned multi-trial comm rollout and return its 9-tuple.

    The jitted rollout is cached per (rng keys, steps, trials) so a
    rerun in the same test does not recompile it.
    """
    cache_key = (np.asarray(setup["rng_keys"]).tobytes(), steps_per_trial, trials)
    if cache_key not in _ROLLOUTS:
        _ROLLOUTS[cache_key] = make_comm_rollout(
            chem_c,
            ScriptedScout(),
            setup["brain_listener"],
            setup["wcfg"],
            steps_per_trial=steps_per_trial,
            trials=trials,
            rng_keys=setup["rng_keys"],
        )
    rollout = _ROLLOUTS[cache_key]
    return rollout(
        setup["states"],
        setup["scout_genomes"],
        setup["listener_genomes"],
        setup["west"],
        setup["east"],
        setup["food0"],
    )


def test_comm_rollout_food_side_sequence_seeded_and_varies(chem_c: Chemistry) -> None:
    """Food sides redraw per trial from `rng_keys` and differ per trial.

    Trial 0 keeps the passed sides; later trials must equal the
    pinned bernoulli fold-in formula recomputed here, vary across
    trials and worlds, and reproduce bit-identically on a rerun.
    """
    setup = _comm_setup(chem_c, worlds=1)
    out = _run_comm(chem_c, setup, steps_per_trial=3, trials=6)
    assert len(out) == 9
    group_food, alive, scout_sig, correct, chose_any, t_correct, t_food, food_seq, _carry = out
    worlds = setup["worlds"]
    assert np.asarray(group_food).shape == (worlds,)
    assert np.asarray(alive).shape == (worlds, 2)
    assert np.asarray(scout_sig).shape == (worlds, 2)
    assert np.asarray(correct).shape == (worlds,) and np.asarray(correct).dtype == np.bool_
    assert np.asarray(chose_any).shape == (worlds,) and np.asarray(chose_any).dtype == np.bool_
    assert np.asarray(t_correct).shape == (worlds, 6) and np.asarray(t_correct).dtype == np.bool_
    assert np.asarray(t_food).shape == (worlds, 6) and np.asarray(t_food).dtype == np.float32
    assert np.asarray(food_seq).shape == (worlds, 6) and np.asarray(food_seq).dtype == np.int32
    np.testing.assert_array_equal(np.asarray(food_seq[:, 0]), np.asarray(setup["food0"]))
    assert set(np.asarray(food_seq).flatten().tolist()) <= {0, 1}
    assert set(np.asarray(food_seq).flatten().tolist()) == {0, 1}
    assert not bool(np.all(np.asarray(food_seq) == np.asarray(setup["food0"])[:, None]))
    keys = np.asarray(setup["rng_keys"])
    want = np.zeros((worlds, 6), dtype=np.int32)
    want[:, 0] = np.asarray(setup["food0"])
    for w in range(worlds):
        for t in range(1, 6):
            drawn = jax.random.bernoulli(jax.random.fold_in(jnp.asarray(keys[w]), 1000 + t), 0.5)
            want[w, t] = int(bool(drawn))
    np.testing.assert_array_equal(np.asarray(food_seq), want)
    np.testing.assert_allclose(np.asarray(group_food), np.asarray(t_food).sum(axis=1), atol=1e-3)
    assert bool(np.all(np.asarray(t_food) >= 0.0))
    assert bool(np.all(np.isfinite(np.asarray(scout_sig))))
    assert bool(np.all(np.asarray(alive) >= 0.0) and np.all(np.asarray(alive) <= 3 * 6))
    assert bool(np.all(~np.asarray(correct) | np.asarray(chose_any)))
    out2 = _run_comm(chem_c, setup, steps_per_trial=3, trials=6)
    np.testing.assert_array_equal(np.asarray(out2[7]), np.asarray(food_seq))
    np.testing.assert_array_equal(np.asarray(out2[6]), np.asarray(t_food))
    np.testing.assert_array_equal(np.asarray(out2[0]), np.asarray(group_food))


def _fresh_carry_rng(setup, brain, w):
    """Return the fresh init carry `rng` leaf for world `w` in `setup`."""
    carry_key = jax.random.split(setup["init_keys"][w], 2)[0]
    fresh = brain.initialize_carry(jax.random.split(carry_key, 2)[1], None)
    return np.asarray(fresh["rng"])


def test_comm_rollout_listener_carry_evolves_in_one_trial(chem_c: Chemistry) -> None:
    """After one trial the listener carry differs from its fresh init carry."""
    setup = _comm_setup(chem_c, worlds=2)
    brain = setup["brain_listener"]
    final1 = _run_comm(chem_c, setup, steps_per_trial=3, trials=1)[8]
    assert "rng" in final1 and np.asarray(final1["rng"]).shape == (2, 2)
    for w in range(setup["worlds"]):
        assert not np.array_equal(np.asarray(final1["rng"][w]), _fresh_carry_rng(setup, brain, w))


def test_comm_rollout_listener_carry_persists_across_trials(chem_c: Chemistry) -> None:
    """Listener carry evolves across trials instead of resetting.

    Observable pins: the final carry differs from the fresh init
    carry seeded into the states, its `rng` leaf after three trials
    differs from after one trial (9 applies vs 3 from the same
    init; a per-trial reset would leave both at 3 applies), and a
    rerun reproduces the final carry leaf for leaf.
    """
    setup = _comm_setup(chem_c, worlds=2)
    brain = setup["brain_listener"]
    out1 = _run_comm(chem_c, setup, steps_per_trial=3, trials=1)
    out3 = _run_comm(chem_c, setup, steps_per_trial=3, trials=3)
    final1, final3 = out1[8], out3[8]
    assert "rng" in final3 and np.asarray(final3["rng"]).shape == (2, 2)
    for w in range(setup["worlds"]):
        assert not np.array_equal(np.asarray(final3["rng"][w]), _fresh_carry_rng(setup, brain, w))
        assert not np.array_equal(np.asarray(final3["rng"][w]), np.asarray(final1["rng"][w]))
    out3b = _run_comm(chem_c, setup, steps_per_trial=3, trials=3)
    for leaf_a, leaf_b in zip(jax.tree.leaves(final3), jax.tree.leaves(out3b[8]), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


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
        spatial=jnp.asarray(spatial),
        scalar=jnp.zeros((20,), dtype=jnp.float32),
        aim_features=jnp.zeros((10,), dtype=jnp.float32),
        reward_delta=jnp.zeros((), dtype=jnp.float32),
        born=jnp.zeros((), dtype=jnp.bool_),
    )


def test_scripted_scout_flip_negates_signal(chem: Chemistry) -> None:
    """Left fruit emits (+0.9, -0.9); flip negates both channels (mail 218.2).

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
        carry = scout.initialize_carry(jax.random.PRNGKey(0), None)
        action, _next = scout.apply(scout.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[6]) == pytest.approx(want[0], abs=1e-6)
        assert float(logits[13]) == pytest.approx(want[1], abs=1e-6)
        np.testing.assert_allclose(logits[0:6], 0.0, atol=1e-6)


def test_scripted_listener_reacts_to_heard_sign() -> None:
    """Opposite heard signs steer differently and both move forward."""
    listener = ScriptedListener()
    outs = []
    for heard in (0.5, -0.5):
        scalar = np.zeros((20,), dtype=np.float32)
        scalar[16] = heard
        obs = BrainObs(
            spatial=jnp.zeros((54, 10), dtype=jnp.float32),
            scalar=jnp.asarray(scalar),
            aim_features=jnp.zeros((10,), dtype=jnp.float32),
            reward_delta=jnp.zeros((), dtype=jnp.float32),
            born=jnp.zeros((), dtype=jnp.bool_),
        )
        carry = listener.initialize_carry(jax.random.PRNGKey(0), None)
        action, _next = listener.apply(listener.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[1]) > 0.3
        outs.append(logits)
    assert not np.array_equal(outs[0], outs[1])
