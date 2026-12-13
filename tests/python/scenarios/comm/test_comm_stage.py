"""Contract tests for communication stage C1 (brief 216, mail 218 amendments).

These tests are written first and must fail until slices B, C, and D
land. They import the future APIs below and pin their exact shapes,
values, and behaviour. The whole pre-existing suite passing unedited
is the broader legacy guard for `signal_channels == 0` (mail 218.4);
the legacy test here also checks hand-computed values from raw cells.

Pinned API (brief section 1 as amended by mail 218):

- `BodyConfig(signal_channels=0, allow_signal=True, allow_hear=True,`
  `hearing_radius=12.0)` in `matter/agents/bodies.py`; `Bodies.signal` has
  shape `(A, max(1, K))` float32 and is zero-initialised by
  `matter.world.init_world`. Vocal deadband is `abs(v) > 0.2` per
  channel; sub-threshold channels store 0 and charge nothing.
- `n_actions_for(cfg)` in `matter/agents/actions.py` returns
  `13 + max(0, K - 1)`; `scalar_inputs_for(cfg)` in `matter/agents/senses.py`
  returns `16` when `K == 0`, else `16 + K + 2`. Ear scalars are
  `[heard_sig(K), heard_dir_fwd, heard_dir_right]` from other living
  bodies with attenuation `1 / (1 + d / R)` cut off beyond `2 * R`,
  multiplied by `allow_hear` (signal still stored when deaf).
- `upgrade_genome_io(genome, old_cfg, new_cfg, key)` in
  `brains/genome_io.py`, where both cfgs are `matter_brain_config`
  dicts. It raises `ValueError` on shrink or `h_max` change.
- `ScriptedScout(flip=False)` and `ScriptedListener()` in
  `matter/scripted/comm.py` (layer 7), duck-typed like `scripted/agents.py`
  agents with `default_params()`. `flip=True` negates the scout's
  emitted vocal logits (mail 218.2 code-flip probe knob).
- `comm_chem(chem)`, `build_comm_cells(grid, chem, seed, side=None,`
  `food_side=None)`, `make_comm_rollout(...)`, and
  `signal_mutual_info_bits(scout_sig_mean, food_sides)` in
  `scenarios/tasks/comm.py`, plus constants `EVAL_SEED_BASE = 50000`,
  `VAL_SEED_BASE = 51000`, and `TRAIN_SEED_MOD = 10000` (mail 218.3).
- `make_comm_rollout(chem, brain_scout, brain_listener, cfg,`
  `steps_per_trial=60, trials=6, rng_keys=...)` returns a jitted
  `run(states, scout_genomes, listener_genomes, west_masks,`
  `east_masks, food_sides)` (mail 218.1 multi-trial life). Genomes
  carry a leading worlds axis per role. Trial 0 uses the passed
  `food_sides`; trial `t >= 1` redraws per world as
  `comm.food_side_draw(rng_keys[w], t)`. After each trial
  the listener resets to walkway spawn, chamber food refills for the
  new side, and the listener brain carry is NOT reset (it starts
  from `states.brain_carry` agent 1). The run returns the 9-tuple
  `(group_food, alive_steps, scout_sig_mean, chose_correct,`
  `chose_any, trial_correct, trial_food, food_side_seq,`
  `final_listener_carry)` where `trial_correct`, `trial_food`, and
  `food_side_seq` have shape `(W, trials)`, `group_food` sums
  `trial_food` over trials, and `chose_correct` and `chose_any`
  are the final-trial flags.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from comm_helpers import (
    NEAR_AHEAD,
    _apply_jit,
    _fresh_genome,
    _init_world_jit,
    _logits,
    _make_chem,
    _make_chem_c,
    _matter_obs,
    _mid,
    _sense_jit,
    _StubBrain,
)

from evolutionary_neural_networks.brains.genome_io import upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.agents.actions import N_ACTIONS, n_actions_for
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.agents.senses import SCALAR_INPUTS, scalar_inputs_for
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def _small_world(chem, cfg_body, placements, spawns, facing, size=8):
    """Build a `size` cube world through `init_world` with chosen bodies.

    Mail 386 item 6: the temperature gather is numpy (one host lookup,
    no eager kernel per shape) and `init_world` runs under the cached
    `comm_helpers._init_world_jit`, so repeated pair worlds in a test
    share one setup compile instead of an eager op storm.
    """
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in (placements or {}).items():
        material[coord] = _mid(chem, name)
    temp = np.asarray(chem.start_temp)[material].astype(ml_dtypes.bfloat16)
    cells = cells.replace(material=jnp.asarray(material, jnp.uint8), temp=jnp.asarray(temp))
    wcfg = WorldConfig(grid=Config(size, size, size), body=cfg_body, max_agents=len(spawns), physics_ticks=1)
    brain = _StubBrain()
    state = _init_world_jit(chem, wcfg, brain)(cells, jnp.asarray(spawns, dtype=jnp.int32), jax.random.PRNGKey(0))
    bodies = state.bodies.replace(facing=jnp.asarray(facing, dtype=jnp.int32))
    return wcfg, cells, bodies


def _pair_world(chem, cfg_body, size=8):
    """Return speaker/listener cells and bodies on rock floors.

    Agent 0 (speaker) stands at `(size-2, 2, size-2)` facing `-x`;
    agent 1 (listener) stands at `(size-3, 2, size-3)` facing `+x`,
    so the speaker is diagonally forward-right of the listener.
    Default size 8 puts them at distance `sqrt(8)`; size 6 at
    distance `sqrt(2)` on a 216-cell grid instead of 512.
    """
    speaker = (size - 2, 2, size - 2)
    listener = (size - 3, 2, size - 3)
    placements = {(speaker[0], 1, speaker[2]): "rock", (listener[0], 1, listener[2]): "rock"}
    spawns = [speaker, listener]
    return _small_world(chem, cfg_body, placements, spawns, facing=[2, 0], size=size)[1:]


def test_legacy_signal_channels_zero_is_unchanged(chem: Chemistry) -> None:
    """Legacy mode keeps 16/13, hand-computed scalars, sound, and costs.

    Expected scalars, the fruit-ahead RGB, sound cells, and step
    costs are computed here from raw cells and config constants, not
    by calling the new code paths twice. Existing tests passing
    unedited remain the broader bit-identical guard (mail 218.4).
    """
    cfg = BodyConfig()
    assert cfg.signal_channels == 0
    assert cfg.allow_signal is True and cfg.allow_hear is True
    assert cfg.hearing_radius == pytest.approx(12.0)
    assert scalar_inputs_for(cfg) == 16 == SCALAR_INPUTS
    assert n_actions_for(cfg) == 13 == N_ACTIONS
    assert scalar_inputs_for(BodyConfig(signal_channels=1)) == 19
    assert scalar_inputs_for(BodyConfig(signal_channels=2)) == 20
    assert n_actions_for(BodyConfig(signal_channels=1)) == 13
    assert n_actions_for(BodyConfig(signal_channels=2)) == 14
    placements = {(2, 1, 2): "rock", (5, 1, 5): "rock", (3, 2, 2): "fruit"}
    _wcfg, cells, bodies = _small_world(chem, cfg, placements, [(2, 2, 2), (5, 2, 5)], facing=[0, 1])
    assert bodies.signal.shape == (2, 1) and bodies.signal.dtype == jnp.float32
    assert bool(jnp.all(bodies.signal == 0.0))
    spatial, scalar, aim = _sense_jit(chem, cfg)(cells, bodies)
    assert spatial.shape == (2, 54, 10) and scalar.shape == (2, 16) and aim.shape == (2, 10)
    for row, facing in enumerate((0, 1)):
        want = np.zeros(16, dtype=np.float32)
        want[0] = 100.0 / cfg.max_energy
        want[1] = 100.0 / cfg.max_health
        want[3] = 1.0
        want[4 + facing] = 1.0
        want[15] = 1.0
        np.testing.assert_allclose(np.asarray(scalar[row]), want, atol=1e-6)
    fruit = _mid(chem, "fruit")
    fruit_rgb = np.asarray(chem.color[fruit], dtype=np.float32) / 255.0
    np.testing.assert_allclose(np.asarray(spatial[0, NEAR_AHEAD, 0:3]), fruit_rgb, atol=1e-6)
    logits = _logits([{6: 1.0}, {6: 0.1}], width=13)
    cells2, bodies2, expected = _apply_jit(chem, cfg)(cells, bodies, logits, jax.random.PRNGKey(1))
    assert float(cells2.sound[1, 1, 1]) == pytest.approx(cfg.signal_amp, abs=0.01)
    assert float(cells2.sound[2, 1, 2]) == 0.0
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)
    assert bool(jnp.all(bodies2.signal == 0.0))
    np.testing.assert_allclose(np.asarray(bodies2.energy), 100.0 - np.asarray(expected), atol=1e-4)
    muted = BodyConfig(allow_signal=False)
    cells3, bodies3, expected3 = _apply_jit(chem, muted)(cells, bodies, logits, jax.random.PRNGKey(1))
    assert float(cells3.sound[1, 1, 1]) == 0.0
    assert float(expected3[0]) == pytest.approx(cfg.life_cost)
    assert float(bodies3.signal[0, 0]) == 0.0


def test_vocal_channel_attenuation_direction_and_self_exclusion(chem: Chemistry) -> None:
    """A two-channel vocal is heard attenuated, directional, never by self.

    Footsteps write `cells.sound` but must not leak into the ear
    scalars, which read only other bodies' stored `signal`.
    Mail 369 row: 1.2 s / 50 compiles on the 8-cube; this serving
    uses the 6-cube pair world (216 vs 512 cells, speaker-listener
    distance `sqrt(2)`), keeping every assert below.
    """
    cfg = BodyConfig(signal_channels=2)
    cells, bodies = _pair_world(chem, cfg, size=6)
    assert bodies.signal.shape == (2, 2) and bool(jnp.all(bodies.signal == 0.0))
    move_only = _logits([{1: 0.9}, {}], width=14)
    cells1, bodies1, _exp1 = _apply_jit(chem, cfg)(cells, bodies, move_only, jax.random.PRNGKey(2))
    assert float(cells1.sound.max()) > 0.2
    assert bool(jnp.all(bodies1.signal == 0.0))
    _sp, scalar1, _aim1 = _sense_jit(chem, cfg)(cells1, bodies1)
    assert scalar1.shape == (2, 20)
    np.testing.assert_allclose(np.asarray(scalar1[:, 16:20]), 0.0, atol=1e-6)
    vocal = _logits([{6: 0.9, 13: -0.5}, {}], width=14)
    cells2, bodies2, expected2 = _apply_jit(chem, cfg)(cells, bodies, vocal, jax.random.PRNGKey(2))
    np.testing.assert_allclose(np.asarray(bodies2.signal[0]), [0.9, -0.5], atol=1e-6)
    np.testing.assert_allclose(np.asarray(bodies2.signal[1]), [0.0, 0.0], atol=1e-6)
    assert float(expected2[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost * 1.4)
    assert float(cells2.sound[2, 1, 2]) == 0.0
    _sp2, scalar2, _aim2 = _sense_jit(chem, cfg)(cells2, bodies2)
    att = 1.0 / (1.0 + float(np.sqrt(2.0)) / cfg.hearing_radius)
    want_heard = np.tanh(att * np.asarray([0.9, -0.5], dtype=np.float32))
    np.testing.assert_allclose(np.asarray(scalar2[1, 16:18]), want_heard, atol=2e-3)
    fwd_heard = float(scalar2[1, 18])
    right_heard = float(scalar2[1, 19])
    assert fwd_heard > 0.5 and right_heard > 0.5
    assert abs(fwd_heard - right_heard) < 1e-3
    np.testing.assert_allclose(np.asarray(scalar2[0, 16:20]), 0.0, atol=1e-6)


def test_mute_and_deaf_zero_all_signal_transfer(chem: Chemistry) -> None:
    """Mute stores and charges nothing; deaf stores but hears nothing.

    Also pins the 0.2 deadband per channel: fully sub-threshold
    vocals store zero and pay only the life cost, and a mixed vocal
    stores and charges only its above-threshold channel. Runs
    through the cached jitted passes on the 6-cube pair world (mail
    386 round-3 row: 3.9 s / 7 compiles on the 8-cube at 512 cells;
    the 216-cell cube keeps the same relative speaker/listener
    geometry and every assert below, as in the vocal test).
    """
    loud = _logits([{6: 0.9, 13: -0.5}, {}], width=14)
    mute_cfg = BodyConfig(signal_channels=2, allow_signal=False)
    cells, bodies = _pair_world(chem, mute_cfg, size=6)
    cells_m, bodies_m, expected_m = _apply_jit(chem, mute_cfg)(cells, bodies, loud, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_m.signal), 0.0, atol=1e-6)
    assert float(expected_m[0]) == pytest.approx(mute_cfg.life_cost)
    assert float(cells_m.sound.max()) == 0.0
    _sp_m, scalar_m, _aim_m = _sense_jit(chem, mute_cfg)(cells_m, bodies_m)
    np.testing.assert_allclose(np.asarray(scalar_m[:, 16:20]), 0.0, atol=1e-6)
    deaf_cfg = BodyConfig(signal_channels=2, allow_hear=False)
    cells_d, bodies_d = _pair_world(chem, deaf_cfg, size=6)
    _cells_d2, bodies_d2, expected_d = _apply_jit(chem, deaf_cfg)(cells_d, bodies_d, loud, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_d2.signal[0]), [0.9, -0.5], atol=1e-6)
    assert float(expected_d[0]) == pytest.approx(deaf_cfg.life_cost + deaf_cfg.signal_cost * 1.4)
    _sp_d, scalar_d, _aim_d = _sense_jit(chem, deaf_cfg)(cells_d, bodies_d2)
    np.testing.assert_allclose(np.asarray(scalar_d[:, 16:20]), 0.0, atol=1e-6)
    cfg = BodyConfig(signal_channels=2)
    cells_b, bodies_b = _pair_world(chem, cfg, size=6)
    quiet = _logits([{6: 0.19, 13: -0.19}, {}], width=14)
    _cells_b2, bodies_b2, expected_b = _apply_jit(chem, cfg)(cells_b, bodies_b, quiet, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_b2.signal[0]), [0.0, 0.0], atol=1e-6)
    assert float(expected_b[0]) == pytest.approx(cfg.life_cost)
    _sp_b, scalar_b, _aim_b = _sense_jit(chem, cfg)(cells_b, bodies_b2)
    np.testing.assert_allclose(np.asarray(scalar_b[1, 16:20]), 0.0, atol=1e-6)
    mixed = _logits([{6: 0.9, 13: 0.1}, {}], width=14)
    _cells_b3, bodies_b3, expected_b3 = _apply_jit(chem, cfg)(cells_b, bodies_b, mixed, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_b3.signal[0]), [0.9, 0.0], atol=1e-6)
    assert float(expected_b3[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost * 0.9)


def test_upgrade_genome_io_structure_and_errors(chem: Chemistry) -> None:
    """Fast sibling of the slow output-preservation test: structure, errors, one apply.

    Mail 369 row: 1.5 s / 69 compiles, most of them eager brain
    applies in the slow sibling. This serving pins the upgraded
    `node_mask` shape and values plus the shrink and `h_max`
    errors, and one apply comparison on the cached `_fresh_genome`
    build (hidden max shrunk 8 to 4 for both servings; seeds
    unchanged): with the four new scalar inputs zeroed the first
    13 logits match the old genome, and driving the new inputs
    leaves every output unchanged (mail 372 item 7). Mail 386
    round-3 row: 2.7 s / 140 compiles, an eager setup storm from
    the three unjitted `GrowingBrain.apply` calls below; one jitted
    comparison (old apply, new apply, driven apply in a single
    graph) replaces them with one compile, same seeds and asserts.
    """
    del chem
    old_cfg = matter_brain_config(scalar_inputs=16, n_outputs=13, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    old_brain, genome = _fresh_genome(old_cfg, seed=0)
    new_brain = GrowingBrain(new_cfg)
    upgraded = upgrade_genome_io(genome, old_cfg, new_cfg, jax.random.PRNGKey(7))
    h_max = int(old_cfg["GROW_HIDDEN_MAX"])
    assert np.asarray(upgraded["node_mask"]).shape == (h_max + 14,)
    assert bool(jnp.all(np.asarray(upgraded["node_mask"])[h_max:] > 0.5))
    obs_old = _matter_obs(16, seed=21)
    obs_new = _matter_obs(20, seed=22).replace(scalar=jnp.concatenate([obs_old.scalar, jnp.zeros((4,))]))
    obs_new = obs_new.replace(spatial=obs_old.spatial)
    carry_key = jax.random.PRNGKey(11)
    carry_old = old_brain.initialize_carry(carry_key, None)
    carry_new = new_brain.initialize_carry(carry_key, None)

    @jax.jit
    def compare(g_old, c_old, o_old, g_new, c_new, o_new):
        act_old, _co = old_brain.apply(g_old, c_old, o_old)
        act_new, _cn = new_brain.apply(g_new, c_new, o_new)
        driven = o_new.replace(scalar=o_new.scalar.at[16:20].set(jnp.asarray([1.0, -1.0, 0.5, -0.5])))
        act_driven, _cd = new_brain.apply(g_new, c_new, driven)
        return act_old.logits, act_new.logits, act_driven.logits

    logits_old, logits_new, logits_driven = compare(genome, carry_old, obs_old, upgraded, carry_new, obs_new)
    np.testing.assert_allclose(np.asarray(logits_new[:13]), np.asarray(logits_old), atol=1e-5)
    np.testing.assert_allclose(np.asarray(logits_driven), np.asarray(logits_new), atol=1e-5)
    with pytest.raises(ValueError):
        upgrade_genome_io(upgraded, new_cfg, old_cfg, jax.random.PRNGKey(7))
    bad_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=16, GROW_INIT_CONNS=6)
    with pytest.raises(ValueError):
        upgrade_genome_io(genome, old_cfg, bad_cfg, jax.random.PRNGKey(7))


@pytest.mark.slow
def test_upgrade_genome_io_preserves_existing_outputs(chem: Chemistry) -> None:
    """Slow tier: upgrading 16/13 to 20/14 keeps first-step logits on old outputs.

    With the four new scalar inputs zeroed the first 13 logits match
    the old genome, driving the new inputs must not change any
    output (zero hand-wiring), and shrink or `h_max` change raises.
    Fast sibling: `test_upgrade_genome_io_structure_and_errors`
    (structure, errors, and the same apply comparison).
    """
    del chem
    old_cfg = matter_brain_config(scalar_inputs=16, n_outputs=13, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=6)
    old_brain, genome = _fresh_genome(old_cfg, seed=0)
    new_brain = GrowingBrain(new_cfg)
    upgraded = upgrade_genome_io(genome, old_cfg, new_cfg, jax.random.PRNGKey(7))
    h_max = int(old_cfg["GROW_HIDDEN_MAX"])
    assert np.asarray(upgraded["node_mask"]).shape == (h_max + 14,)
    assert bool(jnp.all(np.asarray(upgraded["node_mask"])[h_max:] > 0.5))
    obs_old = _matter_obs(16, seed=21)
    act_old, _carry_old = old_brain.apply(genome, old_brain.initialize_carry(jax.random.PRNGKey(11), None), obs_old)
    obs_new = _matter_obs(20, seed=22).replace(scalar=jnp.concatenate([obs_old.scalar, jnp.zeros((4,))]))
    obs_new = obs_new.replace(spatial=obs_old.spatial)
    act_new, _carry_new = new_brain.apply(upgraded, new_brain.initialize_carry(jax.random.PRNGKey(11), None), obs_new)
    assert act_new.logits.shape == (14,)
    np.testing.assert_allclose(np.asarray(act_new.logits[:13]), np.asarray(act_old.logits), atol=1e-5)
    driven = obs_new.replace(scalar=obs_new.scalar.at[16:20].set(jnp.asarray([1.0, -1.0, 0.5, -0.5])))
    act_driven, _carry_d = new_brain.apply(upgraded, new_brain.initialize_carry(jax.random.PRNGKey(11), None), driven)
    np.testing.assert_allclose(np.asarray(act_driven.logits), np.asarray(act_new.logits), atol=1e-5)
    with pytest.raises(ValueError):
        upgrade_genome_io(upgraded, new_cfg, old_cfg, jax.random.PRNGKey(7))
    bad_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=16, GROW_INIT_CONNS=6)
    with pytest.raises(ValueError):
        upgrade_genome_io(genome, old_cfg, bad_cfg, jax.random.PRNGKey(7))
