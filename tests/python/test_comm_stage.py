"""Contract tests for communication stage C1 (brief 216, mail 218 amendments).

These tests are written first and must fail until slices B, C, and D
land. They import the future APIs below and pin their exact shapes,
values, and behaviour. The whole pre-existing suite passing unedited
is the broader legacy guard for `signal_channels == 0` (mail 218.4);
the legacy test here also checks hand-computed values from raw cells.

Pinned API (brief section 1 as amended by mail 218):

- `BodyConfig(signal_channels=0, allow_signal=True, allow_hear=True,`
  `hearing_radius=12.0)` in `matter/bodies.py`; `Bodies.signal` has
  shape `(A, max(1, K))` float32 and is zero-initialised by
  `matter.world.init_world`. Vocal deadband is `abs(v) > 0.2` per
  channel; sub-threshold channels store 0 and charge nothing.
- `n_actions_for(cfg)` in `matter/actions.py` returns
  `13 + max(0, K - 1)`; `scalar_inputs_for(cfg)` in `matter/senses.py`
  returns `16` when `K == 0`, else `16 + K + 2`. Ear scalars are
  `[heard_sig(K), heard_dir_fwd, heard_dir_right]` from other living
  bodies with attenuation `1 / (1 + d / R)` cut off beyond `2 * R`,
  multiplied by `allow_hear` (signal still stored when deaf).
- `upgrade_genome_io(genome, old_cfg, new_cfg, key)` in
  `scenarios/genome_io.py`, where both cfgs are `matter_brain_config`
  dicts. It raises `ValueError` on shrink or `h_max` change.
- `ScriptedScout(flip=False)` and `ScriptedListener()` in
  `matter/scripted_comm.py` (layer 7), duck-typed like `scripted.py`
  agents with `default_params()`. `flip=True` negates the scout's
  emitted vocal logits (mail 218.2 code-flip probe knob).
- `comm_chem(chem)`, `build_comm_cells(grid, chem, seed, side=None,`
  `food_side=None)`, `make_comm_rollout(...)`, and
  `signal_mutual_info_bits(scout_sig_mean, food_sides)` in
  `scenarios/comm.py`, plus constants `EVAL_SEED_BASE = 50000`,
  `VAL_SEED_BASE = 51000`, and `TRAIN_SEED_MOD = 10000` (mail 218.3).
- `make_comm_rollout(chem, brain_scout, brain_listener, cfg,`
  `steps_per_trial=60, trials=6, rng_keys=...)` returns a jitted
  `run(states, scout_genomes, listener_genomes, west_masks,`
  `east_masks, food_sides)` (mail 218.1 multi-trial life). Genomes
  carry a leading worlds axis per role. Trial 0 uses the passed
  `food_sides`; trial `t >= 1` redraws per world as
  `bernoulli(fold_in(rng_keys[w], 1000 + t), 0.5)`. After each trial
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

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from evolutionary_neural_networks.matter.scripted_comm import ScriptedListener, ScriptedScout
from evolutionary_neural_networks.scenarios.comm import (
    EVAL_SEED_BASE,
    TRAIN_SEED_MOD,
    VAL_SEED_BASE,
    build_comm_cells,
    comm_chem,
    make_comm_rollout,
    signal_mutual_info_bits,
)

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs, matter_brain_config
from evolutionary_neural_networks.matter.actions import N_ACTIONS, apply_actions, n_actions_for
from evolutionary_neural_networks.matter.bodies import BodyConfig, is_passable
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.senses import SCALAR_INPUTS, scalar_inputs_for, sense_all
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.genome_io import tile_genome, upgrade_genome_io

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID_MIN = Config(14, 10, 14)
NEAR_AHEAD = 22
_FWD_XZ = ((1, 0), (0, 1), (-1, 0), (0, -1))


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    """Return the comm chemistry (no fruit rot, glass hardness 80)."""
    return comm_chem(chem)


class _StubBrain:
    """Carry-only brain for `init_world`; tests drive actions directly."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), carry


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _small_world(chem, cfg_body, placements, spawns, facing):
    """Build an 8 cube world through `init_world` with chosen bodies."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    for coord, name in (placements or {}).items():
        material[coord] = _mid(chem, name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    cells = cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)
    wcfg = WorldConfig(grid=Config(8, 8, 8), body=cfg_body, max_agents=len(spawns), physics_ticks=1)
    state = init_world(
        wcfg, chem, _StubBrain(), jax.random.PRNGKey(0), spawn_pos=np.asarray(spawns, dtype=np.int32), cells=cells
    )
    bodies = state.bodies.replace(facing=jnp.asarray(facing, dtype=jnp.int32))
    return wcfg, cells, bodies


def _logits(specs, width):
    """Build a `(A, width)` logit array from per-agent index maps."""
    arr = np.zeros((len(specs), width), dtype=np.float32)
    for i, spec in enumerate(specs):
        for index, value in spec.items():
            arr[i, index] = value
    return jnp.asarray(arr)


def _pair_world(chem, cfg_body):
    """Return speaker/listener cells and bodies on rock floors.

    Agent 0 (speaker) stands at `(6, 2, 6)` facing `-x`; agent 1
    (listener) stands at `(4, 2, 4)` facing `+x`, so the speaker is
    diagonally forward-right of the listener at distance `sqrt(8)`.
    """
    placements = {(6, 1, 6): "rock", (4, 1, 4): "rock"}
    spawns = [(6, 2, 6), (4, 2, 4)]
    return _small_world(chem, cfg_body, placements, spawns, facing=[2, 0])[1:]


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
    spatial, scalar, aim = sense_all(cells, bodies, chem, cfg)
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
    cells2, bodies2, expected = apply_actions(cells, bodies, logits, chem, cfg, jax.random.PRNGKey(1))
    assert float(cells2.sound[1, 1, 1]) == pytest.approx(cfg.signal_amp, abs=0.01)
    assert float(cells2.sound[2, 1, 2]) == 0.0
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)
    assert bool(jnp.all(bodies2.signal == 0.0))
    np.testing.assert_allclose(np.asarray(bodies2.energy), 100.0 - np.asarray(expected), atol=1e-4)
    muted = BodyConfig(allow_signal=False)
    cells3, bodies3, expected3 = apply_actions(cells, bodies, logits, chem, muted, jax.random.PRNGKey(1))
    assert float(cells3.sound[1, 1, 1]) == 0.0
    assert float(expected3[0]) == pytest.approx(cfg.life_cost)
    assert float(bodies3.signal[0, 0]) == 0.0


def test_vocal_channel_attenuation_direction_and_self_exclusion(chem: Chemistry) -> None:
    """A two-channel vocal is heard attenuated, directional, never by self.

    Footsteps write `cells.sound` but must not leak into the ear
    scalars, which read only other bodies' stored `signal`.
    """
    cfg = BodyConfig(signal_channels=2)
    cells, bodies = _pair_world(chem, cfg)
    assert bodies.signal.shape == (2, 2) and bool(jnp.all(bodies.signal == 0.0))
    move_only = _logits([{1: 0.9}, {}], width=14)
    cells1, bodies1, _exp1 = apply_actions(cells, bodies, move_only, chem, cfg, jax.random.PRNGKey(2))
    assert float(cells1.sound.max()) > 0.2
    assert bool(jnp.all(bodies1.signal == 0.0))
    _sp, scalar1, _aim1 = sense_all(cells1, bodies1, chem, cfg)
    assert scalar1.shape == (2, 20)
    np.testing.assert_allclose(np.asarray(scalar1[:, 16:20]), 0.0, atol=1e-6)
    vocal = _logits([{6: 0.9, 13: -0.5}, {}], width=14)
    cells2, bodies2, expected2 = apply_actions(cells, bodies, vocal, chem, cfg, jax.random.PRNGKey(2))
    np.testing.assert_allclose(np.asarray(bodies2.signal[0]), [0.9, -0.5], atol=1e-6)
    np.testing.assert_allclose(np.asarray(bodies2.signal[1]), [0.0, 0.0], atol=1e-6)
    assert float(expected2[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost * 1.4)
    assert float(cells2.sound[3, 1, 3]) == 0.0
    _sp2, scalar2, _aim2 = sense_all(cells2, bodies2, chem, cfg)
    att = 1.0 / (1.0 + float(np.sqrt(8.0)) / cfg.hearing_radius)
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
    stores and charges only its above-threshold channel.
    """
    loud = _logits([{6: 0.9, 13: -0.5}, {}], width=14)
    mute_cfg = BodyConfig(signal_channels=2, allow_signal=False)
    cells, bodies = _pair_world(chem, mute_cfg)
    cells_m, bodies_m, expected_m = apply_actions(cells, bodies, loud, chem, mute_cfg, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_m.signal), 0.0, atol=1e-6)
    assert float(expected_m[0]) == pytest.approx(mute_cfg.life_cost)
    assert float(cells_m.sound.max()) == 0.0
    _sp_m, scalar_m, _aim_m = sense_all(cells_m, bodies_m, chem, mute_cfg)
    np.testing.assert_allclose(np.asarray(scalar_m[:, 16:20]), 0.0, atol=1e-6)
    deaf_cfg = BodyConfig(signal_channels=2, allow_hear=False)
    cells_d, bodies_d = _pair_world(chem, deaf_cfg)
    _cells_d2, bodies_d2, expected_d = apply_actions(cells_d, bodies_d, loud, chem, deaf_cfg, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_d2.signal[0]), [0.9, -0.5], atol=1e-6)
    assert float(expected_d[0]) == pytest.approx(deaf_cfg.life_cost + deaf_cfg.signal_cost * 1.4)
    _sp_d, scalar_d, _aim_d = sense_all(cells_d, bodies_d2, chem, deaf_cfg)
    np.testing.assert_allclose(np.asarray(scalar_d[:, 16:20]), 0.0, atol=1e-6)
    cfg = BodyConfig(signal_channels=2)
    cells_b, bodies_b = _pair_world(chem, cfg)
    quiet = _logits([{6: 0.19, 13: -0.19}, {}], width=14)
    _cells_b2, bodies_b2, expected_b = apply_actions(cells_b, bodies_b, quiet, chem, cfg, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_b2.signal[0]), [0.0, 0.0], atol=1e-6)
    assert float(expected_b[0]) == pytest.approx(cfg.life_cost)
    _sp_b, scalar_b, _aim_b = sense_all(cells_b, bodies_b2, chem, cfg)
    np.testing.assert_allclose(np.asarray(scalar_b[1, 16:20]), 0.0, atol=1e-6)
    mixed = _logits([{6: 0.9, 13: 0.1}, {}], width=14)
    _cells_b3, bodies_b3, expected_b3 = apply_actions(cells_b, bodies_b, mixed, chem, cfg, jax.random.PRNGKey(3))
    np.testing.assert_allclose(np.asarray(bodies_b3.signal[0]), [0.9, 0.0], atol=1e-6)
    assert float(expected_b3[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost * 0.9)


def _matter_obs(scalar_len: int, seed: int) -> BrainObs:
    """Return a fixed non-zero matter observation for genome tests."""
    rng = np.random.default_rng(seed)
    return BrainObs(
        spatial=jnp.asarray(rng.normal(0.0, 0.5, (54, 10)), dtype=jnp.float32),
        scalar=jnp.asarray(np.linspace(-0.5, 0.5, scalar_len), dtype=np.float32),
        aim_features=jnp.zeros((10,), dtype=jnp.float32),
        reward_delta=jnp.zeros((), dtype=jnp.float32),
        born=jnp.zeros((), dtype=jnp.bool_),
    )


def _fresh_genome(brain_cfg: dict, seed: int):
    """Return one `GrowingBrain` genome built the way `test_genome_io` does."""
    brain = GrowingBrain(brain_cfg)
    obs = _matter_obs(int(brain_cfg["BRAIN_SCALAR_INPUTS"]), seed=21)
    genome = brain.init(jax.random.PRNGKey(seed), brain.initialize_carry(jax.random.PRNGKey(seed), None), obs)
    return brain, genome


def test_upgrade_genome_io_preserves_existing_outputs(chem: Chemistry) -> None:
    """Upgrading 16/13 to 20/14 keeps first-step logits on old outputs.

    With the four new scalar inputs zeroed the first 13 logits match
    the old genome, driving the new inputs must not change any
    output (zero hand-wiring), and shrink or `h_max` change raises.
    """
    del chem
    old_cfg = matter_brain_config(scalar_inputs=16, n_outputs=13, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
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


def _fruit_rgb(chem: Chemistry) -> np.ndarray:
    """Return the normalised fruit colour from the compiled catalog."""
    return np.asarray(chem.color[_mid(chem, "fruit")], dtype=np.float32) / 255.0


def _min_fruit_dist(spatial_agent, fruit_rgb: np.ndarray) -> float:
    """Return the least RGB distance to fruit over sensed cells."""
    rgb = np.asarray(spatial_agent)[..., 0:3].reshape(-1, 3)
    return float(np.linalg.norm(rgb - fruit_rgb[None, :], axis=1).min())


def _comm_bodies(chem_c, cells, spawn, meta):
    """Return comm bodies at spawn with meta facing through `init_world`."""
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    state = init_world(wcfg, chem_c, _StubBrain(), jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    bodies = state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32))
    return wcfg, bodies


def test_comm_world_information_asymmetry_all_rotations(chem: Chemistry, chem_c: Chemistry) -> None:
    """Scout sees fruit through glass; listener sees none and cannot climb.

    Visibility is pinned relative to a raw fruit-to-air control: the
    scout sense must move toward fruit colour while the listener
    sense stays bit-identical, which holds for pooled far cells too.
    Glass digging is pinned by hardness and a real dig attempt, and
    climb-back by repeated jump-plus-forward actions from a chamber
    floor cell next to the baffle wall (y must never regain 3).
    """
    fruit = _mid(chem_c, "fruit")
    glass = _mid(chem_c, "glass")
    assert int(chem_c.max_age[fruit]) == 0
    assert float(chem_c.hardness[glass]) == pytest.approx(80.0)
    assert float(chem_c.hardness[glass]) > BodyConfig().dig_strength
    assert float(chem.hardness[glass]) == pytest.approx(30.0)
    assert int(chem.max_age[fruit]) == 40
    fruit_rgb = _fruit_rgb(chem_c)
    cfg2 = BodyConfig(signal_channels=2)
    for side in range(4):
        for food_side in (0, 1):
            seed = 9100 + side * 10 + food_side
            cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=seed, side=side, food_side=food_side)
            again, again_spawn, again_meta = build_comm_cells(
                GRID_MIN, chem_c, seed=seed, side=side, food_side=food_side
            )
            material = np.asarray(cells.material)
            np.testing.assert_array_equal(material, np.asarray(again.material))
            np.testing.assert_array_equal(spawn, again_spawn)
            np.testing.assert_array_equal(meta["init_facing"], again_meta["init_facing"])
            np.testing.assert_array_equal(meta["west_mask"], again_meta["west_mask"])
            np.testing.assert_array_equal(meta["east_mask"], again_meta["east_mask"])
            assert meta["side"] == side and meta["food_side"] == food_side
            assert spawn.shape == (2, 3) and spawn.dtype == np.int32
            assert np.asarray(meta["init_facing"]).shape == (2,)
            west = np.asarray(meta["west_mask"])
            east = np.asarray(meta["east_mask"])
            assert west.shape == (GRID_MIN.size_x, GRID_MIN.size_z) and east.shape == west.shape
            assert not bool(np.any(west & east)) and int(west.sum()) > 0 and int(east.sum()) > 0
            food_mask = west if food_side == 0 else east
            other_mask = east if food_side == 0 else west
            fruit_cols = np.any(material == fruit, axis=1)
            # Columns vs columns: fruit stacks several cells per column, so
            # comparing columns in-mask against total fruit cells would fail
            # even with perfect placement (11 cols vs 35 cells at 16x10x16).
            assert int((fruit_cols & food_mask).sum()) == int(fruit_cols.sum()) >= 8
            assert int((fruit_cols & other_mask).sum()) == 0
            passable = np.asarray(is_passable(cells.material, chem_c))
            assert all(bool(passable[tuple(pos)]) for pos in spawn)
            _wcfg, bodies = _comm_bodies(chem_c, cells, spawn, meta)
            spatial, _scalar, _aim = sense_all(cells, bodies, chem_c, cfg2)
            control_mat = material.copy()
            control_mat[control_mat == fruit] = _mid(chem_c, "air")
            control_cells = cells.replace(material=jnp.asarray(control_mat, jnp.uint8))
            control_spatial, _cs, _ca = sense_all(control_cells, bodies, chem_c, cfg2)
            scout_gain = _min_fruit_dist(control_spatial[0], fruit_rgb) - _min_fruit_dist(spatial[0], fruit_rgb)
            assert scout_gain > 0.01
            assert not np.array_equal(np.asarray(spatial[0]), np.asarray(control_spatial[0]))
            np.testing.assert_array_equal(np.asarray(spatial[1]), np.asarray(control_spatial[1]))
            assert _min_fruit_dist(spatial[1], fruit_rgb) > 0.15
            _assert_glass_blocks_dig(chem_c, cells, spawn, meta, glass)
            _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies, cfg2)


def _assert_glass_blocks_dig(chem_c, cells, spawn, meta, glass) -> None:
    """Digging at any accessible glass face leaves the glass in place."""
    material = np.asarray(cells.material)
    passable = np.asarray(is_passable(cells.material, chem_c))
    shape = material.shape
    listener_col = tuple(int(v) for v in spawn[1])
    found = None
    for gx, gy, gz in np.argwhere(material == glass):
        for facing, (dx, dz) in enumerate(_FWD_XZ):
            stand = (int(gx) - dx, int(gy), int(gz) - dz)
            if stand == listener_col:
                continue
            if not (1 <= stand[0] <= shape[0] - 2 and 1 <= stand[1] <= shape[1] - 2 and 1 <= stand[2] <= shape[2] - 2):
                continue
            if passable[stand] and not passable[(stand[0], stand[1] - 1, stand[2])]:
                found = ((int(gx), int(gy), int(gz)), stand, facing)
                break
        if found is not None:
            break
    assert found is not None, "comm world has no accessible glass face to dig"
    glass_cell, stand, facing = found
    _wcfg, bodies0 = _comm_bodies(chem_c, cells, spawn, meta)
    pos = np.array(bodies0.pos)
    pos[0] = stand
    facing_arr = np.array(bodies0.facing)
    facing_arr[0] = facing
    bodies = bodies0.replace(
        pos=jnp.asarray(pos, dtype=jnp.int32),
        facing=jnp.asarray(facing_arr, dtype=jnp.int32),
        grounded=jnp.ones((2,), dtype=jnp.bool_),
    )
    dig = _logits([{11: 0.9}, {}], width=14)
    cells2, _bodies2, expected = apply_actions(
        cells, bodies, dig, chem_c, BodyConfig(signal_channels=2), jax.random.PRNGKey(5)
    )
    assert int(cells2.material[glass_cell]) == glass
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


def _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies0, cfg2) -> None:
    """Jump-plus-forward from a chamber floor never regains walkway height.

    The listener is placed on a food-chamber floor cell (standing
    row y = 1) beside a non-passable wall toward the walkway spawn,
    then driven with jump and forward for 12 action steps. Direct
    `apply_actions` steps are used instead of a brain rollout so the
    attempt is maximal and honest; y may bounce to 2 but never 3.
    """
    material = np.asarray(cells.material)
    passable = np.asarray(is_passable(cells.material, chem_c))
    food_mask = np.asarray(meta["west_mask"] if int(meta["food_side"]) == 0 else meta["east_mask"])
    walk_x, walk_z = int(spawn[1][0]), int(spawn[1][2])
    shape = material.shape
    best = None
    for x, z in np.argwhere(food_mask):
        x, z = int(x), int(z)
        if not (passable[x, 1, z] and not passable[x, 0, z]):
            continue
        for facing, (dx, dz) in enumerate(_FWD_XZ):
            nx, nz = x + dx, z + dz
            if not (1 <= nx <= shape[0] - 2 and 1 <= nz <= shape[2] - 2):
                continue
            toward = (walk_x - x) * dx + (walk_z - z) * dz
            # Rock-ahead only: fruit columns inside the chamber are climbable
            # furniture (brief 216 pins them y=1..5 near the glass); climbing
            # one stays inside the chamber and proves nothing about the
            # baffle. The claim under test is the rock wall climb.
            if toward > 0 and int(material[nx, 1, nz]) == _mid(chem_c, "rock"):
                score = abs(walk_x - x) + abs(walk_z - z)
                if best is None or score < best[0]:
                    best = (score, (x, 1, z), facing)
    assert best is not None, "comm world has no chamber floor cell beside the baffle wall"
    _score, start, facing = best
    pos = np.array(bodies0.pos)
    pos[1] = start
    facing_arr = np.array(bodies0.facing)
    facing_arr[1] = facing
    bodies = bodies0.replace(
        pos=jnp.asarray(pos, dtype=jnp.int32),
        facing=jnp.asarray(facing_arr, dtype=jnp.int32),
        grounded=jnp.ones((2,), dtype=jnp.bool_),
    )
    drive = _logits([{}, {1: 0.9, 3: 0.9}], width=14)
    cur_cells, cur_bodies = cells, bodies
    for _step in range(12):
        cur_cells, cur_bodies, _exp = apply_actions(cur_cells, cur_bodies, drive, chem_c, cfg2, jax.random.PRNGKey(6))
        assert int(cur_bodies.pos[1, 1]) <= 2
    assert int(cur_bodies.pos[1, 1]) in (1, 2)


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


def _comm_setup(chem_c, worlds: int):
    """Build stacked comm states, genomes, masks, and keys for rollouts.

    States are built per world through `init_world` with the listener
    `GrowingBrain` (its agent-1 carry seeds the rollout listener) and
    meta facing, then stacked with a leading worlds axis. Scout
    genomes are the tiled scripted defaults (possibly empty).
    """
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
    return {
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


def _run_comm(chem_c, setup, steps_per_trial: int, trials: int):
    """Run one pinned multi-trial comm rollout and return its 9-tuple."""
    rollout = make_comm_rollout(
        chem_c,
        ScriptedScout(),
        setup["brain_listener"],
        setup["wcfg"],
        steps_per_trial=steps_per_trial,
        trials=trials,
        rng_keys=setup["rng_keys"],
    )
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
    setup = _comm_setup(chem_c, worlds=8)
    out = _run_comm(chem_c, setup, steps_per_trial=15, trials=6)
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
    assert bool(np.all(np.asarray(alive) >= 0.0) and np.all(np.asarray(alive) <= 15 * 6))
    assert bool(np.all(~np.asarray(correct) | np.asarray(chose_any)))
    out2 = _run_comm(chem_c, setup, steps_per_trial=15, trials=6)
    np.testing.assert_array_equal(np.asarray(out2[7]), np.asarray(food_seq))
    np.testing.assert_array_equal(np.asarray(out2[6]), np.asarray(t_food))
    np.testing.assert_array_equal(np.asarray(out2[0]), np.asarray(group_food))


def test_comm_rollout_listener_carry_persists_across_trials(chem_c: Chemistry) -> None:
    """Listener carry evolves across trials instead of resetting.

    Observable pins: the final carry differs from the fresh init
    carry seeded into the states, its `rng` leaf after three trials
    differs from after one trial (75 applies vs 25 from the same
    init; a per-trial reset would leave both at 25 applies), and a
    rerun reproduces the final carry leaf for leaf.
    """
    setup = _comm_setup(chem_c, worlds=4)
    brain = setup["brain_listener"]
    out1 = _run_comm(chem_c, setup, steps_per_trial=25, trials=1)
    out3 = _run_comm(chem_c, setup, steps_per_trial=25, trials=3)
    final1, final3 = out1[8], out3[8]
    assert "rng" in final3 and np.asarray(final3["rng"]).shape == (4, 2)
    for w in range(setup["worlds"]):
        carry_key = jax.random.split(setup["init_keys"][w], 2)[0]
        fresh = brain.initialize_carry(jax.random.split(carry_key, 2)[1], None)
        assert not np.array_equal(np.asarray(final3["rng"][w]), np.asarray(fresh["rng"]))
        assert not np.array_equal(np.asarray(final3["rng"][w]), np.asarray(final1["rng"][w]))
    out3b = _run_comm(chem_c, setup, steps_per_trial=25, trials=3)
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
