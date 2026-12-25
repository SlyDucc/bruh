"""The Rust actions and body effects against the JAX step, bit for bit (ADR 0037)."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, random_cells
from matter_physics.cells import Config
from matter_physics.fluids.flow import enable_flow

from evolutionary_neural_networks.matter.agents import Bodies, BodyConfig
from evolutionary_neural_networks.matter.native import FLOW_FIELDS
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState, resolve_step

GRID = Config(8, 8, 8)
BODIES = 12


def _bodies(chem, rng, slots: int, voices: int) -> Bodies:
    """Return crowded bodies with random loads. One is dead, and some are close to death or out of air."""
    cells = rng.permutation(6 * 6 * 3)[:BODIES]
    pos = np.stack([1 + cells // 18, 1 + cells % 3, 1 + cells // 3 % 6], axis=1)
    slot = (BODIES, slots)
    return Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.asarray(rng.integers(0, 4, BODIES), jnp.int32),
        energy=jnp.asarray(rng.choice([0.1, 60.0, 149.0], BODIES) + rng.random(BODIES), jnp.float32),
        health=jnp.asarray(rng.choice([1.0, 70.0, 100.0], BODIES), jnp.float32),
        body_temp=jnp.asarray(rng.uniform(-30, 90, BODIES), jnp.float32),
        grounded=jnp.asarray(rng.random(BODIES) < 0.5),
        inv_mat=jnp.asarray(rng.integers(0, len(chem.names), slot), jnp.uint8),
        inv_temp=jnp.asarray(rng.uniform(0, 90, slot), jnp.bfloat16),
        inv_age=jnp.asarray(rng.integers(0, 256, slot), jnp.uint8),
        inv_burn=jnp.asarray(rng.integers(0, 3, slot), jnp.uint8),
        inv_has=jnp.asarray(rng.random(slot) < 0.5),
        alive=jnp.asarray(np.arange(BODIES) != 2),
        signal=jnp.asarray(rng.random((BODIES, voices)), jnp.float32),
        oxygen=jnp.asarray(rng.choice([0.01, 0.5, 1.0], BODIES), jnp.float32),
        inv_moisture=jnp.asarray(rng.integers(0, 256, slot), jnp.uint8),
    )


def _state(chem, seed: int, body: BodyConfig, **config) -> tuple[WorldConfig, WorldState]:
    """Return a world with much air and food, so that the bodies can move, place, eat and carry."""
    rng = np.random.default_rng(seed)
    cells = random_cells(chem, GRID, seed)
    material = np.array(cells.material)
    inside, draw = material != chem.names.index("bedrock"), rng.random(material.shape)
    loose = np.flatnonzero(chem.edible | chem.carryable)
    material[inside & (draw < 0.85)] = chem.names.index("air")
    material[inside & (draw < 0.4)] = rng.choice(loose, material.shape)[inside & (draw < 0.4)]
    cells = cells.replace(material=jnp.asarray(material))
    config = WorldConfig(grid=GRID, body=body, max_agents=BODIES, physics_ticks=1, **config)
    if config.fluid_flow:
        cells = enable_flow(cells, chem)
    return config, WorldState(
        cells=cells,
        bodies=_bodies(chem, rng, body.inventory_size, max(1, body.signal_channels)),
        brain_carry=None,
        last_reward_delta=jnp.zeros(BODIES),
        tick=jnp.int32(seed),
        step=jnp.int32(0),
        key=jax.random.PRNGKey(seed),
    )


def _logits(seed: int, body: BodyConfig) -> jax.Array:
    """Return random logits in which every body turns, moves and picks one of the six interactions."""
    rng = np.random.default_rng(1000 + seed)
    logits = rng.uniform(-1, 1, (BODIES, 13 + max(0, body.signal_channels - 1)))
    logits[:, 3] += 0.4  # Many jumps, some of them onto a ledge.
    logits[np.arange(BODIES), 7 + rng.integers(0, 6, BODIES)] = 2
    return jnp.asarray(logits, jnp.float32)


def _assert_same_step(chem, seed: int, body: BodyConfig, atol: float = 0.0, change=None, **config) -> tuple:
    """`change` maps the random `(state, logits)` to others."""
    config, state = _state(chem, seed, body, **config)
    logits = _logits(seed, body)
    if change is not None:
        state, logits = change(state, logits)
    results = [
        resolve_step(state, logits, None, chem, replace(config, rust_physics=rust), record_events=True)
        for rust in (False, True)
    ]
    (expected, _), (actual, acted) = results
    assert_same_cells(actual.cells, expected.cells, f"world {seed}")
    if config.fluid_flow:
        for name in FLOW_FIELDS:
            np.testing.assert_array_equal(getattr(actual.cells, name), getattr(expected.cells, name), err_msg=name)
    rest = [(state.replace(cells=None), acted) for state, acted in results]
    for (path, want), got in zip(jax.tree_util.tree_leaves_with_path(rest[0]), jax.tree.leaves(rest[1]), strict=True):
        assert got.dtype == want.dtype
        name = f"world {seed} {jax.tree_util.keystr(path)}"
        np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=name)
    return state, acted


def test_steps_match_jax(chem) -> None:
    """Every kind of action must happen in at least one of the worlds."""
    # Poison that is common in these worlds.
    chem = chem.replace(toxicity=chem.toxicity.at[chem.names.index("fruit")].set(25.0))
    seen = {name: 0 for name in ("dug", "placed", "eaten", "poisoned", "took", "pushed")}
    for seed in range(12):
        body = BodyConfig(inventory_size=1 + seed % 3, dig_strength=1000.0, parallel_actions=seed % 2 == 1)
        state, acted = _assert_same_step(chem, seed, body)
        dug, placed, *_, before, after = acted.events
        choice = np.argmax(np.asarray(_logits(seed, body))[:, 7:13], axis=1)
        cleared = np.asarray((before != after) & ~dug & ~placed)
        seen["dug"] += int(dug.sum())
        seen["placed"] += int(placed.sum())
        seen["eaten"] += int((acted.food_eaten > 1).sum())
        seen["poisoned"] += int((acted.health < state.bodies.health).sum())
        seen["took"] += int((cleared & (choice == 2)).sum())
        seen["pushed"] += int((cleared & (choice == 5)).sum())
    assert all(seen.values()), seen


@pytest.mark.parametrize(
    "body",
    [
        BodyConfig(signal_channels=3),
        BodyConfig(allow_signal=False, allow_place=False),
        BodyConfig(signal_channels=1, allow_signal=False),
    ],
)
def test_voices_match_jax(chem, body) -> None:
    """XLA rounds the sum over the voices in another way, which moves the energy by a last bit."""
    for seed in range(4):
        _assert_same_step(chem, seed, body, atol=1e-5)


def test_equal_and_threshold_logits_match_jax(chem) -> None:
    """Equal interaction logits mean no interaction, and equal walk logits mean forward."""
    levels = np.asarray([0.0, 0.2, 0.25, 0.33, 1.0], np.float32)

    def tie(state, logits):
        rng = np.random.default_rng(int(state.tick))
        drawn = rng.choice(np.concatenate([levels, -levels]), logits.shape)
        drawn[::4, 7:] = 0
        return state, jnp.asarray(drawn)

    for seed in range(6):
        _assert_same_step(chem, seed, BodyConfig(dig_strength=1000.0), change=tie)


@pytest.mark.parametrize("blocked", [False, True])
def test_a_body_behind_a_block_stops_a_push(chem, blocked) -> None:
    air, sand = chem.names.index("air"), chem.names.index("sand")

    def line_up(state, logits):
        """Body 0 faces +x with sand ahead. Body 1 stands behind the sand when `blocked`."""
        alive = jnp.arange(BODIES) < 2
        pos = jnp.ones_like(state.bodies.pos).at[0].set(jnp.asarray([2, 1, 3]))
        pos = pos.at[1].set(jnp.asarray([4, 1, 3 if blocked else 5]))
        bodies = state.bodies.replace(
            pos=pos,
            facing=jnp.zeros_like(state.bodies.facing),
            health=jnp.full_like(state.bodies.health, 100.0),
            alive=alive,
        )
        material = state.cells.material.at[1:-1, 1:-1, 1:-1].set(air).at[3, 1, 3].set(sand)
        push = jnp.zeros_like(logits).at[0, 12].set(1.0)
        return state.replace(bodies=bodies, cells=state.cells.replace(material=material)), push

    _, acted = _assert_same_step(chem, 0, BodyConfig(push_strength=1000.0), change=line_up)
    assert int(acted.events[-1][0]) == (sand if blocked else air)


def test_fluid_steps_match_jax(chem) -> None:
    for seed in range(3):
        _assert_same_step(chem, seed, BodyConfig(), fluid_flow=True)


def test_worlds_in_a_batch_keep_their_own_food_rules(chem) -> None:
    """Stage 2 gives each world its own energy and toxicity."""
    body = BodyConfig()
    config, _ = _state(chem, 0, body, rust_physics=True)
    states = [_state(chem, seed, body)[1] for seed in range(4)]
    logits = [_logits(seed, body) for seed in range(4)]
    scales = jnp.asarray([0.0, 1.0, 2.0, 3.0])

    def step(state, logits, scale):
        food = chem.replace(energy=chem.energy * scale, toxicity=chem.toxicity * scale)
        return resolve_step(state, logits, None, food, config)

    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    batch = jax.jit(jax.vmap(step))(stacked, jnp.stack(logits), scales)
    for index, single in enumerate(map(step, states, logits, scales)):
        for got, want in zip(jax.tree.leaves(batch), jax.tree.leaves(single), strict=True):
            np.testing.assert_array_equal(got[index], want)


def test_a_world_without_dig_progress_gets_it(chem) -> None:
    config, state = _state(chem, 1, BodyConfig(), rust_physics=True)
    bare = state.replace(
        cells=state.cells.replace(dig_progress=None), bodies=state.bodies.replace(signal=None, oxygen=None)
    )
    expected, actual = (
        resolve_step(bare, _logits(1, config.body), None, chem, replace(config, rust_physics=rust))[0]
        for rust in (False, True)
    )
    assert_same_cells(actual.cells, expected.cells)
    np.testing.assert_array_equal(actual.bodies.oxygen, expected.bodies.oxygen)


def test_rust_physics_refuses_cuda_passes():
    with pytest.raises(ValueError, match="takes no cuda_passes"):
        WorldConfig(grid=GRID, rust_physics=True, cuda_passes=("move",))
