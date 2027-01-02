"""Check every storage form of the brain step against the plain NumPy version, with genes pushed past their limits."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _reference_brain import ReferenceBrain

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain, enforce_masks, learning_off
from evolutionary_neural_networks.brains.growing.attention import retinal_traces
from evolutionary_neural_networks.brains.growing.config import hash_uniform
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.tensors import tree_map, tree_stack

STEPS = 8
REWARDS = np.asarray([30.0, 5.0, -60.0, 3.0, 0.0, 60.0, -6.0, 12.0], np.float32)
BORN = np.arange(STEPS) == 2  # a birth on the step with the largest loss, so that its sign shows which signal wins
CASES = {
    "hormones": dict(hormones=3, stdp=True),
    "raw_vision": dict(retina=False, input_rules=True),
    "tonic_hormones": dict(hormones=3, hormones_phasic=False),
    "retina_channels": dict(hormones=0, retina_out_channels=3, retina_evolve=True, input_rules=True),
    "inherited_decay": dict(hormones=2, inherit_decay=True, retina_out_channels=3, retina_evolve=True),
    "levels": dict(hormones=2, synapse_levels=5, stdp=True, input_rules=True),
    "lifetime_growth": dict(hormones=2, lifetime_rigl=True),
    "list_growth": dict(
        hormones=2,
        lifetime_rigl=True,
        synapse_levels=5,
        synapse_slots=40,  # few enough that the list is full on some steps
        candidates=12,
        retina_out_channels=3,
        retina_evolve=True,
    ),
}
SALIENCE = dict(spatial_cells=54, spatial_channels=10, hormones=0, retina_out_channels=3)
CASES |= {
    "salience": dict(salience_far_heads=2, salience_near_heads=2, input_rules=True, **SALIENCE),
    "salience_patch": dict(salience_far_heads=2, salience_far_rays=False, **SALIENCE),
    "salience_near": dict(salience_near_heads=1, **SALIENCE),
}


@pytest.fixture(params=[0, 13], ids=["direct", "projected"])
def width(request):
    return request.param


def _config(width, **options):
    small = dict(spatial_cells=4, spatial_channels=4, scalar_inputs=3, n_outputs=4, hidden_max=4)
    return matter_brain_config(projection_width=width, **{"residual_layers": 1 if width else 2, **small, **options})


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_growth_draws_with_fused_indices(device):
    """The signed multiplier must give the original 24-bit draws even when the compiler fuses the slot indices."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Compiled growth draws require CUDA")

    def draws(bits):
        slots = torch.arange(153, device=bits.device, dtype=torch.int32)
        return hash_uniform(bits, slots, 3)

    bits = torch.tensor([321, 513], dtype=torch.int32, device=device)
    expected = [7531804, 14275177, 4222328, 16492080, 8345936, 2800934, 8731830, 1680575]
    values = draws(bits)
    assert (values[:8] * 2**24).tolist() == expected
    if device == "cuda":
        assert torch.equal(torch.compile(draws, fullgraph=True)(bits), values)


def _wild_genome(config, seed):
    """A genome with loops, dormant slots that still hold genes, and values on both sides of every limit."""
    rng = np.random.default_rng(seed)
    genome = GrowingBrain(config).init(randomness.key(seed), None, None)
    genome = {k: np.asarray(v).copy() for k, v in genome.items()}
    for name, gene in genome.items():
        if name.startswith("hormone_") or name in ("abcde", "rule_offset", "stdp_f", "ret_a", "ret_b"):
            genome[name] = rng.normal(0, 1.2, gene.shape)
    genome["hormone_logit_decay"] = np.linspace(-1, 6, config.hormones)
    genome["w0"] = rng.normal(0, 2.5, genome["w0"].shape)
    genome["conn_mask"] = (rng.random(genome["w0"].shape) < 0.35).astype(np.float32)
    genome["node_mask"][:] = [1, 1, 0, 1, 1, 1, 0, 1]  # the masked output must still act
    genome["retain"] = np.linspace(-0.5, 1.3, 8)[[0, 7, 2, 4, 3, 5, 6, 1]]
    genome["oja"] = rng.choice([-0.5, 0.2, 6.0], 8)
    if config.retina:
        genome["ret_w0"] = rng.normal(0, 2.5, genome["ret_w0"].shape)
        genome["ret_log_eta"] = np.log(rng.uniform(0.3, 0.9, genome["ret_log_eta"].shape))
        genome["ret_log_decay"] = np.log(rng.uniform(0.05, 0.3, genome["ret_log_decay"].shape))
        genome["ret_logit_trace"] = rng.normal(0, 1, genome["ret_logit_trace"].shape)
    for name in [name for name in genome if name.startswith("sal_")]:
        genome[name] = rng.normal(0, 2.0, genome[name].shape)
        if "temp" in name:
            genome[name][0] = np.log(40.0)  # past the cap of 12
    genome["log_decay"], genome["log_eta"], genome["log_noise"] = np.log(0.08), np.log(0.25), np.log(0.4)
    if config.inherit_decay and seed == 1:
        genome["log_decay"] = np.log(1.5)  # more than a full step back to the inherited weights
    genome["log_theta_grow"], genome["logit_grow_decay"] = np.log(0.3), 0.5
    genome["log_prune_thresh"], genome["log_prune_steps"] = np.log(0.4), [0.0, np.log(1.7)][seed]
    if "log_unit" in genome:
        genome["log_unit"] = rng.uniform(-2.0, 1.0, 8)
    return {
        k: torch.as_tensor(v, dtype=torch.int64 if k == "layer_count" else torch.float32) for k, v in genome.items()
    }


def _senses(config, seed):
    """Random scenes in which one cell in five is empty."""
    rng = np.random.default_rng(seed + 100)
    cells, channels = config.spatial_cells, config.spatial_channels
    scene = rng.normal(0, 0.8, (STEPS, cells, channels)) * (rng.random((STEPS, cells, 1)) > 0.2)
    scalar, aim = rng.normal(0, 0.8, (STEPS, config.scalar_inputs)), rng.normal(0, 0.8, (STEPS, channels))
    return BrainObs(
        *(torch.as_tensor(x, dtype=torch.float32) for x in (scene, scalar, aim, REWARDS)),
        torch.as_tensor(BORN),
        camera=torch.tensor(rng.uniform(-1, 1, (STEPS, 96)), dtype=torch.float32) if config.camera else None,
        camera_grid=torch.tensor(rng.random((STEPS, 256)), dtype=torch.float32) if config.camera_grid else None,
    )


def _as_matrix(brain, genome, carry):
    """The compared parts of a carry, with a synapse list spread over the full matrix."""
    if brain.retina:
        # The reference finalizes immediately. No action resolution changes the input in this brain-only test.
        carry = {**carry, **retinal_traces(genome, carry)}
    fields = ("state", "last_pre", "ret_w", "ret_e", "hormones", "sal_q_far", "sal_eq_far")
    out = {k: np.asarray(carry[k]) for k in fields if k in carry}
    if brain.list_rigl:
        genome = dict(syn={k: carry[f"syn_{k}"] for k in ("src", "dst", "on")})
    if not brain.slots:
        out |= dict(w=np.asarray(carry["level" if brain.levels else "w"]), e=np.asarray(carry["e"]))
        return out | dict(on=np.asarray(carry["conn_mask"]))
    syn = {k: np.asarray(v) for k, v in genome["syn"].items()}
    at = syn["dst"][syn["on"]], syn["src"][syn["on"]]
    assert len(set(zip(*at, strict=True))) == len(at[0]), "a pair of neurons has two list entries"
    values = dict(w=carry["syn_level" if brain.levels else "w"], e=carry["syn_e"], on=syn["on"])
    for name, value in values.items():
        assert not np.asarray(value)[~syn["on"]].any()
        out[name] = np.zeros((brain.m, brain.n_nodes))
        out[name][at] = np.asarray(value)[syn["on"]]
    return out


def _brains(config):
    """The full-matrix brain and, for fixed wiring, the list brain. Growth of level brains needs the list."""
    yield GrowingBrain(config)
    if config.synapse_levels and not config.synapse_slots:
        yield GrowingBrain(replace(config, synapse_slots=128))
    elif not config.lifetime_rigl:
        yield GrowingBrain(config, float_slots=128)


def _check_life(config, genome, seed, steps=STEPS):
    """Compare each brain with the plain version after every step. Return the plain versions.

    Rounding differences roughly double each step in the loops of a wild genome, and reach 3e-4 at step 8.
    """
    senses, plains = _senses(config, seed), []
    for brain in _brains(config):
        packed = brain.prepare(genome)
        carry = brain.initialize_carry(randomness.key(0), None)
        plain = ReferenceBrain(config, genome, slots=brain.slots)
        plains.append(plain)
        for t in range(steps):
            obs = tree_map(lambda x, t=t: x[t % STEPS], senses)
            if brain.list_rigl:
                plain.pool = _pool(carry)
            action, carry = brain.apply(packed, carry, obs)
            np.testing.assert_allclose(action.logits, plain.step(obs, t), atol=1e-3, err_msg=f"logits at step {t}")
            actual, expected = _as_matrix(brain, packed, carry), plain.carry()
            for name, value in expected.items():
                np.testing.assert_allclose(actual[name], value, atol=1e-3, err_msg=f"{name} at step {t}")
            if brain.list_rigl:
                _check_pool(plain, _pool(carry))
    return plains


def _pool(carry):
    names = ("cand_src", "cand_dst", "cand_score")
    return [list(row) for row in zip(*(np.asarray(carry[k]).tolist() for k in names), strict=True)]


def _check_pool(plain, pool):
    """Candidates that stay keep their pair and score. New ones join two active nodes and start from zero."""
    for k, (source, target, score) in enumerate(pool):
        if k in plain.replaced:
            assert score == 0 and (target, source) in plain.valid
        else:
            np.testing.assert_allclose([source, target, score], plain.pool[k], atol=1e-4)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("case", CASES)
def test_step_follows_the_written_rules(case, seed, width):
    config = _config(width, **CASES[case])
    genome = _wild_genome(config, seed)
    if case == "list_growth":
        genome = enforce_masks(genome, n_out=4, n_spatial=4)
    before = len(ReferenceBrain(config, genome).syn)
    for plain in _check_life(config, genome, seed):
        assert (len(plain.syn) != before) == config.lifetime_rigl


@pytest.mark.parametrize(("width", "depth"), [(0, None), (0, 3), (13, 3)])
def test_only_inherited_layers_change_activity_and_input_rules(width, depth):
    config = _config(width, input_rules=True, stdp=True, residual_layers=4)
    genome = _wild_genome(config, 0)
    if depth is None:
        del genome["layer_count"]
    else:
        genome["layer_count"].fill_(depth)
    genome["layer_gate"][:] = torch.linspace(0.35, 1, len(genome["layer_gate"]))
    genome["layer_w"] = randomness.normal(randomness.key(17), genome["layer_w"].shape) * 0.3
    _check_life(config, genome, 0)


def test_default_projection_tracks_a_long_life():
    config = matter_brain_config(input_rules=True, stdp=True)
    genome = GrowingBrain(config).init(randomness.key(2), None, None)
    assert genome["input_w"].shape == (256, 553)
    assert genome["w0"].shape == (77, 256)
    genome["hormone_m_emit"].fill_(0.5)
    genome["hormone_rec_plast"].fill_(0.2)
    genome["rule_offset"][:, 1] = torch.arange(5)[:, None] * 0.1
    _check_life(config, genome, 0, steps=64)


@pytest.mark.parametrize("case", ["lifetime_growth", "list_growth"])
def test_a_brain_that_cannot_learn_keeps_its_wiring(case, width):
    """With a zero learning rate, active growth and prune genes must not change the synapses."""
    config = _config(width, **CASES[case])
    genome = enforce_masks(_wild_genome(config, 0), n_out=4, n_spatial=4)
    genome["log_eta"] = torch.as_tensor(-torch.inf, dtype=torch.float32)
    born = set(ReferenceBrain(config, genome).syn)
    for plain in _check_life(config, genome, 0):
        assert set(plain.syn) == born


def test_learning_off_also_stops_predictive_coding(width):
    config = _config(width, hormones=2, stdp=True, predictive=True, lifetime_rigl=True)
    genome, senses = _wild_genome(config, 0), _senses(config, 0)

    def weights(genome):
        brain, seen = GrowingBrain(config), []
        carry = brain.initialize_carry(randomness.key(0), None)
        for t in range(STEPS):
            carry = brain.apply(genome, carry, tree_map(lambda x, t=t: x[t], senses))[1]
            seen.append(np.asarray(carry["w"]))
        return seen

    off = weights(learning_off(genome))
    for later in off[1:]:
        np.testing.assert_array_equal(later, off[0])
    live = weights({**learning_off(genome), "pc_log_eta_f": genome["pc_log_eta_f"]})
    assert not np.array_equal(live[-1], live[0])


def test_list_growth_preserves_index_widths_with_double_defaults(width):
    config = _config(width, **CASES["list_growth"])
    brain = GrowingBrain(config)
    key = randomness.key(0)
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        genome = brain.prepare(brain.init(key, None, None))
        genome["log_theta_grow"] = torch.tensor(-20.0, dtype=torch.float32)
        senses = _senses(config, 0)
        carry = brain.initialize_carry(key, None)
        initial_types = {k: v.dtype for k, v in carry.items()}
        for t in range(STEPS):
            obs = tree_map(lambda x, t=t: x[t], senses)
            _, carry = brain.apply(genome, carry, obs)
            assert {k: v.dtype for k, v in carry.items()} == initial_types
        assert carry["syn_on"].sum() > config.init_conns
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize(
    ("case", "slots"),
    [
        ("hormones", 0),
        ("salience", 32),
        ("retina_channels", 32),
        ("levels", 0),
        ("lifetime_growth", 0),
        ("list_growth", 0),
    ],
)
def test_nested_batches_follow_independent_lives(case, slots, width):
    """Map across worlds and agents with different seeds, sensory inputs and learning histories."""
    config = _config(width, **CASES[case])
    brain = GrowingBrain(config, float_slots=slots)
    keys = randomness.split(randomness.key(42), 6).reshape(2, 3, 2)
    senses = tree_stack([tree_stack([_senses(config, 3 * w + a) for a in range(3)]) for w in range(2)])

    def start(key):
        params = brain.init(key, None, None)
        return brain.prepare(params), brain.initialize_carry(key, None)

    def step(genome, carry, obs):
        action, updated = brain.apply(genome, carry, obs)
        return action.logits, updated

    genomes, carries = torch.vmap(torch.vmap(start))(keys)
    apply = torch.vmap(torch.vmap(step))
    single = [[start(key) for key in world] for world in keys]
    for t in range(4):
        obs = tree_map(lambda x, t=t: x[:, :, t], senses)
        logits, carries = apply(genomes, carries, obs)
        for w, world in enumerate(single):
            for a, (genome, carry) in enumerate(world):
                one = tree_map(lambda x, w=w, a=a: x[w, a], obs)
                expected, updated = step(genome, carry, one)
                torch.testing.assert_close(logits[w, a], expected)
                torch.testing.assert_close(tree_map(lambda x, w=w, a=a: x[w, a], carries), updated)
                world[a] = genome, updated
