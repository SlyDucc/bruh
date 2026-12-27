"""Check the brains with fixed weights: what they carry through life, their control, and their mutation."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _brains_io_helpers import _live as live

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import ARCHITECTURES, BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.registry import learning_off, make_brain, make_mutator, network_size
from evolutionary_neural_networks.brains.sequence import memory_off
from evolutionary_neural_networks.brains.sequence.cores import Transformer, make_core
from evolutionary_neural_networks.tensors import tree_map

KEY = randomness.key(5)
SEQUENCE = ARCHITECTURES[1:]


def _brain(architecture, **options):
    brain = make_brain(matter_brain_config(architecture=architecture, **options))
    return brain, brain.init(KEY, None, None)


def _senses(steps, rewards=0.0, key=KEY):
    k = randomness.split(key, 3)
    return BrainObs(
        spatial=randomness.uniform(k[0], (steps, 54, 10)),
        scalar=randomness.uniform(k[1], (steps, 16)),
        aim_features=randomness.uniform(k[2], (steps, 10)),
        reward_delta=torch.broadcast_to(torch.as_tensor(rewards, dtype=torch.float32), (steps,)),
        born=torch.zeros((steps,), dtype=torch.bool),
    )


def _live(brain, genome, senses):
    return live(brain, genome, senses, KEY)


def test_the_growing_brain_is_the_default():
    assert BrainConfig().architecture == matter_brain_config().architecture == "growing"
    assert BrainConfig.from_dict({}).architecture == "growing"
    assert type(make_brain(matter_brain_config(), float_slots=8)) is GrowingBrain


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_brain_keeps_the_brain_interface(architecture, tmp_path):
    brain, genome = _brain(architecture)
    carry, logits = _live(brain, genome, _senses(5, 3.0))
    born = brain.initialize_carry(KEY, None)
    assert tree_map(lambda x: (x.shape, x.dtype), carry) == tree_map(lambda x: (x.shape, x.dtype), born)
    assert logits.shape == (5, 13) and (logits.abs() < 1.0).all()
    path = save_genome(tmp_path / "genome.npz", genome, brain.config)
    loaded, config, _ = load_genome(path)
    assert config == brain.config
    tree_map(np.testing.assert_array_equal, loaded, genome)


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_brains_have_about_the_same_number_of_weights(architecture):
    brain, genome = _brain(architecture)
    weights, hidden = network_size(genome)
    assert 7_500 <= weights <= 8_000 and hidden == brain.core.units
    batch = torch.vmap(lambda k: brain.init(k, None, None))(randomness.split(KEY, 3))
    np.testing.assert_array_equal(network_size(batch)[0], [weights] * 3)


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_the_reward_reaches_later_actions_only_with_learning_on(architecture):
    brain, genome = _brain(architecture)
    genome["w_out"] *= 10
    pulse = torch.where(torch.arange(8) == 2, 20.0, 0.0)
    for candidate, same in ((genome, False), (learning_off(genome), True)):
        with_reward, without = (_live(brain, candidate, _senses(8, r))[1] for r in (pulse, 0.0))
        np.testing.assert_array_equal(with_reward[:2], without[:2])
        assert np.array_equal(with_reward[2:], without[2:]) is same


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_learning_off_forgets_earlier_steps(architecture):
    brain, genome = _brain(architecture)
    genome["w_out"] *= 10
    now = _senses(4)
    past = tree_map(lambda a, b: torch.cat([a[:3], b[3:]]), _senses(4, key=randomness.key(9)), now)
    for candidate, same in ((genome, False), (learning_off(genome), True)):
        assert np.array_equal(_live(brain, candidate, now)[1][3], _live(brain, candidate, past)[1][3]) is same


def test_transformer_matches_attention_over_a_list_of_past_steps(monkeypatch):
    """The ring buffer must equal plain attention over the newest `WINDOW` tokens, also after it wraps."""
    monkeypatch.setattr(Transformer, "WINDOW", 4)
    core = make_core("transformer", 8)
    weights = core.init(KEY, 6)
    w = {name: np.asarray(leaf, np.float64) for name, leaf in weights.items()}
    state, past = core.state(), []

    def norm(x):
        x = x - x.mean()
        return x / np.sqrt((x**2).mean() + 1e-6)

    for x in np.asarray(randomness.normal(KEY, (10, 6)), np.float64):
        out, state = core.step(weights, state, torch.as_tensor(x, dtype=torch.float32))
        token = w["w_embed"] @ x / np.sqrt(6)
        past = [*past, norm(token)][-4:]
        mixed = []
        for head in range(4):
            part = slice(2 * head, 2 * head + 2)
            query = (w["w_query"] @ past[-1] / np.sqrt(8))[part]
            scores = [
                (w["w_key"] @ old / np.sqrt(8))[part] @ query / np.sqrt(2) - np.exp(w["log_recency"][head]) * age
                for age, old in zip(range(len(past) - 1, -1, -1), past, strict=True)
            ]
            share = np.exp(scores) / np.exp(scores).sum()
            mixed.append(sum(s * (w["w_value"] @ old / np.sqrt(8))[part] for s, old in zip(share, past, strict=True)))
        token = token + w["w_mix"] @ np.concatenate(mixed) / np.sqrt(8)
        wide = np.maximum(w["w_wide"] @ norm(token) / np.sqrt(8), 0)
        np.testing.assert_allclose(out, norm(token + w["w_narrow"] @ wide / np.sqrt(12)), atol=2e-5)


def test_lstm_and_gru_steps_match_their_equations():
    x = np.asarray(randomness.normal(KEY, (3,)), np.float64)

    def sigmoid(value):
        return 1 / (1 + np.exp(-value))

    for name in ("gru", "lstm"):
        core = make_core(name, 2)
        w = {k: np.asarray(v, np.float64) / np.sqrt(5) for k, v in core.init(KEY, 3).items()}
        bias = {k: v * np.sqrt(5) for k, v in w.items() if k.startswith("b_")}
        h, cell, state = np.zeros(2), np.zeros(2), core.state()
        for _ in range(3):
            out, state = core.step(core.init(KEY, 3), state, torch.as_tensor(x, dtype=torch.float32))
            seen = np.concatenate([x, h])
            if name == "gru":
                z = sigmoid(w["w_update"] @ seen + bias["b_update"])
                new = np.tanh(w["w_state"] @ np.concatenate([x, sigmoid(w["w_reset"] @ seen) * h]))
                h = (1 - z) * h + z * new
            else:
                keep = sigmoid(w["w_forget"] @ seen + bias["b_forget"])
                cell = keep * cell + sigmoid(w["w_input"] @ seen) * np.tanh(w["w_state"] @ seen)
                h = sigmoid(w["w_output"] @ seen) * np.tanh(cell)
            np.testing.assert_allclose(out, h, atol=1e-6)


@pytest.mark.parametrize(
    ("architecture", "steps"), [("gru", 25), ("lstm", 25), ("transformer", 25), ("gru_memory", 200)]
)
def test_a_fresh_brain_still_holds_a_reward_after(architecture, steps):
    """Selection can only build on a trace that reaches the next meal, which is often more than 10 steps away."""
    brain = make_brain(matter_brain_config(architecture=architecture))
    genomes = torch.vmap(lambda k: brain.init(k, None, None))(randomness.split(KEY, 24))
    genomes["log_noise"] = torch.full((24,), -60.0)
    pulse = torch.where(torch.arange(steps + 6) == 5, 15.0, 0.0)
    good, bad = (
        torch.vmap(lambda g, r=reward: _live(brain, g, _senses(steps + 6, r))[1][-1])(genomes)
        for reward in (pulse, -pulse)
    )
    assert np.median((good - bad).square().mean(dim=1).sqrt()) > 1e-3


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_sight_moves_the_actions_of_a_fresh_brain(architecture):
    """Selection needs agents that act on their senses, so exploration noise (0.2) must not hide what they see."""
    brain = make_brain(matter_brain_config(architecture=architecture))
    genomes = torch.vmap(lambda k: brain.init(k, None, None))(randomness.split(KEY, 64))
    genomes["log_noise"] = torch.full((64,), -60.0)
    now, other = _senses(40), _senses(40, key=randomness.key(9))
    first, second = (
        torch.vmap(lambda g, seen=seen: _live(brain, g, seen)[1])(genomes)
        for seen in (now, now.replace(spatial=other.spatial, aim_features=other.aim_features))
    )
    assert np.median((first - second).square().mean(dim=(1, 2)).sqrt()) > 0.02


def test_reward_memory_learns_which_cell_pays_and_keeps_it():
    brain, genome = _brain("gru_memory")
    colors = torch.as_tensor([[0.9, 0.1, 0.1], [0.1, 0.1, 0.9]])
    cells = torch.cat([colors, torch.full((2, 7), 0.3)], dim=1)
    genome["w_cue"][:, -1] = -genome["w_cue"][:, :3].sum(dim=1) * 0.5
    # The body meets each color twice and gets the outcome one step later. Then 200 steps cost a little energy.
    order = torch.as_tensor([0, 1, 0, 1] + [0, 1] * 100)
    reward = torch.cat([torch.as_tensor([0.0, 8.0, -8.0, 8.0, -8.0]), torch.full((199,), -0.05)])
    senses = replace_senses(_senses(len(order), reward), cells[order])

    def predictions(g):
        carry, _ = _live(brain, g, senses)
        cues = [_live(brain, g, replace_senses(_senses(1), cells[i : i + 1]))[0]["cue"] for i in (0, 1)]
        return [float(carry["memory"] @ cue) for cue in cues]

    good, bad = predictions(genome)
    assert good > 0.2 and bad < -0.2
    no_memory = memory_off(genome)
    assert predictions(learning_off(genome)) == predictions(no_memory) == [0.0, 0.0]
    # Without the memory, the core still carries activity.
    carry, _ = _live(brain, no_memory, senses)
    assert no_memory["keep"] == 1.0 and (carry["core"]["h"] != 0.0).any()
    # Extreme mutated log_write values must not underflow or overflow into NaNs.
    for extreme in (-100.0, 100.0):
        carry, logits = _live(
            brain, {**genome, "log_write": torch.as_tensor(extreme, dtype=torch.float32)}, _senses(4, 0.0)
        )
        assert torch.isfinite(carry["memory"]).all() and torch.isfinite(logits).all()


def replace_senses(senses, aim):
    return senses.replace(aim_features=aim)


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_mutation_repeats_after_a_genome_round_trip(architecture, tmp_path):
    brain, genome = _brain(architecture)
    path = save_genome(tmp_path / "parent.npz", genome, brain.config)
    loaded, config, _ = load_genome(path)
    mutate = make_mutator(config)
    key = randomness.key(911)
    tree_map(np.testing.assert_array_equal, mutate(key, loaded, 0.05), mutate(key, genome, 0.05))


@pytest.mark.parametrize("architecture", SEQUENCE)
def test_mutation_changes_every_inherited_number_but_not_the_control_switches(architecture):
    brain, genome = _brain(architecture)
    child = make_mutator(brain.config)(KEY, genome, 0.05)
    switches = {"keep", "write"} & genome.keys()
    assert all(child[name] == 1.0 for name in switches) and child.keys() == genome.keys()
    for name in genome.keys() - switches:
        assert (child[name] != genome[name]).all(), name
    moved = np.concatenate([np.ravel(child[k] - genome[k]) for k in genome if k not in switches])
    assert np.std(moved) == pytest.approx(0.05, rel=0.05)
    probe = tree_map(lambda x: x[None], _senses(6, 4.0))
    held = make_mutator(brain.config, effect=1e-9, probe=probe)(KEY, genome, 0.05)
    np.testing.assert_allclose(held["w_cell"] - genome["w_cell"], (child["w_cell"] - genome["w_cell"]) / 64, atol=1e-6)


@pytest.mark.parametrize("option", ["inherit_decay", "input_rules", "retina_evolve", "salience_far_heads"])
def test_growing_options_are_refused(option):
    with pytest.raises(ValueError, match=option):
        matter_brain_config(architecture="gru", **{option: 1 if option.endswith("heads") else True})


def test_unknown_or_unsupported_brains_are_refused():
    with pytest.raises(ValueError, match="GROW_ARCHITECTURE"):
        matter_brain_config(architecture="perceptron")
    config = matter_brain_config(architecture="lstm")
    with pytest.raises(ValueError, match="sparse"):
        make_brain(config, float_slots=4)
    with pytest.raises(ValueError, match="connections"):
        make_mutator(config, scale_connections=True)
    with pytest.raises(ValueError, match="multiple of 4"):
        make_core("transformer", 6)
    _, genome = _brain("lstm")
    with pytest.raises(ValueError, match="lstm genome"):
        upgrade_genome_io(genome, config, replace(config, scalar_inputs=20), KEY)
