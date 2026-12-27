"""Check that mutation, crossover and widening change only the genes they should, on genomes with drifted genes."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain, enforce_masks, network_size
from evolutionary_neural_networks.brains.io import BrainConfig, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_crosser, growing_mutator
from evolutionary_neural_networks.brains.mutate.structure import (
    add_connection,
    add_neuron,
    add_retina_channel,
    del_connection,
    del_neuron,
    del_retina_channel,
)
from evolutionary_neural_networks.tensors import tree_map, updated

H, OUT, CELLS, CHANNELS = 4, 3, 4, 3
KEYS = randomness.split(randomness.key(0), 48)
FIXED_GENES = {"conn_mask", "node_mask", "ret_mask", "layer_count"}
NODE_GENES = ("node_mask", "retain", "oja", "stdp_f", "log_unit", "abcde", "rule_offset")
HORMONE_NODE_GENES = tuple(f"hormone_{x}" for x in ("emit", "rec_gain", "rec_bias", "rec_plast"))
HORMONE_NODE_GENES += ("hormone_rec_phasic_plast", "hormone_rec_phasic_bias")


def _config(**options):
    """Use direct wiring so each source index identifies an input or a recurrent neuron."""
    small = dict(spatial_cells=CELLS, spatial_channels=4, scalar_inputs=3, n_outputs=OUT, hidden_max=H, init_conns=8)
    every = dict(hormones=2, stdp=True, synapse_levels=5, input_rules=True, projection_width=0, residual_layers=2)
    retina = dict(retina_out_channels=CHANNELS, retina_evolve=True, retina_init_channels=2)
    return matter_brain_config(**{**small, **every, **retina, **options})


def _genome(config, seed=1, hidden=(1, 0, 1, 0)):
    """A valid genome with drifted values in every gene, also in the unused slots."""
    rng = np.random.default_rng(seed)
    genome = GrowingBrain(config).init(randomness.key(seed), None, None)
    genome = {
        k: v if k in FIXED_GENES else torch.as_tensor(rng.normal(1, 0.5, v.shape), dtype=v.dtype)
        for k, v in genome.items()
    }
    genome["node_mask"][:H] = torch.tensor(hidden, dtype=torch.float32)
    genome["conn_mask"] = torch.as_tensor(rng.random(genome["w0"].shape) < 0.4, dtype=torch.float32)
    genome = enforce_masks(genome, n_out=OUT, n_spatial=CELLS)
    return {**genome, "w0": genome["w0"] * 3 * genome["conn_mask"]}


def _children(edit, *genomes):
    """The children of `edit(key, *genomes)` for every key, as NumPy genomes."""
    batch = torch.vmap(lambda key: edit(key, *genomes))(KEYS)
    return [{k: np.asarray(v[i]) for k, v in batch.items()} for i in range(len(KEYS))]


def _changed(genome, child):
    return {k for k in genome if not np.array_equal(genome[k], child[k])}


def _links(genome):
    return set(zip(*(x.tolist() for x in np.nonzero(np.asarray(genome["conn_mask"]) > 0.5)), strict=True))


def test_added_link_is_new_valid_and_weak():
    genome = _genome(_config())
    allowed = _links(enforce_masks({**genome, "conn_mask": torch.ones_like(genome["conn_mask"])}, OUT, CELLS))
    seen = set()
    for child in _children(lambda k, g: add_connection(k, g, 1.0, CELLS), genome):
        (new,) = _links(child) - _links(genome)
        assert _links(genome) < _links(child) and new in allowed and abs(child["w0"][new]) < 0.25
        assert _changed(genome, child) == {"conn_mask", "w0"}
        seen.add(new)
    assert len(seen) > 20
    full = {
        **genome,
        "conn_mask": enforce_masks({**genome, "conn_mask": genome["conn_mask"] + 1}, OUT, CELLS)["conn_mask"],
    }
    assert not any(_changed(full, child) for child in _children(lambda k, g: add_connection(k, g, 1.0, CELLS), full))


def test_deleted_link_leaves_no_weight_and_the_last_link_stays():
    genome = _genome(_config())
    for child in _children(lambda k, g: del_connection(k, g, 1.0), genome):
        (old,) = _links(genome) - _links(child)
        assert child["w0"][old] == 0 and _links(child) < _links(genome)
    one = torch.zeros_like(genome["conn_mask"])
    one[H, 0] = 1.0
    last = {**genome, "conn_mask": one}
    assert not any(_changed(last, child) for child in _children(lambda k, g: del_connection(k, g, 1.0), last))


def test_added_neuron_splits_one_link_and_starts_fresh():
    """The unused slot holds drifted genes, so each one must be reset. The new path keeps the strength of the link."""
    config = _config()
    genome = _genome(config)
    genome["w0"][:, ::2] *= 0.1  # weights on both sides of 1, where the gain floor ends
    n_in, slot = GrowingBrain(config).n_in, 1
    gains = set()
    for child in _children(lambda k, g: add_neuron(k, g, 1.0, OUT), genome):
        ((dst, src),) = _links(genome) - _links(child)
        assert _links(child) - _links(genome) == {(slot, src), (dst, n_in + slot)}
        assert child["w0"][dst, src] == 0
        w_in, w_out, old = child["w0"][slot, src], child["w0"][dst, n_in + slot], float(genome["w0"][dst, src])
        np.testing.assert_allclose(w_in * w_out, np.clip(old, -16, 16), rtol=1e-5)
        assert w_in == pytest.approx(max(0.25, abs(old) / 4)) and abs(w_out) <= 4
        gains.add(float(w_in))
        expected = dict.fromkeys(NODE_GENES + HORMONE_NODE_GENES, 0.0)
        expected |= dict(node_mask=1.0, oja=0.1, log_unit=np.log(0.25))
        for name, value in expected.items():
            np.testing.assert_allclose(child[name][..., slot], value, rtol=1e-6, err_msg=name)
            others = np.delete(np.arange(H + OUT), slot)
            np.testing.assert_array_equal(child[name][..., others], genome[name][..., others], err_msg=name)
        layers = genome["layer_w"].clone()
        layers[:, slot], layers[:, :, slot] = 0.0, 0.0
        layers[:, slot, slot] = 1.0
        np.testing.assert_array_equal(child["layer_w"], layers)
        assert _changed(genome, child) == {*expected, "conn_mask", "w0", "layer_w"}
    assert 0.25 in gains and len(gains) > 1
    full = _genome(config, hidden=(1, 1, 1, 1))
    assert not any(_changed(full, child) for child in _children(lambda k, g: add_neuron(k, g, 1.0, OUT), full))


def test_deleted_neuron_takes_all_its_links():
    config = _config()
    genome, n_in = _genome(config), GrowingBrain(config).n_in
    for child in _children(lambda k, g: del_neuron(k, g, 1.0, OUT), genome):
        (gone,) = np.nonzero(np.asarray(genome["node_mask"]) != child["node_mask"])[0]
        assert gone in (0, 2)
        assert _links(child) == {(i, j) for i, j in _links(genome) if i != gone and j != n_in + gone}
        np.testing.assert_array_equal(child["w0"], np.asarray(genome["w0"]) * child["conn_mask"])
    # The only path runs through neuron 0, so deleting it would leave a brain without links.
    links = torch.zeros_like(genome["conn_mask"])
    links[0, 0] = links[H, n_in] = 1.0
    chain = {**genome, "conn_mask": links, "node_mask": updated(genome["node_mask"], 2, 0.0)}
    assert not any(_changed(chain, child) for child in _children(lambda k, g: del_neuron(k, g, 1.0, OUT), chain))


def test_added_retina_channel_starts_fresh_with_one_link():
    genome = _genome(_config())
    for child in _children(lambda k, g: add_retina_channel(k, g, 1.0, CELLS), genome):
        ((dst, src),) = _links(child) - _links(genome)
        assert src < CELLS * CHANNELS and src % CHANNELS == 2 and genome["node_mask"][dst] == 1
        assert child["ret_mask"].tolist() == [1, 1, 1]
        fresh = child["ret_log_eta"][2], child["ret_logit_trace"][2], child["ret_log_decay"][2]
        np.testing.assert_allclose(fresh, [np.log(0.2), -2.0, np.log(0.005)], rtol=1e-6)
        for name in ("ret_w0", "ret_a", "ret_b"):
            assert (child[name][..., 2] != np.asarray(genome[name][..., 2])).all()
        for name in (name for name in genome if name.startswith("ret_")):
            np.testing.assert_array_equal(child[name][..., :2], genome[name][..., :2])
    full = {**genome, "ret_mask": torch.ones(CHANNELS)}
    assert not any(_changed(full, c) for c in _children(lambda k, g: add_retina_channel(k, g, 1.0, CELLS), full))


def test_only_an_unused_retina_channel_is_deleted():
    genome = _genome(_config())

    def after_delete(channels, wired):
        """The masks that remain when channel 1 may be deleted, given which channels have links."""
        used = torch.as_tensor(wired, dtype=torch.float32).repeat(CELLS)
        conn = genome["conn_mask"].clone()
        conn[:, : CELLS * CHANNELS] = used
        now = {**genome, "conn_mask": conn, "ret_mask": torch.as_tensor(channels, dtype=torch.float32)}
        return {
            tuple(c["ret_mask"].tolist()) for c in _children(lambda k, g: del_retina_channel(k, g, 1.0, CELLS), now)
        }

    assert after_delete([1, 1, 0], wired=[1, 0, 0]) == {(1, 0, 0)}
    assert after_delete([1, 1, 0], wired=[1, 1, 0]) == {(1, 1, 0)}
    assert after_delete([0, 1, 0], wired=[0, 0, 0]) == {(0, 1, 0)}


@pytest.mark.parametrize("edit", ["add_conn", "del_conn", "add_neuron", "del_neuron", "add_retina", "del_retina"])
def test_each_mutation_rate_controls_its_own_edit(edit):
    rates = {
        f"mut_{name}": 0.0 for name in ("add_conn", "del_conn", "add_neuron", "del_neuron", "add_retina", "del_retina")
    }
    config = _config(**{**rates, f"mut_{edit}": 1.0})
    genome = _genome(config)
    # Channel 1 has no links, so that it can be deleted.
    genome["conn_mask"][:, 1 : CELLS * CHANNELS : CHANNELS] = 0.0
    genome["w0"] = genome["w0"] * genome["conn_mask"]
    mutate = growing_mutator(config)

    def sizes(g):
        return tuple(int(np.sum(np.asarray(g[k]))) for k in ("conn_mask", "node_mask", "ret_mask"))

    links, nodes, channels = sizes(genome)
    expected = {
        "add_conn": (links + 1, nodes, channels),
        "del_conn": (links - 1, nodes, channels),
        "add_neuron": (links + 1, nodes + 1, channels),
        "add_retina": (links + 1, nodes, channels + 1),
        "del_retina": (links, nodes, channels - 1),
    }
    for child in _children(lambda k, g: mutate(k, g, 0.0), genome):
        if edit == "del_neuron":
            assert sizes(child)[1:] == (nodes - 1, channels)
        else:
            assert sizes(child) == expected[edit]


def test_noise_reaches_every_continuous_gene_but_not_masks_depth_or_unused_weights():
    config = _config(**{f"mut_{a}_{b}": 0.0 for a in ("add", "del") for b in ("conn", "neuron", "retina")})
    genome, mutate = _genome(config), growing_mutator(config)
    shifts = {k: [] for k in genome}
    for child in _children(lambda k, g: mutate(k, g, 0.05), genome):
        assert _changed(genome, child) == set(genome) - FIXED_GENES
        assert not child["w0"][child["conn_mask"] < 0.5].any()
        for k in genome:
            shifts[k].append(np.ravel(child[k] - np.asarray(genome[k]))[0])
    assert np.std(shifts["log_eta"]) == pytest.approx(0.05, rel=0.4)
    assert abs(np.corrcoef(shifts["log_eta"], shifts["log_decay"])[0, 1]) < 0.6  # genes do not share their noise


@pytest.mark.parametrize("edit", ["add", "del"])
def test_wide_brains_get_one_edit_per_64_neurons(edit):
    """At 160 active neurons and rate 0.5, the expected number of edits is 0.5 + 0.5 + 0.25."""
    rates = dict(mut_add_conn=0.0, mut_del_conn=0.0, mut_add_neuron=0.0, mut_del_neuron=0.0)
    config = matter_brain_config(hidden_max=192, hormones=0, init_conns=60, **{**rates, f"mut_{edit}_conn": 0.5})
    genome = GrowingBrain(config).init(randomness.key(1), None, None)
    genome["node_mask"][:160] = 1.0
    mutate = growing_mutator(config, scale_connections=True)
    sizes = torch.vmap(lambda k: network_size(mutate(k, genome, 0.0))[0], chunk_size=20)(
        randomness.split(randomness.key(2), 200)
    )
    edits = np.abs(np.asarray(sizes) - 60)
    # Three separate draws: one shared draw would never give exactly one edit.
    assert np.mean(edits) == pytest.approx(1.25, abs=0.15) and np.mean(edits == 1) > 0.25


def _parents(config):
    """Two parents with the same wiring whose genes are all 1 or all 2, so that each gene shows where it came from."""
    genome = _genome(config, hidden=(1, 1, 1, 1))
    genome["conn_mask"][H:, -OUT:] = 1.0  # every link between two outputs
    fixed = {k: genome[k] for k in FIXED_GENES}
    one = {k: torch.ones_like(v) for k, v in genome.items()} | fixed
    two = {k: 2 * torch.ones_like(v) for k, v in genome.items()} | fixed
    return one, two


def test_crossover_takes_each_neuron_whole():
    config = _config()
    n_in = GrowingBrain(config).n_in
    one, two = _parents(config)
    links = np.asarray(one["conn_mask"]) > 0.5
    children = _children(growing_crosser(config), one, two)
    for child in children:
        assert child["layer_count"] == config.residual_layers
        source = child["retain"]
        for name in set(NODE_GENES + HORMONE_NODE_GENES) - {"node_mask"}:
            np.testing.assert_array_equal(child[name], np.broadcast_to(source, child[name].shape), err_msg=name)
        incoming = np.broadcast_to(source[:, None], links.shape)
        np.testing.assert_array_equal(child["w0"][:H][links[:H]], incoming[:H][links[:H]])
        between = links[H:, n_in + H :]
        np.testing.assert_array_equal(child["w0"][H:, n_in + H :][between], incoming[H:, n_in + H :][between])
        outgoing = np.broadcast_to(source[:H], (OUT, H))
        from_hidden = links[H:, n_in : n_in + H]
        np.testing.assert_array_equal(child["w0"][H:, n_in : n_in + H][from_hidden], outgoing[from_hidden])
    # Every neuron, channel gene and scalar comes from both parents over the children, and scalars mix.
    for name in set(one) - FIXED_GENES - {"w0"}:
        mean = np.mean([child[name] for child in children], axis=0)
        assert (mean > 1).all() and (mean < 2).all(), name
    assert any(child["log_eta"] != child["log_decay"] for child in children)


def test_crossover_keeps_retina_genes_of_a_channel_together():
    """Each channel has its own learning genes, which must follow the filter and the mask of that channel."""
    config = _config()
    one, two = _parents(config)
    two["ret_mask"] = torch.ones(CHANNELS)
    names = [name for name in one if name.startswith("ret_")]
    assert len(names) == 7
    seen = set()
    for child in _children(growing_crosser(config), one, two):
        source = two if child["ret_w0"][0, 0] == 2 else one
        seen.add(source is two)
        for name in names:
            np.testing.assert_array_equal(child[name], source[name], err_msg=name)
    assert seen == {False, True}


def test_crossover_child_has_no_weight_without_a_link():
    """The parents share most links. A hidden neuron that only one parent has can leave links without an end."""
    config = _config()
    one, two = _genome(config, seed=1), _genome(config, seed=1, hidden=(1, 0, 0, 0))
    into, source = 0, GrowingBrain(config).n_in + 2
    one["conn_mask"][into, source] = one["w0"][into, source] = 1.0
    lost = 0
    for child in _children(growing_crosser(config), one, two):
        valid = enforce_masks(tree_map(torch.as_tensor, child), OUT, CELLS)
        np.testing.assert_array_equal(child["conn_mask"], valid["conn_mask"])
        assert not child["w0"][child["conn_mask"] < 0.5].any()
        lost += child["node_mask"][2] == 0
    assert 0 < lost < len(KEYS)


def test_widening_moves_every_gene_of_the_outputs():
    config, wide = _config(), _config(hidden_max=H + 2, scalar_inputs=5, n_outputs=OUT + 1)
    genome = _genome(config)
    child = upgrade_genome_io(genome, config, wide, randomness.key(0))
    n_in = GrowingBrain(config).n_in
    nodes = np.r_[0:H, H + 2 : H + 2 + OUT]
    sources = np.r_[0:n_in, n_in + 2 + nodes]
    assert set(child) == set(genome)
    for name, gene in genome.items():
        if name in NODE_GENES + HORMONE_NODE_GENES:
            np.testing.assert_array_equal(child[name][..., nodes], gene, err_msg=name)
            new = np.delete(np.asarray(child[name]), nodes, axis=-1)
            assert new[..., -1].all() if name == "node_mask" else not new.any(), name
        elif name in ("w0", "conn_mask"):
            np.testing.assert_array_equal(child[name][np.ix_(nodes, sources)], gene, err_msg=name)
            assert np.count_nonzero(child[name]) == np.count_nonzero(gene)
        elif name == "layer_w":
            np.testing.assert_array_equal(child[name][:, nodes[:, None], nodes], gene, err_msg=name)
        else:
            np.testing.assert_array_equal(child[name], gene, err_msg=name)


def test_widening_a_packed_list_gives_the_list_of_the_wide_genome():
    config = _config(synapse_slots=64)
    wide = _config(synapse_slots=96, hidden_max=H + 2, scalar_inputs=5, n_outputs=OUT + 1)
    genome, key = _genome(config), randomness.key(0)
    packed = upgrade_genome_io(GrowingBrain(config).prepare(genome), config, wide, key)["syn"]
    expected = GrowingBrain(wide).prepare(upgrade_genome_io(genome, config, wide, key))["syn"]
    on = np.asarray(expected["on"])
    np.testing.assert_array_equal(packed["on"], on)
    for name in ("src", "dst", "level0"):
        np.testing.assert_array_equal(packed[name][on], expected[name][on], err_msg=name)


PLAIN_RETINA = dict(retina_evolve=False)
SALIENCE = dict(spatial_cells=54, spatial_channels=10, salience_far_heads=1, salience_near_heads=1, **PLAIN_RETINA)


@pytest.mark.parametrize(
    ("base", "change", "message"),
    [
        ({}, dict(hidden_max=H - 1), "h_max shrinks"),
        ({}, dict(scalar_inputs=2), "n_in shrinks"),
        ({}, dict(n_outputs=OUT - 1), "n_out shrinks"),
        ({}, dict(spatial_cells=CELLS + 1), "another spatial_cells"),
        ({}, dict(retina_out_channels=CHANNELS + 1), "another retina_out_channels"),
        (PLAIN_RETINA, dict(retina=False), "another retina$"),
        (PLAIN_RETINA, dict(spatial_channels=5), "another spatial_channels"),
        (SALIENCE, dict(salience_far_heads=2), "another salience_far_heads"),
        (SALIENCE, dict(salience_near_heads=2), "another salience_near_heads"),
        (SALIENCE, dict(salience_far_rays=False), "another salience_far_rays"),
    ],
)
def test_widening_refuses_layouts_that_would_rewire_the_senses(base, change, message):
    """More sight inputs would push the scalar senses to later columns, so old links would read the wrong sense."""
    config = _config(**base)
    with pytest.raises(ValueError, match=message):
        upgrade_genome_io(_genome(config), config, _config(**{**base, **change}), randomness.key(0))


def test_nested_leaves_empty_files_and_populations(tmp_path):
    config = _config(residual_layers=0)
    nested = {"w0": np.ones(2), "syn": {"src": np.arange(3), "dst": np.arange(4)}}
    loaded = load_genome(save_genome(tmp_path / "nested.npz", nested, config))[0]
    tree_map(np.testing.assert_array_equal, loaded, nested)
    (tmp_path / "empty.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="corrupt genome file"):
        load_genome(tmp_path / "empty.npz")
    path = save_genome(tmp_path / "population.npz", nested, config, {"kind": "population"})
    with pytest.raises(ValueError, match="population"):
        load_genome(path)


def test_masks_and_size_count_only_links_between_active_nodes():
    config = _config()
    genome = _genome(config)
    n_in = GrowingBrain(config).n_in
    every = {
        **genome,
        "conn_mask": torch.ones_like(genome["conn_mask"]),
        "node_mask": updated(genome["node_mask"], H, 0.0),
    }
    valid = enforce_masks(every, OUT, CELLS)
    active = np.r_[0, 2, H : H + OUT]
    channels = np.arange(CELLS * CHANNELS)
    sources = np.r_[channels[channels % CHANNELS < 2], CELLS * CHANNELS : n_in, n_in + active]
    assert _links(valid) == {(i, j) for i in active.tolist() for j in sources.tolist()}
    stray = {**valid, "conn_mask": torch.ones_like(valid["conn_mask"])}
    assert [int(x) for x in network_size(stray, OUT)] == [len(active) * (n_in + len(active)), 2]


@pytest.mark.parametrize(
    "bad",
    [
        dict(synapse_levels=128, lifetime_rigl=False),
        dict(synapse_slots=8, lifetime_rigl=False),
        dict(synapse_levels=3, predictive=True, lifetime_rigl=False),
        dict(synapse_levels=3, lifetime_rigl=True),
        dict(retina_evolve=True),
        dict(retina=True, retina_evolve=True, retina_init_channels=3),
        dict(mut_add_conn=float("nan")),
        dict(mut_del_conn=float("inf")),
    ],
)
def test_config_refuses_settings_that_do_not_work_together(bad):
    with pytest.raises(ValueError):
        BrainConfig(**bad)
