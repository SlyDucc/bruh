"""Check the ADR 0026 selection rules: rank scores, the elite fitness memory, placement, and the default mode."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population, evolve_with_elites
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.evolution.selection import (
    DEFAULT_LCB_WEIGHT,
    MIN_CANDIDATE_SCORES,
    MIN_FORAGING_FOOD,
    GenerationSelection,
    MemorySelection,
    finalist_fitness,
    foraging_rank_inputs,
    make_selection,
    rank_scores,
    top_genomes,
)
from evolutionary_neural_networks.scenarios.runner.stage_runner import CheckpointOutcome, RunOptions, run_stage_loop


def test_rank_scores_scale_each_seed_to_zero_one():
    """A rich seed counts as much as a poor seed: only the order in each seed matters."""
    poor = [0.0, 1.0, 2.0, 3.0]
    rich = [3000.0, 2000.0, 1000.0, 0.0]
    np.testing.assert_allclose(rank_scores(np.array([poor])), [0, 1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(rank_scores(np.array([poor, rich])), [0.5, 0.5, 0.5, 0.5])


def test_rank_scores_give_ties_the_mean_rank():
    scores = rank_scores(np.array([[5.0, 1.0, 5.0, 9.0], [2.0, 2.0, 2.0, 2.0]], np.float32))
    np.testing.assert_allclose(scores, [(1.5 + 1.5) / 6, (0 + 1.5) / 6, (1.5 + 1.5) / 6, (3 + 1.5) / 6])
    np.testing.assert_allclose(rank_scores(np.zeros((3, 1))), [0.5])
    with pytest.raises(ValueError, match="seeds, pop"):
        rank_scores(np.zeros(4))


def test_foraging_rank_inputs_prevent_zero_food_passive_survival_from_outranking_foragers():
    """Zero-food agents (including float32 energy-cost drift < 1e-2) tie at 0.0 instead of winning via survival."""
    food = np.array([[0.0, 1e-4, 0.0, 20.0], [0.0, 5e-5, 40.0, 0.0]], dtype=np.float32)
    alive = np.array([[425.0, 425.0, 192.0, 220.0], [425.0, 425.0, 250.0, 192.0]], dtype=np.float32)
    gated = foraging_rank_inputs(food, alive, survival_weight=0.05)
    assert gated[0, 0] == 0.0 and gated[0, 1] == 0.0 and gated[0, 2] == 0.0
    assert gated[0, 3] == pytest.approx(20.0 + 0.05 * 220.0)
    ranks = rank_scores(gated)
    # Frozen statues (0, 1) tie below both intermittent foragers (2, 3), even though statues lived twice as long.
    assert ranks[0] == pytest.approx(ranks[1])
    assert ranks[2] > ranks[0] and ranks[3] > ranks[0]
    assert MIN_FORAGING_FOOD == 1e-2


def test_memory_keeps_elite_scores_across_three_generations():
    """An elite adds each score to its memory, a child starts empty, and one lucky score does not hold a place."""
    memory = MemorySelection(elites=2, lcb_weight=0.0)
    means, row = memory.observe([0.9, 0.1, 0.8, 0.2])
    np.testing.assert_allclose(means, [0.9, 0.1, 0.8, 0.2])
    assert row == {"elite_scores_mean": 1.0, "elite_age_max": 1}
    memory.advance(memory.elite_order(means))  # genomes 0 and 2 move to slots 0 and 1

    # Slot 0 has an unlucky generation, and the child in slot 3 has a lucky one.
    means, row = memory.observe([0.3, 0.7, 0.0, 1.0])
    np.testing.assert_allclose(means, [0.6, 0.75, 0.0, 1.0])
    assert row == {"elite_scores_mean": 1.5, "elite_age_max": 2}
    order = memory.elite_order(means)
    np.testing.assert_array_equal(order, [3, 1])
    memory.advance(order)  # the lucky child and the two-score elite stay

    means, row = memory.observe([0.0, 0.9, 0.5, 0.5])
    np.testing.assert_allclose(means, [0.5, (0.8 + 0.7 + 0.9) / 3, 0.5, 0.5])
    assert row == {"elite_scores_mean": 2.5, "elite_age_max": 3}
    np.testing.assert_array_equal(memory.elite_order(means), [1, 0])
    with pytest.raises(ValueError, match="shape"):
        memory.observe([0.0, 1.0])


def test_memory_lcb_protects_proven_elites_from_one_score_lucky_children():
    """#253: default LCB penalizes 1-score children so a proven elite is not evicted by a marginal lucky score."""
    assert DEFAULT_LCB_WEIGHT == 0.15
    memory = MemorySelection(elites=2)
    vals, _ = memory.observe([0.85, 0.80, 0.10, 0.10])
    memory.advance(memory.elite_order(vals))
    vals, _ = memory.observe([0.85, 0.80, 0.10, 0.10])
    memory.advance(memory.elite_order(vals))
    # Gen 2: elites (slots 0, 1) now have 3 scores at means 0.85 and 0.80.
    # Child 2 scores 0.86 (barely above elite 0's mean -> LCB 0.71 < elite 1's LCB 0.713 -> blocked).
    # Child 3 scores 0.95 (strong -> LCB 0.80 > elite 0's LCB 0.763 -> enters elites!).
    vals, _ = memory.observe([0.85, 0.80, 0.86, 0.95])
    order = memory.elite_order(vals)
    np.testing.assert_array_equal(order, [3, 0])
    idx, row, _ident = memory.candidate(vals)
    assert idx == 0  # proven 3-score elite is still chosen as checkpoint candidate
    assert row == {"candidate_score_mean": pytest.approx(0.85), "candidate_score_count": 3}
    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="lcb_weight"):
            MemorySelection(elites=2, lcb_weight=bad)


@pytest.mark.parametrize(("seeds", "empty_gens"), [(4, 36), (8, 2), (8, 10)])
def test_empty_zero_food_generations_do_not_protect_elites_against_first_forager(seeds, empty_gens):
    """PR #283 P2: all-tied empty generations do not accumulate LCB credit against the first forager."""
    pop, elites = 64, 8
    memory = MemorySelection(elites=elites, lcb_weight=0.15)
    empty_food = np.zeros((seeds, pop), dtype=np.float32)
    alive = np.full((seeds, pop), 425.0, dtype=np.float32)
    for _ in range(empty_gens):
        scores = rank_scores(foraging_rank_inputs(empty_food, alive, survival_weight=0.05))
        vals, row = memory.observe(scores)
        assert row == {"elite_scores_mean": 0.0, "elite_age_max": 0}
        memory.advance(memory.elite_order(vals))
    first_food = np.zeros((seeds, pop), dtype=np.float32)
    first_food[0, elites] = 20.0  # child 8 is the sole forager on one seed
    scores = rank_scores(foraging_rank_inputs(first_food, alive, survival_weight=0.05))
    vals, row = memory.observe(scores)
    kept = memory.elite_order(vals)
    assert kept[0] == elites and elites in kept
    assert row == {"elite_scores_mean": 1.0, "elite_age_max": 1}


def test_empty_generation_does_not_dilute_or_inflate_proven_elite():
    """An all-tied generation after informative generations preserves proven elite counts and means."""
    memory = MemorySelection(elites=2, lcb_weight=0.15)
    for _ in range(3):
        vals, _ = memory.observe([0.9, 0.8, 0.2, 0.1])
        memory.advance(memory.elite_order(vals))
    vals, row = memory.observe([0.5, 0.5, 0.5, 0.5])
    assert row == {"elite_scores_mean": 3.0, "elite_age_max": 3}
    idx, cand_row, _ = memory.candidate(vals)
    assert idx == 0 and cand_row == {"candidate_score_mean": pytest.approx(0.9), "candidate_score_count": 3}


def test_candidate_is_the_best_elite_with_three_scores_when_one_exists():
    """ADR 0026 rule 4: a lucky child leads the means, but the candidate is the best elite with a full memory."""
    assert MIN_CANDIDATE_SCORES == 3
    memory = MemorySelection(elites=3, lcb_weight=0.0)
    means, _row = memory.observe([0.6, 0.5, 0.4, 0.1, 0.0])
    index, row, first_id = memory.candidate(means)
    assert index == 0 and row == {"candidate_score_mean": pytest.approx(0.6), "candidate_score_count": 1}
    memory.advance(memory.elite_order(means))
    means, _row = memory.observe([0.6, 0.5, 0.4, 1.0, 0.0])
    index, _row, child_id = memory.candidate(means)
    assert index == 3 and child_id != first_id  # no elite has three scores: the child with one score of 1.0 leads
    memory.advance(np.array([0, 1, 2]))
    means, _row = memory.observe([0.6, 0.8, 0.0, 1.0, 0.9])
    np.testing.assert_array_equal(memory.elite_order(means), [3, 4, 0])
    index, row, identity = memory.candidate(means)  # genome 1 also has three scores, but is not an elite
    assert index == 0 and row == {"candidate_score_mean": pytest.approx(0.6), "candidate_score_count": 3}
    assert identity == first_id  # the same genome as in the first generation
    assert GenerationSelection().candidate(np.array([0.2, 0.9, 0.9])) == (1, {}, None)


def test_memory_elite_order_matches_the_evolve_step_on_ties():
    """`elite_order` names the genomes `evolve_with_elites` keeps, so the memory follows the right genomes."""
    means = np.array([0.5, 0.75, 0.5, 0.75, 0.25, 0.5], np.float32)
    genomes = {"w": np.arange(6, dtype=np.float32)}
    _next, kept = evolve_with_elites(genomes, means, jax.random.PRNGKey(0), elites=4, mut_std=0.1)
    np.testing.assert_array_equal(MemorySelection(elites=4).elite_order(means), np.asarray(kept))
    np.testing.assert_array_equal(kept, [1, 3, 0, 2])


def test_make_selection_modes():
    assert isinstance(make_selection("generation", 2), GenerationSelection)
    assert isinstance(make_selection("memory", 2), MemorySelection)
    with pytest.raises(ValueError, match="unknown selection mode"):
        make_selection("best", 2)


def test_placement_is_a_fixed_permutation_for_a_run_seed_and_generation():
    order = population_order(run_seed=7, gen=3, pop=16)
    np.testing.assert_array_equal(order, population_order(7, 3, 16))
    np.testing.assert_array_equal(np.sort(order), np.arange(16))
    assert not np.array_equal(order, population_order(7, 4, 16))
    assert not np.array_equal(order, population_order(8, 3, 16))
    np.testing.assert_array_equal(order, [9, 12, 1, 4, 11, 15, 6, 2, 14, 10, 7, 0, 8, 3, 5, 13])

    slots = slot_order(run_seed=7, gen=3, world_seed=21, agents=8)
    np.testing.assert_array_equal(slots, slot_order(7, 3, 21, 8))
    np.testing.assert_array_equal(np.sort(slots), np.arange(8))
    assert not np.array_equal(slots, slot_order(7, 3, 22, 8))
    assert not np.array_equal(slots, order[:8])


def test_placement_accepts_a_negative_run_seed():
    """NumPy rejects negative seed words, so placement maps a negative `--seed` to its 64-bit pattern."""
    order = population_order(run_seed=-5, gen=2, pop=16)
    np.testing.assert_array_equal(np.sort(order), np.arange(16))
    np.testing.assert_array_equal(order, population_order(-5, 2, 16))
    assert not np.array_equal(order, population_order(5, 2, 16))
    assert not np.array_equal(order, population_order(-6, 2, 16))
    np.testing.assert_array_equal(np.sort(slot_order(-5, 2, 9, 8)), np.arange(8))


def test_memory_rejects_raw_fitness():
    """A stage that returns raw fitness cannot run in the memory mode without an error."""
    memory = MemorySelection(elites=2)
    for raw in ([0.5, 1.5, 0.0], [0.5, -0.1, 0.0], [0.5, np.nan, 0.0]):
        with pytest.raises(ValueError, match="rank scores from 0 to 1"):
            memory.observe(raw)
    with pytest.raises(ValueError, match="rank scores from 0 to 1"):
        _run_loop("memory", [[525.0, 2115.0, 3.0, 4.0]])


def test_restore_order_returns_results_to_population_order():
    order = population_order(1, 0, 6)
    genome_ids = np.arange(6) * 10
    placed = np.stack([genome_ids[order], genome_ids[order] + 1])
    np.testing.assert_array_equal(restore_order(placed, order), [genome_ids, genome_ids + 1])


def _legacy_evolve_population(genomes, fitness, key, elites, mut_std):
    """The evolve step as it was before ADR 0026, kept here to pin the default results."""
    order = jnp.argsort(-jnp.asarray(fitness), stable=True)
    elite_pop = jax.tree.map(lambda x: x[order[:elites]], genomes)
    n_kids = len(fitness) - elites
    pick_key, mut_key = jax.random.split(key, 2)
    parent_pop = jax.tree.map(lambda x: x[jax.random.randint(pick_key, (n_kids,), 0, elites)], elite_pop)

    def mutate(rng, params):
        leaves, treedef = jax.tree.flatten(params)
        keys = jax.random.split(rng, len(leaves))
        return jax.tree.unflatten(
            treedef, [x + jax.random.normal(k, x.shape) * mut_std for x, k in zip(leaves, keys, strict=True)]
        )

    kids = jax.vmap(mutate)(jax.random.split(mut_key, n_kids), parent_pop)
    return jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), elite_pop, kids)


def test_default_evolve_step_gives_the_same_population_as_before():
    rng = np.random.default_rng(3)
    genomes = {"w": rng.normal(size=(8, 4)).astype(np.float32), "b": rng.normal(size=(8,)).astype(np.float32)}
    fitness = jnp.asarray([0.0, 10.0, 2.0, 9.0, 2.0, 3.0, 4.0, 5.0], jnp.float32)
    key = jax.random.PRNGKey(11)
    expected = _legacy_evolve_population(genomes, fitness, key, 3, 0.05)
    with_elites, kept = evolve_with_elites(genomes, fitness, key, 3, 0.05)
    for got in (evolve_population(genomes, fitness, key, 3, 0.05), with_elites):
        for leaf in ("w", "b"):
            np.testing.assert_array_equal(np.asarray(got[leaf]), np.asarray(expected[leaf]))
    np.testing.assert_array_equal(kept, [1, 3, 7])


class _Recorder:
    """A result writer that keeps the history rows in memory."""

    def __init__(self):
        self.rows = []

    def reserve(self):
        pass

    def append_row(self, row):
        self.rows.append(row)

    def save_checkpoint(self, genome, config, metadata):
        pass

    def save_final(self, *args):
        pass

    def write_summary(self, summary, config):
        pass


def _run_loop(selection: str, scores_by_gen):
    """Run the stage loop on four one-value genomes; return the rows and the genome tags seen in each generation.

    The fake evaluation reports the tag of the candidate as `eval_tag`.
    """
    seen = []

    def train_step(gen, genomes):
        seen.append(np.asarray(genomes["tag"]).tolist())
        return np.asarray(scores_by_gen[gen], np.float32), {}

    writer = _Recorder()
    options = {} if selection is None else {"selection": selection, "lcb_weight": 0.0}
    run_stage_loop(
        args=RunOptions(seed=0, gens=len(scores_by_gen), eval_every=1, elites=2, mut_std=0.0, **options),
        brain_cfg=matter_brain_config(),
        mutate_fn=lambda key, genome, std: {**genome, "tag": genome["tag"] + 100.0},
        genomes={"tag": np.arange(4, dtype=np.float32), "node_mask": np.ones((4, 2)), "conn_mask": np.ones((4, 2, 3))},
        writer=writer,
        started=time.perf_counter(),
        train_step=train_step,
        evaluate_best=lambda gen, best, _g: CheckpointOutcome(
            {"eval_tag": float(best["tag"]), "eval_gen": gen}, (0,), None, {}, timings={"eval_run_gen": gen}
        ),
        format_row=lambda row: "",
        h_max=1,
        n_out=1,
    )
    return writer.rows, seen


SCORES = [[0.9, 0.1, 0.8, 0.2], [0.3, 0.0, 0.5, 0.4], [0.0, 0.9, 0.5, 0.5]]


def test_default_loop_selects_on_each_generation_alone_and_adds_no_fields():
    """Genome 0 scores 0.9 then 0.3, and the two children score more than 0.3, so the default mode drops it."""
    rows, seen = _run_loop(None, SCORES)
    assert seen[1][:2] == [0.0, 2.0]
    assert seen[2][:2] == seen[1][2:] and min(seen[1][2:]) >= 100
    assert all("elite_age_max" not in row and "elite_scores_mean" not in row for row in rows)
    assert _run_loop("generation", SCORES)[1] == seen


def test_memory_loop_keeps_the_elite_with_the_best_mean():
    """The memory mode keeps genome 0 for its mean of 0.6, where the default mode drops it."""
    rows, seen = _run_loop("memory", SCORES)
    assert seen[1][:2] == [0.0, 2.0]
    assert seen[2][:2] == [0.0, seen[1][2]]
    assert 0.0 not in seen[2][2:]
    assert [row["elite_age_max"] for row in rows] == [1, 2, 2]
    assert [row["elite_scores_mean"] for row in rows] == [1.0, 1.5, 1.5]


def test_loop_candidate_follows_the_selection_mode():
    """The default candidate has the best fitness of the generation; the memory candidate has the best mean."""
    default_rows, default_seen = _run_loop("generation", SCORES)
    assert [row["eval_tag"] for row in default_rows] == [0.0, default_seen[1][2], default_seen[2][1]]
    assert all("candidate_score_mean" not in row for row in default_rows)
    rows, seen = _run_loop("memory", SCORES)
    assert [row["eval_tag"] for row in rows] == [0.0, 0.0, seen[2][1]]
    assert [row["candidate_score_count"] for row in rows] == [1, 2, 2]
    assert [row["candidate_score_mean"] for row in rows] == pytest.approx([0.9, 0.6, 0.7])


def test_unchanged_candidate_keeps_its_evaluation_only_in_the_memory_mode():
    """Genome 0 is the memory candidate in generations 0 and 1, so generation 1 reuses the evaluation of 0."""
    rows, _seen = _run_loop("memory", SCORES)
    assert [row["eval_gen"] for row in rows] == [0, 0, 2]
    steady = [[0.9, 0.1, 0.8, 0.2]] * 3  # slot 0 leads every generation in both modes
    assert [row["eval_gen"] for row in _run_loop("memory", steady)[0]] == [0, 0, 0]
    assert [row["eval_gen"] for row in _run_loop("generation", steady)[0]] == [0, 1, 2]


def test_run_times_of_an_evaluation_appear_only_in_the_row_that_ran_it():
    """A reused evaluation keeps its scores in the row but does not repeat the run times of an earlier generation."""
    rows, _seen = _run_loop("memory", SCORES)
    assert [row.get("eval_run_gen") for row in rows] == [0, None, 2]


def test_top_genomes_match_the_elites_of_evolution():
    scores = np.array([1.0, 3.0, 2.0, 3.0, 0.0], np.float32)
    assert top_genomes(scores, 3).tolist() == [1, 3, 2]
    _, elites = evolve_with_elites({"w": jnp.zeros((5, 1))}, scores, jax.random.PRNGKey(0), 3, 0.0)
    assert elites.tolist() == [1, 3, 2]


def test_finalists_pool_every_world_equally_and_outrank_the_rest():
    """Genome 0 leads on 2 lucky worlds. It drops to the worst finalist, and still beats genome 3 at its old score."""
    first = np.array([9.0, 6.0, 5.0, 4.0])
    finalists = np.array([2, 0, 1])
    fitness = finalist_fitness(first, np.array([5.0, -1.0, 6.0]), finalists, (2, 8))
    np.testing.assert_allclose(fitness[:3], [1.0, 6.0, 5.0])
    assert fitness[3] < fitness[0] and np.isfinite(fitness).all()
    assert top_genomes(fitness, 3).tolist() == [1, 2, 0]


def test_zero_score_finalist_still_outranks_a_genome_that_did_not_advance():
    """Genome 1 wins screening, then loses the same amount on the extra world."""
    scores = finalist_fitness(np.array([0.0, 0.5]), np.array([-0.5]), np.array([1]), (1, 1))
    _, kept = evolve_with_elites({"w": jnp.zeros((2, 1))}, scores, jax.random.PRNGKey(0), 1, 0.0)
    assert kept.tolist() == [1]
