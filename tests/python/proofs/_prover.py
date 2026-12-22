"""Ask Z3 for a counterexample and report a proof only when none exists (ADR 0027)."""

from itertools import combinations

import z3

# A busy machine needs more time than a fast one. The limit only stops a proof that has stalled.
TIMEOUT_MS = 120_000


def _solver() -> z3.Solver:
    solver = z3.Then("simplify", "solve-eqs", "bit-blast", "aig", "sat").solver()
    solver.set("timeout", TIMEOUT_MS)
    return solver


def _smt() -> z3.Solver:
    """Return the solver for terms with unknown float functions, which plain bits cannot express."""
    solver = z3.SolverFor("QF_UFBV")
    solver.set("timeout", TIMEOUT_MS)
    return solver


def counterexample(claims, *assumptions, floats: bool = False) -> z3.ModelRef | None:
    """Return an input that breaks a claim, or None when every claim is proved.

    The assumptions must admit an input, because a contradiction would prove anything. A timeout raises: it is no proof.
    """
    make = _smt if floats else _solver
    legal = make()
    legal.add(*assumptions)
    assert legal.check() == z3.sat, "the assumptions admit no input"
    for number, claim in enumerate(claims):
        solver = make()
        solver.add(*assumptions, z3.Not(claim))
        result = solver.check()
        if result == z3.sat:
            return solver.model()
        assert result == z3.unsat, f"claim {number} is undecided: {solver.reason_unknown()[:80]}"
    return None


def permutation(sources) -> list:
    """Claim that each cell takes its content from a different valid cell, so nothing is lost or copied."""
    size = z3.BitVecVal(len(sources), sources[0].size())
    return [
        z3.And(*(z3.ULT(source, size) for source in sources)),
        z3.And(*(a != b for a, b in combinations(sources, 2))),
    ]


def equal(first, second) -> list:
    return [a == b for a, b in zip(first.ravel(), second.ravel(), strict=True)]
