---
type: ADR
title: "0027: Formal verification of simulator optimizations"
description: "Proposes how to connect a proof about a model to evidence from the JAX implementation."
status: proposed
tags:
  - architecture
  - verification
  - physics
generated:
  by: human+agent
  at: "2026-12-17T06:04:00Z"
stale_after: "2027-06-17"
sources:
  - id: design
    title: "Design issue 280"
    resource: https://github.com/SlyDucc/bruh/issues/280
  - id: reference
    title: "ADR 0019: Reduce physics work in inactive regions"
    resource: docs/adr/0019-physics-work-scheduling.md
  - id: z3
    title: "Programming Z3"
    resource: https://z3prover.github.io/papers/programmingz3.html
  - id: jax
    title: "JAX indexed updates"
    resource: https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html
---

# ADR 0027: Formal verification of simulator optimizations

- **Status:** Proposed
- **Date:** 2026-12-17

## Context

[Issue 280](https://github.com/SlyDucc/bruh/issues/280) asks how to check that an optimization preserves behavior.
Consider a fluid solver that leaves every parcel in place.
It conserves every parcel and still gives the wrong answer for a circulating pipe.
[Issue 266](https://github.com/SlyDucc/bruh/issues/266) proposes stopping the search for cycles early.
The solver needs a property that detects both lost parcels and incorrect motion.

[ADR 0019](0019-physics-work-scheduling.md) calls for comparison with the full reference on the same device.
A proof about a graph cannot establish that a compiled array operation implements that graph.
A successful replay leaves other inputs open.

## Decision

Use two linked checks when claiming that an optimization preserves behavior.
Specify what the algorithm guarantees, then check how the production code implements that specification.
Start with the fluid cycle search.
The [original tests](https://github.com/SlyDucc/bruh/tree/a8505e9dcf9dd0ed1b60439cb25425c5ce059ff6/tests/python/proofs)
applied the method to rules with an exact definition.
They used the `z3-solver` development dependency and ran with the other CPU tests.

### State the claim and its limits

Record the inputs, assumptions, observable outputs and reference algorithm.
Name the evidence that supports each claim.

| Evidence | What it establishes |
| :--- | :--- |
| Example or generated test | The implementation passed the inputs that ran. Save any failing input. |
| Exhaustive check | The implementation passed every input in a stated finite domain on the tested backend. |
| Solver result | No counterexample exists in the encoded model if the solver returns `unsat` for the negated claim. |
| Proof by induction | The argument covers all sizes under its assumptions. Name the proof checker or reviewer. |

For a solver check, first show that the assumptions admit an input.
Then ask whether any legal input violates the claim.
Replay a `sat` witness against the implementation.
Treat `unknown`, a timeout or a failed translation as inconclusive.
[Programming Z3](https://z3prover.github.io/papers/programmingz3.html) describes solver results and models.

### Connect the model to the program

Map each model input and output to a field or array in the code.
State the index range, data types, boundary behavior and source of random draws.
Compare a separate reference with the compiled function on the same inputs.
Include a deliberately wrong result to show that the check detects the defect.
Keep a small failing example when the two disagree.

For numeric claims, record the precision, rounding and order of reductions.
[SMT-LIB](https://smt-lib.org/theories-FloatingPoint.shtml) defines floating-point operations with explicit rounding.
[JAX compilation](https://docs.jax.dev/en/latest/faq.html#jit-changes-the-exact-numerics-of-outputs)
can change the result of an expression.
Keep the device replay from ADR 0019 even when a proof covers the mathematical operation.

### Pilot the method on fluid cycles

In [`_cycles`](../../src/evolutionary_neural_networks/matter/fluids/flow.py), each of `n` cells names one target.
Assume positive `n`, IDs from zero through `n - 1`, and an index type that can also represent `n`.
Each target is a valid ID. A cell may target itself.

The output gives the source of each destination parcel.
On a cycle, each destination receives its predecessor's parcel.
Every other cell keeps its own parcel.
For targets `[1, 0, 1]`, the correct sources are `[1, 0, 2]`.
Cell 2 points into the cycle but cannot overwrite cell 0's contribution to cell 1.

**General argument for the model.** Let `f` map a cell to its target.

1. Initially the jump table follows one edge. Each replacement of `jump` by `jump[jump]` doubles the distance.
   After `k` replacements it follows `2^k` edges.
2. A walk of `n` edges visits `n + 1` vertices, so some vertex repeats.
   From that point the walk stays on a cycle.
3. Each step permutes the vertices of each cycle.
   Thus after at least `n` edges the image contains every cycle vertex and no other vertex.
4. The final scatter writes each cycle source to its unique successor.
   Other destinations keep their own IDs. The result is a permutation.
5. If one replacement leaves the entire jump table unchanged, every later replacement does too.
   Stopping at that point preserves the result. Keep the original bound because some cycles do not reach equality.

**Implementation check.** Repeated marks write the same Boolean value.
The final scatter sends excluded sources to index `n` with `mode="drop"`.
[JAX indexed updates](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html)
can apply conflicting writes in different orders. Step 4 gives one writer per cycle vertex.

[Issue 280](https://github.com/SlyDucc/bruh/issues/280) includes a reproducible CPU check at commit `39e9b1b`.
It walks forward from each vertex and records the predecessor if the walk returns to its start.
JAX 0.12.1 matched that reference on all 873,612 maps with one through seven vertices.
Returning the identity would fail 593,220 maps despite preserving every parcel.

This is a hand proof of the graph algorithm and a bounded check of the current implementation.
The pilot did not run an optimized kernel, check the compiler or test the pressure solver.
A change to the traversal still needs the same comparison and a separate speed measurement.

## Alternatives considered

- **Generated tests alone.** [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) explores larger input spaces.
  It can find a defect without covering every input. Use it when enumeration grows too quickly.
- **A solver for each change.** Z3 suits finite index and bit-vector constraints.
  A second encoding adds a translation to maintain. Direct enumeration already covers the small graph domain.
- **A proof assistant.** The [Lean kernel](https://lean-lang.org/doc/reference/latest/Elaboration-and-Compilation/)
  checks proof terms. Consider it if several kernels reuse the same theorem.
  The connection to JAX still needs a separate check.

## Consequences

### Positive

- Reviewers can distinguish a general algorithmic argument from a claim about one implementation or backend.
- The same reference can check both the current traversal and a proposed early exit.

### Negative and risks

- The graph count grows as `n^n`. Seven vertices describe this experiment only.
- A model and its reference can share a wrong assumption. Review the example and the negative control together.
- Revisit this decision after the first optimized implementation or a change to indexing or scatter semantics.
  Compare defects found, review effort and test cost before extending the method or adding a CI requirement.
