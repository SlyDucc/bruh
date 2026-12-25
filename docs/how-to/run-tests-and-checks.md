---
type: How-To
title: "How to run tests and checks"
description: "Shows how to run the CPU test suite, slow tests, web source checks, and the lint and size gates."
status: active
tags:
  - tests
  - pytest
  - ruff
  - vale
  - checks
generated:
  by: human+agent
  at: "2026-12-12T00:00:00Z"
stale_after: "2027-06-12"
---

# How to run tests and checks

The default suite runs on the CPU.
Slow tests skip by default.
Run lint, docs, and size checks after the tests.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.
- Keep `JAX_PLATFORMS=cpu` for the default suite.
  The test setup also defaults to the CPU.

## JAX compile cache

The test setup keeps a persistent JAX compile cache in `.cache/jax-tests/`.
The cache size cap is 2 GiB by default.
Set `ENN_TEST_JAX_CACHE_MAX_BYTES` to a byte count to change the cap.
Set `ENN_TEST_JAX_CACHE=0` to disable the cache.
Delete `.cache/jax-tests/` to clear the cache.

All `pytest-xdist` workers share the one cache directory, as a plain run does.
The setup passes the cap as `jax_compilation_cache_max_size`, so JAX takes a file lock on each cache read and write.
JAX then evicts the least recently used entries itself to stay under the cap.

The dev extras include `filelock`, which JAX needs for that locking.
An xdist run without `filelock` fails at setup; install the dev extras to fix it.
The controller also prunes the oldest entries before the workers start.
Workers never prune while they write entries.

JAX writes a new entry only if compilation takes at least 0.25 s.
On each write, JAX scans the full cache folder while it holds the lock.
Thus each entry makes all later writes on all workers slower.
JAX can still read older entries for faster compiles.
If an old cache slows your tests, stop all test runs and clear the cache once.

## Run one heavy job at a time

Parallel test runs can crash the machine.
Run only one heavy job at a time: a pytest run, a bench script, a parity check script, or an experiment.
Wrap each heavy command in `flock` with the shared lock file:

```bash
flock /tmp/evolutionary-neural-networks-tests.lock env JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py
```

The command waits until the previous heavy job releases the lock.
The lint gates and the size check are light, so they do not need the lock.

## Run the default CPU suite

1. Run the full default suite with three workers:

   ```bash
   JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup
   ```

   The warm target stays under 60 s with the compile cache kept.
   The cold target stays at about 4 min or less with an empty cache.
   Peak memory stays at about 6 GB or less.

   Only a test file that requests a `canonical_*` session fixture carries a group mark (`passes`, `world`, or `worldstep`).
   Each group runs on one worker, so each canonical fixture compiles on one worker only.
   A file with no canonical fixture carries no mark, and loadgroup spreads it over the workers.
   A plain run with no `-n` flag works exactly as before, but takes longer.
   The duration report then lists each worker in its own file, such as `.cache/test-durations-gw0.json`.

2. Run one file during development:

   ```bash
   JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py
   ```

3. List tests without a run:

   ```bash
   JAX_PLATFORMS=cpu .venv/bin/python -m pytest --collect-only -q tests/python/repo/test_docs_okf.py
   ```

The test paths live in `pyproject.toml`.
The test paths point at `tests/python/`.

## Run slow tests

Tests take the `slow` mark for runs over 10 seconds.
The suite skips each slow test by default.
Pass `--runslow` to run slow tests.
The flag comes from `tests/python/conftest.py`.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest --runslow
```

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest --runslow tests/python/matter/
```

## Run the proofs

The tests in `tests/python/proofs/` prove rules that hold for every input, such as "movement never loses matter".
The Z3 solver looks for an input that breaks the rule in the program that JAX traces from the code.
A proof covers the traced program, not the compiled one.
[ADR 0027](../adr/0027-formal-verification.md) gives the method and its limits.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest --runslow tests/python/proofs
```

- **A claim fails:** `counterexample` returns an input that breaks the rule. Fix the code, not the claim.
- **The test reports an undecided claim:** The solver ran out of time. This result is not a proof.
- **`NotImplementedError` names an operation:** Add its meaning to `_jaxpr_z3.py`, and check it in `test_translation.py`.

## Check the Rust physics

The tests in `tests/python/matter/native/` build the library and compare it with the JAX passes.
They skip on a computer without Cargo.
Run the Rust checks from `src/evolutionary_neural_networks/matter/rust/`:

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
```

## Run tests on a GPU

The suite chooses no tests by device.
Each test uses the platform that JAX reports.
The test setup sets `JAX_PLATFORMS=cpu` unless you set it yourself.
Bit-exact tests fail on a GPU, so run the default suite on the CPU.
Set `JAX_PLATFORMS` to another platform only for a GPU run of your own.
Cap GPU memory with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` or less.

Combine `--runslow` with a GPU run for slow GPU tests.

## Run the web tests

The web tests read the HTML, CSS, and JavaScript source files.
They check the viewer controls and module structure without running JavaScript.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/web
```

## Run the lint gates

1. Check format and lint in one command:

   ```bash
   .venv/bin/ruff format --check . && .venv/bin/ruff check .
   ```

2. Check the Python types in `src/`, `scripts/`, and `experiments/`:

   ```bash
   .venv/bin/ty check
   ```

3. Lint the JavaScript. This command needs Node.js:

   ```bash
   npx --yes oxlint@1.99.0 src
   ```

4. Lint the documentation:

   ```bash
   vale README.md AGENTS.md CONTRIBUTING.md docs
   ```

5. Check the one-job limits:

   ```bash
   .venv/bin/python scripts/check_code_size.py --require-empty
   ```

The size checker enforces the complexity and header rules in [ADR 0014](../adr/0014-one-job-module-and-function-limits.md).
Complexity stays at 12 or less.
Each file opens with a one-sentence module header.

The line counts are review targets, not hard caps ([ADR 0023](../adr/0023-size-limit-exceptions.md)).
The targets are 400 lines for each file and 60 lines for each function.
The checker prints a `review (ADR 0023)` line for each file or function over a target, and these lines do not fail the check.

## Run the repository checks

Repository tests check documentation accuracy, links, and other project contracts.
Run all repository tests from the repository root:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/repo/
```

## Troubleshooting

- **A slow test skips:** Pass `--runslow` to run the test.
- **Vale reports a warning:** Review the warning. Only errors fail the documentation check.
- **The size checker prints a `review (ADR 0023)` line:** Check whether the file or function does more than one job. Split it when the split gives two units with real concept names.
  If not, keep it whole and give the reason in the pull request ([ADR 0023](../adr/0023-size-limit-exceptions.md)).
- **The size checker fails on complexity:** Split the function. The complexity limit of 12 is a hard rule.
  If the split makes the code harder to read, report the conflict for rule review under [ADR 0021](../adr/0021-rules-with-sources-and-reasons.md).
- **The `-n` flag stays unknown:** Install the dev extras to get `pytest-xdist`.
  A plain run with no `-n` flag needs no extra package.
