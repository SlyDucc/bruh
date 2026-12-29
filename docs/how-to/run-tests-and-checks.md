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
  at: "2026-12-29T03:32:00Z"
stale_after: "2027-06-27"
---

# How to run tests and checks

The default suite runs on the CPU.
Slow tests skip by default.
Run lint, docs, and size checks after the tests.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.

## Run one heavy job at a time

Parallel test runs can crash the machine.
Run only one heavy job at a time: a pytest run, a bench script, a parity check script, or an experiment.
Wrap each heavy command in `flock` with the shared lock file:

```bash
flock /tmp/evolutionary-neural-networks-tests.lock .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py
```

The command waits until the previous heavy job releases the lock.
The lint gates and the size check are light, so they do not need the lock.

## Run the default CPU suite

1. Run the full default suite with three workers:

   ```bash
   .venv/bin/python -m pytest -n 3 --dist loadgroup
   ```

   The default suite uses CPU tensors.
   Omit `-n 3 --dist loadgroup` for a single process.
   Each worker writes its own duration report, such as `.cache/test-durations-gw0.json`.

2. Run one file during development:

   ```bash
   .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py
   ```

3. List tests without a run:

   ```bash
   .venv/bin/python -m pytest --collect-only -q tests/python/repo/test_docs_okf.py
   ```

The test paths live in `pyproject.toml`.
The test paths point at `tests/python/`.

## Run slow tests

Tests take the `slow` mark for runs over 10 seconds.
The suite skips each slow test by default.
Pass `--runslow` to run slow tests.
The flag comes from `tests/python/conftest.py`.

```bash
.venv/bin/python -m pytest --runslow
```

```bash
.venv/bin/python -m pytest --runslow tests/python/matter/
```

## Check the native environment

Run the installation check and the native integration tests.

```bash
.venv/bin/python scripts/check_sim_install.py --device cpu
.venv/bin/python -m pytest tests/python/matter/test_native.py
```

## Run the sensor tests and proofs

Use the Z3 headers and library from the development environment.
Build the native sensor tests with CMake and run them with CTest.

```bash
z3_dir=$(.venv/bin/python -c 'import z3; print(z3.__path__[0])')
cmake -S . -B .cache/sensor-tests -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -DSIM_VERIFY_CONTRACTS=ON -DCMAKE_PREFIX_PATH="$z3_dir"
cmake --build .cache/sensor-tests --target senses_test senses_proofs
ctest --test-dir .cache/sensor-tests -R '^senses_' --output-on-failure
```

The [Z3 checks](../../tests/cpp/senses_proofs.cpp) cover output indices and the ownership of each spatial output.
See [Sim physics verification](https://github.com/SlyDucc/sim/blob/main/docs/reference/physics-verification.md)
for the physical rules and the tests that check them.

## Run the performance checks

Run the CPU checks in the development environment.

```bash
.venv/bin/python tests/python/performance/check_stage1.py
.venv/bin/python -m pytest tests/python/performance
```

For the GPU checks, use the [CUDA installation](../../README.md#cuda-physics).

```bash
.venv/bin/python tests/python/performance/check_stage1_gpu.py
.venv/bin/python -m pytest -s --runslow tests/python/matter/world/test_step_speed_gpu.py
```

See the [performance model](../explanation/performance-model.md) for what each check measures.

## Run the web tests

The web tests read the HTML, CSS, and JavaScript source files.
Some tests also run JavaScript in Node.js, including the tests for the training form.
If the `node` command is unavailable, pytest skips those tests.

```bash
.venv/bin/python -m pytest tests/python/web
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
.venv/bin/python -m pytest tests/python/repo/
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
