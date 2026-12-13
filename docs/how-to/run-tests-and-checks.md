---
type: How-To
title: "How to run tests and checks"
description: "Shows how to run the CPU test suite, slow tests, JavaScript checks, and the lint and size gates."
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
JavaScript tests skip when Node stays absent.
Run lint, docs, and size checks after the tests.

## Prerequisites

- Set up the venv as the `README.md` file shows.
- Start each command from the repository root.
- Keep `JAX_PLATFORMS=cpu` for the default suite.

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

## Run one heavy job at a time

Parallel test runs can crash the machine.
Run only one heavy job at a time: a pytest run, a bench script, a parity check script, or an experiment.
Wrap each heavy command in `flock` with the shared lock file:

```bash
flock /tmp/enn-tests.lock env JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py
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
   Peak memory stays at about 6 GB or less, under the 12 GB cap of the heavy runner.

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
Each slice runs only the targeted tests for that slice.
The full default suite runs once at integration.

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

## Run tests on a GPU

No GPU marker exists at this base.
The suite chooses no tests by device.
Each test uses the platform that JAX reports.
Set `JAX_PLATFORMS=cpu` to force CPU tests.
Add a claim line to `.mailbox/CLAIMS.md` before each GPU test run.
Cap GPU memory with `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` or less.

Delete the claim line when the GPU run ends.
Combine `--runslow` with a GPU run for slow GPU tests.

## Run the web tests

Some tests run JavaScript files from `src/evolutionary_neural_networks/web/`.
Each such test checks for Node at collection time.
The tests use `shutil.which("node")` for the check.
Each test skips when Node stays absent.
Install Node to run the full JavaScript checks.
The tests then run `node --check` on each web module.

## Run the lint gates

1. Check format and lint in one command:

   ```bash
   .venv/bin/ruff format --check . && .venv/bin/ruff check .
   ```

2. Lint the documentation:

   ```bash
   vale README.md AGENTS.md docs
   ```

3. Check the one-job limits:

   ```bash
   .venv/bin/python scripts/check_code_size.py --check-base main
   ```

The size checker enforces the limits in ADR 0014.
Files stay at 400 lines or fewer.
Functions stay at 60 lines or fewer.
Complexity stays at 12 or less.

## Run the drift checks

Three contract tests guard generated and linked docs.
`tests/python/repo/test_docs_okf.py` checks frontmatter and links.
`tests/python/repo/test_reference_doc.py` checks the matter reference.
`tests/python/repo/test_project_reference.py` joins the suite with PR D4a.
No such test exists at this base.
Run the first two tests today:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/repo/test_docs_okf.py tests/python/repo/test_reference_doc.py
```

## Troubleshooting

- **A slow test skips:** Pass `--runslow` to run the test.
- **A JavaScript test skips:** Install Node and rerun the suite.
- **Vale reports a warning:** Fix each warning in your files.
- **The size checker flags a file:** Split the file or shorten the function.
- **A GPU test run needs a claim:** Add one line to `.mailbox/CLAIMS.md` first.
- **The `-n` flag stays unknown:** Install the dev extras to get `pytest-xdist`.
  A plain run with no `-n` flag needs no extra package.
