# Contributing

Thank you for helping with this project.
Read the [README](README.md) first for the project goal and the [set up steps](README.md#set-up).

## Make a change

1. Branch from `main`.
2. Make a small, focused change.
3. Run the following checks.
4. Push your branch and open a pull request.

Every change to `main`, code or documentation, goes through a pull request.

## Run the checks

Start each command from the repository root:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup
.venv/bin/ruff format --check . && .venv/bin/ruff check .
.venv/bin/ty check
npx --yes oxlint@1.99.0 src
.venv/bin/python scripts/check_code_size.py --require-empty
.venv/bin/python scripts/check_tracked_files.py
JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_project_reference.py --check
JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_config_reference.py --check
vale README.md AGENTS.md CONTRIBUTING.md docs
```

The default test suite runs on the CPU only, because bit-exact tests fail on a GPU.
Run `vale` only when you edit documentation.
[Vale](https://vale.sh/docs/install) is not a Python package.
The JavaScript lint needs Node.js, which supplies `npx`.

## Continuous integration

Use `uv sync --locked --extra dev` with Python 3.12 to match the CPU dependencies in CI.
Run `uv lock` after you change dependencies. Commit the updated `uv.lock`.

GitHub Actions checks pull requests to any branch and pushes to `main`.
CI checks the merge against the current target branch each time a pull request opens, reopens, or changes.
Changing the target branch, title, or description also starts a new run.
The `CI summary` check confirms that each selected job passed.

- Markdown changes in `docs/` and edits to this file, `README.md`, or `AGENTS.md` run Vale.
  Errors fail the job. Review warnings in the annotations.
  Documentation alone runs repository tests and reference checks without the full simulation or wheel build.
  Changes to issue templates, the pull request template, and `tests/python/repo/` also skip the CPU test suite.
- Every run starts the static checks. Other test changes run CPU tests.
  Source, experiment, and script changes also run the wheel smoke test.
  Mixed changes combine these checks. Other paths and manual runs start all jobs.
- CI runs a separate check of agent inputs and outputs alongside the CPU tests with `JAX_ENABLE_X64=1`.
  To run that job locally, use the following command.

  ```bash
  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 .venv/bin/python -m pytest -q -W error::FutureWarning \
    tests/python/matter/world/test_brain_io.py
  ```

- New commits cancel older runs for that pull request. Each push to `main` has its own run.
- CI keeps the JAX compile cache local to each run. The CPU job logs the processor and package versions.
  Local golden replay needs exact results by default. Choose `exact` on a manual CI run for the same check.
  Regular CI and release checks allow two float32 steps for `retina/carry/last_pre` only.
- The weekly suite uses XLA optimizations. It checks float32 carry and logits with absolute tolerance `6e-8`
  and relative tolerance `3e-7`. Genomes and discrete state still need exact results.
- Version tag pushes (`v*`) publish a GitHub Release after verification.
  Manual runs build without publishing unless you choose a version tag and clear `dry_run`.

## Follow the code rules

- Keep lines to 120 columns or fewer.
- Give each file and each function one job, and keep McCabe complexity at 12 or less.
  Open each file with a one-sentence module header.
  [ADR 0014](docs/adr/0014-one-job-module-and-function-limits.md) gives the reasons.
- Keep files and functions lean. The targets are 400 lines for each file and 60 lines for each function, and they are not hard caps.
  [ADR 0023](docs/adr/0023-size-limit-exceptions.md) tells when to split.
- Group code by use, next to the code that uses it.
  [ADR 0009](docs/adr/0009-group-code-by-use.md) gives the rules.
- Match the surrounding code.

## Keep run output out of git

- Do not commit checkpoints, histories, measurement dumps or other run output.
  Write them to `runs/` or `experiments/results/`. Git ignores both folders.
- Do not commit binary files outside `tests/`.
  A test may load a small binary fixture, such as a golden `.npz` file, from `tests/`.
- Keep each tracked file at 256 KiB or less. Only `uv.lock` is exempt.
- To cite a result in a document, link to the file at a commit or attach it to an issue.
  Results from before this rule are in the [results archive](https://github.com/SlyDucc/bruh/tree/aaebe895828195e8bbaa5b15289045745421bada/experiments/results).
  To restore them locally, run `git archive aaebe89 experiments/results | tar -x`.

`scripts/check_tracked_files.py` checks these rules in CI.
Source: maintainer decision, [pull request 262](https://github.com/SlyDucc/bruh/pull/262). Reason: a small clone and a reviewable diff. Review condition: the project adopts Git LFS or another store for run data.

## Review rules and comments

- Follow the code when a document or a comment disagrees with it. Fix the text in the same change.
- Report a change that follows a rule where the reason for the rule does not apply. Change the rule, not the code.
- Keep comments to reasons. A comment that claims an invariant or a limit points to a test.
- Give each new hard rule a source, a reason, and a review condition.
  [ADR 0021](docs/adr/0021-rules-with-sources-and-reasons.md) gives the reasons.

## Write documentation

- Do not make each pull request edit one shared file, such as a change log, a generated file list, or a document inventory.
  Two open pull requests then conflict, and a generated list fails the checks after each new file.
  `docs/log.md` records milestones only; git and the merged pull requests record each change (pull request 185).
  Link to section directories from the documentation hub. Document frontmatter holds titles and status.
  Run `scripts/gen_project_reference.py --package-map` to print the package map.
- Do not edit the text between a `<!-- generated:begin NAME -->` marker and its `<!-- generated:end NAME -->` marker.
  Run `scripts/gen_config_reference.py` to write these blocks in `docs/reference/config-and-presets.md` and `docs/reference/matter-guide.md` from the code.
  The last column of a generated table with a `Meaning`, `Rule`, or `Use` header is the exception: write that text by hand, and the script keeps it.
- Follow the [STE style guide](docs/reference/ste-style-guide.md).
- Start a new page from a file in `docs/templates/`.
- Record a design decision as an ADR in `docs/adr/`.

## Cite your sources

Tracked files cite ADRs, pull requests, and documentation pages.
Do not refer to chats, private notes, or other files that stay outside the repository.
