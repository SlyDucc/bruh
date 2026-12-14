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
.venv/bin/python scripts/check_code_size.py --require-empty
JAX_PLATFORMS=cpu .venv/bin/python scripts/gen_project_reference.py --check
vale README.md AGENTS.md docs
```

The default test suite runs on the CPU only, because bit-exact tests fail on a GPU.
Run `vale` only when you edit documentation.
[Vale](https://vale.sh/docs/install) is not a Python package.

## Continuous integration

GitHub Actions runs the repository checks on every pull request and push to `main`:

- `.github/workflows/ci.yml` runs `lint`, `docs`, `test` (CPU pytest), and `package-smoke` (wheel build and stage 1 smoke test).
- CI does not keep the JAX compile cache between runs. GitHub runners differ in CPU, and a cache from another runner gave last-bit differences and slower tests.
- `.github/workflows/nightly.yml` runs the slow CPU test suite each week and on manual dispatch.
- `.github/workflows/release.yml` checks, builds, and publishes wheel and source archives with SHA-256 checksums on `v*` tags.

## Follow the code rules

- Keep lines to 120 columns or fewer.
- Keep each file to 400 lines or fewer, each function to 60 lines or fewer, and McCabe complexity at 12 or less.
  Open each file with a one-sentence module header.
  [ADR 0014](docs/adr/0014-one-job-module-and-function-limits.md) gives the reasons.
- Group code by use, next to the code that uses it.
  [ADR 0009](docs/adr/0009-group-code-by-use.md) gives the rules.
- Match the surrounding code.

## Write documentation

- Follow the [STE style guide](docs/reference/ste-style-guide.md).
- Start a new page from a file in `docs/templates/`.
- Record a design decision as an ADR in `docs/adr/`.
- Add a dated entry to `docs/log.md` for each documentation change.

## Cite your sources

Tracked files cite ADRs, pull requests, and documentation pages.
Do not refer to chats, private notes, or other files that stay outside the repository.
