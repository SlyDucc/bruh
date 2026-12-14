# Agent notes

Agents with neural-network brains live in a simulated 3D world of physical materials. The brains learn during each life, and evolution changes the brains over generations.
The goal is agents that evolve a high level of intelligence.
Read `README.md` and `docs/adr/` for the design.

## Layout

| Path | Contents |
| :--- | :--- |
| `src/` | Project source code. Group code by use, next to the code that uses it (`docs/adr/0009-group-code-by-use.md`) |
| `src/evolutionary_neural_networks/web/` | The one frontend folder: the matter viewer page, CSS, and ES modules. No build step |
| `tests/` | Tests, one folder for each language |
| `scripts/` | Build, setup, and check scripts |
| `experiments/` | One-off scripts, benchmarks, and results. Do not import from here. |
| `docs/` | `OKF` documentation bundle: ADRs, tutorials, how-to guides, reference, and explanation |

## Documentation

- Follow `docs/reference/ste-style-guide.md` and `docs/reference/okf-bundle-spec.md`.
- Start new documents from `docs/templates/`, and record decisions as ADRs in `docs/adr/`.
- Add a dated entry to `docs/log.md` for each documentation change.
- Lint: `vale README.md AGENTS.md CONTRIBUTING.md docs`. Fix errors and review warnings.
- Tracked files cite ADRs, pull requests, and docs pages. Do not cite private notes, local machine details, or personal workflow.

## Code style

- 120-column limit in all languages (`docs/adr/0002-source-layout-and-code-style.md`).
- Match the surrounding code. Keep changes small and focused.
- One job for each file and each function: at most 400 lines per file, 60 lines per function, and McCabe complexity 12. Each file opens with a one-sentence module header (`docs/adr/0014-one-job-module-and-function-limits.md`). The script `scripts/check_code_size.py` checks these limits. Run it with `--require-empty`; the allowlist stays empty.

## Pull requests

- Every change to `main`, code or documentation, goes through a pull request on GitHub and a merge on GitHub.
- Make the change on a branch, push the branch, and open a pull request with `gh pr create`.
- Do not push to `main` and do not commit on `main`.

## Language sections

Each language keeps its tooling in its own section. Delete a section when you delete the language.

### Python

- Package: `src/evolutionary_neural_networks/`. Tests: `tests/python/` (pytest).
- Environment:
  ```bash
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python -e '.[dev]'           # CPU
  uv pip install --python .venv/bin/python -e '.[dev,cuda]'      # NVIDIA GPU instead (Linux)
  ```

  Without `uv`, use plain `pip`: `python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.
  The commands assume Linux or WSL and the `.venv/bin/` folder.
  macOS works for the CPU install. The NVIDIA install has no macOS test yet.
- Run programs as `python -m evolutionary_neural_networks.<module>`. Use absolute imports and do not change `sys.path`.
- Style: PEP 8, 120 columns. Check with `ruff format --check . && ruff check .`.
- Test: `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup` (warm target under 60 s, cold target about 4 min or less, peak about 6 GB or less).
  A plain `.venv/bin/python -m pytest` with no `-n` flag works exactly as before.
