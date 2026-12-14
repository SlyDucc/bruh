# Agent notes

Agents with neural-network brains live in a simulated 3D world of physical materials. The brains learn during each life, and evolution changes the brains over generations.
The goal is agents that evolve a high level of intelligence.
Read `README.md`, and read the ADRs in `docs/adr/` that cover the code you change.

## Rules about rules

- The code is the reference. When this file, a comment, or a document disagrees with the code, follow the code.
  Report the conflict and fix the text (`docs/adr/0021-rules-with-sources-and-reasons.md`).
- Each hard rule cites its source: an ADR or a pull request. ADR 0021 lists the source, the reason, and the review
  condition of each current rule. A rule with no source is advice.
- A new rule, a new limit, or a wider rule from an agent is a proposal. It becomes a rule only after a maintainer
  accepts it in a pull request or an ADR. When you record a request from a person, keep their words and do not
  widen the scope.
- Comments tell why, not what. A comment that claims an invariant or a limit points to a test.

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
- Start new documents from `docs/templates/`. Write an ADR in `docs/adr/` only for an important architecture choice
  that is hard to reverse, one decision for each ADR. Do not edit an accepted ADR: write a new ADR that replaces it
  (`docs/how-to/add-an-adr.md`).
- Lint: `vale README.md AGENTS.md CONTRIBUTING.md docs`. Fix errors and review warnings.
- Tracked files cite ADRs, pull requests, and docs pages. Do not cite private notes, local machine details, or personal workflow.

## Code style

- 120-column limit in all languages (`docs/adr/0002-source-layout-and-code-style.md`).
- Match the surrounding code. Keep changes small and focused.
- One job for each file and each function: at most 400 lines per file, 60 lines per function, and McCabe complexity 12. Each file opens with a one-sentence module header (`docs/adr/0014-one-job-module-and-function-limits.md`). The script `scripts/check_code_size.py` checks these limits. Run it with `--require-empty`; the allowlist stays empty.

## Issues and pull requests

- Write issues with the sections in `.github/ISSUE_TEMPLATE/task.md` (work to do) or `bug.md` (a defect, or text that
  disagrees with the code). Write pull request bodies with the sections in `.github/pull_request_template.md`.
  `gh` does not fill these in for you: copy the sections, fill each one, and pass the text with `--body-file`.
- Put facts you checked in these sections: commands with their output, `file:line`, and links. Mark a guess as a guess.

## Pull requests

- Every change to `main`, code or documentation, goes through a pull request on GitHub and a merge on GitHub (ADR 0021 gives the reason).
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
- Test: `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup` (warm target under 60 s, cold target about 4 min or less, peak about 6 GB or less; reasons in ADR 0021).
  A plain `.venv/bin/python -m pytest` with no `-n` flag works exactly as before.
