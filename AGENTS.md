# Agent notes

Agents with neural-network brains live in a simulated 3D world of physical materials. The brains learn during each life, and evolution changes the brains over generations.
The goal is agents that evolve a high level of intelligence.
Read `README.md`. Use the ADR lookup to find the decisions for the files you plan to change.

## Rules about rules

- The code is the reference. When this file, a comment, or a document disagrees with the code, follow the code.
  Report the conflict and fix the text (`docs/adr/0021-rules-with-sources-and-reasons.md`).
- Each hard rule cites its source: an ADR or a pull request. ADR 0021 lists the source, the reason, and the review
  condition of each current rule. A rule with no source is advice.
- A new rule, a new limit, or a wider rule from an agent is a proposal. It becomes a rule only after a maintainer
  accepts it in a pull request or an ADR. When you record a request from a person, keep their words and do not
  widen the scope.
- Comments tell why, not what. A comment that claims an invariant or a limit points to a test.

## Training runs

The user requested `dont run learning off` for training.
Stage 1 skips `learning_off` comparisons during validation and holdout by default and reports `stage1_pass` as `null` until you pass `--with-knockout`.
Stage 1 also runs holdout worlds once on the winning checkpoint after selection ends unless you pass `--holdout-every-eval`.

## Layout

| Path | Contents |
| :--- | :--- |
| `src/` | Project source code. Group code by use, next to the code that uses it (`docs/adr/0009-group-code-by-use.md`) |
| `src/evolutionary_neural_networks/web/` | The one frontend folder: the matter viewer page, CSS, and ES modules. No build step |
| `tests/` | Tests, one folder for each language |
| `scripts/` | Build, setup, and check scripts |
| `experiments/` | One-off scripts and benchmarks. Do not import from here. Their output goes to `experiments/results/`, which git ignores |
| `docs/` | `OKF` documentation bundle: ADRs, tutorials, how-to guides, reference, and explanation |

## Find ADRs by path

Before planning, pass the target files or directories to the lookup. Include new paths as the work expands.
For example, run these commands from the repository root to look up a world change and then check the whole diff.

```bash
python scripts/adr_context.py src/evolutionary_neural_networks/matter/world/step.py
python scripts/adr_context.py --diff origin/main
```

The lookup reads `docs/adr/scopes.toml` and the status of each ADR. A directory matches its own rules and those of
its parents. Pass specific files for narrower decisions. See [the ADR guide](docs/how-to/add-an-adr.md).

Read the relevant accepted decisions. Proposals give context only. Use rejected ADR 0004 only for predictive coding.
Skip ADR 0015 and `docs/log.md` unless a task asks for history.

Discuss a new design in an issue with the `design` label before you write its ADR, and link the issue from the ADR.
Close the issue when the ADR is accepted or rejected (`docs/how-to/add-an-adr.md`).

### `matter/` layers (ADR 0012, ADR 0030)

Layers 1 to 4 live in [matter-physics](https://github.com/SlyDucc/matter-physics/tree/main/src/matter_physics).
The package name for imports is `matter_physics`. This repository owns layers 5 to 7 in `matter/`.
Existing imports under `evolutionary_neural_networks.matter` still resolve to the same physics modules.

A module imports only its own layer or earlier layers. See `tests/python/matter/test_import_layers.py`.

| Layer | Modules | Role |
| :--- | :--- | :--- |
| 1 | `catalog/*.toml`, `schema/` (`base`, `reactions`, `records`, `materials`, `checks`), `chemistry/` (`tables`, `compile`) | Material definitions and compiled JAX tables |
| 2 | `cells.py`, `cuda.py` | `Cells`, `FluidCells`, and `Config` state and optional CUDA registration |
| 3 | `physics/` (`charge`, `heat`, `moisture`, `move/`, `support`) | Passes for gravity, structure, heat, charge, and moisture |
| 3 | `chemistry/` (`react`, `fire`) | Passes for contact reactions and burning |
| 3 | `biology/` (`life/`) | Pass for plant growth, age, and light |
| 3 | `signals/` (`fields`) | Pass for odor and sound |
| 3 | `fluids/` (`flow`, `pressure`, `diffusion`, `parcels`, `column`, `pipe`) | Fluid solver (`flow_pass`) and its reference models |
| 3 | `native.py`, `rust/` | The same passes, senses and actions in Rust for the CPU (ADR 0037) |
| 4 | `step.py` | Pass scheduler (`run_tick`) |
| 5 | `agents/` (`bodies`, `grid`, `actions`, `interact`, `senses`, `rays`, `los`, `native_sight`, `signals`) | Rigid bodies, action resolution, facing patch encoder, line of sight, sounds |
| 6 | `world/` (`state`, `step`, `rollout`, `native_step`, `split_rollout`) | `WorldConfig`, `WorldState`, `step_world`, `run_steps`, `SplitRollout` |
| 7 | `render.py`, `health/` (`metrics`, `cycles`, `reports`), `sandbox/`, `scripted/` | Viewer encoding, health and cycle checks, headless sandbox, baselines |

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
- One job for each file and each function, and McCabe complexity at most 12. Each file opens with a one-sentence module header (`docs/adr/0014-one-job-module-and-function-limits.md`). The script `scripts/check_code_size.py` checks the complexity and the header. Run it with `--require-empty`; the allowlist stays empty.
- Keep files and functions lean. The targets are 400 lines per file and 60 lines per function. They are not hard caps (`docs/adr/0023-size-limit-exceptions.md`). The script prints a `review (ADR 0023)` line for each file or function over a target. Give the reason in the pull request, and do not split code only to satisfy a line count.

## Agent workflow hygiene

This section is advice, not a hard rule (ADR 0021).

- Before you edit a file, run `wc -l <file>` to compare it with the 400-line target.
  When a file has two jobs, plan the split before you start, not after you finish the change.
- During iteration, run only the test file for your change (`JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/python/matter/<path>`) and `tests/python/repo/` with the same command.
  Run the full suite one time before you open the pull request (the Python section gives the command).
- The file `.rgignore` hides `uv.lock` and `docs/log.md` from `rg` (issue 229).
  To search one of them, name the path (`rg <pattern> docs/log.md`), or use `rg --no-ignore-dot` or `git grep`.
- When a change updates prose docs, run `vale` in a separate short pass, so that lint retries do not repeat the full code context.

## Issues and pull requests

- Write issues with the sections in `.github/ISSUE_TEMPLATE/task.md` (work to do) or `bug.md` (a defect, or text that
  disagrees with the code). Write pull request bodies with the sections in `.github/pull_request_template.md`.
  `gh` does not fill these in for you: copy the sections, fill each one, and pass the text with `--body-file`.
- Put facts you checked in these sections: commands with their output, `file:line`, and links. Mark a guess as a guess.

Report failed cost or speed checks in the pull request.
Do not raise a limit, skip the check, or mark it `xfail` to make it pass
([issue 278](https://github.com/SlyDucc/bruh/issues/278)).
This keeps a regression visible until the owner reviews the measurements.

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
- Types: `ty check` covers `src/`, `scripts/`, and `experiments/`. Settings are in `pyproject.toml`.
  When code is right and the checker is wrong, ignore one line with the rule name: `# ty: ignore[rule-name]`.
- Test: `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -n 3 --dist loadgroup` (warm target under 60 s, cold target about 4 min or less, peak about 6 GB or less; reasons in ADR 0021).
  A plain `.venv/bin/python -m pytest` with no `-n` flag works exactly as before.

### CUDA physics

- The `matter_physics` package includes the optional C++20 and CUDA sources next to each pass.
- See [CUDA physics](README.md#cuda-physics) for the CMake build, GPU tests against JAX, and benchmarks (ADR 0019).

### JavaScript

- Code: ES modules in `src/evolutionary_neural_networks/web/`. There is no build step and no `package.json`.
- Lint: `npx --yes oxlint@1.99.0 src`, with the rules in `.oxlintrc.json`. It needs Node.js.

### Rust

- Code: the crate `src/evolutionary_neural_networks/matter/rust/`, called from `matter/native.py`, `matter/agents/native_sight.py` and `matter/world/native_step.py`. It has no dependencies.
- Build: `.venv/bin/python -m evolutionary_neural_networks.matter.native`. Run it again after each change to the crate.
- A new `matter_physics` version that changes a JAX pass also changes the Rust pass of the same name, and a change to the senses, the actions or the body effects also changes `rust/src/agents/` (`docs/adr/0037-rust-cpu-physics.md`, proposed).
- Check in the crate folder: `cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release`.
