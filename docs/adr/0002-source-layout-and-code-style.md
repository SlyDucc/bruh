---
type: ADR
title: "0002: source layout and code style"
description: "Sets a src/ layout, one language section per toolchain, and Google style with a 120-column limit."
status: accepted
tags:
  - architecture
  - layout
  - style
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: google-cpp-style
    title: "Google C++ Style Guide"
    resource: https://google.github.io/styleguide/cppguide.html
  - id: pep8
    title: "PEP 8: Style Guide for Python Code"
    resource: https://peps.python.org/pep-0008/
stale_after: "2027-05-30"
---

# ADR 0002: source layout and code style

- **Status:** Accepted
- **Date:** 2026-11-30

## Context

Projects mix source code, tests, one-off scripts, and run outputs.
Without a fixed layout, imports become fragile and results mix with code.
Each language needs its own formatter, linter, and build settings.

## Decision

1. **Layout:**
   - `src/`: all project source code. Each language has its own folder or package under `src/`.
   - `tests/`: tests, with one folder for each language (for example `tests/python/` and `tests/cpp/`).
   - `scripts/`: build, setup, and check scripts.
   - `experiments/`: one-off scripts, benchmarks, and result files. Source code does not import from `experiments/`.
   - `docs/`: the `OKF` documentation bundle (see [ADR 0001](0001-documentation-and-ste-linting.md)).
2. **Language sections:** Each language keeps its tooling in its own section of `AGENTS.md` and `README.md`, and in its own configuration files.
3. **Shared style:** Use a 120-column limit in all languages.
4. **Python section (if used):** Follow PEP 8. Use `ruff` for formatting and linting. Use absolute package imports, and run programs as `python -m <package>.<module>`. Do not change `sys.path`.
5. **C++ section (if used):** Use C++20 without GNU extensions, and C17 for C code. Follow the Google C++ Style Guide with `clang-format` (`BasedOnStyle: Google`) and `clang-tidy`. Headers use `#pragma once`. Functions and variables use `snake_case` names; types use `PascalCase` names. Build with CMake.
6. **Formatting changes:** Reformat existing code in a separate commit, and list that commit in `.git-blame-ignore-revs`.

## Alternatives considered

- **Flat layout without `src/`:** Simpler at the start, but tests can import the source tree instead of the installed package.
- **80-column limit:** Matches strict Google style, but makes dense numeric code harder to read.
- **One shared configuration for all languages:** No single tool covers every language, and mixed sections are hard to delete.

## Consequences

### Positive

- Code, tests, and results stay in separate folders.
- You can add or delete a language when you add or delete its section.

### Negative and risks

- Each developer machine must install the language toolchains that the project uses.
- Projects that deviate from these rules must record the deviation in a new ADR.
