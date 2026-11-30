# Evolutionary Neural Networks

Replace this paragraph with a short description of the project.

## Documentation

Start at the [documentation hub](docs/index.md).
Architecture decisions are in [docs/adr/](docs/adr/index.md).

## Documentation lint

```bash
vale README.md AGENTS.md docs
```

## Build and test

Each language has its own section.

### Python

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/ruff format --check . && .venv/bin/ruff check .
```
