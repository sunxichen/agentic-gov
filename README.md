# agentic-gov

Agentic RL preparation for e-government (政务) task-oriented agents.

Current domain scope: **公积金** (housing fund). Designed to extend to
additional 政务 domains (social security, tax, household registration, ...)
in later phases.

See [`research-proposal/`](./research-proposal/) for the full research
design. `research-proposal/phase1-sandbox-environment.md` is the
authoritative spec for the current phase.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for environment and dependency management

## Setup

```bash
# Create the project's virtual environment and install all deps (runtime + dev)
uv sync

# Run the placeholder entry point
uv run agentic-gov
```

## Development commands

```bash
# Lint & format check
uv run ruff check .
uv run ruff format --check .

# Static type check (strict)
uv run mypy

# Tests with coverage
uv run pytest --cov=agentic_gov --cov-report=term-missing
```

## Repository layout (Phase 1)

```text
agentic-gov/
├── pyproject.toml
├── README.md
├── src/agentic_gov/        # Python package (src-layout)
│   ├── schemas/            # Pydantic schemas (task, policy, api_spec, ...)
│   ├── sandbox/            # Generic sandbox engine (domain-agnostic)
│   ├── task_types/         # Domain plugins
│   │   └── housing_fund/   # 公积金: 4 task types
│   ├── cli/                # Manual CLI entry points
│   └── task_loader.py      # JSON -> CanonicalTask -> Sandbox bootstrap
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/tasks/     # Per-task JSON fixtures (happy / error paths)
├── docs/schemas/           # Auto-exported JSON Schemas (v1.0 frozen)
└── research-proposal/      # Research design documents
```

## Git remote

The repository is local-only for now. Create a remote later, e.g.:

```bash
git remote add origin <your-remote-url>
git push -u origin main
```
