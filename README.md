# agentic-gov

Agentic RL preparation for e-government (政务) task-oriented agents.

Current domain scope: **公积金** (housing fund). Designed to extend to
additional 政务 domains (social security, tax, household registration, ...)
in later phases.

> **Synthetic data notice / 合成数据声明**: All citizen-facing records in this
> repository (including 18-digit ID-card-format strings) are programmatically
> generated synthetic data for research simulation. They do **not** correspond
> to real individuals. 本仓库中的所有公民侧数据（含身份证格式字符串）均为程序
> 生成的仿真数据，不对应任何真实个人。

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
└── research-proposal/      # Research design documents (local-only, not in repo)
```

## Phase 2 — RL data synthesis pipeline

Phase 2 builds contrast pairs (boundary-defining + normative) and
adversarial task variants for SFT preference alignment. The pipeline
integrates task factory, entity preserving rewrites, adversarial seed
generation, L3 tagging, NLI/RPCR verifiers, and trajectory synthesis
via LLM teacher agents.

Key Phase 2 artifacts:

```
agentic-gov/
├── src/agentic_gov/
│   ├── task_factory/        # Task construction (golden chains, ID cards, DSL)
│   ├── adversarial_seed_generator.py
│   ├── contrast_pair_generator.py
│   ├── entity_preserving/   # PII naturalization & extraction
│   ├── l3_tagger/           # Post-hoc quality tagging (rules v1, model v1)
│   ├── sampler/             # Stratified sampling plan builder
│   ├── synthesis/           # Teacher-agent trajectory generation
│   │   ├── prompt_renderer.py   # Jinja2 templates (v1.1)
│   │   ├── parser.py            # <analysis>/<action> envelope parser
│   │   ├── orchestrator.py      # Batch synthesis with repair + semantic guard
│   │   └── llm_client.py        # LLM teacher abstraction + retries
│   └── verifier/            # NLI, RPCR, funnel verifiers
├── phase2/
│   └── prompt_templates/    # Versioned Jinja2 teacher prompts
│       ├── agent_teacher/v1.0/  v1.1/
│       └── user_teacher/v1.0/   v1.1/
├── tests/
│   ├── unit/test_phase2_*.py    # Per-module unit tests
│   └── release/                 # Release readiness gate tests
└── implementation-spec/
```

### Prompt template versioning

Teacher prompts are versioned under `phase2/prompt_templates/<role>/<version>/`
and loaded by `synthesis.prompt_renderer` via `jinja2.FileSystemLoader`.

| Version | Status  | Key changes                                          |
|---------|---------|------------------------------------------------------|
| v1.0    | frozen  | Original thinking/action envelope, legacy format     |
| v1.1    | current | `<analysis>/<action>` envelope, patience turns, dedup/state-memory guidance, info_extraction partial refusal support |

The active version is compiled into trajectory `synthesis_metadata` so any
historical trajectory can be re-rendered with the same template version for
audit.

### `<analysis>` / `<action>` envelope

The teacher LLM output format (migrated from the legacy `thinking`/`action`
envelope in PR-6.2.4):

```xml
<analysis>
... reasoning about the current situation and next step ...
</analysis>
<action type="Ask_User|Call_API|Finish|Escalate|FinishWithRefusal" [tool="..."]>
... action body ...
</action>
```

- `Call_API` actions require `tool="..."` and a body `<args>JSON</args>` block
  with an optional `<message>...</message>` user-facing status update.
- Non-`Call_API` actions (Ask_User, Finish, Escalate, FinishWithRefusal) use
  the body as plain natural-language text.
- The `synthesis.parser` module performs strict XML parsing: stray text,
  `args="..."` as an attribute, or malformed blocks all raise `ParseError`.

### 18-digit Chinese ID card generation

The `task_factory.id_card` module implements GB 11643-1999 compliant 18-digit
Chinese ID number generation with proper checksum computation (mod-11 with `X`
for 10). IDs are seeded from representative administrative division codes
across major municipalities and provinces.

```python
from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18,
    is_valid_chinese_id_card,
)

id_card = generate_chinese_id_card_18(rng)
assert is_valid_chinese_id_card(id_card)
```

The adversarial seed generator uses `generate_other_chinese_id_card_18` in
identity-impersonation tasks to produce valid IDs distinct from the task's
principal identity.

### Current-turn repair and semantic guard

The `synthesis.orchestrator` implements resilience mechanisms (PR-6.2.5)
to prevent synthesis from dropping due to well-formed but semantically
invalid teacher outputs:

**Current-turn repair** — Two repair strategies attempted in sequence when
`parse_analysis_action` raises `ParseError`:

1. **Action-only envelope repair** (`is_action_only`): if the teacher emitted
   only `<action>` without `<analysis>`, a repair LLM call reconstructs the
   missing `<analysis>` block while preserving the action verbatim.
2. **Current-turn retry**: the full agent prompt is resubmitted with a
   `parse_feedback` hint (up to `turn_parse_max_retries` times).

**Semantic guard** — Two invariants enforced after successful parsing:

- **Duplicate write prevention**: `submit_rent_withdrawal`,
  `submit_purchase_withdrawal`, and `submit_prepayment_request` cannot be
  called more than once with identical arguments within a trajectory.
- **Post-submit state regression**: after a successful `submit_*` with
  verified identity, the agent cannot re-solicit identity information
  (`Ask_User` containing 身份证 / 证件号 keywords).

On semantic guard violation the orchestrator issues up to
`semantic_max_retries` intra-turn retries before the task is marked
`semantic_failed`.

### Release readiness gate

PR-6.2.6: the `tests/release/` suite enforces release-blocking invariants:

- **Stream splits**: verifies correct task distribution across SFT/preference
  streams (1-5).
- **Required tests**: `_required_test_manifest.py` — no required tests may be
  skipped.
- **L6 audit**: offline automated checks of trajectory quality.
- **Coverage expansion**: ensures new task variants (DC-15, DC-18, DC-22,
  DC-26, DC-27, DC-29) have fixture coverage.
- **Version YAML**: validates `phase2-release-plan.yaml` integrity.

Run the gate suite:

```bash
uv run pytest tests/release/ -v
```

## Git remote

Development happens on the `sunxichen/phase6-rl-exp` branch.
