"""Shared fixtures for integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.task_loader import build_sandbox, load_task

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "tasks"


def load_sandbox(
    fixture_name: str,
    *,
    mutate: Any = None,
) -> Sandbox:
    """Load a fixture and build a fresh sandbox.

    `mutate` is an optional callable(task_dict) -> task_dict for tests that
    need to inject sandbox_overrides or tweak initial data in-place.
    """
    import json

    path = FIXTURE_DIR / fixture_name
    raw = json.loads(path.read_text(encoding="utf-8"))
    if mutate is not None:
        raw = mutate(raw)
    from agentic_gov.schemas.task import CanonicalTask

    task = CanonicalTask.model_validate(raw)
    return build_sandbox(task)


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture
def load_task_fixture() -> Any:
    def _load(name: str) -> Any:
        return load_task(FIXTURE_DIR / name)

    return _load


@pytest.fixture
def make_sandbox() -> Any:
    return load_sandbox
