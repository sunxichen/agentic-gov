"""Pytest-wide setup for the agentic-gov test suite.

Phase 2 Step 4.5: U4/U6 opening generation now requires either an
OpenAI-compatible API key (for the LLM path) or an explicit opt-in to
the deterministic offline rich-template path. Unit tests should not
hit the live LLM, so we force the offline path here and unset any
real API key inherited from the developer's shell.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def _force_offline_opening_path(tmp_path_factory: pytest.TempPathFactory) -> None:
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    os.environ.pop("AGENTIC_GOV_OPENING_OFFLINE", None)
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(tmp_path_factory.mktemp("opening-cache"))
    # Avoid accidental live calls during the test suite even if the
    # developer has the key exported in their shell.
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("OPENAI_KEY", None)
    # U9 L3 tagger: use the deterministic rules backend in tests so synthesis
    # tests never attempt to load ML model weights.
    os.environ.setdefault("AGENTIC_GOV_U9_BACKEND", "rules_v1")
