"""Dynamic import shims for Step 7 / U16 + U17 expected public entrypoints.

The Step 7 implementation brief names these public APIs but they are not
yet implemented. Tests resolve them lazily so module-level collection is
not blocked. ``require_attr`` fails the calling test if the symbol cannot
be located in any of the candidate module paths.

Candidate module paths follow the brief's natural namespace conventions
(`agentic_gov.release.<area>`, `agentic_gov.u16.<area>`). Implementations
may pick different paths; if they do, update this shim to the real path.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from typing import Any


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def resolve_attr(name: str, candidates: Iterable[str]) -> Any | None:
    """Return ``getattr(mod, name)`` for the first candidate that exposes it."""
    for mod_name in candidates:
        mod = _try_import(mod_name)
        if mod is None:
            continue
        if hasattr(mod, name):
            return getattr(mod, name)
    return None


def require_attr(name: str, candidates: Iterable[str]) -> Any:
    attr = resolve_attr(name, candidates)
    if attr is None:
        import pytest

        pytest.fail(
            f"required public entrypoint `{name}` not found in any of: "
            f"{list(candidates)}. Step 7 / U16 + U17 implementation incomplete.",
            pytrace=False,
        )
    return attr


# Canonical candidate locations (best guess; update when implementation lands).
STREAM1_MODULES = (
    "agentic_gov.release.stream1",
    "agentic_gov.release.stream1_split",
    "agentic_gov.release",
)
STREAM2_MODULES = (
    "agentic_gov.release.stream2",
    "agentic_gov.release.simulator_sft",
    "agentic_gov.release",
)
STREAM3_MODULES = (
    "agentic_gov.release.stream3",
    "agentic_gov.release.nli_calibration",
    "agentic_gov.release",
)
STREAM5_MODULES = (
    "agentic_gov.release.stream5",
    "agentic_gov.release.agent_fixed_eval",
    "agentic_gov.release",
)
COVERAGE_MODULES = (
    "agentic_gov.release.coverage_expansion",
    "agentic_gov.release.coverage",
    "agentic_gov.release",
)
VERSION_MODULES = (
    "agentic_gov.release.version_yaml",
    "agentic_gov.release.version",
    "agentic_gov.release",
)
L6_MODULES = (
    "agentic_gov.release.l6_audit",
    "agentic_gov.release.l6",
    "agentic_gov.release",
)
GATE_MODULES = (
    "agentic_gov.release.gate",
    "agentic_gov.release.release_gate",
    "agentic_gov.release",
)
U16_MODULES = (
    "agentic_gov.u16.rpcr_eval_set",
    "agentic_gov.u16",
    "agentic_gov.release.rpcr_eval",
)
