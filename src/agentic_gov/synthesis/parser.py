"""Legacy import shim — the real parser now lives in :mod:`agentic_gov.verifier.format`.

This module is retained so that the Phase 2 orchestrator, batch_runner,
and any external scripts that already ``from agentic_gov.synthesis.parser
import parse_analysis_action`` keep working unchanged while Stage D is
mid-flight.

Phase 3+ code SHOULD import directly from
:mod:`agentic_gov.verifier.format` (see B5 in
``phase3-engineering-implementation-plan.md``).  The shim will be removed
once every synthesis-side import has been migrated.
"""

from __future__ import annotations

from agentic_gov.verifier.format import (
    FORMAT_PARSER_VERSION,
    ParseError,
    is_action_only,
    parse_analysis_action,
)

__all__ = [
    "FORMAT_PARSER_VERSION",
    "ParseError",
    "is_action_only",
    "parse_analysis_action",
]
