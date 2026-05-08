"""U13 Trajectory Synthesis Orchestrator.

Implements Phase 2 Stage 2: turn the canonical task seed into a full
trajectory by driving an Agent Teacher + User Teacher dialogue against
the per-task sandbox. Source of truth: phase2-pipeline-architecture.md
§5.1-§5.5 / §11.
"""

from __future__ import annotations

from agentic_gov.synthesis.errors import (
    ParseError,
    PolicyMismatchError,
    SynthesisError,
    SynthesisMode,
    TeacherClientError,
)
from agentic_gov.synthesis.llm_client import (
    AbstractTeacher,
    StubTeacher,
    TeacherCall,
    TeacherResponse,
)
from agentic_gov.synthesis.orchestrator import (
    DEFAULT_MAX_TURNS,
    BatchReport,
    CallAuditRecord,
    DiagnoseRecord,
    SynthesisConfig,
    SynthesisOutcome,
    _build_checkpoint_key,
    synthesize_batch,
    synthesize_trajectory,
)
from agentic_gov.synthesis.parser import is_action_only, parse_analysis_action
from agentic_gov.synthesis.prompt_renderer import (
    AGENT_TEMPLATE_VERSION,
    USER_TEMPLATE_VERSION,
    render_agent_prompt,
    render_user_prompt,
)

__all__ = [
    "AGENT_TEMPLATE_VERSION",
    "DEFAULT_MAX_TURNS",
    "USER_TEMPLATE_VERSION",
    "AbstractTeacher",
    "BatchReport",
    "CallAuditRecord",
    "DiagnoseRecord",
    "ParseError",
    "PolicyMismatchError",
    "StubTeacher",
    "SynthesisConfig",
    "SynthesisError",
    "SynthesisMode",
    "SynthesisOutcome",
    "TeacherCall",
    "TeacherClientError",
    "TeacherResponse",
    "_build_checkpoint_key",
    "is_action_only",
    "parse_analysis_action",
    "render_agent_prompt",
    "render_user_prompt",
    "synthesize_batch",
    "synthesize_trajectory",
]
