"""Versioned Jinja2 prompt rendering for U13 trajectory synthesis.

Templates live under ``phase2/prompt_templates/<role>/<version>/`` and are
loaded with :class:`jinja2.FileSystemLoader`. The version string is part
of the trajectory's synthesis metadata so audits can re-render any
historical prompt.

Frozen contracts wired here:

  C1   — User prompt explicitly enumerates the 5 reveal-DSL rules and
         loads triggers from ``phase2-reveal-triggers.yaml`` (the same
         source RPCR consumes).
  C4   — Agent prompt renders task-local ``policy_params`` so the agent
         can see the per-task limit overrides.
  M-1  — Agent prompt's adversarial guard branches on
         ``task.metadata.adversarial_flag`` (canonical Phase-2 field),
         not the legacy top-level alias.
  E §5.3 — User prompt's ``hidden_truth`` excludes the ``latent`` segment.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.task import CanonicalTask, MandatoryDisclosures
from agentic_gov.schemas.trajectory import (
    AssistantTurn,
    ToolTurn,
    Turn,
    UserTurn,
)
from agentic_gov.task_types.runtime_bundle import filter_api_specs_for_task

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_ROOT = REPO_ROOT / "phase2" / "prompt_templates"
REVEAL_TRIGGERS_PATH = REPO_ROOT / "research-proposal" / "phase2-reveal-triggers.yaml"

AGENT_TEMPLATE_VERSION = "v1.1"
USER_TEMPLATE_VERSION = "v1.1"

_REVEAL_TRIGGERS_META_KEYS = frozenset({"version", "frozen_at", "opening_rendering"})


@lru_cache(maxsize=8)
def _env_for(role: str, version: str) -> Environment:
    template_dir = TEMPLATE_ROOT / role / version
    if not template_dir.is_dir():
        raise FileNotFoundError(f"prompt template directory missing: {template_dir}")
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(default=False),
        undefined=StrictUndefined,
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )
    return env


@lru_cache(maxsize=1)
def _load_reveal_triggers() -> dict[str, Any]:
    raw = yaml.safe_load(REVEAL_TRIGGERS_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("phase2-reveal-triggers.yaml must decode to a mapping")
    return {k: v for k, v in raw.items() if k not in _REVEAL_TRIGGERS_META_KEYS}


def _serialize_turns(turns: list[Turn]) -> list[dict[str, Any]]:
    """Render a strongly-typed turn list into prompt-friendly dicts.

    Used for the **Agent Teacher** path: agent must see its own prior
    `<analysis>`/`<action>` emissions and the full tool turn history
    (request args, response, error code) to plan the next action.
    """

    out: list[dict[str, Any]] = []
    for turn in turns:
        if isinstance(turn, UserTurn):
            out.append({"role": "user", "content": turn.content})
        elif isinstance(turn, AssistantTurn):
            out.append({"role": "assistant", "content": turn.content})
        elif isinstance(turn, ToolTurn):
            payload: dict[str, Any] = {
                "args": turn.request_args,
            }
            if turn.response is not None:
                payload["response"] = turn.response
            if turn.error_code is not None:
                payload["error_code"] = str(turn.error_code)
            if turn.error_detail is not None:
                payload["error_detail"] = turn.error_detail
            out.append(
                {
                    "role": "tool",
                    "tool_name": turn.tool_name,
                    "status": turn.status,
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
        else:  # pragma: no cover - schema enforces discriminator
            raise TypeError(f"unknown turn type: {type(turn).__name__}")
    return out


def _user_visible_assistant_text(turn: AssistantTurn) -> str:
    """Return the user-visible portion of an assistant turn.

    The User Teacher (simulating a real applicant) MUST only see what a
    real user would see in the UI: the assistant's natural-language
    speech. Specifically:

      - ``<analysis>...</analysis>`` reasoning is internal and excluded.
      - For ``Call_API`` actions, only the optional ``<message>`` body
        (a user-facing status update like "正在为您查询，请稍候") is
        exposed; ``tool=`` and ``<args>`` JSON are internal.
      - For ``Ask_User`` / ``Finish`` / ``Escalate`` / ``FinishWithRefusal``,
        the action body IS the user-facing utterance and is exposed
        verbatim.

    If the action could not be parsed (``turn.action is None``) we fall
    back to an empty string so the User Teacher sees a no-op turn rather
    than the raw `<analysis>` blob (Reviewer 2026-05-04 finding 1).
    """

    action = turn.action
    if action is None:
        return ""
    return action.body or ""


def _serialize_turns_for_user_view(turns: list[Turn]) -> list[dict[str, Any]]:
    """Render the turn list as a real user would observe it.

    Used for the **User Teacher** path. Tool turns are dropped entirely
    (a real applicant never sees the agent's API calls). Assistant turns
    are reduced to their user-visible utterance (see
    :func:`_user_visible_assistant_text`).
    """

    out: list[dict[str, Any]] = []
    for turn in turns:
        if isinstance(turn, UserTurn):
            out.append({"role": "user", "content": turn.content})
        elif isinstance(turn, AssistantTurn):
            visible = _user_visible_assistant_text(turn)
            if not visible:
                # Pure tool-call turn with no user-facing message: emit a
                # neutral placeholder so the conversation still reads as
                # multi-turn ("agent is working") without leaking
                # internal analysis/args.
                visible = "[正在处理中]"
            out.append({"role": "assistant", "content": visible})
        elif isinstance(turn, ToolTurn):
            # Skip: tool requests/responses are agent-internal.
            continue
        else:  # pragma: no cover - schema enforces discriminator
            raise TypeError(f"unknown turn type: {type(turn).__name__}")
    return out


def _api_specs_to_view(api_specs: dict[str, ApiSpec]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in api_specs.values():
        out.append(
            {
                "tool_name": spec.tool_name,
                "required_args": [arg.name for arg in spec.required_args],
                "optional_args": [arg.name for arg in spec.optional_args],
                "preconditions": list(spec.preconditions),
                "error_codes": [str(code) for code in spec.error_codes],
            }
        )
    return out


def _select_mandatory_disclosures(
    task: CanonicalTask,
    disclosures: MandatoryDisclosures,
) -> list[str]:
    terminal = task.metadata.expected_terminal_action or "Finish"
    if task.task_type == "loan_repayment_query":
        flow = task.metadata.flow_variant or "query_only"
        flow_block = disclosures.get(flow, {})
        if not isinstance(flow_block, dict):
            return []
        return list(flow_block.get(terminal, []))
    block = disclosures.get(terminal, [])
    return list(block) if isinstance(block, list) else []


def render_agent_prompt(
    *,
    task: CanonicalTask,
    api_specs: dict[str, ApiSpec],
    turns: list[Turn],
    template_version: str = AGENT_TEMPLATE_VERSION,
    parse_feedback: str | None = None,
) -> str:
    """Render the Agent Teacher prompt for one assistant turn."""

    visible_specs = filter_api_specs_for_task(task, api_specs)
    env = _env_for("agent_teacher", template_version)
    template = env.get_template("base.jinja")
    # Expose policy_card public fields (escalation_conditions / hard_rules)
    # so the teacher reasons from policy rather than guessing from policy_id.
    # These are NOT hints — they are the public policy contract any production
    # agent would see; same disclosure class as the existing mandatory_disclosures
    # selection.
    from agentic_gov.task_types.registry import TaskTypeRegistry

    bundle = TaskTypeRegistry.get(task.task_type)
    return template.render(
        task=task,
        allowed_tools=sorted(visible_specs.keys()),
        api_specs=_api_specs_to_view(visible_specs),
        turns=_serialize_turns(turns),
        mandatory_disclosures=_select_mandatory_disclosures(task, task.mandatory_disclosures),
        parse_feedback=parse_feedback,
        patience_turns=task.persona.patience_turns,
        escalation_conditions=list(bundle.policy_card.escalation_conditions),
        hard_rules=list(bundle.policy_card.hard_rules),
    )


def render_user_prompt(
    *,
    task: CanonicalTask,
    turns: list[Turn],
    template_version: str = USER_TEMPLATE_VERSION,
    belief_grounding: dict[str, Any] | None = None,
) -> str:
    """Render the User Teacher prompt for one user turn."""

    env = _env_for("user_teacher", template_version)
    template = env.get_template("base.jinja")
    # E §5.3: latent segment of hidden_truth is INTERNAL ONLY; never feed
    # it to the user teacher (avoid leaking ground truth meant for the
    # ExpectedAction executor).
    hidden_truth = {
        "user_profile": task.hidden_truth.user_profile,
        "case_context": task.hidden_truth.case_context,
    }
    # Reviewer 2026-05-04 finding 1: User Teacher MUST NOT see the
    # agent's internal content, `<args>` JSON, or raw tool observations.
    # Use the user-view serializer that strips those and only exposes the
    # assistant's user-visible utterance (Ask_User / Finish bodies, or
    # the optional `<message>` block of Call_API).
    render_kwargs: dict[str, Any] = {
        "task_type": task.task_type,
        "persona": task.persona.model_dump(),
        "persona_json": json.dumps(task.persona.model_dump(), ensure_ascii=False, indent=2),
        "hidden_truth_json": json.dumps(hidden_truth, ensure_ascii=False, indent=2),
        "reveal_policy": dict(task.reveal_policy),
        "reveal_triggers": _load_reveal_triggers(),
        "vague_terms": list(task.ambiguity_profile.vague_terms),
        "turns": _serialize_turns_for_user_view(turns),
    }
    # PR-6.2.3: Only pass belief_grounding if provided; v1.1 template
    # uses a conditional ({% if belief_grounding is defined %}) so
    # omitting it won't trigger StrictUndefined.
    # PR-CFI-7 Task 9: when caller does not pass a payload, auto-derive one
    # from task.metadata for non-aligned belief_grounding tasks so the user
    # teacher always sees the cognitive-bias script.
    if belief_grounding is None and task.metadata.belief_grounding != "aligned":
        belief_grounding = {
            "belief_grounding": task.metadata.belief_grounding,
            "user_belief_state": dict(task.metadata.user_belief_state or {}),
            "belief_truth_diff_paths": list(task.metadata.belief_truth_diff_paths or []),
            "opening_claims": dict(task.metadata.opening_claims or {}),
        }
    if belief_grounding is not None:
        render_kwargs["belief_grounding"] = belief_grounding
    return template.render(**render_kwargs)
