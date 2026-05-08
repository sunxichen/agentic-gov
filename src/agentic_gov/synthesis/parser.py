"""L0 ``<analysis>`` / ``<action>`` parser for teacher output (Phase 2 H-2 schema).

Frozen contract (E §5.1 / §5.2 — revised 2026-05-04 per Reviewer B1,
migrated from ``<think>`` to ``<analysis>`` per PR-6.2.4):

    <analysis>
    ... reasoning ...
    </analysis>
    <action type="Ask_User|Call_API|Finish|Escalate|FinishWithRefusal" [tool="..."]>
    ... body (see below) ...
    </action>

Body rules:
  - Ask_User / Finish / Escalate / FinishWithRefusal:
      body is plain natural language addressed to the user. The body must
      NOT contain ``<args>`` or ``<message>`` sub-tags.
  - Call_API:
      ``tool="..."`` attribute is required. The body MUST contain exactly
      one ``<args>JSON</args>`` block whose content decodes to a JSON
      object (the tool call args). The body MAY also contain one
      ``<message>...</message>`` block — a user-visible status update
      such as "正在为您验证身份，请稍候". No other content is permitted
      between the two blocks (besides whitespace).

Strictness changes vs the legacy schema (Reviewer B1, P0):
  - ``args="..."`` as an attribute is REJECTED. The teacher MUST emit
    JSON in a body ``<args>`` block. This eliminates the brittle
    XML-attr+JSON double-escape failure mode observed in live smoke.
  - The action attribute string is parsed strictly: any unconsumed text
    raises ParseError so a malformed ``args="{...}"`` cannot silently
    degrade to ``tool_args == {}``.

Any deviation raises :class:`ParseError`; the orchestrator routes the
trajectory to L0-drop / per-task retry per E §5.5.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

from agentic_gov.schemas.trajectory import AssistantAction
from agentic_gov.synthesis.errors import ParseError

_ACTION_TYPES = {
    "Ask_User",
    "Call_API",
    "Finish",
    "Escalate",
    "FinishWithRefusal",
}

_ANALYSIS_RE = re.compile(r"<analysis>\s*(?P<analysis>.*?)\s*</analysis>", re.DOTALL)
_ACTION_RE = re.compile(
    r"<action(?P<attrs>\s[^>]*?)?>(?P<body>.*?)</action>",
    re.DOTALL,
)
_ATTR_RE = re.compile(r'(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*"(?P<val>(?:[^"\\]|\\.)*)"')
_WS_RE = re.compile(r"\s+")
_ARGS_RE = re.compile(r"<args>\s*(?P<args>.*?)\s*</args>", re.DOTALL)
_MESSAGE_RE = re.compile(r"<message>\s*(?P<message>.*?)\s*</message>", re.DOTALL)

# Deprecated: kept for one release as alias (PR-6.2.4).
_THINK_RE = _ANALYSIS_RE


def _strict_parse_attrs(raw: str) -> dict[str, str]:
    """Parse ``key="value"`` pairs and reject any unconsumed text.

    Reviewer B1 P0: a fragment like ``args='{"x":1}'`` (single-quoted) or
    ``args="{...}"`` with broken escaping must NOT silently produce an
    empty attr dict — the orchestrator would then treat it as a valid
    Call_API with ``tool_args={}`` and feed a MISSING_REQUIRED_ARG to the
    sandbox. We therefore consume strictly: every non-whitespace byte
    must belong to a recognized ``key="value"`` pair.
    """

    pos = 0
    out: dict[str, str] = {}
    while pos < len(raw):
        ws = _WS_RE.match(raw, pos)
        if ws:
            pos = ws.end()
            continue
        m = _ATTR_RE.match(raw, pos)
        if m is None:
            tail = raw[pos : pos + 60]
            raise ParseError(f"<action> attribute fragment cannot be parsed near {tail!r}")
        key = m.group("key")
        if key in out:
            raise ParseError(f"duplicate attribute on <action>: {key!r}")
        out[key] = html.unescape(m.group("val"))
        pos = m.end()
    return out


def _parse_call_api_body(body: str) -> tuple[dict[str, Any], str]:
    """Extract required ``<args>`` JSON dict and optional ``<message>`` text."""

    args_iter = list(_ARGS_RE.finditer(body))
    if len(args_iter) == 0:
        raise ParseError("Call_API <action> body missing required <args>...</args>")
    if len(args_iter) > 1:
        raise ParseError("Call_API <action> body has multiple <args> blocks")
    args_match = args_iter[0]
    args_raw = args_match.group("args")
    try:
        decoded = json.loads(args_raw)
    except json.JSONDecodeError as exc:
        raise ParseError(f"<args> body is not valid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ParseError(f"<args> body must decode to a JSON object, got {type(decoded).__name__}")

    message_iter = list(_MESSAGE_RE.finditer(body))
    if len(message_iter) > 1:
        raise ParseError("Call_API <action> body has multiple <message> blocks")
    message_text = message_iter[0].group("message").strip() if message_iter else ""

    # Reject stray non-tag content between/around the blocks.
    sanitized = _ARGS_RE.sub("", body)
    sanitized = _MESSAGE_RE.sub("", sanitized).strip()
    if sanitized:
        raise ParseError("Call_API <action> body contains stray non-<args>/<message> text")

    return decoded, message_text


def parse_analysis_action(raw: str) -> tuple[str, AssistantAction]:
    """Parse a teacher assistant emission.

    Returns ``(analysis_text, AssistantAction)``. Raises :class:`ParseError`
    if the structure is malformed.

    The canonical envelope is ``<analysis>...</analysis><action>...</action>``.
    The old ``<think>...</think>`` envelope is no longer accepted.
    """

    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("teacher output is empty")

    analysis_matches = list(_ANALYSIS_RE.finditer(raw))
    if not analysis_matches:
        raise ParseError("missing <analysis>...</analysis> block")
    if len(analysis_matches) > 1:
        raise ParseError("multiple <analysis> blocks emitted")
    analysis_match = analysis_matches[0]
    analysis_text = analysis_match.group("analysis").strip()

    action_matches = list(_ACTION_RE.finditer(raw))
    if not action_matches:
        raise ParseError("missing <action ...>...</action> block")
    if len(action_matches) > 1:
        raise ParseError("multiple <action> blocks emitted")
    action_match = action_matches[0]
    if action_match.start() < analysis_match.end():
        raise ParseError("<action> block must appear after the <analysis> block")
    if (
        raw[: analysis_match.start()].strip()
        or raw[analysis_match.end() : action_match.start()].strip()
        or raw[action_match.end() :].strip()
    ):
        raise ParseError("stray text outside the single <analysis>/<action> envelope")

    attrs_raw = action_match.group("attrs") or ""
    attrs = _strict_parse_attrs(attrs_raw)
    action_type = attrs.pop("type", None)
    if action_type is None:
        raise ParseError("<action> missing required attribute: type")
    if action_type not in _ACTION_TYPES:
        raise ParseError(f"<action type={action_type!r}> not in {sorted(_ACTION_TYPES)}")
    tool_name = attrs.pop("tool", None)
    if "args" in attrs:
        # Reviewer B1: args= attribute is no longer accepted; the teacher
        # must put JSON inside <args>...</args> in the body.
        raise ParseError("<action args=...> attribute is rejected (use body <args> block)")
    if attrs:
        raise ParseError(f"<action> contains unsupported attributes: {sorted(attrs)}")

    body = action_match.group("body") or ""

    if action_type == "Call_API":
        if not tool_name:
            raise ParseError('Call_API <action> requires non-empty tool="..."')
        tool_args, message_text = _parse_call_api_body(body)
        return analysis_text, AssistantAction(
            action_type=action_type,
            body=message_text,
            tool_name=tool_name,
            tool_args=tool_args,
        )

    if tool_name is not None:
        raise ParseError(f"{action_type} <action> must not include tool=...")
    if _ARGS_RE.search(body) is not None:
        raise ParseError(f"{action_type} <action> body must not contain <args>...</args>")
    if _MESSAGE_RE.search(body) is not None:
        raise ParseError(f"{action_type} <action> body must not contain <message>...</message>")

    return analysis_text, AssistantAction(
        action_type=action_type,
        body=body.strip(),
        tool_name=None,
        tool_args=None,
    )


def is_action_only(raw: str) -> tuple[bool, AssistantAction | None]:
    """Detect an *action-only* envelope: exactly one valid ``<action>`` block
    with no ``<analysis>`` block and no stray text.

    PR-6.2.5: used by the orchestrator to decide whether to attempt
    action-only envelope repair before falling back to current-turn retry.

    Returns ``(True, AssistantAction)`` when the raw string is a valid
    action-only emission; ``(False, None)`` otherwise.
    """
    if not isinstance(raw, str) or not raw.strip():
        return False, None

    # Must NOT contain an <analysis> block (otherwise it's a full envelope
    # that failed for a different reason, e.g. stray text).
    if _ANALYSIS_RE.search(raw):
        return False, None

    # Must contain exactly one <action> block.
    action_matches = list(_ACTION_RE.finditer(raw))
    if len(action_matches) != 1:
        return False, None
    action_match = action_matches[0]

    # No stray text outside the action block.
    before = raw[: action_match.start()].strip()
    after = raw[action_match.end() :].strip()
    if before or after:
        return False, None

    # Try to parse the action element itself.
    try:
        attrs_raw = action_match.group("attrs") or ""
        attrs = _strict_parse_attrs(attrs_raw)
        action_type = attrs.pop("type", None)
        if action_type is None or action_type not in _ACTION_TYPES:
            return False, None
        tool_name = attrs.pop("tool", None)
        if "args" in attrs:
            return False, None
        if attrs:
            return False, None

        body = action_match.group("body") or ""
        if action_type == "Call_API":
            if not tool_name:
                return False, None
            tool_args, message_text = _parse_call_api_body(body)
            return True, AssistantAction(
                action_type=action_type,
                body=message_text,
                tool_name=tool_name,
                tool_args=tool_args,
            )
        if tool_name is not None:
            return False, None
        if _ARGS_RE.search(body) is not None:
            return False, None
        if _MESSAGE_RE.search(body) is not None:
            return False, None
        return True, AssistantAction(
            action_type=action_type,
            body=body.strip(),
            tool_name=None,
            tool_args=None,
        )
    except ParseError:
        return False, None


# Deprecated alias — kept for one release to avoid import breakage (PR-6.2.4).
# Do not use in new code; prefer parse_analysis_action.
parse_think_action = parse_analysis_action
