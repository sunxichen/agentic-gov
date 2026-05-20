"""B5 — Shared single-source-of-truth ``<analysis>``/``<action>`` parser.

This is the **only** parser for the H-2 teacher emission envelope used
across the codebase.  It is consumed by:

* Phase 2 synthesis L0 funnel (re-exported via ``agentic_gov.synthesis.parser``).
* Phase 3 L1 format eval / L2 next-action eval.
* Phase 6 GRPO rollout (Agent output parsing) + L0 reward check.
* Phase 7 final eval harness.

Any module that wants to inspect ``<analysis>``/``<action>`` text MUST
``from agentic_gov.verifier.format import parse_analysis_action`` —
introducing a parallel parser is considered a design violation per
``phase3-engineering-implementation-plan.md`` §0/§6.

The implementation is moved verbatim from the original
``agentic_gov.synthesis.parser`` (the legacy module is preserved as a
thin re-export shim for backwards-compatible imports during the Phase 2
data run).  The contract — the canonical envelope, the rejection of
``args="..."`` as an attribute, the per-action body rules — is frozen.

Frozen contract (E §5.1 / §5.2 — revised 2026-05-04 per Reviewer B1,
migrated to ``<analysis>`` per PR-6.2.4):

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
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

from agentic_gov.schemas.trajectory import AssistantAction

# ---------------------------------------------------------------------------
# Format parser version.
#
# Bump this whenever the parser semantics change; see plan §6.3 — Stream ①
# must be re-validated when the version changes.
# ---------------------------------------------------------------------------
FORMAT_PARSER_VERSION = "v1.0"


class ParseError(Exception):
    """Raised on any deviation from the canonical envelope.

    The canonical owner of this exception class is
    :mod:`agentic_gov.verifier.format`.  It is also re-exported from
    :mod:`agentic_gov.synthesis.errors` (and from the legacy
    :mod:`agentic_gov.synthesis.parser` shim) so existing
    ``from agentic_gov.synthesis.errors import ParseError`` and
    ``except ParseError`` clauses keep working unchanged — they all
    refer to *this same class*.
    """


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


def _strict_parse_attrs(raw: str) -> dict[str, str]:
    """Parse ``key="value"`` pairs and reject any unconsumed text."""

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
    Any other shape — missing block, multiple blocks, stray text outside the
    envelope, or attribute-form ``args="..."`` — is a hard reject.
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
    """Detect an *action-only* envelope (no ``<analysis>``, single ``<action>``).

    Used by the Phase 2 orchestrator for action-only envelope repair before
    falling back to current-turn retry (PR-6.2.5).
    """

    if not isinstance(raw, str) or not raw.strip():
        return False, None
    if _ANALYSIS_RE.search(raw):
        return False, None
    action_matches = list(_ACTION_RE.finditer(raw))
    if len(action_matches) != 1:
        return False, None
    action_match = action_matches[0]

    before = raw[: action_match.start()].strip()
    after = raw[action_match.end() :].strip()
    if before or after:
        return False, None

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


__all__ = [
    "FORMAT_PARSER_VERSION",
    "ParseError",
    "is_action_only",
    "parse_analysis_action",
]
