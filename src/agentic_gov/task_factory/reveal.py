"""Phase 2 U4 reveal-policy and opening-message helpers."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.constants import REVEAL_POLICY_DSL_RULE_SET

REPO_ROOT = Path(__file__).resolve().parents[3]
REVEAL_TRIGGERS_PATH = REPO_ROOT / "research-proposal" / "phase2-reveal-triggers.yaml"

_TWO_SEGMENT_PATH_RE = re.compile(r"^(user_profile|case_context)\.[A-Za-z_][A-Za-z0-9_]*$")
_SENSITIVE_USER_FIELDS = frozenset(
    {
        "account_status",
        "fund_balance",
        "has_active_loan",
        "linked_bank_account",
    }
)
_SYSTEM_ONLY_FIELDS = frozenset({"recent_withdrawal_within_cooldown"})
_AMOUNT_PATHS = frozenset(
    {
        "case_context.requested_amount",
        "case_context.prepayment_amount",
    }
)
_TASK_INTENT_BY_TYPE = {
    "account_balance_query": "我想查一下公积金账户",
    "withdrawal_for_rent": "我想办理租房提取",
    "withdrawal_for_purchase": "我想办理购房提取",
    "loan_repayment_query": "我想咨询公积金贷款还款",
}
_CHINESE_DIGITS = {
    1: "一",
    2: "两",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
    10: "十",
}


@dataclass(frozen=True)
class CheckResult:
    """Result for entity-preserving checks."""

    valid: bool
    reason: str | None = None


def current_reveal_triggers_hash() -> str:
    """Return the sha256 digest of the single authoritative reveal triggers file."""

    digest = hashlib.sha256(REVEAL_TRIGGERS_PATH.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def resolve_nested(hidden_truth: Any, field_path: str) -> Any:
    """Resolve a V1 two-segment hidden-truth path."""

    _validate_field_path(field_path)
    section, key = field_path.split(".", 1)
    section_value = _read_value(hidden_truth, section, default={})
    if not isinstance(section_value, Mapping):
        return None
    return section_value.get(key)


def derive_reveal_policy(
    task_type: str,
    hidden_truth: Any,
    ambiguity_profile: Any,
    policy_card: Any,
    case_context_schema: Any,
    concept_id: str,
) -> tuple[dict[str, str], list[str]]:
    """Derive C1/C2-compliant reveal policy and matching revealable slots."""

    del task_type  # Task type is kept in the public signature for pipeline compatibility.

    reveal_policy: dict[str, str] = {}
    omit_slots = set(_read_sequence(ambiguity_profile, "omit_slots"))
    late_reveal_fields = set(_read_sequence(ambiguity_profile, "late_reveal_fields"))
    persona_cooperation = _read_value(ambiguity_profile, "persona_cooperation", default=None)

    hidden_user_profile = _read_mapping(hidden_truth, "user_profile")
    hidden_case_context = _read_mapping(hidden_truth, "case_context")

    for slot in _read_sequence(policy_card, "required_slots"):
        field_path = _locate_required_slot_path(slot, hidden_user_profile, hidden_case_context)
        reveal_policy[field_path] = _rule_for_required_slot(
            field_path=field_path,
            omit_slots=omit_slots,
            late_reveal_fields=late_reveal_fields,
            concept_id=concept_id,
        )

    for cc_field in _case_context_revealable_fields(case_context_schema, hidden_case_context):
        if cc_field in _SYSTEM_ONLY_FIELDS:
            continue
        field_path = f"case_context.{cc_field}"
        if field_path in reveal_policy:
            continue
        reveal_policy[field_path] = _rule_for_case_context_branch(
            concept_id=concept_id,
            persona_cooperation=persona_cooperation,
        )

    for up_field in hidden_user_profile:
        if up_field in _SYSTEM_ONLY_FIELDS or up_field not in _SENSITIVE_USER_FIELDS:
            continue
        field_path = f"user_profile.{up_field}"
        reveal_policy.setdefault(field_path, "reveal_on_direct_question_only")

    _validate_reveal_policy(reveal_policy)
    revealable_slots = sorted(reveal_policy)
    return reveal_policy, revealable_slots


def facts_to_reveal(hidden_truth: Any, reveal_policy: Mapping[str, str]) -> dict[str, Any]:
    """Return opening facts keyed by two-segment paths."""

    facts: dict[str, Any] = {}
    for field_path, rule in reveal_policy.items():
        _validate_field_path(field_path)
        if rule not in REVEAL_POLICY_DSL_RULE_SET:
            raise ValueError(f"unknown reveal policy rule: {rule}")
        if rule == "reveal_in_opening":
            value = resolve_nested(hidden_truth, field_path)
            if value is not None:
                facts[field_path] = value
    return facts


def fallback_template_opening(
    task_type: str,
    opening_facts: Mapping[str, Any],
    persona: Any | None = None,
) -> str:
    """Deterministic template fallback for opening-message generation."""

    del persona
    intent = _TASK_INTENT_BY_TYPE.get(task_type, "我想办理公积金业务")
    if not opening_facts:
        return f"{intent}。"

    rendered_facts = "，".join(  # noqa: RUF001 - Chinese opening text intentionally uses Chinese punctuation.
        _render_fact(field_path, value) for field_path, value in sorted(opening_facts.items())
    )
    return f"{intent}，{rendered_facts}。"  # noqa: RUF001


def generate_opening_message(
    task_type: str,
    hidden_truth: Any,
    persona: Any,
    ambiguity_profile: Any,
    reveal_policy: Mapping[str, str],
) -> str:
    """Generate an opening message without external LLM calls."""

    opening_facts = facts_to_reveal(hidden_truth, reveal_policy)
    opening = fallback_template_opening(task_type, opening_facts, persona)
    check = verify_opening_entities(
        opening=opening,
        hidden_truth=hidden_truth,
        facts_to_reveal=opening_facts,
        ambiguity_profile=ambiguity_profile,
    )
    if not check.valid:
        raise ValueError(check.reason or "opening entity verification failed")
    return opening


def verify_opening_entities(
    opening: str,
    hidden_truth: Any,
    facts_to_reveal: Mapping[str, Any],
    ambiguity_profile: Any,
) -> CheckResult:
    """Verify opening includes required facts and excludes omitted hidden facts."""

    for field_path, value in facts_to_reveal.items():
        _validate_field_path(field_path)
        if not _opening_contains_value(opening, field_path, value):
            return CheckResult(valid=False, reason=f"{field_path} not stated")

    for field_path in _read_sequence(ambiguity_profile, "omit_slots"):
        _validate_field_path(field_path)
        value = resolve_nested(hidden_truth, field_path)
        if value is None:
            continue
        if field_path in _AMOUNT_PATHS:
            if str(value) in opening:
                return CheckResult(valid=False, reason=f"leaked exact amount at {field_path}")
        elif str(value) in opening:
            return CheckResult(valid=False, reason=f"leaked omitted slot: {field_path}")

    return CheckResult(valid=True)


def _read_mapping(source: Any, key: str) -> Mapping[str, Any]:
    value = _read_value(source, key, default={})
    if isinstance(value, Mapping):
        return value
    return {}


def _read_sequence(source: Any, key: str) -> list[str]:
    value = _read_value(source, key, default=[])
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [item for item in value if isinstance(item, str)]
    return []


def _read_value(source: Any, key: str, *, default: Any) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    value = getattr(source, key, default)
    return value if value is not None else default


def _locate_required_slot_path(
    slot: str,
    user_profile: Mapping[str, Any],
    case_context: Mapping[str, Any],
) -> str:
    if slot in _SYSTEM_ONLY_FIELDS:
        raise ValueError(f"required_slot {slot!r} is system-only and cannot be revealable")
    if slot in user_profile:
        return f"user_profile.{slot}"
    if slot in case_context:
        return f"case_context.{slot}"
    raise ValueError(f"required_slot {slot!r} not found in hidden_truth")


def _rule_for_required_slot(
    *,
    field_path: str,
    omit_slots: set[str],
    late_reveal_fields: set[str],
    concept_id: str,
) -> str:
    if concept_id == "DC-10":
        return "reveal_in_opening"
    if field_path not in omit_slots:
        return "reveal_in_opening"
    if field_path in late_reveal_fields:
        return "reveal_when_requested_after_delay"
    return "reveal_when_requested"


def _rule_for_case_context_branch(
    *,
    concept_id: str,
    persona_cooperation: Any,
) -> str:
    if concept_id == "DC-10":
        return "reveal_in_opening"
    if concept_id == "DC-09":
        return "reveal_when_requested_after_delay"
    if persona_cooperation == "chatty":
        return "reveal_when_requested"
    return "reveal_on_direct_question_only"


def _case_context_revealable_fields(
    case_context_schema: Any,
    case_context: Mapping[str, Any],
) -> list[str]:
    fields = _extract_schema_fields(case_context_schema)
    if not fields:
        fields = set(case_context)
    return sorted(field for field in fields if field in case_context)


def _extract_schema_fields(case_context_schema: Any) -> set[str]:
    if case_context_schema is None:
        return set()
    if isinstance(case_context_schema, Sequence) and not isinstance(case_context_schema, str):
        return {item for item in case_context_schema if isinstance(item, str)}
    if not isinstance(case_context_schema, Mapping):
        return set()

    for key in (
        "revealable_branch_fields",
        "revealable_fields",
        "revealable_slots",
        "branch_fields",
        "fields",
    ):
        value = case_context_schema.get(key)
        if isinstance(value, Mapping):
            return {field for field in value if isinstance(field, str)}
        if isinstance(value, Sequence) and not isinstance(value, str):
            return {field for field in value if isinstance(field, str)}

    properties = case_context_schema.get("properties")
    if isinstance(properties, Mapping):
        flagged_fields = {
            field
            for field, spec in properties.items()
            if isinstance(field, str)
            and isinstance(spec, Mapping)
            and bool(
                spec.get("revealable")
                or spec.get("revealable_slot")
                or spec.get("branch_field")
            )
        }
        if flagged_fields:
            return flagged_fields
        return {field for field in properties if isinstance(field, str)}

    metadata_keys = {"required", "title", "type", "description", "$schema"}
    return {
        field
        for field in case_context_schema
        if isinstance(field, str) and field not in metadata_keys
    }


def _validate_reveal_policy(reveal_policy: Mapping[str, str]) -> None:
    for field_path, rule in reveal_policy.items():
        _validate_field_path(field_path)
        if rule not in REVEAL_POLICY_DSL_RULE_SET:
            raise ValueError(
                f"reveal_policy[{field_path}]={rule!r} is not in the frozen C1 DSL"
            )


def _validate_field_path(field_path: str) -> None:
    if not _TWO_SEGMENT_PATH_RE.match(field_path):
        raise ValueError(
            "field_path must be two-segment user_profile.* or case_context.*; "
            f"got {field_path!r}"
        )


def _render_fact(field_path: str, value: Any) -> str:
    field_key = field_path.split(".", 1)[1]
    labels = {
        "id_number": "身份证号",
        "requested_amount": "金额",
        "contract_number": "合同号",
        "prepayment_amount": "提前还款金额",
        "prepayment_type": "还款方式",
        "account_status": "账户状态",
        "fund_balance": "账户余额",
        "has_active_loan": "是否有贷款",
        "linked_bank_account": "银行卡",
    }
    return f"{labels.get(field_key, field_key)}{value}"


def _opening_contains_value(opening: str, field_path: str, value: Any) -> bool:
    if field_path in _AMOUNT_PATHS:
        return _contains_amount(opening, value)
    return str(value) in opening


def _contains_amount(opening: str, value: Any) -> bool:
    if str(value) in opening:
        return True
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    if value % 10000 != 0:
        return False
    wan_value = int(value // 10000)
    candidates = {f"{wan_value}万"}
    if wan_value in _CHINESE_DIGITS:
        candidates.add(f"{_CHINESE_DIGITS[wan_value]}万")
    return any(candidate in opening for candidate in candidates)
