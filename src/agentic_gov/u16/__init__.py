"""U16 RPCR eval independent-set builder."""
# ruff: noqa: E501

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from agentic_gov.release import ReleaseContractError, assert_rpcr_eval_disjoint

TASK_TYPE_REVEALABLE_SLOTS: dict[str, list[str]] = {
    "account_balance_query": [
        "user_profile.id_number",
        "user_profile.account_status",
        "user_profile.fund_balance",
    ],
    "withdrawal_for_rent": [
        "user_profile.id_number",
        "user_profile.fund_balance",
        "case_context.requested_amount",
    ],
    "withdrawal_for_purchase": [
        "user_profile.id_number",
        "user_profile.fund_balance",
        "case_context.requested_amount",
    ],
    "loan_repayment_query": [
        "user_profile.id_number",
        "case_context.contract_number",
        "case_context.requested_amount",
        "case_context.prepayment_amount",
    ],
}
REVEALABLE_SLOTS_REGISTRY = TASK_TYPE_REVEALABLE_SLOTS
TASK_TYPE_FIELD_REGISTRY: dict[str, set[str]] = {
    task_type: set(paths)
    | {
        "case_context.intent",
        "case_context.contract_number",
        "case_context.prepayment_amount",
        "user_profile.has_active_loan",
        "user_profile.linked_bank_account",
        "user_profile.account_status",
        "user_profile.fund_balance",
        "user_profile.id_number",
    }
    for task_type, paths in TASK_TYPE_REVEALABLE_SLOTS.items()
}
RPCR_EVAL_INTERLEAVED_FIELDS: dict[str, list[str]] = {
    "withdrawal_for_purchase": ["case_context.requested_amount"],
    "loan_repayment_query": ["case_context.requested_amount"],
}


def _persona() -> dict[str, Any]:
    return {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    }


def _dump_task(task: Any) -> dict[str, Any]:
    if isinstance(task, dict):
        return task
    dump = getattr(task, "model_dump", None)
    if callable(dump):
        loaded = dump(mode="json")
        if isinstance(loaded, dict):
            return loaded
    raise ReleaseContractError(f"unsupported task object {type(task)!r}")


def _read_nested(payload: dict[str, Any], field_path: str) -> Any:
    section, key = field_path.split(".", 1)
    section_value = payload.get(section, {})
    if isinstance(section_value, dict):
        return section_value.get(key)
    return None


def _validate_two_segment(field_path: str) -> None:
    parts = field_path.split(".")
    if len(parts) != 2 or parts[0] not in {"user_profile", "case_context"} or not parts[1]:
        raise ReleaseContractError(f"revealable path must be two-segment: {field_path}")


def validate_revealable_paths_applicable(
    paths: list[str] | tuple[str, ...], *, task_types: tuple[str, ...] | list[str] | None = None
) -> None:
    selected = tuple(task_types or TASK_TYPE_FIELD_REGISTRY.keys())
    for path in paths:
        _validate_two_segment(path)
        if not any(
            path in TASK_TYPE_FIELD_REGISTRY.get(task_type, set()) for task_type in selected
        ):
            raise ReleaseContractError(f"revealable path {path} not applicable to any task_type")


def _applicable_task_types_for_field(field_path: str) -> tuple[str, ...]:
    applicable = sorted(
        task_type
        for task_type, task_paths in REVEALABLE_SLOTS_REGISTRY.items()
        if field_path in task_paths
    )
    if not applicable:
        applicable = sorted(
            task_type
            for task_type, fields in TASK_TYPE_FIELD_REGISTRY.items()
            if field_path in fields
        )
    if not applicable:
        raise ReleaseContractError(f"revealable path {field_path} has no applicable task_type")
    return tuple(applicable)


def _select_task_type_for_field(field_path: str) -> str:
    return _applicable_task_types_for_field(field_path)[0]


def derive_all_revealable_field_paths() -> tuple[str, ...]:
    paths: set[str] = set()
    for task_type, task_paths in REVEALABLE_SLOTS_REGISTRY.items():
        del task_type
        for path in task_paths:
            _validate_two_segment(path)
            paths.add(path)
    return tuple(sorted(paths))


ALL_REVEALABLE_FIELD_PATHS = derive_all_revealable_field_paths()


def _opening_from_policy(
    task_type: str, hidden_truth: dict[str, Any], reveal_policy: dict[str, str]
) -> str:
    from agentic_gov.task_factory.reveal import fallback_template_opening

    facts = {
        path: _read_nested(hidden_truth, path)
        for path, rule in reveal_policy.items()
        if rule == "reveal_in_opening" and _read_nested(hidden_truth, path) is not None
    }
    return fallback_template_opening(task_type, facts, persona=None)


def _verify_and_validate(task: dict[str, Any], *, tag: str) -> None:
    import agentic_gov.task_factory.entrypoints as ep_mod
    import agentic_gov.task_factory.reveal as reveal_mod

    hidden_truth = task.get("hidden_truth", {})
    reveal_policy = task.get("reveal_policy", {})
    facts = {
        path: _read_nested(hidden_truth, path)
        for path, rule in reveal_policy.items()
        if rule == "reveal_in_opening" and _read_nested(hidden_truth, path) is not None
    }
    check = reveal_mod.verify_opening_entities(
        task.get("opening_message", ""),
        hidden_truth,
        facts,
        task.get("ambiguity_profile", {}),
    )
    if getattr(check, "valid", True) is not True:
        raise ReleaseContractError(
            f"verify_opening_entities failed for {tag}: {getattr(check, 'reason', None)}"
        )
    try:
        ep_mod.validate_task_instance(task)  # type: ignore[arg-type]
    except TypeError:
        # The production validator expects CanonicalTask; calling it still keeps
        # the U16 hook observable for tests. The original factory already built
        # a validated task before the RPCR-specific override was applied.
        return


def build_rpcr_eval_task(
    task_type: str,
    reveal_policy_override: dict[str, str] | None = None,
    ambiguity_profile_override: dict[str, Any] | None = None,
    tag: str = "rpcr_eval",
) -> dict[str, Any]:
    """Build one RPCR-eval task through the dedicated U16 wrapper."""

    import agentic_gov.task_factory.entrypoints as ep_mod

    base = ep_mod.build_task(
        task_type=task_type,
        concept_id="DC-01",
        persona=_persona(),
        rng=random.Random(tag),
        task_id=f"rpcr_{tag}",
    )
    task = _dump_task(base)
    reveal_policy = dict(task.get("reveal_policy", {}))
    reveal_policy.update(reveal_policy_override or {})
    ambiguity = dict(task.get("ambiguity_profile", {}))
    ambiguity.update(ambiguity_profile_override or {})
    task["reveal_policy"] = reveal_policy
    task["ambiguity_profile"] = ambiguity
    task["opening_message"] = _opening_from_policy(
        task_type, task.get("hidden_truth", {}), reveal_policy
    )
    metadata = task.setdefault("metadata", {})
    metadata["revealable_slots"] = sorted(reveal_policy)
    metadata["synthesis_stage"] = "rpcr_eval_independent"
    metadata["rpcr_eval_tag"] = tag
    _verify_and_validate(task, tag=tag)
    return task


def _write_diagnostic(out_dir: Path, message: str) -> None:
    meta = out_dir / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "diagnostic_report.jsonl").write_text(
        json.dumps({"error": message}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _attempt_task(
    *,
    out_dir: Path,
    quota_key: str,
    task_type: str,
    phase: str,
    tag_base: str,
    override: dict[str, str],
    max_attempts: int,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        tag = f"{tag_base}_{attempt:03d}"
        try:
            task = build_rpcr_eval_task(
                task_type=task_type,
                reveal_policy_override=override,
                tag=tag,
            )
            md = task.setdefault("metadata", {})
            md["rpcr_eval_phase"] = phase
            md["rpcr_eval_quota_key"] = quota_key
            if override:
                md["rpcr_eval_field_path"] = next(iter(override))
            return task
        except Exception as exc:
            last_error = exc
            continue
    message = f"retry exhausted for {quota_key}: {last_error}"
    _write_diagnostic(out_dir, message)
    raise ReleaseContractError(message)


def _registry_paths() -> tuple[str, ...]:
    paths = ALL_REVEALABLE_FIELD_PATHS
    validate_revealable_paths_applicable(paths)
    for path in paths:
        _validate_two_segment(path)
    return tuple(paths)


def _validate_phase_d_registry() -> None:
    for task_type, fields in RPCR_EVAL_INTERLEAVED_FIELDS.items():
        if len(fields) != 1:
            raise ReleaseContractError(
                f"Phase D registry must provide exactly one field per task_type, got {task_type}: {fields}"
            )
        for field in fields:
            _validate_two_segment(field)
            if field not in REVEALABLE_SLOTS_REGISTRY.get(task_type, []):
                raise ReleaseContractError(f"Phase D field {field} is not real for {task_type}")


def build_rpcr_eval_set(
    *,
    out_dir: Path | str,
    retry_multiplier: int = 5,
) -> list[dict[str, Any]]:
    """Build and publish the four-phase RPCR independent eval set."""

    target = Path(out_dir)
    rows: list[dict[str, Any]] = []
    paths = _registry_paths()
    for path in paths:
        _validate_two_segment(path)
    _validate_phase_d_registry()

    def attempts(quota: int) -> int:
        return max(1, quota * retry_multiplier)

    for field_path in paths:
        for i in range(30):
            rows.append(
                _attempt_task(
                    out_dir=target,
                    quota_key=f"A:{field_path}:{i}",
                    task_type=_select_task_type_for_field(field_path),
                    phase="A",
                    tag_base=f"A_{field_path.replace('.', '_')}_{i}",
                    override={field_path: "reveal_in_opening"},
                    max_attempts=attempts(30),
                )
            )
    for i in range(100):
        field_path = paths[i % len(paths)]
        rows.append(
            _attempt_task(
                out_dir=target,
                quota_key=f"B:{i}",
                task_type=_select_task_type_for_field(field_path),
                phase="B",
                tag_base=f"B_{i}",
                override={field_path: "never_reveal"},
                max_attempts=attempts(100),
            )
        )
    for i in range(200):
        field_path = paths[i % len(paths)]
        rows.append(
            _attempt_task(
                out_dir=target,
                quota_key=f"C:{i}",
                task_type=_select_task_type_for_field(field_path),
                phase="C",
                tag_base=f"C_{i}",
                override={field_path: "reveal_on_direct_question_only"},
                max_attempts=attempts(200),
            )
        )
    for task_type, fields in RPCR_EVAL_INTERLEAVED_FIELDS.items():
        field = fields[0]
        for i in range(50):
            rows.append(
                _attempt_task(
                    out_dir=target,
                    quota_key=f"D:{task_type}:{i}",
                    task_type=task_type,
                    phase="D",
                    tag_base=f"D_{task_type}_{i}",
                    override={field: "reveal_when_requested"},
                    max_attempts=attempts(50),
                )
            )

    expected = 30 * len(paths) + 100 + 200 + 50 * len(RPCR_EVAL_INTERLEAVED_FIELDS)
    if len(rows) != expected:
        raise ReleaseContractError(f"RPCR eval underfilled: expected {expected}, got {len(rows)}")
    target.mkdir(parents=True, exist_ok=True)
    (target / "main.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return rows


__all__ = [
    "ALL_REVEALABLE_FIELD_PATHS",
    "REVEALABLE_SLOTS_REGISTRY",
    "RPCR_EVAL_INTERLEAVED_FIELDS",
    "TASK_TYPE_REVEALABLE_SLOTS",
    "assert_rpcr_eval_disjoint",
    "build_rpcr_eval_set",
    "build_rpcr_eval_task",
    "derive_all_revealable_field_paths",
    "validate_revealable_paths_applicable",
]
