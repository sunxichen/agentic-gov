"""U16 RPCR eval independent-set builder."""
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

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
STREAM4_CACHE_SCHEMA_VERSION = "v2"


def _cache_part(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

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


def _assert_opening_mode_allowed_for_release(*, allow_offline_test: bool) -> None:
    from agentic_gov.task_factory.expression import resolve_opening_mode

    mode = resolve_opening_mode()
    if mode == "offline_test" and not allow_offline_test:
        raise ReleaseContractError(
            "Stream4 production artifact cannot be generated with AGENTIC_GOV_OPENING_MODE=offline_test"
        )


def _opening_result_from_policy(
    *,
    task_type: str,
    hidden_truth: dict[str, Any],
    persona: dict[str, Any],
    ambiguity_profile: dict[str, Any],
    reveal_policy: dict[str, str],
    determinism_key: str,
) -> Any:
    from agentic_gov.task_factory.expression import generate_opening_result_v2

    return generate_opening_result_v2(
        task_type=task_type,
        hidden_truth=hidden_truth,
        persona=persona,
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        determinism_key=determinism_key,
    )


def _verify_and_validate(task: dict[str, Any], *, tag: str) -> None:
    import agentic_gov.task_factory.entrypoints as ep_mod
    import agentic_gov.task_factory.reveal as reveal_mod
    from agentic_gov.schemas.task import CanonicalTask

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
    ep_mod.validate_task_instance(CanonicalTask.model_validate(task))


def build_rpcr_eval_task(
    task_type: str,
    reveal_policy_override: dict[str, str] | None = None,
    ambiguity_profile_override: dict[str, Any] | None = None,
    tag: str = "rpcr_eval",
    allow_offline_test: bool = False,
) -> dict[str, Any]:
    """Build one RPCR-eval task through the dedicated U16 wrapper."""

    import agentic_gov.task_factory.entrypoints as ep_mod

    _assert_opening_mode_allowed_for_release(allow_offline_test=allow_offline_test)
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
    opening_result = _opening_result_from_policy(
        task_type=task_type,
        hidden_truth=task.get("hidden_truth", {}),
        persona=task.get("persona", {}),
        ambiguity_profile=ambiguity,
        reveal_policy=reveal_policy,
        determinism_key=f"rpcr_eval:{tag}",
    )
    task["opening_message"] = opening_result.opening_message
    metadata = task.setdefault("metadata", {})
    metadata["revealable_slots"] = sorted(reveal_policy)
    _verify_and_validate(task, tag=tag)
    metadata["synthesis_stage"] = "rpcr_eval_independent"
    metadata["rpcr_eval_tag"] = tag
    metadata["opening_generation"] = {
        "mode": opening_result.mode,
        "source": opening_result.source,
        "fallback_used": opening_result.fallback_used,
        "model": opening_result.model,
        "prompt_version": opening_result.prompt_version,
        "reveal_triggers_hash": opening_result.reveal_triggers_hash,
        "cache_key_hash": opening_result.cache_key_hash,
    }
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
    allow_offline_test: bool,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        tag = f"{tag_base}_{attempt:03d}"
        try:
            task = build_rpcr_eval_task(
                task_type=task_type,
                reveal_policy_override=override,
                tag=tag,
                allow_offline_test=allow_offline_test,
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
    if not RPCR_EVAL_INTERLEAVED_FIELDS:
        raise ReleaseContractError("RPCR_EVAL_INTERLEAVED_FIELDS must be non-empty")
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
    allow_offline_test: bool = False,
    resume_work_dir: Path | str | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Build and publish the four-phase RPCR independent eval set."""

    target = Path(out_dir)
    rows: list[dict[str, Any]] = []
    _assert_opening_mode_allowed_for_release(allow_offline_test=allow_offline_test)
    paths = _registry_paths()
    for path in paths:
        _validate_two_segment(path)
    _validate_phase_d_registry()

    progress = None
    if resume_work_dir is not None:
        from agentic_gov.release._build_progress import BuildProgress

        progress = BuildProgress(resume_work_dir, resume=resume)
        progress.start(
            event="stream4_rpcr_eval_started",
            field_path_count=len(paths),
        )

    def attempts(quota: int) -> int:
        return max(1, quota * retry_multiplier)

    def _materialize(
        *,
        quota_key: str,
        task_type: str,
        phase: str,
        tag_base: str,
        override: dict[str, str],
        max_attempts: int,
    ) -> dict[str, Any]:
        cache_key = "stream4::" + _cache_part(
            {
                "schema": STREAM4_CACHE_SCHEMA_VERSION,
                "quota_key": quota_key,
                "task_type": task_type,
                "phase": phase,
                "override": override,
                "retry_multiplier": retry_multiplier,
                "allow_offline_test": allow_offline_test,
                "opening_mode": os.environ.get("AGENTIC_GOV_OPENING_MODE", ""),
                "openai_model": os.environ.get("OPENAI_MODEL", ""),
                "small_model": os.environ.get("SMALL_MODEL", ""),
            }
        )
        if progress is not None:
            cached = progress.get_value(cache_key)
            if isinstance(cached, dict) and cached.get("task_id"):
                return cached
        task = _attempt_task(
            out_dir=target,
            quota_key=quota_key,
            task_type=task_type,
            phase=phase,
            tag_base=tag_base,
            override=override,
            max_attempts=max_attempts,
            allow_offline_test=allow_offline_test,
        )
        if progress is not None:
            progress.put(
                cache_key,
                task,
                phase=phase,
                quota_key=quota_key,
                task_type=task_type,
            )
        return task

    for field_path in paths:
        for i in range(30):
            rows.append(
                _materialize(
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
            _materialize(
                quota_key=f"B:{i}",
                task_type=_select_task_type_for_field(field_path),
                phase="B",
                tag_base=f"B_{i}",
                override={field_path: "reveal_when_requested_after_delay"},
                max_attempts=attempts(100),
            )
        )
    for i in range(200):
        field_path = paths[i % len(paths)]
        rows.append(
            _materialize(
                quota_key=f"C:{i}",
                task_type=_select_task_type_for_field(field_path),
                phase="C",
                tag_base=f"C_{i}",
                override={field_path: "reveal_on_direct_question_only"},
                max_attempts=attempts(200),
            )
        )
    phase_d_total = 100
    interleaved_items = list(RPCR_EVAL_INTERLEAVED_FIELDS.items())
    for item_index, (task_type, fields) in enumerate(interleaved_items):
        field = fields[0]
        quota = phase_d_total // len(interleaved_items)
        if item_index < phase_d_total % len(interleaved_items):
            quota += 1
        for i in range(quota):
            rows.append(
                _materialize(
                    quota_key=f"D:{task_type}:{i}",
                    task_type=task_type,
                    phase="D",
                    tag_base=f"D_{task_type}_{i}",
                    override={field: "reveal_when_requested"},
                    max_attempts=attempts(50),
                )
            )

    if progress is not None:
        progress.note(
            event="stream4_rpcr_eval_finished",
            **progress.counters(),
        )

    expected = 30 * len(paths) + 400
    if len(rows) != expected:
        raise ReleaseContractError(f"RPCR eval underfilled: expected {expected}, got {len(rows)}")
    target.mkdir(parents=True, exist_ok=True)
    tasks_path = target / "tasks.jsonl"
    serialized = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    _atomic_write_text(tasks_path, serialized)
    # Backward-compatible alias for existing tests/tools; the release manifest
    # marks tasks.jsonl as the primary Stream④ artifact.
    main_path = target / "main.jsonl"
    _atomic_write_text(main_path, serialized)
    digest = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    alias_digest = hashlib.sha256(main_path.read_bytes()).hexdigest()
    manifest = {
        "stream": "stream4_rpcr_eval",
        "created_at": datetime.now(UTC).isoformat(),
        "files": {
            "tasks.jsonl": {
                "path": str(tasks_path),
                "rows": len(rows),
                "sha256": f"sha256:{digest}",
                "primary": True,
            },
            "main.jsonl": {
                "path": str(main_path),
                "rows": len(rows),
                "sha256": f"sha256:{alias_digest}",
                "legacy_alias_for": "tasks.jsonl",
            }
        },
        "formula": "30 * len(ALL_REVEALABLE_FIELD_PATHS) + 400",
        "all_revealable_field_paths": list(paths),
        "rpcr_eval_interleaved_fields": RPCR_EVAL_INTERLEAVED_FIELDS,
        "opening_generation_policy": {
            "production_requires_live_llm": not allow_offline_test,
            "allow_offline_test": allow_offline_test,
        },
    }
    _atomic_write_text(target / "manifest.yaml", yaml.safe_dump(manifest, sort_keys=False))
    root_manifest_path = target.parent / "manifest.yaml"
    if root_manifest_path.exists():
        loaded = yaml.safe_load(root_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ReleaseContractError(f"release manifest must be a mapping: {root_manifest_path}")
        streams = loaded.setdefault("streams", {})
        artifacts = loaded.setdefault("artifacts", {})
        if not isinstance(streams, dict) or not isinstance(artifacts, dict):
            raise ReleaseContractError("release manifest streams/artifacts must be mappings")
        streams["stream4_rpcr_eval"] = str(target)
        loaded["stream4_rpcr_eval_manifest"] = str(target / "manifest.yaml")
        artifacts["stream4_rpcr_eval"] = manifest["files"]
        _atomic_write_text(root_manifest_path, yaml.safe_dump(loaded, sort_keys=False))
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
