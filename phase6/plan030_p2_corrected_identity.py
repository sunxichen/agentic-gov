"""Mechanical identity collection for the owner-gated corrected P2 packet.

This module is deliberately CPU/stdlib-only.  It derives its ledger from files
and the frozen schedule; it accepts no caller-supplied policy summaries.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_membership import (
    DEFAULT_DATA_DIR,
    DEFAULT_OWNER_DECISIONS,
    EPISODE_COUNT,
    OWNER_DECISIONS_SHA256,
    canonical,
    file_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEDULE_PATH = DEFAULT_DATA_DIR / "corrected_k8_schedule.jsonl"
FREEZE_PATH = DEFAULT_DATA_DIR / "corrected_k8_freeze.json"
AUDIT_PATH = REPO_ROOT / "phase6/artifacts/plan030_p2_s24_corrective_audit_r2/audit_report.json"
AUDIT_SHA256 = "57a5297f17e895c5623dfbccdf6fb3499eb8239dbf3a1ca61d885f21b058b30e"
PROACTIVE_LEAK_TASK_IDS = frozenset({"sr6s2min_008", "sr6s2min_014"})

# These are the actual sources imported/used by the P1 lazy runtime seam.
RUNTIME_SOURCES = {
    "episode_runner": "src/agentic_gov/runtime/episode_runner.py",
    "vllm_prompt_renderer": "src/agentic_gov/runtime/vllm_backend.py",
    "frozen_simulator_runtime": "src/agentic_gov/runtime/frozen_simulator_backend.py",
    "p1_lazy_runtime": "phase6/plan030_s1_hardval_eval_executor.py",
    "tools_json_emitter": "phase3/data/convert_stream1_to_llamafactory.py",
    "corrected_identity_collector": "phase6/plan030_p2_corrected_identity.py",
    "corrected_receipt_gate": "phase6/plan030_p2_corrected_receipt.py",
    "corrected_runtime_adapter": "phase6/plan030_p2_corrected_runtime.py",
    "corrected_packet_evidence": "phase6/plan030_p2_corrected_packet_evidence.py",
    "corrected_membership": "phase6/plan030_p2_corrected_membership.py",
    "corrected_probe_evidence": "phase6/plan030_p2_corrected_probe.py",
    "corrected_probe_report": "phase6/plan030_p2_corrected_probe_report.py",
    "corrected_diagnostic_report": "phase6/plan030_p2_corrected_diagnostic_report.py",
    "reward_v3_schema": "src/agentic_gov/reward/schemas.py",
    "reward_v3_glue": "src/agentic_gov/runtime/reward_glue.py",
    "reward_aggregate": "src/agentic_gov/reward/aggregate.py",
    "reward_config": "src/agentic_gov/reward/config.py",
    "reward_v3_binding": "src/agentic_gov/reward/v3_config_binding.py",
    "reward_terminal": "src/agentic_gov/reward/terminal.py",
    "sandbox_engine": "src/agentic_gov/sandbox/engine.py",
    "sandbox_runtime": "src/agentic_gov/sandbox/__init__.py",
    "tool_observation": "src/agentic_gov/runtime/tool_observation.py",
}
POLICY_SOURCES = {
    "sandbox_error_schema": "src/agentic_gov/schemas/sandbox.py",
    "terminal_mapping": "src/agentic_gov/task_factory/golden.py",
    "housing_common": "src/agentic_gov/task_types/housing_fund/common.py",
    "housing_rent": "src/agentic_gov/task_types/housing_fund/withdrawal_for_rent.py",
    "housing_purchase": "src/agentic_gov/task_types/housing_fund/withdrawal_for_purchase.py",
    "housing_loan": "src/agentic_gov/task_types/housing_fund/loan_repayment_query.py",
    "housing_balance": "src/agentic_gov/task_types/housing_fund/account_balance_query.py",
    "task_registry": "src/agentic_gov/task_types/registry.py",
}


class CorrectedIdentityError(RuntimeError):
    """A repository/runtime surface cannot be mechanically bound."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise CorrectedIdentityError(message)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    _require(path.is_file() and not path.is_symlink(), f"missing regular JSONL: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorrectedIdentityError(f"invalid schedule line {number}") from exc
        _require(isinstance(item, dict) and canonical(item) == line, "schedule is not canonical")
        rows.append(item)
    return rows


def _source_hashes(sources: Mapping[str, str]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for name, relative in sources.items():
        path = REPO_ROOT / relative
        _require(path.is_file() and not path.is_symlink(), f"identity source missing: {relative}")
        result[name] = {"path": relative, "sha256": file_sha256(path)}
    return result


def _tools_json_by_task_type(task_types: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Use the real emitter, retaining exact emitted JSON for reconstruction."""
    try:
        import sys

        src = str(REPO_ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type
    except Exception as exc:  # pragma: no cover - dependency/import failures are gates
        raise CorrectedIdentityError("cannot import real tools JSON emitter") from exc
    result: dict[str, dict[str, Any]] = {}
    for task_type in sorted(set(task_types)):
        try:
            raw = tools_string_for_task_type(task_type)
            parsed = json.loads(raw)
        except Exception as exc:
            raise CorrectedIdentityError(f"cannot emit tools JSON for {task_type}") from exc
        _require(isinstance(parsed, list), f"tools JSON is not a list for {task_type}")
        # Bind exact emitted bytes, not a reserialized approximation.
        result[task_type] = {"json": raw, "sha256": sha_bytes(raw.encode("utf-8"))}
    return result


def _audit_leak_proof(selected: set[str]) -> dict[str, Any]:
    _require(file_sha256(AUDIT_PATH) == AUDIT_SHA256, "S2.4 R2 audit SHA drift")
    audit = json.loads(AUDIT_PATH.read_bytes())
    _require(isinstance(audit, dict), "S2.4 R2 audit is malformed")
    flagged: set[str] = set()
    ambiguous: set[str] = set()
    for row in audit.get("episodes", []):
        if not isinstance(row, Mapping):
            raise CorrectedIdentityError("S2.4 R2 audit episode is malformed")
        health = row.get("simulator_proactive_leak")
        if not isinstance(health, Mapping):
            raise CorrectedIdentityError("S2.4 R2 simulator health is malformed")
        task_id = row.get("task_id")
        if health.get("status") == "FAIL":
            flagged.add(str(task_id))
        if health.get("status") == "AMBIGUOUS":
            ambiguous.add(str(task_id))
    _require(flagged == PROACTIVE_LEAK_TASK_IDS, "S2.4 R2 proactive leak task set drift")
    intersection = sorted(selected & (flagged | ambiguous))
    _require(not intersection, "selected task has proactive or ambiguous simulator disclosure")
    return {
        "audit_report_sha256": AUDIT_SHA256,
        "proactive_leak_task_ids": sorted(flagged),
        "ambiguous_task_ids": sorted(ambiguous),
        "selected_intersection": intersection,
        "selected_intersection_count": 0,
        "quarantine_third_party_rows": True,
    }


def collect_policy_identity(
    *, data_dir: Path = DEFAULT_DATA_DIR, owner_path: Path = DEFAULT_OWNER_DECISIONS
) -> dict[str, Any]:
    """Collect all policy/runtime inputs from repository bytes and frozen rows."""
    schedule_path = Path(data_dir) / SCHEDULE_PATH.name
    freeze_path = Path(data_dir) / FREEZE_PATH.name
    rows = _read_jsonl(schedule_path)
    _require(len(rows) == EPISODE_COUNT, "corrected schedule is not exactly 256 episodes")
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = row.get("task_id")
        _require(isinstance(task_id, str) and bool(task_id), "schedule task ID malformed")
        assert isinstance(task_id, str)
        task = selected.setdefault(task_id, dict(row))
        _require(task["source_file_sha256"] == row.get("source_file_sha256"), "task source drift")
    _require(len(selected) == 32, "corrected schedule is not exactly 32 tasks")
    task_records: list[dict[str, Any]] = []
    task_types: list[str] = []
    for task_id, row in sorted(selected.items()):
        # Resolve through the immutable source ledger, not any task-id convention.
        source_path = None
        for manifest_name in ("admitted_fwr_24.jsonl", "escalate_anchors_8.jsonl"):
            for entry in _read_jsonl(Path(data_dir) / manifest_name):
                if entry.get("task_id") == task_id:
                    source_path = entry.get("source_relative_path")
                    break
            if source_path is not None:
                break
        _require(isinstance(source_path, str), f"selected source is absent: {task_id}")
        assert isinstance(source_path, str)
        path = REPO_ROOT / source_path
        _require(
            file_sha256(path) == row.get("source_file_sha256"),
            f"selected task hash drift: {task_id}",
        )
        raw = json.loads(path.read_bytes())
        _require(
            isinstance(raw, dict) and raw.get("task_id") == task_id, "selected task bytes malformed"
        )
        task_type = raw.get("task_type")
        _require(isinstance(task_type, str) and bool(task_type), "selected task type missing")
        assert isinstance(task_type, str)
        task_types.append(task_type)
        task_records.append(
            {
                "task_id": task_id,
                "task_type": task_type,
                "source_path": source_path,
                "source_file_sha256": row["source_file_sha256"],
                "schedule_task_binding_sha256": row["task_binding_sha256"],
            }
        )
    _require(file_sha256(Path(owner_path)) == OWNER_DECISIONS_SHA256, "owner decision SHA drift")
    identity = {
        "schema_version": 2,
        "identity_id": "PLAN030-P2-CORRECTED-POLICY-RUNTIME-IDENTITY-V2",
        "policy_sources": _source_hashes(POLICY_SOURCES),
        "runtime_sources": _source_hashes(RUNTIME_SOURCES),
        "tools_json_by_task_type": _tools_json_by_task_type(task_types),
        "selected_tasks": task_records,
        "schedule": {
            "path": schedule_path.relative_to(REPO_ROOT).as_posix(),
            "sha256": file_sha256(schedule_path),
            "episode_count": 256,
        },
        "freeze": {
            "path": freeze_path.relative_to(REPO_ROOT).as_posix(),
            "sha256": file_sha256(freeze_path),
        },
        "owner_decision": {
            "path": Path(owner_path).relative_to(REPO_ROOT).as_posix(),
            "sha256": OWNER_DECISIONS_SHA256,
        },
        "s24_r2_quarantine_proof": _audit_leak_proof(set(selected)),
        "prompt_reconstruction": {
            "renderer": "VllmAgentBackend.render_prompt",
            "retained_per_generation": [
                "c15_generation_audit.messages",
                "c15_generation_audit.tools",
                "c15_generation_audit.rendered_prompt",
                "c15_generation_audit.rendered_prompt_utf8_sha256",
                "c15_generation_audit.raw_model_output",
            ],
            "future_history_prediction": "not claimed; audited runtime records actual renderer inputs and output once per generation",
        },
    }
    return {**identity, "policy_identity_hash": sha_bytes(canonical(identity))}
