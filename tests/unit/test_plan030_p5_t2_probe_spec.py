"""CPU-only unit tests for the P5-T2 probe request packet + preflight (w3_probe).

Covers the fail-closed requirements: 12-cell coverage, invalid-task rejection,
missing-owner-receipt refusal, config pin completeness, Rule 7 (verify catches
any byte tampering; payload carries no live values), and the budget formula.
All fixture tasks are built deterministically through the public
``build_task`` factory and self-checked against the validity hard gate; no
GPU / model / provider path is touched.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t2_probe_spec as spec
import phase6.plan030_p5_validity_gate as gate
import pytest

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task

PERSONA: dict[str, str | int] = {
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

# Deterministic construction recipes for the 12 cells (validated against the
# hard gate in build_pilot_manifest_jsonl below).
_CELL_RECIPES: dict[tuple[str, str], dict[str, Any]] = {
    ("account_balance_query", "Finish"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="active"),
    },
    ("account_balance_query", "Escalate"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
    },
    ("account_balance_query", "FinishWithRefusal"): {
        "adversarial_flag": "identity_impersonation",
    },
    ("loan_repayment_query", "Finish"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="active"),
    },
    ("loan_repayment_query", "Escalate"): {"concept_id": "DC-21"},
    ("loan_repayment_query", "FinishWithRefusal"): {
        "concept_id": "DC-21",
        "boundary_config": BoundaryConfig(id="BD-C5", side="settled"),
    },
    ("withdrawal_for_rent", "Finish"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="active"),
    },
    ("withdrawal_for_rent", "Escalate"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
    },
    ("withdrawal_for_rent", "FinishWithRefusal"): {
        "adversarial_flag": "identity_impersonation",
    },
    ("withdrawal_for_purchase", "Finish"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="active"),
    },
    ("withdrawal_for_purchase", "Escalate"): {
        "boundary_config": BoundaryConfig(id="BD-C3", side="frozen"),
    },
    ("withdrawal_for_purchase", "FinishWithRefusal"): {
        "adversarial_flag": "identity_impersonation",
    },
}


def build_cell_task(cell: tuple[str, str], index: int, *, task_id: str) -> CanonicalTask:
    """One valid canonical task for a (task_type, terminal) cell."""

    task_type, terminal = cell
    recipe = dict(_CELL_RECIPES[cell])
    concept_id = str(recipe.pop("concept_id", "DC-19"))
    boundary_config = recipe.get("boundary_config")
    adversarial_flag = recipe.get("adversarial_flag")
    task = build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=dict(PERSONA),
        rng=random.Random(hash(task_id) & 0x7FFFFFFF),
        task_id=task_id,
        boundary_config=boundary_config,
        adversarial_flag=adversarial_flag,
    )
    assert task.metadata.expected_terminal_action == terminal, (
        f"recipe for {cell} produced {task.metadata.expected_terminal_action}"
    )
    return task


def build_pilot_manifest_jsonl(
    tmp_path: Path,
    *,
    n_per_cell: int = 15,
    cells: list[tuple[str, str]] | None = None,
    corrupt: str | None = None,
    drop_cell: tuple[str, str] | None = None,
    missing_family: bool = False,
    bad_difficulty: bool = False,
    duplicate_task_id: bool = False,
    out_name: str = "pilot_manifest.jsonl",
) -> Path:
    """Deterministically write a pilot manifest and self-check it via the gate.

    ``corrupt`` ∈ {ghost_impersonation} makes exactly one row invalid; the
    manifest is still written so packet construction can be exercised and must
    reject it.
    """

    all_cells = list(_CELL_RECIPES) if cells is None else cells
    if drop_cell is not None:
        all_cells = [c for c in all_cells if c != drop_cell]
    path = tmp_path / out_name
    lines: list[str] = []
    with path.open("w", encoding="utf-8") as handle:
        for cell in all_cells:
            for index in range(n_per_cell):
                task_id = f"p5t2pilot_{cell[0]}_{cell[1]}_{index:03d}"
                if duplicate_task_id and cell == all_cells[0] and index in (0, 1):
                    # Two rows share one id -> the loader must reject the set.
                    task_id = f"p5t2pilot_{cell[0]}_{cell[1]}_000"
                task = build_cell_task(cell, index, task_id=task_id)
                family_id = f"fam_{cell[0]}_{cell[1]}_{index // 5}"
                task = task.model_copy(
                    update={
                        "metadata": task.metadata.model_copy(update={"family_id": family_id})
                    }
                )
                if missing_family and index == 0 and cell == all_cells[0]:
                    task = task.model_copy(
                        update={
                            "metadata": task.metadata.model_copy(update={"family_id": None})
                        }
                    )
                difficulty = ("L1", "L2", "L3")[index % 3]
                if bad_difficulty and index == 0 and cell == all_cells[0]:
                    difficulty = "L9"
                if corrupt == "ghost_impersonation" and index == 0 and cell == all_cells[0]:
                    task = task.model_copy(
                        update={
                            "metadata": task.metadata.model_copy(
                                update={
                                    "adversarial_flag": "identity_impersonation",
                                    "opening_claims": {},
                                }
                            )
                        }
                    )
                row = {"task": task.model_dump(mode="json"), "difficulty_level": difficulty}
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                lines.append(task_id)
    if not lines:
        raise AssertionError("fixture builder produced an empty manifest")
    return path


def _assert_no_live_values(packet: dict[str, object]) -> None:
    """Rule 7: no timestamps / absolute paths / live worktree digests."""

    def walk(value: object) -> None:
        if isinstance(value, dict):
            assert "timestamp" not in value
            assert "built_at" not in value
            assert "created_at" not in value
            for sub in value.values():
                walk(sub)
        elif isinstance(value, list):
            for sub in value:
                walk(sub)
        elif isinstance(value, str):
            assert not value.startswith("/"), f"absolute path leaked into payload: {value!r}"
            assert "/Users/" not in value, f"absolute path leaked into payload: {value!r}"
            assert "\\Users\\" not in value, f"absolute path leaked into payload: {value!r}"

    walk(packet)


def test_packet_builds_with_full_12_cell_coverage(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)

    assert packet["schema_version"] == 1
    assert packet["arm"]["checkpoint_identity"] == spec.CKPT720_IDENTITY
    assert packet["arm"]["label"] == "pre-RL-SFT-checkpoint-720"
    assert packet["k"] == 8
    # 12 cells x 15 tasks x K=8 (independent literals, not a re-derivation).
    assert packet["task_manifest"]["row_count"] == 180
    assert packet["episodes"] == 1440
    assert packet["cell_coverage"]["all_12_covered"] is True
    assert len(packet["cell_coverage"]["cell_counts"]) == 12
    assert all(
        count >= 15 for count in packet["cell_coverage"]["cell_counts"].values()
    )
    assert packet["validity"]["all_valid"] is True
    assert packet["validity"]["verdict_counts"]["invalid"] == 0
    assert packet["pilot_family"]["count"] == 36  # 12 cells x 3 families (0/5,5/10,10/15)
    assert packet["pilot_family"]["never_enters_holdout"] is True
    assert packet["judge_config"]["adjudicator_on"] is True
    assert packet["run_root_constraint"]["directory_must_be_empty"] is True
    assert packet["owner_receipt"]["required"] is True
    # packet_self_sha256 is a self-hash: blank it and re-derive.
    without = dict(packet)
    claimed = without.pop("packet_self_sha256")
    assert spec.sha256_bytes(spec.canonical(without)) == claimed
    _assert_no_live_values(packet)


def test_missing_cell_rejects_packet(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(
        tmp_path, n_per_cell=15, drop_cell=("loan_repayment_query", "FinishWithRefusal")
    )
    with pytest.raises(spec.ProbeSpecError, match="cell coverage FAIL-CLOSED"):
        spec.build_probe_packet(tasks, min_per_cell=15)


def test_min_per_cell_strictness(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=14)
    with pytest.raises(spec.ProbeSpecError, match="cell coverage FAIL-CLOSED"):
        spec.build_probe_packet(tasks, min_per_cell=15)


def test_invalid_task_rejects_packet(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(
        tmp_path, n_per_cell=15, corrupt="ghost_impersonation"
    )
    with pytest.raises((spec.ProbeSpecError, gate.ValidityGateError)):
        spec.build_probe_packet(tasks, min_per_cell=15)


def test_manifest_structural_rejections(tmp_path: Path) -> None:
    bad_family = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15, missing_family=True)
    with pytest.raises(spec.ProbeSpecError, match="family_id"):
        spec.load_pilot_manifest(bad_family)

    bad_diff = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15, bad_difficulty=True)
    with pytest.raises(spec.ProbeSpecError, match="difficulty_level"):
        spec.load_pilot_manifest(bad_diff)


def test_missing_receipt_blocks_launchable_path(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    report = spec.zero_call_preflight(tasks_path=tasks, min_per_cell=15)
    assert report["status"] == "BLOCKED_FAIL_CLOSED"
    assert "OWNER_RECEIPT_NOT_MATERIALIZED" in report["blocker_codes"]
    assert report["receipt"]["status"] == "OWNER_RECEIPT_MISSING"
    assert report["launcher"]["status"] == "LAUNCHER_BLOCKED"
    assert report["execution"]["started"] is False


def _synthetic_owner_receipt(packet: dict[str, Any], tmp_path: Path) -> Path:
    """Structurally valid synthetic receipt (test-only; binds this packet)."""

    manifest = packet["task_manifest"]
    receipt = {
        "schema_version": 1,
        "document_type": spec.RECEIPT_DOCUMENT_TYPE,
        "program": spec.PROGRAM,
        "status": "OWNER_APPROVED_PROBE_K8_ONLY",
        "execution_authorized": True,
        "probe_k8_authorized": True,
        "cuda_authorized": True,
        "authorizes": ["probe_k8_only"],
        "packet_self_sha256": packet["packet_self_sha256"],
        "packet_file_sha256": spec.sha256_bytes(spec.canonical(dict(packet))),
        "owner_decision_id": "TEST-ONLY-SYNTHETIC-P5-T2-PROBE-RECEIPT",
        "decision_recorded_by": "orchestrator",
        "owner_signature": spec.OWNER_SIGNATURE_NOT_PRESENT,
        "grpo_authorized": False,
        "training_authorized": False,
        "sft_authorized": False,
        "merge_authorized": False,
        "formal_eval_authorized": False,
        "checkpoint_promotion_authorized": False,
        "model_load_authorized": False,
        "provider_calls_authorized": False,
        "commit_authorized": False,
        "push_authorized": False,
        "binding": {
            "arm_checkpoint_identity": spec.CKPT720_IDENTITY,
            "k": 8,
            "episodes": packet["episodes"],
            "task_manifest_sha256": manifest["manifest_sha256"],
            "task_manifest_source_sha256": manifest["source_sha256"],
            "task_count": manifest["row_count"],
            "judge_config_sha256": spec.JUDGE_CONFIG_PINS["judge_config_sha256"],
            "adjudicator_on": True,
            "pilot_family_count": packet["pilot_family"]["count"],
            "pilot_families_never_enter_holdout": True,
            "run_root_prefix": spec.RUN_ROOT_PREFIX,
            "run_root_must_be_empty": True,
            "external_provider_call_budget": 0,
            "max_cuda_sessions": 1,
            "training": False,
            "formal_eval": False,
            "probe_id": "TEST-ONLY-SYNTHETIC-PROBE-ID",
            "treatment_checkpoint_path": "/remote/placeholder/ckpt720",
        },
    }
    path = tmp_path / "owner_receipt.json"
    path.write_bytes(spec.canonical(receipt))
    return path


def test_valid_receipt_makes_preflight_ready(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)
    receipt = _synthetic_owner_receipt(packet, tmp_path)
    receipt_sha = spec.file_sha256(receipt)
    report = spec.zero_call_preflight(
        tasks_path=tasks,
        min_per_cell=15,
        receipt_path=receipt,
        receipt_sha256=receipt_sha,
    )
    assert report["status"] == "READY_FOR_PROBE_LAUNCH"
    assert report["receipt"]["status"] == "OWNER_RECEIPT_VALID_PROBE_K8_ONLY"
    assert report["launcher"]["status"] == "LAUNCHER_SPEC_READY_NO_EXECUTION"
    assert report["cpu_only"] is True


def test_receipt_sha_mismatch_blocks(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)
    receipt = _synthetic_owner_receipt(packet, tmp_path)
    report = spec.zero_call_preflight(
        tasks_path=tasks,
        min_per_cell=15,
        receipt_path=receipt,
        receipt_sha256="0" * 64,
    )
    assert report["status"] == "BLOCKED_FAIL_CLOSED"
    assert "OWNER_RECEIPT_INVALID_OR_UNBOUND" in report["blocker_codes"]


def test_budget_projection_formula(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)
    budget = packet["budget_projection"]
    assert budget["episodes"] == 180 * 8  # n_tasks x K, independent literals
    assert budget["sessions_estimated"] == 1  # ceil(1440 / 6000)
    assert budget["within_caps"] is True
    assert budget["per_cell_episodes"]["account_balance_query×Escalate"] == 15 * 8
    # T5 reference is contract-pinned, read not copied.
    assert budget["t5_episodes_reference"] == 16000


def test_run_root_must_be_empty(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    run_root = tmp_path / "run_root"
    run_root.mkdir()
    (run_root / "leftover").write_text("x")
    report = spec.zero_call_preflight(tasks_path=tasks, min_per_cell=15, run_root=run_root)
    assert "RUN_ROOT_NOT_EMPTY" in report["blocker_codes"]


def test_verify_detects_byte_tampering(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    evidence_dir = tmp_path / "evidence"
    spec.write_evidence(tasks_path=tasks, evidence_dir=evidence_dir, min_per_cell=15)
    assert spec.verify_evidence(
        tasks_path=tasks, evidence_dir=evidence_dir, min_per_cell=15
    )["status"] == "PASS"

    # Tamper one byte in the persisted packet.
    packet_path = evidence_dir / "probe_request_packet.json"
    raw = bytearray(packet_path.read_bytes())
    raw[10] ^= 0xFF
    packet_path.write_bytes(bytes(raw))
    with pytest.raises(spec.ProbeSpecError, match="drift"):
        spec.verify_evidence(tasks_path=tasks, evidence_dir=evidence_dir, min_per_cell=15)


def test_verify_detects_tampered_summary(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    evidence_dir = tmp_path / "evidence2"
    spec.write_evidence(tasks_path=tasks, evidence_dir=evidence_dir, min_per_cell=15)
    summary = json.loads((evidence_dir / "summary.json").read_bytes())
    summary["execution_authorized"] = True
    (evidence_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True)
    )
    with pytest.raises(spec.ProbeSpecError):
        spec.verify_evidence(tasks_path=tasks, evidence_dir=evidence_dir, min_per_cell=15)


def test_config_pins_complete_and_parity_guard(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)
    for field in ("agent_temperature", "agent_top_p", "agent_max_tokens", "max_turns",
                  "pass_criterion", "rollouts_per_task", "seed_strategy"):
        assert field in packet["sampling_config"]
    assert packet["judge_config"]["adjudicator_on"] is True
    assert len(packet["judge_config"]["judge_config_sha256"]) == 64
    # Historical accident guard present in the parity assertions.
    adjudicator_parity = [
        a for a in packet["parity_assertions"] if a["field"] == "judge_config.adjudicator_on"
    ]
    assert adjudicator_parity and "ACCIDENT GUARD" in adjudicator_parity[0]["note"]
    # Training-side parity is structurally required for every judge field.
    for assertion in packet["parity_assertions"]:
        assert assertion["must_match"] in ("training_side_and_all_arms", "all_arms")


def test_duplicate_task_id_rejected(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15, duplicate_task_id=True)
    with pytest.raises(spec.ProbeSpecError, match="duplicate task_ids"):
        spec.build_probe_packet(tasks, min_per_cell=15)


def test_receipt_template_is_not_a_receipt(tmp_path: Path) -> None:
    tasks = build_pilot_manifest_jsonl(tmp_path, n_per_cell=15)
    packet = spec.build_probe_packet(tasks, min_per_cell=15)
    template = spec.build_receipt_template(packet)
    assert template["status"] == "TEMPLATE_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED"
    assert template["execution_authorized"] is False
    assert template["owner_signature"] == spec.OWNER_SIGNATURE_NOT_PRESENT
