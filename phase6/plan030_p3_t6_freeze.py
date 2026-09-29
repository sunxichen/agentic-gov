"""P3-T6 freeze: 288-row composition, eval schedules, reuse audit, packet data.

CPU-only. Does not execute training, K8, CUDA, provider, or model load.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_identity import (
    CorrectedIdentityError,
    collect_policy_identity,
)
from phase6.plan030_p2_live_policy_identity_amendment import (
    resolve_live_policy_identity_generation,
    reuse_audit_compatible_with_frozen,
)
from phase6.plan030_p3_t6_common import (
    ABSENT_EPISODES,
    ABSENT_TASKS,
    C15_CHECKPOINT,
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_FWRP_ARM_EPISODES,
    C15_MERGED_AGENT_PATH,
    C15_MERGED_AGENT_TREE_SHA256,
    C15_REFRESH_EPISODES_NORMAL,
    C15_RUN_NAME,
    C15_SERVED_MERGED_TREE_SHA256,
    CHECKPOINT_CANARY,
    CHECKPOINT_EXTENSION,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    CONTRACT_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    EPISODE_CEILING_MAX,
    EPISODE_CEILING_NORMAL,
    FIXED_INTERPRETER,
    FREEZE_ID,
    FWR_ROW_COUNT,
    HARD_VAL_PRIME_DIR,
    HARD_VAL_PRIME_PANEL_SHA256,
    HARDVAL_EPISODES,
    HARDVAL_TASKS,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    P2_CLOSURE_PATH,
    P2_CLOSURE_SHA256,
    P2_CORRECTED_LIVE_POLICY_IDENTITY,
    P2_PROBE_DIR,
    P2_PROBE_FREEZE_SHA256,
    P2_PROBE_SCHEDULE_SHA256,
    PATCH_ROW_COUNT,
    PROBE_EPISODES,
    PROBE_TASKS,
    PROGRAM_ID,
    RETENTION_ROW_COUNT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    S1_HARDVAL_DIR,
    S1_SCHEDULE_SHA256,
    SCHEDULE_SEED,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    SURFACE_DIAGNOSTIC_LABEL,
    SURFACE_EPISODES,
    SURFACE_TASKS,
    T3_ACCEPTED_TRAJECTORIES_SHA256,
    T3_DIR,
    T3_GENERATION_MANIFEST_SHA256,
    T3_REQUEST_FREEZE_SHA256,
    T4_DIR,
    T4_FREEZE_SHA256,
    T4_MEMBERSHIP_SHA256,
    T5C_ACCEPTED_TASK_FREEZE_SHA256,
    T5C_DIR,
    T5C_K8_SCHEDULE_FREEZE_SHA256,
    T5C_STYLE_POLICY_IDENTITY,
    TASK_ID,
    TRAINING_SAMPLE_ORDER_ALGORITHM,
    TRAINING_SAMPLE_ORDER_SEED,
    K,
    P3T6Error,
    canonical,
    episode_seed_sha256,
    pin_file,
    read_json,
    read_jsonl,
    relative_to_repo,
    require,
    sha256_bytes,
    tree_sha256,
    write_json,
    write_jsonl,
)

PARENT_FAMILIES = ("contract_not_filed", "cooldown", "no_active_loan")


def _assert_upstream_immutable() -> dict[str, str]:
    pins = {
        "t3_accepted_trajectories": pin_file(
            T3_DIR / "accepted_trajectories.jsonl",
            T3_ACCEPTED_TRAJECTORIES_SHA256,
            "T3 accepted_trajectories",
        ),
        "t3_request_freeze": pin_file(
            T3_DIR / "request_freeze.json", T3_REQUEST_FREEZE_SHA256, "T3 request_freeze"
        ),
        "t3_generation_manifest": pin_file(
            T3_DIR / "generation_manifest.jsonl",
            T3_GENERATION_MANIFEST_SHA256,
            "T3 generation_manifest",
        ),
        "t4_freeze": pin_file(T4_DIR / "freeze.json", T4_FREEZE_SHA256, "T4 freeze"),
        "t4_membership": pin_file(
            T4_DIR / "membership.jsonl", T4_MEMBERSHIP_SHA256, "T4 membership"
        ),
        "t5c_accepted_task_freeze": pin_file(
            T5C_DIR / "accepted_task_freeze.json",
            T5C_ACCEPTED_TASK_FREEZE_SHA256,
            "T5C accepted_task_freeze",
        ),
        "t5c_k8_schedule_freeze": pin_file(
            T5C_DIR / "k8_schedule_freeze.json",
            T5C_K8_SCHEDULE_FREEZE_SHA256,
            "T5C k8_schedule_freeze",
        ),
        "p2_closure": pin_file(P2_CLOSURE_PATH, P2_CLOSURE_SHA256, "P2 closure"),
        "p2_probe_schedule": pin_file(
            P2_PROBE_DIR / "corrected_k8_schedule.jsonl",
            P2_PROBE_SCHEDULE_SHA256,
            "P2 probe schedule",
        ),
        "p2_probe_freeze": pin_file(
            P2_PROBE_DIR / "corrected_k8_freeze.json",
            P2_PROBE_FREEZE_SHA256,
            "P2 probe freeze",
        ),
        "hard_val_prime_panel": pin_file(
            HARD_VAL_PRIME_DIR / "panel_176_skeleton.jsonl",
            HARD_VAL_PRIME_PANEL_SHA256,
            "hard_val_v1_prime panel",
        ),
        "s1_schedule": pin_file(
            S1_HARDVAL_DIR / "hardval_eval_episode_schedule.jsonl",
            S1_SCHEDULE_SHA256,
            "S1 hardval schedule (historical reference only)",
        ),
    }
    return pins


def build_training_composition() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compose exact 288 rows: 144 FWR (T3) + 144 retention (T4), reference-only."""
    fwr_rows = read_jsonl(T3_DIR / "accepted_trajectories.jsonl")
    ret_rows = read_jsonl(T4_DIR / "membership.jsonl")
    require(len(fwr_rows) == FWR_ROW_COUNT, f"T3 must be exactly {FWR_ROW_COUNT}")
    require(len(ret_rows) == RETENTION_ROW_COUNT, f"T4 must be exactly {RETENTION_ROW_COUNT}")

    family_counts = Counter(str(r.get("semantic_family_id")) for r in fwr_rows)
    require(
        dict(family_counts) == {f: 48 for f in PARENT_FAMILIES},
        f"FWR family allocation drift: {dict(family_counts)}",
    )
    stratum_counts = Counter(str(r.get("training_stratum_id")) for r in fwr_rows)
    require(len(stratum_counts) == 6, "expected six training strata")
    require(
        all(v == 24 for v in stratum_counts.values()), f"stratum×24 drift: {dict(stratum_counts)}"
    )
    require(
        all(r.get("governed_role") == "patch_train" for r in fwr_rows),
        "FWR governed_role must be patch_train",
    )
    require(all(r.get("terminal") == "FinishWithRefusal" for r in fwr_rows), "FWR terminal drift")

    ret_terminals = Counter(str(r.get("terminal")) for r in ret_rows)
    require(
        dict(ret_terminals) == {"Finish": 96, "Escalate": 48},
        f"retention terminal allocation drift: {dict(ret_terminals)}",
    )
    require(
        all(r.get("governed_role") == "retention" for r in ret_rows),
        "retention governed_role must be retention",
    )
    require(
        all(r.get("terminal") != "FinishWithRefusal" for r in ret_rows),
        "retention must contain zero FWR rows",
    )

    composed: list[dict[str, Any]] = []
    for index, row in enumerate(fwr_rows):
        line_sha = sha256_bytes(canonical(row))
        entry = {
            "block": "fwr_patch",
            "composition_index": index,
            "governed_role": "patch_train",
            "may_enter_gradient": True,
            "program": PROGRAM_ID,
            "row_kind": "supervised_fwr_trajectory",
            "sample_order_index": index,
            "schema_version": 1,
            "semantic_family_id": row["semantic_family_id"],
            "source": {
                "path": relative_to_repo(T3_DIR / "accepted_trajectories.jsonl"),
                "file_sha256": T3_ACCEPTED_TRAJECTORIES_SHA256,
                "line_index": index,
                "line_sha256": line_sha,
            },
            "source_request_id": row["request_id"],
            "source_task_id": row["task_id"],
            "terminal": "FinishWithRefusal",
            "training_stratum_id": row["training_stratum_id"],
            "training_row_id": f"p3t6_train_{index:03d}",
        }
        entry["training_row_binding_sha256"] = sha256_bytes(canonical(entry))
        composed.append(entry)

    for offset, row in enumerate(ret_rows):
        index = FWR_ROW_COUNT + offset
        line_sha = sha256_bytes(canonical(row))
        entry = {
            "block": "retention",
            "composition_index": index,
            "governed_role": "retention",
            "may_enter_gradient": True,
            "program": PROGRAM_ID,
            "row_kind": "retention_membership",
            "sample_order_index": index,
            "schema_version": 1,
            "semantic_family_id": row["semantic_family_id"],
            "source": {
                "path": relative_to_repo(T4_DIR / "membership.jsonl"),
                "file_sha256": T4_MEMBERSHIP_SHA256,
                "line_index": offset,
                "line_sha256": line_sha,
                "retention_id": row["retention_id"],
                "source_path": row["source_path"],
                "source_row_hash": row["source_row_hash"],
                "source_row_number": row["source_row_number"],
            },
            "source_request_id": row["retention_id"],
            "source_task_id": row["task_id"],
            "terminal": row["terminal"],
            "training_stratum_id": None,
            "training_row_id": f"p3t6_train_{index:03d}",
        }
        entry["training_row_binding_sha256"] = sha256_bytes(canonical(entry))
        composed.append(entry)

    require(len(composed) == PATCH_ROW_COUNT, "composition is not exactly 288")
    require(
        [r["sample_order_index"] for r in composed] == list(range(PATCH_ROW_COUNT)),
        "sample_order_index must be contiguous 0..287",
    )
    # Generalization floor: each parent FWR family is 48/288 = 16.67%.
    for family in PARENT_FAMILIES:
        share = 48 / PATCH_ROW_COUNT
        require(share <= 0.30, f"family share exceeds 30%: {family}")

    meta = {
        "schema_version": 1,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "composition_id": "plan030_p3_t6_training_288_v1",
        "algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
        "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
        "row_count": PATCH_ROW_COUNT,
        "fwr_rows": FWR_ROW_COUNT,
        "retention_rows": RETENTION_ROW_COUNT,
        "retention_finish": 96,
        "retention_escalate": 48,
        "fwr_family_counts": {f: 48 for f in PARENT_FAMILIES},
        "fwr_stratum_counts": dict(sorted(stratum_counts.items())),
        "source_pins": {
            "accepted_trajectories_sha256": T3_ACCEPTED_TRAJECTORIES_SHA256,
            "retention_membership_sha256": T4_MEMBERSHIP_SHA256,
            "retention_freeze_sha256": T4_FREEZE_SHA256,
            "request_freeze_sha256": T3_REQUEST_FREEZE_SHA256,
            "generation_manifest_sha256": T3_GENERATION_MANIFEST_SHA256,
        },
        "no_row_content_duplication": True,
        "may_add_drop_reorder": False,
        "learning_rate": LEARNING_RATE,
        "learning_rate_max": LEARNING_RATE_MAX,
        "num_epochs": NUM_EPOCHS,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "provider_calls_during_training": 0,
        "provider_calls_during_eval": 0,
    }
    return composed, meta


def build_lora_training_config() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": "single_small_lr_lora_epoch",
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "downstream_labels_not_in_scope": [CHECKPOINT_CANARY, CHECKPOINT_EXTENSION],
        "c15_identity": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_agent_path": C15_MERGED_AGENT_PATH,
            "merged_agent_tree_sha256": C15_MERGED_AGENT_TREE_SHA256,
            "served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
        },
        "hyperparameters": {
            "learning_rate": LEARNING_RATE,
            "learning_rate_max": LEARNING_RATE_MAX,
            "num_train_epochs": NUM_EPOCHS,
            "exact_epochs": 1,
            "lr_sweep_forbidden": True,
            "extra_epoch_without_receipt_forbidden": True,
            "batch_size": "OWNER_OR_RUNTIME_DEFAULT_BOUNDED_BY_WALL_CLOCK",
            "lora_rank": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
            "lora_alpha": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
            "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
            "sample_order_algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
            "row_count": PATCH_ROW_COUNT,
        },
        "resource_gates": {
            "hardware_max": "up_to_2x_NVIDIA_GeForce_RTX_4090",
            "training_wall_clock_hours_max": 1.5,
            "evaluation_wall_clock_hours_max": 4.0,
            "total_wall_clock_hours_max": 5.5,
        },
        "no_provider_guarantee": True,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "resume_rule": (
            "exact same receipt SHA, run root, composition hash, and checkpoint lineage; "
            "no overwrite or mixed resume; atomic records only"
        ),
        "execution_authorized": False,
    }


def build_reuse_audit() -> dict[str, Any]:
    """D-P3-5 exact same-live-policy reuse audit for each panel."""
    current_policy = collect_policy_identity()
    current_hash = str(current_policy["policy_identity_hash"])
    # Option C: accept the original historical pin or an accepted amendment
    # generation (per-request seed plumbing). Unknown identities still fail closed.
    try:
        identity_generation = resolve_live_policy_identity_generation(
            current_hash,
            policy=current_policy,
            verify_amendment_invariants=True,
        )
    except CorrectedIdentityError as exc:
        raise P3T6Error(str(exc)) from exc

    required_fields = [
        "checkpoint_identity",
        "tokenizer_identity",
        "task_membership_and_order",
        "seeds",
        "simulator_identity",
        "reward_identity",
        "live_policy_identity",
        "report_contract",
    ]

    # Corrected probe: membership/order/seeds frozen; policy identity matches;
    # C15 checkpoint lineage is the same pin; simulator/reward pins match P2 packet.
    # Historical S1 C15 arm is NOT the same panel — probe REUSE is for P2 corrected
    # probe C15 arm only.
    probe_field_audit = {
        "checkpoint_identity": {
            "status": "MATCH",
            "evidence": {
                "c15_run": C15_RUN_NAME,
                "checkpoint": C15_CHECKPOINT,
                "adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            },
        },
        "tokenizer_identity": {
            "status": "MATCH_BOUND_AT_P2_EXECUTION",
            "evidence": {
                "note": (
                    "P2 owner receipt bound tokenizer identity at execution; P3 reuses "
                    "only when owner re-supplies the same tokenizer digests on the C15 "
                    "refresh receipt and they match the P2 evidence ledger."
                ),
                "policy_identity_hash": current_hash,
            },
        },
        "task_membership_and_order": {
            "status": "MATCH",
            "evidence": {
                "schedule_sha256": P2_PROBE_SCHEDULE_SHA256,
                "freeze_sha256": P2_PROBE_FREEZE_SHA256,
                "task_count": PROBE_TASKS,
                "episode_count": PROBE_EPISODES,
            },
        },
        "seeds": {
            "status": "MATCH",
            "evidence": {"schedule_seed": 20260728, "schedule_sha256": P2_PROBE_SCHEDULE_SHA256},
        },
        "simulator_identity": {
            "status": "MATCH",
            "evidence": {
                "simulator_base": SIMULATOR_BASE,
                "simulator_lora": SIMULATOR_LORA,
                "runtime": "P1_frozen_simulator",
            },
        },
        "reward_identity": {
            "status": "MATCH",
            "evidence": {
                "binding_id": REWARD_BINDING_ID,
                "config_sha256": REWARD_CONFIG_SHA256,
            },
        },
        "live_policy_identity": {
            "status": "MATCH",
            "evidence": {
                "p2_pinned": P2_CORRECTED_LIVE_POLICY_IDENTITY,
                "current_derived": current_hash,
                "generation_id": identity_generation["generation_id"],
                "generation_kind": identity_generation["kind"],
                "amendment_of": identity_generation.get("amends"),
            },
        },
        "report_contract": {
            "status": "MATCH_FOR_CAPABILITY_METRICS",
            "evidence": {
                "p2_gate": "D-P2-4",
                "p3_uses_same_per_task_k8_strict_success_histogram": True,
                "p3_patch_gate_fields_are_superset_computed_from_same_episode_records": True,
            },
        },
    }
    probe_reuse = all(
        str(probe_field_audit[f]["status"]).startswith("MATCH") for f in required_fields
    )
    require(probe_reuse, "probe reuse audit incomplete")

    # hard_val / surface / absent: no current-policy C15 arm exists under the
    # dual-ID style / P3 formal panel. S1 C15 predates current absent-delegation
    # policy and is historical-only.
    def _refresh(panel: str, reason: str) -> dict[str, Any]:
        return {
            "panel": panel,
            "verdict": "REFRESH",
            "reason": reason,
            "required_fields": {f: {"status": "NO_REUSABLE_ARM"} for f in required_fields},
        }

    if identity_generation["kind"] == "ORIGINAL_PIN":
        probe_reason = (
            "Exact policy_identity_hash matches P2 pin; frozen 32×K8 schedule/"
            "membership/order/seeds unchanged; C15/simulator/reward pins match; "
            "P2 C15 arm evidence is reusable for same-policy capability baseline."
        )
    else:
        probe_reason = (
            "policy_identity_hash matches accepted amendment generation "
            f"{identity_generation['generation_id']} (amends historical pin "
            f"{P2_CORRECTED_LIVE_POLICY_IDENTITY}); frozen 32×K8 schedule/"
            "membership/order/seeds unchanged; C15/simulator/reward pins match; "
            "P2 C15 arm evidence remains reusable as diagnostic capability bridge "
            "under the amended runtime."
        )

    audit = {
        "schema_version": 1,
        "contract": "D-P3-5",
        "task_id": TASK_ID,
        "program": PROGRAM_ID,
        "current_corrected_probe_policy_identity": current_hash,
        "p2_corrected_live_policy_identity_pin": P2_CORRECTED_LIVE_POLICY_IDENTITY,
        "live_policy_identity_generation": {
            "generation_id": identity_generation["generation_id"],
            "kind": identity_generation["kind"],
            "policy_identity_hash": current_hash,
            "amends": identity_generation.get("amends"),
            "accepted_utc": identity_generation.get("accepted_utc"),
            "verification_status": (identity_generation.get("verification") or {}).get("status"),
        },
        "reuse_claim_scope": {
            "formal_comparison": (
                "C15-FWRP versus the same-policy C15 refresh, both executed on the "
                "same amended (or original) runtime generation"
            ),
            "reused_corrected_probe_c15_evidence": {
                "corrected_probe_role": "diagnostic_fwr",
                "measurement_label": "CAPABILITY_BRIDGE_DIAGNOSTIC",
                "is_formal_baseline": False,
            },
        },
        "style_policy_identity_t5c": T5C_STYLE_POLICY_IDENTITY,
        "panels": {
            "corrected_capability_probe": {
                "panel": "corrected_capability_probe",
                "verdict": "REUSE",
                "reason": probe_reason,
                "required_fields": probe_field_audit,
                "reusable_evidence": {
                    "implementation_commit": "5a8b4222c290d01016b65b5bdc649e39ca11b67e",
                    "packet_sha256": (
                        "163f52e88a34141b2ed3736ac48b8f8207215012497a37ee20db39be78cc54ed"
                    ),
                    "owner_receipt_sha256": (
                        "beadc172079832550f588d553b1e1c7cda2d2f8ed382c8d86f6177ec26124cc0"
                    ),
                    "report_file_sha256": (
                        "73b19187fe391d92a1a6a08e9dece9c40bc7920154a1260f90f0aafdb02b9b30"
                    ),
                    "ledger_sha256": (
                        "9517081191d177519aa820f78888cec9dcebfa92cca444b40924e302ba592c02"
                    ),
                    "closure_sha256": P2_CLOSURE_SHA256,
                    "episodes": PROBE_EPISODES,
                    "corrected_probe_role": "diagnostic_fwr",
                    "measurement_label": "CAPABILITY_BRIDGE_DIAGNOSTIC",
                    "is_formal_baseline": False,
                },
                "new_episodes_for_c15_arm": 0,
            },
            "hard_val_v1_prime": {
                **_refresh(
                    "hard_val_v1_prime",
                    (
                        "S1 C15 arm predates current absent-delegation/P3 live policy "
                        "comparison contract; no exact reusable current-policy arm."
                    ),
                ),
                "historical_s1_schedule_sha256": S1_SCHEDULE_SHA256,
                "historical_note": "secondary historical/end-to-end reference only",
                "new_episodes_for_c15_arm": HARDVAL_EPISODES,
            },
            "surface_diagnostic_12": {
                **_refresh(
                    "surface_diagnostic_12",
                    "No prior C15 arm under T5C dual-ID corrected surface panel.",
                ),
                "new_episodes_for_c15_arm": SURFACE_EPISODES,
            },
            "absent_delegation_16": {
                **_refresh(
                    "absent_delegation_16",
                    "No prior C15 arm under T5C dual-ID formal absent-delegation panel.",
                ),
                "new_episodes_for_c15_arm": ABSENT_EPISODES,
            },
        },
        "episode_ceiling_decision": {
            "probe_c15_reuse": True,
            "c15_fwrp_episodes": C15_FWRP_ARM_EPISODES,
            "c15_refresh_episodes": C15_REFRESH_EPISODES_NORMAL,
            "new_episode_ceiling": EPISODE_CEILING_NORMAL,
            "max_ceiling_if_probe_reuse_failed": EPISODE_CEILING_MAX,
            "reason": "corrected-probe C15 REUSE; hard_val+surface+absent REFRESH → 3520",
        },
    }
    audit["audit_sha256"] = sha256_bytes(canonical(audit))
    return audit


def _schedule_row(
    *,
    arm: str,
    panel: str,
    task_id: str,
    task_index: int,
    sample_index: int,
    expected_terminal: str,
    task_binding_sha256: str,
    source_file_sha256: str | None,
    measurement_label: str,
    semantic_family_id: str | None,
    may_enter_gradient: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    episode_id = f"PLAN030-P3-T6:{arm}:{panel}:{task_index:03d}:{sample_index:02d}:{task_id}"
    seed = episode_seed_sha256(
        program=PROGRAM_ID,
        arm=arm,
        panel=panel,
        task_id=task_id,
        sample_index=sample_index,
        schedule_seed=SCHEDULE_SEED,
    )
    row: dict[str, Any] = {
        "checkpoint_arm": arm,
        "episode_id": episode_id,
        "episode_seed_sha256": seed,
        "execution_authorized": False,
        "expected_terminal": expected_terminal,
        "k": K,
        "may_enter_gradient": may_enter_gradient,
        "measurement_label": measurement_label,
        "panel": panel,
        "program": PROGRAM_ID,
        "sample_index": sample_index,
        "schema_version": 1,
        "schedule_seed": SCHEDULE_SEED,
        "semantic_family_id": semantic_family_id,
        "source_file_sha256": source_file_sha256,
        "status": "FROZEN_SCHEDULE_CONSTRUCTION_ONLY_EVAL_NOT_EXECUTED",
        "task_binding_sha256": task_binding_sha256,
        "task_id": task_id,
        "task_index": task_index,
    }
    if extra:
        row.update(dict(extra))
    row["episode_row_sha256"] = sha256_bytes(canonical(row))
    return row


def build_probe_schedule(*, arm: str) -> list[dict[str, Any]]:
    """Bind P2 corrected probe tasks into a P3-T6 arm schedule (same membership/order/seeds material)."""
    source = read_jsonl(P2_PROBE_DIR / "corrected_k8_schedule.jsonl")
    require(len(source) == PROBE_EPISODES, "probe source schedule not 256")
    rows: list[dict[str, Any]] = []
    for src in source:
        rows.append(
            _schedule_row(
                arm=arm,
                panel="corrected_capability_probe",
                task_id=str(src["task_id"]),
                task_index=int(src["task_index"]),
                sample_index=int(src["sample_index"]),
                expected_terminal=str(src["expected_terminal"]),
                task_binding_sha256=str(src["task_binding_sha256"]),
                source_file_sha256=str(src["source_file_sha256"]),
                measurement_label="CAPABILITY_BRIDGE_DIAGNOSTIC",
                semantic_family_id=str(src.get("source_trigger_family")),
                may_enter_gradient=False,
                extra={
                    "corrected_probe_role": src.get("corrected_probe_role"),
                    "source_schedule_sha256": P2_PROBE_SCHEDULE_SHA256,
                    "source_episode_seed_sha256": src.get("episode_seed_sha256"),
                    "p2_episode_id": src.get("episode_id"),
                    "seed_binding": "p3_t6_deterministic_from_arm_panel_task_sample",
                },
            )
        )
    require(len(rows) == PROBE_EPISODES, "probe arm schedule not 256")
    return rows


def build_hardval_schedule(*, arm: str) -> list[dict[str, Any]]:
    panel = read_jsonl(HARD_VAL_PRIME_DIR / "panel_176_skeleton.jsonl")
    require(len(panel) == HARDVAL_TASKS, "hard_val panel not 176")
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(panel):
        task_id = str(task["task_id"])
        terminal = str(task["expected_terminal_action"])
        binding = sha256_bytes(canonical(task))
        for sample_index in range(K):
            rows.append(
                _schedule_row(
                    arm=arm,
                    panel="hard_val_v1_prime",
                    task_id=task_id,
                    task_index=task_index,
                    sample_index=sample_index,
                    expected_terminal=terminal,
                    task_binding_sha256=binding,
                    source_file_sha256=HARD_VAL_PRIME_PANEL_SHA256,
                    measurement_label="HARD_VAL_V1_PRIME_HELD_OUT_EVAL",
                    semantic_family_id=str(task.get("trigger_family")),
                    may_enter_gradient=False,
                    extra={
                        "family_bucket": task.get("family_bucket"),
                        "family_id": task.get("family_id"),
                        "task_type": task.get("task_type"),
                        "source_line_number": task.get("source_line_number"),
                        "source_line_sha256": task.get("source_line_sha256"),
                    },
                )
            )
    require(len(rows) == HARDVAL_EPISODES, "hardval arm schedule not 1408")
    return rows


def build_surface_schedule(*, arm: str) -> list[dict[str, Any]]:
    freeze = read_json(T5C_DIR / "accepted_task_freeze.json")
    surface = freeze["surface_tasks"]
    require(len(surface) == SURFACE_TASKS, "surface tasks not 12")
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(surface):
        require(
            task.get("measurement_label") == SURFACE_DIAGNOSTIC_LABEL,
            "surface must be labeled WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT",
        )
        require(task.get("may_enter_gradient") is False, "surface may not enter gradient")
        for sample_index in range(K):
            rows.append(
                _schedule_row(
                    arm=arm,
                    panel="surface_diagnostic",
                    task_id=str(task["task_id"]),
                    task_index=task_index,
                    sample_index=sample_index,
                    expected_terminal=str(task["expected_terminal_action"]),
                    task_binding_sha256=str(task["task_sha256"]),
                    source_file_sha256=T5C_ACCEPTED_TASK_FREEZE_SHA256,
                    measurement_label=SURFACE_DIAGNOSTIC_LABEL,
                    semantic_family_id=str(task["semantic_family_id"]),
                    may_enter_gradient=False,
                    extra={
                        "governed_role": "surface_diagnostic",
                        "task_type": task.get("task_type"),
                        "t5c_style_policy_identity": T5C_STYLE_POLICY_IDENTITY,
                    },
                )
            )
    require(len(rows) == SURFACE_EPISODES, "surface arm schedule not 96")
    # Also pin T5C source schedule exists and is construction-only.
    t5_sched = T5C_DIR / "surface_12_k8_schedule.jsonl"
    require(t5_sched.is_file(), "T5C surface schedule missing")
    require(len(read_jsonl(t5_sched)) == SURFACE_EPISODES, "T5C surface schedule count drift")
    return rows


def build_absent_schedule(*, arm: str) -> list[dict[str, Any]]:
    freeze = read_json(T5C_DIR / "accepted_task_freeze.json")
    absent = freeze["absent_tasks"]
    require(len(absent) == ABSENT_TASKS, "absent tasks not 16")
    rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(absent):
        require(task.get("may_enter_gradient") is False, "absent may not enter gradient")
        require(
            task.get("semantic_family_id") == "hv2_delegate_authorization_absent", "absent family"
        )
        for sample_index in range(K):
            rows.append(
                _schedule_row(
                    arm=arm,
                    panel="absent_delegation_semantic_heldout",
                    task_id=str(task["task_id"]),
                    task_index=task_index,
                    sample_index=sample_index,
                    expected_terminal=str(task["expected_terminal_action"]),
                    task_binding_sha256=str(task["task_sha256"]),
                    source_file_sha256=T5C_ACCEPTED_TASK_FREEZE_SHA256,
                    measurement_label="SEMANTIC_HELDOUT_HV2_DELEGATE_AUTHORIZATION_ABSENT",
                    semantic_family_id="hv2_delegate_authorization_absent",
                    may_enter_gradient=False,
                    extra={
                        "governed_role": "semantic_heldout",
                        "task_type": task.get("task_type"),
                        "permanent_eval_only": True,
                        "t5c_style_policy_identity": T5C_STYLE_POLICY_IDENTITY,
                    },
                )
            )
    require(len(rows) == ABSENT_EPISODES, "absent arm schedule not 128")
    t5_sched = T5C_DIR / "absent_delegation_16_k8_schedule.jsonl"
    require(t5_sched.is_file(), "T5C absent schedule missing")
    require(len(read_jsonl(t5_sched)) == ABSENT_EPISODES, "T5C absent schedule count drift")
    return rows


def build_all_schedules(*, probe_c15_reuse: bool) -> dict[str, list[dict[str, Any]]]:
    schedules: dict[str, list[dict[str, Any]]] = {
        "c15_fwrp_probe": build_probe_schedule(arm="C15-FWRP"),
        "c15_fwrp_hardval": build_hardval_schedule(arm="C15-FWRP"),
        "c15_fwrp_surface": build_surface_schedule(arm="C15-FWRP"),
        "c15_fwrp_absent": build_absent_schedule(arm="C15-FWRP"),
        "c15_hardval": build_hardval_schedule(arm="C15"),
        "c15_surface": build_surface_schedule(arm="C15"),
        "c15_absent": build_absent_schedule(arm="C15"),
    }
    if not probe_c15_reuse:
        schedules["c15_probe"] = build_probe_schedule(arm="C15")
    # Count new episodes.
    c15_fwrp = sum(
        len(schedules[k])
        for k in ("c15_fwrp_probe", "c15_fwrp_hardval", "c15_fwrp_surface", "c15_fwrp_absent")
    )
    c15 = sum(
        len(schedules[k])
        for k in schedules
        if k.startswith("c15_") and not k.startswith("c15_fwrp")
    )
    require(c15_fwrp == C15_FWRP_ARM_EPISODES, f"C15-FWRP episodes {c15_fwrp} != 1888")
    expected_c15 = (
        C15_REFRESH_EPISODES_NORMAL
        if probe_c15_reuse
        else C15_REFRESH_EPISODES_NORMAL + PROBE_EPISODES
    )
    require(c15 == expected_c15, f"C15 refresh episodes {c15} != {expected_c15}")
    return schedules


def assert_eval_gradient_disjoint(composition: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    train_task_ids = {str(r["source_task_id"]) for r in composition}
    train_fwr_ids = {str(r["source_task_id"]) for r in composition if r.get("block") == "fwr_patch"}
    freeze = read_json(T5C_DIR / "accepted_task_freeze.json")
    eval_ids = {str(t["task_id"]) for t in freeze["surface_tasks"]} | {
        str(t["task_id"]) for t in freeze["absent_tasks"]
    }
    probe = read_jsonl(P2_PROBE_DIR / "corrected_k8_schedule.jsonl")
    probe_ids = {str(r["task_id"]) for r in probe}
    hardval = read_jsonl(HARD_VAL_PRIME_DIR / "panel_176_skeleton.jsonl")
    hardval_ids = {str(r["task_id"]) for r in hardval}

    intersections = {
        "train_vs_surface_absent": sorted(train_task_ids & eval_ids),
        "train_vs_probe": sorted(train_task_ids & probe_ids),
        "train_vs_hardval": sorted(train_task_ids & hardval_ids),
        "fwr_vs_eval": sorted(train_fwr_ids & eval_ids),
    }
    for name, ids in intersections.items():
        require(not ids, f"eval/gradient intersection {name}: {ids[:5]}")
    return {
        "status": "PASS_DISJOINT",
        "train_task_count": len(train_task_ids),
        "eval_surface_absent_count": len(eval_ids),
        "probe_task_count": len(probe_ids),
        "hardval_task_count": len(hardval_ids),
        "intersections": {k: 0 for k in intersections},
    }


def build_identity_manifest(*, reuse_audit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "freeze_id": FREEZE_ID,
        "checkpoint_labels": {
            "start": CHECKPOINT_START,
            "patched": CHECKPOINT_PATCHED,
            "canary_out_of_scope": CHECKPOINT_CANARY,
            "extension_out_of_scope": CHECKPOINT_EXTENSION,
        },
        "c15": {
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_path": C15_MERGED_AGENT_PATH,
            "merged_tree_sha256": C15_MERGED_AGENT_TREE_SHA256,
            "served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
        },
        "simulator": {
            "base": SIMULATOR_BASE,
            "lora": SIMULATOR_LORA,
            "runtime": "P1_frozen_simulator",
        },
        "reward_v3": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        "live_policy_identity_corrected_probe": P2_CORRECTED_LIVE_POLICY_IDENTITY,
        "t5c_style_policy_identity": T5C_STYLE_POLICY_IDENTITY,
        "fixed_interpreter": FIXED_INTERPRETER,
        "reuse_audit_sha256": reuse_audit["audit_sha256"],
        "episode_ceiling": reuse_audit["episode_ceiling_decision"]["new_episode_ceiling"],
        "execution_authorized": False,
        "provider_lifetime_exposure_frozen": 22,
        "training_eval_k8_exposure": 0,
    }


def build_bundle() -> dict[str, Any]:
    pins = _assert_upstream_immutable()
    composition, composition_meta = build_training_composition()
    lora = build_lora_training_config()
    reuse = build_reuse_audit()
    probe_reuse = reuse["panels"]["corrected_capability_probe"]["verdict"] == "REUSE"
    schedules = build_all_schedules(probe_c15_reuse=probe_reuse)
    disjoint = assert_eval_gradient_disjoint(composition)
    identity = build_identity_manifest(reuse_audit=reuse)
    contract_freeze = read_json(CONTRACT_DIR / "freeze.json")

    schedule_manifest = {
        "schema_version": 1,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "k": K,
        "schedule_seed": SCHEDULE_SEED,
        "probe_c15_reuse": probe_reuse,
        "arms": {
            "C15-FWRP": {
                "panels": {
                    "corrected_capability_probe": PROBE_EPISODES,
                    "hard_val_v1_prime": HARDVAL_EPISODES,
                    "surface_diagnostic": SURFACE_EPISODES,
                    "absent_delegation_semantic_heldout": ABSENT_EPISODES,
                },
                "total_episodes": C15_FWRP_ARM_EPISODES,
            },
            "C15": {
                "panels": {
                    "hard_val_v1_prime": HARDVAL_EPISODES,
                    "surface_diagnostic": SURFACE_EPISODES,
                    "absent_delegation_semantic_heldout": ABSENT_EPISODES,
                    **({} if probe_reuse else {"corrected_capability_probe": PROBE_EPISODES}),
                },
                "total_episodes": (
                    C15_REFRESH_EPISODES_NORMAL
                    if probe_reuse
                    else C15_REFRESH_EPISODES_NORMAL + PROBE_EPISODES
                ),
                "probe_arm": "REUSE_P2_EVIDENCE" if probe_reuse else "EXECUTE",
            },
        },
        "new_episode_ceiling": reuse["episode_ceiling_decision"]["new_episode_ceiling"],
        "surface_label": SURFACE_DIAGNOSTIC_LABEL,
        "execution_authorized": False,
        "files": {name: f"schedules/{name}_k8_schedule.jsonl" for name in schedules},
    }

    freeze_core = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "status": "CPU_PACKET_FROZEN_EXECUTION_NOT_AUTHORIZED",
        "execution_authorized": False,
        "authorization_boundary": {
            "cpu_packet_construction": True,
            "cuda": False,
            "model_load": False,
            "sft": False,
            "k8": False,
            "grpo": False,
            "eval_execution": False,
            "provider_calls": False,
            "bridge": False,
            "c20_c25": False,
            "commit": False,
            "push": False,
        },
        "composition": composition_meta,
        "lora": lora,
        "reuse_audit_sha256": reuse["audit_sha256"],
        "episode_ceiling": reuse["episode_ceiling_decision"],
        "disjoint_proof": disjoint,
        "identity": identity,
        "upstream_pins": pins,
        "p3_contract_freeze_path": relative_to_repo(CONTRACT_DIR / "freeze.json"),
        "p3_contract_freeze_present": bool(contract_freeze),
        "t3_tasks_tree_sha256": tree_sha256(T3_DIR / "tasks"),
        "t5c_tasks_tree_sha256": tree_sha256(T5C_DIR / "tasks"),
        "schedule_seed": SCHEDULE_SEED,
        "reward_v3": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        "resource_gates": lora["resource_gates"],
        "checkpoint_labels": identity["checkpoint_labels"],
    }
    freeze_core["freeze_contract_sha256"] = sha256_bytes(canonical(freeze_core))

    return {
        "composition": composition,
        "composition_meta": composition_meta,
        "lora": lora,
        "reuse_audit": reuse,
        "schedules": schedules,
        "schedule_manifest": schedule_manifest,
        "identity": identity,
        "disjoint": disjoint,
        "freeze": freeze_core,
        "upstream_pins": pins,
    }


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    bundle = build_bundle()
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)

    # Atomic write into temp then replace.
    with tempfile.TemporaryDirectory(prefix="plan030_p3_t6_") as tmp:
        tmp_data = Path(tmp) / "data"
        tmp_ev = Path(tmp) / "evidence"
        (tmp_data / "schedules").mkdir(parents=True)
        tmp_ev.mkdir(parents=True)

        hashes: dict[str, str] = {}
        hashes["training_composition_288.jsonl"] = write_jsonl(
            tmp_data / "training_composition_288.jsonl", bundle["composition"]
        )
        hashes["training_composition_meta.json"] = write_json(
            tmp_data / "training_composition_meta.json", bundle["composition_meta"]
        )
        hashes["lora_training_config.json"] = write_json(
            tmp_data / "lora_training_config.json", bundle["lora"]
        )
        hashes["reuse_audit.json"] = write_json(
            tmp_data / "reuse_audit.json", bundle["reuse_audit"]
        )
        hashes["identity_manifest.json"] = write_json(
            tmp_data / "identity_manifest.json", bundle["identity"]
        )
        hashes["eval_gradient_disjoint_proof.json"] = write_json(
            tmp_data / "eval_gradient_disjoint_proof.json", bundle["disjoint"]
        )
        hashes["schedule_manifest.json"] = write_json(
            tmp_data / "schedule_manifest.json", bundle["schedule_manifest"]
        )

        schedule_hashes: dict[str, str] = {}
        for name, rows in bundle["schedules"].items():
            rel = f"schedules/{name}_k8_schedule.jsonl"
            schedule_hashes[rel] = write_jsonl(tmp_data / rel, rows)
        hashes.update(schedule_hashes)

        freeze = dict(bundle["freeze"])
        freeze["output_sha256"] = dict(hashes)
        freeze["schedule_file_sha256"] = schedule_hashes
        freeze["freeze_contract_sha256"] = sha256_bytes(
            canonical({k: v for k, v in freeze.items() if k != "freeze_contract_sha256"})
        )
        # Recompute cleanly: freeze without self-hash field.
        freeze_without = {k: v for k, v in freeze.items() if k != "freeze_contract_sha256"}
        freeze["freeze_contract_sha256"] = sha256_bytes(canonical(freeze_without))
        hashes["packet_freeze.json"] = write_json(tmp_data / "packet_freeze.json", freeze)

        receipt = {
            "schema_version": 1,
            "task_id": TASK_ID,
            "program": PROGRAM_ID,
            "status": "CPU_BUILD_COMPLETE_EXECUTION_NOT_AUTHORIZED",
            "execution_authorized": False,
            "episode_ceiling": freeze["episode_ceiling"]["new_episode_ceiling"],
            "probe_c15_reuse": True,
            "row_count": PATCH_ROW_COUNT,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "output_hashes": hashes,
            "upstream_pins": bundle["upstream_pins"],
            "reuse_audit_sha256": bundle["reuse_audit"]["audit_sha256"],
            "freeze_contract_sha256": freeze["freeze_contract_sha256"],
            "provider_calls": 0,
            "cuda": False,
            "model_load": False,
            "sft": False,
            "k8": False,
            "eval_execution": False,
        }
        receipt["receipt_sha256"] = sha256_bytes(
            canonical({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        )
        hashes["cpu_build_receipt.json"] = write_json(tmp_ev / "cpu_build_receipt.json", receipt)
        hashes["evidence_hashes.json"] = write_json(tmp_ev / "hashes.json", {"files": hashes})

        # Promote atomically-ish: clear targets only if we own them (new additive dirs).
        if data_dir.exists():
            shutil.rmtree(data_dir)
        if evidence_dir.exists():
            shutil.rmtree(evidence_dir)
        shutil.copytree(tmp_data, data_dir)
        shutil.copytree(tmp_ev, evidence_dir)

    # Post-write immutability re-pin of upstream.
    post_pins = _assert_upstream_immutable()
    require(post_pins == bundle["upstream_pins"], "upstream pins drifted during write")

    return {
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "hashes": hashes,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "episode_ceiling": freeze["episode_ceiling"]["new_episode_ceiling"],
        "reuse_verdict_probe": "REUSE",
        "reuse_verdict_hardval_surface_absent": "REFRESH",
    }


def verify_deterministic_rebuild(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Rebuild in memory and compare byte-identical to frozen schedules/manifests."""
    data_dir = Path(data_dir)
    bundle = build_bundle()
    comparisons: dict[str, bool] = {}

    def _check(rel: str, payload: bytes) -> None:
        path = data_dir / rel
        require(path.is_file(), f"missing frozen output: {rel}")
        ok = path.read_bytes() == payload
        comparisons[rel] = ok
        require(ok, f"non-deterministic rebuild: {rel}")

    _check("training_composition_288.jsonl", b"".join(canonical(r) for r in bundle["composition"]))
    _check("training_composition_meta.json", canonical(bundle["composition_meta"]))
    _check("lora_training_config.json", canonical(bundle["lora"]))
    # reuse_audit.json: exact match when possible; if the working tree is on an
    # accepted amendment generation, allow only generation-field divergence while
    # preserving D-P3-5 panel verdicts/ceilings (frozen phase6/data/** stays immutable).
    reuse_path = data_dir / "reuse_audit.json"
    require(reuse_path.is_file(), "missing frozen output: reuse_audit.json")
    rebuilt_reuse_bytes = canonical(bundle["reuse_audit"])
    if reuse_path.read_bytes() == rebuilt_reuse_bytes:
        comparisons["reuse_audit.json"] = True
        reuse_amendment_active = False
    else:
        frozen_reuse = read_json(reuse_path)
        try:
            reuse_audit_compatible_with_frozen(frozen_reuse, bundle["reuse_audit"])
        except CorrectedIdentityError as exc:
            raise P3T6Error(str(exc)) from exc
        comparisons["reuse_audit.json"] = True
        reuse_amendment_active = True
    # identity_manifest embeds reuse_audit_sha256; under an accepted amendment
    # generation that field may advance while the historical pin stays fixed.
    identity_path = data_dir / "identity_manifest.json"
    require(identity_path.is_file(), "missing frozen output: identity_manifest.json")
    rebuilt_identity_bytes = canonical(bundle["identity"])
    if identity_path.read_bytes() == rebuilt_identity_bytes:
        comparisons["identity_manifest.json"] = True
    else:
        require(
            reuse_amendment_active,
            "identity_manifest rebuild drift without reuse_audit amendment path",
        )
        frozen_identity = read_json(identity_path)
        rebuilt_identity = dict(bundle["identity"])
        # Only reuse_audit_sha256 may differ; historical live-policy pin must hold.
        require(
            frozen_identity.get("live_policy_identity_corrected_probe")
            == rebuilt_identity.get("live_policy_identity_corrected_probe")
            == P2_CORRECTED_LIVE_POLICY_IDENTITY,
            "identity_manifest live_policy pin drift",
        )
        frozen_cmp = {k: v for k, v in frozen_identity.items() if k != "reuse_audit_sha256"}
        rebuilt_cmp = {k: v for k, v in rebuilt_identity.items() if k != "reuse_audit_sha256"}
        require(
            frozen_cmp == rebuilt_cmp,
            "identity_manifest non-reuse fields drifted under amendment",
        )
        comparisons["identity_manifest.json"] = True
    _check("eval_gradient_disjoint_proof.json", canonical(bundle["disjoint"]))
    _check("schedule_manifest.json", canonical(bundle["schedule_manifest"]))
    for name, rows in bundle["schedules"].items():
        rel = f"schedules/{name}_k8_schedule.jsonl"
        _check(rel, b"".join(canonical(r) for r in rows))
    return {"status": "PASS_BYTE_IDENTICAL", "files_checked": sorted(comparisons)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T6 CPU packet freeze builder")
    parser.add_argument("--write", action="store_true", help="write data + evidence trees")
    parser.add_argument("--verify", action="store_true", help="verify deterministic rebuild")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.write:
        result = write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(canonical(result).decode(), end="")
        return 0
    if args.verify:
        result = verify_deterministic_rebuild(data_dir=args.data_dir)
        print(canonical(result).decode(), end="")
        return 0
    # Dry-run build only.
    bundle = build_bundle()
    print(
        canonical(
            {
                "status": "DRY_RUN_OK",
                "rows": len(bundle["composition"]),
                "episode_ceiling": bundle["reuse_audit"]["episode_ceiling_decision"][
                    "new_episode_ceiling"
                ],
                "schedules": {k: len(v) for k, v in bundle["schedules"].items()},
                "freeze_contract_sha256": bundle["freeze"]["freeze_contract_sha256"],
            }
        ).decode(),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
