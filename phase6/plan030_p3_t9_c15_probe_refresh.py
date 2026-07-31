"""P3-T9 matched-condition C15 probe refresh (256 episodes; cumulative ceiling 3776).

Derives a C15 probe schedule from the frozen C15-FWRP probe schedule (arm +
episode_id only), gates C15 probe execution on a verified reuse-invalidation
record, and runs under the same merged-form serving config as the completed
full dual-GPU eval.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    EPISODE_CEILING_MAX,
    EPISODE_CEILING_NORMAL,
    P2_CORRECTED_LIVE_POLICY_IDENTITY,
    PROBE_EPISODES,
    PROBE_TASKS,
    PROGRAM_ID,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SCHEDULE_SEED,
    K,
    canonical,
    file_sha256,
    is_sha256,
    read_json,
    read_jsonl,
    require,
    sha256_bytes,
    write_json,
    write_jsonl,
)
from phase6.plan030_p3_t8_common import (
    EVAL_WALL_CLOCK_HOURS_MAX,
    WallClockGuard,
)
from phase6.plan030_p3_t8_eval_driver import (
    aggregate_arm_metrics,
    run_eval_arm,
)
from phase6.plan030_p3_t8_live_eval_factory import (
    FORBIDDEN_C15_PROBE_RERUN,
    MATCHED_SERVING_CONFIG,
    build_live_eval_backend,
    verify_c15_probe_reuse_invalidation,
)

T9_PROGRAM_ID = "plan030_p3_t9_c15_probe_refresh_v1"
T9_TASK_ID = "P3-T9"
T9_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_t9_c15_probe_refresh_v1"
T9_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_t9_c15_probe_refresh"
SOURCE_FWRP_PROBE = DEFAULT_DATA_DIR / "schedules" / "c15_fwrp_probe_k8_schedule.jsonl"
AMENDMENT_RECORD_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p2_live_policy_identity_amendment/amendment_g1_record.json"
)
REUSE_AUDIT_PATH = DEFAULT_DATA_DIR / "reuse_audit.json"

# Completed full-eval pins (matched-condition baseline).
COMPLETED_EVAL_REPORT_REL = (
    "agentic-gov-runs/plan030-p3-gpua-eval-full-cae1fec-20260731T094800Z"
    "/eval/eval_driver_report.json"
)
COMPLETED_FWRP_MERGED_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_fwrp_merged/c15_fwrp_cae1fec_bdd777fe_merged_bf16"
)
COMPLETED_FWRP_MERGED_TREE_SHA256 = (
    "cba6b4ad16d50afcf1ebcd1ededae0f71f5b793cff8e41e78b1d3dabf54a9dc6"
)
COMPLETED_TRAIN_CKPT_TREE_SHA256 = (
    "bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40"
)
COMPLETED_TRAIN_RUN_ROOT = (
    "/root/autodl-tmp/agentic-gov-runs/plan030-p3-gpua-art-cae1fec-20260731T081806Z"
)
AMENDED_LIVE_POLICY_IDENTITY = "91619783e1c47b00cffdd75752bd7c01eda8d43ad91b24a22eb6260977f9c178"
AMENDMENT_GENERATION_ID = "P2_CORRECTED_LIVE_POLICY_IDENTITY_V2_PER_REQUEST_SEED"
AMENDMENT_RECORD_ID = "PLAN030-P2-LIVE-POLICY-IDENTITY-AMENDMENT-G1"
THRESHOLD_MINIMUM_FWR_TASKS = 6

# Previously measured C15-FWRP probe (completed full eval) — fixed baseline.
FWRP_PROBE_BASELINE = {
    "arm": CHECKPOINT_PATCHED,
    "panel": "corrected_capability_probe",
    "fwr_strict_successes": 26,
    "fwr_n": 192,
    "fwr_histogram": {"0": 9, "1": 8, "2": 5, "4": 2},
    "in_band_2_to_6_of_8": 7,
    "threshold_minimum_fwr_tasks": THRESHOLD_MINIMUM_FWR_TASKS,
    "anchor_strict_successes": 56,
    "anchor_n": 64,
    "source": "plan030-p3-gpua-eval-full-cae1fec-20260731T094800Z/C15-FWRP/probe",
}

# Superseded cross-condition P2 C15 probe (different runtime/sampling regime).
P2_CROSS_CONDITION_BASELINE = {
    "arm": CHECKPOINT_START,
    "panel": "corrected_capability_probe",
    "fwr_strict_successes": 20,
    "fwr_n": 192,
    "in_band_2_to_6_of_8": 5,
    "anchor_strict_successes": 61,
    "anchor_n": 64,
    "measurement_label": "SUPERSEDED_CROSS_CONDITION_P2_REUSE",
    "note": (
        "Measured under original live-policy identity fea82a0b…; not comparable "
        "to V2 per-request-seed regime."
    ),
}


def derive_c15_probe_rows(
    source_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Arm-only derivation from frozen C15-FWRP probe schedule.

    Preserves task set, K8, order, episode_seed_sha256, panel, and role labels.
    Changes checkpoint_arm → C15 and episode_id; recomputes episode_row_sha256.
    """
    if source_rows is None:
        source_rows = read_jsonl(SOURCE_FWRP_PROBE)
    require(len(source_rows) == PROBE_EPISODES, f"source probe must be {PROBE_EPISODES}")
    derived: list[dict[str, Any]] = []
    for src in source_rows:
        require(src.get("checkpoint_arm") == CHECKPOINT_PATCHED, "source arm must be C15-FWRP")
        require(src.get("panel") == "corrected_capability_probe", "source panel")
        require(src.get("k") == K, "source k")
        require(src.get("program") == PROGRAM_ID, "source program")
        require(is_sha256(src.get("episode_seed_sha256")), "source seed")
        require(is_sha256(src.get("episode_row_sha256")), "source row hash")
        task_index = int(src["task_index"])
        sample_index = int(src["sample_index"])
        task_id = str(src["task_id"])
        episode_id = (
            f"PLAN030-P3-T6:{CHECKPOINT_START}:corrected_capability_probe:"
            f"{task_index:03d}:{sample_index:02d}:{task_id}"
        )
        row = dict(src)
        row["checkpoint_arm"] = CHECKPOINT_START
        row["episode_id"] = episode_id
        # Seeds stay identical to FWRP for matched sampling conditions.
        row["episode_seed_sha256"] = src["episode_seed_sha256"]
        row["source_fwrp_episode_id"] = src["episode_id"]
        row["source_fwrp_episode_row_sha256"] = src["episode_row_sha256"]
        row["derivation"] = "t9_arm_only_from_c15_fwrp_probe_seed_preserving"
        row["t9_program"] = T9_PROGRAM_ID
        row.pop("episode_row_sha256", None)
        row["episode_row_sha256"] = sha256_bytes(canonical(row))
        derived.append(row)

    # Fail-closed membership / order / seed / count checks.
    require(len(derived) == PROBE_EPISODES, "derived count")
    src_tasks = [r["task_id"] for r in source_rows]
    dst_tasks = [r["task_id"] for r in derived]
    require(src_tasks == dst_tasks, "task order/membership drift")
    require(
        [r["episode_seed_sha256"] for r in source_rows]
        == [r["episode_seed_sha256"] for r in derived],
        "seed preservation drift",
    )
    require(
        [r["sample_index"] for r in source_rows] == [r["sample_index"] for r in derived],
        "sample_index drift",
    )
    require(
        all(r["checkpoint_arm"] == CHECKPOINT_START for r in derived),
        "derived arm",
    )
    require(
        all(r["episode_id"] != s["episode_id"] for r, s in zip(derived, source_rows, strict=True)),
        "episode_id must change with arm",
    )
    require(
        all(
            r["episode_row_sha256"] != s["episode_row_sha256"]
            for r, s in zip(derived, source_rows, strict=True)
        ),
        "row hash must change with arm",
    )
    roles = Counter(str(r.get("corrected_probe_role")) for r in derived)
    require(roles.get("diagnostic_fwr") == 192, "FWR role count")
    require(roles.get("escalate_anchor") == 64, "anchor role count")
    require(len({r["task_id"] for r in derived}) == PROBE_TASKS, "task count")
    return derived


def build_reuse_invalidation_record() -> dict[str, Any]:
    """Construct the verified reuse-invalidation authority for C15 probe refresh."""
    amendment = read_json(AMENDMENT_RECORD_PATH)
    amendment_file_sha = file_sha256(AMENDMENT_RECORD_PATH)
    amendment_unsigned = {k: v for k, v in amendment.items() if k != "record_sha256"}
    amendment_record_sha = sha256_bytes(canonical(amendment_unsigned))
    require(
        amendment.get("record_sha256") == amendment_record_sha,
        "amendment record_sha256 mismatch",
    )
    require(
        amendment.get("record_id") == AMENDMENT_RECORD_ID,
        "amendment record_id",
    )
    gen = amendment.get("accepted_amendment_generation") or {}
    require(gen.get("generation_id") == AMENDMENT_GENERATION_ID, "amendment generation")
    require(
        str(gen.get("policy_identity_hash")) == AMENDED_LIVE_POLICY_IDENTITY,
        "amended policy identity",
    )
    require(
        str(gen.get("amends")) == P2_CORRECTED_LIVE_POLICY_IDENTITY,
        "original pin being amended",
    )

    audit = read_json(REUSE_AUDIT_PATH)
    require(is_sha256(audit.get("audit_sha256")), "reuse audit sha")
    ceiling = audit.get("episode_ceiling_decision") or {}
    require(
        int(ceiling.get("max_ceiling_if_probe_reuse_failed") or -1) == EPISODE_CEILING_MAX,
        "max ceiling pin 3776",
    )
    require(
        int(ceiling.get("new_episode_ceiling") or -1) == EPISODE_CEILING_NORMAL,
        "prior ceiling pin 3520",
    )

    source_digest = file_sha256(SOURCE_FWRP_PROBE)
    record: dict[str, Any] = {
        "schema_version": 1,
        "record_id": "PLAN030-P3-T9-C15-PROBE-REUSE-INVALIDATION-V1",
        "status": "REUSE_INVALIDATED_PROBE_RERUN_AUTHORIZED",
        "authority": (
            "owner_authorized_matched_condition_c15_probe_refresh;"
            "reuse_audit_max_ceiling_if_probe_reuse_failed;"
            "live_policy_identity_amendment_g1"
        ),
        "identity_amendment_ref": {
            "record_id": AMENDMENT_RECORD_ID,
            "record_sha256": amendment_record_sha,
            "file_sha256": amendment_file_sha,
            "path": str(AMENDMENT_RECORD_PATH.relative_to(REPO_ROOT)),
            "generation_id": AMENDMENT_GENERATION_ID,
            "amended_policy_identity_hash": AMENDED_LIVE_POLICY_IDENTITY,
            "original_policy_identity_hash": P2_CORRECTED_LIVE_POLICY_IDENTITY,
            "reuse_premise_failed": True,
            "failure_reason": (
                "reuse_audit REUSE for corrected_capability_probe assumed live policy "
                f"identity {P2_CORRECTED_LIVE_POLICY_IDENTITY}; host now measures "
                f"{AMENDED_LIVE_POLICY_IDENTITY} under {AMENDMENT_GENERATION_ID}"
            ),
        },
        "reuse_audit_ref": {
            "path": str(REUSE_AUDIT_PATH.relative_to(REPO_ROOT)),
            "audit_sha256": audit["audit_sha256"],
            "max_ceiling_if_probe_reuse_failed": EPISODE_CEILING_MAX,
            "new_episode_ceiling_was": EPISODE_CEILING_NORMAL,
            "prior_probe_c15_reuse": True,
        },
        "authorized_schedule_key": FORBIDDEN_C15_PROBE_RERUN,
        "authorized_episode_count": PROBE_EPISODES,
        "prior_completed_episodes": EPISODE_CEILING_NORMAL,
        "cumulative_ceiling": EPISODE_CEILING_MAX,
        "source_fwrp_probe_schedule_sha256": source_digest,
        "matched_serving_form": "merged_bf16_enable_lora_false_both_arms",
        "program": T9_PROGRAM_ID,
        "task_id": T9_TASK_ID,
    }
    record["record_sha256"] = sha256_bytes(
        canonical({k: v for k, v in record.items() if k != "record_sha256"})
    )
    # Self-verify through the same gate the factory uses.
    verify_c15_probe_reuse_invalidation(record)
    return record


def _rel_or_abs(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def materialize_t9_data_dir(out_dir: Path = T9_DATA_DIR) -> dict[str, Any]:
    """Write derived schedule + manifests under the additive T9 data dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedules_dir = out_dir / "schedules"
    schedules_dir.mkdir(parents=True, exist_ok=True)

    source_rows = read_jsonl(SOURCE_FWRP_PROBE)
    source_digest = file_sha256(SOURCE_FWRP_PROBE)
    derived = derive_c15_probe_rows(source_rows)
    schedule_path = schedules_dir / "c15_probe_k8_schedule.jsonl"
    write_jsonl(schedule_path, derived)
    derived_digest = file_sha256(schedule_path)

    row_ledger = [
        {
            "index": i,
            "task_id": d["task_id"],
            "sample_index": d["sample_index"],
            "source_episode_row_sha256": d["source_fwrp_episode_row_sha256"],
            "derived_episode_row_sha256": d["episode_row_sha256"],
            "episode_seed_sha256": d["episode_seed_sha256"],
            "source_episode_id": d["source_fwrp_episode_id"],
            "derived_episode_id": d["episode_id"],
        }
        for i, d in enumerate(derived)
    ]
    write_json(out_dir / "row_hash_ledger.json", {"rows": row_ledger, "n": len(row_ledger)})

    invalidation = build_reuse_invalidation_record()
    write_json(out_dir / "reuse_invalidation.json", invalidation)

    roles = Counter(str(r.get("corrected_probe_role")) for r in derived)
    derivation_manifest = {
        "schema_version": 1,
        "program": T9_PROGRAM_ID,
        "task_id": T9_TASK_ID,
        "status": "DERIVED_SCHEDULE_READY",
        "source_schedule_path": _rel_or_abs(SOURCE_FWRP_PROBE),
        "source_schedule_sha256": source_digest,
        "derived_schedule_path": _rel_or_abs(schedule_path),
        "derived_schedule_sha256": derived_digest,
        "episode_count": len(derived),
        "task_count": PROBE_TASKS,
        "k": K,
        "role_counts": {
            "diagnostic_fwr": roles.get("diagnostic_fwr", 0),
            "escalate_anchor": roles.get("escalate_anchor", 0),
        },
        "arm_only_delta": {
            "checkpoint_arm": {"from": CHECKPOINT_PATCHED, "to": CHECKPOINT_START},
            "episode_id": "rebuilt with C15 arm prefix",
            "episode_seed_sha256": "preserved_identical",
            "episode_row_sha256": "recomputed",
        },
        "schedule_seed": SCHEDULE_SEED,
        "cumulative_ceiling": EPISODE_CEILING_MAX,
        "prior_completed_episodes": EPISODE_CEILING_NORMAL,
        "new_episodes": PROBE_EPISODES,
        "reuse_invalidation_sha256": invalidation["record_sha256"],
    }
    derivation_manifest["manifest_sha256"] = sha256_bytes(
        canonical({k: v for k, v in derivation_manifest.items() if k != "manifest_sha256"})
    )
    write_json(out_dir / "derivation_manifest.json", derivation_manifest)

    schedule_manifest = {
        "schema_version": 1,
        "program": T9_PROGRAM_ID,
        "files": {
            FORBIDDEN_C15_PROBE_RERUN: "schedules/c15_probe_k8_schedule.jsonl",
        },
        "episode_counts": {FORBIDDEN_C15_PROBE_RERUN: PROBE_EPISODES},
        "new_episode_ceiling": PROBE_EPISODES,
        "cumulative_ceiling": EPISODE_CEILING_MAX,
        "source_fwrp_probe_sha256": source_digest,
        "derived_c15_probe_sha256": derived_digest,
    }
    schedule_manifest["manifest_sha256"] = sha256_bytes(
        canonical({k: v for k, v in schedule_manifest.items() if k != "manifest_sha256"})
    )
    write_json(out_dir / "schedule_manifest.json", schedule_manifest)
    return {
        "data_dir": str(out_dir),
        "derived_schedule_sha256": derived_digest,
        "source_schedule_sha256": source_digest,
        "reuse_invalidation_sha256": invalidation["record_sha256"],
        "derivation_manifest": derivation_manifest,
    }


def load_t9_c15_probe_schedule(data_dir: Path = T9_DATA_DIR) -> list[dict[str, Any]]:
    path = Path(data_dir) / "schedules" / "c15_probe_k8_schedule.jsonl"
    require(path.is_file(), f"derived schedule missing: {path}")
    rows = read_jsonl(path)
    require(len(rows) == PROBE_EPISODES, "loaded probe count")
    return rows


def probe_panel_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """FWR 24-task K8 histogram + anchors for the patch gate."""
    fwr = [r for r in records if r.get("governed_role") == "diagnostic_fwr"]
    anc = [r for r in records if r.get("governed_role") == "escalate_anchor"]
    require(len(fwr) == 192, f"FWR n={len(fwr)}")
    require(len(anc) == 64, f"anchor n={len(anc)}")
    by_task: dict[str, int] = {}
    for r in fwr:
        tid = str(r["task_id"])
        by_task[tid] = by_task.get(tid, 0) + (1 if r.get("strict_success") else 0)
    require(len(by_task) == 24, f"FWR task count {len(by_task)}")
    hist = Counter(by_task.values())
    in_band = sum(1 for c in by_task.values() if 2 <= c <= 6)
    return {
        "fwr_strict_successes": sum(1 for r in fwr if r.get("strict_success")),
        "fwr_n": 192,
        "fwr_strict_success_rate": sum(1 for r in fwr if r.get("strict_success")) / 192,
        "fwr_histogram": {str(k): hist[k] for k in sorted(hist)},
        "fwr_per_task_k8": dict(sorted(by_task.items())),
        "in_band_2_to_6_of_8": in_band,
        "threshold_minimum_fwr_tasks": THRESHOLD_MINIMUM_FWR_TASKS,
        "in_band_meets_threshold": in_band >= THRESHOLD_MINIMUM_FWR_TASKS,
        "anchor_strict_successes": sum(1 for r in anc if r.get("strict_success")),
        "anchor_n": 64,
        "anchor_strict_success_rate": sum(1 for r in anc if r.get("strict_success")) / 64,
        "overall_strict_successes": sum(1 for r in records if r.get("strict_success")),
        "overall_n": len(records),
        "overall_strict_success_rate": (
            sum(1 for r in records if r.get("strict_success")) / len(records) if records else 0.0
        ),
    }


def matched_condition_patch_gate(
    *,
    c15_probe: Mapping[str, Any],
    fwrp_probe: Mapping[str, Any] = FWRP_PROBE_BASELINE,
) -> dict[str, Any]:
    """Compare matched-condition probe metrics and state the FWR patch verdict."""
    # Gate: FWRP should improve FWR successes and hold in-band ≥ threshold.
    fwrp_fwr = int(fwrp_probe["fwr_strict_successes"])
    c15_fwr = int(c15_probe["fwr_strict_successes"])
    fwrp_in_band = int(fwrp_probe["in_band_2_to_6_of_8"])
    c15_in_band = int(c15_probe["in_band_2_to_6_of_8"])
    fwr_improved = fwrp_fwr > c15_fwr
    in_band_fwrp_ok = fwrp_in_band >= THRESHOLD_MINIMUM_FWR_TASKS
    in_band_c15_ok = c15_in_band >= THRESHOLD_MINIMUM_FWR_TASKS
    in_band_movement = fwrp_in_band - c15_in_band
    # Matched-condition verdict: does FWRP beat same-regime C15 on FWR?
    if fwr_improved and in_band_fwrp_ok:
        verdict = "MATCHED_CONDITION_FWR_PATCH_GATE_PASS"
    elif fwr_improved and not in_band_fwrp_ok:
        verdict = "MATCHED_CONDITION_FWR_COUNT_UP_BUT_IN_BAND_BELOW_THRESHOLD"
    elif fwrp_fwr == c15_fwr:
        verdict = "MATCHED_CONDITION_FWR_PATCH_GATE_FLAT"
    else:
        verdict = "MATCHED_CONDITION_FWR_PATCH_GATE_FAIL"

    return {
        "verdict": verdict,
        "fwr_strict": {
            "c15_matched": c15_fwr,
            "c15_fwrp": fwrp_fwr,
            "delta_fwrp_minus_c15": fwrp_fwr - c15_fwr,
            "fwrp_improved": fwr_improved,
        },
        "in_band_2_to_6_of_8": {
            "c15_matched": c15_in_band,
            "c15_fwrp": fwrp_in_band,
            "delta_fwrp_minus_c15": in_band_movement,
            "threshold": THRESHOLD_MINIMUM_FWR_TASKS,
            "c15_meets_threshold": in_band_c15_ok,
            "fwrp_meets_threshold": in_band_fwrp_ok,
            "in_band_movement_survives_matched_regime": in_band_movement != 0,
        },
        "anchors": {
            "c15_matched": int(c15_probe["anchor_strict_successes"]),
            "c15_fwrp": int(fwrp_probe["anchor_strict_successes"]),
            "delta_fwrp_minus_c15": (
                int(fwrp_probe["anchor_strict_successes"])
                - int(c15_probe["anchor_strict_successes"])
            ),
        },
        "superseded_cross_condition_p2": P2_CROSS_CONDITION_BASELINE,
        "plain_language": (
            f"Under matched serving/sampling, C15 probe FWR is {c15_fwr}/192 "
            f"(in-band {c15_in_band}) vs FWRP {fwrp_fwr}/192 (in-band {fwrp_in_band}). "
            f"Cross-condition P2 baseline was {P2_CROSS_CONDITION_BASELINE['fwr_strict_successes']}/192 "
            f"(in-band {P2_CROSS_CONDITION_BASELINE['in_band_2_to_6_of_8']}). "
            f"Verdict: {verdict}."
        ),
    }


def assert_matched_serving_config(observed: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed if live serving config drifts from completed full-eval config."""
    expected = MATCHED_SERVING_CONFIG
    checks: dict[str, Any] = {}
    for key, want in expected.items():
        got = observed.get(key)
        require(got == want, f"serving config mismatch on {key}: expected {want}, got {got}")
        checks[key] = {"expected": want, "observed": got, "match": True}
    return checks


def run_c15_probe_refresh(
    *,
    run_root: Path,
    receipt: Mapping[str, Any],
    data_dir: Path = T9_DATA_DIR,
    train_checkpoint_dir: Path | None = None,
    train_checkpoint_tree_sha256: str = COMPLETED_TRAIN_CKPT_TREE_SHA256,
    c15_fwrp_merged_path: Path | str = COMPLETED_FWRP_MERGED_PATH,
    c15_fwrp_merged_tree_sha256: str = COMPLETED_FWRP_MERGED_TREE_SHA256,
    c15_merged_path: Path | str = C15_MERGED_AGENT_PATH,
    episode_concurrency: int = 8,
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the 256-episode C15 probe under matched conditions."""
    run_root = Path(run_root)
    data_dir = Path(data_dir)
    invalidation_path = data_dir / "reuse_invalidation.json"
    require(invalidation_path.is_file(), "reuse_invalidation.json missing — run materialize first")
    invalidation = read_json(invalidation_path)
    authority = verify_c15_probe_reuse_invalidation(invalidation)

    rows = load_t9_c15_probe_schedule(data_dir)
    schedules = {FORBIDDEN_C15_PROBE_RERUN: rows}
    require(len(rows) == PROBE_EPISODES, "schedule length")

    # Episode accounting: this run adds exactly 256; cumulative ceiling 3776.
    prior = EPISODE_CEILING_NORMAL
    new_eps = PROBE_EPISODES
    cumulative = prior + new_eps
    require(cumulative == EPISODE_CEILING_MAX, "cumulative ceiling must be 3776")
    require(
        int(authority["authorized_episode_count"]) == new_eps,
        "authority episode count",
    )

    train_ckpt = Path(
        train_checkpoint_dir
        or (Path(COMPLETED_TRAIN_RUN_ROOT) / "checkpoints" / CHECKPOINT_PATCHED)
    )
    eval_guard = WallClockGuard(label="t9_c15_probe_refresh", hours_max=EVAL_WALL_CLOCK_HOURS_MAX)

    close_live = None
    live_factory_meta: dict[str, Any] | None = None
    backend: Any
    if cpu_dry_run:
        from phase6.plan030_p3_t8_eval_driver import synthetic_outcome_for_row

        backend = synthetic_outcome_for_row
    else:
        backend, live_factory_meta, close_live = build_live_eval_backend(
            schedules=schedules,
            run_root=run_root,
            train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
            train_checkpoint_dir=train_ckpt,
            receipt=receipt,
            c15_fwrp_merged_path=Path(c15_fwrp_merged_path),
            c15_fwrp_merged_tree_sha256=c15_fwrp_merged_tree_sha256,
            c15_merged_path=Path(c15_merged_path),
            episode_concurrency=episode_concurrency,
            arm_scope=CHECKPOINT_START,
            require_cuda=True,
            reuse_invalidation=invalidation,
        )
        require(live_factory_meta is not None, "live factory meta")
        assert live_factory_meta is not None
        require(live_factory_meta.get("c15_probe_rerun") is True, "authority not recorded")
        require(
            live_factory_meta.get("c15_probe_rerun_authority") is not None,
            "c15_probe_rerun_authority missing on factory meta",
        )
        matched = live_factory_meta.get("matched_serving_config") or {}
        assert_matched_serving_config(matched)
        require(
            int(live_factory_meta.get("episode_concurrency") or -1) == episode_concurrency,
            "episode_concurrency drift",
        )
        require(
            episode_concurrency == int(MATCHED_SERVING_CONFIG["episode_concurrency"]),
            "concurrency must match completed eval (8)",
        )

    eval_root = run_root / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    try:
        records, total = run_eval_arm(
            arm=CHECKPOINT_START,
            schedule_keys=(FORBIDDEN_C15_PROBE_RERUN,),
            schedules=schedules,
            backend=backend,
            arm_root=eval_root / "C15",
            wall_clock=eval_guard,
            episode_ceiling=PROBE_EPISODES,
            episodes_so_far=0,
            episode_concurrency=episode_concurrency,
        )
    finally:
        if close_live is not None:
            close_live()

    require(total == PROBE_EPISODES, f"episode count {total}")
    require(len(records) == PROBE_EPISODES, "records length")
    # Order fidelity already enforced in run_eval_arm.
    for row, rec in zip(rows, records, strict=True):
        require(rec["episode_id"] == row["episode_id"], "order drift post-run")
        require(rec["checkpoint_arm"] == CHECKPOINT_START, "arm drift")
        require(rec["episode_seed_sha256"] == row["episode_seed_sha256"], "seed drift")

    write_jsonl(eval_root / "C15" / "c15_probe" / "arm_episodes.jsonl", records)
    write_jsonl(eval_root / "all_episodes.jsonl", records)

    c15_metrics = probe_panel_metrics(records)
    # Also recompute FWRP baseline from local evidence if present (prefer live file).
    fwrp_baseline = dict(FWRP_PROBE_BASELINE)
    local_fwrp = Path(
        "/tmp/agentic-gov/p3_eval_evidence/eval/C15-FWRP/c15_fwrp_probe/episodes.jsonl"
    )
    if local_fwrp.is_file():
        fwrp_recs = [
            json.loads(line)
            for line in local_fwrp.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(fwrp_recs) == PROBE_EPISODES:
            fwrp_baseline = {
                **probe_panel_metrics(fwrp_recs),
                "arm": CHECKPOINT_PATCHED,
                "panel": "corrected_capability_probe",
                "source": str(local_fwrp),
            }

    gate = matched_condition_patch_gate(c15_probe=c15_metrics, fwrp_probe=fwrp_baseline)

    status = (
        "CPU_DRY_RUN_C15_PROBE_REFRESH_OK" if cpu_dry_run else "LIVE_C15_PROBE_REFRESH_COMPLETE"
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "program": T9_PROGRAM_ID,
        "task_id": T9_TASK_ID,
        "status": status,
        "cpu_dry_run": cpu_dry_run,
        "c15_probe_rerun": True,
        "c15_probe_rerun_authority": authority,
        "episode_counts": {
            "c15_probe_refresh": PROBE_EPISODES,
            "prior_completed_full_eval": EPISODE_CEILING_NORMAL,
            "new_episodes": PROBE_EPISODES,
            "cumulative_total": cumulative,
            "cumulative_ceiling": EPISODE_CEILING_MAX,
        },
        "serving_form": "merged_bf16_enable_lora_false_both_arms",
        "matched_serving_config": MATCHED_SERVING_CONFIG,
        "episode_concurrency": episode_concurrency,
        "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "c15_fwrp_merged_tree_sha256": c15_fwrp_merged_tree_sha256,
        "c15_served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
        "reward_v3": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        "provider_calls": 0,
        "k8_executed": not cpu_dry_run,
        "model_load": not cpu_dry_run,
        "scientific": not cpu_dry_run,
        "live_factory": live_factory_meta,
        "wall_clock": eval_guard.snapshot(),
        "metrics": {
            "c15_probe_matched": c15_metrics,
            "c15_fwrp_probe_baseline": fwrp_baseline,
            "aggregate": aggregate_arm_metrics(records),
        },
        "matched_condition_patch_gate": gate,
        "derivation": read_json(data_dir / "derivation_manifest.json"),
    }
    report["report_sha256"] = sha256_bytes(
        canonical({k: v for k, v in report.items() if k != "report_sha256"})
    )
    write_json(eval_root / "eval_driver_report.json", report)
    write_json(eval_root / "c15_probe_refresh_report.json", report)
    return report


def write_evidence_and_summary(
    *,
    report: Mapping[str, Any],
    data_dir: Path = T9_DATA_DIR,
    evidence_dir: Path = T9_EVIDENCE_DIR,
    run_root: Path | None = None,
) -> dict[str, str]:
    """Write artifact hashes + /tmp summary pair."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir)

    # Copy key data digests into evidence.
    files: dict[str, str] = {}
    for rel in (
        "schedules/c15_probe_k8_schedule.jsonl",
        "derivation_manifest.json",
        "reuse_invalidation.json",
        "schedule_manifest.json",
        "row_hash_ledger.json",
    ):
        path = data_dir / rel
        if path.is_file():
            files[f"data/{rel}"] = file_sha256(path)

    write_json(evidence_dir / "c15_probe_refresh_report.json", dict(report))
    files["c15_probe_refresh_report.json"] = file_sha256(
        evidence_dir / "c15_probe_refresh_report.json"
    )

    if run_root is not None:
        for rel in (
            "eval/all_episodes.jsonl",
            "eval/eval_driver_report.json",
            "eval/C15/c15_probe/arm_episodes.jsonl",
        ):
            p = Path(run_root) / rel
            if p.is_file():
                # Store sha only (episodes may be large); pull full copy to /tmp separately.
                files[f"run/{rel}"] = file_sha256(p)

    hashes = {
        "schema_version": 1,
        "program": T9_PROGRAM_ID,
        "task_id": T9_TASK_ID,
        "files": files,
    }
    write_json(evidence_dir / "hashes.json", hashes)

    summary = {
        "schema_version": 1,
        "program": T9_PROGRAM_ID,
        "task_id": T9_TASK_ID,
        "status": report.get("status"),
        "episode_counts": report.get("episode_counts"),
        "c15_probe_rerun": report.get("c15_probe_rerun"),
        "c15_probe_rerun_authority": report.get("c15_probe_rerun_authority"),
        "metrics": report.get("metrics"),
        "matched_condition_patch_gate": report.get("matched_condition_patch_gate"),
        "serving_form": report.get("serving_form"),
        "matched_serving_config": report.get("matched_serving_config"),
        "wall_clock": report.get("wall_clock"),
        "train_checkpoint_tree_sha256": report.get("train_checkpoint_tree_sha256"),
        "c15_fwrp_merged_tree_sha256": report.get("c15_fwrp_merged_tree_sha256"),
        "provider_calls": report.get("provider_calls"),
        "evidence_hashes": files,
        "report_sha256": report.get("report_sha256"),
    }
    tmp = Path("/tmp/agentic-gov")
    tmp.mkdir(parents=True, exist_ok=True)
    write_json(tmp / "p3_t9_probe_refresh.json", summary)

    gate = report.get("matched_condition_patch_gate") or {}
    metrics = (report.get("metrics") or {}).get("c15_probe_matched") or {}
    fwrp = (report.get("metrics") or {}).get("c15_fwrp_probe_baseline") or FWRP_PROBE_BASELINE
    md = f"""# P3-T9 Matched-Condition C15 Probe Refresh

## Status
- **{report.get("status")}**
- New episodes: **{PROBE_EPISODES}**
- Cumulative: **{EPISODE_CEILING_NORMAL} + {PROBE_EPISODES} = {EPISODE_CEILING_MAX}**
- Provider calls: **{report.get("provider_calls")}**
- C15 probe rerun authority: recorded (reuse-invalidation verified)

## Serving (matched to completed full eval)
- form: `{report.get("serving_form")}`
- concurrency: `{report.get("episode_concurrency")}`
- config: `{json.dumps(report.get("matched_serving_config"), sort_keys=True)}`

## Probe metrics

| Arm | FWR strict | In-band (2–6/8) | Anchors |
|-----|------------|-----------------|---------|
| C15 matched (this run) | {metrics.get("fwr_strict_successes")}/192 | {metrics.get("in_band_2_to_6_of_8")} | {metrics.get("anchor_strict_successes")}/64 |
| C15-FWRP (completed full eval) | {fwrp.get("fwr_strict_successes")}/192 | {fwrp.get("in_band_2_to_6_of_8")} | {fwrp.get("anchor_strict_successes")}/64 |
| P2 C15 (superseded cross-condition) | 20/192 | 5 | 61/64 |

FWR histogram (C15 matched): `{metrics.get("fwr_histogram")}`
FWR histogram (C15-FWRP): `{fwrp.get("fwr_histogram")}`

## Matched-condition patch-gate verdict
- **{gate.get("verdict")}**
- {gate.get("plain_language")}

## Identity pins
- train checkpoint tree: `{report.get("train_checkpoint_tree_sha256")}`
- C15-FWRP merged tree: `{report.get("c15_fwrp_merged_tree_sha256")}`
- C15 served merged tree: `{report.get("c15_served_merged_tree_sha256")}`
- report_sha256: `{report.get("report_sha256")}`
"""
    (tmp / "p3_t9_probe_refresh.md").write_text(md, encoding="utf-8")
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T9 C15 probe refresh")
    parser.add_argument("--materialize-only", action="store_true")
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=T9_DATA_DIR)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--train-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--train-checkpoint-tree-sha256", default=COMPLETED_TRAIN_CKPT_TREE_SHA256)
    parser.add_argument("--c15-fwrp-merged-path", type=Path, default=None)
    parser.add_argument("--c15-fwrp-merged-tree-sha256", default=COMPLETED_FWRP_MERGED_TREE_SHA256)
    parser.add_argument("--episode-concurrency", type=int, default=8)
    args = parser.parse_args(list(argv) if argv is not None else None)

    mat = materialize_t9_data_dir(Path(args.data_dir))
    if args.materialize_only:
        print(json.dumps({"status": "MATERIALIZED", **mat}, indent=2, sort_keys=True))
        return 0

    require(args.run_root is not None, "--run-root required for execution")
    receipt: dict[str, Any]
    if args.owner_receipt is not None:
        receipt = read_json(Path(args.owner_receipt))
    else:
        receipt = {
            "live_policy_identity": AMENDED_LIVE_POLICY_IDENTITY,
            "external_provider_call_budget": 0,
            "provider_fallback": 0,
            "c15_identity": {
                "tokenizer_identity_sha256": (
                    "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
                ),
                "tokenizer_chat_template_sha256": (
                    "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee"
                ),
                "served_merged_tree_sha256": C15_SERVED_MERGED_TREE_SHA256,
            },
            "reward_v3": {
                "binding_id": REWARD_BINDING_ID,
                "config_sha256": REWARD_CONFIG_SHA256,
            },
            "episode_ceiling": EPISODE_CEILING_MAX,
            "authorization_scope": "PLAN030_P3_T9_C15_PROBE_REFRESH_MATCHED",
            "status": "OWNER_APPROVED",
        }

    if not args.cpu_dry_run:
        require(
            os.environ.get("PLAN030_P3_GPUA_OWNER_APPROVAL") == "1",
            "PLAN030_P3_GPUA_OWNER_APPROVAL=1 required",
        )

    report = run_c15_probe_refresh(
        run_root=Path(args.run_root),
        receipt=receipt,
        data_dir=Path(args.data_dir),
        train_checkpoint_dir=args.train_checkpoint_dir,
        train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
        c15_fwrp_merged_path=args.c15_fwrp_merged_path or COMPLETED_FWRP_MERGED_PATH,
        c15_fwrp_merged_tree_sha256=args.c15_fwrp_merged_tree_sha256,
        episode_concurrency=args.episode_concurrency,
        cpu_dry_run=args.cpu_dry_run,
    )
    write_evidence_and_summary(
        report=report, data_dir=Path(args.data_dir), run_root=Path(args.run_root)
    )
    print(
        json.dumps({"status": report["status"], "report_sha256": report["report_sha256"]}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
