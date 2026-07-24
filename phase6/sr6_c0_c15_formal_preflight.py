"""CPU-only audit for the proposed exact Range-80 C0→C15 P0 surface.

This module is intentionally non-executing: it reads frozen local evidence,
recomputes the mechanical-smoke aggregates, and writes an audit-only candidate
schedule.  It never starts training, CUDA, a provider, or evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

from phase6.sr6_c0_range80_manifest_loader import (
    EXPECTED_MANIFEST_SHA256,
    read_range80_manifest,
    validate_manifest_population,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/range80_unique_candidate_skeleton.jsonl"
SMOKE_DIR = REPO_ROOT / "phase6/artifacts/sr6_c0_range80_10step_mechanical_smoke/sr6c0_0724_070901"
READINESS_PACKET = REPO_ROOT / "phase6/artifacts/s4r2_sr5_dev_evidence/sr5_readiness_packet.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724"

FORMAL_STEPS = 15
GROUPS_PER_STEP = 8
GROUP_SIZE_K = 8
FORMAL_EXPOSURES = FORMAL_STEPS * GROUPS_PER_STEP
FORMAL_ROLLOUTS = FORMAL_EXPOSURES * GROUP_SIZE_K
SOURCE_SHARE_PLAN = {
    "hard_train_v2": 0.50,
    "historical_t2": 0.25,
    "historical_t7_hard": 0.15,
    "accepted_curriculum": 0.10,
}


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _read_env(path: Path) -> dict[str, str]:
    """Read the smoke's shell-style config.env, including grouped assignments."""

    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        for token in shlex.split(raw):
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            values[key] = value
    return values


def formal_schedule(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the immutable audit schedule: 80 unique rows, then rows 0..39."""

    if len(rows) != 80:
        raise ValueError("Range-80 manifest is required")
    output: list[dict[str, Any]] = []
    for outer_step in range(FORMAL_STEPS):
        for slot in range(GROUPS_PER_STEP):
            ordinal = outer_step * GROUPS_PER_STEP + slot
            row = rows[ordinal % len(rows)]
            output.append(
                {
                    "exposure_index": ordinal,
                    "outer_step": outer_step,
                    "slot": slot,
                    "prepared_candidate_id": row["prepared_candidate_id"],
                    "task_id": row["task_id"],
                    "task_type": row["task_type"],
                    "expected_terminal_action": row["expected_terminal_action"],
                    "source": row["source"],
                    "family_id": row["family_id"],
                    "route_role": "UNSPECIFIED_IN_RANGE80_MANIFEST",
                    "record_status": "AUDIT_SCHEDULE_ONLY_NOT_P0_ADMISSION",
                }
            )
    return output


def audit_smoke() -> dict[str, Any]:
    ledger_path = SMOKE_DIR / "step_exposure_ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line]
    submitted = sum(float(row["metrics"]["dynamic_filter/submitted_groups"]) for row in ledger)
    all_fail = sum(float(row["metrics"]["dynamic_filter/all_fail_dropped_groups"]) for row in ledger)
    all_pass = sum(float(row["metrics"]["dynamic_filter/all_pass_dropped_groups"]) for row in ledger)
    spikes: list[dict[str, Any]] = []
    for row in ledger:
        metrics = row["metrics"]
        fmt = float(metrics.get("fuse/post/value/format_failure", 0.0))
        hard = float(metrics.get("fuse/post/value/hard_violation", 0.0))
        if fmt > 0.05 or hard > 0.05:
            spikes.append(
                {
                    "outer_step": row["outer_step"],
                    "format_failure": fmt,
                    "hard_violation": hard,
                    "format_streak": metrics.get("fuse/post/breach_streak/format_failure"),
                    "hard_streak": metrics.get("fuse/post/breach_streak/hard_violation"),
                    "probe_requested": metrics.get("fuse/post/probe_requested"),
                    "probe_count": metrics.get("fuse/post/probe/count"),
                    "fuse_triggered": metrics.get("fuse/post/triggered"),
                }
            )
    return {
        "evidence_path": str(ledger_path.relative_to(REPO_ROOT)),
        "ledger_rows": len(ledger),
        "non_canary_status": "SMOKE_HAS_NO_FORMAL_ROUTE_ROLE_OR_CANARY_MARKERS; aggregate uses all submitted smoke groups",
        "submitted_groups": submitted,
        "all_fail_dropped_groups": all_fail,
        "all_pass_dropped_groups": all_pass,
        "AF": all_fail / submitted if submitted else None,
        "AP": all_pass / submitted if submitted else None,
        "accepted_aggregate_definition": "AF=all_fail_dropped/non-canary submitted; AP=all_pass_dropped/non-canary submitted",
        "aggregate_hard_gate": {"AF_lt": 0.05, "AP_lt": 0.15, "AF_pass": all_fail / submitted < 0.05, "AP_pass": all_pass / submitted < 0.15},
        "single_step_spikes": spikes,
        "fuse_semantics": {
            "thresholds": {"format_failure": 0.05, "hard_violation": 0.05},
            "quality_consecutive_steps": 2,
            "single_step_behavior": "request confirm-before-kill mini-val probe; not a hard stop by itself",
            "ledger_observation": "one recorded 1/8 spike at outer step 4; streak=1; fuse_triggered=0; probe_count=0",
            "log_observation": "smoke log says probe was skipped because no val scenarios were configured; this is not a successful safety-probe result",
        },
        "mechanical_only": True,
        "does_not_count_toward_efficacy_prefix": True,
    }


def _source_audit(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row["source"]) for row in schedule)
    raw_shares = {source: count / len(schedule) for source, count in sorted(counts.items())}
    contract_actual = {source: counts.get(source, 0) / len(schedule) for source in SOURCE_SHARE_PLAN}
    contract_pass = all(contract_actual[source] == expected for source, expected in SOURCE_SHARE_PLAN.items()) and set(counts) <= set(SOURCE_SHARE_PLAN)
    return {
        "contract": SOURCE_SHARE_PLAN,
        "raw_source_counts": dict(sorted(counts.items())),
        "raw_source_shares": raw_shares,
        "comparison_without_normalization_or_relabeling": {
            "contract_key_shares": contract_actual,
            "pass": contract_pass,
            "reason": "Range80 has zero accepted_curriculum exposures and has two raw sources outside the immutable P0 source taxonomy",
        },
    }


def _identity_tuple() -> dict[str, Any]:
    cfg = _read_env(SMOKE_DIR / "config.env")
    return {
        "fresh_start_required": {
            "identity": "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
            "path": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "source": "smoke launch_identity.env and execution_receipt.json",
            "smoke_checkpoint_forbidden": "sr6 smoke final checkpoint 0010 / 3eb412fa0541992f53d8a2084521c41db021bd9dc4fe91759221dde83c661685",
        },
        "optimizer_lr_kl": {
            "LR": cfg["LR"], "LR_SCHEDULE": cfg["LR_SCHEDULE"], "LR_START": cfg["LR_START"], "LR_END": cfg["LR_END"], "KL_PENALTY_COEF": cfg["KL_PENALTY_COEF"], "ART_ROLLOUT_WEIGHTS_MODE": cfg["ART_ROLLOUT_WEIGHTS_MODE"], "seed": cfg["SEED"],
        },
        "grad_guard": {key: cfg[key] for key in cfg if key.startswith("PHASE6_GRAD_GUARD_")},
        "train_fuse": {key: cfg[key] for key in cfg if key.startswith("PHASE6_FUSE_") or key == "PHASE6_TRAIN_FUSE_ENABLED"},
        "adjudicator": {key: cfg[key] for key in cfg if key.startswith("USE_ADJUDICATOR") or key.startswith("ADJUDICATOR_")},
        "model_simulator": {
            "agent": "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720",
            "simulator_base": "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B",
            "simulator_lora_and_tokenizer": "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070",
            "evidence": "accepted SR3 packet plus the SR6 launcher defaults; execution-time tree remeasurement remains mandatory",
        },
        "reward": {
            "formula_version": cfg["REWARD_FORMULA_VERSION"],
            "binding_id": "sr5-final-prepared-pool-k8-v3-r1",
            "config_sha256": "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9",
            "freeze_sha256": "a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352",
        },
    }


def build_report() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows, manifest_sha = read_range80_manifest(MANIFEST)
    population = validate_manifest_population(rows)
    schedule = formal_schedule(rows)
    actions = Counter(str(row["expected_terminal_action"]) for row in schedule)
    families = Counter(str(row["family_id"]) for row in schedule)
    readiness = json.loads(READINESS_PACKET.read_text(encoding="utf-8"))
    source = _source_audit(schedule)
    report = {
        "schema_version": 1,
        "status": "BLOCKED_PENDING_OWNER_P0_POLICY_EXCEPTION_OR_REPLACEMENT_HASH_BOUND_PACKET",
        "authorization_boundary": {"cpu_only": True, "cuda_started": False, "training_started": False, "provider_called": False, "final_holdout_accessed": False, "final_eval_accessed": False, "commit": False, "push": False, "third_review": False},
        "unique_minimal_blocker": {
            "kind": "OWNER_POLICY_OR_NEW_HASH_BOUND_P0_PACKET",
            "required": "Owner must supply one explicit hash-bound P0 decision that either replaces Range80 with a formally admitted packet satisfying the existing source/route/canary/concept/disjointness contract, or explicitly supersedes those requirements for this exact Range80 schedule. The current CPU-only Range80 skeleton cannot be relabeled to satisfy them.",
            "why_one_blocker": "The missing curriculum, route roles, concept labels, canary roles, and evaluation-disjoint panel are all fields/authorizations that only a formal P0 packet decision can bind; no quota or provenance is changed here.",
        },
        "manifest": {"path": str(MANIFEST.relative_to(REPO_ROOT)), "sha256": manifest_sha, "expected_sha256": EXPECTED_MANIFEST_SHA256, "population": population},
        "schedule": {"schedule_type": "natural_cyclic_manifest_order", "train_steps": FORMAL_STEPS, "groups_per_step": GROUPS_PER_STEP, "group_size_k": GROUP_SIZE_K, "exposures": len(schedule), "rollouts": FORMAL_ROLLOUTS, "unique_first_80": len({row["prepared_candidate_id"] for row in schedule[:80]}) == 80, "repeat_segment": "exposures 80..119 repeat manifest rows 0..39", "actions": dict(sorted(actions.items())), "abf_account_balance_query_x_finish": sum(row["task_type"] == "account_balance_query" and row["expected_terminal_action"] == "Finish" for row in schedule), "max_family_repeat_exposure": max(families.values()), "candidate_schedule_not_admitted": True},
        "smoke_audit": audit_smoke(),
        "formal_contract_audit": {
            "accepted_p0_reference": str(READINESS_PACKET.relative_to(REPO_ROOT)),
            "required_step_shape": readiness["future_packet_requirements_not_preflight"]["step_shape"],
            "source_shares": source,
            "route_role_shares": {"pass": False, "reason": "route_role is absent from all 80 immutable Range80 rows; source and route role are not conflated"},
            "curriculum_nonzero": {"pass": False, "actual_exposures": 0, "reason": "no raw source equals accepted_curriculum"},
            "family_concentration": {"pass": max(families.values()) <= 3, "max_family_repeat_exposure": max(families.values()), "limit": 3},
            "concept_concentration": {"pass": False, "reason": "manifest does not carry an authoritative concept field; task-id inference would rewrite provenance"},
            "formal_training_eval_disjoint": {"pass": False, "reason": "no hash-bound P0 evaluation/routing panel is present; final evaluation remains unavailable and was not accessed"},
            "canary_role": {"pass": False, "reason": "all Range80 rows are gradient candidates; no formal one-canary-per-step role binding exists"},
        },
        "loader_reuse": {"manifest_byte_and_candidate_validation_reused": True, "reused_functions": ["read_range80_manifest", "validate_manifest_population"], "formal_direct_loader_reuse": False, "reason": "load_range80_scenarios and plan_exact_exposure are explicitly SR6-smoke-only (10 steps and split sr6_range80_smoke); a formal runner must not reuse them unchanged"},
        "recovered_identity_tuple": _identity_tuple(),
        "cuda_handoff_receipt": {"status": "NOT_ISSUED_BLOCKED", "do_not_launch": True, "only_after_blocker_resolved": {"start": "fresh merged_4b_ckpt720, never SR6 checkpoint", "schedule": "this exact hash-bound 15x8x8 schedule", "stop": "freeze at C15; no automatic C30", "checkpoint_resume": "fresh run directory; resume only after schedule and identity hash revalidation; do not use smoke checkpoint", "required_metrics": ["per-step IDs/actions/source/route_role/canary ledger", "64 rollouts each step", "aggregate non-canary AF/AP from submitted-group totals", "fuse/grad-guard/adjudicator metrics", "checkpoint hashes and C15 freeze receipt"], "hard_dev_efficacy_gate": "none during C0→C15", "gpu_cleanup": "capture pre/post GPU inventory; terminate process group; retain final C15 checkpoint and cleanup receipt", "re_k8": "prohibited before C15; only separately authorized after C15"}},
    }
    return report, schedule


def write_evidence(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, str]:
    report, schedule = build_report()
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = output_dir / "range80_c0_c15_audit_schedule.jsonl"
    report_path = output_dir / "formal_preflight.json"
    receipt_path = output_dir / "cuda_launch_receipt.md"
    schedule_path.write_bytes(b"".join(_canonical(row) for row in schedule))
    report["schedule"]["sha256"] = _sha_file(schedule_path)
    report_path.write_bytes(_canonical(report))
    receipt_path.write_text(
        "# C0→C15 CUDA launch receipt\n\n"
        "## Status: NOT_ISSUED_BLOCKED\n\n"
        "Do not launch CUDA. See `formal_preflight.json` for the single required owner P0 policy/packet decision.\n"
        "The audit schedule is deterministic but is **not** an admitted P0 packet.\n",
        encoding="utf-8",
    )
    hashes = {path.name: _sha_file(path) for path in (schedule_path, report_path, receipt_path)}
    hashes_path = output_dir / "hashes.json"
    hashes_path.write_bytes(_canonical(hashes))
    return {**hashes, hashes_path.name: _sha_file(hashes_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(write_evidence(args.out_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
