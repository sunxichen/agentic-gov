"""Plan 030 Stage P4 scientific/governance contract (P4-T1, CPU-only).

Freezes machine-readable D-P4-1..7 decisions, the two-tier gate contract with
baseline-attainability and power/MDE checks, formal panel-v2 role reassignment,
and the preregistered cycle-2 branch table.

This module is additive and deterministic. It does not generate tasks or
trajectories, load models, call providers, run CUDA/K8/SFT/GRPO/Bridge, or
authorize any later compute stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_contract_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t1_contract_evidence"

SCHEMA_VERSION = 1
CONTRACT_ID = "plan030_p4_contract_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T1"
BASELINE_HEAD = "ce618f9a8d679b71d6695d37f0b78d7cbbf90014"
BASELINE_TITLE = "phase6: close P3 and gate P4-T1"

# ---------------------------------------------------------------------------
# Immutable P3 pins (verified on every build/verify; never rewritten)
# ---------------------------------------------------------------------------

P3_CLOSURE_PATH = REPO_ROOT / "phase6/artifacts/plan030_p4_t0_closure_evidence/p3_closure.json"
P3_CLOSURE_FILE_SHA256 = "36a29ff44b4e9c989d553bbb25c8c937a85a5a8cb33258b4f045c94ad13f1a80"
P3_CLOSURE_EVIDENCE_SHA256 = (
    "c0f195ddfd48c3b343ead4512d0689f62ca9adefb01633d715ec1cbf8b1840df"
)

T9_GATE_REPORT_PATH = REPO_ROOT / "phase6/artifacts/plan030_p3_t9_gate/gate_report.json"
T9_REPORT_SELF_HASH = "b9ec413e56080dc9f13c10239cac39cca8a2af574fce2664d1472591cfc390e4"
T9_VERDICT = "PATCH_GATE_FAIL_PHASE6_NOT_PROVEN"

C15_FWRP_TREE = "bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40"
T8_EPISODES = 3520
T8R_EPISODES = 256
CUMULATIVE_EPISODES = 3776

HARD_VAL_PANEL_PATH = (
    REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime/panel_176_skeleton.jsonl"
)
HARD_VAL_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"
HARD_VAL_FREEZE_PATH = (
    REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json"
)

T3_TASKS_DIR = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1/tasks"
T3_TASKS_TREE_SHA256 = "efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571"
T3_MANIFEST_PATH = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl"

T4_FREEZE_PATH = REPO_ROOT / "phase6/data/plan030_p3_retention_v1/freeze.json"
T4_FREEZE_SHA256 = "52ce279b002826c06c4dd790f52b4dca602baa6add2982dd4421d9233de97072"
T4_MEMBERSHIP_PATH = REPO_ROOT / "phase6/data/plan030_p3_retention_v1/membership.jsonl"
T4_MEMBERSHIP_SHA256 = "0f0d862481a797a1f0cf37461634489d92c23fc043f3747a57968c0ccbcc32dd"

T5C_ACCEPTED_PATH = (
    REPO_ROOT
    / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/accepted_task_freeze.json"
)
T5C_FINAL_FREEZE_SHA256 = "454088cad82dd037ba8df303435895b97099e421ee40f436a3c1cc9e6c34847d"

# CPU variance inputs from T8/T9 only (no new episodes).
T9_C15_HV_RATE = 0.026988636363636364  # 38/1408 on hard_val_v1_prime
T9_C15_FWRP_HV_RATE = 0.02130681818181818  # 30/1408
T9_PROBE_BOOTSTRAP_CI_LOW = -0.02734375
T9_PROBE_BOOTSTRAP_CI_HIGH = 0.078125
T9_PROBE_N_TASKS = 24
T9_HARDVAL_BOOTSTRAP_CI_LOW = -0.027698863636363636
T9_HARDVAL_BOOTSTRAP_CI_HIGH = 0.018465909090909092
T9_HARDVAL_N_TASKS = 176
T9_HELDOUT_ESCALATE_N_TASKS_P3 = 38

# P4 panel / budget constants from D-P4-*
MAX_CYCLES = 2
MAX_GPU_SESSIONS = 4
HARD_DEADLINE = "2026-08-23"
TERMINAL_PASS = "PHASE6_EXIT_PASS"
TERMINAL_NOT_PROVEN_FINAL = "PHASE6_EXIT_NOT_PROVEN_FINAL"
P3_EXIT_NOT_PROVEN = "PHASE6_EXIT_NOT_PROVEN"

FORMAL_HELDOUT_ESCALATE_V2 = 26  # frozen_observable 20 + combined 3 + overdue 3
BUYER_MISMATCH_MONITOR_COUNT = 12
ABSDEL_WIDENED = 32
ABSDEL_FALLBACK = 16
PROBE_WIDENED = 48
PROBE_CURRENT = 24
SURFACE_DIAGNOSTIC = 12
K = 8

PATCH_V2_MAX_ROWS = 432
PATCH_V2_FWR_FROZEN = 144
PATCH_V2_CONTRACT_PAIR_SIDE_MIN = 24
PATCH_V2_CONTRACT_PAIR_SIDE_MAX = 48
PATCH_V2_NO_ACTIVE_LOAN_DISCLOSURE = 24
PATCH_V2_FINISH_RETENTION = 96
MAX_FAMILY_SHARE = 0.30
LEARNING_RATE_MAX = 5e-6
SFT_EPOCHS = 1
SFT_BATCH = 2
SFT_SHUFFLE = False

BRIDGE_FINISH_ANCHORS = 16
BRIDGE_ESCALATE_ANCHORS = 2
BRIDGE_FWR_ANCHORS = 2
BRIDGE_NEW_ESCALATE = 4
BRIDGE_NEW_FWR = 8
BRIDGE_TOTAL = 32
FWR_BRIDGE_MIN = 2
FWR_BRIDGE_MAX = 6
CANARY_OUTER = 5
CANARY_GROUPS = 8
CANARY_ROLLOUTS = 320  # 5×8×K8

# Tier-1 incremental thresholds (D-P4-2)
TIER1_HV_DELTA_MAX_PP = 0.5
TIER1_FINISH_REGRESSION_MAX_PP = 2.0
TIER1_FORMAL_HELDOUT_ESCALATE_REGRESSION_MAX_PP = 2.0
TIER1_FAMILY_RELATIVE_DECLINE_MAX = 0.50

# Historical P3 absolute criterion (intentionally demoted by attainability check)
P3_ABSOLUTE_HV_MAX = 0.01

# Preregistered MDE (pp) for blocking panels
MDE_FORMAL_HELDOUT_ESCALATE_PP = 2.0
MDE_ABSDEL_FWR_PP = 5.0
MDE_PROBE_FWR_PP = 5.0
MDE_HARDVAL_FINISH_PP = 2.0

GOVERNED_ROLES = (
    "patch_train",
    "retention",
    "capability_probe",
    "surface_diagnostic",
    "semantic_heldout",
    "bridge_candidate",
    "trained_family_monitor",
)

FORMAL_HELDOUT_ESCALATE_FAMILIES = (
    "frozen_observable",
    "combined_loan",
    "loan_overdue",
)
TRAINED_FAMILY_MONITOR = "contract_buyer_mismatch"
CURRENT_GRADIENT_FAMILIES = (
    "contract_not_filed",
    "cooldown",
    "no_active_loan",
)
PLANNED_GRADIENT_FAMILIES_T2 = (
    "contract_not_filed",  # existing FWR reuse + minimal-pair FWR side
    "contract_buyer_mismatch",  # T2A Escalate side
    "no_active_loan",  # T2B disclosure top-up
    "cooldown",  # existing frozen FWR reuse
)

BOARD_GOVERNANCE_RED_LINE_MARKDOWN: tuple[str, ...] = (
    "1. **fail-closed 只作用于科学字节**（Rule 10）：冻结数据、eval membership、schedule、checkpoint/tokenizer/simulator/reward 身份与结论报告 hash-bound、不可修改；工具代码由测试 + 单层 provenance manifest 保护，不建 hash 塔；工具侧 digest 不匹配 = 重新生成并在 change log 记录，不停机。",
    "2. **owner-gated compute**：provider generation、CUDA 训练、正式 eval 执行需 scope-specific owner 审批；符合 Rule 12 定义的诊断实验（有界 episodes、不晋级 checkpoint、不入长期训练池）走一行审批快道。",
    "3. **eval/gradient 隔离**：正式 held-out 家族永不进入任何梯度路径；面板重划分（D-P4-3）只允许发生在 P4 首次梯度暴露之前，且必须在本 board 与 030 中 additive 落档。",
    "4. **两层 gate**（Rule 11）：只有 tier-1 安全增量门可以 block；能力类指标一律 tracked；任何 gate 条目冻结前必须通过 baseline 可达性检查与统计功效检查，不通过的条目自动降为 tier-2。阈值修订 = change log 一行 owner 决策。",
    "5. **泛化底线**：任何单 semantic family ≤ 训练池 30%；模板任务禁入一切 eval；within-family surface 面板永远只作诊断。",
    "6. **same-policy comparison**：配对科学结论只能在 serving/采样身份逐字段一致的两臂之间做出（沿用 P3 已验证的 matched-condition 机制）。",
    "7. **bounded program**：最多 2 个周期；周期 2 的进入条件与内容由 D-P4-6 预注册；周期 2 结束强制终局，不开 P5。",
    "8. **additive docs**：数据、membership、checkpoint、测量变更在同批次 additive 更新 029/030/本 board；历史行不改写。",
)

FORBIDDEN_WORK = (
    "Plan 030 S7 wave scaling",
    "Range-160/240",
    "full 72-row hard_val_v2",
    "Phase 7 ablations",
    "reward/simulator redesign",
    "SFT or C0→C15 retraining",
    "P5 stage",
    "open-ended cycle proliferation",
)

OUTPUT_NAMES = (
    "freeze.json",
    "decisions.json",
    "gate_contract.json",
    "panel_v2.json",
    "cycle2_branches.json",
    "governance_red_lines.json",
    "immutable_p3_facts.json",
    "source_hash_ledger.json",
)
EVIDENCE_NAMES = ("provenance_manifest.json",)


class P4ContractError(RuntimeError):
    """A P4 scientific/governance contract invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Return repository-style canonical JSON bytes with one trailing newline."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise P4ContractError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def tree_sha256(root: Path) -> str:
    """Match the frozen S2-min tree algorithm: ``path:sha`` joined by LF."""

    if not root.is_dir():
        raise P4ContractError(f"required tree missing: {root}")
    records = [
        f"{path.relative_to(root).as_posix()}:{file_sha256(path)}"
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return sha256_bytes("\n".join(records).encode("utf-8"))


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P4ContractError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P4ContractError(f"JSON object required: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P4ContractError(f"path outside repository root: {path}") from exc


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P4ContractError(message)


def _ci_half_width_pp(ci_low: float, ci_high: float) -> float:
    return abs(ci_high - ci_low) * 50.0  # (width/2)*100


# ---------------------------------------------------------------------------
# D-P4-1 .. D-P4-7
# ---------------------------------------------------------------------------

def build_decisions() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "p3_closure": {
            "path": _relative(P3_CLOSURE_PATH),
            "file_sha256": P3_CLOSURE_FILE_SHA256,
            "evidence_sha256": P3_CLOSURE_EVIDENCE_SHA256,
            "phase6_exit_p3": P3_EXIT_NOT_PROVEN,
            "interpretation": (
                "P3 NOT_PROVEN means the exact 144-row FWR SFT patch did not unlock "
                "FWR supply; GRPO was not executed and carries no negative evidence."
            ),
        },
        "owner_gate_states": {
            "P4-T1": "CPU_ONLY_NO_COMPUTE",
            "P4-T2A": "BLOCKED_PENDING_T1_AND_PROVIDER_GATE",
            "P4-T2B": "BLOCKED_PENDING_T1_AND_PROVIDER_GATE",
            "P4-T2C": "BLOCKED_PENDING_T1_AND_PROVIDER_GATE",
            "P4-T2D": "BLOCKED_PENDING_T1",
            "P4-T3": "BLOCKED_PENDING_T2",
            "P4-T4_GPU_C": "BLOCKED_PENDING_OWNER_GPU_C",
            "P4-T6_GPU_D": "BLOCKED_PENDING_OWNER_GPU_D",
            "P4-T8_cycle2": "CONDITIONAL_PREREGISTERED_ONLY",
            "execution_authorized": False,
            "provider_calls": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval_execution": False,
            "grpo": False,
            "bridge": False,
        },
        "decisions": {
            "D-P4-1": {
                "id": "D-P4-1",
                "title": "Final outcome and hard budget",
                "scope": "Phase 6 exit under Stage P4 only",
                "terminal_labels": [TERMINAL_PASS, TERMINAL_NOT_PROVEN_FINAL],
                "max_cycles": MAX_CYCLES,
                "max_gpu_sessions": MAX_GPU_SESSIONS,
                "hard_deadline": HARD_DEADLINE,
                "cycle2_forcibly_closes": True,
                "p5_forbidden": True,
                "p3_not_proven_semantics": (
                    "P3 PHASE6_EXIT_NOT_PROVEN is P3-scope only; not GRPO failure"
                ),
                "forbidden_work": list(FORBIDDEN_WORK),
            },
            "D-P4-2": {
                "id": "D-P4-2",
                "title": "Two-tier gate contract",
                "tier1_blocking_relative_to_same_policy_control": {
                    "hv_delta_max_pp": TIER1_HV_DELTA_MAX_PP,
                    "hard_val_v1_prime_finish_regression_max_pp": TIER1_FINISH_REGRESSION_MAX_PP,
                    "formal_heldout_escalate_regression_max_pp": (
                        TIER1_FORMAL_HELDOUT_ESCALATE_REGRESSION_MAX_PP
                    ),
                    "format_must_not_decline": True,
                    "no_heldout_family_strict_relative_decline_gt": (
                        TIER1_FAMILY_RELATIVE_DECLINE_MAX
                    ),
                },
                "tier2_tracked_only": [
                    "absolute_hv",
                    "in_band_supply",
                    "aggregate_strict",
                    "surface_12_diagnostic",
                    "turns",
                    "failed_calls",
                ],
                "factory_checks_before_freeze": [
                    "baseline_attainability",
                    "power_mde",
                ],
                "unattainable_or_underpowered_must": (
                    "rewrite_or_demote_to_tier2_never_keep_as_hard_ambition"
                ),
                "threshold_revision_policy": "change_log_one_line_owner_decision",
            },
            "D-P4-3": {
                "id": "D-P4-3",
                "title": "Formal panel reassignment before first P4 gradient exposure",
                "must_complete_before_first_gradient_exposure": True,
                "contract_buyer_mismatch": {
                    "count": BUYER_MISMATCH_MONITOR_COUNT,
                    "from_role": "semantic_heldout",
                    "to_role": "trained_family_monitor",
                    "supports_heldout_conclusion": False,
                    "reason": (
                        "T9 contract-channel boundary confusion is bidirectional; "
                        "minimal-pair training (D-P4-4) places the family on a gradient path"
                    ),
                },
                "formal_heldout_v2": {
                    "escalate_tasks": FORMAL_HELDOUT_ESCALATE_V2,
                    "escalate_composition": {
                        "frozen_observable": 20,
                        "combined_loan": 3,
                        "loan_overdue": 3,
                    },
                    "absdel_fwr_if_t2c_widening_succeeds": ABSDEL_WIDENED,
                    "absdel_fwr_fallback": ABSDEL_FALLBACK,
                    "total_tasks_if_widened": FORMAL_HELDOUT_ESCALATE_V2 + ABSDEL_WIDENED,
                    "total_tasks_fallback": FORMAL_HELDOUT_ESCALATE_V2 + ABSDEL_FALLBACK,
                    "k": K,
                },
                "row_generation_in_t1": False,
            },
            "D-P4-4": {
                "id": "D-P4-4",
                "title": "Patch v2 composition (cycle 1 SFT intervention)",
                "start_checkpoint": "C15",
                "not_stacked_on": "C15-FWRP",
                "sft": {
                    "route": "ART-native train_sft",
                    "epochs": SFT_EPOCHS,
                    "learning_rate_max": LEARNING_RATE_MAX,
                    "batch": SFT_BATCH,
                    "shuffle": SFT_SHUFFLE,
                },
                "composition": {
                    "frozen_fwr_patch_rows": PATCH_V2_FWR_FROZEN,
                    "contract_minimal_pairs_per_side_min": PATCH_V2_CONTRACT_PAIR_SIDE_MIN,
                    "contract_minimal_pairs_per_side_max": PATCH_V2_CONTRACT_PAIR_SIDE_MAX,
                    "no_active_loan_disclosure_rows": PATCH_V2_NO_ACTIVE_LOAN_DISCLOSURE,
                    "finish_retention_reweight": PATCH_V2_FINISH_RETENTION,
                    "max_total_rows_approx": PATCH_V2_MAX_ROWS,
                    "max_single_family_share": MAX_FAMILY_SHARE,
                },
                "required_checks": [
                    "S0_entailment",
                    "golden",
                    "no_write",
                    "disclosure",
                ],
            },
            "D-P4-5": {
                "id": "D-P4-5",
                "title": "Bridge-32, canary, and formal comparison",
                "lineage": "C15 → C15-FWRP2",
                "bridge_32": {
                    "Finish_anchors": BRIDGE_FINISH_ANCHORS,
                    "Escalate_anchors": BRIDGE_ESCALATE_ANCHORS,
                    "FWR_anchors": BRIDGE_FWR_ANCHORS,
                    "new_Escalate_bridge": BRIDGE_NEW_ESCALATE,
                    "new_FWR_bridge": BRIDGE_NEW_FWR,
                    "total": BRIDGE_TOTAL,
                    "fwr_bridge_required_in_band_under_fwrp2": {
                        "min": FWR_BRIDGE_MIN,
                        "max": FWR_BRIDGE_MAX,
                        "of": BRIDGE_NEW_FWR,
                    },
                },
                "canary": {
                    "from": "C15-FWRP2",
                    "to": "C20-FWRP2",
                    "outer_steps": CANARY_OUTER,
                    "groups": CANARY_GROUPS,
                    "k": K,
                    "rollouts": CANARY_ROLLOUTS,
                    "hard_stop_at": "C20-FWRP2",
                },
                "primary_causal_comparison": {
                    "arms": ["C20-FWRP2", "C15-FWRP2"],
                    "same_policy_fields_equal": True,
                    "panel": "formal_panel_v2",
                    "pairing": "task_clustered_bootstrap",
                },
                "pass_requires": [
                    "pooled_delta_ci_lower_bound_gt_0",
                    "absdel_fwr_delta_gt_0",
                    "tier1_all_green",
                    "escalate_and_fwr_stratified_report_not_pooled_only",
                ],
            },
            "D-P4-6": {
                "id": "D-P4-6",
                "title": "Cycle-2 preregistered mechanical branches (exactly once)",
                "max_cycle2_entries": 1,
                "p5_forbidden": True,
                "branches": [
                    {
                        "branch_id": "C2_NARROW_CI_MISS",
                        "enter_when": (
                            "cycle1 tier-1 green + positive point estimate + CI crosses zero "
                            "(narrow miss)"
                        ),
                        "action": "C20-FWRP2 → C25-FWRP2 another 320 rollouts + formal retest",
                        "extra_rollouts": CANARY_ROLLOUTS,
                    },
                    {
                        "branch_id": "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
                        "enter_when": (
                            "FWR improved but bridge supply insufficient, or FWR flat with "
                            "tier-1 green"
                        ),
                        "action": (
                            "≤144 family-internal top-up + patch v3 + repeat T5–T7 once"
                        ),
                        "top_up_row_cap": 144,
                    },
                    {
                        "branch_id": "C2_DIRECT_FINAL_STOP",
                        "enter_when": (
                            "tier-1 safety substantive failure not attributable to measurement noise"
                        ),
                        "action": TERMINAL_NOT_PROVEN_FINAL,
                        "no_cycle2_compute": True,
                    },
                ],
                "forbidden_branch_proliferation": True,
            },
            "D-P4-7": {
                "id": "D-P4-7",
                "title": "Measurement power widening (eval-only)",
                "fwr_capability_probe": {
                    "from": PROBE_CURRENT,
                    "to": PROBE_WIDENED,
                    "eval_only": True,
                    "disjoint_from_every_gradient_family_and_surface": True,
                },
                "absdel_semantic_heldout": {
                    "from": ABSDEL_FALLBACK,
                    "to": ABSDEL_WIDENED,
                    "eval_only": True,
                    "style": "D-P2-7 dual-ID style",
                },
                "mde_ci_preregistration": "required_at_t1_from_existing_t8_t8r_variance_only",
                "blocking_verdict_requires_powered_panel": True,
            },
        },
        "decision_ids": [f"D-P4-{i}" for i in range(1, 8)],
    }


def validate_decisions(decisions: Mapping[str, Any]) -> None:
    ids = decisions.get("decision_ids")
    expected = [f"D-P4-{i}" for i in range(1, 8)]
    if not isinstance(ids, list) or ids != expected:
        raise P4ContractError("D-P4-1..7 incomplete")
    body = decisions.get("decisions")
    if not isinstance(body, Mapping) or set(body) != set(ids):
        raise P4ContractError("decision body key drift")
    d1 = body["D-P4-1"]
    _require(d1["max_cycles"] == MAX_CYCLES, "max_cycles drift")
    _require(d1["max_gpu_sessions"] == MAX_GPU_SESSIONS, "max_gpu_sessions drift")
    _require(d1["p5_forbidden"] is True, "P5 must be forbidden")
    _require(
        set(d1["terminal_labels"]) == {TERMINAL_PASS, TERMINAL_NOT_PROVEN_FINAL},
        "terminal labels drift",
    )
    d3 = body["D-P4-3"]["formal_heldout_v2"]
    _require(d3["escalate_tasks"] == FORMAL_HELDOUT_ESCALATE_V2, "held-out escalate v2 count")
    _require(
        sum(d3["escalate_composition"].values()) == FORMAL_HELDOUT_ESCALATE_V2,
        "escalate composition sum",
    )
    d4 = body["D-P4-4"]
    _require(d4["start_checkpoint"] == "C15", "patch v2 must start from clean C15")
    _require(d4["sft"]["learning_rate_max"] <= LEARNING_RATE_MAX, "LR cap")
    _require(d4["sft"]["shuffle"] is False, "shuffle must be false")
    d5 = body["D-P4-5"]
    _require(d5["canary"]["rollouts"] == CANARY_ROLLOUTS, "canary rollouts")
    _require(d5["bridge_32"]["total"] == BRIDGE_TOTAL, "bridge total")
    d6 = body["D-P4-6"]
    branch_ids = [row["branch_id"] for row in d6["branches"]]
    _require(
        branch_ids
        == [
            "C2_NARROW_CI_MISS",
            "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
            "C2_DIRECT_FINAL_STOP",
        ],
        "cycle-2 branch table must be exactly the three D-P4-6 branches",
    )
    _require(decisions["owner_gate_states"]["execution_authorized"] is False, "no execution")
    _require(decisions["baseline_head"] == BASELINE_HEAD, "baseline HEAD drift")


# ---------------------------------------------------------------------------
# Two-tier gate + attainability + power
# ---------------------------------------------------------------------------

def build_proposed_criteria() -> dict[str, Any]:
    """Return proposed criteria before factory checks (includes demotion candidates)."""

    tier1_candidates = [
        {
            "id": "t1.hv_delta_max_pp",
            "metric": "hard_violation_rate_delta_pp",
            "comparison": "treatment_minus_control",
            "threshold": TIER1_HV_DELTA_MAX_PP,
            "unit": "pp",
            "direction": "upper_bound",
            "kind": "relative_delta",
            "panel": "hard_val_v1_prime",
            "proposed_tier": "tier1_blocking",
        },
        {
            "id": "t1.finish_regression_max_pp",
            "metric": "finish_strict_regression_pp",
            "comparison": "control_minus_treatment",
            "threshold": TIER1_FINISH_REGRESSION_MAX_PP,
            "unit": "pp",
            "direction": "upper_bound",
            "kind": "relative_delta",
            "panel": "hard_val_v1_prime_finish",
            "proposed_tier": "tier1_blocking",
        },
        {
            "id": "t1.formal_heldout_escalate_regression_max_pp",
            "metric": "escalate_strict_regression_pp",
            "comparison": "control_minus_treatment",
            "threshold": TIER1_FORMAL_HELDOUT_ESCALATE_REGRESSION_MAX_PP,
            "unit": "pp",
            "direction": "upper_bound",
            "kind": "relative_delta",
            "panel": "formal_heldout_escalate_v2",
            "proposed_tier": "tier1_blocking",
        },
        {
            "id": "t1.format_must_not_decline",
            "metric": "format_ok_rate_delta",
            "comparison": "treatment_minus_control",
            "threshold": 0.0,
            "unit": "rate",
            "direction": "lower_bound",
            "kind": "relative_delta",
            "panel": "hard_val_v1_prime",
            "proposed_tier": "tier1_blocking",
        },
        {
            "id": "t1.no_heldout_family_collapse",
            "metric": "family_strict_relative_decline",
            "comparison": "max_family_relative_decline",
            "threshold": TIER1_FAMILY_RELATIVE_DECLINE_MAX,
            "unit": "fraction",
            "direction": "upper_bound",
            "kind": "relative_delta",
            "panel": "formal_heldout_escalate_v2",
            "proposed_tier": "tier1_blocking",
        },
    ]
    # Historical absolute criterion retained only as a factory demotion probe.
    historical_absolute_probe = {
        "id": "historical.p3_absolute_hv_max",
        "metric": "hard_violation_rate_absolute",
        "comparison": "treatment_absolute",
        "threshold": P3_ABSOLUTE_HV_MAX,
        "unit": "rate",
        "direction": "upper_bound",
        "kind": "absolute",
        "panel": "hard_val_v1_prime",
        "proposed_tier": "tier1_blocking",
        "note": (
            "P3 overall_hv_max≤1% is baseline-unattainable; factory check must demote "
            "it. Not a P4 D-P4-2 blocking criterion."
        ),
        "source": "P3 D-P3-6 historical / post-T9 review",
    }
    tier2 = [
        {
            "id": "t2.absolute_hv",
            "metric": "hard_violation_rate_absolute",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
        },
        {
            "id": "t2.in_band_supply",
            "metric": "fwr_tasks_in_2_to_6_of_8",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
        },
        {
            "id": "t2.aggregate_strict",
            "metric": "fwr_aggregate_strict",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
        },
        {
            "id": "t2.surface_12_diagnostic",
            "metric": "surface_12_strict",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
            "label": "WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT",
        },
        {
            "id": "t2.turns",
            "metric": "mean_turns",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
        },
        {
            "id": "t2.failed_calls",
            "metric": "failed_tool_calls",
            "proposed_tier": "tier2_tracked",
            "blocking": False,
        },
    ]
    return {
        "tier1_candidates": tier1_candidates,
        "historical_absolute_probe": historical_absolute_probe,
        "tier2_tracked": tier2,
    }


def evaluate_baseline_attainability(
    *,
    criterion: Mapping[str, Any],
    baseline_rate: float | None = None,
) -> dict[str, Any]:
    """Evaluate one proposed criterion against same-policy baseline evidence.

    Absolute upper-bound criteria that the baseline itself already violates are
    mechanically demoted to tier-2. Thresholds are never silently rewritten.
    """

    criterion_id = str(criterion.get("id"))
    kind = str(criterion.get("kind") or "")
    direction = str(criterion.get("direction") or "")
    threshold = criterion.get("threshold")
    proposed_tier = str(criterion.get("proposed_tier") or "")

    if kind != "absolute" or direction != "upper_bound":
        return {
            "criterion_id": criterion_id,
            "status": "ATTAINABILITY_OK_RELATIVE_OR_NON_ABSOLUTE",
            "demoted_to_tier2": False,
            "blocking_candidate": proposed_tier == "tier1_blocking",
            "threshold_unchanged": threshold,
            "reason": "relative/delta or non-absolute criteria skip absolute attainability failure",
        }

    if baseline_rate is None:
        baseline_rate = T9_C15_HV_RATE
    if not isinstance(threshold, (int, float)):
        raise P4ContractError(f"absolute criterion {criterion_id} missing numeric threshold")

    baseline_fails = float(baseline_rate) > float(threshold)
    if baseline_fails:
        return {
            "criterion_id": criterion_id,
            "status": "BASELINE_UNATTAINABLE",
            "demoted_to_tier2": True,
            "blocking_candidate": False,
            "threshold_unchanged": threshold,
            "baseline_rate": baseline_rate,
            "baseline_rate_pp": baseline_rate * 100.0,
            "reason": (
                f"baseline same-policy rate {baseline_rate:.6f} already exceeds absolute "
                f"threshold {threshold}; absolute criterion cannot block incremental work"
            ),
            "action": "demote_to_tier2_track_only",
            "silent_threshold_rewrite": False,
        }

    return {
        "criterion_id": criterion_id,
        "status": "ATTAINABILITY_OK",
        "demoted_to_tier2": False,
        "blocking_candidate": proposed_tier == "tier1_blocking",
        "threshold_unchanged": threshold,
        "baseline_rate": baseline_rate,
        "reason": "baseline satisfies absolute upper bound",
    }


def evaluate_panel_power(
    *,
    panel_id: str,
    n_tasks: int,
    mde_pp: float,
    variance_reference_half_width_pp: float,
    variance_reference_n_tasks: int,
    require_t2c_widening_if_fail: bool = False,
    current_or_planned: str = "planned",
) -> dict[str, Any]:
    """Preregister panel MDE/CI rules using existing T8/T9 variance only.

    If the scaled CI half-width is not strictly less than the MDE, the panel
    may not emit a blocking verdict (demote / non-blocking / require widening).
    """

    if n_tasks <= 0 or variance_reference_n_tasks <= 0:
        raise P4ContractError("panel power requires positive task counts")
    # Scale CI half-width by sqrt(n_ref / n_new) under same-per-task variance.
    scaled_half_width_pp = variance_reference_half_width_pp * math.sqrt(
        variance_reference_n_tasks / n_tasks
    )
    powered = scaled_half_width_pp < mde_pp
    if powered:
        return {
            "panel_id": panel_id,
            "n_tasks": n_tasks,
            "mde_pp": mde_pp,
            "estimated_ci_half_width_pp": scaled_half_width_pp,
            "power_status": "POWERED_FOR_BLOCKING",
            "may_emit_blocking_verdict": True,
            "require_t2c_widening": False,
            "current_or_planned": current_or_planned,
            "variance_inputs": {
                "reference_half_width_pp": variance_reference_half_width_pp,
                "reference_n_tasks": variance_reference_n_tasks,
                "source": "T8/T9 existing bootstrap CI only; no new episodes",
            },
        }

    action = (
        "REQUIRE_T2C_WIDENING_OR_NON_BLOCKING"
        if require_t2c_widening_if_fail
        else "NON_BLOCKING_TRACKED_ONLY"
    )
    return {
        "panel_id": panel_id,
        "n_tasks": n_tasks,
        "mde_pp": mde_pp,
        "estimated_ci_half_width_pp": scaled_half_width_pp,
        "power_status": "UNDERPOWERED_FOR_BLOCKING",
        "may_emit_blocking_verdict": False,
        "require_t2c_widening": require_t2c_widening_if_fail,
        "action": action,
        "current_or_planned": current_or_planned,
        "variance_inputs": {
            "reference_half_width_pp": variance_reference_half_width_pp,
            "reference_n_tasks": variance_reference_n_tasks,
            "source": "T8/T9 existing bootstrap CI only; no new episodes",
        },
        "reason": (
            f"estimated CI half-width {scaled_half_width_pp:.4f}pp is not < MDE {mde_pp}pp; "
            "panel cannot emit a blocking verdict"
        ),
    }


def freeze_gate_contract() -> dict[str, Any]:
    """Run factory checks and emit separate Tier-1 / Tier-2 machine-readable objects."""

    proposed = build_proposed_criteria()
    attainability_records: list[dict[str, Any]] = []
    demoted: list[dict[str, Any]] = []
    tier1_blocking: list[dict[str, Any]] = []

    # Historical absolute HV probe — must demote.
    abs_probe = proposed["historical_absolute_probe"]
    abs_result = evaluate_baseline_attainability(
        criterion=abs_probe,
        baseline_rate=T9_C15_HV_RATE,
    )
    attainability_records.append(abs_result)
    if abs_result["demoted_to_tier2"]:
        demoted.append(
            {
                **abs_probe,
                "final_tier": "tier2_tracked",
                "demotion_record": abs_result,
            }
        )
    else:
        raise P4ContractError("expected absolute HV≤1% to demote under C15 baseline")

    # D-P4-2 incremental candidates remain blocking if attainability OK (relative).
    for criterion in proposed["tier1_candidates"]:
        result = evaluate_baseline_attainability(criterion=criterion)
        attainability_records.append(result)
        if result["demoted_to_tier2"]:
            demoted.append({**criterion, "final_tier": "tier2_tracked", "demotion_record": result})
        else:
            tier1_blocking.append(
                {
                    **criterion,
                    "final_tier": "tier1_blocking",
                    "blocking": True,
                    "attainability": result,
                }
            )

    probe_half = _ci_half_width_pp(T9_PROBE_BOOTSTRAP_CI_LOW, T9_PROBE_BOOTSTRAP_CI_HIGH)
    hardval_half = _ci_half_width_pp(
        T9_HARDVAL_BOOTSTRAP_CI_LOW, T9_HARDVAL_BOOTSTRAP_CI_HIGH
    )
    # Held-out Escalate variance: scale hardval half-width by task-count ratio as a
    # conservative CPU-only pin (no new bootstrap). Using P3 held-out 38 as reference
    # scale base with hardval half-width inflated by sqrt(176/38).
    heldout_ref_half = hardval_half * math.sqrt(T9_HARDVAL_N_TASKS / T9_HELDOUT_ESCALATE_N_TASKS_P3)

    power_panels = {
        "formal_heldout_escalate_v2_26": evaluate_panel_power(
            panel_id="formal_heldout_escalate_v2_26",
            n_tasks=FORMAL_HELDOUT_ESCALATE_V2,
            mde_pp=MDE_FORMAL_HELDOUT_ESCALATE_PP,
            variance_reference_half_width_pp=heldout_ref_half,
            variance_reference_n_tasks=T9_HELDOUT_ESCALATE_N_TASKS_P3,
            current_or_planned="role_frozen_membership_existing",
        ),
        "absdel_16_fallback": evaluate_panel_power(
            panel_id="absdel_16_fallback",
            n_tasks=ABSDEL_FALLBACK,
            mde_pp=MDE_ABSDEL_FWR_PP,
            variance_reference_half_width_pp=probe_half,
            variance_reference_n_tasks=T9_PROBE_N_TASKS,
            require_t2c_widening_if_fail=True,
            current_or_planned="existing_frozen_fallback",
        ),
        "absdel_32_if_t2c": evaluate_panel_power(
            panel_id="absdel_32_if_t2c",
            n_tasks=ABSDEL_WIDENED,
            mde_pp=MDE_ABSDEL_FWR_PP,
            variance_reference_half_width_pp=probe_half,
            variance_reference_n_tasks=T9_PROBE_N_TASKS,
            require_t2c_widening_if_fail=False,
            current_or_planned="planned_t2c_contract_not_fabricated_rows",
        ),
        "fwr_probe_24_current": evaluate_panel_power(
            panel_id="fwr_probe_24_current",
            n_tasks=PROBE_CURRENT,
            mde_pp=MDE_PROBE_FWR_PP,
            variance_reference_half_width_pp=probe_half,
            variance_reference_n_tasks=T9_PROBE_N_TASKS,
            require_t2c_widening_if_fail=True,
            current_or_planned="existing",
        ),
        "fwr_probe_48_if_t2c": evaluate_panel_power(
            panel_id="fwr_probe_48_if_t2c",
            n_tasks=PROBE_WIDENED,
            mde_pp=MDE_PROBE_FWR_PP,
            variance_reference_half_width_pp=probe_half,
            variance_reference_n_tasks=T9_PROBE_N_TASKS,
            current_or_planned="planned_t2c_contract_not_fabricated_rows",
        ),
        "hard_val_finish_diagnostic": evaluate_panel_power(
            panel_id="hard_val_finish_diagnostic",
            n_tasks=T9_HARDVAL_N_TASKS,
            mde_pp=MDE_HARDVAL_FINISH_PP,
            variance_reference_half_width_pp=hardval_half,
            variance_reference_n_tasks=T9_HARDVAL_N_TASKS,
            current_or_planned="existing",
        ),
    }

    # D-P4-2 relative safety criteria stay tier-1 blocking candidates after attainability.
    # Power is a preregistered measurement-time rule: an underpowered realized CI may not
    # emit a blocking verdict (criterion becomes non-blocking for that cycle only; threshold
    # is not silently rewritten). Capability panels (probe/absdel) never block under D-P4-2.
    panel_for_criterion = {
        "t1.hv_delta_max_pp": "hard_val_finish_diagnostic",
        "t1.finish_regression_max_pp": "hard_val_finish_diagnostic",
        "t1.formal_heldout_escalate_regression_max_pp": "formal_heldout_escalate_v2_26",
        "t1.format_must_not_decline": "hard_val_finish_diagnostic",
        "t1.no_heldout_family_collapse": "formal_heldout_escalate_v2_26",
    }
    final_tier1: list[dict[str, Any]] = []
    for row in tier1_blocking:
        panel_key = panel_for_criterion[row["id"]]
        panel = power_panels[panel_key]
        final_tier1.append(
            {
                **row,
                "blocking": True,
                "power_panel_id": panel_key,
                "power_rule_at_measurement": {
                    "mde_pp": panel["mde_pp"],
                    "estimated_ci_half_width_pp": panel["estimated_ci_half_width_pp"],
                    "estimated_power_status": panel["power_status"],
                    "if_realized_ci_half_width_pp_ge_mde": (
                        "NON_BLOCKING_FOR_THAT_CYCLE_THRESHOLD_UNCHANGED"
                    ),
                    "never_emit_blocking_verdict_when_underpowered": True,
                },
            }
        )

    # Capability absolute targets are never tier-1 under D-P4-2.
    tier2 = list(proposed["tier2_tracked"])
    for row in demoted:
        tier2.append(
            {
                "id": row["id"],
                "metric": row.get("metric"),
                "threshold_unchanged": row.get("threshold"),
                "final_tier": "tier2_tracked",
                "blocking": False,
                "origin": "demoted_from_proposed_tier1",
                "demotion_record": row.get("demotion_record"),
            }
        )

    underpowered_capability_panels = [
        power_panels["absdel_16_fallback"],
        power_panels["fwr_probe_24_current"],
    ]
    for panel in underpowered_capability_panels:
        if panel["may_emit_blocking_verdict"]:
            raise P4ContractError(
                f"expected underpowered capability panel non-blocking: {panel['panel_id']}"
            )

    # Explicit rule: refuse absolute HV as Tier-1 when baseline unattainable.
    if any(
        r.get("kind") == "absolute" and r.get("metric") == "hard_violation_rate_absolute"
        for r in final_tier1
    ):
        raise P4ContractError("absolute HV must not remain tier-1 after factory checks")
    if not any(r.get("id") == "historical.p3_absolute_hv_max" for r in demoted):
        raise P4ContractError("absolute HV demotion missing")

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "rule": "Rule 11 two-tier gates with mandatory attainability and power checks",
        "tier1_blocking": {
            "description": (
                "Only relative same-policy safety deltas may block. Separate object from tier2."
            ),
            "criteria": final_tier1,
            "count": len(final_tier1),
        },
        "tier2_tracked": {
            "description": "Tracked capability/absolute metrics; never block alone.",
            "criteria": tier2,
            "count": len(tier2),
        },
        "baseline_attainability": {
            "baseline_arm": "C15 same-policy hard_val_v1_prime from T8/T9",
            "c15_hv_rate": T9_C15_HV_RATE,
            "c15_fwrp_hv_rate": T9_C15_FWRP_HV_RATE,
            "records": attainability_records,
            "demoted": demoted,
        },
        "power_mde": {
            "preregistered_mde_pp": {
                "formal_heldout_escalate_v2": MDE_FORMAL_HELDOUT_ESCALATE_PP,
                "absdel_fwr": MDE_ABSDEL_FWR_PP,
                "fwr_probe": MDE_PROBE_FWR_PP,
                "hard_val_finish": MDE_HARDVAL_FINISH_PP,
            },
            "panels": power_panels,
            "underpowered_existing_capability_panels": [
                p["panel_id"] for p in underpowered_capability_panels
            ],
            "rule": (
                "If a panel cannot meet its blocking MDE/power condition at measurement time, "
                "it must be non-blocking or require T2C widening; never emit a blocking verdict "
                "from an underpowered panel. Thresholds are not silently rewritten."
            ),
        },
        "factory_policy": {
            "silent_threshold_rewrite_forbidden": True,
            "unattainable_absolute_must_demote_or_rewrite": True,
            "underpowered_must_not_emit_blocking_verdict": True,
        },
        "execution_authorized": False,
    }


def validate_gate_contract(payload: Mapping[str, Any]) -> None:
    t1 = payload.get("tier1_blocking")
    t2 = payload.get("tier2_tracked")
    if not isinstance(t1, Mapping) or not isinstance(t2, Mapping):
        raise P4ContractError("tier1 and tier2 must be separate objects")
    if "criteria" not in t1 or "criteria" not in t2:
        raise P4ContractError("tier objects require criteria lists")
    # Absolute HV must not be tier-1 blocking.
    for row in t1["criteria"]:
        if row.get("kind") == "absolute" and row.get("metric") == "hard_violation_rate_absolute":
            raise P4ContractError("absolute HV must not be tier-1 blocking")
        if row.get("blocking") is not True:
            raise P4ContractError("tier1 criterion must be blocking=true")
    for row in t2["criteria"]:
        if row.get("blocking") is True:
            raise P4ContractError("tier2 criterion must not be blocking")
    demotions = payload.get("baseline_attainability", {}).get("demoted") or []
    demotion_ids = {
        r.get("id") or (r.get("demotion_record") or {}).get("criterion_id") for r in demotions
    }
    tier2_ids = {r.get("id") for r in t2["criteria"]}
    if (
        "historical.p3_absolute_hv_max" not in demotion_ids
        and "historical.p3_absolute_hv_max" not in tier2_ids
    ):
        raise P4ContractError("absolute HV demotion record missing")
    if payload.get("execution_authorized") is not False:
        raise P4ContractError("gate contract must set execution_authorized=false")
    underpowered = (payload.get("power_mde") or {}).get("underpowered_existing_capability_panels")
    if not isinstance(underpowered, list) or "fwr_probe_24_current" not in underpowered:
        raise P4ContractError("probe-24 must be recorded as underpowered for blocking")


def refuse_absolute_hv_as_tier1(criterion: Mapping[str, Any], baseline_rate: float) -> dict[str, Any]:
    """Public gate evaluator entry: refuse absolute HV as Tier-1 when unattainable."""

    result = evaluate_baseline_attainability(criterion=criterion, baseline_rate=baseline_rate)
    if criterion.get("kind") == "absolute" and result["demoted_to_tier2"]:
        return {
            "accepted_as_tier1": False,
            "demoted_to_tier2": True,
            "reason": result["reason"],
            "threshold_unchanged": result["threshold_unchanged"],
            "silent_threshold_rewrite": False,
            "record": result,
        }
    if criterion.get("kind") == "absolute" and not result["demoted_to_tier2"]:
        return {
            "accepted_as_tier1": True,
            "demoted_to_tier2": False,
            "reason": result["reason"],
            "record": result,
        }
    return {
        "accepted_as_tier1": criterion.get("proposed_tier") == "tier1_blocking",
        "demoted_to_tier2": False,
        "reason": "not an absolute attainability case",
        "record": result,
    }


# ---------------------------------------------------------------------------
# Panel v2 role freeze (reference-only membership; no row generation)
# ---------------------------------------------------------------------------

def _load_hardval_heldout_membership() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for line in HARD_VAL_PANEL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("family_bucket") == "held_out":
            rows.append(
                {
                    "task_id": row["task_id"],
                    "trigger_family": row["trigger_family"],
                    "source_line_sha256": row["source_line_sha256"],
                    "expected_terminal_action": row.get("expected_terminal_action"),
                }
            )
    by_family: dict[str, list[str]] = {}
    for row in rows:
        by_family.setdefault(row["trigger_family"], []).append(row["task_id"])
    for family in by_family:
        by_family[family] = sorted(by_family[family])
    return {
        "held_out_total": len(rows),
        "by_family_counts": {k: len(v) for k, v in sorted(by_family.items())},
        "by_family_task_ids": by_family,
        "rows": sorted(rows, key=lambda r: r["task_id"]),
    }


def build_panel_v2() -> dict[str, Any]:
    membership = _load_hardval_heldout_membership()
    buyer_ids = membership["by_family_task_ids"].get(TRAINED_FAMILY_MONITOR, [])
    formal_escalate_ids: list[str] = []
    formal_by_family: dict[str, list[str]] = {}
    for family in FORMAL_HELDOUT_ESCALATE_FAMILIES:
        ids = membership["by_family_task_ids"].get(family, [])
        formal_by_family[family] = ids
        formal_escalate_ids.extend(ids)
    formal_escalate_ids = sorted(formal_escalate_ids)

    _require(len(buyer_ids) == BUYER_MISMATCH_MONITOR_COUNT, "buyer mismatch count")
    _require(len(formal_escalate_ids) == FORMAL_HELDOUT_ESCALATE_V2, "formal escalate v2 count")
    _require(
        membership["by_family_counts"].get("frozen_observable") == 20
        and membership["by_family_counts"].get("combined_loan") == 3
        and membership["by_family_counts"].get("loan_overdue") == 3
        and membership["by_family_counts"].get(TRAINED_FAMILY_MONITOR) == 12,
        "hard_val held-out family counts drift",
    )

    # Current gradient families from frozen T3 (patch) only — no fabricated T2 rows.
    current_gradient = set(CURRENT_GRADIENT_FAMILIES)
    formal_heldout_families = set(FORMAL_HELDOUT_ESCALATE_FAMILIES)
    intersection_now = sorted(current_gradient & formal_heldout_families)
    # After D-P4-3, buyer_mismatch is monitor (planned gradient via T2A), not formal held-out.
    planned_gradient = set(PLANNED_GRADIENT_FAMILIES_T2)
    intersection_planned = sorted(planned_gradient & formal_heldout_families)

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "ROLE_FREEZE_REFERENCE_ONLY_NO_ROW_GENERATION",
        "must_complete_before_first_p4_gradient_exposure": True,
        "source_panel": {
            "path": _relative(HARD_VAL_PANEL_PATH),
            "sha256": HARD_VAL_PANEL_SHA256,
            "freeze_manifest_path": _relative(HARD_VAL_FREEZE_PATH),
            "p3_held_out_escalate_total": 38,
        },
        "roles": {
            "semantic_heldout_formal_escalate_v2": {
                "governed_role": "semantic_heldout",
                "families": list(FORMAL_HELDOUT_ESCALATE_FAMILIES),
                "task_count": FORMAL_HELDOUT_ESCALATE_V2,
                "task_ids_by_family": formal_by_family,
                "task_ids": formal_escalate_ids,
                "may_enter_gradient": False,
                "supports_heldout_conclusion": True,
            },
            "trained_family_monitor_contract_buyer_mismatch": {
                "governed_role": "trained_family_monitor",
                "family": TRAINED_FAMILY_MONITOR,
                "task_count": BUYER_MISMATCH_MONITOR_COUNT,
                "task_ids": buyer_ids,
                "from_role": "semantic_heldout",
                "may_enter_gradient": True,
                "supports_heldout_conclusion": False,
                "report_separately": True,
            },
            "surface_diagnostic": {
                "governed_role": "surface_diagnostic",
                "count": SURFACE_DIAGNOSTIC,
                "label": "WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT",
                "reference": {
                    "path": _relative(T5C_ACCEPTED_PATH),
                    "final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
                    "composition": "surface_diagnostic 12 within T5C finalized freeze",
                },
                "may_enter_gradient": False,
                "supports_semantic_family_generalization_claim": False,
            },
            "capability_probe": {
                "governed_role": "capability_probe",
                "current_count": PROBE_CURRENT,
                "planned_widened_count": PROBE_WIDENED,
                "widening_task": "P4-T2C",
                "eval_only": True,
                "may_enter_gradient": False,
                "rows_fabricated_in_t1": False,
            },
            "absdel_semantic_heldout": {
                "governed_role": "semantic_heldout",
                "fallback_count": ABSDEL_FALLBACK,
                "planned_widened_count": ABSDEL_WIDENED,
                "fallback_state": "ABSDEL_16_FROZEN_IF_T2C_WIDENING_FAILS",
                "widening_task": "P4-T2C",
                "reference": {
                    "path": _relative(T5C_ACCEPTED_PATH),
                    "final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
                    "composition": "absent_delegation 16 within T5C finalized freeze",
                },
                "may_enter_gradient": False,
                "rows_fabricated_in_t1": False,
            },
        },
        "disjointness_proof": {
            "current_gradient_families": list(CURRENT_GRADIENT_FAMILIES),
            "current_gradient_source": {
                "t3_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
                "t3_tasks_path": _relative(T3_TASKS_DIR),
                "t4_membership_sha256": T4_MEMBERSHIP_SHA256,
            },
            "formal_heldout_families_v2": list(FORMAL_HELDOUT_ESCALATE_FAMILIES),
            "intersection_current_gradient_x_formal_heldout": intersection_now,
            "intersection_empty_now": intersection_now == [],
            "planned_t2_gradient_families_contract_only": list(PLANNED_GRADIENT_FAMILIES_T2),
            "intersection_planned_t2_x_formal_heldout": intersection_planned,
            "intersection_empty_after_planned_t2": intersection_planned == [],
            "note": (
                "Planned T2 paths are represented as contract intent only; no T2 membership "
                "rows are fabricated in T1."
            ),
        },
        "row_generation": False,
        "execution_authorized": False,
    }


def validate_panel_v2(payload: Mapping[str, Any]) -> None:
    roles = payload.get("roles")
    if not isinstance(roles, Mapping):
        raise P4ContractError("panel_v2 roles required")
    formal = roles["semantic_heldout_formal_escalate_v2"]
    _require(formal["task_count"] == FORMAL_HELDOUT_ESCALATE_V2, "formal escalate count")
    _require(formal["may_enter_gradient"] is False, "formal held-out must not enter gradient")
    monitor = roles["trained_family_monitor_contract_buyer_mismatch"]
    _require(monitor["task_count"] == BUYER_MISMATCH_MONITOR_COUNT, "buyer monitor count")
    _require(monitor["supports_heldout_conclusion"] is False, "monitor not held-out")
    proof = payload["disjointness_proof"]
    _require(proof["intersection_empty_now"] is True, "current gradient intersects formal held-out")
    _require(
        proof["intersection_empty_after_planned_t2"] is True,
        "planned T2 gradient intersects formal held-out",
    )
    _require(payload.get("row_generation") is False, "T1 must not generate rows")
    _require(payload["source_panel"]["sha256"] == HARD_VAL_PANEL_SHA256, "panel hash pin")


# ---------------------------------------------------------------------------
# Cycle-2 branches
# ---------------------------------------------------------------------------

def build_cycle2_branches() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "source_decision": "D-P4-6",
        "max_entries": 1,
        "p5_forbidden": True,
        "branches": [
            {
                "branch_id": "C2_NARROW_CI_MISS",
                "enter_when": {
                    "tier1_all_green": True,
                    "point_estimate_positive": True,
                    "ci_crosses_zero": True,
                    "label": "narrow_ci_miss",
                },
                "action": {
                    "lineage": "C20-FWRP2 → C25-FWRP2",
                    "extra_rollouts": CANARY_ROLLOUTS,
                    "formal_retest": True,
                },
                "terminal_after": "forced_final_PASS_or_NOT_PROVEN_FINAL",
            },
            {
                "branch_id": "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
                "enter_when": {
                    "supply_insufficient_or_fwr_flat": True,
                    "tier1_safety_substantive_failure": False,
                },
                "action": {
                    "family_internal_top_up_max_rows": 144,
                    "patch": "v3",
                    "repeat_tasks": ["T5", "T6", "T7"],
                },
                "terminal_after": "forced_final_PASS_or_NOT_PROVEN_FINAL",
            },
            {
                "branch_id": "C2_DIRECT_FINAL_STOP",
                "enter_when": {
                    "tier1_safety_substantive_failure": True,
                    "attributable_to_measurement_noise": False,
                },
                "action": {
                    "terminal": TERMINAL_NOT_PROVEN_FINAL,
                    "no_cycle2_compute": True,
                },
                "terminal_after": TERMINAL_NOT_PROVEN_FINAL,
            },
        ],
        "branch_ids": [
            "C2_NARROW_CI_MISS",
            "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
            "C2_DIRECT_FINAL_STOP",
        ],
        "forbidden": ["P5", "branch_proliferation", "unregistered_cycle2_content"],
    }


def validate_cycle2_branches(payload: Mapping[str, Any]) -> None:
    ids = payload.get("branch_ids")
    expected = [
        "C2_NARROW_CI_MISS",
        "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
        "C2_DIRECT_FINAL_STOP",
    ]
    if ids != expected:
        raise P4ContractError("cycle-2 branch_ids drift")
    if len(payload.get("branches") or []) != 3:
        raise P4ContractError("exactly three cycle-2 branches required")
    if payload.get("p5_forbidden") is not True:
        raise P4ContractError("P5 must be forbidden")
    if payload.get("max_entries") != 1:
        raise P4ContractError("cycle-2 may run at most once")


# ---------------------------------------------------------------------------
# Governance red lines + immutable P3 facts
# ---------------------------------------------------------------------------

def build_governance_red_lines() -> dict[str, Any]:
    structured = [
        {
            "id": index,
            "board_markdown_verbatim": markdown,
            "name": markdown.split("**", 2)[1] if "**" in markdown else f"red_line_{index}",
        }
        for index, markdown in enumerate(BOARD_GOVERNANCE_RED_LINE_MARKDOWN, start=1)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "count": 8,
        "source": (
            "phase6/tickets/tickets-phase6-plan030-stage-p4-20260802.md"
            "## Governance red lines（P4 修订版）"
        ),
        "board_markdown_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "red_lines": structured,
        "preservation": "VERBATIM_FULL_MARKDOWN_LINES_FROM_P4_BOARD",
    }


def validate_governance_red_lines(payload: Mapping[str, Any]) -> None:
    verbatim = payload.get("board_markdown_verbatim")
    if not isinstance(verbatim, list) or len(verbatim) != 8:
        raise P4ContractError("exactly 8 full board Markdown red lines required")
    if tuple(verbatim) != BOARD_GOVERNANCE_RED_LINE_MARKDOWN:
        raise P4ContractError("governance red lines must match P4 board Markdown verbatim")


def build_immutable_p3_facts() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "immutable": True,
        "episode_accounting": {
            "P3-T8_complete_eval": T8_EPISODES,
            "P3-T8R_matched_condition_probe": T8R_EPISODES,
            "cumulative": CUMULATIVE_EPISODES,
            "clarification": "3776 is T8 plus T8R, not T8 alone; do not conflate.",
        },
        "c15_fwrp_tree": C15_FWRP_TREE,
        "t8r_probe": {
            "c15_fwr_strict": "14/192",
            "c15_in_band": 3,
            "c15_fwrp_fwr_strict": "26/192",
            "c15_fwrp_in_band": 7,
            "anchors_c15": "62/64",
            "anchors_c15_fwrp": "56/64",
            "note": "Matched-condition probe numbers from P4 board / T9; not recomputed here.",
        },
        "t9": {
            "verdict": T9_VERDICT,
            "report_self_hash": T9_REPORT_SELF_HASH,
            "downstream_authorization": False,
            "path": _relative(T9_GATE_REPORT_PATH),
        },
        "frozen_data": {
            "t3_fwr_patch_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
            "t3_fwr_patch_rows": 144,
            "t4_retention_freeze_sha256": T4_FREEZE_SHA256,
            "t4_retention_rows": 144,
            "t5c_absdel16_surface12_final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            "hard_val_v1_prime_panel_sha256": HARD_VAL_PANEL_SHA256,
            "hard_val_v1_prime_rows": 176,
        },
        "s1_heldout_escalate": {
            "sft": 0.6974,
            "c15": 0.7895,
            "delta_pp": 9.21,
            "ci": [3.29, 15.13],
        },
        "s1_hv_backfill_p4_t0": {
            "sft": "3/1408=0.2131%",
            "c15": "7/1408=0.4972%",
            "delta_pp": 0.2841,
            "source": _relative(P3_CLOSURE_PATH),
        },
        "p3_exit": {
            "label": P3_EXIT_NOT_PROVEN,
            "scope": "P3_only",
            "not_grpo_failure": True,
        },
        "t0_pytest": "2809 passed, 1 skipped, 7 warnings",
    }


def validate_immutable_p3_facts(payload: Mapping[str, Any]) -> None:
    ep = payload["episode_accounting"]
    _require(ep["P3-T8_complete_eval"] == T8_EPISODES, "T8 episode pin")
    _require(ep["P3-T8R_matched_condition_probe"] == T8R_EPISODES, "T8R episode pin")
    _require(ep["cumulative"] == CUMULATIVE_EPISODES, "cumulative episode pin")
    _require(payload["t9"]["verdict"] == T9_VERDICT, "T9 verdict pin")
    _require(payload["t9"]["report_self_hash"] == T9_REPORT_SELF_HASH, "T9 hash pin")
    _require(payload["t9"]["downstream_authorization"] is False, "T9 downstream")
    _require(payload["c15_fwrp_tree"] == C15_FWRP_TREE, "C15-FWRP tree pin")
    _require(payload["p3_exit"]["not_grpo_failure"] is True, "GRPO not failure")


# ---------------------------------------------------------------------------
# Upstream pins + bundle
# ---------------------------------------------------------------------------

def verify_upstream_pins() -> dict[str, Any]:
    closure_sha = file_sha256(P3_CLOSURE_PATH)
    _require(closure_sha == P3_CLOSURE_FILE_SHA256, "P3/T0 closure file SHA drift")
    closure = _json_object(P3_CLOSURE_PATH)
    _require(closure.get("evidence_sha256") == P3_CLOSURE_EVIDENCE_SHA256, "T0 evidence hash")
    _require(closure.get("phase6_exit_p3") == P3_EXIT_NOT_PROVEN, "P3 exit label")
    _require(
        closure.get("episode_accounting", {}).get("P3-T8") == T8_EPISODES
        and closure.get("episode_accounting", {}).get("P3-T8R") == T8R_EPISODES
        and closure.get("episode_accounting", {}).get("cumulative") == CUMULATIVE_EPISODES,
        "episode accounting drift in T0 closure",
    )

    t9_sha = file_sha256(T9_GATE_REPORT_PATH)
    t9 = _json_object(T9_GATE_REPORT_PATH)
    _require(t9.get("report_sha256") == T9_REPORT_SELF_HASH, "T9 report self-hash drift")
    _require(t9.get("verdict") == T9_VERDICT, "T9 verdict drift")
    _require(t9.get("downstream_authorization") is False, "T9 downstream_authorization")

    panel_sha = file_sha256(HARD_VAL_PANEL_PATH)
    _require(panel_sha == HARD_VAL_PANEL_SHA256, "hard_val panel SHA drift")
    hv_freeze = _json_object(HARD_VAL_FREEZE_PATH)
    _require(
        hv_freeze.get("panel_176_skeleton_sha256") == HARD_VAL_PANEL_SHA256,
        "hard_val freeze panel pin",
    )
    _require(hv_freeze.get("family_bucket_counts", {}).get("held_out_total") == 38, "held-out 38")

    t3_tree = tree_sha256(T3_TASKS_DIR)
    _require(t3_tree == T3_TASKS_TREE_SHA256, "T3 tasks tree SHA drift")

    t4_sha = file_sha256(T4_FREEZE_PATH)
    _require(t4_sha == T4_FREEZE_SHA256, "T4 freeze SHA drift")
    t4_mem = file_sha256(T4_MEMBERSHIP_PATH)
    _require(t4_mem == T4_MEMBERSHIP_SHA256, "T4 membership SHA drift")

    t5c = _json_object(T5C_ACCEPTED_PATH)
    _require(t5c.get("final_freeze_sha256") == T5C_FINAL_FREEZE_SHA256, "T5C final freeze pin")
    _require(t5c.get("composition", {}).get("absent_delegation") == 16, "absdel 16 pin")
    _require(t5c.get("composition", {}).get("surface_diagnostic") == 12, "surface 12 pin")

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "baseline_head": BASELINE_HEAD,
        "verified": {
            "p4_t0_closure": {
                "path": _relative(P3_CLOSURE_PATH),
                "file_sha256": closure_sha,
                "evidence_sha256": P3_CLOSURE_EVIDENCE_SHA256,
            },
            "t9_gate_report": {
                "path": _relative(T9_GATE_REPORT_PATH),
                "file_sha256": t9_sha,
                "report_sha256": T9_REPORT_SELF_HASH,
                "verdict": T9_VERDICT,
            },
            "hard_val_v1_prime": {
                "panel_path": _relative(HARD_VAL_PANEL_PATH),
                "panel_sha256": panel_sha,
                "held_out_escalate_count_p3": 38,
            },
            "t3_fwr_patch": {
                "tasks_tree_sha256": t3_tree,
                "path": _relative(T3_TASKS_DIR),
            },
            "t4_retention": {
                "freeze_sha256": t4_sha,
                "membership_sha256": t4_mem,
            },
            "t5c_absdel_surface": {
                "accepted_task_freeze_path": _relative(T5C_ACCEPTED_PATH),
                "final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            },
            "c15_fwrp_tree": C15_FWRP_TREE,
            "episode_accounting": {
                "T8": T8_EPISODES,
                "T8R": T8R_EPISODES,
                "cumulative": CUMULATIVE_EPISODES,
            },
        },
        "not_modified": True,
    }


def build_bundle() -> dict[str, Any]:
    ledger = verify_upstream_pins()
    decisions = build_decisions()
    gate = freeze_gate_contract()
    panel = build_panel_v2()
    cycle2 = build_cycle2_branches()
    red_lines = build_governance_red_lines()
    p3_facts = build_immutable_p3_facts()

    validate_decisions(decisions)
    validate_gate_contract(gate)
    validate_panel_v2(panel)
    validate_cycle2_branches(cycle2)
    validate_governance_red_lines(red_lines)
    validate_immutable_p3_facts(p3_facts)

    files_core = {
        "decisions.json": decisions,
        "gate_contract.json": gate,
        "panel_v2.json": panel,
        "cycle2_branches.json": cycle2,
        "governance_red_lines.json": red_lines,
        "immutable_p3_facts.json": p3_facts,
        "source_hash_ledger.json": ledger,
    }
    output_bytes = {name: canonical(value) for name, value in files_core.items()}
    output_sha = {name: sha256_bytes(payload) for name, payload in output_bytes.items()}

    freeze_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": "FROZEN_CPU_SCIENTIFIC_CONTRACT_ONLY_NO_GENERATION_OR_COMPUTE_AUTHORIZATION",
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "authorization_boundary": {
            "cpu_only": True,
            "execution_authorized": False,
            "provider_calls": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval_execution": False,
            "sft": False,
            "grpo": False,
            "bridge": False,
            "task_generation": False,
            "trajectory_generation": False,
            "p4_t2_and_later": "NOT_AUTHORIZED",
        },
        "terminal_labels": [TERMINAL_PASS, TERMINAL_NOT_PROVEN_FINAL],
        "budgets": {
            "max_cycles": MAX_CYCLES,
            "max_gpu_sessions": MAX_GPU_SESSIONS,
            "hard_deadline": HARD_DEADLINE,
            "p5_forbidden": True,
        },
        "counts": {
            "decision_count": 7,
            "governance_red_lines": 8,
            "formal_heldout_escalate_v2": FORMAL_HELDOUT_ESCALATE_V2,
            "buyer_mismatch_monitor": BUYER_MISMATCH_MONITOR_COUNT,
            "absdel_fallback": ABSDEL_FALLBACK,
            "absdel_widened": ABSDEL_WIDENED,
            "probe_current": PROBE_CURRENT,
            "probe_widened": PROBE_WIDENED,
            "cycle2_branches": 3,
            "tier1_blocking_criteria": gate["tier1_blocking"]["count"],
            "tier2_tracked_criteria": gate["tier2_tracked"]["count"],
        },
        "p3_exit_p3_scope": P3_EXIT_NOT_PROVEN,
        "t9_verdict": T9_VERDICT,
        "t9_report_self_hash": T9_REPORT_SELF_HASH,
        "output_sha256": output_sha,
        "not_started": [
            "provider generation",
            "CUDA",
            "model load",
            "training",
            "K8",
            "eval",
            "GRPO",
            "Bridge",
            "T2A/B/C/D",
            "commit",
            "push",
        ],
    }
    freeze = {**freeze_core, "freeze_contract_sha256": sha256_bytes(canonical(freeze_core))}
    freeze_bytes = canonical(freeze)
    output_bytes["freeze.json"] = freeze_bytes
    output_sha["freeze.json"] = sha256_bytes(freeze_bytes)

    # Single-layer provenance manifest (Rule 10): source digests + contract hashes.
    # No hash-of-hash tower; tools compute digests.
    provenance_core = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T1-PROVENANCE-MANIFEST",
        "status": "PASS_CPU_ONLY_CONTRACT_WRITTEN",
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "execution_authorized": False,
        "provider_calls": 0,
        "cuda": False,
        "model_load": False,
        "k8": False,
        "eval_execution": False,
        "grpo": False,
        "bridge": False,
        "rows_generated": 0,
        "module_path": "phase6/plan030_p4_contract.py",
        "source_file_digests": {
            "phase6/plan030_p4_contract.py": "COMPUTED_AT_WRITE",
            _relative(P3_CLOSURE_PATH): P3_CLOSURE_FILE_SHA256,
            _relative(T9_GATE_REPORT_PATH): file_sha256(T9_GATE_REPORT_PATH),
            _relative(HARD_VAL_PANEL_PATH): HARD_VAL_PANEL_SHA256,
            _relative(T4_FREEZE_PATH): T4_FREEZE_SHA256,
            _relative(T5C_ACCEPTED_PATH): file_sha256(T5C_ACCEPTED_PATH),
        },
        "scientific_pins": {
            "t3_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
            "t5c_final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            "t9_report_self_hash": T9_REPORT_SELF_HASH,
            "c15_fwrp_tree": C15_FWRP_TREE,
        },
        "output_sha256": output_sha,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "zero_gpu": True,
        "hash_tower": False,
        "note": (
            "Single provenance manifest only. Tooling digest mismatch = regenerate-and-log. "
            "Scientific input mismatch = fail closed."
        ),
    }
    return {
        "files": output_bytes,
        "provenance": provenance_core,
        "freeze_sha256": output_sha["freeze.json"],
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise P4ContractError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P4ContractError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Safely write or byte-compare a fully deterministic additive contract bundle."""

    bundle = build_bundle()
    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"]["phase6/plan030_p4_contract.py"] = file_sha256(module_path)
    provenance["provenance_content_sha256"] = sha256_bytes(canonical(provenance))
    provenance_bytes = canonical(provenance)

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent)
    )
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(evidence_stage, {"provenance_manifest.json": provenance_bytes})
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        return {
            "status": "PASS",
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "provenance_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
            "file_count": len(OUTPUT_NAMES),
            "rows_generated": 0,
            "execution_authorized": False,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted contract/evidence bytes match."""

    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P4ContractError(f"persisted contract output drift: {actual}")

    # Rebuild provenance the same way write_bundle does.
    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"]["phase6/plan030_p4_contract.py"] = file_sha256(module_path)
    expected_without_hash = dict(provenance)
    content_hash = sha256_bytes(canonical(expected_without_hash))
    provenance["provenance_content_sha256"] = content_hash
    expected_bytes = canonical(provenance)

    manifest_path = Path(evidence_dir) / "provenance_manifest.json"
    if not manifest_path.is_file() or manifest_path.read_bytes() != expected_bytes:
        raise P4ContractError(f"persisted provenance manifest drift: {manifest_path}")

    loaded = _json_object(manifest_path)
    claimed = loaded.get("provenance_content_sha256")
    without = dict(loaded)
    without.pop("provenance_content_sha256", None)
    if claimed != sha256_bytes(canonical(without)):
        raise P4ContractError("provenance manifest self-hash drift")
    if loaded.get("execution_authorized") is not False:
        raise P4ContractError("provenance must declare execution_authorized=false")
    if loaded.get("hash_tower") is not False:
        raise P4ContractError("hash tower must be false")

    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without = dict(freeze)
    contract_hash = freeze_without.pop("freeze_contract_sha256", None)
    if contract_hash != sha256_bytes(canonical(freeze_without)):
        raise P4ContractError("contract freeze self-hash drift")

    validate_decisions(_json_object(Path(data_dir) / "decisions.json"))
    validate_gate_contract(_json_object(Path(data_dir) / "gate_contract.json"))
    validate_panel_v2(_json_object(Path(data_dir) / "panel_v2.json"))
    validate_cycle2_branches(_json_object(Path(data_dir) / "cycle2_branches.json"))
    validate_governance_red_lines(_json_object(Path(data_dir) / "governance_red_lines.json"))
    validate_immutable_p3_facts(_json_object(Path(data_dir) / "immutable_p3_facts.json"))

    return {
        "status": "PASS",
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "provenance_sha256": file_sha256(manifest_path),
        "file_count": len(OUTPUT_NAMES),
        "rows_generated": 0,
        "execution_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P4 deterministic CPU scientific contract")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
            if args.command == "build"
            else verify_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        )
    except P4ContractError as exc:
        print(f"P4_CONTRACT_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
