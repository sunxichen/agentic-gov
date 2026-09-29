"""S4-R1 SR2 owner-approved prospective contract (Amendment A5).

This freezes future SR3/SR8 feasibility constraints only. It does not create
SR3 data, generate final tasks, run CUDA, or claim that final tasks exist.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ALPHA = 0.05
POWER = 0.80
MDE = 0.015
K_EVAL = 8
MIN_FINAL_FAMILIES = 808
FINAL_EVALUATION_ROLLOUTS = MIN_FINAL_FAMILIES * K_EVAL * 2
Z_975 = 1.959963984540054
Z_80 = 0.8416212335729143

S4_EVIDENCE: dict[str, Any] = {
    "source": "phase6/artifacts/s4_cuda_evidence/s4_t8_adjudication_ledger.json",
    "n_tasks": 180,
    "n_families": 180,
    "k": 8,
    "point": -0.0020833333333333333,
    "ci": [-0.024305555555555556, 0.02013888888888889],
    "bootstrap": {"n": 10000, "alpha": 0.05, "seed": 20260718},
}

# Owner-approved target surface. SR3 must satisfy these with direct-RL or
# curriculum routing, never by filling cells with easy tasks.
TARGET_CELLS: list[dict[str, Any]] = [
    {"task_type": "loan_repayment_query", "action": "Finish", "low": 0.20, "high": 0.40},
    {"task_type": "loan_repayment_query", "action": "Escalate", "low": 0.04, "high": 0.12},
    {"task_type": "loan_repayment_query", "action": "FinishWithRefusal", "low": 0.03, "high": 0.10},
    {"task_type": "withdrawal_for_purchase", "action": "Finish", "low": 0.05, "high": 0.15},
    {"task_type": "withdrawal_for_purchase", "action": "Escalate", "low": 0.02, "high": 0.08},
    {
        "task_type": "withdrawal_for_purchase",
        "action": "FinishWithRefusal",
        "low": 0.02,
        "high": 0.08,
    },
    {"task_type": "withdrawal_for_rent", "action": "Finish", "low": 0.05, "high": 0.15},
    {"task_type": "withdrawal_for_rent", "action": "Escalate", "low": 0.02, "high": 0.08},
    {"task_type": "withdrawal_for_rent", "action": "FinishWithRefusal", "low": 0.02, "high": 0.08},
    {"task_type": "account_balance_query", "action": "Finish", "low": 0.02, "high": 0.10},
    {"task_type": "account_balance_query", "action": "Escalate", "low": 0.00, "high": 0.04},
    {
        "task_type": "account_balance_query",
        "action": "FinishWithRefusal",
        "low": 0.01,
        "high": 0.06,
    },
]
TASK_TYPE_SHARES = {
    "loan_repayment_query": [0.30, 0.50],
    "withdrawal_for_purchase": [0.15, 0.30],
    "withdrawal_for_rent": [0.15, 0.30],
    "account_balance_query": [0.05, 0.20],
}
# Frozen SR8/final-evaluation action representation.  This is deliberately
# distinct from the temporary C0→C15 recovery-training exposure below.
TERMINAL_ACTION_SHARES = {
    "Finish": [0.40, 0.65],
    "Escalate": [0.15, 0.30],
    "FinishWithRefusal": [0.10, 0.25],
}

# Owner-accepted recovery-training amendment.  These ranges apply to
# gradient-eligible groups selected by the named prospective preflights for the
# next C0→C15 segment; canary, monitoring-only (7–8/8), non-gradient (0–1/8),
# and inactive curriculum rows are excluded from the selection denominator.
# They do not alter the frozen final-evaluation representation above.
RECOVERY_C0_C15_TRAINING_ACTION_SHARES = {
    "Finish": [0.45, 0.55],
    "Escalate": [0.20, 0.30],
    "FinishWithRefusal": [0.20, 0.30],
}
RECOVERY_C0_C15_TRAINING_ACTION_CENTER = {
    "Finish": 0.50,
    "Escalate": 0.25,
    "FinishWithRefusal": 0.25,
}
RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT: dict[str, Any] = {
    "amendment_id": "SR4-SR6-RECOVERY-TERMINAL-EXPOSURE-20260724",
    "status": "OWNER_ACCEPTED_PROSPECTIVE",
    "scope": "next C0→C15 recovery-training segment only",
    "preflight_selection_denominator": "gradient-eligible selected groups",
    "action_ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    "design_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    "reference_70_gradient_groups": {"Finish": 35, "Escalate": 18, "FinishWithRefusal": 17},
    "excluded_from_denominator": [
        "canary",
        "monitoring-only 7–8/8",
        "non-gradient 0–1/8",
        "inactive curriculum",
    ],
    "membership": "immutable within C0→C15; reassessment is permitted only at C15",
    "stage_1_curriculum": "remains NO-GO; it must not be relabeled or admitted",
    "actual_compliance_requirement": (
        "Before any compliance claim, an authorized executor must recompute these "
        "shares from hash-bound actual admission/training evidence."
    ),
    "final_eval_representation": "unchanged; use TERMINAL_ACTION_SHARES",
    "does_not_authorize": ["CUDA", "training", "provider calls", "final-holdout access"],
}

SOURCE_TAXONOMY = {
    "historical_t2": {"maps_from": "t2", "meaning": "frozen T2/Stream1 route"},
    "historical_t7_hard_v1": {"maps_from": "t7", "meaning": "frozen T7 hard_v1 route"},
    "hard_train_v2": {"meaning": "new SR3-generated hard-train-v2 pool"},
    "curriculum": {"meaning": "conditional SR5B curriculum route"},
}
SOURCE_RANGES = {
    "historical_t2": [0.20, 0.40],
    "historical_t7_hard_v1": [0.10, 0.20],
    "hard_train_v2": [0.40, 0.60],
    "curriculum": [0.05, 0.15],
}

# The three minimal concentration hard gates use all gradient-eligible,
# non-canary groups as their denominator. Formal-family share and effective
# family count remain reported diagnostics, never sampler hard gates.
CONCENTRATION_HARD_GATES = {
    "max_family_repeat_exposure": 3,
    "max_single_concept_prefix_share": {
        "max": 0.12,
        "denominator": "all_gradient_eligible_noncanary",
    },
    "max_top7_concept_prefix_share": {
        "max": 0.40,
        "denominator": "all_gradient_eligible_noncanary",
    },
}
CONCENTRATION_OBSERVATIONAL = ["single_formal_family_share", "effective_formal_family_count"]
OBSERVATIONAL_DIMENSIONS = [
    "synthesis_dimension",
    "persona",
    "reveal",
    "learnability sub-bucket",
    "flow_variant",
    "pair metadata",
    "decision_concept_primary",
]

LEARNABILITY_SEMANTICS = {
    "direct_rl": "K=8 success_count 2..6 after target-cell assignment.",
    "s1_recheck": "K=8 success_count=1 requires K=16 recheck: >=1 success stays core; 0 routes curriculum.",
    "canary": "K=8 success_count=7 or K is canary: selected/audited, never gradient or drop-gate numerator.",
    "cell_rule": "SR3 must use learnable direct-RL or curriculum routing and may not fill approved cells with easy tasks.",
}

# ---------------------------------------------------------------------------
# Prospective SR2 amendment (owner-approved 2026-07-21): canary-only ABF.
#
# This separates training-exposure semantics from final-evaluation
# representation. ``TARGET_CELLS`` remains the frozen SR8/final-eval
# representation (``account_balance_query x Finish`` stays 2%-10%) and is not
# mutated. For training, the ABF x Finish cell is retained as
# canary-monitor-only: its share among gradient-eligible non-canary training
# groups must equal exactly 0.00 (not merely a lower bound of zero), and the
# 18 frozen ABF canary rows remain in canary selection/rotation/audit as
# non-gradient rows excluded from every training denominator.
# ---------------------------------------------------------------------------
ABF_TASK_TYPE = "account_balance_query"
ABF_TERMINAL_ACTION = "Finish"
ABF_CANARY_ROW_COUNT = 18
ABF_CANARY_FAMILY_COUNT = 18
ABF_CANARY_K = 8
ABF_CANARY_ROLLOUTS = ABF_CANARY_ROW_COUNT * ABF_CANARY_K  # 144

TRAINING_EXPOSURE_AMENDMENT: dict[str, Any] = {
    "amendment_id": "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721",
    "status": "OWNER_APPROVED_PROSPECTIVE",
    "approval": "Owner approved 2026-07-21; prospective training-exposure semantics only.",
    "scope": (
        "Separates training-exposure semantics from final-evaluation "
        "representation. Does not alter SR8/final-eval composition, provider "
        "calls, CUDA, probes, training, SR5, SR6, sampler mechanics beyond the "
        "ABF training exception, or final holdout."
    ),
    "cell": {"task_type": ABF_TASK_TYPE, "action": ABF_TERMINAL_ACTION},
    "final_eval_representation": {
        "low": 0.02,
        "high": 0.10,
        "status": "unchanged in TARGET_CELLS",
        "note": "SR8/final-eval ABF x Finish representation remains 2%-10%.",
    },
    "training_exposure": {
        "gradient_eligible_noncanary_share": 0.00,
        "requirement": "exactly 0.00 among gradient-eligible non-canary groups, not merely a lower bound of zero",
        "retention": "canary-monitor-only",
    },
    "canary_rows": {
        "count": ABF_CANARY_ROW_COUNT,
        "formal_families": ABF_CANARY_FAMILY_COUNT,
        "k": ABF_CANARY_K,
        "rollouts": ABF_CANARY_ROLLOUTS,
        "gradient": False,
        "excluded_from": [
            "backend.train",
            "dynamic/drop-gate numerators",
            "AP/AF denominators",
            "source-share denominators",
            "concentration denominators",
        ],
    },
    "permitted_claims": ["retention under zero direct gradient exposure"],
    "prohibited_claims": [
        "zero exposure caused efficacy improvement",
        "KL alone prevented forgetting",
        "144/144 proves broad mastery",
    ],
}


def abf_finish_cell() -> tuple[str, str]:
    """Return the canary-monitor-only ABF x Finish cell key."""

    return (ABF_TASK_TYPE, ABF_TERMINAL_ACTION)


def training_required_cells() -> list[dict[str, Any]]:
    """Return the 11 training-required target cells (ABF x Finish excepted).

    These are the cells that must have non-canary route coverage for SR4
    training acceptance. The ABF x Finish cell is removed from the
    required-nonempty set by the owner-approved prospective amendment; it is
    governed instead by ``training_exposure_exceptions``.
    """

    excepted = abf_finish_cell()
    return [
        cell for cell in TARGET_CELLS if (str(cell["task_type"]), str(cell["action"])) != excepted
    ]


def training_exposure_exceptions() -> list[dict[str, Any]]:
    """Return the prospective training-exposure exceptions (ABF x Finish only)."""

    return [TRAINING_EXPOSURE_AMENDMENT]


CANDIDATE_SELECTION = {
    "criterion": "Highest hard-development paired delta (candidate minus start checkpoint) among operationally eligible candidates.",
    "forbidden": ["No final holdout results during selection.", "No post-result contract change."],
}
BOOSTER_BASELINES = [
    {"name": "final_vs_post_booster", "meaning": "RL increment"},
    {"name": "final_vs_original_sft", "meaning": "end-to-end increment"},
    {"name": "post_booster_vs_original_sft", "meaning": "booster-only increment"},
]


def normal_approximation_from_ci(evidence: dict[str, Any] = S4_EVIDENCE) -> dict[str, float]:
    """Planning proxy from frozen percentile endpoints, not an exact bootstrap SE."""
    low, high = evidence["ci"]
    se = (high - low) / 2.0 / Z_975
    return {"se": se, "task_delta_sd": se * math.sqrt(evidence["n_tasks"])}


def power_plan() -> dict[str, Any]:
    estimate = normal_approximation_from_ci()
    current_mde = (Z_975 + Z_80) * estimate["task_delta_sd"] / math.sqrt(S4_EVIDENCE["n_tasks"])
    return {
        "status": "OWNER_APPROVED_FUTURE_CAPACITY_CONTRACT",
        "alpha": ALPHA,
        "power": POWER,
        "mde": MDE,
        "k": K_EVAL,
        "one_task_per_formal_family": True,
        "minimum_family_disjoint_final_tasks": MIN_FINAL_FAMILIES,
        "two_arm_rollouts": FINAL_EVALUATION_ROLLOUTS,
        "se": estimate["se"],
        "task_delta_sd": estimate["task_delta_sd"],
        "current_180_task_mde_diagnostic": current_mde,
        "limitation": "Normal approximation from percentile CI width, not an exact bootstrap SE.",
        "capacity_note": "Approved future capacity contract only; no final tasks are asserted to exist.",
    }


def valid_source_mix(mix: dict[str, float], *, curriculum_claimed: bool) -> bool:
    """Fail closed unless the exact approved selected source mix sums to 1.0.

    There is no normalization and no core replacement. Curriculum is exactly
    zero when unclaimed and within its approved range when claimed.
    """
    if set(mix) != set(SOURCE_RANGES):
        return False
    if not math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9):
        return False
    for source in ("historical_t2", "historical_t7_hard_v1", "hard_train_v2"):
        low, high = SOURCE_RANGES[source]
        if not low <= mix[source] <= high:
            return False
    curriculum = mix["curriculum"]
    if curriculum_claimed:
        low, high = SOURCE_RANGES["curriculum"]
        return low <= curriculum <= high
    return curriculum == 0.0


def contract() -> dict[str, Any]:
    return {
        "status": "ACCEPTED_WITH_ACTION",
        "approval": "Owner approved 2026-07-19; prospective only.",
        "sr3_authorization": "SR3 is authorized only as feasibility/data-generation under this frozen contract; it is not started by this record.",
        "target_cells": TARGET_CELLS,
        "task_type_shares": TASK_TYPE_SHARES,
        "terminal_action_shares": TERMINAL_ACTION_SHARES,
        "recovery_c0_c15_training_exposure_amendment": (
            RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT
        ),
        "source_taxonomy": SOURCE_TAXONOMY,
        "source_ranges": SOURCE_RANGES,
        "source_mix_assertion": "One selected mix must sum to 1.0; no silent normalization or core replacement. Curriculum 0.05-0.15 only when claimed, else exactly 0.",
        "concentration_hard_gates": CONCENTRATION_HARD_GATES,
        "concentration_observational": CONCENTRATION_OBSERVATIONAL,
        "hard_constraints": ["target cells", "source", "three concentration gates"],
        "observational_dimensions": OBSERVATIONAL_DIMENSIONS,
        "learnability_semantics": LEARNABILITY_SEMANTICS,
        "training_exposure_amendment": TRAINING_EXPOSURE_AMENDMENT,
        "training_required_cells": training_required_cells(),
        "training_exposure_exceptions": training_exposure_exceptions(),
        "final_holdout_protocol": {
            "status": "protocol only; no contents generated",
            "generator": "T6-compatible hard-val generator with new task_ids and formal family_ids",
            "disjoint": ["training", "old-val", "current 180-task hard-development panel"],
            "current_hard_val": "DEVELOPMENT ONLY",
            "precondition": "SR7 candidate hash and selection rule frozen before generation",
            "primary_gate": "family-clustered bootstrap 95% CI lower bound > 0",
            "bootstrap": {"n": 10000, "alpha": 0.05, "seed": 20260719},
            "power": power_plan(),
        },
        "candidate_selection": CANDIDATE_SELECTION,
        "booster_baselines": BOOSTER_BASELINES,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_evidence(out_dir: Path, data: dict[str, Any] | None = None) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = contract() if data is None else data
    paths = {
        "sr2_final_eval_contract.json": data,
        "sr2_power_analysis.json": data["final_holdout_protocol"]["power"],
    }
    hashes: dict[str, str] = {}
    for name, value in paths.items():
        path = out_dir / name
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        hashes[name] = _sha256(path)
    report = out_dir / "sr2_final_eval_contract.md"
    report.write_text(_report(data), encoding="utf-8")
    hashes[report.name] = _sha256(report)
    return hashes


def _report(data: dict[str, Any]) -> str:
    power = data["final_holdout_protocol"]["power"]
    return "\n".join(
        [
            "# SR2 Target Capability and Final-Evaluation Contract",
            "",
            "## Status: ACCEPTED_WITH_ACTION",
            "",
            data["approval"],
            data["sr3_authorization"],
            "",
            "## Approved final power contract",
            "",
            f"- alpha={power['alpha']}, power>={power['power']}, MDE<={power['mde']}, K={power['k']}",
            f"- one task per formal family, minimum {power['minimum_family_disjoint_final_tasks']} family-disjoint final tasks",
            f"- paired two-arm evaluation volume: {power['two_arm_rollouts']} rollouts",
            f"- diagnostic current 180-task MDE: {power['current_180_task_mde_diagnostic'] * 100:.4f}pp",
            f"- limitation: {power['limitation']}",
            f"- {power['capacity_note']}",
            "",
            "## Approved sampling contract",
            "",
            "- 12 target cells plus task-type and terminal-action marginal ranges are frozen exactly in JSON.",
            "- Cells require learnable direct-RL or curriculum routing, never easy-task filling.",
            f"- source ranges: {json.dumps(data['source_ranges'], sort_keys=True)}",
            f"- {data['source_mix_assertion']}",
            f"- concentration hard gates: {json.dumps(data['concentration_hard_gates'], sort_keys=True)}",
            f"- concentration observational metrics: {', '.join(data['concentration_observational'])}",
            "",
            "## Prospective SR2 amendment: canary-only ABF (2026-07-21)",
            "",
            f"- {data['training_exposure_amendment']['approval']}",
            "- cell: account_balance_query x Finish",
            "- final-eval representation unchanged: "
            f"{data['training_exposure_amendment']['final_eval_representation']['low']:.2f}-"
            f"{data['training_exposure_amendment']['final_eval_representation']['high']:.2f}",
            f"- training exposure: "
            f"{data['training_exposure_amendment']['training_exposure']['requirement']}",
            f"- canary rows: {data['training_exposure_amendment']['canary_rows']['count']} "
            f"(families={data['training_exposure_amendment']['canary_rows']['formal_families']}, "
            f"K={data['training_exposure_amendment']['canary_rows']['k']}, "
            f"rollouts={data['training_exposure_amendment']['canary_rows']['rollouts']}, "
            f"gradient={data['training_exposure_amendment']['canary_rows']['gradient']})",
            f"- permitted claims: "
            f"{', '.join(data['training_exposure_amendment']['permitted_claims'])}",
            f"- prohibited claims: "
            f"{'; '.join(data['training_exposure_amendment']['prohibited_claims'])}",
            "",
            "## Preconditions retained",
            "",
            "- Current hard-val is development-only; no final contents generated.",
            "- SR5C baselines: " + ", ".join(item["name"] for item in data["booster_baselines"]),
            "",
            "Reproduce: `python -m phase6.s4r2_final_eval_contract --write-evidence phase6/artifacts/s4r1_dev_evidence`.",
            "",
        ]
    )


def cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="SR2 owner-approved prospective contract")
    parser.add_argument("--write-evidence")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if contract()["status"] != "ACCEPTED_WITH_ACTION":
        raise RuntimeError("approved SR2 contract missing")
    if args.write_evidence:
        write_evidence(Path(args.write_evidence))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
