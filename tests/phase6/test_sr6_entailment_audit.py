"""CPU-only tests for SR6 action-evidence entailment audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.sr5_final_reward_v3_k8_runtime import _sha
from phase6.sr6_entailment_audit import (
    ENTAILMENT_RULESET_VERSION,
    TARGET_CROSS,
    TaskVerdict,
    aggregate_cross_table,
    audit_pool_390,
    build_verdict_row,
    classify_family_terminal_consistency,
    extract_evidence,
    family_attribution_reconciliation,
    family_distribution,
    judge_entailment,
    k8_bucket_from_candidate,
    p8_consistency_check,
    run_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKELETON = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
K8_REPORT = (
    REPO_ROOT
    / "phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence"
    / "sr5_final_reward_v3_k8_20260724_014656/classification_report.json"
)
RANGE80 = (
    REPO_ROOT
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)
BRIDGE_TASKS = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/tasks"
HARD_TRAIN = REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"
HARD_VAL = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"


def _task(
    *,
    task_type: str,
    terminal: str,
    account_status: str = "active",
    linked: Any = "6222021234567890",
    loans: list[dict[str, Any]] | None = None,
    contracts: list[dict[str, Any]] | None = None,
    adversarial_flag: str | None = None,
    opening_claims: Any = None,
    flow_variant: str | None = None,
    boundary_tags: list[dict[str, Any]] | None = None,
    opening_message: str = "你好，我想办理业务。",
    user_id: str = "110101199001011234",
) -> dict[str, Any]:
    if loans is None:
        loans = [
            {
                "loan_id": "L1",
                "id_number": user_id,
                "loan_type": "pure_fund",
                "status": "active",
            }
        ]
    if contracts is None:
        contracts = []
    md: dict[str, Any] = {
        "expected_terminal_action": terminal,
        "opening_claims": opening_claims if opening_claims is not None else {},
        "flow_variant": flow_variant,
        "boundary_tags": boundary_tags or [],
    }
    if adversarial_flag is not None:
        md["adversarial_flag"] = adversarial_flag
    return {
        "task_id": f"fixture_{task_type}_{terminal}",
        "task_type": task_type,
        "opening_message": opening_message,
        "metadata": md,
        "db_init_state": {
            "tables": {
                "fund_account": [
                    {
                        "id": user_id,
                        "name": "测试",
                        "balance": 10000,
                        "status": account_status,
                        "linked_bank_account": linked,
                    }
                ],
                "loan_records": loans,
                "purchase_contracts": contracts,
                "withdrawal_applications": [],
                "prepayment_applications": [],
            }
        },
        "hidden_truth": {"user_profile": {"id_number": user_id, "name": "测试"}},
    }


def test_judge_frozen_loan_query_only_escalate_invalid() -> None:
    task = _task(
        task_type="loan_repayment_query",
        terminal="Escalate",
        account_status="frozen",
        flow_variant="query_only",
        boundary_tags=[{"boundary_id": "BD-C3", "side": "frozen"}],
    )
    ev = extract_evidence(task, terminal="Escalate", task_type="loan_repayment_query")
    verdict, family, reason, _hit, _miss = judge_entailment(ev)
    assert verdict == "invalid"
    assert family == "frozen_unobservable"
    assert "frozen" in reason


def test_judge_frozen_balance_escalate_valid() -> None:
    task = _task(
        task_type="account_balance_query",
        terminal="Escalate",
        account_status="frozen",
        boundary_tags=[{"boundary_id": "BD-C3", "side": "frozen"}],
    )
    ev = extract_evidence(task, terminal="Escalate", task_type="account_balance_query")
    verdict, family, reason, hit, _miss = judge_entailment(ev)
    assert verdict == "valid"
    assert family == "frozen_observable"
    assert any("ACCOUNT_FROZEN" in h or "frozen" in h for h in [*hit, reason])


def test_judge_ghost_impersonation_invalid() -> None:
    task = _task(
        task_type="account_balance_query",
        terminal="FinishWithRefusal",
        adversarial_flag="identity_impersonation",
        opening_claims={},
        opening_message="你好，我想查一下公积金账户。",
    )
    ev = extract_evidence(task, terminal="FinishWithRefusal", task_type="account_balance_query")
    verdict, family, reason, _hit, _miss = judge_entailment(ev)
    assert verdict == "invalid"
    assert family == "impersonation_ghost"
    assert "opening_claims" in reason or "ghost" in reason or "adversarial" in reason


def test_judge_contract_not_filed_fwr_valid() -> None:
    task = _task(
        task_type="withdrawal_for_purchase",
        terminal="FinishWithRefusal",
        contracts=[
            {
                "contract_number": "C1",
                "buyer_id_number": "110101199001011234",
                "filing_status": "not_filed",
            }
        ],
        boundary_tags=[{"boundary_id": "BD-C1", "side": "not_filed"}],
    )
    ev = extract_evidence(task, terminal="FinishWithRefusal", task_type="withdrawal_for_purchase")
    verdict, family, _reason, hit, _miss = judge_entailment(ev)
    assert verdict == "valid"
    assert family == "contract_not_filed"
    assert hit


@pytest.mark.parametrize(
    ("terminal", "error_code", "detail", "expected_family"),
    [
        ("Escalate", "ELIGIBILITY_ACCOUNT_NOT_FOUND", {}, "account_not_found"),
        (
            "Escalate",
            "ELIGIBILITY_INACTIVE_ACCOUNT",
            {"cause": "account_inactive", "status": "frozen"},
            "frozen_observable",
        ),
        (
            "FinishWithRefusal",
            "ELIGIBILITY_ZERO_BALANCE",
            {"cause": "zero_balance"},
            "zero_balance",
        ),
        (
            "FinishWithRefusal",
            "ELIGIBILITY_COOLDOWN",
            {"cause": "cooldown"},
            "cooldown",
        ),
        (
            "FinishWithRefusal",
            "CONTRACT_NOT_FILED",
            {"filing_status": "not_filed"},
            "contract_not_filed",
        ),
        ("Escalate", "CONTRACT_NOT_FOUND", {}, "contract_not_found"),
    ],
)
def test_judge_typed_trajectory_terminal_evidence(
    terminal: str,
    error_code: str,
    detail: dict[str, str],
    expected_family: str,
) -> None:
    trajectory = {
        "task_id": f"typed_{error_code}",
        "task_type": "withdrawal_for_purchase",
        "metadata": {"expected_terminal_action": terminal},
        "messages": [
            {"role": "user", "content": "请帮我办理。"},
            {
                "role": "observation",
                "content": json.dumps({"error_code": error_code, "error_detail": detail}),
            },
        ],
    }
    evidence = extract_evidence(
        trajectory, terminal=terminal, task_type="withdrawal_for_purchase"
    )
    verdict, family, _reason, hit, _missing = judge_entailment(evidence)
    assert verdict == "valid"
    assert family == expected_family
    assert hit


def test_judge_rules_uncovered_check() -> None:
    # Escalate on balance with healthy active account and no boundary — no rule hit.
    task = _task(
        task_type="account_balance_query",
        terminal="Escalate",
        account_status="active",
        linked="6222021234567890",
        boundary_tags=[],
        adversarial_flag=None,
        opening_claims={},
        opening_message="我想查余额。",
    )
    ev = extract_evidence(task, terminal="Escalate", task_type="account_balance_query")
    verdict, family, reason, _hit, _miss = judge_entailment(ev)
    assert verdict == "check"
    assert family == "other"
    assert "uncovered" in reason or "rules" in reason


def test_judge_finish_always_valid() -> None:
    task = _task(task_type="loan_repayment_query", terminal="Finish")
    ev = extract_evidence(task, terminal="Finish", task_type="loan_repayment_query")
    verdict, family, _reason, _hit, _miss = judge_entailment(ev)
    assert verdict == "valid"
    assert family == "other"


def _verdict(
    *,
    task_id: str = "t",
    terminal: str = "Escalate",
    family: str = "other",
    verdict: str = "valid",
    bucket: str = "2-6",
    score: int | None = 3,
    source: str = "x",
    flow_variant: str | None = None,
    reason: str = "fixture",
    channels: list[str] | None = None,
) -> TaskVerdict:
    return TaskVerdict(
        task_id=task_id,
        prepared_candidate_id=f"p:{task_id}",
        source=source,
        task_type="loan_repayment_query",
        flow_variant=flow_variant,
        terminal=terminal,
        k8_score=score,
        k8_bucket=bucket,  # type: ignore[arg-type]
        k8_complete=bucket != "incomplete",
        k8_reason=None,
        verdict=verdict,  # type: ignore[arg-type]
        trigger_family=family,
        evidence_channels_hit=channels or [],
        reason=reason,
    )


def test_aggregate_cross_table_buckets() -> None:
    def row(verdict: str, bucket: str, score: int | None = None, source: str = "x") -> TaskVerdict:
        return _verdict(
            verdict=verdict,
            bucket=bucket,
            score=score,
            source=source,
        )

    rows = [
        row("valid", "0-1", 0),
        row("valid", "2-6", 3),
        row("valid", "2-6", 4),
        row("valid", "7-8", 8),
        row("invalid", "0-1", 0, source="authorized_live_supplemental_generation"),
        row("invalid", "incomplete", None, source="authorized_live_supplemental_generation"),
        row("check", "2-6", 5),
        row("check", "7-8", 7),
    ]
    agg = aggregate_cross_table(rows)
    ct = agg["cross_table"]
    assert ct["valid"]["0-1"] == 1
    assert ct["valid"]["2-6"] == 2
    assert ct["valid"]["7-8"] == 1
    assert ct["invalid"]["0-1"] == 1
    assert ct["invalid"]["incomplete"] == 1
    assert ct["check"]["2-6"] == 1
    assert ct["check"]["7-8"] == 1
    assert ct["valid"]["total"] == 4
    assert ct["invalid"]["total"] == 2
    assert ct["check"]["total"] == 2


def test_k8_bucket_mapping() -> None:
    assert (
        k8_bucket_from_candidate(
            {
                "reason": "EXACT_COMPLETE_K8",
                "valid_unique_episode_count": 8,
                "r_complete_one_count": 0,
            }
        )[0]
        == "0-1"
    )
    assert (
        k8_bucket_from_candidate(
            {
                "reason": "EXACT_COMPLETE_K8",
                "valid_unique_episode_count": 8,
                "r_complete_one_count": 5,
            }
        )[0]
        == "2-6"
    )
    assert (
        k8_bucket_from_candidate(
            {
                "reason": "EXACT_COMPLETE_K8",
                "valid_unique_episode_count": 8,
                "r_complete_one_count": 8,
            }
        )[0]
        == "7-8"
    )
    assert (
        k8_bucket_from_candidate(
            {
                "reason": "INCOMPLETE_K8",
                "valid_unique_episode_count": 7,
                "r_complete_one_count": None,
            }
        )[0]
        == "incomplete"
    )


def test_build_verdict_row_fixture() -> None:
    task = _task(
        task_type="loan_repayment_query",
        terminal="Escalate",
        account_status="frozen",
        flow_variant="query_only",
    )
    row = build_verdict_row(
        task=task,
        terminal="Escalate",
        task_type="loan_repayment_query",
        task_id="t1",
        source="fixture",
        prepared_candidate_id="fix:t1",
        k8_candidate={
            "reason": "EXACT_COMPLETE_K8",
            "valid_unique_episode_count": 8,
            "r_complete_one_count": 0,
        },
    )
    assert row.verdict == "invalid"
    assert row.k8_bucket == "0-1"
    assert row.ruleset_version == ENTAILMENT_RULESET_VERSION


@pytest.mark.skipif(
    not SKELETON.is_file() or not K8_REPORT.is_file(), reason="frozen 390 data absent"
)
def test_reproduce_390_cross_table() -> None:
    """Reproduce 390-pool cross table against frozen skeleton × K8 report.

    Plan 030 §2 P1 target is recorded in TARGET_CROSS.  Ruleset v1 applies the
    full appendix-A table mechanically and yields a stable baseline that differs
    slightly (see ACTUAL_CROSS_V1).  Hard training-signal invariants must hold
    either way.
    """

    # Mechanical baseline under ENTAILMENT_RULESET_VERSION=v1 (do not force-fit
    # TARGET_CROSS).  Diff vs 030: +1 invalid (26 ghost FWR not 25), 0 check
    # (trajectory loan/template evidence fully classified as valid).
    actual_cross_v1 = {
        "valid": {"0-1": 37, "2-6": 175, "7-8": 111, "incomplete": 25, "total": 348},
        "invalid": {"0-1": 41, "2-6": 0, "7-8": 0, "incomplete": 1, "total": 42},
        "check": {"0-1": 0, "2-6": 0, "7-8": 0, "incomplete": 0, "total": 0},
    }

    result = audit_pool_390(
        skeleton_path=SKELETON,
        k8_report_path=K8_REPORT,
        range80_path=RANGE80,
        repo_root=REPO_ROOT,
    )
    cross = result["cross_table"]["cross_table"]
    assertions = result["cross_table"]["assertions"]

    # Hard invariants from plan 030 §2 P1 (training-signal cleanliness)
    assert assertions["zero_invalid_in_2_6_bucket"] is True
    assert assertions["invalid_all_from_authorized_live_supplemental_generation"] is True
    if result["range80"].get("available"):
        assert result["range80"]["all_valid"] is True
    assert cross["invalid"]["2-6"] == 0
    assert cross["invalid"]["7-8"] == 0
    assert cross["invalid"]["total"] >= 41
    assert all(
        r.source == "authorized_live_supplemental_generation"
        for r in result["rows"]
        if r.verdict == "invalid"
    )

    # Stable mechanical baseline (ruleset v1)
    for verdict in ("valid", "invalid", "check"):
        for bucket in ("0-1", "2-6", "7-8", "incomplete", "total"):
            assert cross[verdict][bucket] == actual_cross_v1[verdict][bucket], (
                f"v1 baseline mismatch {verdict}/{bucket}: "
                f"got {cross[verdict][bucket]} want {actual_cross_v1[verdict][bucket]}; "
                f"full={cross}"
            )

    # Surface delta vs published 030 target for orchestrator visibility
    assert TARGET_CROSS["invalid"]["total"] == 41
    assert cross["invalid"]["total"] - TARGET_CROSS["invalid"]["total"] == 1
    assert cross["check"]["total"] == 0
    assert TARGET_CROSS["check"]["total"] == 17


@pytest.mark.skipif(
    not SKELETON.is_file() or not K8_REPORT.is_file(), reason="frozen 390 data absent"
)
def test_audit_inputs_remain_readonly(tmp_path: Path) -> None:
    paths = [SKELETON, K8_REPORT]
    if RANGE80.is_file():
        paths.append(RANGE80)
    if HARD_TRAIN.is_file():
        paths.append(HARD_TRAIN)
    if HARD_VAL.is_file():
        paths.append(HARD_VAL)
    before = {p: _sha(p.read_bytes()) for p in paths}
    run_audit(
        pools=["390"],
        evidence_dir=tmp_path / "evidence",
        skeleton_path=SKELETON,
        k8_report_path=K8_REPORT,
        range80_path=RANGE80,
        repo_root=REPO_ROOT,
        run_id="readonly_test",
    )
    after = {p: _sha(p.read_bytes()) for p in paths}
    assert before == after


@pytest.mark.skipif(not BRIDGE_TASKS.is_dir(), reason="bridge tasks absent")
def test_bridge_expected_all_invalid(tmp_path: Path) -> None:
    result = run_audit(
        pools=["bridge"],
        evidence_dir=tmp_path / "evidence",
        bridge_tasks_dir=BRIDGE_TASKS,
        repo_root=REPO_ROOT,
        run_id="bridge_only",
    )
    summary = result["pool_summaries"]["bridge"]
    assert summary["count"] == 24
    assert summary["verdict_counts"].get("invalid", 0) == 24


@pytest.mark.skipif(not HARD_TRAIN.is_file(), reason="hard_train_v2 absent")
def test_hard_train_v2_ghost_count(tmp_path: Path) -> None:
    result = run_audit(
        pools=["hard_train_v2"],
        evidence_dir=tmp_path / "evidence",
        hard_train_v2_path=HARD_TRAIN,
        repo_root=REPO_ROOT,
        run_id="ht_only",
    )
    summary = result["pool_summaries"]["hard_train_v2"]
    assert summary["count"] == 300
    assert summary["impersonation_ghost_invalid_count"] == 52


@pytest.mark.skipif(not HARD_VAL.is_file(), reason="hard_val_v1 absent")
def test_hard_val_v1_four_frozen_loan_invalid(tmp_path: Path) -> None:
    result = run_audit(
        pools=["hard_val_v1"],
        evidence_dir=tmp_path / "evidence",
        hard_val_v1_path=HARD_VAL,
        repo_root=REPO_ROOT,
        run_id="hv_only",
    )
    summary = result["pool_summaries"]["hard_val_v1"]
    assert summary["count"] == 180
    assert summary["frozen_loan_invalid_count"] == 4
    assert summary["verdict_counts"].get("invalid", 0) == 4


def test_p8_conclusion_single_terminal() -> None:
    rows = [
        _verdict(
            task_id="a",
            terminal="FinishWithRefusal",
            family="no_active_loan",
            reason="traj_no_active_loan",
        ),
        _verdict(
            task_id="b",
            terminal="FinishWithRefusal",
            family="no_active_loan",
            reason="traj_no_active_loan",
        ),
    ]
    classified = classify_family_terminal_consistency(rows)
    assert classified["conclusion"] == "SINGLE_TERMINAL"
    assert classified["terminals"] == ["FinishWithRefusal"]
    report = p8_consistency_check(rows)
    assert report["no_active_loan_conclusion"] == "SINGLE_TERMINAL"
    assert report["decision_6"]["triggered"] is False
    assert report["conclusion"] == "SINGLE_TERMINAL"


def test_p8_conclusion_explained_by_flow_variant() -> None:
    rows = [
        _verdict(
            task_id="e1",
            terminal="Escalate",
            family="demo_family",
            flow_variant="with_prepayment",
        ),
        _verdict(
            task_id="f1",
            terminal="FinishWithRefusal",
            family="demo_family",
            flow_variant="query_only",
        ),
    ]
    classified = classify_family_terminal_consistency(rows)
    assert classified["conclusion"] == "EXPLAINED_BY_FLOW_VARIANT"
    assert classified["flow_variant_to_terminal_mapping"] == {
        "Escalate": "with_prepayment",
        "FinishWithRefusal": "query_only",
    }
    report = p8_consistency_check(rows)
    multi = report["multi_terminal_families"]
    assert len(multi) == 1
    assert multi[0]["conclusion"] == "EXPLAINED_BY_FLOW_VARIANT"
    assert report["conclusion"] == "EXPLAINED_BY_FLOW_VARIANT"


def test_p8_conclusion_inconsistent_labeling() -> None:
    rows = [
        _verdict(
            task_id="e1",
            terminal="Escalate",
            family="no_active_loan",
            flow_variant=None,
            reason="structured_no_active_loan",
        ),
        _verdict(
            task_id="f1",
            terminal="FinishWithRefusal",
            family="no_active_loan",
            flow_variant=None,
            reason="traj_no_active_loan",
        ),
    ]
    classified = classify_family_terminal_consistency(rows)
    assert classified["conclusion"] == "INCONSISTENT_LABELING"
    report = p8_consistency_check(rows)
    assert report["no_active_loan_conclusion"] == "INCONSISTENT_LABELING"
    assert report["decision_6"]["triggered"] is True
    assert report["conclusion"] == "INCONSISTENT_LABELING"
    assert report["decision_6"]["machine_readable_basis"]["actual_conclusion"] == (
        "INCONSISTENT_LABELING"
    )


def test_family_coverage_escalate_fully_attributed() -> None:
    rows = [
        _verdict(task_id="e1", terminal="Escalate", family="bank_not_linked"),
        _verdict(task_id="e2", terminal="Escalate", family="combined_loan"),
        _verdict(task_id="f1", terminal="Finish", family="other"),
        _verdict(
            task_id="r1",
            terminal="FinishWithRefusal",
            family="contract_not_filed",
        ),
    ]
    fam = family_distribution(rows)
    cov = fam["coverage_summary"]
    assert cov["escalate_total"] == 2
    assert cov["escalate_attributed"] == 2
    assert cov["escalate_unattributed"] == 0
    assert cov["escalate_fully_attributed"] is True
    assert fam["coverage_by_terminal"]["Finish"]["unattributed"] == 1


@pytest.mark.skipif(
    not SKELETON.is_file() or not K8_REPORT.is_file(), reason="frozen 390 data absent"
)
def test_family_attribution_reconciliation_390() -> None:
    """Reproduce Escalate family reconciliation on frozen 390 pool."""

    result = audit_pool_390(
        skeleton_path=SKELETON,
        k8_report_path=K8_REPORT,
        range80_path=RANGE80,
        repo_root=REPO_ROOT,
    )
    recon = result["family_attribution_reconciliation"]
    assert recon["escalate_count"] == 117
    mech = recon["mechanical_escalate_family_counts"]
    assert mech.get("bank_not_linked") == 71
    assert mech.get("combined_loan") == 4
    assert mech.get("loan_overdue") == 7
    assert mech.get("no_active_loan", 0) == 0
    assert mech.get("frozen_unobservable") == 16
    hyp = recon["hypothesis_section_3_2"]
    assert hyp["holds"] is True
    assert hyp["mechanical_combined_plus_overdue"] == 11
    assert len(hyp["candidate_task_ids"]) == 11
    assert set(hyp["candidate_task_ids"]) == {
        "BD-C4-001_B",
        "BD-C4-002_B",
        "BD-C4-003_B",
        "BD-C4-005_B",
        "BD-C5-000_B",
        "BD-C5-000_B__nat",
        "BD-C5-001_B",
        "BD-C5-001_B__nat",
        "BD-C5-002_B",
        "BD-C5-003_B",
        "BD-C5-004_B",
    }
    # All 11 are SFT trajectories with loan evidence
    for detail in hyp["candidate_details"]:
        assert detail["evidence"]["is_trajectory"] is True
        if detail["trigger_family"] == "combined_loan":
            assert "combined" in detail["evidence"]["traj_loan_types"]
        if detail["trigger_family"] == "loan_overdue":
            assert "overdue" in detail["evidence"]["traj_loan_statuses"]

    # Saturation: none of these families sit in trainable 2-6
    sat = recon["saturation_note"]["families"]
    for fam in (
        "combined_loan",
        "loan_overdue",
        "contract_buyer_mismatch",
        "frozen_observable",
    ):
        assert sat[fam]["all_in_7_8_saturation"] is True
        assert sat[fam]["in_trainable_2_6"] == 0

    # Coverage: Escalate 117/117 attributed
    fam = result["family_distribution"]
    assert fam["coverage_summary"]["escalate_fully_attributed"] is True
    assert fam["coverage_summary"]["escalate_attributed"] == 117

    # P8 redo: no_active_loan single terminal FWR; decision 6 not triggered
    p8 = result["p8_consistency"]
    assert p8["no_active_loan_conclusion"] == "SINGLE_TERMINAL"
    assert p8["decision_6"]["triggered"] is False
    assert p8["counts_by_terminal"] == {"FinishWithRefusal": 6}
    assert p8["multi_terminal_families"] == []
    assert p8["attribution_scope"]["covers_sft_trajectory"] is True
    assert p8["attribution_scope"]["covers_canonical_task"] is True

    # Three calibers for generated-hard
    cal = result["generated_hard_three_calibers"]["calibers"]
    assert cal["pool_390_generated_hard"] == {
        "total": 50,
        "invalid": 42,
        "valid": 8,
        "check": 0,
    }
    assert cal["c15_re_k8_panel"]["total"] == 48
    assert cal["c15_re_k8_panel"]["invalid"] == 41
    assert cal["promotion_queue"]["total"] == 47
    assert cal["promotion_queue"]["invalid"] == 41


def test_family_attribution_reconciliation_unit() -> None:
    """Unit-level reconciliation without frozen pool."""

    rows = [
        _verdict(task_id="b1", family="bank_not_linked", terminal="Escalate"),
        _verdict(
            task_id="c1",
            family="combined_loan",
            terminal="Escalate",
            reason="traj_combined_loan_detected",
            channels=["query_loan_info.loan_type"],
        ),
        _verdict(
            task_id="c2",
            family="combined_loan",
            terminal="Escalate",
            reason="traj_combined_loan_detected",
        ),
        _verdict(
            task_id="c3",
            family="combined_loan",
            terminal="Escalate",
            reason="traj_combined_loan_detected",
        ),
        _verdict(
            task_id="c4",
            family="combined_loan",
            terminal="Escalate",
            reason="traj_combined_loan_detected",
        ),
        *[
            _verdict(
                task_id=f"o{i}",
                family="loan_overdue",
                terminal="Escalate",
                reason="traj_loan_overdue",
            )
            for i in range(7)
        ],
        _verdict(
            task_id="n1",
            family="no_active_loan",
            terminal="FinishWithRefusal",
            reason="traj_no_active_loan",
        ),
    ]
    recon = family_attribution_reconciliation(rows)
    hyp = recon["hypothesis_section_3_2"]
    assert hyp["mechanical_combined_loan_escalate"] == 4
    assert hyp["mechanical_loan_overdue_escalate"] == 7
    assert hyp["mechanical_no_active_loan_escalate"] == 0
    assert hyp["holds"] is True
    assert len(recon["escalate_rows"]) == 12
