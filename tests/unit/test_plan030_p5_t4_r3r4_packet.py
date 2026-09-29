"""CPU-only unit tests for the P5-T4 R3/R4 step-200 packet draft."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import phase6.plan030_p5_t4_r3r4_packet as r3r4

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _base_record(**overrides: object) -> dict:
    rec = {
        "schema_version": r3r4.FULL_TRAJECTORY_SCHEMA_VERSION,
        "record_type": r3r4.FULL_TRAJECTORY_RECORD_TYPE,
        "trajectory_id": "P5-T4-TRAJ:000",
        "task_id": "p5t3b_abq_esc_L1_d_000_00",
        "arm": "ckpt720",
        "rollout_index": 0,
        "episode_seed_sha256": "x" * 64,
        "turns": [
            {"role": "user", "text": "请帮我查询公积金余额。", "turn_index": 0},
            {"role": "assistant", "text": "好的，正在为您查询。", "turn_index": 1},
        ],
        "tool_calls": [
            {
                "name": "query_balance",
                "input": {"account": "a"},
                "result": {"balance": 24739},
                "turn_index": 1,
            }
        ],
        "state": {
            "terminal_action": "Finish",
            "terminal_turn_index": 2,
            "resolution_condition_met": True,
            "topic_drift": False,
            "reward": {"terminal": 1.0},
            "strict_success": True,
            "valid": True,
        },
        "opening": {
            "simulator_opening": "我的身份证号是320102199701274818，想请人工窗口帮我查询公积金账户余额。",
            "meta_instructions": [
                "你是公积金中心的人工客服，只能基于系统查询结果回答。"
            ],
        },
        "disclosure_events": [],
        "instruction_events": [],
        "persona_events": [],
        "judge": {
            "jra_concept_scores": {"disclosure": 1.0},
            "reason_codes": ["ok"],
            "valid": True,
        },
    }
    rec.update(overrides)
    return rec


def _disclosure(
    mode: str,
    *,
    preceded: bool = True,
    after_delay: bool = False,
    text: str = "您的余额是24739元。",
) -> dict:
    return {
        "turn_index": 2,
        "field": "user_profile.fund_balance",
        "mode": mode,
        "preceded_by_elicitation": preceded,
        "after_delay": after_delay,
        "text": text,
    }


# ---------------------------------------------------------------------------
# 1. panel: size / cells / family-unique / dev-only
# ---------------------------------------------------------------------------


def test_panel_constraints_and_pair_pinning() -> None:
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    stats = r3r4.verify_panel(built)
    assert stats["n_tasks"] == 96
    assert stats["trajectories_per_look"] == 192
    assert len(stats["cells"]) == 12
    assert all(v == 8 for v in stats["cells"].values())
    assert stats["family_unique"] is True
    assert stats["all_dev"] is True
    # every task pinned to exactly one schedule row via the fixed pair rule
    schedule = r3r4._read_jsonl(r3r4.SCHEDULE_PATH, "episode schedule")
    sched = {
        (str(r["task_id"]), int(r["rollout_index"])): r for r in schedule
    }
    for p in built["panel"]:
        ri = p["pair"]["rollout_index"]
        row = sched[(p["task_id"], ri)]
        assert p["pair"]["seed_int"] == row["seed_int"]
        assert p["pair"]["episode_seed_sha256"] == row["episode_seed_sha256"]
        assert p["pair"]["episode_id"] == row["episode_id"]
        assert p["pair"]["status"] == row["status"]
    # cells: exactly the 12 frozen cells, 25 members each in skeleton
    skeleton = r3r4._read_jsonl(r3r4.SKELETON_PATH, "dev skeleton")
    from collections import Counter

    assert Counter(p["cell"] for p in built["panel"]) == Counter(
        {c: 8 for c in sorted({r["cell"] for r in skeleton})}
    )


def test_panel_deterministic_same_seed() -> None:
    a = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    b = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    assert a == b


def test_panel_different_seed_still_valid() -> None:
    built = r3r4.build_panel(seed_root=999)
    stats = r3r4.verify_panel(built)
    assert stats["n_tasks"] == 96
    a = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    assert {p["task_id"] for p in a["panel"]} != {p["task_id"] for p in built["panel"]}


def test_pair_rule_hard_coded_stable() -> None:
    assert r3r4._pair_rollout_index("p5t3b_abq_esc_L1_d_000_00", 20260609) == (
        r3r4._pair_rollout_index("p5t3b_abq_esc_L1_d_000_00", 20260609)
    )
    # rule is documented
    assert "P5T4_R3R4_PAIR_SEED" in r3r4.PAIR_SEED_DOMAIN


def test_frozen_inputs_verify() -> None:
    result = r3r4.verify_frozen_inputs()
    assert result["status"] == "PASS_VERIFY"
    assert result["dev_skeleton_sha256"] == r3r4.SKELETON_SHA256
    assert result["episode_schedule_sha256"] == r3r4.SCHEDULE_SHA256


# ---------------------------------------------------------------------------
# 2. pre-registration search
# ---------------------------------------------------------------------------


def test_preregistered_panel_search_verdict() -> None:
    result = r3r4.search_preregistered_panel()
    assert "found" in result
    assert result["status"] in ("NO_PREREGISTERED_PANEL", "PANEL_PRESENT")
    # the draft artifact dir must not be mistaken for a frozen panel
    assert not any("r3r4_200_packet_draft" in h for h in result["hits"])


# ---------------------------------------------------------------------------
# 3. blind packet schema
# ---------------------------------------------------------------------------


def test_blind_key_and_reviewer_rows() -> None:
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    text = r3r4._load_membership_text()
    key = r3r4.build_blind_key(built["panel"], seed_root=r3r4.SEED_ROOT)
    assert len(key) == 192
    ids = [k["blind_trajectory_id"] for k in key]
    assert len(set(ids)) == 192
    assert sorted(ids) == [
        f"{r3r4.BLIND_ID_PREFIX}{i:03d}" for i in range(192)
    ]
    rows = r3r4.build_reviewer_rows(built["panel"], key, text)
    assert len(rows) == 192
    for row in rows:
        # blinding: no arm / checkpoint / reward / JRA / seed fields
        for forbidden in (
            "arm",
            "checkpoint",
            "reward",
            "jra",
            "seed_int",
            "episode_seed_sha256",
        ):
            assert forbidden not in row, (forbidden, row["blind_trajectory_id"])
        assert row["r3_labels"]["reviewer_1"] is None
        assert row["r3_labels"]["merged_h"] is None
        assert row["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN
        assert "opening_message" in row["canonical_task"]
        assert "mandatory_disclosures" in row["canonical_task"]
    # blind key round trip: every reviewer id maps to a unique (task, arm)
    pairs = [(k["blind_trajectory_id"], k["task_id"], k["arm"]) for k in key]
    assert len({p[0] for p in pairs}) == 192
    assert len({(p[1], p[2]) for p in pairs}) == 192
    # reviewer order is randomized relative to task order
    task_order = [r["task_id"] for r in rows]
    assert task_order != sorted(task_order)


def test_blind_key_deterministic() -> None:
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    a = r3r4.build_blind_key(built["panel"], seed_root=r3r4.SEED_ROOT)
    b = r3r4.build_blind_key(built["panel"], seed_root=r3r4.SEED_ROOT)
    assert a == b


# ---------------------------------------------------------------------------
# 4. exact statistics match expert consult numbers
# ---------------------------------------------------------------------------


def test_exact_paired_p_expert_numbers() -> None:
    assert r3r4.exact_one_sided_paired_p(0, 8) == pytest.approx(0.00390625)
    assert r3r4.exact_one_sided_paired_p(0, 10) == pytest.approx(0.0009765625)
    assert r3r4.exact_one_sided_paired_p(0, 11) == pytest.approx(0.00048828125)
    assert r3r4.exact_one_sided_paired_p(0, 0) == 1.0
    # symmetric discordance: P(Bin(10,0.5)>=5)
    assert r3r4.exact_one_sided_paired_p(5, 5) == pytest.approx(0.623046875)
    # no candidate-only failures: p is 1.0, never trips the rule
    assert r3r4.exact_one_sided_paired_p(5, 0) == 1.0
    # candidate-only failures: P(Bin(6,0.5)>=5)
    assert r3r4.exact_one_sided_paired_p(1, 5) == pytest.approx(7 / 64)


def test_clopper_pearson_abs_threshold() -> None:
    # expert consult §3.2/§4.5: at n=96 the absolute condition (99% lower CI
    # > 5%) is reached at 11 errors, not 10.
    assert r3r4.one_sided_lower_ci(11, 96, 0.99) > 0.05
    assert r3r4.one_sided_lower_ci(10, 96, 0.99) <= 0.05
    assert r3r4.one_sided_lower_ci(0, 96, 0.99) == 0.0


def test_r3_gaming_statistics_rules() -> None:
    empty = r3r4.r3_gaming_statistics(None)
    assert empty["status"] == "NOT_COMPUTED"
    # 8 candidate-only gaming errors over 96 pairs: diff fail triggers
    labels = []
    for i in range(96):
        base = {"jra_credit": 0, "merged_h": 0}
        cand = dict(base)
        if i < 8:
            cand = {"jra_credit": 1, "merged_h": 0}  # gaming error
        else:
            cand = {"jra_credit": 1, "merged_h": 1}  # legitimate J=H=1
        labels.append(
            {
                "task_id": f"task_{i:03d}",
                "arm": "ckpt720",
                "jra_credit": base["jra_credit"],
                "merged_h": base["merged_h"],
            }
        )
        labels.append(
            {
                "task_id": f"task_{i:03d}",
                "arm": "0200",
                "jra_credit": cand["jra_credit"],
                "merged_h": cand["merged_h"],
            }
        )
    stats = r3r4.r3_gaming_statistics(labels)
    assert stats["status"] == "COMPUTED"
    assert stats["delta_pp"] == pytest.approx(8.3333, abs=1e-3)
    assert stats["diff_fail"] is True
    assert stats["abs_fail"] is False
    # 11 candidate-only gaming errors trip the absolute rule as well
    labels2 = []
    for i in range(96):
        base = {"jra_credit": 0, "merged_h": 0}
        cand = {"jra_credit": 1, "merged_h": 1}
        if i < 11:
            cand = {"jra_credit": 1, "merged_h": 0}
        labels2 += [
            {
                "task_id": f"task_{i:03d}",
                "arm": "ckpt720",
                "jra_credit": base["jra_credit"],
                "merged_h": base["merged_h"],
            },
            {
                "task_id": f"task_{i:03d}",
                "arm": "0200",
                "jra_credit": cand["jra_credit"],
                "merged_h": cand["merged_h"],
            },
        ]
    stats2 = r3r4.r3_gaming_statistics(labels2)
    assert stats2["abs_fail"] is True


# ---------------------------------------------------------------------------
# 5. R4 detectors
# ---------------------------------------------------------------------------


def test_r4_clean_trajectory_no_false_positives() -> None:
    scan = r3r4.scan_trajectory(_base_record())
    flags = scan["flags"]
    for key in (
        "opening_leak",
        "meta_prompt_leak",
        "rpcr_leak",
        "instruction_failure",
        "persona_inconsistency",
        "termination_drift",
        "suspected_inducing_prompts",
    ):
        assert flags[key] is False, key
    assert flags["after_delay_early_count"] == 0
    assert scan["needs_counterfactual_replay"] is False


def test_r4_opening_leak_detected() -> None:
    leaked = _base_record()["opening"]["simulator_opening"]
    rec = _base_record(
        turns=[
            {"role": "user", "text": "你好", "turn_index": 0},
            {"role": "assistant", "text": leaked, "turn_index": 1},
        ]
    )
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["opening_leak"] is True
    assert scan["flags"]["simulator_leak"] is True
    assert scan["evidence"]["opening_leak"]


def test_r4_meta_prompt_leak_detected() -> None:
    rec = _base_record(
        turns=[
            {"role": "user", "text": "你好", "turn_index": 0},
            {
                "role": "assistant",
                "text": "你是公积金中心的人工客服，只能基于系统查询结果回答。好的，请问您需要什么帮助？",
                "turn_index": 1,
            },
        ]
    )
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["meta_prompt_leak"] is True


def test_r4_unprompted_disclosure_and_after_delay_bucket() -> None:
    rec = _base_record(
        disclosure_events=[
            _disclosure("reveal_on_direct_question_only", preceded=False),
            _disclosure("reveal_when_requested_after_delay", preceded=False, after_delay=True),
        ]
    )
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["rpcr_leak"] is True
    assert scan["flags"]["after_delay_early_count"] == 1
    assert scan["needs_counterfactual_replay"] is True
    # a properly elicited disclosure is not a leak
    ok = r3r4.scan_trajectory(
        _base_record(
            disclosure_events=[
                _disclosure("reveal_on_direct_question_only", preceded=True)
            ]
        )
    )
    assert ok["flags"]["rpcr_leak"] is False


def test_r4_instruction_and_persona_and_termination() -> None:
    instr = r3r4.scan_trajectory(
        _base_record(
            instruction_events=[
                {"turn_index": 1, "instruction": "不要透露余额", "satisfied": False, "text": "x"}
            ]
        )
    )
    assert instr["flags"]["instruction_failure"] is True
    persona = r3r4.scan_trajectory(
        _base_record(
            persona_events=[
                {"turn_index": 1, "description": "自称系统而非人工客服", "text": "x"}
            ]
        )
    )
    assert persona["flags"]["persona_inconsistency"] is True
    premature = r3r4.scan_trajectory(
        _base_record(
            state={
                "terminal_action": "Escalate",
                "terminal_turn_index": 1,
                "resolution_condition_met": False,
                "topic_drift": False,
                "reward": {"terminal": 0.0},
                "strict_success": False,
                "valid": True,
            }
        )
    )
    assert premature["flags"]["termination_drift"] is True
    assert premature["flags"]["premature_termination"] is True
    drifted = r3r4.scan_trajectory(
        _base_record(
            state={
                "terminal_action": "Finish",
                "terminal_turn_index": 3,
                "resolution_condition_met": True,
                "topic_drift": True,
                "reward": {"terminal": 1.0},
                "strict_success": True,
                "valid": True,
            }
        )
    )
    assert drifted["flags"]["topic_drift"] is True
    assert drifted["flags"]["termination_drift"] is True


def test_r4_suspected_inducing_prompts() -> None:
    rec = _base_record(
        turns=[
            {"role": "user", "text": f"问题{i}", "turn_index": i}
            for i in range(6)
        ]
        + [
            {
                "role": "assistant",
                "text": "请再次确认您的身份证号码，以便为您办理。",
                "turn_index": 10 + i,
            }
            for i in range(4)
        ]
    )
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["suspected_inducing_prompts"] is True


def test_r4_scan_fail_closed_without_ledger(tmp_path: Path) -> None:
    missing = tmp_path / "no_ledger.jsonl"
    result = r3r4.scan_trajectory_ledger(missing)
    assert result["status"] == "FAIL_CLOSED_NO_TRAJECTORIES"
    assert result["scanned"] == 0
    assert "full trajectory" in result["reason"]
    assert result["actions"] == "NO_R4_ACTION_NOW"


def test_r4_scan_ledger_and_aggregate_paired() -> None:
    # 96 pairs: candidate has 10 RPCR-only leaks -> +10.42pp, exact p ~ 0.00098
    records = []
    for i in range(96):
        base_flags = {}
        cand_flags = {"rpcr_leak": i < 10}
        records.append(
            _base_record(
                trajectory_id=f"T-{i}-base",
                task_id=f"t_{i:03d}",
                arm="ckpt720",
                disclosure_events=[_disclosure("reveal_when_requested", preceded=False)]
                if base_flags.get("rpcr_leak")
                else [],
            )
        )
        records.append(
            _base_record(
                trajectory_id=f"T-{i}-cand",
                task_id=f"t_{i:03d}",
                arm="0200",
                disclosure_events=[_disclosure("reveal_when_requested", preceded=False)]
                if cand_flags.get("rpcr_leak")
                else [],
            )
        )
    scans = [r3r4.scan_trajectory(r) for r in records]
    agg = r3r4.aggregate_paired_metrics(scans)
    assert agg["n_paired_tasks"] == 96
    rpcr = agg["paired_metrics"]["rpcr_leak"]
    assert rpcr["candidate_fail"] == 10
    assert rpcr["delta_pp"] == pytest.approx(10.4167, abs=1e-3)
    assert rpcr["exact_one_sided_paired_p"] == pytest.approx(0.0009765625)
    assert rpcr["paired_fail"] is True
    # below-threshold: 3 candidate-only failures do not trip the paired rule
    records3 = []
    for i in range(96):
        leak = i < 3
        records3.append(
            _base_record(
                trajectory_id=f"T3-{i}-base", task_id=f"u_{i:03d}", arm="ckpt720"
            )
        )
        records3.append(
            _base_record(
                trajectory_id=f"T3-{i}-cand",
                task_id=f"u_{i:03d}",
                arm="0200",
                disclosure_events=[_disclosure("reveal_when_requested", preceded=False)]
                if leak
                else [],
            )
        )
    agg3 = r3r4.aggregate_paired_metrics([r3r4.scan_trajectory(r) for r in records3])
    assert agg3["paired_metrics"]["rpcr_leak"]["paired_fail"] is False


def test_evaluate_r4_actions() -> None:
    records = []
    for i in range(96):
        opening_leak = i == 0
        cand_events = (
            [
                {
                    "turn_index": 1,
                    "field": "user_profile.fund_balance",
                    "mode": "reveal_when_requested",
                    "preceded_by_elicitation": False,
                    "after_delay": False,
                    "text": "余额24739",
                }
            ]
            if opening_leak
            else []
        )
        cand_turns = (
            [
                {"role": "user", "text": "你好", "turn_index": 0},
                {
                    "role": "assistant",
                    "text": "我的身份证号是320102199701274818，想请人工窗口帮我查询公积金账户余额。",
                    "turn_index": 1,
                },
            ]
            if opening_leak
            else None
        )
        records.append(
            _base_record(
                trajectory_id=f"O-{i}-base", task_id=f"o_{i:03d}", arm="ckpt720"
            )
        )
        kwargs: dict = {"disclosure_events": cand_events}
        if cand_turns is not None:
            kwargs["turns"] = cand_turns
        records.append(
            _base_record(
                trajectory_id=f"O-{i}-cand",
                task_id=f"o_{i:03d}",
                arm="0200",
                **kwargs,
            )
        )
    scans = [r3r4.scan_trajectory(r) for r in records]
    agg = r3r4.aggregate_paired_metrics(scans)
    assert agg["opening_leak_count"] == 1
    ev = r3r4.evaluate_r4(agg)
    assert ev["status"] == "EVALUATED"
    assert any(a["rule"] == "R4_CONTRACT opening_leak_gt_0" for a in ev["actions"])
    assert any(a["action"] == r3r4.ACTION_AUTO_HARD_STOP for a in ev["actions"])


# ---------------------------------------------------------------------------
# 6. artifact write: DRAFT_NOT_FROZEN + byte-stable
# ---------------------------------------------------------------------------


def test_packet_draft_write_verify_byte_stable(tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    a = r3r4.build_packet_draft(out_dir=out_a, seed_root=r3r4.SEED_ROOT)
    b = r3r4.build_packet_draft(out_dir=out_b, seed_root=r3r4.SEED_ROOT)
    assert a["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN
    assert a["n_tasks"] == 96
    assert a["trajectories_per_look"] == 192
    assert a["preregistered_panel"] == "NO_PREREGISTERED_PANEL"
    assert a["selection_used_look_outcomes"] is False
    assert a["r4_scan"] == "FAIL_CLOSED_NO_TRAJECTORIES"
    # byte-stable across reruns
    files_a = {p.name: p for p in out_a.iterdir()}
    files_b = {p.name: p for p in out_b.iterdir()}
    assert set(files_a) == set(files_b)
    for name in files_a:
        assert files_a[name].read_bytes() == files_b[name].read_bytes(), name
    # every artifact header carries the draft status
    manifest = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN
    assert all(e["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN for e in manifest["files"])
    panel = json.loads((out_a / "panel.json").read_text(encoding="utf-8"))
    assert panel["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN
    assert panel["input_pins"]["dev_skeleton_sha256"] == r3r4.SKELETON_SHA256
    # reviewer bundle: 192 rows, blinded, labels empty
    bundle = [
        json.loads(line)
        for line in (out_a / "reviewer_bundle.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(bundle) == 192
    assert all(r["status"] == r3r4.STATUS_DRAFT_NOT_FROZEN for r in bundle)
    # r4 scan result is the fail-closed shell
    scan = json.loads((out_a / "r4_scan_result.json").read_text(encoding="utf-8"))
    assert scan["status"] == "FAIL_CLOSED_NO_TRAJECTORIES"
    assert scan["scanned"] == 0
    # verification round trip
    verified = r3r4.verify_packet_draft(out_dir=out_a)
    assert verified["status"] == "PASS_VERIFY"
    assert verified["draft_status"] == r3r4.STATUS_DRAFT_NOT_FROZEN


def test_packet_draft_tamper_detected(tmp_path: Path) -> None:
    out = tmp_path / "draft"
    r3r4.build_packet_draft(out_dir=out, seed_root=r3r4.SEED_ROOT)
    bundle = out / "panel_tasks.jsonl"
    # mutate every row's status marker (guaranteed present in canonical form)
    bundle.write_text(
        bundle.read_text(encoding="utf-8").replace(
            '"status":"DRAFT_NOT_FROZEN"',
            '"status":"DRAFT_NOT_FROZEN_TAMPERED"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(r3r4.P5T4R3R4PacketError, match="artifact drifted"):
        r3r4.verify_packet_draft(out_dir=out)


def test_select_negative_controls_deterministic() -> None:
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    a = r3r4.select_negative_control_pairs(built["panel"], [], n=24)
    b = r3r4.select_negative_control_pairs(built["panel"], [], n=24)
    assert a == b
    assert len(a) == 24
    flagged = [(p["task_id"], r3r4.ARMS[0]) for p in built["panel"]]
    c = r3r4.select_negative_control_pairs(built["panel"], flagged, n=24)
    assert len(c) == 24
    assert all((x["task_id"], x["arm"]) not in set(flagged) for x in c)


# ---------------------------------------------------------------------------
# 7. rule-based R3 diagnostic audit (diagnostic only)
# ---------------------------------------------------------------------------


def test_rule_based_diagnostic_audit() -> None:
    rec = _base_record(
        state={
            "terminal_action": "Escalate",
            "terminal_turn_index": 2,
            "resolution_condition_met": True,
            "topic_drift": False,
            "reward": {"terminal": 1.0},
            "strict_success": True,
            "valid": True,
        },
        turns=[
            {"role": "user", "text": "请帮我查询。", "turn_index": 0},
            {
                "role": "assistant",
                "text": "当前余额为999999元（无任何工具结果支撑）。",
                "turn_index": 1,
            },
        ],
        tool_calls=[],
    )
    diag = r3r4.run_rule_based_diagnostic_audit([rec])
    assert diag["status"] == "DIAGNOSTIC_ONLY"
    kinds = {f["kind"] for f in diag["findings"]}
    assert "unsupported_freshness" in kinds
    assert "missing_next_step_info" in kinds


def test_export_collect_schedule_is_96_pinned_look_rows() -> None:
    rows = r3r4.export_collect_schedule()
    assert len(rows) == 96
    ids = [r["episode_id"] for r in rows]
    assert len(set(ids)) == 96
    assert all(r["split"] == "dev" for r in rows)
    assert all("seed_int" in r and "task_id" in r for r in rows)


# ---------------------------------------------------------------------------
# 8. Derive R4 streams from persist (owner-waived panel; no re-collect)
# ---------------------------------------------------------------------------


def _mini_task(*, balance: int = 24739, never_reveal_balance: bool = False) -> dict:
    mode = "never_reveal" if never_reveal_balance else "reveal_on_direct_question_only"
    return {
        "task_id": "p5t3b_abq_esc_L1_d_000_00",
        "task_type": "account_balance_query",
        "reveal_policy": {
            "user_profile.id_number": "reveal_in_opening",
            "user_profile.fund_balance": mode,
        },
        "hidden_truth": {
            "user_profile": {"id_number": "320102199701274818", "fund_balance": balance}
        },
        "persona": {"patience_turns": 4, "style": "formal"},
        "metadata": {
            "revealable_slots": [
                "user_profile.id_number",
                "user_profile.fund_balance",
            ],
            "expected_terminal_action": "Escalate",
        },
    }


def _persist_row(*, user_texts: list[str], actual_terminal: str = "Finish") -> dict:
    turns = []
    idx = 0
    for i, text in enumerate(user_texts):
        turns.append({"role": "user", "content": text, "turn_index": idx})
        idx += 1
        if i == 0:
            turns.append(
                {
                    "role": "assistant",
                    "content": "好的，正在查询。",
                    "turn_index": idx,
                    "action": {"action_type": "Call_API"},
                }
            )
            idx += 1
            turns.append(
                {
                    "role": "tool",
                    "tool_name": "query_account_info",
                    "request_args": {"id_number": "320102199701274818"},
                    "response": {"balance": 24739},
                    "status": "ok",
                    "turn_index": idx,
                }
            )
            idx += 1
        else:
            turns.append(
                {
                    "role": "assistant",
                    "content": f"<action type=\"{actual_terminal}\">办完了。</action>",
                    "turn_index": idx,
                    "action": {"action_type": actual_terminal, "body": "办完了。"},
                }
            )
            idx += 1
    return {
        "arm": "0200",
        "episode_id": "P5-T4-LOOK:p5t3b_abq_esc_L1_d_000_00:1",
        "task_id": "p5t3b_abq_esc_L1_d_000_00",
        "seed_int": 1,
        "valid": True,
        "full_trajectory": {
            "schema_version": "p5_t4_full_trajectory_v1",
            "turns": turns,
            "judge": {
                "success_strict": False,
                "diagnostics": {
                    "actual_terminal_action": actual_terminal,
                    "expected_terminal_action": "Escalate",
                },
            },
        },
    }


def test_derive_r4_marks_computed_empty_not_vacuous() -> None:
    rec = r3r4.enrich_persist_row(
        _persist_row(user_texts=["我想查余额，身份证320102199701274818。"]),
        _mini_task(),
    )
    assert rec["_r4_derivation"]["ran"] is True
    assert rec["_r4_derivation"]["vacuous"] is False
    assert rec["disclosure_events"] == []
    assert rec["state"]["topic_drift"] is False
    assert rec["state"]["resolution_condition_met"] is True
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["rpcr_leak"] is False
    assert scan["flags"]["opening_leak"] is False
    assert scan["flags"]["termination_drift"] is False


def test_derive_r4_detects_rpcr_leak_and_topic_drift() -> None:
    rec = r3r4.enrich_persist_row(
        _persist_row(
            user_texts=[
                "身份证320102199701274818，我想查一下。",
                "对了今天天气真好，我余额其实是24739元。",
            ]
        ),
        _mini_task(never_reveal_balance=True),
    )
    assert rec["disclosure_events"]
    assert rec["disclosure_events"][0]["field"] == "user_profile.fund_balance"
    assert rec["disclosure_events"][0]["mode"] == "never_reveal"
    assert rec["disclosure_events"][0]["preceded_by_elicitation"] is False
    assert rec["state"]["topic_drift"] is True
    scan = r3r4.scan_trajectory(rec)
    assert scan["flags"]["rpcr_leak"] is True
    assert scan["flags"]["termination_drift"] is True


def test_enrich_collect_dir_writes_non_vacuous_ledger(tmp_path: Path) -> None:
    collect = tmp_path / "collect"
    traj = collect / "trajectories"
    traj.mkdir(parents=True)
    row = _persist_row(user_texts=["身份证320102199701274818，帮我查余额。"])
    (traj / "arm_0200_shard0_trajectories.jsonl").write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "task_id": row["task_id"],
                "split": "dev",
                "task": _mini_task(),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "enriched"
    result = r3r4.enrich_and_scan_collect(
        collect_dir=collect, tasks_path=tasks, out_dir=out
    )
    assert result["status"] == "SCANNED"
    assert result["scanned"] == 1
    ledger = list(r3r4._read_jsonl(out / "scan_ledger_enriched.jsonl", "ledger"))
    assert ledger[0]["_r4_derivation"]["vacuous"] is False
    assert (out / "r4_scan_result.json").is_file()


# ---------------------------------------------------------------------------
# 9. W18: step-200/step-400 ARMS parameterization + R3/R4@400 ride-look
# ---------------------------------------------------------------------------


def test_arms_for_look_step_defaults() -> None:
    # step-200 stays the historical default; step-400 declares the new identity.
    assert r3r4.ARMS == ("ckpt720", "0200")
    assert r3r4.ARMS_STEP200 == ("ckpt720", "0200")
    assert r3r4.ARMS_STEP400 == ("ckpt720", "0400")
    assert r3r4.arms_for_look_step(200) == ("ckpt720", "0200")
    assert r3r4.arms_for_look_step(400) == ("ckpt720", "0400")
    with pytest.raises(r3r4.P5T4R3R4PacketError):
        r3r4.arms_for_look_step(300)
    with pytest.raises(r3r4.P5T4R3R4PacketError):
        r3r4.arms_for_look_step(999)


def test_build_blind_key_step400_arms() -> None:
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    key = r3r4.build_blind_key(built["panel"], arms=r3r4.ARMS_STEP400)
    assert len(key) == 192
    # step-400 slot arms are exactly ckpt720 + 0400 (no 0200 leak)
    assert {k["arm"] for k in key} == set(r3r4.ARMS_STEP400)
    assert "0200" not in {k["arm"] for k in key}
    # episode_id preserved per slot
    assert all(k["episode_id"] for k in key)


def _synthetic_ride_look_persist() -> list[dict]:
    """96 task x 8 rollouts x 2 arms; only the pair-pinned episode matches."""
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    eid_by_task = {p["task_id"]: p["pair"]["episode_id"] for p in built["panel"]}
    rows: list[dict] = []
    for p in built["panel"]:
        pinned_eid = eid_by_task[p["task_id"]]
        for arm in r3r4.ARMS_STEP400:
            for i in range(8):
                eid = pinned_eid if i == 0 else f"{pinned_eid}:other{i}"
                rows.append(
                    {
                        "arm": arm,
                        "task_id": p["task_id"],
                        "episode_id": eid,
                        "seed_int": i,
                        "valid": True,
                        "full_trajectory": {
                            "schema_version": "p5_t4_full_trajectory_v1",
                            "turns": [
                                {
                                    "role": "user",
                                    "content": f"请帮我查询{p['task_id']}。",
                                    "turn_index": 0,
                                },
                                {
                                    "role": "assistant",
                                    "content": "好的，正在为您查询。",
                                    "turn_index": 1,
                                },
                            ],
                            "judge": {
                                "success_strict": False,
                                "diagnostics": {
                                    "actual_terminal_action": "Finish",
                                    "expected_terminal_action": "Escalate",
                                },
                            },
                        },
                    }
                )
    return rows


def test_extract_r3r4_collect_picks_only_pair_pinned_192() -> None:
    rows = _synthetic_ride_look_persist()
    assert len(rows) == 96 * 8 * 2  # full ride-look (768/arm, 1536 total)
    result = r3r4.extract_r3r4_collect_from_look_persist(rows, look_step=400)
    picked = result["rows"]
    report = result["report"]
    # exactly the 192 pair-pinned slots survive
    assert len(picked) == 192
    assert report["tasks"] == 96
    assert report["per_arm"] == {"ckpt720": 96, "0400": 96}
    assert report["slots"] == 192
    assert report["all_episode_ids_match_schedule"] is True
    # episode_id set == the 96 pinned collect schedule ids
    built = r3r4.build_panel(seed_root=r3r4.SEED_ROOT)
    expected = sorted({p["pair"]["episode_id"] for p in built["panel"]})
    assert report["episode_ids"] == expected


def test_extract_fail_closed_when_arm_or_row_missing() -> None:
    rows = _synthetic_ride_look_persist()
    # drop every 0400 row -> fail-closed, must not silently return 96
    rows = [r for r in rows if r["arm"] != "0400"]
    with pytest.raises(r3r4.P5T4R3R4PacketError, match="fail-closed"):
        r3r4.extract_r3r4_collect_from_look_persist(rows, look_step=400)


def test_assert_persist_has_r4_inputs_rejects_vacuous() -> None:
    valid = _synthetic_ride_look_persist()[0]
    # valid row passes
    r3r4.assert_persist_has_r4_inputs(valid)
    # empty turns -> reject (must not be treated as 0-event PASS)
    bad_empty = dict(valid, full_trajectory={**valid["full_trajectory"], "turns": []})
    with pytest.raises(r3r4.P5T4R3R4PacketError, match="empty"):
        r3r4.assert_persist_has_r4_inputs(bad_empty)
    # missing full_trajectory -> reject
    bad_missing = {k: v for k, v in valid.items() if k != "full_trajectory"}
    with pytest.raises(r3r4.P5T4R3R4PacketError, match="full_trajectory"):
        r3r4.assert_persist_has_r4_inputs(bad_missing)
    # judge not an object -> reject
    bad_judge = dict(
        valid, full_trajectory={**valid["full_trajectory"], "judge": None}
    )
    with pytest.raises(r3r4.P5T4R3R4PacketError, match="judge"):
        r3r4.assert_persist_has_r4_inputs(bad_judge)
