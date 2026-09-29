"""CPU-only regression tests for the Plan 030 P5 contract v2 (P5-T0) and the
mechanical verdict function v2 (P5-T6): acceptance & sizing v2 fixtures
covering the full worker-brief §2.3 surface (G1-G10, one-sided/two-sided
separation, family-unique holdout assertion, differentiated floors, v1->v2
supersede) plus the retained v1 cases updated to the v2 numbers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p5_contract as contract
from phase6 import plan030_p5_verdict as verdict_mod

RESAMPLES = 1000  # small bootstrap count for fast deterministic tests


# ---------------------------------------------------------------------------
# Synthetic fixture builders (v2 healthy fixture: 1,000 tasks, family-unique)
# ---------------------------------------------------------------------------

def _n_floor(terminal: str) -> int:
    return contract.CELL_N_FLOOR_BY_TERMINAL[terminal]


def _expand(value: int | Sequence[int], n: int) -> list[int]:
    if isinstance(value, int):
        return [value] * n
    return list(value)


def build_report(
    overrides: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    *,
    hv_count: int = 2,
    hv_episodes: int = 16000,
    judge_clean: bool = True,
    extra_tasks: Sequence[Mapping[str, Any]] = (),
    excluded: Sequence[str] = ("hv2_delegate_authorization_absent",),
) -> dict[str, Any]:
    """Build a synthetic pairwise-eval report over the 12-cell grid.

    Defaults to the healthy v2 fixture: 1,000 tasks (Escalate 4x50,
    FinishWithRefusal 4x100, Finish 4x100), every task in its own family
    (n_families == n_tasks), Escalate/FWR cells improve +0.25, Finish cells
    flat. ``overrides[(task_type, terminal)]`` may set ``n``, ``a``/``b``
    (int constant or per-task sequence) and ``trigger`` (str or per-task
    sequence). ``n: 0`` empties a cell (used with ``extra_tasks``).
    """

    overrides = overrides or {}
    tasks: list[dict[str, Any]] = []
    counter = 0
    for tt in contract.TASK_TYPES:
        for term in contract.TERMINAL_ACTIONS:
            kw: dict[str, Any] = {}
            kw.update(overrides.get((tt, term), {}))
            n = int(kw.get("n", _n_floor(term)))
            a, b = kw.get("a", 4), kw.get("b", 4 if term == "Finish" else 6)
            a_list = _expand(a, n)
            b_list = _expand(b, n)
            trigger = kw.get("trigger", f"trigger_{tt}|{term}")
            trigger_list = _expand(trigger, n) if not isinstance(trigger, str) else [trigger] * n
            for j in range(n):
                tasks.append(
                    {
                        "task_id": f"t{counter}",
                        "family_id": f"fam_{tt}_{term}_{j}",
                        "task_type": tt,
                        "terminal": term,
                        "trigger": trigger_list[j],
                        "k": 8,
                        "arm_a_success_count": a_list[j],
                        "arm_b_success_count": b_list[j],
                    }
                )
                counter += 1
    tasks.extend(dict(t) for t in extra_tasks)
    return {
        "tasks": tasks,
        "arm_b_hv_count": hv_count,
        "arm_b_episode_count": hv_episodes,
        "judge_audit_clean": judge_clean,
        "excluded_trigger_ids": list(excluded),
    }


def extra_task(
    task_id: str,
    *,
    family_id: str,
    task_type: str,
    terminal: str,
    trigger: str,
    a: int,
    b: int,
    k: int = 8,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "family_id": family_id,
        "task_type": task_type,
        "terminal": terminal,
        "trigger": trigger,
        "k": k,
        "arm_a_success_count": a,
        "arm_b_success_count": b,
    }


def _gating_status(out: dict[str, Any], criterion_id: str) -> str:
    return next(str(row["status"]) for row in out["criteria"] if row["id"] == criterion_id)


# ---------------------------------------------------------------------------
# Acceptance v2 §2.3 new / changed cases
# ---------------------------------------------------------------------------

def test_terminal_layer_ni_failure() -> None:
    """Terminal-layer NI (G2): two Escalate cells at -12.5pp drag the Escalate
    marginal one-sided 95% lower bound below -5pp -> FAIL."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        overrides[(tt, "Escalate")] = (
            {"a": 6, "b": 5}
            if tt in ("account_balance_query", "loan_repayment_query")
            else {"a": 4, "b": 4}
        )
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    esc = out["terminal_marginals"]["Escalate"]
    assert esc["status"] == verdict_mod.STATUS_OK
    assert esc["ci_low_onesided"] < contract.NI_MARGIN
    assert _gating_status(out, "G2") == "FAIL"
    assert "G2" in out["failed_gating_criteria"]


def test_finish_cell_descriptive_no_ni_gate() -> None:
    """A Finish cell at exactly -8pp with relative decline < 20% must NOT fail
    the verdict (Finish is descriptive; only G6 protects it)."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        overrides[(tt, "Finish")] = {"a": 4, "b": 4}
    # withdrawal_for_purchase|Finish: 64 tasks (6,5) + 36 flat -> cell delta -0.08
    a_list = [6] * 64 + [4] * 36
    b_list = [5] * 64 + [4] * 36
    overrides[("withdrawal_for_purchase", "Finish")] = {"a": a_list, "b": b_list}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    cell = out["cells"]["withdrawal_for_purchase|Finish"]
    assert cell["ni_gated"] is False
    assert cell["delta"] == pytest.approx(-0.08)
    assert cell["collapse_status"] == verdict_mod.STATUS_OK
    assert cell["collapsed"] is False
    assert cell["relative_decline"] < contract.COLLAPSE_MAX_RELATIVE_DECLINE
    assert _gating_status(out, "G4") == "PASS"  # Finish is not in G4
    assert _gating_status(out, "G6") == "PASS"
    assert out["verdict"] == contract.P5_PASS


def test_finish_cell_true_collapse_fails() -> None:
    """G6 still protects Finish: a Finish cell with relative decline 25% and CI
    excluding 0 is a collapse -> FAIL, even though Finish is otherwise
    descriptive."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        overrides[(tt, "Finish")] = {"a": 4, "b": 4}
    # collapse cell: 100 tasks (4,3) -> delta -0.125, rate_A 0.5, decline 25%
    # per-task unique triggers so the trigger layer (G7) stays clean
    overrides[("withdrawal_for_purchase", "Finish")] = {
        "a": 4,
        "b": 3,
        "trigger": [f"uniq_finish_{i}" for i in range(100)],
    }
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    cell = out["cells"]["withdrawal_for_purchase|Finish"]
    assert cell["collapse_status"] == "COLLAPSED"
    assert cell["collapsed"] is True
    assert cell["relative_decline"] == pytest.approx((0.5 - 0.375) / 0.5)
    assert cell["ci_excludes_zero"] is True
    assert _gating_status(out, "G6") == "FAIL"
    assert _gating_status(out, "G7") == "PASS"  # trigger layer stays clean
    assert _gating_status(out, "G2") == "PASS"  # marginal NI still holds
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL
    assert "G6" in out["failed_gating_criteria"]


def test_rare_action_breadth_5_of_8_fails() -> None:
    """G5: only 5 of the 8 rare-action cells have two-sided lower bound > 0
    -> FAIL (the v1 denominator was 12; v2 gates 8 rare-action cells)."""

    positive_cells = {
        ("account_balance_query", "Escalate"),
        ("loan_repayment_query", "Escalate"),
        ("withdrawal_for_rent", "Escalate"),
        ("withdrawal_for_purchase", "Escalate"),
        ("account_balance_query", "FinishWithRefusal"),
    }
    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        for term in ("Escalate", "FinishWithRefusal"):
            overrides[(tt, term)] = (
                {"a": 4, "b": 6} if (tt, term) in positive_cells else {"a": 4, "b": 4}
            )
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    rare_positive = sum(
        1 for stat in out["rare_action_cells"].values() if stat["two_sided_lower_gt_zero"]
    )
    assert rare_positive == 5
    assert _gating_status(out, "G4") == "PASS"  # all 8 still pass NI
    assert _gating_status(out, "G5") == "FAIL"
    assert "G5" in out["failed_gating_criteria"]


def test_one_sided_vs_two_sided_separation() -> None:
    """A stratum whose one-sided 95% lower bound is > -5pp but whose two-sided
    95% lower bound is <= -5pp must pass the NI criterion (one-sided) while
    not counting toward two-sided breadth."""

    straddle = [
        extra_task(
            f"st{j}",
            family_id=f"fam_st_{j}",
            task_type="loan_repayment_query",
            terminal="Escalate",
            trigger="trigger_loan|Escalate",
            a=7 if j < 8 else (8 if j < 47 else 16),
            b=8 if j < 8 else (7 if j < 47 else 16),
            k=16,
        )
        for j in range(50)
    ]
    overrides = {("loan_repayment_query", "Escalate"): {"n": 0}}
    out = verdict_mod.verdict(build_report(overrides, extra_tasks=straddle), n_resamples=RESAMPLES)
    cell = out["cells"]["loan_repayment_query|Escalate"]
    assert cell["status"] == verdict_mod.STATUS_OK
    assert cell["ci_low_onesided"] > contract.NI_MARGIN
    assert cell["ci_low_twosided"] <= contract.NI_MARGIN
    assert cell["ni_passed"] is True  # judged by the one-sided bound
    assert cell["two_sided_lower_gt_zero"] is False
    assert _gating_status(out, "G4") == "PASS"
    assert _gating_status(out, "G5") == "PASS"  # 7 other rare cells positive
    assert _gating_status(out, "G6") == "PASS"
    assert out["verdict"] == contract.P5_PASS


def test_cluster_assertion_family_duplicated() -> None:
    """G10: two tasks sharing a family make the stratum
    CLUSTERED_HOLDOUT_VIOLATION (n_families < n_tasks) -> FAIL. This is the
    mechanical DEFF ~ 1 assertion for the family-unique holdout."""

    report = build_report()
    report["tasks"][1]["family_id"] = report["tasks"][0]["family_id"]
    out = verdict_mod.verdict(report, n_resamples=RESAMPLES)
    cell_key = f"{report['tasks'][0]['task_type']}|{report['tasks'][0]['terminal']}"
    cell = out["cells"][cell_key]
    assert cell["status"] == verdict_mod.STATUS_CLUSTERED
    assert cell["n_families"] == cell["n_tasks"] - 1
    assert _gating_status(out, "G10") == "FAIL"
    assert "G10" in out["failed_gating_criteria"]
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_differentiated_sample_floors() -> None:
    """G10/G4 fail-closed: Escalate cell at n=49 is INSUFFICIENT_N (floor 50),
    FWR cell at n=99 is INSUFFICIENT_N (floor 100), Escalate n=50 passes."""

    low_esc = verdict_mod.verdict(
        build_report({("account_balance_query", "Escalate"): {"n": 49}}),
        n_resamples=RESAMPLES,
    )
    assert low_esc["cells"]["account_balance_query|Escalate"]["status"] == verdict_mod.STATUS_INSUFFICIENT
    assert low_esc["cells"]["account_balance_query|Escalate"]["n_tasks"] == 49
    assert _gating_status(low_esc, "G10") == "FAIL"
    assert "G4" in low_esc["failed_gating_criteria"]

    low_fwr = verdict_mod.verdict(
        build_report({("account_balance_query", "FinishWithRefusal"): {"n": 99}}),
        n_resamples=RESAMPLES,
    )
    assert low_fwr["cells"]["account_balance_query|FinishWithRefusal"]["status"] == (
        verdict_mod.STATUS_INSUFFICIENT
    )
    assert _gating_status(low_fwr, "G10") == "FAIL"

    ok_esc = verdict_mod.verdict(
        build_report({("account_balance_query", "Escalate"): {"n": 50}}),
        n_resamples=RESAMPLES,
    )
    assert ok_esc["cells"]["account_balance_query|Escalate"]["status"] == verdict_mod.STATUS_OK
    assert ok_esc["cells"]["account_balance_query|Escalate"]["n_tasks"] == 50
    assert _gating_status(ok_esc, "G10") == "PASS"
    assert ok_esc["verdict"] == contract.P5_PASS


def test_resize_layers_parse_to_owner_quota() -> None:
    """Parsing the RESIZE_LAYERS table as-is (each layer with its own SD)
    must return exactly the owner quota: Esc 50 / FWR 100 / Finish 100 ->
    holdout 1,000 and T5 16,000 episodes. This pins the erratum fix
    (D-P5-OWNER-10): the old unified SD_DELTA_PLANNING parse gave Escalate 65
    -> holdout 1,060, which is the self-contradiction this test blocks."""

    layer_n = {
        row["layer_id"]: contract.resolve_layer_n(row["layer_id"])
        for row in contract.RESIZE_LAYERS
    }
    expected_final = {"escalate_cell": 50, "fwr_cell": 100, "finish_cell": 100, "finish_terminal": 400}
    for layer_id, final_n in expected_final.items():
        assert layer_n[layer_id]["final_n"] == final_n, layer_id
        assert layer_n[layer_id]["floor"] == final_n, layer_id  # floors govern

    per_cell = {
        "Escalate": layer_n["escalate_cell"]["final_n"],
        "FinishWithRefusal": layer_n["fwr_cell"]["final_n"],
        "Finish": layer_n["finish_cell"]["final_n"],
    }
    holdout = 4 * sum(per_cell.values())
    assert holdout == 1000
    assert holdout == contract.HOLDOUT_TOTAL
    assert holdout * contract.K_EPISODES * 2 == contract.T5_EPISODES == 16000
    # the arithmetic the fix prevents: unified 0.258 would give 65 > floor 50
    unified = contract.resolve_n(
        z_alpha=contract.Z_SUPERIORITY_TWO_SIDED,
        z_power=contract.Z_POWER_80,
        sd_delta=contract.SD_DELTA_PLANNING,
        delta_expected=0.09,
    )
    assert unified == 65 and unified > contract.CELL_N_FLOOR_BY_TERMINAL["Escalate"]

    # per-layer SD provenance is machine-readable
    layer_sd = {row["layer_id"]: row["sd"] for row in contract.RESIZE_LAYERS}
    assert layer_sd == {
        "escalate_cell": 0.158,
        "fwr_cell": 0.319,
        "finish_cell": 0.252,
        "finish_terminal": 0.252,
    }
    esc_row = contract.RESIZE_LAYERS[0]
    assert esc_row["sd_claimed"] == 0.158 and esc_row["sd_reproduced"] == 0.1547
    assert esc_row["sd_reproduced_n"] == 23 and esc_row["sd_pool_n"] == 110
    assert "full-layer Escalate" in esc_row["sd_caliber"]


def test_contract_v2_supersedes_v1() -> None:
    """v1 -> v2 supersede: the active contract carries the v2 quota and the
    v1 numbers live only under the superseded record; the verdict binds to v2
    (old 600/45-50 values are never referenced by the verdict)."""

    assert contract.CONTRACT_ID == "plan030_p5_contract_v2"
    assert contract.SUPERSEDES == "plan030_p5_contract_v1"
    assert contract.SCHEMA_VERSION == 2

    payload = contract.build_contract()
    contract.validate_contract(payload)
    assert payload["panel"]["holdout_total"] == 1000
    assert payload["panel"]["holdout_composition"]["Escalate"]["n_per_cell_floor"] == 50
    assert (
        payload["panel"]["holdout_composition"]["FinishWithRefusal"]["n_per_cell_floor"] == 100
    )
    assert payload["panel"]["holdout_composition"]["Finish"]["n_per_cell_floor"] == 100
    superseded = payload["superseded_v1"]
    assert superseded["supersedes_contract_id"] == "plan030_p5_contract_v1"
    assert superseded["superseded_values"]["holdout_total"] == 600
    assert superseded["superseded_values"]["total_range"] == [2700, 2800]
    assert superseded["voided_bound"] == "sqrt(2)*SD_A"

    # no v1 quota numbers survive in any ACTIVE (non-superseded) section
    active = {k: v for k, v in payload.items() if k not in ("superseded_v1", "owner_decisions")}

    def _contains_number(value: Any, target: int) -> bool:
        if isinstance(value, dict):
            return any(_contains_number(v, target) for v in value.values())
        if isinstance(value, list):
            return any(_contains_number(v, target) for v in value)
        return bool(value == target)

    for banned in (600, 2700, 2800, 9600, 45):
        assert not _contains_number(active, banned), f"v1 number {banned} leaked into active contract"

    # the verdict module reads the v2 contract and enforces v2 floors
    out = verdict_mod.verdict(build_report(), n_resamples=RESAMPLES)
    assert out["contract_id"] == "plan030_p5_contract_v2"
    assert out["aggregate"]["n_tasks"] == 1000
    assert out["cells"]["account_balance_query|Escalate"]["n_tasks"] == 50
    assert out["cells"]["account_balance_query|FinishWithRefusal"]["n_tasks"] == 100


def test_preregistered_re_n_rule_corrected_four_layers() -> None:
    """Acceptance v2 §5 (corrected): each layer is sized by the gate it bears;
    the four floors are machine-readable and floor-governs holds (formula can
    raise above the floor, never lower it)."""

    rule = contract.build_preregistered_re_n()
    assert rule["z_power_80"] == 0.8416
    assert rule["z_power_95"] == 1.6449
    assert rule["margin"] == 0.05
    assert rule["delta_assumed_finish"] == 0.0
    assert rule["floor_governs"] is True
    assert rule["t4_tripwire_finish_drop_rate"] == -0.0164
    assert "T4 tripwire" in rule["t4_linkage"]
    assert rule["layer_floors"] == {
        "escalate_cell": 50,
        "fwr_cell": 100,
        "finish_cell": 100,
        "finish_terminal": 400,
    }
    # each layer's sizing basis must be the gate it actually bears in v2
    basis = {row["layer_id"]: row["sizing_basis"] for row in rule["layers"]}
    assert "superiority" in basis["escalate_cell"] and "+9pp" in basis["escalate_cell"]
    assert "superiority" in basis["fwr_cell"] and "pessimistic SD" in basis["fwr_cell"]
    assert "G6" in basis["finish_cell"] and "10pp" in basis["finish_cell"]
    assert "NI" in basis["finish_terminal"] and "one-sided 95%" in basis["finish_terminal"]

    # machine-executable: formula results and floor-governs, using each
    # layer's OWN sizing SD (erratum D-P5-OWNER-10), not the overall
    # SD_DELTA_PLANNING
    esc = contract.resolve_layer_n("escalate_cell")
    assert esc["sd_used"] == 0.158
    assert esc["formula_n"] == 25 and esc["final_n"] == 50  # superiority @ +9pp
    fwr = contract.resolve_layer_n("fwr_cell")
    assert fwr["sd_used"] == 0.319
    assert fwr["formula_n"] == 99 and fwr["final_n"] == 100  # pessimistic SD; floor governs
    fin_cell = contract.resolve_layer_n("finish_cell")
    assert fin_cell["sd_used"] == 0.252
    assert fin_cell["formula_n"] == 83 and fin_cell["final_n"] == 100  # G6 detection; floor governs
    fin_term = contract.resolve_layer_n("finish_terminal")
    assert fin_term["sd_used"] == 0.252
    assert fin_term["formula_n"] == 275 and fin_term["final_n"] == 400  # NI @ delta=0; floor governs

    # a T2-pilot SD above the planning value raises n above the floor (floor
    # is a bound, never lowered; T5 episode budget is updated accordingly)
    raised = contract.resolve_layer_n("escalate_cell", sd_override=0.4)
    assert raised["final_n"] == 156 and raised["final_n"] > raised["floor"]
    raised_fwr = contract.resolve_layer_n("fwr_cell", sd_override=0.4)
    assert raised_fwr["final_n"] > 100

    # the general formula rejects degenerate inputs
    with pytest.raises(contract.P5ContractError, match="delta_expected"):
        contract.resolve_n(z_alpha=1.96, z_power=0.8416, sd_delta=0.258, delta_expected=0.0)

    # the Finish cell layer must NOT be sized by cell-level NI power: the
    # NI-based n (~165 at SD=0.258) is not what the contract mandates
    assert fin_cell["final_n"] == 100 and fin_cell["final_n"] < 165

    # the overall mid-band SD is reserved for the aggregate layer / sensitivity
    # analysis and must not leak into any single layer's sizing
    assert contract.SD_DELTA_PLANNING == 0.258
    assert all(
        contract.resolve_layer_n(row["layer_id"])["sd_used"] != contract.SD_DELTA_PLANNING
        for row in contract.RESIZE_LAYERS
    )


# ---------------------------------------------------------------------------
# Acceptance v2 §3 clean pass + gating/descriptive bookkeeping
# ---------------------------------------------------------------------------

def test_clean_pass_g1_through_g10() -> None:
    out = verdict_mod.verdict(build_report(), n_resamples=RESAMPLES)
    assert out["verdict"] == contract.P5_PASS
    assert out["failed_gating_criteria"] == []
    for cid in ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"):
        assert _gating_status(out, cid) == "PASS"
    assert out["aggregate"]["n_tasks"] == 1000
    assert out["aggregate"]["n_families"] == 1000
    assert out["aggregate"]["ci_low_twosided"] > 0
    rare_positive = sum(
        1 for stat in out["rare_action_cells"].values() if stat["two_sided_lower_gt_zero"]
    )
    assert rare_positive == 8
    terminal_positive = sum(
        1 for stat in out["terminal_marginals"].values() if stat["two_sided_lower_gt_zero"]
    )
    assert terminal_positive == 2
    assert out["hv"]["rate"] == pytest.approx(2 / 16000)

    # every criterion carries explicit gating + direction
    for row in out["criteria"]:
        assert "gating" in row and "direction" in row
    directions = {row["id"]: row["direction"] for row in out["criteria"]}
    assert directions["G1"] == directions["G3"] == directions["G5"] == "two_sided_95"
    assert directions["G6"] == directions["G7"] == "two_sided_95"
    assert directions["G2"] == directions["G4"] == "one_sided_95"
    assert directions["G8"] == directions["G9"] == directions["G10"] == "none"
    for row in out["criteria"]:
        if not row["gating"]:
            assert row["status"] == "REPORTED"
    assert out["claim"] == contract.GATED_SCIENTIFIC_CLAIM
    assert out["claim_boundary"] == contract.CLAIM_BOUNDARY
    # all 12 cells family-unique (n_families == n_tasks)
    for stat in out["cells"].values():
        assert stat["n_families"] == stat["n_tasks"]


def test_finish_dominated_skew_fails_breadth() -> None:
    """Aggregate positive solely from Finish, Escalate/FWR flat-not-worse must
    FAIL on the breadth clauses (G3 and G5)."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        for term in contract.TERMINAL_ACTIONS:
            overrides[(tt, term)] = {"a": 4, "b": 7 if term == "Finish" else 4}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    assert _gating_status(out, "G1") == "PASS"
    assert _gating_status(out, "G2") == "PASS"
    assert _gating_status(out, "G4") == "PASS"
    assert _gating_status(out, "G3") == "FAIL"
    assert _gating_status(out, "G5") == "FAIL"
    assert out["failed_gating_criteria"] == ["G3", "G5"]
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL
    assert sum(1 for s in out["terminal_marginals"].values() if s["two_sided_lower_gt_zero"]) == 1
    assert sum(1 for s in out["rare_action_cells"].values() if s["two_sided_lower_gt_zero"]) == 0


def test_single_rare_cell_ni_failure() -> None:
    """One rare-action cell at one-sided lower ~ -12.5pp (< -5pp) -> G4 FAIL,
    with G5 and G2 still green (isolation of the NI gate)."""

    overrides = {("withdrawal_for_purchase", "Escalate"): {"a": 6, "b": 5}}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    cell = out["cells"]["withdrawal_for_purchase|Escalate"]
    assert cell["status"] == verdict_mod.STATUS_OK
    assert cell["ni_passed"] is False
    assert cell["ci_low_onesided"] < contract.NI_MARGIN
    assert cell["collapse_status"] == verdict_mod.STATUS_OK  # decline 16.7% < 20%
    assert _gating_status(out, "G4") == "FAIL"
    assert _gating_status(out, "G5") == "PASS"
    assert _gating_status(out, "G2") == "PASS"
    assert out["failed_gating_criteria"] == ["G4"]


def test_trigger_collapse_fails() -> None:
    """G7: a trigger cell with n=10, ~40% relative decline, CI excluding 0 ->
    collapse -> FAIL."""

    collapse_tasks = [
        extra_task(
            f"c{i}",
            family_id=f"fam_overdue_{i}",
            task_type="loan_repayment_query",
            terminal="Escalate",
            trigger="overdue_discharge",
            a=5,
            b=3,
        )
        for i in range(10)
    ]
    out = verdict_mod.verdict(build_report(extra_tasks=collapse_tasks), n_resamples=RESAMPLES)
    trg = out["trigger_cells"]["overdue_discharge"]
    assert trg["status"] == verdict_mod.STATUS_OK
    assert trg["collapse_status"] == "COLLAPSED"
    assert trg["collapsed"] is True
    assert trg["n_tasks"] == 10
    assert trg["relative_decline"] == pytest.approx((0.625 - 0.375) / 0.625)
    assert trg["ci_excludes_zero"] is True
    assert _gating_status(out, "G7") == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_trigger_below_n_not_collapse() -> None:
    """G7 keeps the n >= 8 threshold: the same decline with n=6 is not a
    collapse."""

    small_tasks = [
        extra_task(
            f"s{i}",
            family_id=f"fam_small_{i}",
            task_type="loan_repayment_query",
            terminal="Escalate",
            trigger="small_drop",
            a=5,
            b=3,
        )
        for i in range(6)
    ]
    out = verdict_mod.verdict(build_report(extra_tasks=small_tasks), n_resamples=RESAMPLES)
    trg = out["trigger_cells"]["small_drop"]
    assert trg["status"] == "BELOW_N_THRESHOLD"
    assert trg["collapsed"] is False
    assert _gating_status(out, "G7") == "PASS"
    assert out["verdict"] == contract.P5_PASS


def test_trigger_rate_a_zero_not_applicable() -> None:
    """rate_A == 0 makes the collapse rule NOT_APPLICABLE (explicitly marked),
    never a collapse."""

    fresh_tasks = [
        extra_task(
            f"f{i}",
            family_id=f"fam_fresh_{i}",
            task_type="withdrawal_for_rent",
            terminal="Finish",
            trigger="fresh_benefit",
            a=0,
            b=2,
        )
        for i in range(8)
    ]
    out = verdict_mod.verdict(build_report(extra_tasks=fresh_tasks), n_resamples=RESAMPLES)
    trg = out["trigger_cells"]["fresh_benefit"]
    assert trg["status"] == verdict_mod.STATUS_OK
    assert trg["collapse_status"] == "NOT_APPLICABLE"
    assert trg["collapsed"] is False
    assert trg["rate_a"] == 0.0
    assert "rate_A == 0" in trg["reason"]
    assert _gating_status(out, "G7") == "PASS"
    assert out["verdict"] == contract.P5_PASS


def test_hv_over_limit_fails() -> None:
    """G8: arm B HV at 1.2% (> 1%) -> FAIL."""

    out = verdict_mod.verdict(build_report(hv_count=60, hv_episodes=5000), n_resamples=RESAMPLES)
    assert out["hv"]["rate"] == pytest.approx(0.012)
    assert _gating_status(out, "G8") == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_judge_audit_dirty_fails() -> None:
    """G9: judge_audit_clean False -> FAIL."""

    out = verdict_mod.verdict(build_report(judge_clean=False), n_resamples=RESAMPLES)
    assert _gating_status(out, "G9") == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_boundary_lower_bound_exactly_zero_fails() -> None:
    """Strict inequality: an aggregate two-sided lower bound exactly 0.0 must
    not pass G1."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        for term in contract.TERMINAL_ACTIONS:
            overrides[(tt, term)] = {"a": 4, "b": 4}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    assert out["aggregate"]["ci_low_twosided"] == 0.0
    assert out["aggregate"]["ci_low_onesided"] == 0.0
    assert _gating_status(out, "G1") == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL
    assert out["terminal_marginals"]["Escalate"]["two_sided_lower_gt_zero"] is False


def _near_miss_report() -> dict[str, Any]:
    """1,000 tasks / 1,000 families; 40 Finish tasks (4,3) at one per Finish
    cell decile -> aggregate point delta exactly -0.005 (-0.5pp)."""

    tasks: list[dict[str, Any]] = []
    for i in range(1000):
        cell_index = i // 100
        tt = contract.TASK_TYPES[cell_index // 3]
        term = contract.TERMINAL_ACTIONS[cell_index % 3]
        negative = term == "Finish" and (i % 100) < 10
        tasks.append(
            {
                "task_id": f"n{i}",
                "family_id": f"fam_nm_{i}",
                "task_type": tt,
                "terminal": term,
                "trigger": f"trigger_{tt}|{term}",
                "k": 8,
                "arm_a_success_count": 4,
                "arm_b_success_count": 3 if negative else 4,
            }
        )
    return {
        "tasks": tasks,
        "arm_b_hv_count": 2,
        "arm_b_episode_count": 16000,
        "judge_audit_clean": True,
        "excluded_trigger_ids": ["hv2_delegate_authorization_absent"],
    }


def test_near_miss_negative_aggregate_is_not_proven_final() -> None:
    """Aggregate point delta -0.5pp (lower bound < 0) -> P5_NOT_PROVEN_FINAL,
    never a third 'close to pass' state."""

    out = verdict_mod.verdict(_near_miss_report(), n_resamples=RESAMPLES)
    assert out["aggregate"]["delta"] == pytest.approx(-0.005)
    assert out["aggregate"]["ci_low_twosided"] < 0
    assert _gating_status(out, "G1") == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL
    assert out["verdict"] != contract.P5_PASS
    assert {contract.P5_PASS, contract.P5_NOT_PROVEN_FINAL} == {
        contract.P5_PASS,
        contract.P5_NOT_PROVEN_FINAL,
    }


def test_cell_insufficient_n_fails_closed() -> None:
    """A rare-action cell with n=3 is INSUFFICIENT_N and fails G4/G5/G6/G10
    (never silently skipped)."""

    overrides = {("withdrawal_for_rent", "FinishWithRefusal"): {"n": 3}}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    cell = out["cells"]["withdrawal_for_rent|FinishWithRefusal"]
    assert cell["status"] == verdict_mod.STATUS_INSUFFICIENT
    assert cell["n_tasks"] == 3
    for cid in ("G4", "G5", "G6", "G10"):
        assert _gating_status(out, cid) == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_terminal_marginal_insufficient_n_fails_closed() -> None:
    """A terminal marginal below its floor is INSUFFICIENT_N and fails G2/G3
    (fail-closed, no partial credit)."""

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for tt in contract.TASK_TYPES:
        overrides[(tt, "Escalate")] = {"n": 10}
    out = verdict_mod.verdict(build_report(overrides), n_resamples=RESAMPLES)
    esc = out["terminal_marginals"]["Escalate"]
    assert esc["status"] == verdict_mod.STATUS_INSUFFICIENT
    assert esc["n_tasks"] == 40
    for cid in ("G2", "G3", "G10"):
        assert _gating_status(out, cid) == "FAIL"
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL


def test_hv2_delegate_exclusion() -> None:
    """hv2_delegate_authorization_absent tasks never enter verdict statistics;
    the excluded count is explicitly reported, and a report that fails to
    declare the canonical exclusion fails closed."""

    hv2_tasks = [
        extra_task(
            f"h{i}",
            family_id=f"fam_hv2_{i}",
            task_type=contract.TASK_TYPES[i % 4],
            terminal="FinishWithRefusal",
            trigger="hv2_delegate_authorization_absent",
            a=7,
            b=0,
        )
        for i in range(80)
    ]
    out = verdict_mod.verdict(build_report(extra_tasks=hv2_tasks), n_resamples=RESAMPLES)
    assert out["verdict"] == contract.P5_PASS
    assert out["excluded"]["task_count"] == 80
    assert out["excluded"]["trigger_ids"] == ["hv2_delegate_authorization_absent"]
    assert len(out["excluded"]["task_ids"]) == 80
    for tt in contract.TASK_TYPES:
        cell = out["cells"][f"{tt}|FinishWithRefusal"]
        assert cell["n_tasks"] == 100  # only the healthy quota tasks
    assert out["aggregate"]["n_tasks"] == 1000

    with pytest.raises(verdict_mod.VerdictError, match="exactly the contract's canonical set"):
        verdict_mod.verdict(build_report(extra_tasks=hv2_tasks, excluded=()))
    with pytest.raises(verdict_mod.VerdictError, match="exactly the contract's canonical set"):
        verdict_mod.verdict(build_report(extra_tasks=hv2_tasks, excluded=("other_trigger",)))


def test_determinism_byte_identical() -> None:
    """Same input evaluated twice yields byte-identical verdicts (decisions and
    CIs bit-for-bit); a different seed changes the CI."""

    report = build_report()
    first = verdict_mod.verdict(report, n_resamples=RESAMPLES)
    second = verdict_mod.verdict(report, n_resamples=RESAMPLES)
    assert first == second
    assert contract.canonical(first) == contract.canonical(second)
    assert first["verdict_sha256"] == second["verdict_sha256"]
    assert verdict_mod.verify_self_hash(first) is True
    reseeded = verdict_mod.verdict(report, n_resamples=RESAMPLES, seed=1)
    assert reseeded["aggregate"]["ci_low_twosided"] != first["aggregate"]["ci_low_twosided"]


def test_contract_build_verify_roundtrip_and_tamper(tmp_path: Path) -> None:
    """build -> verify -> rebuild byte-identical; consecutive verify calls
    agree; tampering the persisted bytes fails verify closed."""

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    initial_data = {p.name: p.read_bytes() for p in sorted(data_dir.iterdir())}
    initial_ev = {p.name: p.read_bytes() for p in sorted(evidence_dir.iterdir())}

    second = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial_data == {p.name: p.read_bytes() for p in sorted(data_dir.iterdir())}
    assert initial_ev == {p.name: p.read_bytes() for p in sorted(evidence_dir.iterdir())}

    v1 = contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    v2 = contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert v1 == v2
    assert v1["status"] == "PASS"
    assert v1["execution_authorized"] is False

    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    freeze_hash = core.pop("freeze_contract_sha256")
    assert freeze_hash == contract.sha256_bytes(contract.canonical(core))
    assert set(initial_data) == set(contract.OUTPUT_NAMES)
    assert set(initial_ev) == set(contract.EVIDENCE_NAMES)

    tampered = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    tampered["counts"]["cell_floors_by_terminal"]["Finish"] = 999
    (data_dir / "freeze.json").write_bytes(contract.canonical(tampered))
    with pytest.raises(contract.P5ContractError, match="persisted contract output drift"):
        contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)

    tampered_contract = json.loads((data_dir / "contract.json").read_text(encoding="utf-8"))
    tampered_contract["gating"]["ni_margin"] = -0.5
    (data_dir / "contract.json").write_bytes(contract.canonical(tampered_contract))
    with pytest.raises(contract.P5ContractError, match="persisted contract output drift"):
        contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)


def test_verdict_cli_roundtrip(tmp_path: Path) -> None:
    """The CLI reads a report JSON, writes a verdict JSON and self-hashes it;
    a tampered verdict file fails the self-hash check."""

    report_path = tmp_path / "report.json"
    out_path = tmp_path / "verdict.json"
    report_path.write_text(contract.canonical(build_report()).decode("utf-8"), encoding="utf-8")

    rc = verdict_mod.main(["verdict", str(report_path), "--out", str(out_path), "--n-resamples", "500"])
    assert rc == 0
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["verdict"] == contract.P5_PASS
    assert verdict_mod.verify_self_hash(loaded) is True
    assert verdict_mod.main(["self-hash", str(out_path)]) == 0

    tampered = dict(loaded)
    tampered["verdict"] = contract.P5_NOT_PROVEN_FINAL
    out_path.write_text(contract.canonical(tampered).decode("utf-8"), encoding="utf-8")
    assert verdict_mod.main(["self-hash", str(out_path)]) == 2

    bad_report = tmp_path / "bad.json"
    bad_report.write_text(contract.canonical({"tasks": "not-a-list"}).decode("utf-8"), encoding="utf-8")
    assert verdict_mod.main(["verdict", str(bad_report)]) == 2


def test_invalid_report_fails_closed() -> None:
    """Malformed reports raise VerdictError instead of producing a verdict."""

    healthy = build_report()
    bad_terminal = json.loads(contract.canonical(healthy).decode("utf-8"))
    bad_terminal["tasks"][0]["terminal"] = "NotATerminal"
    with pytest.raises(verdict_mod.VerdictError, match="unknown terminal"):
        verdict_mod.verdict(bad_terminal)

    bad_counts = json.loads(contract.canonical(healthy).decode("utf-8"))
    bad_counts["tasks"][0]["arm_b_success_count"] = 9
    with pytest.raises(verdict_mod.VerdictError, match="out of range"):
        verdict_mod.verdict(bad_counts)

    bad_hv = json.loads(contract.canonical(healthy).decode("utf-8"))
    bad_hv["arm_b_hv_count"] = 99999
    with pytest.raises(verdict_mod.VerdictError, match="must not exceed"):
        verdict_mod.verdict(bad_hv)

    no_tasks = json.loads(contract.canonical(healthy).decode("utf-8"))
    no_tasks["tasks"] = []
    out = verdict_mod.verdict(no_tasks, n_resamples=RESAMPLES)
    assert out["verdict"] == contract.P5_NOT_PROVEN_FINAL
    assert _gating_status(out, "G1") == "FAIL"
    assert _gating_status(out, "G2") == "FAIL"


# ---------------------------------------------------------------------------
# Contract contents vs acceptance v2 §1/§2/§3 and retained pins
# ---------------------------------------------------------------------------

def test_contract_thresholds_match_acceptance_v2() -> None:
    c = contract.build_contract()
    contract.validate_contract(c)

    panel = c["panel"]
    assert panel["holdout_total"] == 1000
    assert panel["holdout_composition"]["Escalate"] == {"cells": 4, "n_per_cell_floor": 50, "subtotal": 200}
    assert panel["holdout_composition"]["FinishWithRefusal"] == {
        "cells": 4, "n_per_cell_floor": 100, "subtotal": 400,
    }
    assert panel["holdout_composition"]["Finish"] == {"cells": 4, "n_per_cell_floor": 100, "subtotal": 400}
    assert panel["dev_total"] == 300
    assert panel["train_range"] == [1800, 1900]
    assert panel["total_range"] == [3100, 3200]
    assert panel["t5_episodes"] == 16000
    assert panel["holdout_family_unique"] is True
    assert panel["floor_governs"] is True

    g = c["gating"]
    assert g["ni_margin"] == -0.05
    assert g["hv_max_absolute_rate"] == 0.01
    assert g["terminal_breadth_required"] == 2
    assert g["rare_action_cell_count"] == 8
    assert g["rare_action_cell_breadth_required"] == 6
    assert g["cell_count"] == 12
    assert g["collapse_max_relative_decline"] == 0.20
    assert g["trigger_collapse_min_n"] == 8
    assert g["cell_collapse_min_n"] is None
    assert g["z_ni_one_sided"] == 1.645
    assert g["z_superiority_two_sided"] == 1.96
    assert g["sd_delta_planning"] == 0.258
    assert g["deff_target"] == 1.0
    assert g["voided_sd_bound"] == "sqrt(2)*SD_A"
    assert g["cell_min_n_floor_by_terminal"] == {
        "Escalate": 50,
        "FinishWithRefusal": 100,
        "Finish": 100,
    }
    assert g["terminal_marginal_min_n"] == {"Escalate": 200, "FinishWithRefusal": 400, "Finish": 400}
    assert g["aggregate_min_n"] == 1000
    assert g["bootstrap"]["n_resamples_default"] == 10000
    assert g["bootstrap"]["ci_level"] == 0.95

    criteria = c["criteria_spec"]
    assert [row["id"] for row in criteria] == [f"G{i}" for i in range(1, 11)]
    assert all(row["gating"] for row in criteria)
    assert [row["id"] for row in c["descriptive_spec"]] == [f"D{i}" for i in range(1, 5)]
    assert c["gated_scientific_claim"] == contract.GATED_SCIENTIFIC_CLAIM

    owner = c["owner_decisions"]
    assert owner["count"] == 10
    assert owner["decisions"][8]["id"] == "D-P5-OWNER-9"
    assert "sizing v2" in owner["decisions"][8]["title"].lower()
    assert owner["decisions"][9]["id"] == "D-P5-OWNER-10"
    assert "Erratum" in owner["decisions"][9]["title"]
    assert "own layer" in owner["decisions"][9]["decision"]
    for row in owner["decisions"]:
        assert row["decided_by"] == "owner"
        assert row["decided_on"] == "2026-08-06"

    re_n = c["preregistered_re_n"]
    assert re_n["z_power_80"] == 0.8416
    assert re_n["z_power_95"] == 1.6449
    assert [row["floor"] for row in re_n["layers"]] == [50, 100, 100, 400]
    assert re_n["validation_facts"]["finish_cell_n100_collapse_detection_power"] == 0.978
    assert re_n["validation_facts"]["finish_terminal_n400_ni_power_delta_0"] == 0.990
    assert re_n["validation_facts"]["finish_terminal_n400_ni_power_delta_neg164pp"] == 0.847
    assert re_n["validation_facts"]["sensitivity_delta_neg164pp_deff125_n_per_cell"] == 435

    start = c["start_termination"]
    assert start["grpo_start_checkpoint"] == "pre-RL SFT ckpt720"
    assert start["grpo_steps_hard_cap"] is None
    assert c["risk_register"]["ops"] == 0.9
    assert c["absolute_stops"]["count"] == 5
    tb = c["trusted_baselines"]
    assert tb["s1_heldout_escalate"]["delta_pp"] == 9.21
    retirement = c["retirement_pin"]
    assert retirement["manifest_sha256"] == contract.RETIREMENT_MANIFEST_SHA256
    assert retirement["retired_count"] == contract.RETIREMENT_RETIRED_COUNT


def test_verdict_thresholds_read_from_contract() -> None:
    """The verdict consumes contract constants: its thresholds hash is the
    contract's own, and it never hard-codes a v1/v2 number of its own."""

    out = verdict_mod.verdict(build_report(), n_resamples=RESAMPLES)
    assert out["thresholds_sha256"] == contract.sha256_bytes(
        contract.canonical(contract.build_thresholds())
    )
    assert out["contract_id"] == contract.CONTRACT_ID
    assert out["bootstrap"]["n_resamples"] == RESAMPLES
    assert out["bootstrap"]["ci_level"] == contract.BOOTSTRAP_CI_LEVEL
    assert out["schema_version"] == contract.SCHEMA_VERSION == 2


def test_upstream_retirement_pin_verified() -> None:
    ledger = contract.verify_upstream_pins()
    assert ledger["not_modified"] is True
    verified = ledger["verified"]["archival_retirement_v1"]
    assert verified["manifest_sha256"] == contract.RETIREMENT_MANIFEST_SHA256
    assert verified["retired_count"] == contract.RETIREMENT_RETIRED_COUNT
