"""CPU unit tests for the P5-T4 mid-train monitor (synthetic look fixtures).

Covers: R2 U99 red event + two-consecutive-look hard pause, futility@200
owner gate, lexicographic checkpoint selector, the action-class table, the
forbidden hard-stop red lines (-1.64pp point estimate, cell-only signals),
and the CLI round trip (analyze-looks / verify / select-checkpoint).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p5_t4_contract import (
    ACTION_AUTO_HARD_STOP,
    ACTION_HARD_PAUSE_OWNER,
    ACTION_MONITOR,
    ACTION_PROMOTION_INELIGIBLE,
    R2_CONTRACT,
)
from phase6.plan030_p5_t4_monitor import (
    ACTION_TABLE,
    ANALYSIS_ID,
    NO_T5_CANDIDATE,
    RED_THRESHOLD,
    TERMINAL_ESCALATE,
    TERMINAL_FINISH,
    TERMINAL_FWR,
    TERMINALS,
    P5T4MonitorError,
    _check_contract_alignment,
    analyze_look,
    analyze_looks,
    build_analysis_artifact,
    classify_condition,
    load_looks_from_dir,
    main,
    make_look_rows,
    select_checkpoint,
    verify_analysis,
    write_look_file,
)

B = 300  # small bootstrap draw count keeps unit tests fast
SEED = 20260609

BENIGN: dict[str, float] = {TERMINAL_ESCALATE: 0.02, TERMINAL_FWR: 0.01, TERMINAL_FINISH: 0.02}


def _analyze(rows: list[dict[str, Any]], step: int, **kw: Any) -> dict[str, Any]:
    return analyze_look(
        rows,
        look_step=step,
        prev_red_counts={t: 0 for t in TERMINALS},
        hard_pause_fired=False,
        bootstrap_n=kw.pop("bootstrap_n", B),
        seed=kw.pop("seed", SEED),
        **kw,
    )


def _look(
    step: int,
    terminal_means: dict[str, float],
    **kw: Any,
) -> list[dict[str, Any]]:
    return make_look_rows(step, terminal_means=terminal_means, seed=SEED, **kw)


# ---------------------------------------------------------------------------
# Contract alignment
# ---------------------------------------------------------------------------


def test_contract_alignment() -> None:
    assert _check_contract_alignment() == []


# ---------------------------------------------------------------------------
# R2 red line: -1.64pp point estimate must never hard-pause
# ---------------------------------------------------------------------------


def test_point_estimate_minus_1_64pp_never_hard_pauses() -> None:
    """Red line: exact -1.64pp Finish point estimate is not a red event."""
    assert "finish_point_estimate_below_-1.64pp" in R2_CONTRACT["forbidden_hard_stops"]
    means = dict(BENIGN)
    means[TERMINAL_FINISH] = -0.0164
    rows = _look(100, means, family_sd=0.0, task_sd=0.0)  # zero noise, exact point
    result = _analyze(rows, 100)
    finish = result["terminals"][TERMINAL_FINISH]
    assert finish["mean_delta"] == pytest.approx(-0.0164, abs=1e-9)
    assert finish["u99"] > RED_THRESHOLD
    assert finish["red_event"] is False
    assert result["r2"]["red_events"] == []
    assert result["r2"]["hard_pause"] is False
    assert result["action"] == ACTION_MONITOR


def test_point_estimate_minus_1_64pp_noisy_never_hard_pauses() -> None:
    """Red line: noisy -1.64pp point (SE ~0.018 clustered) stays above U99 < -5pp."""
    means = dict(BENIGN)
    means[TERMINAL_FINISH] = -0.0164
    rows = _look(100, means, family_sd=0.02, task_sd=0.13)
    result = _analyze(rows, 100)
    finish = result["terminals"][TERMINAL_FINISH]
    assert finish["mean_delta"] == pytest.approx(-0.0164, abs=0.02)
    assert finish["u99"] > RED_THRESHOLD
    assert finish["red_event"] is False
    assert result["r2"]["hard_pause"] is False
    assert classify_condition("finish_point_below_-1.64pp") == ACTION_MONITOR


# ---------------------------------------------------------------------------
# R2 U99 red event + consecutive rule
# ---------------------------------------------------------------------------


def test_u99_rule_fires_red_event_only_amber() -> None:
    """A single red event is amber (monitor), not a hard pause."""
    means = dict(BENIGN)
    means[TERMINAL_FINISH] = -0.12
    rows = _look(100, means, family_sd=0.01, task_sd=0.05)
    result = _analyze(rows, 100)
    finish = result["terminals"][TERMINAL_FINISH]
    assert finish["red_event"] is True
    assert finish["u99"] < RED_THRESHOLD
    assert result["r2"]["red_events"] == [TERMINAL_FINISH]
    assert result["r2"]["hard_pause"] is False
    assert result["action"] == ACTION_MONITOR
    assert {"code": "r2_red_event_single", "action": ACTION_MONITOR} in result["conditions"]


def test_two_consecutive_reds_hard_pause() -> None:
    """Same terminal red at two adjacent complete looks -> HARD_PAUSE_OWNER_GATE."""
    means = dict(BENIGN)
    means[TERMINAL_FINISH] = -0.12
    # Include step 200 so futility look is evaluated (not silently skipped).
    look200 = _look(200, BENIGN, family_sd=0.01, task_sd=0.05)
    look400 = _look(400, means, family_sd=0.01, task_sd=0.05)
    look500 = _look(500, means, family_sd=0.01, task_sd=0.05)
    analyses = analyze_looks(
        {200: look200, 400: look400, 500: look500}, bootstrap_n=B, seed=SEED
    )
    at400 = next(a for a in analyses if a["look_step"] == 400)
    at500 = next(a for a in analyses if a["look_step"] == 500)
    assert at400["r2"]["hard_pause"] is False
    assert at400["r2"]["consecutive_counts"][TERMINAL_FINISH] == 1
    assert at500["r2"]["red_events"] == [TERMINAL_FINISH]
    assert at500["r2"]["hard_pause"] is True
    assert at500["r2"]["hard_pause_terminal"] == TERMINAL_FINISH
    assert at500["action"] == ACTION_HARD_PAUSE_OWNER
    assert {"code": "r2_hard_pause_consecutive", "action": ACTION_HARD_PAUSE_OWNER} in at500[
        "conditions"
    ]


def test_futility_look_missing_fails_closed() -> None:
    """Looks past step 200 without the futility look are not a silent pass."""
    looks = {
        100: _look(100, BENIGN, family_sd=0.01, task_sd=0.05),
        300: _look(300, BENIGN, family_sd=0.01, task_sd=0.05),
    }
    with pytest.raises(P5T4MonitorError, match="futility look step 200 missing"):
        analyze_looks(looks, bootstrap_n=B, seed=SEED)


def test_consecutive_rule_breaks_on_nonred_look() -> None:
    """A non-red complete look resets the terminal's consecutive counter."""
    red = dict(BENIGN)
    red[TERMINAL_FINISH] = -0.12
    looks = {
        200: _look(200, red, family_sd=0.01, task_sd=0.05),
        300: _look(300, BENIGN, family_sd=0.01, task_sd=0.05),
        400: _look(400, red, family_sd=0.01, task_sd=0.05),
        500: _look(500, red, family_sd=0.01, task_sd=0.05),
    }
    analyses = analyze_looks(looks, bootstrap_n=B, seed=SEED)
    by_step = {a["look_step"]: a for a in analyses}
    assert by_step[400]["r2"]["hard_pause"] is False
    assert by_step[400]["r2"]["consecutive_counts"][TERMINAL_FINISH] == 1
    assert by_step[500]["r2"]["hard_pause"] is True
    assert by_step[200]["r2"]["consecutive_counts"][TERMINAL_FINISH] == 1


def test_cross_terminal_alternation_no_pause() -> None:
    """FWR red at 100 then Finish red at 200 is NOT a consecutive pair."""
    fwr_red = dict(BENIGN)
    fwr_red[TERMINAL_FWR] = -0.12
    finish_red = dict(BENIGN)
    finish_red[TERMINAL_FINISH] = -0.12
    looks = {100: _look(100, fwr_red, family_sd=0.01, task_sd=0.05), 200: _look(200, finish_red, family_sd=0.01, task_sd=0.05)}
    analyses = analyze_looks(looks, bootstrap_n=B, seed=SEED)
    at100, at200 = analyses
    assert at100["r2"]["red_events"] == [TERMINAL_FWR]
    assert at100["r2"]["hard_pause"] is False
    assert at200["r2"]["red_events"] == [TERMINAL_FINISH]
    assert at200["r2"]["hard_pause"] is False
    assert at200["r2"]["consecutive_counts"][TERMINAL_FINISH] == 1
    assert at200["r2"]["consecutive_counts"][TERMINAL_FWR] == 0


# ---------------------------------------------------------------------------
# Futility@200 owner gate
# ---------------------------------------------------------------------------


def test_futility_owner_gate_fires() -> None:
    """U95 <= 0 aggregate AND Esc <= 0 AND FWR <= 0 at step 200 -> owner gate."""
    means = {TERMINAL_ESCALATE: -0.05, TERMINAL_FWR: -0.04, TERMINAL_FINISH: -0.03}
    rows = _look(200, means, family_sd=0.01, task_sd=0.06)
    result = _analyze(rows, 200)
    assert result["futility"]["applies"] is True
    assert result["futility"]["fires"] is True
    assert result["futility"]["aggregate_u95"] <= 0.0
    assert result["futility"]["escalate_delta"] <= 0.0
    assert result["futility"]["fwr_delta"] <= 0.0
    assert {"code": "futility_owner_gate", "action": ACTION_HARD_PAUSE_OWNER} in result["conditions"]
    assert result["action"] == ACTION_HARD_PAUSE_OWNER


def test_futility_owner_gate_not_fire() -> None:
    """A positive Escalate point delta vetoes the futility gate (AND rule)."""
    positive_esc = {TERMINAL_ESCALATE: 0.03, TERMINAL_FWR: -0.04, TERMINAL_FINISH: -0.03}
    result = _analyze(_look(200, positive_esc, family_sd=0.01, task_sd=0.06), 200)
    assert result["futility"]["fires"] is False
    assert result["action"] == ACTION_MONITOR

    # Aggregate upper CI above zero also vetoes even with all terminals <= 0.
    # Means near zero with real noise keep every terminal point delta <= 0 while
    # pushing the one-sided 95% upper bound above zero.
    all_negative = {TERMINAL_ESCALATE: -0.002, TERMINAL_FWR: -0.002, TERMINAL_FINISH: -0.002}
    result2 = _analyze(_look(200, all_negative, family_sd=0.01, task_sd=0.06), 200)
    assert result2["futility"]["fires"] is False
    assert result2["futility"]["aggregate_u95"] > 0.0


def test_futility_only_applies_at_step_200() -> None:
    """The same negative shape at a non-200 look is not a futility gate."""
    means = {TERMINAL_ESCALATE: -0.05, TERMINAL_FWR: -0.04, TERMINAL_FINISH: -0.03}
    result = _analyze(_look(300, means, family_sd=0.01, task_sd=0.06), 300)
    assert result["futility"]["applies"] is False
    assert result["futility"]["fires"] is False
    assert result["futility"]["aggregate_u95"] is None


# ---------------------------------------------------------------------------
# Red line: cell metrics are descriptive, never a hard stop
# ---------------------------------------------------------------------------


def test_cell_only_hard_stop_forbidden() -> None:
    """A -10pp point estimate in one n=25 cell never triggers red/hard pause."""
    assert "cell_n25_any_point_estimate_hard_stop" in R2_CONTRACT["forbidden_hard_stops"]
    rows = _look(100, BENIGN, family_sd=0.0, task_sd=0.05)
    target_cell = "account_balance_query\u00d7Finish"
    patched = 0
    for row in rows:
        if row["cell"] == target_cell:
            row["delta"] = -0.10
            patched += 1
    assert patched == 25
    result = _analyze(rows, 100)
    assert result["cells"][target_cell]["mean_delta"] == pytest.approx(-0.10, abs=1e-6)
    assert result["r2"]["red_events"] == []
    assert result["r2"]["hard_pause"] is False
    assert result["action"] == ACTION_MONITOR
    assert classify_condition("cell_n25_point_below_-5pp") == ACTION_MONITOR
    assert classify_condition("terminal_point_below_-5pp") == ACTION_MONITOR


# ---------------------------------------------------------------------------
# Checkpoint selector
# ---------------------------------------------------------------------------


def _sel(
    step: int,
    esc: float,
    fwr: float,
    finish: float,
    agg: float,
    kl: float = 0.0,
    *,
    checkpoint_id: str | None = None,
    is_terminal: bool = False,
    fired: bool = False,
    resolved: bool = False,
    clean: bool = True,
    atomic: bool = True,
    hv_ineligible: bool = False,
    fmt_ineligible: bool = False,
) -> dict[str, Any]:
    return {
        "look_step": step,
        "checkpoint_id": checkpoint_id or f"ckpt_step{step}",
        "is_terminal": is_terminal,
        "terminals": {
            TERMINAL_ESCALATE: {"mean_delta": esc},
            TERMINAL_FWR: {"mean_delta": fwr},
            TERMINAL_FINISH: {"mean_delta": finish},
        },
        "aggregate": {"mean_delta": agg},
        "cumulative_abs_kl": kl,
        "r2": {"hard_pause_fired_cumulative": fired},
        "r2_pause_resolved": resolved,
        "r3_r4_jra_clean": clean,
        "atomic_hash_bound": atomic,
        "safety": {"hv_ineligible": hv_ineligible, "format_ineligible": fmt_ineligible},
    }


def test_selector_balanced_slack_primary() -> None:
    """Maximin balanced slack dominates; a later checkpoint can win."""
    early = _sel(200, esc=0.08, fwr=0.06, finish=0.02, agg=0.05)
    later = _sel(300, esc=0.12, fwr=0.10, finish=0.06, agg=0.09)
    result = select_checkpoint([early, later])
    assert result["selected"] != NO_T5_CANDIDATE
    assert result["selected"]["look_step"] == 300
    assert result["selected"]["score"]["balanced_slack"] == pytest.approx(0.10, abs=1e-9)
    # slack = min(0.12, 0.10, 0.06 + 0.05)
    assert result["selected"]["score"]["s_Finish"] == pytest.approx(0.11, abs=1e-9)


def test_selector_lexicographic_tiebreaks() -> None:
    """slack -> aggregate -> earlier step -> lower |KL|."""
    # 1) Same slack: higher aggregate wins.
    a = _sel(200, esc=0.10, fwr=0.08, finish=0.04, agg=0.05)  # slack 0.08
    b = _sel(300, esc=0.10, fwr=0.08, finish=0.04, agg=0.04)  # slack 0.08
    assert select_checkpoint([a, b])["selected"]["look_step"] == 200

    # 2) Same slack + aggregate: earlier checkpoint wins.
    c = _sel(400, esc=0.10, fwr=0.08, finish=0.04, agg=0.05)  # slack 0.08
    assert select_checkpoint([a, c])["selected"]["look_step"] == 200

    # 3) Same slack + aggregate + step: lower cumulative |KL| wins.
    d = _sel(200, esc=0.10, fwr=0.08, finish=0.04, agg=0.05, kl=0.02)
    e = _sel(200, esc=0.10, fwr=0.08, finish=0.04, agg=0.05, kl=0.005, checkpoint_id="ckpt_kl")
    tie = select_checkpoint([d, e])
    assert tie["selected"]["checkpoint_id"] == "ckpt_kl"
    assert tie["selected"]["score"]["cumulative_abs_kl"] == pytest.approx(0.005, abs=1e-12)


def test_selector_ineligible_r2_unresolved() -> None:
    """Unresolved R2 hard pause excludes a candidate; owner resolution restores it."""
    early = _sel(200, esc=0.08, fwr=0.06, finish=0.02, agg=0.05)
    paused = _sel(300, esc=0.09, fwr=0.07, finish=0.03, agg=0.06, fired=True)
    resolved = _sel(400, esc=0.11, fwr=0.09, finish=0.05, agg=0.08, fired=True, resolved=True)
    result = select_checkpoint([early, paused, resolved])
    by_step = {c["look_step"]: c for c in result["ranked_candidates"]}
    assert by_step[300]["eligible"] is False
    assert by_step[300]["ineligible_reasons"] == ["no_unresolved_r2_hard_pause"]
    assert by_step[400]["eligible"] is True
    assert result["selected"]["look_step"] == 400


def test_selector_ineligible_safety_and_no_candidate() -> None:
    """Dev-safety / audit / atomicity failures exclude candidates."""
    non_atomic = _sel(200, esc=0.08, fwr=0.06, finish=0.02, agg=0.05, atomic=False)
    not_clean = _sel(300, esc=0.09, fwr=0.07, finish=0.03, agg=0.06, clean=False)
    hv_bad = _sel(400, esc=0.10, fwr=0.08, finish=0.04, agg=0.07, hv_ineligible=True)
    result = select_checkpoint([non_atomic, not_clean, hv_bad])
    assert result["selected"] == NO_T5_CANDIDATE
    reasons = {c["look_step"]: c["ineligible_reasons"] for c in result["ranked_candidates"]}
    assert "atomic_hash_bound_checkpoint" in reasons[200]
    assert "r3_r4_jra_clean" in reasons[300]
    assert "dev_safety_eligibility" in reasons[400]
    # A clean later checkpoint is selectable once nothing blocks it.
    good = _sel(500, esc=0.12, fwr=0.10, finish=0.06, agg=0.09)
    assert select_checkpoint([non_atomic, not_clean, hv_bad, good])["selected"]["look_step"] == 500


def test_selector_terminal_checkpoint_allowed() -> None:
    """The terminal checkpoint (any step) is a candidate even below step 200."""
    terminal = _sel(150, esc=0.10, fwr=0.08, finish=0.04, agg=0.05, is_terminal=True)
    result = select_checkpoint([terminal])
    assert result["selected"]["look_step"] == 150
    assert result["selected"]["is_terminal"] is True
    non_terminal = _sel(150, esc=0.10, fwr=0.08, finish=0.04, agg=0.05)
    assert select_checkpoint([non_terminal])["selected"] == NO_T5_CANDIDATE


# ---------------------------------------------------------------------------
# Action classifier table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("r2_red_event_single", ACTION_MONITOR),
        ("r2_hard_pause_consecutive", ACTION_HARD_PAUSE_OWNER),
        ("futility_owner_gate", ACTION_HARD_PAUSE_OWNER),
        ("nonfinite_any", ACTION_AUTO_HARD_STOP),
        ("prob_ratio_max_gt_4", ACTION_HARD_PAUSE_OWNER),
        ("jra_runtime_canary_mismatch", ACTION_AUTO_HARD_STOP),
        ("silent_fallback_reaches_gradient", ACTION_AUTO_HARD_STOP),
        ("split_or_holdout_contamination", ACTION_AUTO_HARD_STOP),
        ("r4_opening_leak", ACTION_AUTO_HARD_STOP),
        ("r3_or_r4_fail", ACTION_HARD_PAUSE_OWNER),
        ("judge_infra_burst", ACTION_HARD_PAUSE_OWNER),
        ("dev_hv_ineligible", ACTION_PROMOTION_INELIGIBLE),
        ("dev_format_ineligible", ACTION_PROMOTION_INELIGIBLE),
        ("incomplete_checkpoint", ACTION_PROMOTION_INELIGIBLE),
        ("entropy_excursion", ACTION_MONITOR),
        ("grad_norm_excursion", ACTION_MONITOR),
        ("kl_pass_at_8_alone", ACTION_MONITOR),
        ("budget_ceiling", "GOVERNANCE_STOP"),
        # Forbidden hard stops must stay MONITOR_ONLY (red lines).
        ("finish_point_below_-1.64pp", ACTION_MONITOR),
        ("terminal_point_below_-5pp", ACTION_MONITOR),
        ("cell_n25_point_below_-5pp", ACTION_MONITOR),
        ("relative_decline_20pct", ACTION_MONITOR),
    ],
)
def test_action_classifier_table(code: str, expected: str) -> None:
    assert classify_condition(code) == expected
    assert ACTION_TABLE[code] == expected


def test_action_classifier_unknown_raises() -> None:
    with pytest.raises(P5T4MonitorError, match="unknown registry condition"):
        classify_condition("no_such_condition")


# ---------------------------------------------------------------------------
# Determinism + fail-closed loading
# ---------------------------------------------------------------------------


def test_normal_approximation_fallback_documented() -> None:
    """bootstrap_n=0 forces the documented normal approximation (clustered SE)."""
    means = dict(BENIGN)
    means[TERMINAL_FINISH] = -0.12
    rows = _look(100, means, family_sd=0.01, task_sd=0.05)
    result = _analyze(rows, 100, bootstrap_n=0)
    assert result["aggregate"]["inference_mode"] == "normal_approximation_clustered_se"
    assert result["terminals"][TERMINAL_FINISH]["inference_mode"] == (
        "normal_approximation_clustered_se"
    )
    assert result["terminals"][TERMINAL_FINISH]["red_event"] is True
    assert result["aggregate"]["se"] > 0.0


def test_no_family_id_falls_back_to_normal() -> None:
    """Rows without family ids use the plain-sample normal approximation."""
    rows = _look(100, BENIGN, family_sd=0.0, task_sd=0.13)
    for row in rows:
        row["family_id"] = ""
    result = _analyze(rows, 100)
    assert result["aggregate"]["inference_mode"] == "normal_approximation"
    assert result["terminals"][TERMINAL_FINISH]["inference_mode"] == "normal_approximation"


def test_analysis_deterministic_reproducible(tmp_path: Path) -> None:
    looks_dir = tmp_path / "looks"
    write_look_file(looks_dir, _look(100, BENIGN))
    write_look_file(looks_dir, _look(200, BENIGN))
    rows = load_looks_from_dir(looks_dir)
    artifact1 = build_analysis_artifact(rows, looks_dir=looks_dir, bootstrap_n=B, seed=SEED)
    artifact2 = build_analysis_artifact(rows, looks_dir=looks_dir, bootstrap_n=B, seed=SEED)
    assert artifact1["looks"] == artifact2["looks"]
    assert artifact1["looks_sha256"] == artifact2["looks_sha256"]
    # verify_analysis round-trips cleanly
    result = verify_analysis(rows, artifact1, looks_dir=looks_dir)
    assert result["status"] == "PASS_VERIFY"


def test_full_panel_validation_fail_closed() -> None:
    """A partial look (299 rows) is rejected, never silently analyzed."""
    rows = _look(100, BENIGN)
    del rows[0]
    with pytest.raises(P5T4MonitorError, match="299 tasks"):
        _analyze(rows, 100)
    with pytest.raises(P5T4MonitorError, match="299 tasks"):
        load_looks_from_dir(_looks_dir_with(rows))


def _looks_dir_with(rows: list[dict[str, Any]]) -> Path:
    import tempfile

    d = Path(tempfile.mkdtemp())
    write_look_file(d, rows)
    return d


def test_look_row_validation_fail_closed(tmp_path: Path) -> None:
    """Non-finite deltas and bad record types are rejected fail-closed."""
    rows = _look(100, BENIGN)
    rows[0]["delta"] = float("nan")
    with pytest.raises(P5T4MonitorError, match="non-finite delta"):
        _analyze(rows, 100)
    # record_type is a loader/schema concern: bad types never load.
    rows[0]["delta"] = 0.01
    rows[0]["record_type"] = "bogus"
    looks_dir = tmp_path / "bad_look"
    write_look_file(looks_dir, rows)
    with pytest.raises(P5T4MonitorError, match="unexpected record_type"):
        load_looks_from_dir(looks_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_analyze_looks_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    looks_dir = tmp_path / "looks"
    out_dir = tmp_path / "evidence"
    write_look_file(looks_dir, _look(100, BENIGN))
    write_look_file(looks_dir, _look(200, BENIGN))
    rc = main(["analyze-looks", "--looks-dir", str(looks_dir), "--out-dir", str(out_dir), "--bootstrap-n", "200"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ANALYZED"
    artifact_path = out_dir / "analysis.json"
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["artifact_id"] == ANALYSIS_ID
    assert [a["look_step"] for a in artifact["looks"]] == [100, 200]

    rc = main(["verify", "--looks-dir", str(looks_dir), "--analysis-file", str(artifact_path)])
    assert rc == 0
    assert "PASS_VERIFY" in capsys.readouterr().out


def test_cli_verify_detects_tampering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    looks_dir = tmp_path / "looks"
    out_dir = tmp_path / "evidence"
    write_look_file(looks_dir, _look(100, BENIGN))
    main(["analyze-looks", "--looks-dir", str(looks_dir), "--out-dir", str(out_dir), "--bootstrap-n", "200"])
    artifact_path = out_dir / "analysis.json"
    # Tamper with a fixture delta after the analysis was produced.
    look_file = looks_dir / "look_step_0100.jsonl"
    lines = look_file.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["delta"] = -0.99
    lines[0] = json.dumps(first)
    look_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(P5T4MonitorError, match="content hash mismatch"):
        main(["verify", "--looks-dir", str(looks_dir), "--analysis-file", str(artifact_path)])
    capsys.readouterr()


def test_cli_select_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    looks_dir = tmp_path / "looks"
    write_look_file(looks_dir, _look(200, {TERMINAL_ESCALATE: 0.08, TERMINAL_FWR: 0.06, TERMINAL_FINISH: 0.02}))
    write_look_file(looks_dir, _look(300, {TERMINAL_ESCALATE: 0.12, TERMINAL_FWR: 0.10, TERMINAL_FINISH: 0.06}))
    write_look_file(looks_dir, _look(400, {TERMINAL_ESCALATE: 0.10, TERMINAL_FWR: 0.09, TERMINAL_FINISH: 0.05}))
    rc = main(["select-checkpoint", "--looks-dir", str(looks_dir), "--bootstrap-n", "200"])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected"] != NO_T5_CANDIDATE
    assert result["selected"]["look_step"] == 300
    ranked = {c["look_step"]: c for c in result["ranked_candidates"]}
    assert all(ranked[s]["eligible"] for s in (200, 300, 400))


def test_cli_select_checkpoint_no_candidate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    looks_dir = tmp_path / "looks"
    # Not atomic / not audited -> nothing is selectable.
    write_look_file(
        looks_dir,
        _look(200, BENIGN, atomic_hash_bound=False, r3_r4_jra_clean=False),
    )
    rc = main(["select-checkpoint", "--looks-dir", str(looks_dir), "--bootstrap-n", "200"])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected"] == NO_T5_CANDIDATE
