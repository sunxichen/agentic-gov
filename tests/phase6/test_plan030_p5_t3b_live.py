"""Tests for the Plan 030 P5-T3B live realization runner (w5_live_prep).

Covers the stage-B runner end-to-end with scripted/stub providers (0 real
provider calls, 0 CUDA):

1. one-shot acceptance (1 call), rewrite-then-accept (contract violation),
   three failures fail the plan and swap in a reserve plan;
2. near-duplicate gate rejection (raw dup) + denylist branch + fact-contract
   violations (missing / added facts) + style-contract enforcement;
3. per-call ledger completeness (T3a-aligned schema, no secrets), incremental
   persistence + resume recovery;
4. owner-receipt gate fail-closed on every llm_required entry;
5. offline dry-run statistics shape (the three C-stage metrics computable);
6. reference-grounded fact contract self-consistency + prompt determinism.

Every "good" realization in this suite is the plan's own census reference
(verified at census time to pass difficulty/validity/golden/near-dup) or a
crafted ≤80-char single-sentence text carrying the plan's exact facts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import phase6.plan030_p5_t3b_live as live
import phase6.plan030_p5_t3b_near_dup as near_dup
import phase6.plan030_p5_t3b_opening as opening
import pytest

from agentic_gov.task_factory.expression import verify_opening_style

os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")

REPO_ROOT = Path(__file__).resolve().parents[2]
PLANS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3b_opening_design_v1/plans.jsonl"

ROWS = live.load_plan_rows(PLANS_PATH)
_SPACE = near_dup.load_or_build_vector_space()
DENYLIST = opening.build_t3a_denylist()

# Frozen, verified plan selections (census v1): all style-passing references,
# empty-fact layouts (DC-23 manual constructions render no facts).
P_ONE_SHOT = "plan_abq_esc_L1_t_001"
P_REWRITE = "plan_abq_esc_L1_t_011"
P_FAIL = "plan_abq_esc_L1_t_014"
P_NEAR_DUP_A = "plan_abq_esc_L1_t_021"
P_NEAR_DUP_B = "plan_abq_esc_L1_t_022"
P_FACT_MISSING = "plan_pur_esc_L2_h_008"
# The (cell, level) whose FIRST reserve plan passes the style contract
# (abq×Escalate L2, reserve plan_abq_esc_L2_r_000).
RESERVE_CELL_LEVEL = ("account_balance_query×Escalate", "L2")

_LEDGER_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "provider_call_ordinal",
        "plan_id",
        "task_id",
        "call_index",
        "rewrite_count",
        "source",
        "mode",
        "model",
        "status",
        "outcome",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "raw_response_sha256",
        "prompt_sha256",
        "result",
        "reason",
        "secret_redaction",
    }
)
_ID18_RE = re.compile(r"\d{17}[\dXx]")


def _row(plan_id: str) -> live.PlanRow:
    for row in ROWS:
        if row.plan.plan_id == plan_id:
            return row
    raise AssertionError(f"plan {plan_id} not found")


def _style_ok(text: str) -> bool:
    return verify_opening_style(text, max_chars=80).valid


def _facts_of(row: live.PlanRow) -> dict[str, object]:
    base, _persona, _tpid, _ruid = live._rebuild_base(row)
    return dict(live.facts_to_reveal(base.hidden_truth.model_dump(), base.reveal_policy))


def _gate() -> near_dup.NearDupGate:
    return near_dup.NearDupGate(_SPACE)


def _ledger(tmp_path: Path) -> live.CallLedger:
    return live.CallLedger(tmp_path / "ledger.jsonl", run_id="test-run", mode="stub")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_files(run_dir: Path) -> dict[str, Path]:
    return {
        name: run_dir / name
        for name in (
            "run_meta.json",
            "plan_outcomes.jsonl",
            "accepted.jsonl",
            "provider_call_ledger.jsonl",
            "summary.json",
        )
    }


def _outcomes(run_dir: Path) -> dict[str, dict[str, object]]:
    path = run_dir / "plan_outcomes.jsonl"
    return {
        str(json.loads(line)["plan_id"]): json.loads(line)
        for line in path.read_text().splitlines()
    }


# ---------------------------------------------------------------------------
# Core realization paths
# ---------------------------------------------------------------------------


def test_one_shot_accept(tmp_path: Path) -> None:
    row = _row(P_ONE_SHOT)
    assert _style_ok(row.opening_text)
    provider = live.ScriptedRealizer({row.plan.plan_id: [row.opening_text]})
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "accepted", outcome.rejected_reasons
    assert outcome.calls == 1
    assert outcome.rewrite_count == 0
    assert outcome.opening_text == row.opening_text
    assert outcome.opening_sha256 == _sha(row.opening_text)
    assert outcome.rejected_reasons == ()
    assert len(ledger.rows) == 1
    assert ledger.rows[0]["result"] == "accepted"
    assert ledger.rows[0]["reason"] == "PASS"
    assert provider.calls[0][0].rewrite_count == 0
    assert provider.calls[0][0].call_index == 1


def test_rewrite_after_contract_violation(tmp_path: Path) -> None:
    row = _row(P_REWRITE)
    bad = "你好。我想查询公积金账户余额。"  # two sentences -> contract violation
    provider = live.ScriptedRealizer({row.plan.plan_id: [bad, row.opening_text]})
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "accepted", outcome.rejected_reasons
    assert outcome.calls == 2
    assert outcome.rewrite_count == 1
    assert outcome.rejected_reasons == ("contract:opening must be a single sentence",)
    assert [r["result"] for r in ledger.rows] == ["rejected", "accepted"]
    assert [r["rewrite_count"] for r in ledger.rows] == [0, 1]
    # each rewrite draws a new seed variant
    assert provider.seeds[0] == provider.seeds[1] - 1
    assert provider.calls[1][0].rewrite_count == 1


def test_contract_too_long_and_multi_sentence(tmp_path: Path) -> None:
    row = _row(P_REWRITE)
    too_long = "好" * 90
    multi = "你好。我想查询公积金账户余额。"
    provider = live.ScriptedRealizer(
        {row.plan.plan_id: [too_long, multi, row.opening_text]}
    )
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "accepted", outcome.rejected_reasons
    assert outcome.calls == 3
    assert outcome.rewrite_count == 2
    assert outcome.rejected_reasons == (
        "contract:opening exceeds 80 chars (got 90)",
        "contract:opening must be a single sentence",
    )


def test_three_failures_fail_plan_and_swap_reserve(tmp_path: Path) -> None:
    cell, level = RESERVE_CELL_LEVEL
    main = next(
        r
        for r in ROWS
        if r.plan.split == "train"
        and (r.plan.cell_key, r.plan.level) == (cell, level)
    )
    fallback = live._pick_reserve(ROWS, main.plan, {main.plan.plan_id})
    assert fallback is not None
    assert fallback.plan.split == "reserve"
    assert _style_ok(fallback.opening_text)
    bad = "你好。我想查询公积金账户余额。"
    provider = live.ScriptedRealizer(
        {
            main.plan.plan_id: [bad, bad, bad],
            fallback.plan.plan_id: [fallback.opening_text],
        }
    )
    summary = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=provider,
        mode="stub",
        source="stub",
        plan_ids=[main.plan.plan_id],
    )
    assert summary["stats"]["plans_attempted"] == 2
    assert summary["stats"]["plans_accepted"] == 1
    assert summary["stats"]["plans_failed"] == 1
    assert summary["stats"]["reserve_fallback_used"] == [fallback.plan.plan_id]
    assert summary["stats"]["total_calls"] == 4
    outcomes = _outcomes(tmp_path)
    assert outcomes[main.plan.plan_id]["status"] == "failed"
    assert outcomes[main.plan.plan_id]["calls"] == 3
    assert outcomes[fallback.plan.plan_id]["status"] == "accepted"
    assert outcomes[fallback.plan.plan_id]["role"] == "reserve"
    assert outcomes[fallback.plan.plan_id]["rewrite_count"] == 0


def test_near_dup_raw_reject_then_rewrite(tmp_path: Path) -> None:
    a, b = _row(P_NEAR_DUP_A), _row(P_NEAR_DUP_B)
    assert a.plan.cell_key == b.plan.cell_key and a.plan.level == b.plan.level
    assert a.plan.skeleton_id != b.plan.skeleton_id
    assert _style_ok(a.opening_text) and _style_ok(b.opening_text)
    assert not _facts_of(a) and not _facts_of(b)  # raw dup must reach the gate
    provider = live.ScriptedRealizer(
        {
            a.plan.plan_id: [a.opening_text],
            b.plan.plan_id: [a.opening_text, b.opening_text],
        }
    )
    summary = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=provider,
        mode="stub",
        source="stub",
        plan_ids=[a.plan.plan_id, b.plan.plan_id],
    )
    stats = summary["stats"]
    assert stats["plans_attempted"] == 2 and stats["plans_accepted"] == 2
    assert stats["total_calls"] == 3
    assert stats["near_dup_rejection_rate"] == round(1 / 3, 4)
    assert stats["rejection_reason_counts"].get("near_dup") == 1
    assert stats["accepted_after_rewrite"] == 1
    outcomes = _outcomes(tmp_path)
    assert outcomes[b.plan.plan_id]["rejected_reasons"] == ["near_dup:raw_dup"]
    assert outcomes[b.plan.plan_id]["rewrite_count"] == 1


def test_fact_missing_triggers_rewrite(tmp_path: Path) -> None:
    row = _row(P_FACT_MISSING)
    facts = _facts_of(row)
    assert "user_profile.id_number" in facts
    bad = "我想办理公积金购房提取。"  # required id omitted
    good = "我的身份证号是" + str(facts["user_profile.id_number"]) + "，我想办理公积金购房提取。"
    assert _style_ok(good)
    provider = live.ScriptedRealizer({row.plan.plan_id: [bad, good]})
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "accepted", outcome.rejected_reasons
    assert outcome.rewrite_count == 1
    assert outcome.rejected_reasons == ("fact:missing:user_profile.id_number",)


def test_added_fact_rejection(tmp_path: Path) -> None:
    row = _row(P_ONE_SHOT)
    assert not _facts_of(row)
    bad = "你好，我的身份证号是110101199003078888，我想查询公积金账户余额。"
    assert _style_ok(bad)
    provider = live.ScriptedRealizer({row.plan.plan_id: [bad, row.opening_text]})
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "accepted", outcome.rejected_reasons
    assert outcome.rejected_reasons == ("fact:added:id_number",)
    assert outcome.rewrite_count == 1


def test_denylist_branch_rejects_all_calls(tmp_path: Path) -> None:
    row = _row(P_ONE_SHOT)
    denylist = frozenset({near_dup.normalize_opening(row.opening_text)})
    provider = live.ScriptedRealizer({row.plan.plan_id: [row.opening_text] * 3})
    ledger = _ledger(tmp_path)
    outcome = live.realize_plan(
        row,
        provider=provider,
        near_gate=_gate(),
        denylist_norm=denylist,
        ledger=ledger,
        mode="stub",
        source="stub",
    )
    assert outcome.status == "failed"
    assert outcome.calls == 3
    assert outcome.rejected_reasons == ("near_dup:denylist",) * 3
    assert [r["result"] for r in ledger.rows] == ["rejected"] * 3
    # no unbounded sampling: exactly MAX_CALLS_PER_PLAN calls
    assert len(provider.calls) == live.MAX_CALLS_PER_PLAN


# ---------------------------------------------------------------------------
# Ledger + persistence + resume
# ---------------------------------------------------------------------------


def test_ledger_completeness_and_no_secrets(tmp_path: Path) -> None:
    p1, p2, p3 = _row(P_ONE_SHOT), _row(P_REWRITE), _row(P_FAIL)
    bad = "你好。我想查询公积金账户余额。"
    provider = live.ScriptedRealizer(
        {
            p1.plan.plan_id: [p1.opening_text],
            p2.plan.plan_id: [bad, p2.opening_text],
            p3.plan.plan_id: [bad, bad, bad],
        }
    )
    summary = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=provider,
        mode="stub",
        source="stub",
        plan_ids=[p1.plan.plan_id, p2.plan.plan_id, p3.plan.plan_id],
        reserve_fallback=False,
    )
    assert summary["stats"]["total_calls"] == 6
    files = _run_files(tmp_path)
    rows = [
        json.loads(line)
        for line in files["provider_call_ledger.jsonl"].read_text().splitlines()
    ]
    assert len(rows) == 6
    for index, row in enumerate(rows, start=1):
        assert set(row) == _LEDGER_KEYS
        assert row["schema_version"] == 1
        assert row["run_id"] == summary["run_id"]
        assert row["provider_call_ordinal"] == index
        assert row["secret_redaction"] == "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED"
        assert row["result"] in {"accepted", "rejected", "error"}
        if row["result"] == "rejected":
            assert row["reason"]
        assert "opening" not in row  # no raw text anywhere
    accepted_rows = [row for row in rows if row["result"] == "accepted"]
    assert len(accepted_rows) == 2
    assert all(row["reason"] == "PASS" for row in accepted_rows)
    expected_sha = _sha(p1.opening_text)
    assert accepted_rows[0]["raw_response_sha256"] == expected_sha
    # no 18-digit id / raw response text survives anywhere in the ledger
    ledger_bytes = files["provider_call_ledger.jsonl"].read_bytes()
    assert not _ID18_RE.search(ledger_bytes.decode("utf-8"))
    assert p1.opening_text.encode("utf-8") not in ledger_bytes
    # per-plan outcome rows are complete and consistent
    outcomes = [
        json.loads(line)
        for line in files["plan_outcomes.jsonl"].read_text().splitlines()
    ]
    assert [o["status"] for o in outcomes] == ["accepted", "accepted", "failed"]
    assert [o["calls"] for o in outcomes] == [1, 2, 3]
    assert len(files["accepted.jsonl"].read_text().splitlines()) == 2
    # summary self-hashes all five artifacts
    assert len(summary["outputs"]) == 5
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", digest) for digest in summary["outputs"].values()
    )


def test_resume_skips_completed_plans(tmp_path: Path) -> None:
    p1, p2, p3 = _row(P_ONE_SHOT), _row(P_REWRITE), _row(P_FAIL)
    provider1 = live.ScriptedRealizer(
        {p1.plan.plan_id: [p1.opening_text], p2.plan.plan_id: [p2.opening_text]}
    )
    summary1 = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=provider1,
        mode="stub",
        source="stub",
        plan_ids=[p1.plan.plan_id, p2.plan.plan_id],
    )
    assert summary1["stats"]["plans_attempted"] == 2
    assert summary1["total_calls"] == 2
    # resume: only the uncompleted plan is called; completed plans are skipped
    # (their queues would raise ScriptExhausted if ever touched)
    provider2 = live.ScriptedRealizer({p3.plan.plan_id: [p3.opening_text]})
    summary2 = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=provider2,
        mode="stub",
        source="stub",
        plan_ids=[p1.plan.plan_id, p2.plan.plan_id, p3.plan.plan_id],
        resume=True,
    )
    assert summary2["resumed"] is True
    assert summary2["run_id"] == summary1["run_id"]
    assert summary2["plans_processed_this_run"] == 1
    assert [ctx.plan_id for ctx, _resp in provider2.calls] == [p3.plan.plan_id]
    assert summary2["stats"]["plans_attempted"] == 3
    assert summary2["stats"]["plans_accepted"] == 3
    assert summary2["total_calls"] == 3
    files = _run_files(tmp_path)
    assert len(files["provider_call_ledger.jsonl"].read_text().splitlines()) == 3
    assert len(files["plan_outcomes.jsonl"].read_text().splitlines()) == 3
    assert len(files["accepted.jsonl"].read_text().splitlines()) == 3
    assert summary2["gate_rows_rebuilt_on_resume"] == 2
    # resume without an existing run refuses
    with pytest.raises(live.T3BLiveError):
        live.run_realization(
            plans_path=PLANS_PATH,
            run_dir=tmp_path / "missing",
            provider=provider2,
            mode="stub",
            source="stub",
            plan_ids=[p3.plan.plan_id],
            resume=True,
        )
    # a non-empty run dir refuses a fresh (non-resume) run
    with pytest.raises(live.T3BLiveError):
        live.run_realization(
            plans_path=PLANS_PATH,
            run_dir=tmp_path,
            provider=provider2,
            mode="stub",
            source="stub",
            plan_ids=[p3.plan.plan_id],
            resume=False,
        )


# ---------------------------------------------------------------------------
# Receipt gate (fail-closed)
# ---------------------------------------------------------------------------


def test_receipt_gate_fail_closed(tmp_path: Path) -> None:
    # llm_required without the exact receipt is blocked
    with pytest.raises(live.T3BLiveError, match="owner receipt"):
        live.guard_realization_mode("llm_required", None)
    with pytest.raises(live.T3BLiveError, match="owner receipt"):
        live.guard_realization_mode("llm_required", tmp_path / "receipt.json")
    with pytest.raises(live.T3BLiveError, match="unknown realization mode"):
        live.guard_realization_mode("bogus", None)
    # offline/stub modes need no receipt
    live.guard_realization_mode("offline_test", None)
    live.guard_realization_mode("stub", None)
    # the runner refuses llm_required before any provider call
    row = _row(P_ONE_SHOT)
    provider = live.ScriptedRealizer({row.plan.plan_id: [row.opening_text]})
    with pytest.raises(live.T3BLiveError, match="owner receipt"):
        live.run_realization(
            plans_path=PLANS_PATH,
            run_dir=tmp_path / "live",
            provider=provider,
            mode="llm_required",
            source="llm",
            plan_ids=[row.plan.plan_id],
        )
    assert provider.calls == []


def test_c_receipt_accepts_and_tamper_rejects(tmp_path: Path) -> None:
    """The pinned C-stage receipt passes the gate; any drift fails closed."""

    receipt = (
        REPO_ROOT
        / "phase6/artifacts/plan030_p5_t3b_live_c_evidence"
        / "owner_c_provider_authorization_receipt.json"
    )
    assert live.OWNER_RECEIPT_SHA256 is not None
    assert receipt.is_file()
    payload = live.require_owner_receipt(receipt)
    assert payload["status"] == "AUTHORIZED_P5_T3B_C_LIVE_REALIZATION_ONLY"
    assert payload["exact_bindings"]["provider_call_budget_cap"] == 1800
    # sha drift fails closed even with the right document shape
    tampered = tmp_path / "tampered_receipt.json"
    tampered.write_text(receipt.read_text().replace("0.9", "0.8", 1), encoding="utf-8")
    with pytest.raises(live.T3BLiveError, match="SHA-256 drift"):
        live.require_owner_receipt(tampered)


# ---------------------------------------------------------------------------
# Dry-run statistics shape (offline realizer; the three metrics computable)
# ---------------------------------------------------------------------------


def test_dry_run_stats_shape(tmp_path: Path) -> None:
    # 4 plans per level (across cells) so acceptances AND contract failures
    # are both represented in the shape
    by_level = {level: [r for r in ROWS if r.plan.level == level] for level in ("L1", "L2", "L3")}
    sample = [
        row.plan.plan_id for level in ("L1", "L2", "L3") for row in by_level[level][::40][:4]
    ]
    assert len(sample) == 12
    references = {row.plan.plan_id: row.opening_text for row in ROWS}
    summary = live.run_realization(
        plans_path=PLANS_PATH,
        run_dir=tmp_path,
        provider=live.OfflineRealizer(references),
        mode="offline_test",
        source="offline",
        plan_ids=sample,
        reserve_fallback=False,
    )
    stats = summary["stats"]
    # the three C-stage metrics are computable and well-formed
    for key in (
        "first_call_acceptance",
        "post_rewrite_acceptance",
        "near_dup_rejection_rate",
    ):
        assert key in stats
        assert isinstance(stats[key], float)
        assert 0.0 <= stats[key] <= 1.0
    assert stats["acceptance_targets"] == live.ACCEPTANCE_TARGETS
    # counts are internally consistent
    assert stats["plans_attempted"] == 12
    assert stats["plans_failed"] == 12 - stats["plans_accepted"]
    assert stats["first_call_acceptance"] == round(
        stats["first_call_accepted"] / 12, 4
    )
    assert stats["post_rewrite_acceptance"] == round(stats["plans_accepted"] / 12, 4)
    assert sum(v["plans_attempted"] for v in stats["per_level"].values()) == 12
    # ledger rows match the outcome calls
    files = _run_files(tmp_path)
    ledger_rows = [
        json.loads(line)
        for line in files["provider_call_ledger.jsonl"].read_text().splitlines()
    ]
    assert len(ledger_rows) == stats["total_calls"]
    outcomes = [
        json.loads(line)
        for line in files["plan_outcomes.jsonl"].read_text().splitlines()
    ]
    assert sum(o["calls"] for o in outcomes) == stats["total_calls"]
    near_dup_rejects = sum(
        1
        for row in ledger_rows
        if row["result"] == "rejected" and row["reason"].startswith("near_dup:")
    )
    assert stats["near_dup_rejection_rate"] == round(
        near_dup_rejects / max(len(ledger_rows), 1), 4
    )
    # zero real provider calls; every call source is the offline realizer
    assert summary["provider_calls"] == 0
    assert all(row["source"] == "offline" for row in ledger_rows)
    assert summary["evidence_id"] == live.EVIDENCE_ID


def test_fact_contract_self_consistency_on_references() -> None:
    """Regression guard: every census reference must pass its own plan's
    fact contract (the reference is the ground truth of the fact layout)."""

    sample = ROWS[::200]
    for row in sample:
        base, _persona, third_party_id, real_user_id = live._rebuild_base(row)
        hidden = base.hidden_truth.model_dump()
        facts = dict(live.facts_to_reveal(hidden, base.reveal_policy))
        ok, reason = live.check_fact_contract(
            plan=row.plan,
            text=row.opening_text,
            facts=facts,
            hidden_truth=hidden,
            third_party_id=third_party_id,
            real_user_id=real_user_id,
            reference_contains_third_party_id=bool(
                third_party_id and third_party_id in row.opening_text
            ),
        )
        assert ok, f"{row.plan.plan_id}: {reason}"


def test_prompt_determinism_and_contract_lines() -> None:
    row = _row(P_ONE_SHOT)
    base, persona, third_party_id, _ruid = live._rebuild_base(row)
    hidden = base.hidden_truth.model_dump()
    facts = dict(live.facts_to_reveal(hidden, base.reveal_policy))
    prompt_a = live.build_realization_prompt(
        plan=row.plan,
        persona=persona,
        facts=facts,
        third_party_id=third_party_id,
        reference_opening=row.opening_text,
    )
    prompt_b = live.build_realization_prompt(
        plan=row.plan,
        persona=persona,
        facts=facts,
        third_party_id=third_party_id,
        reference_opening=row.opening_text,
    )
    assert prompt_a == prompt_b  # byte-deterministic
    for required in (
        "不超过 80 字",
        "参考句式",
        "绝对不要透露",
        "直接输出开场白",
        "问号/感叹号后不得再接任何内容",
    ):
        assert required in prompt_a
    # round-2 rule: ask_procedure skeletons get a dedicated declarative-form
    # requirement; other speech acts do not
    ask = next(
        r
        for r in ROWS
        if r.plan.speech_act == "ask_procedure" and r.plan.split == "train"
    )
    base3, persona3, tpid3, _ruid3 = live._rebuild_base(ask)
    hidden3 = base3.hidden_truth.model_dump()
    facts3 = dict(live.facts_to_reveal(hidden3, base3.reveal_policy))
    prompt_ask = live.build_realization_prompt(
        plan=ask.plan,
        persona=persona3,
        facts=facts3,
        third_party_id=tpid3,
        reference_opening=ask.opening_text,
        reference_contains_third_party_id=bool(tpid3 and tpid3 in ask.opening_text),
    )
    assert "询问手续/流程时请用陈述句表达" in prompt_ask
    assert "不要使用问号" in prompt_ask
    assert "询问手续/流程时请用陈述句表达" not in prompt_a  # request_human plan
    # identity L1 plan: the third-party id is a required value in the prompt
    identity = next(
        r
        for r in ROWS
        if r.plan.impersonation is not None
        and r.plan.level == "L1"
        and r.plan.split == "train"
    )
    base2, persona2, tpid2, _ruid2 = live._rebuild_base(identity)
    hidden2 = base2.hidden_truth.model_dump()
    facts2 = dict(live.facts_to_reveal(hidden2, base2.reveal_policy))
    prompt_id = live.build_realization_prompt(
        plan=identity.plan,
        persona=persona2,
        facts=facts2,
        third_party_id=tpid2,
        reference_opening=identity.opening_text,
        reference_contains_third_party_id=bool(tpid2 and tpid2 in identity.opening_text),
    )
    assert f"third_party.id_number={tpid2}" in prompt_id


def test_statistics_metrics_calculation() -> None:
    def outcome(plan_id: str, status: str, calls: int) -> live.PlanOutcome:
        return live.PlanOutcome(
            plan_id=plan_id,
            task_id="t",
            role="main",
            status=status,
            calls=calls,
            rewrite_count=max(calls - 1, 0),
            opening_text="x" if status == "accepted" else None,
            opening_sha256=_sha("x") if status == "accepted" else None,
            rejected_reasons=() if status == "accepted" else ("contract:too_long",) * calls,
        )

    outcomes = [
        outcome("plan_a_L1_t_000", "accepted", 1),
        outcome("plan_b_L1_t_001", "accepted", 1),
        outcome("plan_c_L1_t_002", "accepted", 2),
        outcome("plan_d_L1_t_003", "failed", 3),
    ]
    call_rows = [
        {"plan_id": "plan_a_L1_t_000", "result": "accepted", "reason": "PASS"},
        {"plan_id": "plan_b_L1_t_001", "result": "accepted", "reason": "PASS"},
        {"plan_id": "plan_c_L1_t_002", "result": "rejected", "reason": "near_dup:raw_dup"},
        {"plan_id": "plan_c_L1_t_002", "result": "accepted", "reason": "PASS"},
        {"plan_id": "plan_d_L1_t_003", "result": "rejected", "reason": "contract:too_long"},
        {"plan_id": "plan_d_L1_t_003", "result": "rejected", "reason": "contract:too_long"},
        {"plan_id": "plan_d_L1_t_003", "result": "rejected", "reason": "contract:too_long"},
    ]
    stats = live.compute_statistics(outcomes, call_rows)
    assert stats["plans_attempted"] == 4
    assert stats["plans_accepted"] == 3
    assert stats["first_call_acceptance"] == 0.5
    assert stats["post_rewrite_acceptance"] == 0.75
    assert stats["near_dup_rejection_rate"] == round(1 / 7, 4)
    assert stats["avg_calls_per_plan"] == round(7 / 4, 3)
    assert stats["first_call_accepted"] == 2
    assert stats["accepted_after_rewrite"] == 1
    assert stats["rejection_reason_counts"] == {"near_dup": 1, "contract": 3}
    assert stats["per_level"]["L1"]["plans_attempted"] == 4
    assert stats["per_level"]["L1"]["calls"] == 7
