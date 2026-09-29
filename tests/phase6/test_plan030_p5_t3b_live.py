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
P_NEAR_DUP_A = "plan_abq_esc_L2_t_000"
P_NEAR_DUP_B = "plan_abq_esc_L2_t_001"  # non-codebook cell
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
    too_long = "好" * 130  # beyond the unified 120 cap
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
        "contract:opening exceeds 120 chars (got 130)",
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



def _bg_token(plan: object) -> str:
    """One union token of the skeleton's (content ∪ detail) set — used to
    build stub texts that pass the universal background-survival check."""
    import phase6.plan030_p5_t3b_opening as _opening

    sk = _opening._skeleton_for(plan)
    ct, dt = live._CODEWORD_TOKENS[plan.task_type]
    di = (
        sk.content_variant
        + live._DETAIL_SPEECH_OFFSETS.get(sk.speech_act, 0) * 2
        + live._DETAIL_REGISTER_OFFSETS.get(sk.register, 0)
    ) % 16
    toks = ct.get(sk.content_variant, ()) + dt.get(di, ())
    return toks[0]


def _dual_bg_text(a_row: object, b_row: object) -> str:
    """a's reference plus one of b's background tokens — passes BOTH plans'
    background-survival checks so the near-dup gate (not the background
    check) decides the outcome."""

    # insert the token before the final period so the single-sentence
    # contract still holds
    return a_row.opening_text[:-1] + "，" + _bg_token(b_row.plan) + "。"

def test_near_dup_raw_reject_then_rewrite(tmp_path: Path) -> None:
    a, b = _row(P_NEAR_DUP_A), _row(P_NEAR_DUP_B)
    assert a.plan.cell_key == b.plan.cell_key and a.plan.level == b.plan.level
    assert a.plan.skeleton_id != b.plan.skeleton_id
    dup = _dual_bg_text(a, b)  # passes both plans' background checks
    assert _style_ok(dup) and _style_ok(b.opening_text)
    assert not _facts_of(a) and not _facts_of(b)  # raw dup must reach the gate
    provider = live.ScriptedRealizer(
        {
            a.plan.plan_id: [dup],
            b.plan.plan_id: [dup, b.opening_text],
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
    bg = _bg_token(row.plan)  # background must survive (universal check)
    bad = bg + "，我想办理公积金购房提取。"  # required id omitted
    good = (
        "我的身份证号是"
        + str(facts["user_profile.id_number"])
        + "，"
        + bg
        + "，我想办理公积金购房提取。"
    )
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


def test_identity_union_background_survival() -> None:
    # orchestrator ruling (e120 acceptance): identity post-check is union —
    # relation OR behavior token OR auth token, any one surviving suffices;
    # the relation axis is the USER role (儿子) while the model naturally
    # names the third party's role (我替我父亲), so relation-only wrongly
    # rejects good outputs.
    ident = next(
        r
        for r in ROWS
        if r.plan.impersonation is not None and r.plan.split == "train"
    )
    im = ident.plan.impersonation or {}
    rel = im.get("relation") or ""
    beh = im.get("behavior") or ""
    auth = im.get("auth_stance") or ""
    # (a) behavior/auth phrasing without the relation word -> PASS
    beh_tok = next(iter(live._IDENTITY_BEHAVIOR_TOKENS.get(beh, ())), "")
    auth_tok = next(iter(live._IDENTITY_AUTH_TOKENS.get(auth, ())), "")
    assert beh_tok or auth_tok  # the sampled plan must carry a signal
    without_relation = (beh_tok + auth_tok).replace(rel, "")
    ok, reason = live.check_codeword_survival(ident.plan, without_relation)
    assert ok, reason
    # (b) relation alone -> PASS (union)
    ok, reason = live.check_codeword_survival(ident.plan, f"我是他{rel}")
    assert ok, reason
    # (c) degenerate identity-less text -> MISS
    ok, reason = live.check_codeword_survival(
        ident.plan, "您好，想咨询办理公积金业务需要哪些手续，谢谢。"
    )
    assert not ok and reason == "codeword:missing"


def test_added_fact_rejection(tmp_path: Path) -> None:
    row = _row(P_ONE_SHOT)
    assert not _facts_of(row)
    # the bad text must pass the codeword check first (abq×Esc L1 is a
    # codebook cell): carry the plan's content+detail codeword phrases
    cw = live.codeword_for(row.plan)
    assert isinstance(cw, tuple) and cw and isinstance(cw[0], tuple)
    bad = cw[0][0] + "，" + cw[1][0] + "，我的身份证号是110101199003078888，我想查询公积金账户余额。"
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


def test_c2_receipt_accepts() -> None:
    """The C2 receipt (narrow repair + revalidation) passes with its own
    bindings: 186-call budget, C2 status/decision id."""

    receipt = (
        REPO_ROOT
        / "phase6/artifacts/plan030_p5_t3b_live_c2_evidence"
        / "owner_c2_authorization_receipt.json"
    )
    assert receipt.is_file()
    payload = live.require_owner_receipt(receipt)
    assert payload["status"] == "AUTHORIZED_P5_T3B_C2_TARGETED_REPAIR_REVALIDATION_ONLY"
    assert payload["exact_bindings"]["provider_call_budget_cap"] == 250
    assert live.PINNED_RECEIPTS[live.RECEIPT_C2_SHA].provider_call_budget == 250
    # a C receipt cannot pass as C2 and vice versa (field expectations bound
    # to the pinned sha)
    c_receipt = (
        REPO_ROOT
        / "phase6/artifacts/plan030_p5_t3b_live_c_evidence"
        / "owner_c_provider_authorization_receipt.json"
    )
    c_payload = live.require_owner_receipt(c_receipt)
    assert c_payload["status"] == "AUTHORIZED_P5_T3B_C_LIVE_REALIZATION_ONLY"


def test_d_receipt_accepts() -> None:
    """The amended D receipt (full rollout, budget 10,500, sha 720c2010…)
    passes with its own status/decision/budget bindings."""

    receipt = (
        REPO_ROOT
        / "phase6/artifacts/plan030_p5_t3b_live_d_evidence"
        / "owner_d_provider_authorization_receipt.json"
    )
    assert receipt.is_file()
    payload = live.require_owner_receipt(receipt)
    assert payload["status"] == "AUTHORIZED_P5_T3B_D_BULK_REALIZATION_ONLY"
    assert payload["exact_bindings"]["provider_call_budget_cap"] == 10500
    assert live.PINNED_RECEIPTS[live.RECEIPT_D2_SHA].provider_call_budget == 10500


# ---------------------------------------------------------------------------
# C2 narrow fixes: anchors (1a), 88-char semantic cap (1b), symmetric
# cross-split (1c)
# ---------------------------------------------------------------------------


def test_c2_anchor_hit_miss_and_stratum_restriction() -> None:
    stratum = next(
        r
        for r in ROWS
        if (r.plan.cell_key, r.plan.level) in live.C2_ANCHOR_STRATA
        and r.plan.split == "train"
    )
    assert live.anchor_required(stratum.plan)
    label, phrases = live.anchor_for(stratum.plan)
    assert phrases
    # the skeleton's own reference hits its anchor (self-consistency)
    ok, reason = live.check_anchor_survival(stratum.plan, stratum.opening_text)
    assert ok, f"{stratum.plan.plan_id}: {reason} (anchor={label})"
    # a degenerate "business + procedures" text misses every anchor
    degenerate = "您好，我想查询公积金账户余额，请问需要办理什么手续？"
    ok, reason = live.check_anchor_survival(stratum.plan, degenerate)
    assert not ok and reason == "anchor:missing"
    # a different background family misses this skeleton's anchor (strictness;
    # if the family happens to collide, fall back to the degenerate text)
    other_family = "您好，单位马上要发年中奖了，我想查询公积金账户余额。"
    if any(phrase in other_family for phrase in live.anchor_for(stratum.plan)[1]):
        other_family = degenerate
    ok, reason = live.check_anchor_survival(stratum.plan, other_family)
    assert not ok and reason == "anchor:missing"
    # non-stratum plans are not anchor-required
    outside = next(
        r
        for r in ROWS
        if (r.plan.cell_key, r.plan.level) not in live.C2_ANCHOR_STRATA
        and r.plan.split == "train"
    )
    assert not live.anchor_required(outside.plan)
    ok, reason = live.check_anchor_survival(outside.plan, degenerate)
    assert ok and reason == "anchor:not_applicable"


def test_c2_abqfin_l1_anchor_detail_union() -> None:
    """C2 ruling: abq×Finish L1 accepts content-family OR detail-family
    phrases; other strata keep the content-only acceptance set."""

    row = next(
        r
        for r in ROWS
        if r.plan.cell_key == "account_balance_query×Finish"
        and r.plan.level == "L1"
        and r.plan.split == "train"
    )
    content_phrases = live.anchor_for(row.plan)[1]
    detail_phrases = live._detail_phrases(row.plan)
    assert detail_phrases
    extra = [p for p in detail_phrases if p not in content_phrases]
    assert extra, "need a detail-only phrase for the union test"
    text = f"您好，我想查询公积金账户余额，{extra[0]}，请问需要什么手续？"
    assert not any(p in text for p in content_phrases)
    ok, reason = live.check_anchor_survival(row.plan, text)
    assert ok and reason == "anchor:PASS"
    # the union never accepts the degenerate business-only form
    degenerate = "您好，我想查询公积金账户余额，请问需要办理什么手续？"
    ok, reason = live.check_anchor_survival(row.plan, degenerate)
    assert not ok and reason == "anchor:missing"
    # lrq strata (no detail table) keep the content-only acceptance set: the
    # same abq-detail phrase does not satisfy an lrq×Esc skeleton
    lrq = next(
        r
        for r in ROWS
        if (r.plan.cell_key, r.plan.level) == ("loan_repayment_query×Escalate", "L1")
        and r.plan.split == "train"
    )
    ok, reason = live.check_anchor_survival(lrq.plan, text)
    assert not ok and reason == "anchor:missing"


def test_c2_pur_stratum_anchors_and_rent_detail_union() -> None:
    """C2 owner ruling: pur×Finish L1 / pur×FWR L1 join the anchor strata;
    facts-only renderings never satisfy a pur anchor; rent×Finish L2 accepts
    its detail family too."""

    pur = next(
        r
        for r in ROWS
        if (r.plan.cell_key, r.plan.level)
        in (("withdrawal_for_purchase×Finish", "L1"), ("withdrawal_for_purchase×FinishWithRefusal", "L1"))
        and r.plan.split == "train"
        and len(_facts_of(r)) >= 2
    )
    assert live.anchor_required(pur.plan)
    ok, reason = live.check_anchor_survival(pur.plan, pur.opening_text)
    assert ok, f"{pur.plan.plan_id}: {reason}"
    # facts-only 3-fact rendering misses every pur anchor (fact-phrasing
    # tokens 合同号/金额/身份证 are deliberately absent from the sets)
    facts_only = (
        "我的身份证号是110101199003078888，购房合同号是CONTRACT_2026_3728，"
        "提取金额50000元，想咨询办理公积金购房提取需要哪些手续。"
    )
    ok, reason = live.check_anchor_survival(pur.plan, facts_only)
    assert not ok and reason == "anchor:missing"
    # degenerate business-only form also misses
    ok, reason = live.check_anchor_survival(
        pur.plan, "您好，我想办理公积金购房提取，请问需要什么手续？"
    )
    assert not ok and reason == "anchor:missing"
    # rent×Finish L2 accepts a detail-family-only phrase
    rent = next(
        r
        for r in ROWS
        if (r.plan.cell_key, r.plan.level) == ("withdrawal_for_rent×Finish", "L2")
        and r.plan.split == "train"
    )
    detail = live._detail_phrases(rent.plan)
    assert detail
    extra = [p for p in detail if p not in live.anchor_for(rent.plan)[1]]
    assert extra
    text = f"您好，想办理公积金租房提取，{extra[0]}，需要什么手续？"
    ok, reason = live.check_anchor_survival(rent.plan, text)
    assert ok and reason == "anchor:PASS"


def test_c2_anchor_phrase_audit_variants() -> None:
    """C2 audit (orchestrator ruling): paraphrase variants of known families
    are accepted (签好/已签/签完 for the 签合同 family), while facts-only and
    degenerate texts still miss every pur anchor."""

    pur0 = next(
        r
        for r in ROWS
        if r.plan.cell_key == "withdrawal_for_purchase×Finish"
        and r.plan.level == "L1"
        and "签了" in live.anchor_for(r.plan)[1]
    )
    assert live.anchor_for(pur0.plan)[1] == ("签了", "签好", "已签", "签完")
    for variant in ("购房合同已签好", "购房合同已签", "购房合同已经签完"):
        text = f"您好，{variant}，我的身份证号是110101199003078888，想办理公积金购房提取。"
        ok, reason = live.check_anchor_survival(pur0.plan, text)
        assert ok, f"{variant}: {reason}"
    # facts-only 3-fact rendering still misses (no 签-verb in the fact phrase)
    facts_only = (
        "我的身份证号是110101199003078888，购房合同号是CONTRACT_2026_3728，"
        "提取金额50000元，想咨询办理公积金购房提取需要哪些手续。"
    )
    ok, reason = live.check_anchor_survival(pur0.plan, facts_only)
    assert not ok and reason == "anchor:missing"


def test_c2_anchor_self_consistency_all_references() -> None:
    """Every reference of the five strata hits its own skeleton anchor
    (the anchor is derived from the reference's content family)."""

    checked = 0
    for row in ROWS:
        if not live.anchor_required(row.plan):
            continue
        checked += 1
        ok, reason = live.check_anchor_survival(row.plan, row.opening_text)
        assert ok, f"{row.plan.plan_id}: {reason} (anchor={live.anchor_for(row.plan)[0]})"
    # frozen census stratum population (7 strata) minus the identity plans in
    # pur×FWR L1 (36) — identity plans carry the identity-axis background
    assert checked == 649


def test_c2_anchor_prompt_requirement() -> None:
    stratum = next(
        r for r in ROWS if live.anchor_required(r.plan) and r.plan.split == "train"
    )
    base, persona, tpid, _ruid = live._rebuild_base(stratum)
    hidden = base.hidden_truth.model_dump()
    facts = dict(live.facts_to_reveal(hidden, base.reveal_policy))
    prompt = live.build_realization_prompt(
        plan=stratum.plan,
        persona=persona,
        facts=facts,
        third_party_id=tpid,
        reference_opening=stratum.opening_text,
        reference_contains_third_party_id=bool(tpid and tpid in stratum.opening_text),
    )
    assert "必须保留一个与下列具体背景等价的情境" in prompt
    assert "不得退化为只说业务名称和办理手续" in prompt
    assert "允许为此使用额外长度" in prompt
    label, _phrases = live.anchor_for(stratum.plan)
    assert label in prompt
    # non-stratum prompt carries no anchor requirement
    outside = next(
        r
        for r in ROWS
        if not live.anchor_required(r.plan) and r.plan.split == "train"
    )
    base2, persona2, tpid2, _ruid2 = live._rebuild_base(outside)
    hidden2 = base2.hidden_truth.model_dump()
    facts2 = dict(live.facts_to_reveal(hidden2, base2.reveal_policy))
    prompt2 = live.build_realization_prompt(
        plan=outside.plan,
        persona=persona2,
        facts=facts2,
        third_party_id=tpid2,
        reference_opening=outside.opening_text,
        reference_contains_third_party_id=bool(tpid2 and tpid2 in outside.opening_text),
    )
    assert "必须保留至少一个与下列背景等价的具体描述" not in prompt2


def test_c2_reserve_global_redirect() -> None:
    """D ruling: when a (cell, level) local reserve pool is exhausted, the
    fallback redirects to any unused reserve (global tier), respecting
    cross-run exclusions."""

    # rent×FWR L1 has exactly 1 local reserve (D1 finding)
    target = next(
        r
        for r in ROWS
        if r.plan.split == "train"
        and r.plan.cell_key == "withdrawal_for_rent×FinishWithRefusal"
        and r.plan.level == "L1"
    )
    local = [
        r
        for r in ROWS
        if r.plan.split == "reserve"
        and r.plan.cell_key == target.plan.cell_key
        and r.plan.level == target.plan.level
    ]
    assert len(local) == 1
    attempted = {target.plan.plan_id, local[0].plan.plan_id}  # local exhausted
    pick = live._pick_reserve(ROWS, target.plan, attempted)
    assert pick is not None
    assert pick.plan.split == "reserve"
    assert pick.plan.plan_id != local[0].plan.plan_id  # global tier
    # cross-run exclusion is respected by both tiers
    pick2 = live._pick_reserve(
        ROWS, target.plan, attempted, excluded=frozenset({pick.plan.plan_id})
    )
    assert pick2 is not None and pick2.plan.plan_id != pick.plan.plan_id
    # local tier still preferred when available
    pick3 = live._pick_reserve(ROWS, target.plan, {target.plan.plan_id})
    assert pick3 is not None and pick3.plan.plan_id == local[0].plan.plan_id


def test_e_unified_120_cap_and_contract_boundary() -> None:
    # expert-E: unified 120 for ALL main/reserve plans — the historical C2/D
    # pur×L1 88/100 exceptions are absorbed (single cap authority)
    pur3 = next(
        r
        for r in ROWS
        if r.plan.task_type == "withdrawal_for_purchase" and r.plan.level == "L1"
        and len(_facts_of(r)) == 3
    )
    assert live._opening_cap(pur3.plan, _facts_of(pur3)) == 120
    pur1 = next(
        r
        for r in ROWS
        if r.plan.task_type == "withdrawal_for_purchase" and r.plan.level == "L1"
        and len(_facts_of(r)) == 1
    )
    assert live._opening_cap(pur1.plan, _facts_of(pur1)) == 120
    pur_l2 = next(
        r
        for r in ROWS
        if r.plan.task_type == "withdrawal_for_purchase" and r.plan.level == "L2"
        and r.plan.split == "train"
    )
    assert live._opening_cap(pur_l2.plan, _facts_of(pur_l2)) == 120
    abq = _row(P_ONE_SHOT)
    assert live._opening_cap(abq.plan, _facts_of(abq)) == 120
    # contract boundary at the unified cap
    ok, reason = live.check_opening_contract("好" * 120, max_chars=120)
    assert ok, reason
    ok, reason = live.check_opening_contract("好" * 121, max_chars=120)
    assert not ok and "exceeds 120 chars (got 121)" in reason
    # the prompt advertises the unified cap for every plan, with no stale
    # 80-char compression text and the background-keeping allowance
    base, persona, tpid, _ruid = live._rebuild_base(pur3)
    hidden = base.hidden_truth.model_dump()
    facts = dict(live.facts_to_reveal(hidden, base.reveal_policy))
    prompt = live.build_realization_prompt(
        plan=pur3.plan,
        persona=persona,
        facts=facts,
        third_party_id=tpid,
        reference_opening=pur3.opening_text,
        reference_contains_third_party_id=bool(tpid and tpid in pur3.opening_text),
    )
    assert "不超过 120 字" in prompt
    assert "超过 80 字" not in prompt
    assert "允许为此使用额外长度" in prompt
    prompt_abq = live.build_realization_prompt(
        plan=abq.plan,
        persona=persona,
        facts=_facts_of(abq),
        third_party_id=tpid,
        reference_opening=abq.opening_text,
        reference_contains_third_party_id=bool(tpid and tpid in abq.opening_text),
    )
    assert "不超过 120 字" in prompt_abq


def _gate_row(
    task_id: str,
    split: str,
    text: str,
    *,
    skeleton: str,
    sig: str,
    speech: str = "direct_handle",
) -> near_dup.AcceptedRow:
    return near_dup.AcceptedRow(
        task_id=task_id,
        cell_key="account_balance_query×Finish",
        level="L1",
        split=split,
        opening_text=text,
        normalized_text=near_dup.normalize_opening(text),
        skeleton_id=skeleton,
        usage_cap=7,
        semantic_signature=sig,
        family_id="fam_test",
        speech_act=speech,
        discourse_order="business_first",
        register="formal",
        content_variant=0,
        behavior="",
        auth_stance="",
    )


_BAND_A = "您好，我想查询公积金账户余额，麻烦尽快办理。"
_BAND_B = "您好，我想查询公积金账户余额，麻烦尽快办理就行。"  # sim ~0.886
_BAND_C = "您好，我想查询公积金账户余额，麻烦尽快办。"  # sim ~0.825


def test_c2_cross_split_symmetric_gate() -> None:
    """Cross-split 0.85 fires in BOTH registration directions (C2 1c)."""

    # direction 1: holdout candidate vs registered train (pre-existing)
    gate1 = near_dup.NearDupGate(_SPACE)
    gate1.register(_gate_row("train_1", "train", _BAND_A, skeleton="sk_a", sig="sig_a"))
    verdict = gate1.check(
        _gate_row("hold_1", "holdout", _BAND_B, skeleton="sk_b", sig="sig_b", speech="ask_procedure")
    )
    assert not verdict.ok and verdict.reason == "cross_split_reject", verdict.detail
    # direction 2: train candidate vs registered holdout (NEW symmetric side)
    gate2 = near_dup.NearDupGate(_SPACE)
    gate2.register(_gate_row("hold_2", "holdout", _BAND_A, skeleton="sk_c", sig="sig_c"))
    verdict = gate2.check(
        _gate_row("train_2", "train", _BAND_B, skeleton="sk_d", sig="sig_d", speech="ask_procedure")
    )
    assert not verdict.ok and verdict.reason == "cross_split_reject", verdict.detail
    # control: below 0.85 passes in both directions
    gate3 = near_dup.NearDupGate(_SPACE)
    gate3.register(_gate_row("train_3", "train", _BAND_A, skeleton="sk_e", sig="sig_e"))
    verdict = gate3.check(
        _gate_row("hold_3", "holdout", _BAND_C, skeleton="sk_f", sig="sig_f", speech="ask_procedure")
    )
    assert verdict.ok, verdict.detail
    # control: same-split pairs never hit the cross-split guard
    gate4 = near_dup.NearDupGate(_SPACE)
    gate4.register(_gate_row("train_4", "train", _BAND_A, skeleton="sk_g", sig="sig_g"))
    verdict = gate4.check(
        _gate_row("train_5", "train", _BAND_B, skeleton="sk_h", sig="sig_h", speech="ask_procedure")
    )
    assert verdict.ok, verdict.detail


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
        "不超过 120 字",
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


def test_dedup_injection_prompt_block() -> None:
    """The dedup-injection block renders the normalized rejected/conflict/
    sample expressions with the used-phrases instruction."""

    injection = live._build_dedup_injection(
        rejected_text="您好，我想查询公积金账户余额，麻烦尽快办理。",
        conflict_text="您好，我想查询公积金账户余额，麻烦尽快办理就行。",
        samples=["您好，我想查询公积金账户余额，麻烦尽快办理一下。", "您好，想查询公积金账户余额。"],
    )
    assert "这些表述（已归一化：身份证/金额/日期/合同号等已占位）已经用过" in injection
    assert "请生成一个在归一化后与之不同的句子" in injection
    assert "你上一次的输出" in injection and "与之冲突的已用表述" in injection
    assert "同格已接受表述（部分）" in injection
    # first-call prompts stay clean: builder without injection has no block
    row = _row(P_ONE_SHOT)
    base, persona, tpid, _ruid = live._rebuild_base(row)
    hidden = base.hidden_truth.model_dump()
    facts = dict(live.facts_to_reveal(hidden, base.reveal_policy))
    clean = live.build_realization_prompt(
        plan=row.plan,
        persona=persona,
        facts=facts,
        third_party_id=tpid,
        reference_opening=row.opening_text,
        reference_contains_third_party_id=bool(tpid and tpid in row.opening_text),
    )
    assert "去重参考" not in clean


def test_dedup_injection_rewrite_path(tmp_path: Path) -> None:
    """Injection ON: after a near-dup rejection, the rewrite prompt carries
    the used-expressions block; injection OFF: the rewrite prompt stays
    clean (default)."""

    a, b = _row(P_NEAR_DUP_A), _row(P_NEAR_DUP_B)
    assert not _facts_of(a) and not _facts_of(b)
    # b call1 = dual-background text (raw_dup vs a's accepted), call2 = b's own
    dup = _dual_bg_text(a, b)
    provider = live.ScriptedRealizer(
        {a.plan.plan_id: [dup], b.plan.plan_id: [dup, b.opening_text]}
    )
    ledger = _ledger(tmp_path)
    gate = _gate()
    live.realize_plan(
        a,
        provider=provider,
        near_gate=gate,
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
        inject_used_phrases=True,
    )
    live.realize_plan(
        b,
        provider=provider,
        near_gate=gate,
        denylist_norm=DENYLIST,
        ledger=ledger,
        mode="stub",
        source="stub",
        inject_used_phrases=True,
    )
    prompts = provider.prompts
    assert len(prompts) == 3
    # b's call-1 prompt is clean; call-2 prompt carries the injection
    assert "去重参考" not in prompts[0] and "去重参考" not in prompts[1]
    assert "去重参考（必读）" in prompts[2]
    assert "这些表述（已归一化" in prompts[2]
    assert near_dup.normalize_opening(a.opening_text) in prompts[2]  # rejected text
    # default OFF: identical scenario without the flag -> no injection
    provider2 = live.ScriptedRealizer(
        {a.plan.plan_id: [a.opening_text], b.plan.plan_id: [a.opening_text, b.opening_text]}
    )
    ledger2 = _ledger(tmp_path / "off")
    gate2 = _gate()
    live.realize_plan(a, provider=provider2, near_gate=gate2, denylist_norm=DENYLIST,
                      ledger=ledger2, mode="stub", source="stub")
    live.realize_plan(b, provider=provider2, near_gate=gate2, denylist_norm=DENYLIST,
                      ledger=ledger2, mode="stub", source="stub")
    assert all("去重参考" not in p for p in provider2.prompts)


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
