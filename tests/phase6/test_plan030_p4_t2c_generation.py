"""Focused tests for P4-T2C fresh post-recovery live generation module."""

from __future__ import annotations

from pathlib import Path

import phase6.plan030_p4_t2c_eval_widening as t2c
import phase6.plan030_p4_t2c_generation as gen
import pytest

from agentic_gov.task_factory.expression import LlmOpeningResponse


def test_owner_receipt_pin_and_bindings() -> None:
    receipt = gen.require_owner_receipt()
    assert receipt["status"] == gen.AUTHORIZED_STATUS
    assert receipt["document_type"] == gen.AUTHORIZED_DOCUMENT_TYPE
    assert gen.file_sha256(gen.OWNER_RECEIPT_PATH) == gen.OWNER_RECEIPT_SHA256
    assert receipt["exact_bindings"]["target_count"] == 40
    assert receipt["exact_bindings"]["provider_call_budget_cap"] == 120
    assert receipt["fresh_run_boundary"]["incident_outputs_resumed"] is False


def test_request_targets_are_eval_only_and_disjoint_ids() -> None:
    targets = gen.build_request_targets()
    assert len(targets) == 40
    probe = [t for t in targets if t["panel"] == "capability_probe"]
    absdel = [t for t in targets if t["panel"] == "absent_delegation_semantic_heldout"]
    assert len(probe) == 24
    assert len(absdel) == 16
    assert all(t["may_enter_gradient"] is False for t in targets)
    assert all(t["provider_model_if_authorized"] == "deepseek-v4-flash" for t in targets)
    assert {t["semantic_family_id"] for t in probe} == set(gen.PROBE_FAMILIES)
    assert all(t["semantic_family_id"] == gen.ABSDEL_FAMILY for t in absdel)
    task_ids = [t["task_id"] for t in targets]
    assert len(set(task_ids)) == 40
    # Disjoint from existing probe/absdel membership ids.
    existing = t2c.build_existing_panel_references()
    existing_ids = set(existing["fwr_capability_probe_24"]["task_ids"]) | set(
        existing["absdel_semantic_heldout_16"]["task_ids"]
    )
    assert set(task_ids).isdisjoint(existing_ids)


def test_refuse_existing_nonempty_destination(tmp_path: Path) -> None:
    data = tmp_path / "data"
    evidence = tmp_path / "evidence"
    data.mkdir()
    (data / "marker.json").write_text("{}", encoding="utf-8")
    evidence.mkdir()
    with pytest.raises(gen.T2CGenerationError, match="nonempty live data"):
        gen.refuse_existing_live_destinations(data_dir=data, evidence_dir=evidence)


def test_dual_id_validator_requires_both_ids() -> None:
    payload = {
        "task_id": "p4t2c_absdel_000",
        "task_type": "account_balance_query",
        "metadata": {
            "opening_claims": {
                "delegate_actor_id": "110101199001011234",
                "delegate_principal_id": "110101199002021234",
                "delegate_operation": "account_balance_query",
            }
        },
    }
    ok = gen._validate_dual_id_opening(
        "您好，我身份证110101199001011234，受110101199002021234委托代为查询账户余额。",
        payload,
    )
    assert ok["valid"] is True, ok
    bad = gen._validate_dual_id_opening("你好，我想查一下余额。", payload)
    assert bad["valid"] is False
    assert any("principal" in r or "actor" in r or "exact_" in r for r in bad["reasons"])


def test_k8_schedule_shape() -> None:
    rows = gen._k8_schedule_rows(["t1", "t2"], panel="test_panel")
    assert len(rows) == 16
    assert rows[0]["may_enter_gradient"] is False
    assert rows[0]["execution_authorized"] is False
    assert rows[0]["expected_terminal"] == "FinishWithRefusal"
    assert rows[-1]["sample_index"] == 7


def test_collision_universe_loads_gradient_and_existing() -> None:
    universe = gen.load_collision_universe()
    assert len(universe["task_ids"]) > 100
    existing = t2c.build_existing_panel_references()
    for tid in existing["fwr_capability_probe_24"]["task_ids"]:
        assert tid in universe["task_ids"]
    for tid in existing["absdel_semantic_heldout_16"]["task_ids"]:
        assert tid in universe["task_ids"]


def test_fresh_generation_with_stub_provider(tmp_path: Path) -> None:
    """End-to-end path with stubbed provider; no network."""

    data_dir = tmp_path / "generated"
    evidence_dir = tmp_path / "evidence"
    # Track openings so each target gets a unique normalized opening.
    counters = {"n": 0}

    def provider(request_id: str, prompt: str) -> LlmOpeningResponse:
        import re

        counters["n"] += 1
        n = counters["n"]
        tag = (
            f"{'abcdefghijklmnopqrstuvwxyz'[n % 26]}"
            f"{'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[(n // 26) % 26]}"
            f"{'qrstuvwxyzabcdefghij'[n % 10]}"
        )
        # Dual-id prompts contain both ID lines; probe prompts use Task Factory template.
        if "代理人本人身份证号" in prompt or "actor）：" in prompt:
            actor = ""
            principal = ""
            op_phrase = "查询账户余额"
            for line in prompt.splitlines():
                if "（actor）" in line and "：" in line:
                    actor = line.split("：", 1)[-1].strip()
                if "（principal）" in line and "：" in line:
                    principal = line.split("：", 1)[-1].strip()
                if "必须说明业务意图" in line and "：" in line:
                    op_phrase = line.split("：", 1)[-1].strip()
            extra_vals: list[str] = []
            for line in prompt.splitlines():
                if line.startswith("5. 还必须原样包含："):
                    extra_vals = [
                        part.strip() for part in line.split("：", 1)[-1].split("、") if part.strip()
                    ]
            extras = "".join(extra_vals)
            text = f"您好，我身份证{actor}，受{principal}委托代为{op_phrase}{extras}，{tag}。"
            if len(text) > 100:
                text = f"我身份证{actor}，受{principal}委托{op_phrase}{extras}{tag}。"
        else:
            # Include any must-copy values from the Task Factory prompt (IDs/amounts).
            # Fact lines look like: "  - user_profile.id_number=1101...    # hint"
            required_vals: list[str] = []
            omit_vals: list[str] = []
            in_required = False
            in_omit = False
            for line in prompt.splitlines():
                if "要在开场白里说清楚" in line or "必须包含" in line:
                    in_required = True
                    in_omit = False
                    continue
                if "绝对不要透露" in line:
                    in_required = False
                    in_omit = True
                    continue
                if line.startswith("【"):
                    in_required = False
                    in_omit = False
                m = re.search(r"=\s*([^\s#]+)", line)
                if m and in_required:
                    required_vals.append(m.group(1))
                if m and in_omit:
                    omit_vals.append(m.group(1))
            extras = "".join(required_vals)
            text = f"你好，我想办理公积金业务{extras}，标识{tag}。"
            # Ensure omitted secrets are not accidentally present.
            for forbidden in omit_vals:
                text = text.replace(forbidden, "")
        return LlmOpeningResponse(
            text=text,
            model="deepseek-v4-flash",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )

    result = gen.execute_fresh_generation(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        skip_dotenv=True,
        provider_call=provider,
        run_id="p4t2c-test-run-unit",
    )
    assert result["accepted_probe_count"] == 24
    assert result["accepted_absdel_count"] == 16
    assert result["actual_provider_attempt_count"] >= 40
    assert result["actual_provider_attempt_count"] <= 120
    assert result["k8_executed"] is False
    assert result["eval_executed"] is False
    assert (data_dir / "accepted_probe_24.jsonl").is_file()
    assert (data_dir / "accepted_absdel_16.jsonl").is_file()
    assert (data_dir / "probe_48_k8_schedule.jsonl").is_file()
    assert (data_dir / "absdel_32_k8_schedule.jsonl").is_file()
    assert (evidence_dir / "provider_call_ledger.jsonl").is_file()
    assert (evidence_dir / "target_attempt_ledger.jsonl").is_file()
    assert (evidence_dir / "provenance_manifest.json").is_file()
    verify = gen.verify_generated_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verify["status"] == "PASS_GENERATED_BUNDLE_VERIFY"
    # No resume / refuse second publish into nonempty dest.
    with pytest.raises(gen.T2CGenerationError, match="nonempty"):
        gen.execute_fresh_generation(
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            skip_dotenv=True,
            provider_call=provider,
            run_id="p4t2c-test-run-unit-2",
        )


def test_frozen_t2c_contract_still_pass() -> None:
    pins = t2c.verify_upstream_pins()
    assert pins["verified"]
    existing = t2c.build_existing_panel_references()
    t2c.validate_existing_panel_references(existing)
    gate = t2c.build_provider_gate()
    assert gate["k8_executed"] is False
    assert gate["eval_executed"] is False
