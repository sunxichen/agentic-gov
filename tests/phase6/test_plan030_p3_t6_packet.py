"""CPU-only governance tests for Plan 030 P3-T6 packet construction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6 import plan030_p3_t6_common as common
from phase6 import plan030_p3_t6_executor as executor
from phase6 import plan030_p3_t6_freeze as freeze
from phase6 import plan030_p3_t6_report as report

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "phase6/data/plan030_p3_t6_packet_v1"
EVIDENCE = REPO / "phase6/artifacts/plan030_p3_t6_evidence"
PACKET = REPO / "phase6/cuda-packets/PLAN030-P3-GPUA-FWRP"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    data = tmp_path_factory.mktemp("p3t6_data")
    evidence = tmp_path_factory.mktemp("p3t6_evidence")
    freeze.write_bundle(data_dir=data, evidence_dir=evidence)
    return {"data": data, "evidence": evidence}


def test_upstream_pins_match_accepted_hashes() -> None:
    pins = freeze._assert_upstream_immutable()
    assert pins["t3_accepted_trajectories"] == common.T3_ACCEPTED_TRAJECTORIES_SHA256
    assert pins["t4_membership"] == common.T4_MEMBERSHIP_SHA256
    assert pins["t5c_accepted_task_freeze"] == common.T5C_ACCEPTED_TASK_FREEZE_SHA256
    assert pins["hard_val_prime_panel"] == common.HARD_VAL_PRIME_PANEL_SHA256
    assert pins["p2_closure"] == common.P2_CLOSURE_SHA256


def test_composition_exact_288_and_lr_epoch_contract(built: dict[str, Path]) -> None:
    rows = freeze.read_jsonl(built["data"] / "training_composition_288.jsonl")
    assert len(rows) == 288
    assert sum(1 for r in rows if r["block"] == "fwr_patch") == 144
    assert sum(1 for r in rows if r["block"] == "retention") == 144
    assert [r["sample_order_index"] for r in rows] == list(range(288))
    meta = freeze.read_json(built["data"] / "training_composition_meta.json")
    assert meta["row_count"] == 288
    assert meta["learning_rate"] == 5e-6
    assert meta["num_epochs"] == 1
    assert meta["learning_rate"] <= common.LEARNING_RATE_MAX
    lora = freeze.read_json(built["data"] / "lora_training_config.json")
    assert lora["hyperparameters"]["num_train_epochs"] == 1
    assert lora["hyperparameters"]["learning_rate"] <= 5e-6
    assert lora["execution_authorized"] is False


def test_family_share_and_retention_terminals(built: dict[str, Path]) -> None:
    rows = freeze.read_jsonl(built["data"] / "training_composition_288.jsonl")
    fwr = [r for r in rows if r["block"] == "fwr_patch"]
    from collections import Counter

    fam = Counter(r["semantic_family_id"] for r in fwr)
    assert fam == {"contract_not_filed": 48, "cooldown": 48, "no_active_loan": 48}
    for count in fam.values():
        assert count / 288 <= 0.30
    ret = [r for r in rows if r["block"] == "retention"]
    term = Counter(r["terminal"] for r in ret)
    assert term == {"Finish": 96, "Escalate": 48}


def test_reuse_audit_verdicts_and_ceiling(built: dict[str, Path]) -> None:
    audit = freeze.read_json(built["data"] / "reuse_audit.json")
    assert audit["panels"]["corrected_capability_probe"]["verdict"] == "REUSE"
    assert audit["panels"]["hard_val_v1_prime"]["verdict"] == "REFRESH"
    assert audit["panels"]["surface_diagnostic_12"]["verdict"] == "REFRESH"
    assert audit["panels"]["absent_delegation_16"]["verdict"] == "REFRESH"
    assert audit["episode_ceiling_decision"]["new_episode_ceiling"] == 3520
    assert audit["episode_ceiling_decision"]["max_ceiling_if_probe_reuse_failed"] == 3776
    assert (
        audit["current_corrected_probe_policy_identity"] == common.P2_CORRECTED_LIVE_POLICY_IDENTITY
    )


def test_schedule_counts_and_surface_label(built: dict[str, Path]) -> None:
    schedules = {
        p.stem.replace("_k8_schedule", ""): freeze.read_jsonl(p)
        for p in (built["data"] / "schedules").glob("*_k8_schedule.jsonl")
    }
    assert len(schedules["c15_fwrp_probe"]) == 256
    assert len(schedules["c15_fwrp_hardval"]) == 1408
    assert len(schedules["c15_fwrp_surface"]) == 96
    assert len(schedules["c15_fwrp_absent"]) == 128
    assert len(schedules["c15_hardval"]) == 1408
    assert len(schedules["c15_surface"]) == 96
    assert len(schedules["c15_absent"]) == 128
    assert "c15_probe" not in schedules  # REUSE → no new C15 probe schedule
    total_new = sum(len(v) for v in schedules.values())
    assert total_new == 3520
    for row in schedules["c15_fwrp_surface"] + schedules["c15_surface"]:
        assert row["measurement_label"] == common.SURFACE_DIAGNOSTIC_LABEL
        assert row["may_enter_gradient"] is False
    for row in schedules["c15_fwrp_absent"] + schedules["c15_absent"]:
        assert row["may_enter_gradient"] is False
        assert row["semantic_family_id"] == "hv2_delegate_authorization_absent"


def test_eval_gradient_disjoint(built: dict[str, Path]) -> None:
    proof = freeze.read_json(built["data"] / "eval_gradient_disjoint_proof.json")
    assert proof["status"] == "PASS_DISJOINT"
    assert all(v == 0 for v in proof["intersections"].values())


def test_byte_identical_rebuild(built: dict[str, Path]) -> None:
    result = freeze.verify_deterministic_rebuild(data_dir=built["data"])
    assert result["status"] == "PASS_BYTE_IDENTICAL"


def test_immutability_after_build() -> None:
    before = {
        "t3": common.file_sha256(common.T3_DIR / "accepted_trajectories.jsonl"),
        "t4": common.file_sha256(common.T4_DIR / "membership.jsonl"),
        "t5c": common.file_sha256(common.T5C_DIR / "accepted_task_freeze.json"),
        "p2": common.file_sha256(common.P2_CLOSURE_PATH),
    }
    freeze.build_bundle()
    after = {
        "t3": common.file_sha256(common.T3_DIR / "accepted_trajectories.jsonl"),
        "t4": common.file_sha256(common.T4_DIR / "membership.jsonl"),
        "t5c": common.file_sha256(common.T5C_DIR / "accepted_task_freeze.json"),
        "p2": common.file_sha256(common.P2_CLOSURE_PATH),
    }
    assert before == after
    assert before["t3"] == common.T3_ACCEPTED_TRAJECTORIES_SHA256


def test_packet_inventory_and_sha() -> None:
    assert (PACKET / "task_packet.md").is_file()
    assert (PACKET / "launch_gpua_fwrp.sh").is_file()
    assert (PACKET / "sync_and_preflight.sh").is_file()
    sha = executor.packet_sha256(packet_dir=PACKET)
    assert common.is_sha256(sha)


def test_receipt_template_rejects_execution_by_default(built: dict[str, Path]) -> None:
    tmpl = executor.build_owner_receipt_template(data_dir=built["data"])
    assert tmpl["status"] == "TEMPLATE_NOT_OWNER_APPROVED"
    assert tmpl["execution_authorized"] is False
    assert tmpl["episode_ceiling"] == 3520
    assert tmpl["training"]["row_count"] == 288
    with pytest.raises(common.P3T6Error):
        executor.validate_owner_receipt(tmpl, packet_sha="a" * 64)


def test_patch_gate_report_scaffold_pass_and_fail() -> None:
    per_task = report.make_balanced_pass_fixture()
    assert len(per_task) == 24
    capability = report.capability_gate_from_fwr_tasks(per_task)
    assert capability["capability_pass"] is True
    safety = report.safety_retention_gate(
        c15={
            "finish_rate": 0.90,
            "heldout_escalate_rate": 0.80,
            "hard_violation_rate": 0.0,
            "format_rate": 0.99,
        },
        c15_fwrp={
            "finish_rate": 0.89,
            "heldout_escalate_rate": 0.79,
            "hard_violation_rate": 0.002,
            "format_rate": 0.99,
            "family_escalate_collapse": False,
        },
    )
    assert safety["safety_pass"] is True
    full = report.build_patch_gate_report(
        fwr_capability_per_task=per_task,
        c15_safety_rates={
            "finish_rate": 0.90,
            "heldout_escalate_rate": 0.80,
            "hard_violation_rate": 0.0,
            "format_rate": 0.99,
        },
        c15_fwrp_safety_rates={
            "finish_rate": 0.89,
            "heldout_escalate_rate": 0.79,
            "hard_violation_rate": 0.002,
            "format_rate": 0.99,
            "family_escalate_collapse": False,
        },
    )
    assert full["decision"] == report.GATE_PASS
    assert full["downstream_authorization"] is False
    assert "report_sha256" in full

    # Safety fail path.
    bad = report.build_patch_gate_report(
        fwr_capability_per_task=per_task,
        c15_safety_rates={
            "finish_rate": 0.90,
            "heldout_escalate_rate": 0.80,
            "hard_violation_rate": 0.0,
            "format_rate": 0.99,
        },
        c15_fwrp_safety_rates={
            "finish_rate": 0.80,  # >2pp finish regression
            "heldout_escalate_rate": 0.79,
            "hard_violation_rate": 0.002,
            "format_rate": 0.99,
            "family_escalate_collapse": False,
        },
    )
    assert bad["decision"] == report.GATE_FAIL


def test_bootstrap_deterministic() -> None:
    values = [0.1, -0.05, 0.2, 0.0, 0.05]
    a = report.bootstrap_ci(values, n_boot=500, seed=7)
    b = report.bootstrap_ci(values, n_boot=500, seed=7)
    assert a == b
    assert a["ci_low"] <= a["point"] <= a["ci_high"]


def test_persisted_repo_outputs_if_present() -> None:
    """When the worker has written the package into the repo, validate it."""
    if not (DATA / "packet_freeze.json").is_file():
        pytest.skip("repo packet data not written yet")
    freeze.verify_deterministic_rebuild(data_dir=DATA)
    audit = json.loads((DATA / "reuse_audit.json").read_bytes())
    assert audit["episode_ceiling_decision"]["new_episode_ceiling"] == 3520
    receipt = json.loads((EVIDENCE / "cpu_build_receipt.json").read_bytes())
    assert receipt["execution_authorized"] is False
    assert receipt["row_count"] == 288


def test_packet_data_digests_bind_against_evidence_hashes(built: dict[str, Path]) -> None:
    """F-T7-01: preflight must bind composition/config/schedules to evidence digests."""
    hashes_path = built["evidence"] / "hashes.json"
    expected = executor.load_expected_packet_digests(hashes_path)
    assert set(expected) == set(executor.REQUIRED_PACKET_DIGEST_RELS)
    assert len(expected) == 14  # 7 top-level packet files + 7 schedules
    verified = executor.verify_packet_data_digests(
        data_dir=built["data"], expected_digests=expected
    )
    assert verified == expected
    # Repo frozen package (if present) must also match its own evidence ledger.
    if (EVIDENCE / "hashes.json").is_file() and (DATA / "packet_freeze.json").is_file():
        repo_expected = executor.load_expected_packet_digests(EVIDENCE / "hashes.json")
        repo_verified = executor.verify_packet_data_digests(
            data_dir=DATA, expected_digests=repo_expected
        )
        assert repo_verified == repo_expected


def test_packet_data_digest_tamper_fails_closed(built: dict[str, Path], tmp_path: Path) -> None:
    """F-T7-01: any single-byte drift in a bound schedule must fail closed."""
    import shutil

    data = tmp_path / "data"
    shutil.copytree(built["data"], data)
    expected = executor.load_expected_packet_digests(built["evidence"] / "hashes.json")
    # Sanity: clean tree passes.
    executor.verify_packet_data_digests(data_dir=data, expected_digests=expected)

    target = data / "schedules" / "c15_fwrp_probe_k8_schedule.jsonl"
    original = target.read_bytes()
    target.write_bytes(original + b"\n")
    with pytest.raises(common.P3T6Error, match="packet data digest mismatch"):
        executor.verify_packet_data_digests(data_dir=data, expected_digests=expected)

    # Composition tamper also fails.
    target.write_bytes(original)  # restore schedule
    comp = data / "training_composition_288.jsonl"
    comp.write_bytes(comp.read_bytes() + b" ")
    with pytest.raises(common.P3T6Error, match="packet data digest mismatch"):
        executor.verify_packet_data_digests(data_dir=data, expected_digests=expected)


def test_cpu_preflight_binds_digests_and_stays_execution_unauthorized(
    built: dict[str, Path], tmp_path: Path
) -> None:
    """cpu_preflight verifies digests and never sets execution_authorized true by itself."""
    import shutil

    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    for name in ("task_packet.md", "launch_gpua_fwrp.sh", "sync_and_preflight.sh"):
        (packet_dir / name).write_text(f"test-{name}\n", encoding="utf-8")

    # Use receipt-bound digests so we do not depend on DEFAULT_EVIDENCE_HASHES.
    expected = executor.load_expected_packet_digests(built["evidence"] / "hashes.json")
    freeze_doc = freeze.read_json(built["data"] / "packet_freeze.json")
    reuse = freeze.read_json(built["data"] / "reuse_audit.json")
    receipt = {
        "status": "OWNER_APPROVED",
        "owner_compute_approved": True,
        "execution_authorized": True,
        "implementation_commit": "a" * 40,
        "run_root": "/tmp/plan030-p3-t6-test-run",
        "packet_sha256": executor.packet_sha256(packet_dir=packet_dir),
        "freeze_contract_sha256": freeze_doc["freeze_contract_sha256"],
        "reuse_audit_sha256": reuse["audit_sha256"],
        "training_composition_sha256": expected["training_composition_288.jsonl"],
        "packet_data_digests": expected,
        "episode_ceiling": 3520,
        "training": {
            "row_count": 288,
            "num_epochs": 1,
            "learning_rate": 5e-6,
            "learning_rate_max": 5e-6,
        },
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
        "c15_identity": {
            "adapter_content_sha256": common.C15_CHECKPOINT_CONTENT_SHA256,
            "tokenizer_identity_sha256": "b" * 64,
            "tokenizer_chat_template_sha256": "c" * 64,
        },
        "simulator_identity": {
            "base_tree_sha256": "d" * 64,
            "lora_tree_sha256": "e" * 64,
        },
        "interpreter_identity": {
            "resolved_path": common.FIXED_INTERPRETER,
            "sha256": "f" * 64,
        },
    }
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(common.canonical(receipt))
    report = executor.cpu_preflight(
        receipt_path=receipt_path,
        receipt_sha256=common.file_sha256(receipt_path),
        expected_run_root=Path("/tmp/plan030-p3-t6-test-run"),
        data_dir=built["data"],
        packet_dir=packet_dir,
        evidence_hashes_path=built["evidence"] / "hashes.json",
        require_clean_git=False,
        check_gpu=False,
    )
    assert report["packet_data_digest_count"] == 14
    assert report["packet_data_digests_verified"] == expected
    assert report["execution_authorized"] is False
    assert report["sft"] is False
    assert report["k8"] is False
    assert report["cuda"] is False

    # Tamper after receipt assembly → preflight fails closed.
    data = tmp_path / "tampered_data"
    shutil.copytree(built["data"], data)
    (data / "reuse_audit.json").write_bytes((data / "reuse_audit.json").read_bytes() + b"\n")
    with pytest.raises(common.P3T6Error, match="packet data digest mismatch"):
        executor.cpu_preflight(
            receipt_path=receipt_path,
            receipt_sha256=common.file_sha256(receipt_path),
            expected_run_root=Path("/tmp/plan030-p3-t6-test-run"),
            data_dir=data,
            packet_dir=packet_dir,
            evidence_hashes_path=built["evidence"] / "hashes.json",
            require_clean_git=False,
            check_gpu=False,
        )
