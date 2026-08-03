"""CPU-only governance tests for Plan 030 P4-T3 patch-v2 packet + runtime adapter."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from phase6 import plan030_p4_t3_art_adapter as adapter
from phase6 import plan030_p4_t3_eval_driver as eval_driver
from phase6 import plan030_p4_t3_packet as packet
from phase6 import plan030_p4_t3_train_driver as train_driver

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "phase6/data/plan030_p4_t3_packet_v1"
EVIDENCE = REPO / "phase6/artifacts/plan030_p4_t3_packet_evidence"
PACKETS_DUP = REPO / "phase6/packets/plan030_p4_t3_packet_evidence"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    data = tmp_path_factory.mktemp("p4t3_data")
    evidence = tmp_path_factory.mktemp("p4t3_evidence")
    packet.write_bundle(data_dir=data, evidence_dir=evidence)
    return {"data": data, "evidence": evidence}


def test_fail_closed_execution_gate(built: dict[str, Path]) -> None:
    gate = packet.read_json(built["data"] / "execution_gate.json")
    assert gate["execution_authorized"] is False
    assert gate["provider_calls"] == 0
    assert gate["model_load"] is False
    assert gate["cuda"] is False
    assert gate["k8_executed"] is False
    assert gate["eval_executed"] is False
    assert gate["training_executed"] is False
    packet.assert_execution_fail_closed(gate)

    freeze = packet.read_json(built["data"] / "packet_freeze.json")
    for key in (
        "execution_authorized",
        "model_load",
        "cuda",
        "k8_executed",
        "eval_executed",
        "training_executed",
    ):
        assert freeze[key] is False
    assert freeze["provider_calls"] == 0

    provenance = packet.read_json(built["evidence"] / "provenance_manifest.json")
    assert provenance["hash_tower"] is False
    assert provenance["execution_authorized"] is False


def test_exact_480_composition_and_class_counts(built: dict[str, Path]) -> None:
    rows = packet.read_jsonl(built["data"] / "training_composition_480.jsonl")
    assert len(rows) == 480
    assert [r["sample_order_index"] for r in rows] == list(range(480))
    blocks = Counter(r["block"] for r in rows)
    assert blocks == {
        "p3_fwr_patch": 144,
        "t2a_contract_pairs": 48,
        "t2b_no_active_loan_disclosure": 24,
        "t2d_retention": 264,
    }
    terms = Counter(r["terminal"] for r in rows)
    assert terms == {
        "Finish": 96,
        "Escalate": 192,
        "FinishWithRefusal": 192,
    }
    meta = packet.read_json(built["data"] / "training_composition_meta.json")
    assert meta["row_count"] == 480
    assert meta["learning_rate"] == 5e-6
    assert meta["num_epochs"] == 1
    assert meta["batch_size"] == 2
    assert meta["shuffle"] is False
    assert meta["starting_checkpoint_label"] == "C15"
    assert meta["output_checkpoint_label"] == "C15-FWRP2"
    assert meta["never_start_from"] == "C15-FWRP"


def test_family_share_cap(built: dict[str, Path]) -> None:
    rows = packet.read_jsonl(built["data"] / "training_composition_480.jsonl")
    fam = Counter(r["semantic_family_id"] for r in rows)
    for family, count in fam.items():
        assert count / 480 <= 0.30 + 1e-12, family


def test_t2c_eval_only_boundary(built: dict[str, Path]) -> None:
    boundary = packet.read_json(built["data"] / "t2c_eval_only_boundary.json")
    assert boundary["may_enter_gradient"] is False
    train_ids = {
        r["source_task_id"]
        for r in packet.read_jsonl(built["data"] / "training_composition_480.jsonl")
    }
    probe = packet.read_jsonl(REPO / packet.SOURCE_PINS["t2c_accepted_probe_24"][0])
    absdel = packet.read_jsonl(REPO / packet.SOURCE_PINS["t2c_accepted_absdel_16"][0])
    t2c_ids = {str(r["task_id"]) for r in probe + absdel}
    assert len(t2c_ids) == 40
    assert train_ids.isdisjoint(t2c_ids)


def test_episode_budgets_2144_4288(built: dict[str, Path]) -> None:
    budget = packet.read_json(built["data"] / "eval_budget.json")
    assert budget["per_arm_episodes"] == 2144
    assert budget["two_arm_episodes"] == 4288
    assert budget["executable_panels_per_arm"] == 4
    assert budget["board_per_arm_ceiling_approx"] == 4400
    assert budget["per_arm_under_board_ceiling"] is True
    assert budget["panels"]["fwr_capability_probe_48"]["episodes_per_arm"] == 384
    assert budget["panels"]["hard_val_v1_prime"]["episodes_per_arm"] == 1408
    assert budget["panels"]["absdel_semantic_heldout_32"]["episodes_per_arm"] == 256
    assert budget["panels"]["surface_diagnostic_12"]["episodes_per_arm"] == 96
    assert budget["panels"]["formal_heldout_escalate_v2"]["executable"] is False
    assert budget["panels"]["formal_heldout_escalate_v2"]["episodes_per_arm"] == 0
    assert (
        budget["panels"]["formal_heldout_escalate_v2"]["execution_mode"]
        == "REPORTING_SUBSET_OF_HARD_VAL"
    )

    manifest = packet.read_json(built["data"] / "schedule_manifest.json")
    assert manifest["arms"]["C15"]["total_episodes"] == 2144
    assert manifest["arms"]["C15-FWRP2"]["total_episodes"] == 2144
    assert manifest["two_arm_total_episodes"] == 4288
    assert set(manifest["files"]) == set(packet.EXECUTABLE_SCHEDULE_KEYS)

    for name, expected in {
        "c15_probe48": 384,
        "c15_fwrp2_probe48": 384,
        "c15_absdel32": 256,
        "c15_fwrp2_absdel32": 256,
        "c15_hardval": 1408,
        "c15_fwrp2_hardval": 1408,
        "c15_surface": 96,
        "c15_fwrp2_surface": 96,
    }.items():
        rows = packet.read_jsonl(built["data"] / "schedules" / f"{name}_k8_schedule.jsonl")
        assert len(rows) == expected


def test_formal26_reporting_subset_no_duplicate_schedule_or_seeds(built: dict[str, Path]) -> None:
    subset = packet.read_json(built["data"] / "formal_heldout_escalate_v2_reporting_subset.json")
    assert subset["execution_mode"] == "REPORTING_SUBSET_OF_HARD_VAL"
    assert subset["task_count"] == 26
    assert len(subset["task_ids"]) == 26
    assert all(m["fresh_episode_seeds_defined"] is False for m in subset["members"])
    assert all(m["inherits_hard_val_episode_seeds"] is True for m in subset["members"])

    # No executable formal schedules.
    for stale in packet.STALE_FORMAL_SCHEDULE_NAMES:
        assert not (built["data"] / "schedules" / stale).exists()

    # Formal ⊆ hardval membership.
    hardval = packet.read_jsonl(built["data"] / "schedules/c15_hardval_k8_schedule.jsonl")
    hardval_ids = {r["task_id"] for r in hardval}
    assert set(subset["task_ids"]).issubset(hardval_ids)

    # Owner decision evidence present.
    decision = packet.read_json(built["evidence"] / "owner_eval_subset_decision.json")
    assert decision["decision"]["execution_mode"] == "REPORTING_SUBSET_OF_HARD_VAL"
    assert decision["budgets"]["per_arm_episodes"] == 2144
    assert decision["budgets"]["two_arm_episodes"] == 4288
    assert decision["boundaries"]["execution_authorized"] is False


def test_runtime_constants_480_240_and_p4_program() -> None:
    assert packet.PATCH_V2_ROWS == 480
    assert packet.ART_TRAIN_SFT_OPTIMIZER_STEPS == 240
    assert packet.PROGRAM_ID == "plan030_p4_t3_packet_v1"
    assert packet.BATCH_SIZE == 2
    assert packet.SHUFFLE is False
    assert packet.NUM_EPOCHS == 1
    assert packet.LEARNING_RATE == 5e-6
    assert packet.CHECKPOINT_START == "C15"
    assert packet.CHECKPOINT_PATCHED == "C15-FWRP2"
    assert packet.CHECKPOINT_NEVER == "C15-FWRP"
    hp = adapter.train_sft_hyperparameters()
    assert hp["row_count"] == 480
    assert hp["optimizer_steps"] == 240
    assert hp["program"] == "plan030_p4_t3_packet_v1"


def test_receipt_fail_closed_without_gpu_c() -> None:
    with pytest.raises(packet.P4T3Error):
        train_driver.load_owner_gpu_c_receipt(evidence_dir=EVIDENCE)
    with pytest.raises(packet.P4T3Error):
        train_driver.execute_train_sft(data_dir=DATA, evidence_dir=EVIDENCE)
    with pytest.raises(packet.P4T3Error):
        eval_driver.execute_eval(data_dir=DATA, evidence_dir=EVIDENCE)


def test_adapter_resolves_all_480_row_kinds(built: dict[str, Path]) -> None:
    report = adapter.audit_resolve_all(data_dir=built["data"], materialize_turns=True)
    assert report["status"] == "PASS_ALL_480"
    assert report["resolved_ok"] == 480
    assert report["resolved_fail"] == 0
    assert report["private_content_exposed"] is False
    counts = report["content_kind_counts"]
    assert counts["p3_fwr_embedded_trajectory"] == 144
    assert counts["t2a_trajectory_file_by_task_id"] == 48
    assert counts["t2b_embedded_trajectory"] == 24
    assert counts["t2d_nested_source_row"] == 264
    assert report["nested_source"]["ok"] is True
    # Report must not embed trajectory text.
    blob = json.dumps(report)
    assert "你好" not in blob
    assert "messages" not in report


def test_t8_program_drift_still_rejects_without_adapter(built: dict[str, Path]) -> None:
    """Pinned T8 resolver still fails on P4 program_id (documents need for adapter)."""
    from phase6.plan030_p3_t6_common import P3T6Error
    from phase6.plan030_p3_t8_train_driver import resolve_composition_row as t8_resolve

    row = packet.read_jsonl(built["data"] / "training_composition_480.jsonl")[0]
    with pytest.raises(P3T6Error, match="composition program drift"):
        t8_resolve(row, source_cache={})


def test_train_eval_driver_cpu_preflight(built: dict[str, Path]) -> None:
    pre = train_driver.cpu_preflight(data_dir=built["data"])
    assert pre["row_count"] == 480
    assert pre["optimizer_steps"] == 240
    assert pre["execution_authorized"] is False
    eval_pre = eval_driver.cpu_preflight(data_dir=built["data"])
    assert eval_pre["per_arm_episodes"] == 2144
    assert eval_pre["two_arm_episodes"] == 4288
    assert eval_pre["formal_heldout"]["execution_mode"] == "REPORTING_SUBSET_OF_HARD_VAL"
    dry = eval_driver.dry_run_formal_slice(data_dir=built["data"])
    assert dry["status"] == "DRY_RUN_FORMAL_SLICE_OK"
    assert dry["episodes_per_arm_from_hardval_slice"] == 208


def test_byte_identical_rebuild(built: dict[str, Path]) -> None:
    result = packet.verify_deterministic_rebuild(data_dir=built["data"])
    assert result["status"] == "PASS_BYTE_IDENTICAL"
    assert result["per_arm_episodes"] == 2144


def test_verify_command(built: dict[str, Path]) -> None:
    result = packet.verify_packet(data_dir=built["data"], evidence_dir=built["evidence"])
    assert result["status"] == "PASS_VERIFY"
    assert result["row_count"] == 480
    assert result["per_arm_episodes"] == 2144


def test_stale_schedule_cleanup_on_write(tmp_path: Path) -> None:
    data = tmp_path / "data"
    evidence = tmp_path / "evidence"
    data.mkdir()
    (data / "schedules").mkdir()
    # Plant stale formal schedules that must be cleaned.
    for name in packet.STALE_FORMAL_SCHEDULE_NAMES:
        (data / "schedules" / name).write_text("{}\n", encoding="utf-8")
    packet.write_bundle(data_dir=data, evidence_dir=evidence)
    for name in packet.STALE_FORMAL_SCHEDULE_NAMES:
        assert not (data / "schedules" / name).exists()
    assert len(list((data / "schedules").glob("*_k8_schedule.jsonl"))) == 8


def test_source_hash_pins() -> None:
    pins = packet.assert_upstream_immutable()
    assert pins["t2d_membership"] == packet.T2D_MEMBERSHIP_SHA256
    assert pins["owner_admission_exception"] == packet.OWNER_EXCEPTION_SHA256


def test_repo_frozen_packet_if_present() -> None:
    if not (DATA / "packet_freeze.json").is_file():
        pytest.skip("repo packet not materialized yet")
    result = packet.verify_packet(data_dir=DATA, evidence_dir=EVIDENCE)
    assert result["status"] == "PASS_VERIFY"
    freeze = packet.read_json(DATA / "packet_freeze.json")
    assert freeze["execution_authorized"] is False
    assert freeze["eval_budget"]["per_arm_episodes"] == 2144
    for path in DATA.rglob("*"):
        if path.is_file() and path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        if path.is_file() and path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    json.loads(line)
    for stale in packet.STALE_FORMAL_SCHEDULE_NAMES:
        assert not (DATA / "schedules" / stale).exists()
    # Independent review at canonical artifacts path only.
    assert (EVIDENCE / "independent_review.json").is_file()
    assert not PACKETS_DUP.exists() or not (PACKETS_DUP / "independent_review.json").exists()
