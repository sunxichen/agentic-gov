"""External SR5 readiness trust-boundary and collection-plan contract tests."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, cast

import phase6.s4r2_sr5_readiness as sr5_readiness
import pytest
from phase6.art.train_grpo import GRPOTrainConfig, train_grpo
from phase6.s4r2_sr5_readiness import (
    FROZEN_SR5_TARGET_BUCKET_KEYS,
    PENDING_NOT_RUN,
    STATUS_DRAFT_BLOCKED,
    SR5ARankingAuditEvidence,
    SR5KBoostBranch,
    SR5KBoostConfig,
    SR5KBoostRuntimeBlocked,
    SR5L1CurriculumEvidence,
    SR5ProbeEvidence,
    SR5ReadinessError,
    SR5SelectedGroup,
    build_readiness_packet,
    load_frozen_remediation_candidates,
    plan_sr5_group_sizes,
    readiness_candidate_rows,
    write_dev_evidence,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OVERLAY_ROOT = Path(
    "phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k16_s1_recheck_20260720_101442"
)
_SR4_CONTRACT = Path(
    "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json"
)


def _sha(char: str) -> str:
    return char * 64


def _accepted_branch(bucket: tuple[str, str], *, marker: str = "a") -> SR5KBoostBranch:
    return SR5KBoostBranch(
        bucket_key=bucket,
        pass_at_8=SR5ProbeEvidence(
            bucket,
            8,
            0,
            "ACCEPTED",
            _sha("1"),
            _sha(marker),
            _sha("b"),
        ),
        pass_at_32=SR5ProbeEvidence(
            bucket,
            32,
            1,
            "ACCEPTED",
            _sha("1"),
            _sha(marker),
            _sha("c"),
        ),
        ranking_audit=SR5ARankingAuditEvidence(bucket, "PASS", _sha("d")),
        l1_curriculum=SR5L1CurriculumEvidence(bucket, "ACCEPTED", "L1", _sha("e")),
    )


def _enabled_config(*buckets: tuple[str, str], max_groups: int = 2) -> SR5KBoostConfig:
    markers = "afghi"
    branches = tuple(
        _accepted_branch(bucket, marker=markers[index]) for index, bucket in enumerate(buckets)
    )
    return SR5KBoostConfig(
        enabled=True,
        target_bucket_keys=frozenset(buckets),
        accepted_branches=branches,
        max_boosted_groups_per_step=max_groups,
    )


def _selected(
    bucket: tuple[str, str],
    *,
    route_bucket: str = "curriculum",
    level: str | None = "L1",
    manifest_sha256: str | None = _sha("e"),
    accepted_effective_l1: bool = True,
    canary: bool = False,
) -> SR5SelectedGroup:
    return SR5SelectedGroup(
        bucket,
        route_bucket,
        level,
        manifest_sha256,
        accepted_effective_l1,
        canary,
    )


def _copy_frozen_inputs(destination: Path) -> None:
    for relative in (
        _OVERLAY_ROOT / "hashes.json",
        _OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl",
        _OVERLAY_ROOT / "classification_k16_overlay/classification_summary.json",
        _OVERLAY_ROOT / "classification_k16_overlay/overlay_provenance.json",
        _SR4_CONTRACT,
    ):
        source = _REPO_ROOT / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def test_readiness_packet_has_exact_frozen_92_candidate_eight_cell_inventory() -> None:
    candidates = load_frozen_remediation_candidates()
    rows = readiness_candidate_rows()
    packet = build_readiness_packet()

    assert len(candidates) == len(rows) == 92
    assert packet["status"] == STATUS_DRAFT_BLOCKED
    inventory = packet["raw_remediation_inventory"]
    assert inventory["candidate_count"] == 92
    assert inventory["cell_count"] == 8
    assert {tuple(cell) for cell in inventory["exact_cells"]} == {
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "Escalate"),
        ("loan_repayment_query", "Finish"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_purchase", "Finish"),
        ("withdrawal_for_purchase", "FinishWithRefusal"),
        ("withdrawal_for_rent", "Finish"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
    assert [row["raw_remediation_candidate"] for row in rows] == candidates
    assert all(row["raw_remediation_candidate_only"] for row in rows)
    assert all(not row["accepted_effective_l1_l2_l3_curriculum"] for row in rows)


def test_readiness_packet_is_pending_truthful_narrow_and_lineage_bound() -> None:
    packet = build_readiness_packet()

    assert packet["schema_version"] == 2
    assert packet["execution_facts"] == {
        "sr5a_ranking_audit_occurred": False,
        "generation_occurred": False,
        "k8_probe_occurred": False,
        "k32_diagnosis_occurred": False,
        "k16_boost_occurred": False,
        "sft_booster_occurred": False,
        "training_occurred": False,
    }
    assert packet["frozen_hash_ledger_reference"]["sha256"]
    assert packet["sr4_contract_reference"] == {
        "path": "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json",
        "sha256": "e7297b3245cba66c626ceffb7926b335bf41b3c7087103e21f7ae316893b4828",
        "amendment_id": "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721",
        "status": "PENDING",
        "checkpoint_evaluation_status": PENDING_NOT_RUN,
    }
    for cell in packet["cells"]:
        key = (cell["task_type"], cell["expected_terminal_action"])
        is_sr5_target = key in FROZEN_SR5_TARGET_BUCKET_KEYS
        assert cell["effective_l1_l2_l3_curriculum_status"] == PENDING_NOT_RUN
        assert cell["branch_inputs"]["pass_at_8"]["status"] == PENDING_NOT_RUN
        assert cell["branch_inputs"]["pass_at_32"]["status"] == PENDING_NOT_RUN
        assert cell["branch_inputs"]["pass_at_8"]["bucket_key"] == list(key)
        assert cell["branch_inputs"]["pass_at_32"]["bucket_key"] == list(key)
        assert cell["sr5a_terminal_action_ranking_audit"]["required_under_a5_4"] is is_sr5_target
        assert cell["sr5a_terminal_action_ranking_audit"]["reward_change_authorized"] is False
    assert packet["heterogeneous_k_runtime_blocker"]["status"].startswith("BLOCKED_")
    assert len(packet["frozen_inputs"]) == 5


def test_snapshot_loader_rejects_ledger_and_declared_input_mutations(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_frozen_inputs(source)
    assert build_readiness_packet(source)["raw_remediation_inventory"]["candidate_count"] == 92

    mutations = (
        _OVERLAY_ROOT / "hashes.json",
        _OVERLAY_ROOT / "classification_k16_overlay/classification_summary.json",
        _OVERLAY_ROOT / "classification_k16_overlay/overlay_provenance.json",
    )
    for index, relative in enumerate(mutations):
        isolated = tmp_path / f"mutation-{index}"
        shutil.copytree(source, isolated)
        path = isolated / relative
        path.write_text(path.read_text(encoding="utf-8") + "\nmutation", encoding="utf-8")
        with pytest.raises(SR5ReadinessError, match=r"trust anchor|digest mismatch"):
            build_readiness_packet(isolated)


def test_snapshot_loader_rejects_mutated_sr4_contract(tmp_path: Path) -> None:
    isolated = tmp_path / "sr4-mutation"
    _copy_frozen_inputs(isolated)
    sr4_path = isolated / _SR4_CONTRACT
    contract = json.loads(sr4_path.read_text(encoding="utf-8"))
    contract["status"] = "ACCEPTED"
    sr4_path.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(SR5ReadinessError, match="SR4 contract"):
        build_readiness_packet(isolated)


def test_manifest_toctou_uses_the_exact_bytes_that_were_hashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _copy_frozen_inputs(source)
    manifest = source / _OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl"
    original_bytes = manifest.read_bytes()
    mutated_rows = [json.loads(line) for line in original_bytes.decode("utf-8").splitlines()]
    mutated_rows[0]["concept_id"] = "TOCTOU_REPLACEMENT"
    replacement = "".join(json.dumps(row) + "\n" for row in mutated_rows).encode("utf-8")
    original_read_bytes = Path.read_bytes
    original_write_bytes = Path.write_bytes
    original_builder = sr5_readiness._build_readiness_packet_from_snapshot
    reads = 0

    def replace_after_first_read(path: Path) -> bytes:
        nonlocal reads
        payload = original_read_bytes(path)
        if path == manifest:
            reads += 1
            if reads == 1:
                original_write_bytes(path, replacement)
        return payload

    def inspect_snapshot(snapshot: object) -> dict[str, Any]:
        assert isinstance(snapshot, sr5_readiness._ValidatedSR5Snapshot)
        assert "TOCTOU_REPLACEMENT" not in snapshot.candidate_rows_json[0]
        packet = original_builder(snapshot)
        assert isinstance(packet, dict)
        return {str(key): value for key, value in packet.items()}

    monkeypatch.setattr(Path, "read_bytes", replace_after_first_read)
    monkeypatch.setattr(sr5_readiness, "_build_readiness_packet_from_snapshot", inspect_snapshot)
    assert build_readiness_packet(source)["raw_remediation_inventory"]["candidate_count"] == 92
    assert reads == 1
    assert "TOCTOU_REPLACEMENT" in manifest.read_text(encoding="utf-8")


def test_public_evidence_apis_reject_forged_snapshot_injection() -> None:
    assert not hasattr(sr5_readiness, "ValidatedSR5Snapshot")
    forged_kwargs: dict[str, Any] = {"snapshot": object()}
    with pytest.raises(TypeError, match="snapshot"):
        build_readiness_packet(**forged_kwargs)
    with pytest.raises(TypeError, match="snapshot"):
        load_frozen_remediation_candidates(**forged_kwargs)
    with pytest.raises(TypeError, match="snapshot"):
        readiness_candidate_rows(**forged_kwargs)


def test_write_evidence_uses_one_snapshot_after_subsequent_disk_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _copy_frozen_inputs(source)
    manifest = source / _OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl"
    original_first_row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    original_builder = sr5_readiness._build_readiness_packet_from_snapshot

    def mutate_after_packet(snapshot: object) -> dict[str, Any]:
        raw_packet = original_builder(cast(Any, snapshot))
        assert isinstance(raw_packet, dict)
        packet = {str(key): value for key, value in raw_packet.items()}
        mutated_rows = [
            json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
        ]
        mutated_rows[0]["concept_id"] = "MUTATED_AFTER_SNAPSHOT"
        manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in mutated_rows), encoding="utf-8"
        )
        return packet

    monkeypatch.setattr(sr5_readiness, "_build_readiness_packet_from_snapshot", mutate_after_packet)
    paths = write_dev_evidence(tmp_path / "evidence", source)
    candidate_rows = [
        json.loads(line) for line in paths["candidates"].read_text(encoding="utf-8").splitlines()
    ]
    candidate_output = next(
        row for row in candidate_rows if row["task_id"] == original_first_row["task_id"]
    )
    packet = json.loads(paths["packet"].read_text(encoding="utf-8"))
    assert candidate_output["raw_remediation_candidate"] == original_first_row
    assert packet["frozen_inputs"][
        str(_OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl")
    ]
    assert "MUTATED_AFTER_SNAPSHOT" in manifest.read_text(encoding="utf-8")


def test_evidence_regeneration_is_byte_deterministic(tmp_path: Path) -> None:
    first = write_dev_evidence(tmp_path / "first")
    second = write_dev_evidence(tmp_path / "second")

    assert first["packet"].read_bytes() == second["packet"].read_bytes()
    assert first["candidates"].read_bytes() == second["candidates"].read_bytes()
    assert json.loads(first["packet"].read_text(encoding="utf-8"))["status"] == STATUS_DRAFT_BLOCKED


def test_default_fixed_k8_collection_plan_remains_uniform() -> None:
    normal = _selected(("loan_repayment_query", "Finish"), route_bucket="direct_rl", level=None)
    plan = plan_sr5_group_sizes([normal, normal])

    assert plan.group_sizes == (8, 8)
    assert plan.k8_group_count == 2
    assert plan.k16_group_count == 0
    assert plan.submitted_rollout_count == plan.baseline_k8_rollout_count == 16
    assert plan.rollout_cost_ratio == 1.0
    assert GRPOTrainConfig().sr5_k_boost.enabled is False


def test_k16_requires_exact_bucket_bound_probe_lineage_sr5a_and_l1_evidence() -> None:
    target = ("loan_repayment_query", "Escalate")
    branch = _accepted_branch(target)
    plan = plan_sr5_group_sizes([_selected(target)], config=_enabled_config(target))
    assert plan.group_sizes == (16,)

    wrong_bucket_probe = SR5KBoostBranch(
        target,
        SR5ProbeEvidence(
            ("withdrawal_for_rent", "FinishWithRefusal"),
            8,
            0,
            "ACCEPTED",
            _sha("1"),
            _sha("a"),
            _sha("b"),
        ),
        branch.pass_at_32,
        branch.ranking_audit,
        branch.l1_curriculum,
    )
    with pytest.raises(SR5ReadinessError, match="lacks accepted bucket-bound"):
        plan_sr5_group_sizes(
            [_selected(target)],
            config=SR5KBoostConfig(True, 8, frozenset({target}), (wrong_bucket_probe,), 1),
        )

    split_lineage = SR5KBoostBranch(
        target,
        branch.pass_at_8,
        SR5ProbeEvidence(target, 32, 1, "ACCEPTED", _sha("1"), _sha("f"), _sha("c")),
        branch.ranking_audit,
        branch.l1_curriculum,
    )
    with pytest.raises(SR5ReadinessError, match="lacks accepted bucket-bound"):
        plan_sr5_group_sizes(
            [_selected(target)],
            config=SR5KBoostConfig(True, 8, frozenset({target}), (split_lineage,), 1),
        )


def test_k16_rejects_cross_cell_evidence_reuse_and_non_pass_audit() -> None:
    first = ("loan_repayment_query", "Escalate")
    second = ("withdrawal_for_rent", "FinishWithRefusal")
    first_branch = _accepted_branch(first, marker="a")
    second_branch = _accepted_branch(second, marker="f")
    reused = SR5KBoostBranch(
        second,
        second_branch.pass_at_8,
        second_branch.pass_at_32,
        SR5ARankingAuditEvidence(second, "PASS", first_branch.ranking_audit.artifact_sha256),
        second_branch.l1_curriculum,
    )
    with pytest.raises(SR5ReadinessError, match="cannot be reused across target cells"):
        plan_sr5_group_sizes(
            [_selected(first), _selected(second)],
            config=SR5KBoostConfig(True, 8, frozenset({first, second}), (first_branch, reused), 2),
        )

    failed_audit = SR5KBoostBranch(
        first,
        first_branch.pass_at_8,
        first_branch.pass_at_32,
        SR5ARankingAuditEvidence(first, "FAIL", _sha("d")),
        first_branch.l1_curriculum,
    )
    with pytest.raises(SR5ReadinessError, match="SR5A PASS"):
        plan_sr5_group_sizes(
            [_selected(first)],
            config=SR5KBoostConfig(True, 8, frozenset({first}), (failed_audit,), 1),
        )


def test_k16_selected_group_requires_noncanary_accepted_l1_curriculum_manifest() -> None:
    target = ("loan_repayment_query", "Escalate")
    config = _enabled_config(target)
    invalid_groups = (
        _selected(target, canary=True),
        _selected(target, route_bucket="direct_rl"),
        _selected(target, accepted_effective_l1=False),
        _selected(target, level="L2"),
        _selected(target, level="L3"),
        _selected(target, manifest_sha256=_sha("f")),
    )
    expected = (
        "canary",
        "curriculum route",
        "effective L1",
        "effective L1",
        "effective L1",
        "manifest",
    )
    for group, message in zip(invalid_groups, expected, strict=True):
        with pytest.raises(SR5ReadinessError, match=message):
            plan_sr5_group_sizes([group], config=config)


def test_k16_collection_plan_enforces_maximum_group_guard_and_accounting() -> None:
    target = ("loan_repayment_query", "Escalate")
    normal = _selected(("withdrawal_for_rent", "Finish"), route_bucket="direct_rl", level=None)
    config = _enabled_config(target)
    one = plan_sr5_group_sizes(
        [_selected(target), normal, normal, normal, normal, normal, normal, normal], config=config
    )
    two = plan_sr5_group_sizes(
        [_selected(target), _selected(target), normal, normal, normal, normal, normal, normal],
        config=config,
    )

    assert (one.k8_group_count, one.k16_group_count, one.submitted_group_count) == (7, 1, 8)
    assert one.submitted_rollout_count == 72
    assert one.rollout_cost_ratio == pytest.approx(72 / 64)
    assert (two.k8_group_count, two.k16_group_count, two.submitted_group_count) == (6, 2, 8)
    assert two.submitted_rollout_count == 80
    assert two.rollout_cost_ratio == pytest.approx(80 / 64)
    with pytest.raises(SR5ReadinessError, match="exceeds configured maximum"):
        plan_sr5_group_sizes(
            [_selected(target), _selected(target)], config=_enabled_config(target, max_groups=1)
        )


def test_malformed_extra_and_missing_branch_rules_fail_closed() -> None:
    target = ("loan_repayment_query", "Escalate")
    with pytest.raises(SR5ReadinessError, match="non-frozen or out-of-scope"):
        plan_sr5_group_sizes(
            [_selected(("loan_repayment_query", "Finish"))],
            config=_enabled_config(("loan_repayment_query", "Finish")),
        )
    with pytest.raises(SR5ReadinessError, match="every requested K16 target"):
        plan_sr5_group_sizes(
            [_selected(target)],
            config=SR5KBoostConfig(True, 8, frozenset({target}), (), 1),
        )
    with pytest.raises(SR5ReadinessError, match="disabled SR5"):
        plan_sr5_group_sizes(
            [_selected(target)], config=SR5KBoostConfig(target_bucket_keys=frozenset({target}))
        )


def test_trainer_rejects_enabled_kboost_before_art_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ("loan_repayment_query", "Escalate")
    registered = False

    async def unexpected_register(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal registered
        registered = True
        raise AssertionError("ART registration must not occur")

    monkeypatch.setattr("phase6.art.train_grpo.register_model_with_backend", unexpected_register)
    with pytest.raises(SR5KBoostRuntimeBlocked, match="heterogeneous K"):
        asyncio.run(
            train_grpo(
                model_config=cast(Any, object()),
                backend_config=cast(Any, object()),
                train_config=GRPOTrainConfig(sr5_k_boost=_enabled_config(target)),
                simulator=object(),
                reward_clients=cast(Any, object()),
            )
        )
    assert registered is False
