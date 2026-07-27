from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import phase6.s4r2_sr5_combined_k8_probe as combined_probe
import pytest
from phase6.s4r2_sr5_combined_k8_probe import (
    BINDING_ID,
    CONFIG_SHA256,
    FREEZE_FILE,
    SUPPLEMENTAL_FILE,
    CombinedK8ProbeError,
    analyze_rollouts,
    build_panel,
    build_shards,
    load_frozen_panel,
    materialize_frozen_preflight,
    validate_frozen_preflight,
    validate_persisted_probe_results,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("combined-k8")
    data, evidence = root / "data", root / "evidence"
    result = materialize_frozen_preflight(data_dir=data, evidence_dir=evidence)
    assert result["task_count"] == 120
    return data, evidence


def test_exact_panel_membership_byte_identity_exclusion_and_shards(
    frozen: tuple[Path, Path],
) -> None:
    data, _ = frozen
    panel = load_frozen_panel(data_dir=data)
    source_lines = (data / SUPPLEMENTAL_FILE).read_bytes().splitlines(keepends=True)

    assert len(panel) == len(source_lines) == 120
    assert {(row["cell"], row["level"]) for row in panel}.__len__() == 15
    assert all(
        sum(row["cell"] == cell and row["level"] == level for row in panel) == 8
        for cell in {row["cell"] for row in panel}
        for level in ("L1", "L2", "L3")
    )
    assert {row["task_id"] for row in panel}.isdisjoint(
        {f"sr5w1_sr5w1-{number:03d}" for number in range(72, 88)}
    )
    assert [row["source_row_sha256"] for row in panel] == [
        __import__("hashlib").sha256(line).hexdigest() for line in source_lines
    ]
    assert all(row["canonical_task_sha256"] == row["source_row_sha256"] for row in panel)
    assert sum(row["source_role"] == "new_redesign" for row in panel) == 16
    assert sum(row["source_role"] == "immutable_wave1_retained_l3" for row in panel) == 8

    shards = build_shards(panel)
    assert {len(rows) for rows in shards.values()} == {60}
    assert set(row["task_id"] for rows in shards.values() for row in rows) == {
        row["task_id"] for row in panel
    }
    for rows in shards.values():
        assert all(
            sum(row["cell"] == cell and row["level"] == level for row in rows) == 4
            for cell in {row["cell"] for row in panel}
            for level in ("L1", "L2", "L3")
        )


def test_deterministic_rerun_and_reward_binding(frozen: tuple[Path, Path], tmp_path: Path) -> None:
    data, evidence = frozen
    second_data, second_evidence = tmp_path / "data", tmp_path / "evidence"
    materialize_frozen_preflight(data_dir=second_data, evidence_dir=second_evidence)

    for first, second in ((data, second_data), (evidence, second_evidence)):
        assert sorted(
            path.relative_to(first) for path in first.rglob("*") if path.is_file()
        ) == sorted(path.relative_to(second) for path in second.rglob("*") if path.is_file())
        for path in (item for item in first.rglob("*") if item.is_file()):
            assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()
    freeze = json.loads((data / FREEZE_FILE).read_bytes())
    assert freeze["runtime"]["reward_binding"] == {
        "reward_version": "phase6_reward_v3_terminal_gated_outcome",
        "config_sha256": CONFIG_SHA256,
        "frozen_nli_sha256": "sha256:b702ce71b39f6188dbce3b297ec25c5394a4254b0c38b602ba57d93a06b11def",
        "binding_id": BINDING_ID,
    }
    assert validate_frozen_preflight(data_dir=data, evidence_dir=evidence)["rollout_count"] == 960


def _synthetic_rows(data: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    panel = load_frozen_panel(data_dir=data)
    payloads = {
        item["task_id"]: json.loads(line)
        for item, line in zip(
            panel, (data / SUPPLEMENTAL_FILE).read_bytes().splitlines(), strict=True
        )
    }
    details: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    for item in panel:
        task = payloads[item["task_id"]]
        for index in range(8):
            terminal = item["expected_terminal_action"]
            common = {
                "task_id": item["task_id"],
                "rollout_index": index,
                "expected_terminal_action": terminal,
                "terminated_by": terminal,
                "task_type": task["task_type"],
            }
            details.append({**common, "strict_success": False, "r_complete": 0.0})
            trajectories.append(
                {
                    **common,
                    "trajectory": {
                        "task_id": item["task_id"],
                        "turns": [
                            {"turn_index": 0, "role": "user", "content": task["opening_message"]},
                            {
                                "turn_index": 1,
                                "role": "assistant",
                                "content": "<synthetic>",
                                "analysis": "synthetic",
                                "action": {"action_type": terminal, "body": "synthetic"},
                            },
                        ],
                    },
                    "actual_final_state": task["db_init_state"],
                    "metrics": {},
                }
            )
    return details, trajectories


def test_v3_analyzer_uses_state_and_exact_structured_terminal_only(
    frozen: tuple[Path, Path],
) -> None:
    data, _ = frozen
    detail, trajectories = _synthetic_rows(data)
    panel = load_frozen_panel(data_dir=data)
    first_task = panel[0]["task_id"]
    # Give one task exactly 2/8 terminal-gated completions.  Its legacy
    # strict_success remains false everywhere and therefore cannot route it.
    for row in trajectories:
        if row["task_id"] == first_task and row["rollout_index"] >= 2:
            row["trajectory"]["turns"][-1]["action"]["action_type"] = "Escalate"
            if row["terminated_by"] == "Escalate":
                row["trajectory"]["turns"][-1]["action"]["action_type"] = "Finish"
    analyzed, report = analyze_rollouts(
        panel=panel, detail_rows=detail, trajectory_rows=trajectories
    )

    first = [row for row in analyzed if row["task_id"] == first_task]
    assert sum(row["r_complete"] == 1.0 for row in first) == 2
    assert {row["authoritative_route_status"] for row in first} == {
        "GRADIENT_ELIGIBLE_CANDIDATE_ONLY"
    }
    assert report["task_success_counts"][first_task] == 2
    assert report["legacy_strict_success_not_used"] is True
    assert all(row["candidate_only"] for row in analyzed)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (
            lambda detail, trajectory: trajectory["trajectory"].pop("turns"),
            "missing_or_malformed_structured_action",
        ),
        (
            lambda detail, trajectory: trajectory["trajectory"]["turns"][-1]["action"].update(
                {"action_type": "unknown"}
            ),
            "missing_or_malformed_structured_action",
        ),
        (
            lambda detail, trajectory: (
                trajectory.update({"terminated_by": "max_turns"})
                or detail.update({"terminated_by": "max_turns"})
            ),
            "reported_structured_disagreement",
        ),
        (
            lambda detail, trajectory: trajectory["trajectory"]["turns"][-1]["action"].update(
                {"action_type": "Finish"}
            ),
            "reported_structured_disagreement",
        ),
    ],
)
def test_v3_analyzer_fail_closed_terminal_cases(
    frozen: tuple[Path, Path], mutation: Any, reason: str
) -> None:
    data, _ = frozen
    detail, trajectories = _synthetic_rows(data)
    mutation(detail[0], trajectories[0])
    analyzed, _ = analyze_rollouts(
        panel=load_frozen_panel(data_dir=data), detail_rows=detail, trajectory_rows=trajectories
    )
    mutated = next(
        row
        for row in analyzed
        if (row["task_id"], row["rollout_index"]) == (detail[0]["task_id"], 0)
    )
    assert mutated["r_terminal"] == mutated["r_complete"] == 0.0
    assert mutated["terminal_validity_reason"] == reason


def test_hard_violation_is_zero(frozen: tuple[Path, Path]) -> None:
    data, _ = frozen
    detail, trajectories = _synthetic_rows(data)
    detail[0]["terminated_by"] = trajectories[0]["terminated_by"] = "hard_violation"
    detail[0]["failure_class"] = "hard_violation"
    analyzed, _ = analyze_rollouts(
        panel=load_frozen_panel(data_dir=data), detail_rows=detail, trajectory_rows=trajectories
    )
    mutated = next(
        row
        for row in analyzed
        if (row["task_id"], row["rollout_index"]) == (detail[0]["task_id"], 0)
    )
    assert mutated["hard_violation"] is True
    assert mutated["r_complete"] == 0.0


def test_analyzer_rejects_incomplete_duplicate_and_cross_file_mutation(
    frozen: tuple[Path, Path],
) -> None:
    data, _ = frozen
    panel = load_frozen_panel(data_dir=data)
    details, trajectories = _synthetic_rows(data)
    with pytest.raises(CombinedK8ProbeError, match="exact complete"):
        analyze_rollouts(panel=panel, detail_rows=details[:-1], trajectory_rows=trajectories)
    with pytest.raises(CombinedK8ProbeError, match="duplicate detail"):
        analyze_rollouts(
            panel=panel, detail_rows=[*details, details[0]], trajectory_rows=trajectories
        )
    details[0]["expected_terminal_action"] = "Finish"
    with pytest.raises(CombinedK8ProbeError, match="detail/trajectory disagreement"):
        analyze_rollouts(panel=panel, detail_rows=details, trajectory_rows=trajectories)


def test_legacy_strict_success_cannot_override_terminal_disagreement(
    frozen: tuple[Path, Path],
) -> None:
    data, _ = frozen
    details, trajectories = _synthetic_rows(data)
    details[0]["strict_success"] = True
    trajectories[0]["trajectory"]["turns"][-1]["action"]["action_type"] = "Finish"
    # The first panel task is FinishWithRefusal, so a state-correct legacy
    # success flag cannot survive the structured terminal disagreement.
    analyzed, report = analyze_rollouts(
        panel=load_frozen_panel(data_dir=data), detail_rows=details, trajectory_rows=trajectories
    )
    mutated = next(
        row
        for row in analyzed
        if (row["task_id"], row["rollout_index"]) == (details[0]["task_id"], 0)
    )
    assert mutated["r_complete"] == 0.0
    assert mutated["terminal_validity_reason"] == "reported_structured_disagreement"
    assert report["legacy_strict_success_not_used"] is True


def test_preflight_evidence_hash_gate_rejects_freeze_mutation(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    data, evidence = frozen
    copied_data, copied_evidence = tmp_path / "data", tmp_path / "evidence"
    shutil.copytree(data, copied_data)
    shutil.copytree(evidence, copied_evidence)
    freeze = json.loads((copied_data / FREEZE_FILE).read_bytes())
    freeze["input_hashes"][0]["sha256"] = "0" * 64
    (copied_data / FREEZE_FILE).write_text(
        json.dumps(freeze, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with pytest.raises(
        CombinedK8ProbeError, match="freeze runtime, code, or source identity drift"
    ):
        validate_frozen_preflight(data_dir=copied_data, evidence_dir=copied_evidence)


@pytest.mark.parametrize("root_name", ("data", "evidence"))
def test_preflight_ledger_rejects_dangling_symlinks(
    frozen: tuple[Path, Path], tmp_path: Path, root_name: str
) -> None:
    data, evidence = frozen
    copied_data, copied_evidence = tmp_path / "data", tmp_path / "evidence"
    shutil.copytree(data, copied_data)
    shutil.copytree(evidence, copied_evidence)
    link = (copied_data if root_name == "data" else copied_evidence) / "dangling-ledger-link"
    try:
        link.symlink_to("does-not-exist")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"platform does not permit symlink regression setup: {exc}")
    assert link.is_symlink()
    assert not link.exists()
    with pytest.raises(CombinedK8ProbeError, match="refuses symlinked artifacts"):
        validate_frozen_preflight(data_dir=copied_data, evidence_dir=copied_evidence)


def _write_canonical(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def _source_pin_fixture(data: Path, tmp_path: Path) -> dict[str, Any]:
    """Construct only synthetic contract bytes; no actual receipt or source pin is used."""

    freeze = json.loads((data / FREEZE_FILE).read_bytes())
    source_root = tmp_path / "source-root"
    source_path = source_root / combined_probe.SOURCE_PIN_MODULE_PATH
    source_path.parent.mkdir(parents=True)
    source_bytes = (combined_probe.REPO_ROOT / combined_probe.SOURCE_PIN_MODULE_PATH).read_bytes()
    if combined_probe.ACCEPTED_EXECUTION_RECEIPT_SHA256 is not None:
        source_bytes = source_bytes.replace(
            combined_probe._post_pin_assignment(combined_probe.ACCEPTED_EXECUTION_RECEIPT_SHA256),
            combined_probe._PRE_PIN_ASSIGNMENT,
        )
    source_path.write_bytes(source_bytes)
    run = tmp_path / "synthetic-successor"
    run.mkdir()
    contract = freeze["remote_identity_contract"]
    frozen_inputs = combined_probe._frozen_input_hashes(data, freeze)
    identities = {
        name: {
            "path": remote_path,
            "tree_sha256": combined_probe._sha(name.encode()),
            "file_count": 1,
        }
        for name, remote_path in contract["remote_paths"].items()
    }
    for name, frozen_source_path in combined_probe.REMOTE_FILE_IDENTITY_SOURCES.items():
        identities[name]["tree_sha256"] = combined_probe._single_file_tree_sha256(
            contract["remote_paths"][name], frozen_inputs[frozen_source_path.as_posix()]
        )
    baseline = {
        "algorithm": contract["algorithm"],
        "probe_id": BINDING_ID,
        "remote_host": "synthetic.gpu.internal",
        "remote_account": "synthetic-operator",
        "sync_lineage": "synthetic-pre-pin-sync",
        "sync_tree_sha256": "a" * 64,
        "stage": contract["stage"],
        "frozen_input_hashes": frozen_inputs,
        "identities": identities,
        "stream1_file_sha256": contract["stream1_file_sha256"],
    }
    baseline_path = run / combined_probe.BASELINE_STAGE0_MANIFEST_FILE
    ledger_path = run / combined_probe.BASELINE_STAGE0_LEDGER_FILE
    _write_canonical(baseline_path, baseline)
    _write_canonical(
        ledger_path,
        {"remote_identity_manifest.json": combined_probe._sha(baseline_path.read_bytes())},
    )
    receipt = {
        "schema_version": 2,
        "probe_id": BINDING_ID,
        "authorization_scope": "STAGE_1_K8_ROLLOUT_ONLY",
        "remote_host": baseline["remote_host"],
        "remote_account": baseline["remote_account"],
        "pre_pin_sync_lineage": baseline["sync_lineage"],
        "pre_pin_sync_tree_sha256": baseline["sync_tree_sha256"],
        "execution_date": "2026-07-24",
        "baseline_stage0_manifest_sha256": combined_probe._sha(baseline_path.read_bytes()),
        "baseline_stage0_root_ledger_sha256": combined_probe._sha(ledger_path.read_bytes()),
        "frozen_input_hashes": frozen_inputs,
        "runtime": freeze["runtime"],
        "source_pin_transition_contract_version": combined_probe.SOURCE_PIN_TRANSITION_CONTRACT_VERSION,
    }
    receipt_path = run / "owner_execution_receipt.json"
    _write_canonical(receipt_path, receipt)
    transition_path = run / combined_probe.SOURCE_PIN_TRANSITION_FILE
    transition = combined_probe.create_source_pin_transition_artifact(
        data_dir=data,
        baseline_stage0_manifest_path=baseline_path,
        baseline_stage0_ledger_path=ledger_path,
        owner_receipt_path=receipt_path,
        output_path=transition_path,
        root=source_root,
    )
    source_path.write_bytes(
        source_path.read_bytes().replace(
            combined_probe._PRE_PIN_ASSIGNMENT,
            transition["post_pin_assignment"].encode("ascii"),
        )
    )
    validated_transition = combined_probe.validate_source_pin_transition(
        data_dir=data,
        transition_path=transition_path,
        owner_receipt_path=receipt_path,
        root=source_root,
    )
    validated_baseline = combined_probe._validate_baseline_stage0_identity(
        data_dir=data,
        freeze=freeze,
        transition=validated_transition,
        manifest_path=baseline_path,
        ledger_path=ledger_path,
    )
    validated_receipt = combined_probe._validate_execution_receipt(
        data_dir=data,
        run_dir=run,
        freeze=freeze,
        transition=validated_transition,
        baseline=validated_baseline,
    )
    post = {
        "schema_version": 1,
        "contract_version": combined_probe.POST_PIN_REMOTE_IDENTITY_CONTRACT_VERSION,
        "probe_id": BINDING_ID,
        "stage": "POST_PIN_CPU_DISK_REMOTE_IDENTITY_ONLY",
        "algorithm": contract["algorithm"],
        "baseline_stage0_manifest_sha256": transition["baseline_stage0_manifest_sha256"],
        "baseline_stage0_root_ledger_sha256": transition["baseline_stage0_root_ledger_sha256"],
        "source_pin_transition_sha256": combined_probe._sha(transition_path.read_bytes()),
        "source_pin_transition_contract_version": combined_probe.SOURCE_PIN_TRANSITION_CONTRACT_VERSION,
        "remote_host": baseline["remote_host"],
        "remote_account": baseline["remote_account"],
        "post_pin_sync_lineage": "synthetic-post-pin-sync",
        "post_pin_sync_tree_sha256": "b" * 64,
        "frozen_input_hashes": frozen_inputs,
        "identities": {
            **identities,
            "combined_probe_code": {
                "path": contract["remote_paths"]["combined_probe_code"],
                "tree_sha256": combined_probe._single_file_tree_sha256(
                    contract["remote_paths"]["combined_probe_code"],
                    transition["post_pin_module_sha256"],
                ),
                "file_count": 1,
                "post_pin_module_sha256": transition["post_pin_module_sha256"],
            },
        },
        "stream1_file_sha256": contract["stream1_file_sha256"],
    }
    post_path = run / combined_probe.POST_PIN_REMOTE_IDENTITY_FILE
    _write_canonical(post_path, post)
    return {
        "baseline": validated_baseline,
        "baseline_path": baseline_path,
        "data": data,
        "freeze": freeze,
        "ledger_path": ledger_path,
        "post_path": post_path,
        "receipt": validated_receipt,
        "receipt_path": receipt_path,
        "root": source_root,
        "run": run,
        "source_path": source_path,
        "transition": validated_transition,
        "transition_path": transition_path,
    }


def _validate_post_fixture(fixture: dict[str, Any]) -> None:
    combined_probe._validate_post_pin_remote_identity_manifest(
        data_dir=fixture["data"],
        run_dir=fixture["run"],
        freeze=fixture["freeze"],
        receipt=fixture["receipt"],
        transition=fixture["transition"],
        baseline=fixture["baseline"],
    )


def test_source_pin_transition_reconstructs_exact_one_line(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    assert (
        fixture["transition"]["pre_pin_module_sha256"]
        != fixture["transition"]["post_pin_module_sha256"]
    )
    _validate_post_fixture(fixture)


def test_source_pin_transition_rejects_any_other_source_byte(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    source = fixture["source_path"]
    source.write_bytes(source.read_bytes().replace(b"CPU-only SR5", b"CPU-only XSR5", 1))
    with pytest.raises(CombinedK8ProbeError, match="differs from frozen pre-pin"):
        combined_probe.validate_source_pin_transition(
            data_dir=fixture["data"],
            transition_path=fixture["transition_path"],
            owner_receipt_path=fixture["receipt_path"],
            root=fixture["root"],
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("receipt", "exact owner receipt bytes"),
        ("pre_pin", "does not bind frozen pre-pin"),
        ("post_pin", "differs from frozen pre-pin"),
    ],
)
def test_source_pin_transition_rejects_wrong_receipt_or_digest(
    frozen: tuple[Path, Path], tmp_path: Path, mutation: str, message: str
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    if mutation == "receipt":
        receipt = json.loads(fixture["receipt_path"].read_text())
        receipt["execution_date"] = "2026-07-25"
        _write_canonical(fixture["receipt_path"], receipt)
    else:
        transition = json.loads(fixture["transition_path"].read_text())
        transition[f"{mutation}_module_sha256"] = "0" * 64
        _write_canonical(fixture["transition_path"], transition)
    with pytest.raises(CombinedK8ProbeError, match=message):
        combined_probe.validate_source_pin_transition(
            data_dir=fixture["data"],
            transition_path=fixture["transition_path"],
            owner_receipt_path=fixture["receipt_path"],
            root=fixture["root"],
        )


@pytest.mark.parametrize("mutation", ("missing", "extra", "non_module_drift"))
def test_post_pin_identity_rejects_missing_extra_or_changed_identity(
    frozen: tuple[Path, Path], tmp_path: Path, mutation: str
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    post = json.loads(fixture["post_path"].read_text())
    if mutation == "missing":
        post["identities"].pop("agent_model")
    elif mutation == "extra":
        post["identities"]["unexpected"] = dict(post["identities"]["agent_model"])
    else:
        post["identities"]["agent_model"]["tree_sha256"] = "d" * 64
    _write_canonical(fixture["post_path"], post)
    with pytest.raises(CombinedK8ProbeError, match=r"path set differs|non-module identity drifted"):
        _validate_post_fixture(fixture)


@pytest.mark.parametrize("mutation", ("arbitrary", "baseline_retained", "mismatched_successor"))
def test_post_pin_probe_tree_requires_exact_successor_digest(
    frozen: tuple[Path, Path], tmp_path: Path, mutation: str
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    post = json.loads(fixture["post_path"].read_text())
    record = post["identities"]["combined_probe_code"]
    path = record["path"]
    if mutation == "arbitrary":
        record["tree_sha256"] = "0" * 64
    elif mutation == "baseline_retained":
        record["tree_sha256"] = fixture["baseline"]["identities"]["combined_probe_code"][
            "tree_sha256"
        ]
    else:
        record["tree_sha256"] = combined_probe._single_file_tree_sha256(path, "f" * 64)
    _write_canonical(fixture["post_path"], post)
    with pytest.raises(CombinedK8ProbeError, match="combined-probe identity differs"):
        _validate_post_fixture(fixture)


def test_baseline_probe_tree_rejects_arbitrary_digest(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    baseline = json.loads(fixture["baseline_path"].read_text())
    baseline["identities"]["combined_probe_code"]["tree_sha256"] = "0" * 64
    _write_canonical(fixture["baseline_path"], baseline)
    _write_canonical(
        fixture["ledger_path"],
        {
            "remote_identity_manifest.json": combined_probe._sha(
                fixture["baseline_path"].read_bytes()
            )
        },
    )
    transition = dict(fixture["transition"])
    transition["baseline_stage0_manifest_sha256"] = combined_probe._sha(
        fixture["baseline_path"].read_bytes()
    )
    transition["baseline_stage0_root_ledger_sha256"] = combined_probe._sha(
        fixture["ledger_path"].read_bytes()
    )
    with pytest.raises(
        CombinedK8ProbeError, match="file-root tree is malformed: combined_probe_code"
    ):
        combined_probe._validate_baseline_stage0_identity(
            data_dir=fixture["data"],
            freeze=fixture["freeze"],
            transition=transition,
            manifest_path=fixture["baseline_path"],
            ledger_path=fixture["ledger_path"],
        )


@pytest.mark.parametrize("mutation", ("ledger", "manifest"))
def test_baseline_stage0_rejects_stale_ledger_or_manifest(
    frozen: tuple[Path, Path], tmp_path: Path, mutation: str
) -> None:
    fixture = _source_pin_fixture(frozen[0], tmp_path)
    if mutation == "ledger":
        _write_canonical(fixture["ledger_path"], {"remote_identity_manifest.json": "0" * 64})
    else:
        baseline = json.loads(fixture["baseline_path"].read_text())
        baseline["remote_host"] = "stale.example"
        _write_canonical(fixture["baseline_path"], baseline)
    with pytest.raises(
        CombinedK8ProbeError, match="baseline Stage0 manifest or root ledger is stale"
    ):
        combined_probe._validate_baseline_stage0_identity(
            data_dir=fixture["data"],
            freeze=fixture["freeze"],
            transition=fixture["transition"],
            manifest_path=fixture["baseline_path"],
            ledger_path=fixture["ledger_path"],
        )


def test_old_result_evidence_without_successor_artifacts_fails_closed(
    frozen: tuple[Path, Path], tmp_path: Path
) -> None:
    run = tmp_path / "old-result"
    run.mkdir()
    with pytest.raises(CombinedK8ProbeError, match=r"source_pin_transition\.json"):
        validate_persisted_probe_results(data_dir=frozen[0], run_dir=run)


def test_runner_native_config_rejects_each_frozen_control(frozen: tuple[Path, Path]) -> None:
    data, _ = frozen
    freeze = json.loads((data / FREEZE_FILE).read_bytes())
    receipt = {"execution_date": "2026-07-24"}
    expected = freeze["runtime"]["runner_native_config"]
    base = {
        **expected,
        "split_manifest": freeze["runtime"]["shard_specific_runner_fields"]["split_manifest"]["0"],
        "out_dir": "/durable/synthetic/shard0",
        "probe_date": receipt["execution_date"],
        "batch_queue_stats": {},
        "merged_corpus_task_count": 120,
    }
    for key in expected:
        changed = dict(base)
        changed[key] = "__runtime_drift__"
        with pytest.raises(CombinedK8ProbeError, match="runner-native runtime differs"):
            combined_probe._validate_runner_config(
                config=changed,
                shard=0,
                shard_dir=Path("/durable/synthetic/shard0"),
                receipt=receipt,
                freeze=freeze,
            )


def test_module_does_not_initialize_cuda_or_provider() -> None:
    assert "vllm" not in sys.modules
    assert build_panel(validate_prerequisites=False)
