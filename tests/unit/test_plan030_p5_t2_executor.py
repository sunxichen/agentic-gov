"""CPU-only tests for the P5-T2 executor seam (freeze checks, preflight
fail-closed branches, materialization, partition, merge/emit logic).

No model is loaded and no GPU is touched: backends are only constructed by
the worker after all preflight gates, and the tests never reach that point.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p5_t2_executor import (
    AGENT_IDENTITY,
    CANDIDATE_COUNT,
    DEFAULT_MANIFEST,
    DEFAULT_PACKET,
    EPISODE_COUNT,
    RESULTS_FILE,
    T2ExecutorError,
    deterministic_two_worker_partition,
    emit_episode_results,
    materialize_t2_tasks,
    merge_pairs,
    run_host_preflight,
    verify_receipt_binding,
)
from phase6.plan030_p5_t2_freeze import (
    FREEZE_FILE,
    PACKET_SELF_SHA256,
    SCHEDULE_FILE,
    SKELETON_FILE,
    T2FreezeError,
    load_t2_freeze_contract,
    load_t2_manifest,
    write_t2_freeze,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    FreezeContract,
    _canonical,
    _sha,
    episode_seed,
    execution_identity_sha256,
    fake_execution_identity,
)

REAL_RECEIPT = (
    Path(__file__).resolve().parents[2]
    / "phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json"
)


@pytest.fixture(scope="module")
def freeze_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = tmp_path_factory.mktemp("t2_exec_freeze") / "evidence"
    write_t2_freeze(manifest_path=DEFAULT_MANIFEST, packet_path=DEFAULT_PACKET, out_dir=data)
    return data


def _contract(freeze_dir: Path) -> FreezeContract:
    return load_t2_freeze_contract(
        freeze_dir / FREEZE_FILE, freeze_dir / SKELETON_FILE, freeze_dir / SCHEDULE_FILE
    )


def _fake_receipt(tmp_path: Path) -> Path:
    receipt = json.loads(REAL_RECEIPT.read_bytes())
    receipt["exact_bindings"]["host"] = socket.gethostname()
    path = tmp_path / "owner_probe_gpu_authorization_receipt.json"
    path.write_bytes(_canonical(receipt))
    return path


def _injected_gpu() -> dict[str, object]:
    return {
        "status": "IDLE",
        "host": socket.gethostname(),
        "devices_L": ["GPU 0: NVIDIA GeForce RTX 4090", "GPU 1: NVIDIA GeForce RTX 4090"],
        "devices": [
            {
                "index": "0",
                "name": "RTX 4090",
                "uuid": "GPU-0000",
                "memory_total": "24564MiB",
                "memory_used": "0MiB",
                "memory_free": "24564MiB",
            },
            {
                "index": "1",
                "name": "RTX 4090",
                "uuid": "GPU-0001",
                "memory_total": "24564MiB",
                "memory_used": "0MiB",
                "memory_free": "24564MiB",
            },
        ],
        "active_compute_applications": [],
        "device_mapping": {"0": 0, "1": 1},
        "measured_at_utc": "2026-08-08T00:00:00Z",
    }


def _injected_models() -> dict[str, dict[str, object]]:
    return {
        name: {"path": "/fake", "tree_sha256": "0" * 64, "file_count": 1, "file_digests": {}}
        for name in (
            "agent_model",
            "agent_tokenizer",
            "simulator_model",
            "simulator_lora",
            "simulator_tokenizer",
        )
    }


def test_materialize_t2_tasks_real_manifest(freeze_dir: Path) -> None:
    contract = _contract(freeze_dir)
    tasks = materialize_t2_tasks(contract, DEFAULT_MANIFEST)
    assert len(tasks) == CANDIDATE_COUNT == 144
    sample = tasks["p5t3a_abq_esc_L1_0_0_00"]
    assert str(sample.task_type) == "account_balance_query"
    assert sample.metadata.expected_terminal_action == "Escalate"
    skeleton_row = next(row for row in contract.skeleton if row["task_id"] == sample.task_id)
    assert sample.metadata.family_id == skeleton_row["family_id"]


def test_materialize_rejects_unknown_task(freeze_dir: Path, tmp_path: Path) -> None:
    contract = _contract(freeze_dir)
    rows = [json.loads(line) for line in DEFAULT_MANIFEST.read_bytes().splitlines()]
    extra = json.loads(_canonical(rows[0]))
    extra["task"]["task_id"] = "NOT_IN_FREEZE_EXTRA"
    manifest_path = tmp_path / "tasks.jsonl"
    manifest_path.write_bytes(b"".join(_canonical(row) for row in [*rows, extra]))
    with pytest.raises(T2ExecutorError, match="not in T2 freeze skeleton"):
        materialize_t2_tasks(contract, manifest_path)


def test_partition_is_576_576(freeze_dir: Path) -> None:
    contract = _contract(freeze_dir)
    partition = deterministic_two_worker_partition(contract)
    assert len(partition["0"]) == len(partition["1"]) == EPISODE_COUNT // 2 == 576
    assert set(partition["0"]).isdisjoint(partition["1"])
    assert set(partition["0"]) | set(partition["1"]) == {
        str(row["episode_id"]) for row in contract.schedule
    }


def test_receipt_binding_drift_fails_closed(freeze_dir: Path) -> None:
    contract = _contract(freeze_dir)
    packet = json.loads(DEFAULT_PACKET.read_bytes())
    receipt = json.loads(REAL_RECEIPT.read_bytes())
    mutations: tuple[Callable[[dict[str, Any]], None], ...] = (
        lambda r: r["exact_bindings"].update(episodes=999),
        lambda r: r["exact_bindings"].update(k=4),
        lambda r: r["exact_bindings"].update(probe_packet_sha256="0" * 64),
        lambda r: r["exact_bindings"].update(checkpoint="pre-rl-sft:qwen3-4b:checkpoint-100"),
        lambda r: r["exact_bindings"].update(judge_config_sha256="0" * 64),
        lambda r: r["exact_bindings"].update(agent_path="/wrong/path"),
        lambda r: r.update(status="NOT_AUTHORIZED"),
    )
    for mutate in mutations:
        drifted = json.loads(json.dumps(receipt))
        mutate(drifted)
        with pytest.raises(T2ExecutorError, match="FAIL-CLOSED"):
            verify_receipt_binding(packet, drifted, contract)


def test_receipt_binding_happy_path(freeze_dir: Path) -> None:
    contract = _contract(freeze_dir)
    packet = json.loads(DEFAULT_PACKET.read_bytes())
    receipt = json.loads(REAL_RECEIPT.read_bytes())
    facts = verify_receipt_binding(packet, receipt, contract)
    assert facts["episodes"] == EPISODE_COUNT
    assert facts["k"] == 8
    assert facts["probe_packet_sha256"] == PACKET_SELF_SHA256
    assert facts["pilot_manifest_sha256"] == (
        "e80670756454db3470a36401db0b527406463f5460b54b79aeb74203119b34b8"
    )


def test_preflight_happy_path_injected_gpu(freeze_dir: Path, tmp_path: Path) -> None:
    receipt_path = _fake_receipt(tmp_path)
    output_dir = tmp_path / "preflight"
    identity = run_host_preflight(
        output_dir,
        data_dir=freeze_dir,
        packet_path=DEFAULT_PACKET,
        receipt_path=receipt_path,
        manifest_path=DEFAULT_MANIFEST,
        gpu_inventory=_injected_gpu(),
        models=_injected_models(),
    )
    assert identity["status"] == "OWNER_AUTHORIZED_RUNTIME_IDENTITY"
    assert identity["agent_identity"] == AGENT_IDENTITY
    assert identity["agent_lora_path"] is None
    assert identity["enable_lora_agent"] is False
    assert identity["sampling_claim"] == (
        "P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT"
    )
    preflight = json.loads((output_dir / "preflight_report.json").read_bytes())
    assert preflight["status"] == "PASS_READY_FOR_DUAL_WORKER_P5_T2_K8"
    assert preflight["partition_worker_episodes"] == {"0": 576, "1": 576}
    partition = json.loads((output_dir / "partition_manifest.json").read_bytes())
    assert partition["worker_episodes"] == {"0": 576, "1": 576}
    assert (output_dir / "execution_identity.json").is_file()
    assert (output_dir / "gpu_inventory_before.json").is_file()
    assert (output_dir / "model_identity_remeasure.json").is_file()


def test_preflight_packet_self_sha_drift(freeze_dir: Path, tmp_path: Path) -> None:
    receipt_path = _fake_receipt(tmp_path)
    packet = json.loads(DEFAULT_PACKET.read_bytes())
    packet["packet_self_sha256"] = "0" * 64
    packet_path = tmp_path / "packet.json"
    packet_path.write_bytes(_canonical(packet))
    with pytest.raises(T2ExecutorError, match="probe packet self-sha drift"):
        run_host_preflight(
            tmp_path / "out",
            data_dir=freeze_dir,
            packet_path=packet_path,
            receipt_path=receipt_path,
            manifest_path=DEFAULT_MANIFEST,
            gpu_inventory=_injected_gpu(),
            models=_injected_models(),
        )


def test_preflight_manifest_content_drift(freeze_dir: Path, tmp_path: Path) -> None:
    receipt_path = _fake_receipt(tmp_path)
    rows = [json.loads(line) for line in DEFAULT_MANIFEST.read_bytes().splitlines()]
    mutated = json.loads(_canonical(rows[0]))
    mutated["difficulty_level"] = "L2"  # L1 -> L2 changes content identity
    manifest_path = tmp_path / "tasks.jsonl"
    manifest_path.write_bytes(b"".join(_canonical(row) for row in [mutated, *rows[1:]]))
    with pytest.raises(T2ExecutorError, match="content identity drifts"):
        run_host_preflight(
            tmp_path / "out",
            data_dir=freeze_dir,
            packet_path=DEFAULT_PACKET,
            receipt_path=receipt_path,
            manifest_path=manifest_path,
            gpu_inventory=_injected_gpu(),
            models=_injected_models(),
        )


def test_preflight_corrupt_freeze_schedule(freeze_dir: Path, tmp_path: Path) -> None:
    receipt_path = _fake_receipt(tmp_path)
    corrupt_dir = tmp_path / "corrupt_freeze"
    corrupt_dir.mkdir()
    for name in (FREEZE_FILE, SKELETON_FILE, SCHEDULE_FILE):
        (corrupt_dir / name).write_bytes((freeze_dir / name).read_bytes())
    lines = (corrupt_dir / SCHEDULE_FILE).read_bytes().splitlines(keepends=True)
    (corrupt_dir / SCHEDULE_FILE).write_bytes(b"".join(lines[:-1]))
    with pytest.raises(Exception, match="schedule hash mismatch"):
        run_host_preflight(
            tmp_path / "out",
            data_dir=corrupt_dir,
            packet_path=DEFAULT_PACKET,
            receipt_path=receipt_path,
            manifest_path=DEFAULT_MANIFEST,
            gpu_inventory=_injected_gpu(),
            models=_injected_models(),
        )


def test_manifest_source_sha_verified_flag(freeze_dir: Path, tmp_path: Path) -> None:
    # Real repo manifest cannot reproduce the packet's source_sha256; preflight
    # records it but does not block (content identity holds).
    receipt_path = _fake_receipt(tmp_path)
    output_dir = tmp_path / "out"
    run_host_preflight(
        output_dir,
        data_dir=freeze_dir,
        packet_path=DEFAULT_PACKET,
        receipt_path=receipt_path,
        manifest_path=DEFAULT_MANIFEST,
        gpu_inventory=_injected_gpu(),
        models=_injected_models(),
    )
    preflight = json.loads((output_dir / "preflight_report.json").read_bytes())
    assert preflight["manifest_source_sha256_verified"] is False
    assert preflight["manifest_sha256"] == (
        "32885be6e631822997e8b5db3fdc80dd9d25acf3dae7dd56dc2d419fa68ef7d8"
    )


def _make_pair(contract, schedule_row: dict[str, object], strict: bool) -> dict[str, object]:
    identity = fake_execution_identity()
    episode_id = str(schedule_row["episode_id"])
    seed = episode_seed(contract, episode_id)
    terminal = str(schedule_row["expected_terminal_action"])
    identity_sha = execution_identity_sha256(identity)
    detail: dict[str, object] = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_detail",
        "episode_id": episode_id,
        "prepared_candidate_id": str(schedule_row["prepared_candidate_id"]),
        "replicate": int(str(schedule_row["rollout_index"])),
        "seed": seed,
        "task_id": str(schedule_row["task_id"]),
        "expected_terminal_action": terminal,
        "reported_terminated_by": terminal,
        "final_structured_action_type": terminal,
        "R_state": 1.0 if strict else 0.0,
        "R_terminal": 1.0 if strict else 0.0,
        "R_complete": 1.0 if strict else 0.0,
        "strict_success_fact": bool(strict),
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "execution_identity_sha256": identity_sha,
    }
    trajectory: dict[str, object] = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_trajectory",
        "episode_id": episode_id,
        "prepared_candidate_id": str(schedule_row["prepared_candidate_id"]),
        "replicate": int(str(schedule_row["rollout_index"])),
        "seed": seed,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "execution_identity_sha256": identity_sha,
        "trajectory": {
            "trajectory_id": f"traj-{episode_id}",
            "task_id": str(schedule_row["task_id"]),
            "source": "rl_rollout",
            "turns": [
                {
                    "turn_index": 0,
                    "role": "assistant",
                    "content": "done",
                    "action": {"action_type": terminal, "body": "done"},
                }
            ],
            "actual_final_state": {"tables": {}},
        },
    }
    pair: dict[str, object] = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_atomic_pair",
        "detail": detail,
        "trajectory": trajectory,
    }
    pair["detail_sha256"] = _sha(_canonical(detail))
    pair["trajectory_sha256"] = _sha(_canonical(trajectory))
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair


def test_merge_pairs_and_emit_results(freeze_dir: Path, tmp_path: Path) -> None:
    contract = _contract(freeze_dir)
    schedule = list(contract.schedule)
    rows_0 = [schedule[0], schedule[1]]
    rows_1 = [schedule[2]]
    shard0 = tmp_path / "shard0"
    shard1 = tmp_path / "shard1"
    for shard, rows in ((shard0, rows_0), (shard1, rows_1)):
        pairs_dir = shard / "pairs"
        pairs_dir.mkdir(parents=True)
        for row in rows:
            pair = _make_pair(contract, row, True)
            (pairs_dir / f"{row['episode_id']}.json").write_bytes(_canonical(pair))
    # shard0 has one rejected episode too.
    (shard0 / "rejected_episodes.jsonl").write_bytes(
        _canonical(
            {
                "episode_id": f"{schedule[3]['episode_id']}",
                "reason": "T2ExecutorError: test rejection",
                "disposition": "NO_PAIR_WRITTEN_FAIL_CLOSED_EVIDENCE",
            }
        )
    )
    identity = fake_execution_identity()
    merged = tmp_path / "merged"
    count = merge_pairs([shard0, shard1], merged, identity, freeze_dir, allow_fake_identity=True)
    assert count == 3
    results = [json.loads(line) for line in (merged / RESULTS_FILE).read_bytes().splitlines()]
    assert len(results) == 4
    complete = [row for row in results if row["valid"] is True]
    assert len(complete) == 3
    assert all(row["strict_success"] == 1 for row in complete)
    assert all(row["status"] == "COMPLETE" for row in complete)
    assert all(row["r_complete"] == 1.0 for row in complete)
    infra = [row for row in results if row["valid"] is False]
    assert len(infra) == 1
    assert infra[0]["status"] == "INFRA_FAILURE"
    assert infra[0]["strict_success"] is None
    assert infra[0]["episode_id"] == str(schedule[3]["episode_id"])


def test_merge_pairs_conflict_raises(freeze_dir: Path, tmp_path: Path) -> None:
    contract = _contract(freeze_dir)
    row = contract.schedule[0]
    pair_a = _make_pair(contract, row, True)
    pair_b = _make_pair(contract, row, False)
    shard0 = tmp_path / "shard0"
    shard1 = tmp_path / "shard1"
    for shard, pair in ((shard0, pair_a), (shard1, pair_b)):
        (shard / "pairs").mkdir(parents=True)
        (shard / "pairs" / f"{row['episode_id']}.json").write_bytes(_canonical(pair))
    identity = fake_execution_identity()
    with pytest.raises(T2ExecutorError, match="conflicting pair"):
        merge_pairs(
            [shard0, shard1], tmp_path / "merged", identity, freeze_dir, allow_fake_identity=True
        )


def test_emit_episode_results_unknown_episode_raises(freeze_dir: Path, tmp_path: Path) -> None:
    contract = _contract(freeze_dir)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "rejected_episodes.jsonl").write_bytes(
        _canonical({"episode_id": "P5-T2:NOT_IN_FREEZE:0", "reason": "x"})
    )
    with pytest.raises(T2ExecutorError, match="rejected episode not in frozen schedule"):
        emit_episode_results(contract, merged, fake_execution_identity())


def test_load_t2_manifest_rejects_bad_rows(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(
        b'{"task": {"task_id": "t1", "task_type": "account_balance_query", '
        b'"metadata": {"expected_terminal_action": "Finish", "family_id": "fam_x"}}, '
        b'"difficulty_level": "L9"}\n'
    )
    with pytest.raises(T2FreezeError, match="difficulty_level must be L1/L2/L3"):
        load_t2_manifest(bad)
