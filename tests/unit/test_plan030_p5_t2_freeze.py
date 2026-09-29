"""CPU unit tests for the P5-T2 freeze builder (144 x 8, single arm)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from phase6.plan030_p5_t2_freeze import (
    AGENT_IDENTITY,
    CANDIDATE_COUNT,
    DEFAULT_MANIFEST,
    DEFAULT_PACKET,
    EPISODE_COUNT,
    FREEZE_FILE,
    PACKET_SELF_SHA256,
    SCHEDULE_FILE,
    SKELETON_FILE,
    WORKER_EPISODES,
    K,
    T2FreezeError,
    build_t2_schedule,
    build_t2_skeleton,
    episode_seed,
    load_t2_freeze_contract,
    load_t2_manifest,
    verify_freeze_self_hash,
    verify_t2_freeze,
    write_t2_freeze,
)
from phase6.plan030_p5_t2_probe_spec import canonical, sha256_bytes

CELLS = [
    f"{task_type}×{terminal}"
    for task_type in (
        "account_balance_query",
        "loan_repayment_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
    )
    for terminal in ("Finish", "Escalate", "FinishWithRefusal")
]


def _manifest_row(task_id: str, cell: str, difficulty: str) -> dict[str, object]:
    task_type, terminal = cell.split("×")
    family = f"fam_{abs(hash(task_id)):016x}"
    return {
        "difficulty_level": difficulty,
        "cell": cell,
        "expected_terminal_action": terminal,
        "family_id": family,
        "task": {
            "task_id": task_id,
            "task_type": task_type,
            "metadata": {"expected_terminal_action": terminal, "family_id": family},
        },
    }


def build_synthetic_manifest() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell_index, cell in enumerate(CELLS):
        for difficulty in ("L1", "L2", "L3"):
            for slot in range(4):
                rows.append(
                    _manifest_row(f"syn_{cell_index}_{difficulty}_{slot}", cell, difficulty)
                )
    assert len(rows) == 144
    return rows


def write_manifest(path: Path, rows: list[dict[str, object]]) -> str:
    payload = b"".join(canonical(row) for row in rows)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def build_synthetic_packet(rows: list[dict[str, object]]) -> dict[str, object]:
    raw = b"".join(canonical(row) for row in rows)
    entries = []
    for row in rows:
        task = row["task"]
        assert isinstance(task, dict)
        terminal = task["metadata"]["expected_terminal_action"]
        entries.append(
            {
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "terminal": terminal,
                "cell": f"{task['task_type']}×{terminal}",
                "difficulty_level": row["difficulty_level"],
                "family_id": task["metadata"]["family_id"],
            }
        )
    return {
        "document_type": "PLAN030_P5_T2_PROBE_REQUEST_PACKET",
        "packet_self_sha256": PACKET_SELF_SHA256,
        "k": K,
        "episodes": EPISODE_COUNT,
        "arm": {"checkpoint_identity": AGENT_IDENTITY},
        "judge_config": {
            "judge_config_sha256": "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
        },
        "task_manifest": {
            "manifest_sha256": sha256_bytes(canonical(entries)),
            "source_sha256": sha256_bytes(raw),
            "row_count": len(rows),
            "rows": entries,
        },
    }


def _write_synthetic_inputs(tmp_path: Path) -> tuple[Path, Path]:
    rows = build_synthetic_manifest()
    manifest_path = tmp_path / "tasks.jsonl"
    write_manifest(manifest_path, rows)
    packet_path = tmp_path / "packet.json"
    packet_path.write_bytes(canonical(build_synthetic_packet(rows)))
    return manifest_path, packet_path


def test_synthetic_build_verify_roundtrip(tmp_path: Path) -> None:
    manifest_path, packet_path = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "evidence"
    hashes = write_t2_freeze(manifest_path=manifest_path, packet_path=packet_path, out_dir=out_dir)
    assert set(hashes) == {
        "p5_t2_candidate_skeleton.jsonl",
        "p5_t2_episode_schedule.jsonl",
        "p5_t2_execution_freeze.json",
        "cpu_freeze_receipt.json",
    }
    verify = verify_t2_freeze(
        out_dir=out_dir, manifest_path=manifest_path, packet_path=packet_path
    )
    assert verify["status"] == "PASS"
    assert verify["schedule_rows"] == EPISODE_COUNT == 1152
    assert verify["partition"] == {"0": WORKER_EPISODES, "1": WORKER_EPISODES}
    contract = load_t2_freeze_contract(
        out_dir / FREEZE_FILE, out_dir / SKELETON_FILE, out_dir / SCHEDULE_FILE
    )
    assert len(contract.skeleton) == CANDIDATE_COUNT == 144
    assert len(contract.schedule) == EPISODE_COUNT == 1152
    freeze = json.loads((out_dir / FREEZE_FILE).read_bytes())
    assert freeze["status"] == "PREPARED"
    assert freeze["agent_identity"]["checkpoint_identity"] == AGENT_IDENTITY
    assert freeze["sampling"]["claim"] == "P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE"
    assert freeze["manifest_binding"]["source_sha256_verified"] is True


def test_real_manifest_packet_build_and_verify(tmp_path: Path) -> None:
    out_dir = tmp_path / "evidence"
    write_t2_freeze(manifest_path=DEFAULT_MANIFEST, packet_path=DEFAULT_PACKET, out_dir=out_dir)
    verify = verify_t2_freeze(
        out_dir=out_dir, manifest_path=DEFAULT_MANIFEST, packet_path=DEFAULT_PACKET
    )
    assert verify["status"] == "PASS"
    # The real pilot manifest reproduces the packet's manifest_sha256 (content
    # identity) but its raw bytes hash differently from the out-of-repo origin.
    rows, meta = load_t2_manifest(DEFAULT_MANIFEST)
    assert len(rows) == 144
    assert meta["manifest_sha256"] == "32885be6e631822997e8b5db3fdc80dd9d25acf3dae7dd56dc2d419fa68ef7d8"
    assert meta["source_sha256"] == "f2bb13dcce5956d34a2abeae34183872d54e70b95f51b8e7fc92069ca01e5633"
    freeze = json.loads((out_dir / FREEZE_FILE).read_bytes())
    assert freeze["manifest_binding"]["source_sha256_verified"] is False
    assert freeze["manifest_binding"]["orchestrator_decision_required"] is True
    assert freeze["manifest_binding"]["packet_source_sha256"] == (
        "e80670756454db3470a36401db0b527406463f5460b54b79aeb74203119b34b8"
    )


def test_manifest_sha_mismatch_raises(tmp_path: Path) -> None:
    rows = build_synthetic_manifest()
    manifest_path = tmp_path / "tasks.jsonl"
    packet_path = tmp_path / "packet.json"
    write_manifest(manifest_path, rows)
    packet_path.write_bytes(canonical(build_synthetic_packet(rows)))
    # Mutate one row's task_id: manifest content identity changes.
    mutated = [dict(row) for row in rows]
    task = dict(cast(Mapping[str, object], mutated[0]["task"]))
    task["task_id"] = "syn_MUTATED_0_0_0"
    mutated[0]["task"] = task
    write_manifest(manifest_path, mutated)
    with pytest.raises(T2FreezeError, match="manifest_sha256 drifts from packet"):
        write_t2_freeze(
            manifest_path=manifest_path, packet_path=packet_path, out_dir=tmp_path / "ev"
        )


def test_missing_cell_raises(tmp_path: Path) -> None:
    rows = build_synthetic_manifest()
    # Replace cell 0's 12 rows with cell 1 duplicates (fresh ids): cell 0 empty.
    mutated: list[dict[str, object]] = []
    for row in rows:
        if str(row["cell"]) == CELLS[0]:
            continue
        mutated.append(row)
    assert len(mutated) == 132
    for slot in range(12):
        filler = json.loads(canonical(_manifest_row("syn_filler", CELLS[1], "L1")))
        task = dict(cast(Mapping[str, object], filler["task"]))
        task["task_id"] = f"syn_filler_{slot}"
        filler["task"] = task
        mutated.append(filler)
    assert len(mutated) == 144
    manifest_path = tmp_path / "tasks.jsonl"
    packet_path = tmp_path / "packet.json"
    write_manifest(manifest_path, mutated)
    packet_path.write_bytes(canonical(build_synthetic_packet(mutated)))
    with pytest.raises(T2FreezeError, match="12-cell coverage FAIL-CLOSED"):
        write_t2_freeze(
            manifest_path=manifest_path, packet_path=packet_path, out_dir=tmp_path / "ev"
        )


def test_invalid_difficulty_raises(tmp_path: Path) -> None:
    rows = build_synthetic_manifest()
    bad = json.loads(canonical(rows[0]))
    bad["difficulty_level"] = "L4"
    manifest_path = tmp_path / "tasks.jsonl"
    manifest_path.write_bytes(b"".join(canonical(row) for row in [bad, *rows[1:]]))
    with pytest.raises(T2FreezeError, match="difficulty_level must be L1/L2/L3"):
        load_t2_manifest(manifest_path)


def test_schedule_row_count_mismatch_raises(tmp_path: Path) -> None:
    manifest_path, _packet = _write_synthetic_inputs(tmp_path)
    rows, meta = load_t2_manifest(manifest_path)
    skeleton = build_t2_skeleton(
        rows, manifest_sha256=meta["manifest_sha256"], packet_self_sha256=PACKET_SELF_SHA256
    )
    with pytest.raises(T2FreezeError, match="schedule is not exact 1152"):
        build_t2_schedule(skeleton[:-1])


def test_episode_id_collision_raises(tmp_path: Path) -> None:
    manifest_path, _packet = _write_synthetic_inputs(tmp_path)
    rows, meta = load_t2_manifest(manifest_path)
    skeleton = build_t2_skeleton(
        rows, manifest_sha256=meta["manifest_sha256"], packet_self_sha256=PACKET_SELF_SHA256
    )
    duplicate = [dict(row) for row in skeleton]
    duplicate[1]["task_id"] = duplicate[0]["task_id"]
    with pytest.raises(T2FreezeError, match="episode_id collision"):
        build_t2_schedule(duplicate)


def test_verify_byte_flip_fails(tmp_path: Path) -> None:
    manifest_path, packet_path = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "evidence"
    write_t2_freeze(manifest_path=manifest_path, packet_path=packet_path, out_dir=out_dir)
    freeze_path = out_dir / FREEZE_FILE
    payload = bytearray(freeze_path.read_bytes())
    payload[10] ^= 0x01
    freeze_path.write_bytes(bytes(payload))
    with pytest.raises(T2FreezeError, match=r"artifact drift|self-hash|freeze hash"):
        verify_t2_freeze(out_dir=out_dir, manifest_path=manifest_path, packet_path=packet_path)


def test_schedule_binds_skeleton_and_seed_is_frozen(tmp_path: Path) -> None:
    manifest_path, _packet = _write_synthetic_inputs(tmp_path)
    rows, meta = load_t2_manifest(manifest_path)
    skeleton = build_t2_skeleton(
        rows, manifest_sha256=meta["manifest_sha256"], packet_self_sha256=PACKET_SELF_SHA256
    )
    schedule = build_t2_schedule(skeleton)
    skeleton_hashes = {row["skeleton_row_sha256"] for row in skeleton}
    for episode in schedule[:16]:
        assert episode["skeleton_row_sha256"] in skeleton_hashes
        assert episode["episode_id"].startswith("P5-T2:")
        assert episode["status"] == "K8_EPISODE_PENDING_NOT_EXECUTED"
        assert episode["sampling_claim"].endswith("NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT")
        # episode_seed is a frozen constant of (task_id, rollout_index).
        assert episode["episode_seed"] == episode_seed(
            str(episode["task_id"]), int(episode["rollout_index"])
        )
    assert episode_seed("task_a", 0) == episode_seed("task_a", 0)
    assert episode_seed("task_a", 0) != episode_seed("task_a", 1)
    assert episode_seed("task_a", 0) != episode_seed("task_b", 0)


def test_freeze_self_hash_and_row_hashes_consistent(tmp_path: Path) -> None:
    manifest_path, packet_path = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "evidence"
    write_t2_freeze(manifest_path=manifest_path, packet_path=packet_path, out_dir=out_dir)
    freeze = json.loads((out_dir / FREEZE_FILE).read_bytes())
    # Self-hash is a real sha256 over the payload with the self-hash blanked.
    claimed = freeze["freeze_sha256"]
    assert verify_freeze_self_hash(freeze) == claimed
    assert len(claimed) == 64 and all(char in "0123456789abcdef" for char in claimed)
    # episode_row_sha256 self-consistency on a sample row.
    from phase6.sr5_final_reward_v3_k8_runtime import _canonical, _sha

    schedule = load_t2_freeze_contract(
        out_dir / FREEZE_FILE, out_dir / SKELETON_FILE, out_dir / SCHEDULE_FILE
    ).schedule
    row = schedule[7]
    without = {key: value for key, value in row.items() if key != "episode_row_sha256"}
    assert _sha(_canonical(without)) == row["episode_row_sha256"]
