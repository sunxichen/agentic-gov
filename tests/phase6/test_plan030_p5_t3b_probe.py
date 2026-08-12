"""P5-T3b learnability probe CPU-side regression tests (reviewer fixes).

Covers the independent-reviewer findings (B1/B2/R1/M1/M2/M3/m1/m2/m4/m5/m6):
- B1: materialize_t3b_tasks skips non-train membership rows;
- B2: host-preflight hostname comparison uses the normalized host token;
- R1: JRA runtime gates fail closed before any episode scoring;
- M1: emit_episode_results has no phantom INFRA rows; judge-infra pairs are
  marked JUDGE_INFRA_FAILURE;
- M3: analyzer survives UNKNOWN/INCOMPLETE_K8 candidates (None-safe sort);
- freeze verify stays VERIFY_PASS; JSONL files are single-newline.

0 provider / 0 CUDA: everything here is CPU computation over committed or
synthetic inputs (no backend construction, no provider calls).
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import phase6.plan030_p5_t3b_probe_analyze as analyze  # noqa: E402
import phase6.plan030_p5_t3b_probe_executor as executor  # noqa: E402
import phase6.plan030_p5_t3b_probe_freeze as freeze  # noqa: E402

EVIDENCE = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence"
    / "freeze_v2"
)
MEMBERS = REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence"
    / "owner_learnability_probe_authorization_receipt.json"
)


def _load_contract():
    return freeze.load_t3b_freeze_contract(
        EVIDENCE / freeze.FREEZE_FILE,
        EVIDENCE / freeze.SKELETON_FILE,
        EVIDENCE / freeze.SCHEDULE_FILE,
        wave1_path=EVIDENCE / freeze.WAVE1_SCHEDULE_FILE,
    )


def _members_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in MEMBERS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_b1_materialize_skips_non_train_rows(tmp_path: Path) -> None:
    """B1 (reviewer): the membership manifest carries dev/holdout rows —
    materialize_t3b_tasks must skip them instead of raising."""
    rows = _members_rows()
    train = [r for r in rows if r["split"] == "train"][:2]
    dev = next(r for r in rows if r["split"] == "dev")
    holdout = next(r for r in rows if r["split"] == "holdout")
    probe_file = tmp_path / "members.jsonl"
    # dev/holdout rows interleaved BEFORE the train rows
    probe_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in [dev, train[0], holdout, train[1]])
        + "\n",
        encoding="utf-8",
    )
    contract = _load_contract()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(executor, "TRAIN_COUNT", 2)
    try:
        tasks = executor.materialize_t3b_tasks(contract, probe_file)
    finally:
        monkeypatch.undo()
    assert set(tasks) == {train[0]["task_id"], train[1]["task_id"]}


def test_b2_receipt_host_token_normalized() -> None:
    """B2 (reviewer): the receipt host carries a Chinese annotation; the
    normalized host token must be the bare machine name."""
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    contract = _load_contract()
    facts = executor.verify_receipt_binding(receipt, contract)
    assert facts["host"] == "autodl-container-7a464891ed-4ec95147"
    assert facts["host_raw"].startswith("autodl-container-7a464891ed-4ec95147")


def test_b2_host_preflight_negative_localhost(tmp_path: Path, monkeypatch) -> None:
    """B2 negative: a non-authorized host is rejected fail-closed."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(socket, "gethostname", lambda: "not-the-authorized-host")
    with pytest.raises(executor.T3bExecutorError, match="is not the authorized host"):
        executor.run_host_preflight(
            tmp_path,
            data_dir=EVIDENCE,
            receipt_path=RECEIPT,
            members_path=MEMBERS,
            gpu_inventory={
                "status": "IDLE",
                "devices": [
                    {"index": "0", "uuid": "GPU-0", "name": "RTX 4090", "memory_total": "24564MiB"},
                    {"index": "1", "uuid": "GPU-1", "name": "RTX 4090", "memory_total": "24564MiB"},
                ],
            },
            models={
                "agent_model": {"tree_sha256": "a" * 64},
                "agent_tokenizer": {"tree_sha256": "b" * 64},
                "simulator_model": {"tree_sha256": "c" * 64},
                "simulator_lora": {"tree_sha256": "d" * 64},
                "simulator_tokenizer": {"tree_sha256": "e" * 64},
            },
        )


def test_b2_host_preflight_positive_simulated(tmp_path: Path, monkeypatch) -> None:
    """B2 positive: with the simulated authorized hostname + env + injected
    inventories, the preflight passes its gates (no backend construction)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(socket, "gethostname", lambda: "autodl-container-7a464891ed-4ec95147")
    identity = executor.run_host_preflight(
        tmp_path,
        data_dir=EVIDENCE,
        receipt_path=RECEIPT,
        members_path=MEMBERS,
        gpu_inventory={
            "status": "IDLE",
            "devices": [
                {"index": "0", "uuid": "GPU-0", "name": "RTX 4090", "memory_total": "24564MiB"},
                {"index": "1", "uuid": "GPU-1", "name": "RTX 4090", "memory_total": "24564MiB"},
            ],
        },
        models={
            "agent_model": {"tree_sha256": "a" * 64},
            "agent_tokenizer": {"tree_sha256": "b" * 64},
            "simulator_model": {"tree_sha256": "c" * 64},
            "simulator_lora": {"tree_sha256": "d" * 64},
            "simulator_tokenizer": {"tree_sha256": "e" * 64},
        },
    )
    assert identity["status"] == "OWNER_AUTHORIZED_RUNTIME_IDENTITY"
    report = json.loads((tmp_path / "preflight_report.json").read_text(encoding="utf-8"))
    assert report["status"].startswith("PASS_READY_FOR_DUAL_WORKER")


def test_m2_env_gate_missing_key(tmp_path: Path, monkeypatch) -> None:
    """M2 (reviewer): the authorized host must carry the adjudicator env —
    a missing key fails closed in host-preflight."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(socket, "gethostname", lambda: "autodl-container-7a464891ed-4ec95147")
    with pytest.raises(executor.T3bExecutorError, match="OPENAI_API_KEY is not set"):
        executor.run_host_preflight(
            tmp_path,
            data_dir=EVIDENCE,
            receipt_path=RECEIPT,
            members_path=MEMBERS,
            gpu_inventory={"status": "IDLE", "devices": []},
            models={},
        )


def test_r1_runtime_gates_fail_closed_missing_env(monkeypatch) -> None:
    """R1 (reviewer): JRA runtime gates must fail closed when the adjudicator
    env is missing — before any episode is scored (0 provider calls)."""
    from phase6.plan030_p5_jra import JraGateError, build_jra_attestation

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    attestation = build_jra_attestation(
        mode="probe",
        adjudicator_on=True,
        binding_id=freeze.EXPECTED_BINDING_ID,
        config_sha256=freeze.EXPECTED_CONFIG_SHA256,
    )
    with pytest.raises(JraGateError):
        attestation.assert_runtime({}, checker=None, adjudicator=None)


def test_m1_emit_no_phantom_infra_rows(tmp_path: Path, monkeypatch) -> None:
    """M1 (reviewer): the phantom INFRA row loop is gone — one pair yields
    exactly one COMPLETE result row; a judge-infra pair (trajectory
    adjudicator-error markers) yields one JUDGE_INFRA_FAILURE row."""
    contract = _load_contract()
    # build two minimal pairs: one clean, one with an adjudicator-error marker
    rows = _members_rows()
    train = [r for r in rows if r["split"] == "train"]
    task_a, task_b = train[0], train[1]
    sch_a = next(r for r in contract.schedule if r["task_id"] == task_a["task_id"])
    sch_b = next(r for r in contract.schedule if r["task_id"] == task_b["task_id"])
    pair_dir = tmp_path / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    clean_pair = {
        "detail": {
            "strict_success_fact": True,
            "R_complete": 1.0,
            "R_terminal": 1.0,
            "R_state": 1.0,
            "seed": 1234,
            "episode_id": sch_a["episode_id"],
        },
        "trajectory": {"reward_breakdown": {"concepts": []}},
    }
    (pair_dir / f"{sch_a['episode_id']}.json").write_text(
        json.dumps(clean_pair, ensure_ascii=False), encoding="utf-8"
    )
    infra_pair = {
        "detail": {
            "strict_success_fact": False,
            "R_complete": 0.0,
            "R_terminal": 0.5,
            "R_state": 0.5,
            "seed": 5678,
            "episode_id": sch_b["episode_id"],
        },
        "trajectory": {
            "reward_breakdown": {
                "concepts": [
                    {"hypothesis_id": "h1", "reason_code": "adjudicator_error:TimeoutError"}
                ]
            }
        },
    }
    (pair_dir / f"{sch_b['episode_id']}.json").write_text(
        json.dumps(infra_pair, ensure_ascii=False), encoding="utf-8"
    )
    # load_resumable_pairs needs an identity + the frozen pair structure;
    # monkeypatch it to return our synthetic pairs
    monkeypatch.setattr(
        executor,
        "load_resumable_pairs",
        lambda _c, _i, _d: {
            sch_a["episode_id"]: clean_pair,
            sch_b["episode_id"]: infra_pair,
        },
    )
    rows_out = executor.emit_episode_results(contract, tmp_path, {})
    by_id = {r["episode_id"]: r for r in rows_out}
    assert len(rows_out) == 2  # no phantom rows
    assert by_id[sch_a["episode_id"]]["status"] == "COMPLETE"
    assert by_id[sch_a["episode_id"]]["valid"] is True
    assert by_id[sch_b["episode_id"]]["status"] == "JUDGE_INFRA_FAILURE"
    assert by_id[sch_b["episode_id"]]["valid"] is False


def test_m3_analyzer_unknown_no_crash(tmp_path: Path) -> None:
    """M3 (reviewer): a task with < K valid rows is classified UNKNOWN and the
    per-cell report must not crash on None success counts."""
    contract = _load_contract()
    rows = _members_rows()
    train = [r for r in rows if r["split"] == "train"]
    task = train[0]
    sch = [r for r in contract.schedule if r["task_id"] == task["task_id"]][:4]  # 4 of 8
    out_rows = []
    for row in sch:
        out_rows.append(
            {
                "schema_version": 1,
                "record_type": "p5_t3b_episode_result",
                "episode_id": row["episode_id"],
                "task_id": row["task_id"],
                "cell": row["cell"],
                "difficulty_level": row["difficulty_level"],
                "wave": 1,
                "rollout_index": row["rollout_index"],
                "expected_terminal_action": row["expected_terminal_action"],
                "status": "COMPLETE",
                "valid": True,
                "strict_success": 1,
                "r_complete": 1.0,
                "r_terminal": 0.5,
                "r_state": 0.5,
                "reason": "COMPLETE_PAIR_VALIDATED",
                "freeze_sha256": contract.freeze_sha256,
                "schedule_sha256": contract.schedule_sha256,
            }
        )
    results = tmp_path / "results.jsonl"
    results.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    summary = analyze.analyze_t3b_episodes(contract, results, tmp_path)
    classification = json.loads((tmp_path / "classification_report.json").read_text(encoding="utf-8"))
    cand = next(c for c in classification["candidates"] if c["task_id"] == task["task_id"])
    assert cand["band"] == analyze.UNKNOWN
    assert cand["classification_reason"] == analyze.INCOMPLETE_REASON
    assert summary["status"] == "ANALYZED"


def test_freeze_verify_and_single_newline_jsonl() -> None:
    """m4 (reviewer): freeze verify passes and the JSONL artifacts are
    single-newline (no blank lines between rows)."""
    result = freeze.verify_freeze(MEMBERS, RECEIPT, EVIDENCE)
    assert result["status"] == "VERIFY_PASS"
    schedule_text = (EVIDENCE / freeze.SCHEDULE_FILE).read_text(encoding="utf-8")
    assert "\n\n" not in schedule_text
    lines = [ln for ln in schedule_text.splitlines() if ln.strip()]
    assert len(lines) == freeze.EPISODE_COUNT


def test_m1_hashes_files_are_byte_hashes() -> None:
    """m1 (reviewer): hashes.json files map stores FILE BYTE hashes while the
    freeze self-hash is listed separately."""
    import hashlib

    hashes = json.loads((EVIDENCE / freeze.HASHES_FILE).read_text(encoding="utf-8"))
    freeze_bytes = (EVIDENCE / freeze.FREEZE_FILE).read_bytes()
    assert hashes["files"][freeze.FREEZE_FILE] == hashlib.sha256(freeze_bytes).hexdigest()
    assert hashes["freeze_self_sha256"] == freeze.verify_freeze_self_hash(
        json.loads(freeze_bytes)
    )


def test_m2_not_authorized_aligned_with_receipt() -> None:
    """m2 (reviewer): the freeze's not_authorized list must not contradict the
    receipt's authorization boundaries (provider/k8/cuda are authorized)."""
    assert "provider_calls" not in freeze.NOT_AUTHORIZED
    assert "k8_execution" not in freeze.NOT_AUTHORIZED
    assert "cuda" not in freeze.NOT_AUTHORIZED
    assert "grpo" in freeze.NOT_AUTHORIZED
    assert "formal_eval" in freeze.NOT_AUTHORIZED


def test_episode_ids_file_filter(tmp_path: Path) -> None:
    """W12 (repin): ``--episode-ids-file`` filters the worker subset to the
    listed episode ids (pur×Esc L1 wave-1 re-run = 10 tasks x 8 = 80); the
    deterministic dual-shard partition splits them 40+40 so each shard runs
    its own half (fail-closed on unknown ids)."""
    contract = _load_contract()
    pur_w1 = [
        row
        for row in contract.schedule
        if row["cell"] == "withdrawal_for_purchase×Escalate"
        and row["difficulty_level"] == "L1"
        and str(row.get("wave")) == "1"
    ]
    assert len({row["task_id"] for row in pur_w1}) == 10
    assert len(pur_w1) == 80
    ids_file = tmp_path / "episode_ids.txt"
    ids_file.write_text(
        "\n".join(str(row["episode_id"]) for row in pur_w1) + "\n", encoding="utf-8"
    )
    episode_ids = executor.resolve_episode_ids(
        EVIDENCE, episode_ids_file=ids_file
    )
    assert episode_ids == {str(row["episode_id"]) for row in pur_w1}
    partition = freeze.deterministic_two_worker_partition(contract, episode_ids=episode_ids)
    assert len(partition["0"]) == 40 and len(partition["1"]) == 40
    assert set(partition["0"]) | set(partition["1"]) == episode_ids
    assert not (set(partition["0"]) & set(partition["1"]))


def test_dual_partition_single_candidate_smoke_fails_exact_halves() -> None:
    """Rule15 path smoke: one task × K=8 (8 eps) cannot dual-partition —
    candidates stay whole, so mid=0 yields 0+8. Dual-shard smoke needs even
    candidate count (16 eps = 2 tasks → 8+8)."""
    contract = _load_contract()
    ids8 = {f"P5-T3B-PROBE-E{i:05d}" for i in range(8)}
    with pytest.raises(freeze.FreezeRuntimeError, match="not exact halves|even candidate"):
        freeze.deterministic_two_worker_partition(contract, episode_ids=ids8)
    ids16 = {f"P5-T3B-PROBE-E{i:05d}" for i in range(16)}
    partition = freeze.deterministic_two_worker_partition(contract, episode_ids=ids16)
    assert len(partition["0"]) == 8 and len(partition["1"]) == 8
    assert set(partition["0"]) | set(partition["1"]) == ids16
    assert not (set(partition["0"]) & set(partition["1"]))


def test_episode_ids_file_invalid_fail_closed(tmp_path: Path) -> None:
    """W12 (repin): an unknown episode id or the wave1-only combination fails
    closed (never silently dropped / never an ambiguous subset)."""
    ids_file = tmp_path / "bad_ids.txt"
    ids_file.write_text("P5-T3B-PROBE-E99999\nP5-T3B-PROBE-E00000\n", encoding="utf-8")
    with pytest.raises(executor.T3bExecutorError, match="unknown episode ids"):
        executor.resolve_episode_ids(EVIDENCE, episode_ids_file=ids_file)
    with pytest.raises(
        executor.T3bExecutorError, match="mutually exclusive"
    ):
        executor.resolve_episode_ids(
            EVIDENCE, wave1_only=True, episode_ids_file=ids_file
        )
    empty_file = tmp_path / "empty_ids.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(executor.T3bExecutorError, match="no episode ids"):
        executor.resolve_episode_ids(EVIDENCE, episode_ids_file=empty_file)
