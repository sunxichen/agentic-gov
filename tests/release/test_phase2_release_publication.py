"""Phase 2 release publication and Stream② extraction tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from agentic_gov import release
from agentic_gov.cli import publish_phase2_release


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _accepted_row(task_id: str, **metadata: Any) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "task_type": "account_balance_query",
        "hidden_truth": {"user_profile": {"id_number": "110101199001010011"}},
        "persona": {"persona_subgroup": "non_vulnerable"},
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": "我想查一下公积金余额。",
        "metadata": {
            "verifier_results": {
                "L0_format": {"passed": True, "fail_reasons": []},
                "L1_sandbox": {"passed": True, "fail_reasons": []},
                "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
                "L4_rpcr": {"passed": True, "fail_reasons": []},
                "L5_judge": {"passed": True, "fail_reasons": []},
            },
            **metadata,
        },
    }


def test_publish_phase2_stream1_release_copies_files_and_writes_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    run_dir = tmp_path / "runs" / "stage_d_full_2026-05-19"
    stream1_dir = run_dir / "stream1_final"
    out_dir = tmp_path / "releases" / "phase2_v1.0-rc1"
    expected_files = release.STREAM1_FILES.values()
    for file_name in expected_files:
        _write_jsonl(stream1_dir / file_name, [_accepted_row(f"{file_name}_row")])
    audit = run_dir / "FINAL_CURRENT_CONTRACT_AUDIT.json"
    audit.write_text('{"status":"passed"}\n', encoding="utf-8")

    called: list[Path] = []
    monkeypatch.setattr(
        release, "assert_stream1_corpus_invariants", lambda path: called.append(Path(path))
    )

    manifest = release.publish_phase2_stream1_release(
        run_dir=run_dir,
        stream1_dir=stream1_dir,
        out_dir=out_dir,
        audit_paths=[audit],
        release_id="phase2_v1.0-rc1",
    )

    assert called == [out_dir / "stream1"]
    assert (out_dir / "stream1" / "agent_sft_main.jsonl").read_text() == (
        stream1_dir / "agent_sft_main.jsonl"
    ).read_text()
    assert (out_dir / "audits" / audit.name).read_text() == audit.read_text()
    assert (stream1_dir / "agent_sft_main.jsonl").exists(), "source run artifact must remain"

    manifest_on_disk = yaml.safe_load((out_dir / "stream1" / "manifest.yaml").read_text())
    root_manifest = yaml.safe_load((out_dir / "manifest.yaml").read_text())
    assert manifest == manifest_on_disk
    assert root_manifest["release_id"] == "phase2_v1.0-rc1"
    assert manifest_on_disk["source_run_dir"] == str(run_dir)
    main_info = manifest_on_disk["files"]["agent_sft_main.jsonl"]
    assert main_info["rows"] == 1
    assert main_info["sha256"].startswith("sha256:")
    assert main_info["source_sha256"] == main_info["sha256"]
    assert manifest_on_disk["audits"][audit.name]["sha256"].startswith("sha256:")


def test_extract_stream2_candidates_from_stream1_produces_frozen_backreferenced_samples(
    tmp_path: Path,
) -> None:
    stream1_dir = tmp_path / "stream1"
    for file_name in release.STREAM1_FILES.values():
        _write_jsonl(stream1_dir / file_name, [])
    _write_jsonl(stream1_dir / "agent_sft_main.jsonl", [_accepted_row("s1_main_001")])

    candidates = release.extract_stream2_candidates_from_stream1(
        stream1_dir=stream1_dir,
        source_manifest_id="stream1::phase2_v1.0-rc1",
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["trajectory_id"] == "s1_main_001::turn0"
    assert candidate["source_type"] == "stream1"
    assert candidate["source_manifest_id"] == "stream1::phase2_v1.0-rc1"
    assert candidate["source_trajectory_id"] == "s1_main_001"
    assert candidate["turn_index_in_source"] == 0
    assert candidate["source_verifier_stage"] == "frozen"
    assert candidate["target_user_utterance"] == "我想查一下公积金余额。"
    assert candidate["metadata"]["source"] == "main"

    release.build_simulator_sft(out_dir=tmp_path / "stream2", candidates=candidates)
    rows = [
        json.loads(line)
        for line in (tmp_path / "stream2" / "simulator_sft_main.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert rows[0]["source_trajectory_id"] == "s1_main_001"


def test_publish_phase2_release_cli_publishes_stream1_rc(tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "runs" / "stage_d_full_2026-05-19"
    stream1_dir = run_dir / "stream1_final"
    out_dir = tmp_path / "releases" / "phase2_v1.0-rc1"
    for file_name in release.STREAM1_FILES.values():
        _write_jsonl(stream1_dir / file_name, [_accepted_row(f"{file_name}_row")])
    audit = run_dir / "FINAL_CURRENT_CONTRACT_AUDIT.json"
    audit.write_text('{"status":"passed"}\n', encoding="utf-8")
    monkeypatch.setattr(release, "assert_stream1_corpus_invariants", lambda path: None)

    rc = publish_phase2_release.main(
        [
            "--run-dir",
            str(run_dir),
            "--stream1-dir",
            str(stream1_dir),
            "--out-dir",
            str(out_dir),
            "--audit",
            str(audit),
            "--release-id",
            "phase2_v1.0-rc1",
        ]
    )

    assert rc == 0
    assert (out_dir / "stream1" / "manifest.yaml").exists()
    assert (out_dir / "manifest.yaml").exists()
