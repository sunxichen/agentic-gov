"""CPU-only launcher governance tests; ssh/rsync and interpreters are never real."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import phase6.plan030_s1_hardval_eval_report as report
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKET_DIR = REPO_ROOT / "phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15"
LAUNCH = PACKET_DIR / "launch_hardval_eval.sh"
SYNC = PACKET_DIR / "sync_and_launch_local.sh"
COMMIT = "1" * 40
INTERPRETER_SHA = "d" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(command: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=REPO_ROOT, text=True, capture_output=True, check=False, env=env)


def _receipt(path: Path) -> None:
    # Canonical ordering is material to the shell's pre-interpreter receipt bind.
    path.write_text(
        '{"content_digest_algorithm":"sha256_content_bag_v1_sorted_file_sha256_lf",'
        '"content_digest_sha256":"' + "a" * 64 + '",'
        '"fixed_interpreter_path":"/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python",'
        '"fixed_interpreter_sha256":"' + INTERPRETER_SHA + '"}\n',
        encoding="utf-8",
    )


def _args(receipt: Path, root: Path) -> list[str]:
    return [
        "--i-have-owner-approval", "--implementation-commit", COMMIT,
        "--owner-receipt", str(receipt), "--owner-receipt-sha256", _sha(receipt),
        "--packet-sha256", _sha(PACKET_DIR / "task_packet.md"),
        "--interpreter-sha256", INTERPRETER_SHA,
        "--sft-content-digest-algorithm", "sha256_content_bag_v1_sorted_file_sha256_lf",
        "--sft-content-digest-sha256", "a" * 64, "--run-root", str(root),
        "--repo-root", str(REPO_ROOT),
    ]


def test_scripts_parse_and_literal_fixed_runtime_path() -> None:
    assert _run(["bash", "-n", str(LAUNCH)]).returncode == 0
    assert _run(["bash", "-n", str(SYNC)]).returncode == 0
    launch = LAUNCH.read_text(encoding="utf-8")
    sync = SYNC.read_text(encoding="utf-8")
    fixed = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
    assert launch.count("phase6.plan030_s1_hardval_eval_executor") >= 4
    assert fixed in launch and fixed in sync
    assert "PLAN030_S1_EXECUTOR_MODULE" not in launch
    assert '"$VENV_PY"' not in launch
    assert "--interpreter-sha256" in launch and "--interpreter-sha256" in sync
    assert launch.index('run_arm sft "$SFT_AGENT_PATH"') < launch.index(
        'run_arm c15 "$C15_AGENT_PATH"'
    )
    assert "nvidia-smi --query-compute-apps=" in launch
    assert 'assert_arm_released "$arm"' in launch


def test_launcher_rejects_module_and_interpreter_overrides_before_executor(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt"
    _receipt(receipt)
    env = {**os.environ, "PLAN030_S1_HARDVAL_OWNER_APPROVAL": "1"}
    for override in ("--executor-module", "--venv-python"):
        result = _run(["bash", str(LAUNCH), *_args(receipt, tmp_path / override), override, "/tmp/evil"], env)
        assert result.returncode == 3
        assert "overrides are forbidden" in result.stderr


def test_wrong_interpreter_sha_stops_before_executor(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt"
    _receipt(receipt)
    args = _args(receipt, tmp_path / "run")
    args[args.index("--interpreter-sha256") + 1] = "0" * 64
    result = _run(["bash", str(LAUNCH), *args], {**os.environ, "PLAN030_S1_HARDVAL_OWNER_APPROVAL": "1"})
    assert result.returncode == 3
    assert "interpreter SHA" in result.stderr
    assert "host-preflight" not in result.stdout


def test_sync_default_uses_only_stubbed_transfer_and_rejects_override(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt"
    _receipt(receipt)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls"
    for transfer_command in ("ssh", "rsync"):
        stub = bindir / transfer_command
        stub.write_text(f"#!/usr/bin/env bash\nprintf '{transfer_command} %s\\n' \"$*\" >> {str(calls)!r}\n", encoding="utf-8")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    command = [
        "bash", str(SYNC), "--implementation-commit", COMMIT, "--owner-receipt", str(receipt),
        "--owner-receipt-sha256", _sha(receipt), "--packet-sha256", _sha(PACKET_DIR / "task_packet.md"),
        "--interpreter-sha256", INTERPRETER_SHA, "--run-root", "/tmp/owner-root",
    ]
    result = _run(command, env)
    assert result.returncode == 0
    assert "rsync " in calls.read_text(encoding="utf-8")
    rejected = _run([*command, "--remote-venv-python", "/tmp/evil"], env)
    assert rejected.returncode == 3
    assert "overrides are forbidden" in rejected.stderr


def test_completion_manifest_emits_canonical_bound_bytes_and_conflicts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    identity_path = root / "execution_identity.json"
    owner_receipt = tmp_path / "owner_receipt.json"
    packet = tmp_path / "task_packet.md"
    owner_receipt.write_bytes(b"owner receipt\n")
    packet.write_bytes(b"packet\n")
    identity = {
        "implementation_commit": COMMIT,
        "owner_receipt_sha256": _sha(owner_receipt),
        "packet_sha256": _sha(packet),
        "freeze_sha256": "a" * 64,
        "schedule_sha256": "b" * 64,
        "binding_id": "binding",
        "config_sha256": "c" * 64,
        "checkpoint_identities": {"sft": {"tree_sha256": "d" * 64}},
        "run_root": str(root.resolve()),
    }
    identity_path.parent.mkdir(parents=True)
    identity_path.write_bytes(report._canonical(identity))
    required_outputs = {
        root / "partition_manifest.json": b"partition\n",
        root / "preflight_report.json": b"preflight\n",
        root / "sft/merged/detail.jsonl": b'{"arm":"sft"}\n',
        root / "c15/merged/detail.jsonl": b'{"arm":"c15"}\n',
        root / "evidence/hardval_sft_vs_c15_report.json": b'{"status":"PASS"}\n',
    }
    for path, payload in required_outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    report_path = root / "evidence/hardval_sft_vs_c15_report.json"

    target, manifest = report.write_completion_manifest(
        run_root=root,
        identity_path=identity_path,
        report_path=report_path,
        owner_receipt_path=owner_receipt,
        packet_path=packet,
    )
    assert target.read_bytes() == report._canonical(manifest)
    assert json.loads(target.read_bytes())["training_started"] is False
    second_target, second_manifest = report.write_completion_manifest(
        run_root=root,
        identity_path=identity_path,
        report_path=report_path,
        owner_receipt_path=owner_receipt,
        packet_path=packet,
    )
    assert second_target == target
    assert second_manifest == manifest

    report_path.write_bytes(b'{"status":"DRIFT"}\n')
    with pytest.raises(report.HardValS1ReportError, match="completion manifest conflicts"):
        report.write_completion_manifest(
            run_root=root,
            identity_path=identity_path,
            report_path=report_path,
            owner_receipt_path=owner_receipt,
            packet_path=packet,
        )
