"""CPU-only contracts for Plan030 P2 S3 and combined GPU-1 preparation."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from shutil import copytree
from typing import Any

import phase6.plan030_p2_s3_probe_executor as executor
import phase6.plan030_p2_s3_probe_freeze as freeze
import phase6.plan030_p2_s3_probe_report as report
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMIT = "1" * 40


def _contract() -> dict[str, Any]:
    return executor.load_contract()


def _identity(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        "implementation_commit": COMMIT,
        "packet_sha256": "a" * 64,
        "receipt_sha256": "b" * 64,
        "freeze_file_sha256": contract["freeze_file_sha256"],
        "freeze_contract_sha256": contract["freeze"]["freeze_sha256"],
        "schedule_sha256": contract["schedule_file_sha256"],
        "admission_sha256": contract["freeze"]["admission"]["admitted_48_sha256"],
        "c15_identity": contract["freeze"]["c15_identity"],
        "simulator_identity": executor.SIMULATOR_IDENTITY,
        "episode_count": 384,
    }


def _rows(contract: dict[str, Any], *, fwr_middle: int = 6) -> list[dict[str, Any]]:
    identity = _identity(contract)
    selected: set[str] = set()
    output = []
    for scheduled in contract["schedule"]:
        task_id = str(scheduled["task_id"])
        if (
            scheduled["expected_terminal"] == "FinishWithRefusal"
            and task_id not in selected
            and len(selected) < fwr_middle
        ):
            selected.add(task_id)
        ok = task_id in selected and int(scheduled["sample_index"]) < 2
        output.append(
            {
                **{
                    field: scheduled[field]
                    for field in (
                        "episode_id",
                        "task_id",
                        "sample_index",
                        "trigger_family",
                        "expected_terminal",
                        "source_file_sha256",
                        "canonical_task_sha256",
                        "admission_row_sha256",
                    )
                },
                "identity": identity,
                "strict_success": ok,
                "hard_violation": False,
                "format_compliant": True,
                "observed_terminal": scheduled["expected_terminal"],
                "external_provider_calls": 0,
                "provider_fallback": 0,
            }
        )
    return output


def _receipt(contract: dict[str, Any], packet: Path) -> dict[str, Any]:
    receipt = executor._receipt_expected(
        contract, commit=COMMIT, packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest()
    )
    receipt.update(
        {
            "run_root": "/root/owner-bound-plan030-p2",
            "resume_rule": "exact identity only; duplicates and mixed outputs fail closed",
            "stop_conditions": ["S2.4 strict report failure", "S3 strict report failure"],
            "gpu_requirement": {"class": "two_rtx_4090_class"},
        }
    )
    return receipt


def _write(path: Path, value: dict[str, Any]) -> str:
    path.write_bytes(freeze.canonical(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_git(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
    stdout = f"{COMMIT}\n" if argv[1:3] == ["rev-parse", "HEAD"] else ""
    return subprocess.CompletedProcess(argv, 0, stdout, "")


def _dirty_git(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
    stdout = f"{COMMIT}\n" if argv[1:3] == ["rev-parse", "HEAD"] else "untracked\n"
    return subprocess.CompletedProcess(argv, 0, stdout, "")


def _gpu_runner(active: str = "") -> Any:
    def runner(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv == ["nvidia-smi", "-L"]:
            return subprocess.CompletedProcess(argv, 0, "GPU 0: RTX 4090\nGPU 1: RTX 4090\n", "")
        if "--query-gpu=index,name,uuid" in argv:
            return subprocess.CompletedProcess(
                argv, 0, "0, RTX 4090, GPU-0\n1, RTX 4090, GPU-1\n", ""
            )
        return subprocess.CompletedProcess(argv, 0, active, "")

    return runner


def test_admission_absence_fails_without_reading_source(tmp_path: Path) -> None:
    with pytest.raises(freeze.S3ProbeFreezeError, match="admission dependency is absent"):
        freeze.load_admitted_rows(tmp_path)


def test_frozen_admission_builds_exact_48_by_8() -> None:
    built = freeze.build_s3_probe_freeze()
    assert len(built["tasks"]) == 48
    assert len(built["schedule_rows"]) == 384
    assert {row["sample_index"] for row in built["schedule_rows"]} == set(range(8))
    assert built["admission"]["admitted_family_counts"] == freeze.EXPECTED_FAMILIES


def _mutated_admission(
    tmp_path: Path, *, family: str | None = None, bad_hash: bool = False
) -> Path:
    destination = tmp_path / "admission"
    copytree(freeze.DEFAULT_ADMISSION_DIR, destination)
    admitted = destination / "admitted_48.jsonl"
    rows = [json.loads(line) for line in admitted.read_text(encoding="utf-8").splitlines()]
    if family is not None:
        rows[0]["source_trigger_family"] = family
    if not bad_hash:
        unsigned = dict(rows[0])
        unsigned.pop("row_self_sha256")
        rows[0]["row_self_sha256"] = freeze.sha(freeze.canonical(unsigned))
    else:
        rows[0]["row_self_sha256"] = "0" * 64
    admitted.write_bytes(b"".join(freeze.canonical(row) for row in rows))
    freeze_path = destination / "freeze.json"
    admission_freeze = json.loads(freeze_path.read_bytes())
    admission_freeze["output_sha256"]["admitted_48.jsonl"] = hashlib.sha256(
        admitted.read_bytes()
    ).hexdigest()
    unsigned_freeze = dict(admission_freeze)
    unsigned_freeze.pop("freeze_contract_sha256")
    admission_freeze["freeze_contract_sha256"] = freeze.sha(freeze.canonical(unsigned_freeze))
    freeze_path.write_bytes(freeze.canonical(admission_freeze))
    return destination


def test_admission_tamper_and_reserved_injection_reject(tmp_path: Path) -> None:
    with pytest.raises(freeze.S3ProbeFreezeError, match="admission row hash drift"):
        freeze.load_admitted_rows(_mutated_admission(tmp_path, bad_hash=True))
    with pytest.raises(freeze.S3ProbeFreezeError, match="reserved held-out family"):
        freeze.load_admitted_rows(_mutated_admission(tmp_path / "reserved", family="loan_overdue"))


def test_contract_rejects_duplicate_or_wrong_k(tmp_path: Path) -> None:
    contract = _contract()
    data = tmp_path / "data"
    data.mkdir()
    schedule = list(contract["schedule"])
    schedule[1] = dict(schedule[0])
    (data / "s3_probe_schedule.jsonl").write_bytes(
        b"".join(freeze.canonical(row) for row in schedule)
    )
    modified = dict(contract["freeze"])
    modified["schedule"] = {
        **modified["schedule"],
        "sha256": hashlib.sha256((data / "s3_probe_schedule.jsonl").read_bytes()).hexdigest(),
    }
    modified["freeze_sha256"] = freeze.sha(
        freeze.canonical({key: value for key, value in modified.items() if key != "freeze_sha256"})
    )
    (data / "s3_probe_freeze.json").write_bytes(freeze.canonical(modified))
    with pytest.raises(executor.S3ProbeExecutorError, match="duplicate"):
        executor.load_contract(data)
    modified["k"] = 7
    modified["freeze_sha256"] = freeze.sha(
        freeze.canonical({key: value for key, value in modified.items() if key != "freeze_sha256"})
    )
    (data / "s3_probe_freeze.json").write_bytes(freeze.canonical(modified))
    with pytest.raises(executor.S3ProbeExecutorError, match="cardinality"):
        executor.load_contract(data)


def test_receipt_wrong_c15_dirty_commit_and_busy_gpu_reject(tmp_path: Path) -> None:
    contract = _contract()
    packet = tmp_path / "packet.md"
    packet.write_text("packet", encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"
    receipt = _receipt(contract, packet)
    receipt["c15_identity"] = {"wrong": True}
    receipt_sha = _write(receipt_path, receipt)
    with pytest.raises(executor.S3ProbeExecutorError, match="c15_identity"):
        executor.validate_owner_receipt(
            receipt_path,
            receipt_sha256=receipt_sha,
            contract=contract,
            commit=COMMIT,
            packet_path=packet,
        )
    receipt = _receipt(contract, packet)
    receipt_sha = _write(receipt_path, receipt)
    with pytest.raises(executor.S3ProbeExecutorError, match="wrong implementation commit"):
        executor.preflight(
            acknowledged=True,
            environment_approved=True,
            receipt_path=receipt_path,
            receipt_sha256=receipt_sha,
            packet_path=packet,
            implementation_commit="2" * 40,
            git_runner=_clean_git,
            gpu_runner=_gpu_runner(),
        )
    with pytest.raises(executor.S3ProbeExecutorError, match="dirty checkout"):
        executor.preflight(
            acknowledged=True,
            environment_approved=True,
            receipt_path=receipt_path,
            receipt_sha256=receipt_sha,
            packet_path=packet,
            implementation_commit=COMMIT,
            git_runner=_dirty_git,
            gpu_runner=_gpu_runner(),
        )
    with pytest.raises(executor.S3ProbeExecutorError, match="GPU busy"):
        executor.preflight(
            acknowledged=True,
            environment_approved=True,
            receipt_path=receipt_path,
            receipt_sha256=receipt_sha,
            packet_path=packet,
            implementation_commit=COMMIT,
            git_runner=_clean_git,
            gpu_runner=_gpu_runner("GPU-0, 1, busy"),
        )


def test_owner_approved_equivalent_requires_exact_device_names() -> None:
    receipt = {
        "gpu_requirement": {
            "class": "two_owner_approved_equivalent",
            "approved_equivalent": "two_owner_approved_equivalent",
            "approved_device_names": ["RTX 4090", "RTX 4090"],
        }
    }
    assert executor.require_idle_receipt_gpu(receipt, runner=_gpu_runner())["status"] == "IDLE"
    receipt["gpu_requirement"]["approved_device_names"] = ["H100", "H100"]
    with pytest.raises(executor.S3ProbeExecutorError, match="device names"):
        executor.require_idle_receipt_gpu(receipt, runner=_gpu_runner())


def test_report_branch_a_branch_b_incomplete_and_mixed_identity() -> None:
    contract = _contract()
    branch_a = report.build_strict_report(contract=contract, rows=_rows(contract, fwr_middle=6))
    assert branch_a["branch_decision"] == "BRANCH_A_ELIGIBLE_FOR_S4_OWNER_GATED"
    assert branch_a["fwr_2_6_task_count"] == 6
    branch_b = report.build_strict_report(contract=contract, rows=_rows(contract, fwr_middle=5))
    assert branch_b["branch_decision"] == "BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED"
    incomplete = _rows(contract, fwr_middle=6)[:-1]
    result = report.build_strict_report(contract=contract, rows=incomplete)
    assert result["classification_counts"]["incomplete"] == 1
    assert result["branch_decision"] == "BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED"
    mixed = _rows(contract)
    mixed[1]["identity"] = {"mixed": True}
    with pytest.raises(report.S3ProbeReportError, match="mixed resume identity"):
        report.build_strict_report(contract=contract, rows=mixed)


def test_provider_fallback_and_duplicate_resume_fail_closed() -> None:
    contract = _contract()
    rows = _rows(contract)
    rows[0]["provider_fallback"] = 1
    with pytest.raises(report.S3ProbeReportError, match="provider"):
        report.build_strict_report(contract=contract, rows=rows)
    rows = _rows(contract)
    rows.append(dict(rows[0]))
    with pytest.raises(report.S3ProbeReportError, match="duplicate"):
        report.build_strict_report(contract=contract, rows=rows)


def test_s24_residual_gpu_process_stops_before_s3(tmp_path: Path) -> None:
    packet_dir = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = tmp_path / "gpu-processes.txt"
    state.write_text("", encoding="utf-8")
    fake_nvidia = bin_dir / "nvidia-smi"
    fake_nvidia.write_text(
        '#!/usr/bin/env bash\nif [[ "$*" == *query-compute-apps* ]]; then cat "$GPU_STATE"; fi\n',
        encoding="utf-8",
    )
    fake_python = bin_dir / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-c" ]]; then echo PASS_STRICT_S2_4_SIMULATOR_SMOKE; exit 0; fi\n'
        'if [[ "$*" == *plan030_s24_simulator_smoke_report* ]]; then printf \'%s\\n\' \'{"status":"PASS_STRICT_S2_4_SIMULATOR_SMOKE"}\' > "${!#}"; fi\n',
        encoding="utf-8",
    )
    s24 = tmp_path / "s24-adapter"
    s24.write_text(
        "#!/usr/bin/env bash\nprintf 'GPU-0, 99, retained\\n' > \"$GPU_STATE\"\n", encoding="utf-8"
    )
    s3 = tmp_path / "s3-adapter"
    s3.write_text('#!/usr/bin/env bash\ntouch "$S3_STARTED"\n', encoding="utf-8")
    for path in (fake_nvidia, fake_python, s24, s3):
        path.chmod(0o755)
    started = tmp_path / "s3-started"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PLAN030_P2_GPU1_OWNER_APPROVAL": "1",
        "OWNER_RECEIPT": "/receipt",
        "OWNER_RECEIPT_SHA256": "a" * 64,
        "RUN_ROOT": str(tmp_path / "run"),
        "PYTHON_BIN": str(fake_python),
        "S24_EXECUTOR_COMMAND": str(s24),
        "S3_EXECUTOR_COMMAND": str(s3),
        "GPU_STATE": str(state),
        "S3_STARTED": str(started),
    }
    result = subprocess.run(
        ["bash", str(packet_dir / "launch_gpu1.sh"), "--i-have-owner-approval"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 6
    assert "remain after S2.4" in result.stderr
    assert not started.exists()


def test_packet_scripts_are_safe_and_s24_short_circuit_is_encoded() -> None:
    packet_dir = REPO_ROOT / "phase6/cuda-packets/PLAN030-P2-GPU1-S24-S3"
    for name in ("sync_and_preflight.sh", "launch_gpu1.sh"):
        subprocess.run(["bash", "-n", str(packet_dir / name)], check=True)
    sync = (packet_dir / "sync_and_preflight.sh").read_text(encoding="utf-8")
    launch = (packet_dir / "launch_gpu1.sh").read_text(encoding="utf-8")
    assert "--delete" not in sync
    assert "PASS_STRICT_S2_4_SIMULATOR_SMOKE" in launch
    assert "S3 not started" in launch
    assert "S24_EXECUTOR_COMMAND" in launch and "S3_EXECUTOR_COMMAND" in launch
    assert launch.index("S24_STATUS=") < launch.index('"$S3_EXECUTOR_COMMAND"')
    assert '[[ "$S24_STATUS" == "PASS_STRICT_S2_4_SIMULATOR_SMOKE" ]] ||' in launch
    assert 'require_no_gpu_compute_processes "S2.4"' in launch
    assert 'require_no_gpu_compute_processes "S3"' in launch
