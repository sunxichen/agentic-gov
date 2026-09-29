"""CPU-only tests for P5-T4 preflight: packet pins, executed module manifest,
authorization boundaries, run-root prefix, smoke ceilings, and the owner
receipt launch gate (Rules 2, 3, 5, 14, 15).

No CUDA, model load, provider, commit, or push is touched. The happy paths
read the frozen repo artifacts (deterministic, read-only); failure paths use
temporary trees and monkeypatched pins.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t4_contract as contract_mod
import phase6.plan030_p5_t4_preflight as preflight
import pytest
from phase6.plan030_p3_t6_common import P3T6Error
from phase6.plan030_p5_t4_packet import P5T4PacketError
from phase6.plan030_p5_t4_preflight import (
    NOT_AUTHORIZED,
    P5T4PreflightError,
    check_membership_pins,
    check_request_packet,
    check_smoke_ceiling,
    compute_t4_module_manifest,
    launch_gate,
    run_preflight_check,
    verify_owner_receipt,
    verify_t4_module_manifest,
    write_t4_module_manifest,
)

_FAKE_COMMIT = "a" * 40


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_module_tree(tmp_path: Path) -> tuple[Path, tuple[str, ...]]:
    rels = ("phase6/mod_a.py", "phase6/mod_b.py", "src/agentic_gov/runtime/core.py")
    root = tmp_path / "repo"
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\nprint({rel!r})\n", encoding="utf-8")
    return root, rels


def _build_receipt(
    tmp_path: Path,
    *,
    packet_self_sha256: str,
    module_manifest: dict[str, Any],
    run_root_prefix: str = contract_mod.RUN_ROOT_PREFIX,
    **overrides: object,
) -> tuple[Path, str, dict[str, Any]]:
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "task_id": "P5-T4",
        "packet_id": preflight.PACKET_ID,
        "packet_self_sha256": packet_self_sha256,
        "phase": "C",
        "implementation_commit": _FAKE_COMMIT,
        "execution_authorized": True,
        "run_root_prefix": run_root_prefix,
        "executed_module_manifest_sha256": module_manifest["manifest_sha256"],
        "executed_module_digests": module_manifest["executed_module_digests"],
    }
    receipt.update(overrides)
    path = tmp_path / "owner_receipt.json"
    raw = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    return path, _sha(raw), receipt


def _real_packet_self_sha() -> str:
    return str(check_request_packet()["self_sha256"])


# ---------------------------------------------------------------------------
# Happy CPU path (no launch)
# ---------------------------------------------------------------------------


def test_happy_cpu_check_without_launch() -> None:
    report = run_preflight_check()
    assert report["status"] == "PASS"
    assert report["execution_authorized"] is False
    assert report["launch_authorized"] is False
    assert report["launch_requires"] == "owner_receipt_path_and_sha"
    names = {c["check"] for c in report["checks"]}
    assert names == {
        "request_packet_self_sha",
        "contract_and_schedule",
        "membership_sha_pins",
        "run_root_prefix",
        "smoke_ceiling",
        "executed_module_set",
    }


def test_executed_module_set_is_explicit_and_intact() -> None:
    manifest = compute_t4_module_manifest()
    assert manifest["module_count"] == len(preflight.P5_T4_EXECUTED_MODULE_RELS)
    assert list(manifest["executed_module_digests"]) == list(preflight.P5_T4_EXECUTED_MODULE_RELS)
    assert manifest["code_identity_source"] == "CODE_IDENTITY_BY_MANIFEST"


# ---------------------------------------------------------------------------
# Packet pin failures
# ---------------------------------------------------------------------------


def test_packet_pin_fail_on_tamper(tmp_path: Path) -> None:
    src = contract_mod.REPO_ROOT / "phase6/data/plan030_p5_t4_packet_v1/request_packet.json"
    dst = tmp_path / "request_packet.json"
    text = src.read_text(encoding="utf-8")
    dst.write_text(text.replace('"phase": "A"', '"phase": "Z"'), encoding="utf-8")
    with pytest.raises(P5T4PacketError, match="self_sha mismatch"):
        check_request_packet(packet_dir=tmp_path)


def test_packet_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(P5T4PacketError, match="missing packet"):
        check_request_packet(packet_dir=tmp_path)


# ---------------------------------------------------------------------------
# Owner receipt launch gate
# ---------------------------------------------------------------------------


def test_missing_receipt_refused(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_receipt.json"
    with pytest.raises(P5T4PreflightError) as exc:
        verify_owner_receipt(missing, "0" * 64)
    assert "owner receipt must be a regular file" in str(exc.value)


def test_receipt_sha_mismatch_refused(tmp_path: Path) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    wrong = "f" * 64 if sha != "f" * 64 else "e" * 64
    with pytest.raises(P5T4PreflightError) as exc:
        verify_owner_receipt(path, wrong)
    assert "sha mismatch" in str(exc.value)


def test_receipt_missing_packet_binding_refused(tmp_path: Path) -> None:
    path, _, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["packet_self_sha256"] = "0" * 64
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    with pytest.raises(P5T4PreflightError) as exc:
        verify_owner_receipt(path, _sha(path.read_bytes()))
    assert "does not bind packet self_sha256" in str(exc.value)


def test_receipt_wrong_run_root_prefix_refused(tmp_path: Path) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
        run_root_prefix="/root/autodl-tmp/agentic-gov-runs/other-task",
    )
    with pytest.raises(P5T4PreflightError) as exc:
        verify_owner_receipt(path, sha)
    assert "run_root_prefix mismatch" in str(exc.value)


def test_receipt_manifest_tamper_fails_against_working_tree(tmp_path: Path) -> None:
    root, rels = _fake_module_tree(tmp_path)
    manifest = compute_t4_module_manifest(root, module_rels=rels)
    # Tamper one executed module AFTER the manifest was computed.
    (root / rels[0]).write_text("# tampered\n", encoding="utf-8")
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=manifest,
    )
    with pytest.raises(P3T6Error, match="digest mismatch"):
        verify_owner_receipt(path, sha, repo_root=root, module_rels=rels)


def test_launch_gate_dual_env_missing_refused(tmp_path: Path) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    with pytest.raises(P5T4PreflightError) as exc:
        launch_gate(
            owner_approval="0",
            launch_approval="1",
            i_have_owner_approval=True,
            receipt_path=path,
            receipt_sha256=sha,
        )
    assert NOT_AUTHORIZED in str(exc.value)
    with pytest.raises(P5T4PreflightError) as exc2:
        launch_gate(
            owner_approval="1",
            launch_approval="0",
            i_have_owner_approval=True,
            receipt_path=path,
            receipt_sha256=sha,
        )
    assert NOT_AUTHORIZED in str(exc2.value)
    with pytest.raises(P5T4PreflightError) as exc3:
        launch_gate(
            owner_approval="1",
            launch_approval="1",
            i_have_owner_approval=False,
            receipt_path=path,
            receipt_sha256=sha,
        )
    assert "--i-have-owner-approval required" in str(exc3.value)


def test_launch_gate_happy_path_with_receipt(tmp_path: Path) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    result = launch_gate(
        owner_approval=1,
        launch_approval="1",
        i_have_owner_approval=True,
        receipt_path=path,
        receipt_sha256=sha,
    )
    assert result["status"] == "LAUNCH_AUTHORIZED_PREFLIGHT_ONLY"
    assert result["execution_authorized"] is True
    assert result["receipt"]["packet_self_sha256"] == _real_packet_self_sha()


# ---------------------------------------------------------------------------
# Membership pins / smoke ceilings (monkeypatched constants)
# ---------------------------------------------------------------------------


def test_membership_pin_fail_on_constant_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contract_mod, "MEMBERSHIP_TASKS_SHA256", "0" * 64)
    with pytest.raises(P5T4PreflightError, match="membership tasks sha mismatch"):
        check_membership_pins()


def test_smoke_ceiling_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        contract_mod,
        "AUTHORIZATION_CONTRACT",
        {**contract_mod.AUTHORIZATION_CONTRACT, "smoke_episodes_per_shard_max": 9},
    )
    with pytest.raises(P5T4PreflightError, match="exceeds ceiling"):
        check_smoke_ceiling()


# ---------------------------------------------------------------------------
# Manifest write + verify round trip
# ---------------------------------------------------------------------------


def test_write_manifest_roundtrip(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    result = write_t4_module_manifest(evidence_dir=evidence)
    path = evidence / "executed_module_manifest.json"
    assert path.is_file()
    assert result["manifest_sha256"] == compute_t4_module_manifest()["manifest_sha256"]
    verified = verify_t4_module_manifest(manifest_path=path)
    assert verified["status"] == "PASS"
    assert verified["manifest_sha256"] == result["manifest_sha256"]


def test_verify_manifest_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(P5T4PreflightError, match="missing manifest"):
        verify_t4_module_manifest(manifest_path=tmp_path / "nope.json")


# ---------------------------------------------------------------------------
# Launcher shell behavior (executable + fail-closed)
# ---------------------------------------------------------------------------


def _launch_script() -> Path:
    return contract_mod.REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh"


def test_launcher_default_refuses_with_exit_2() -> None:
    assert os.access(_launch_script(), os.X_OK)
    result = subprocess.run(
        ["bash", str(_launch_script())],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"]},
        cwd=contract_mod.REPO_ROOT,
    )
    assert result.returncode == 2
    assert NOT_AUTHORIZED in result.stderr


def test_launcher_refuses_without_dual_env_even_with_receipt(
    tmp_path: Path,
) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    env = {
        "PATH": os.environ["PATH"],
        "PLAN030_P5_T4_OWNER_APPROVAL": "1",
        # PLAN030_P5_T4_LAUNCH_APPROVAL deliberately absent
        "OWNER_RECEIPT": str(path),
        "OWNER_RECEIPT_SHA256": sha,
    }
    result = subprocess.run(
        ["bash", str(_launch_script()), "--i-have-owner-approval"],
        capture_output=True,
        text=True,
        env=env,
        cwd=contract_mod.REPO_ROOT,
    )
    assert result.returncode == 2
    assert NOT_AUTHORIZED in result.stderr


def test_launcher_authorized_path_exits_zero(tmp_path: Path) -> None:
    path, sha, _ = _build_receipt(
        tmp_path,
        packet_self_sha256=_real_packet_self_sha(),
        module_manifest=compute_t4_module_manifest(),
    )
    env = {
        "PATH": os.environ["PATH"],
        "PLAN030_P5_T4_OWNER_APPROVAL": "1",
        "PLAN030_P5_T4_LAUNCH_APPROVAL": "1",
        "OWNER_RECEIPT": str(path),
        "OWNER_RECEIPT_SHA256": sha,
        "PYTHON_BIN": sys.executable,
    }
    result = subprocess.run(
        ["bash", str(_launch_script()), "--i-have-owner-approval"],
        capture_output=True,
        text=True,
        env=env,
        cwd=contract_mod.REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "LAUNCH_AUTHORIZED_PREFLIGHT_ONLY" in result.stdout
    assert f"owner_receipt_sha256={sha}" in result.stdout
    # Rule 3: the resolved run root is a direct child of the pinned prefix.
    assert (
        result.stdout.split("resolved_run_root=")[1]
        .splitlines()[0]
        .startswith("/root/autodl-tmp/agentic-gov-runs/p5-t4/")
    )
