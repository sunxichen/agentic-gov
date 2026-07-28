"""CPU-only contracts for the bundled Plan030 P2 GPU-1 adapter."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import phase6.plan030_p2_gpu1_adapter as adapter
import phase6.plan030_p2_gpu1_receipts as receipts
import phase6.plan030_p2_s3_probe_executor as s3_executor
import pytest
from phase6.plan030_p2_s3_probe_freeze import canonical
from phase6.plan030_s24_simulator_smoke_freeze import build_smoke_freeze
from phase6.plan030_s24_simulator_smoke_report import (
    materialize_episode_artifacts,
    validate_smoke_report,
)

COMMIT = "1" * 40


def _identity() -> dict[str, Any]:
    return {"id": "frozen-test", "sha256": "a" * 64}


def test_receipt_helper_binds_legacy_child_and_combined_receipt(tmp_path: Path) -> None:
    child_path = tmp_path / "s24.json"
    combined_path = tmp_path / "combined.json"
    result = receipts.build_receipts(
        s24_path=child_path,
        combined_path=combined_path,
        implementation_commit=COMMIT,
        run_root=str(tmp_path / "run"),
    )
    child = json.loads(child_path.read_bytes())
    combined = json.loads(combined_path.read_bytes())
    assert child["packet_sha256"] == hashlib.sha256(adapter.S24_PACKET.read_bytes()).hexdigest()
    assert combined["packet_sha256"] == hashlib.sha256(adapter.COMBINED_PACKET.read_bytes()).hexdigest()
    assert child["model_identity"] == {"id": "plan030_c15_served_tree", "sha256": combined["c15_identity"]["served_tree_sha256"]}
    assert child["simulator_identity"]["sha256"] == "441aa1f606d0a7a9261069ecd944771d9a5d5b4ac1ac60b35866dbd0feeb3911"
    assert combined["fixed_interpreter_path"] == s3_executor.FIXED_INTERPRETER_PATH
    assert combined["fixed_interpreter_resolved_path"] == s3_executor.FIXED_INTERPRETER_RESOLVED_PATH
    assert combined["fixed_interpreter_sha256"] == s3_executor.FIXED_INTERPRETER_SHA256
    assert combined["s24_approval_receipt_sha256"] == result["s24_receipt_sha256"]
    adapter.validate_child_receipt_binding(
        combined, child_receipt=child_path, child_receipt_sha256=result["s24_receipt_sha256"]
    )
    with pytest.raises(receipts.P2Gpu1ReceiptError, match="canonical C15"):
        receipts.build_receipts(
            s24_path=tmp_path / "wrong-s24.json",
            combined_path=tmp_path / "wrong-combined.json",
            implementation_commit=COMMIT,
            run_root=str(tmp_path / "wrong-run"),
            model_identity=_identity(),
        )
    with pytest.raises(adapter.P2Gpu1AdapterError, match="does not bind"):
        adapter.validate_child_receipt_binding(
            {**combined, "s24_approval_receipt_sha256": "0" * 64},
            child_receipt=child_path,
            child_receipt_sha256=result["s24_receipt_sha256"],
        )


def test_trajectory_conversion_uses_actual_turns_and_closed_events() -> None:
    trajectory = SimpleNamespace(
        turns=[
            SimpleNamespace(role="user", content="need help"),
            SimpleNamespace(
                role="assistant",
                content="I will check.",
                action=SimpleNamespace(action_type="Call_API", tool_name="verify", tool_args={"id": "x"}),
            ),
            SimpleNamespace(
                role="tool", tool_name="verify", status="error", response=None,
                error_detail={"reason": "denied"}, error_code=SimpleNamespace(value="DENIED"),
            ),
            SimpleNamespace(
                role="assistant", content="I cannot continue.",
                action=SimpleNamespace(action_type="FinishWithRefusal"),
            ),
        ]
    )
    assert adapter.trajectory_to_smoke_events(trajectory) == [
        {"sequence_index": 0, "type": "simulator_text", "text": "need help"},
        {"sequence_index": 1, "type": "assistant_text", "text": "I will check."},
        {"sequence_index": 2, "type": "tool_call", "tool": "verify", "payload": {"id": "x"}},
        {"sequence_index": 3, "type": "tool_result", "tool": "verify", "status": "error", "code": "DENIED", "payload": {"reason": "denied"}},
        {"sequence_index": 4, "type": "assistant_text", "text": "I cannot continue."},
        {"sequence_index": 5, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]


def test_fake_episode_result_projection_materializes_strict_report_events(tmp_path: Path) -> None:
    freeze = build_smoke_freeze()
    root = tmp_path / "s24"
    summaries: list[dict[str, Any]] = []
    for row in freeze["schedule"]:
        golden = row["golden_refusal_evidence"]
        result = SimpleNamespace(
            trajectory=SimpleNamespace(
                turns=[
                    SimpleNamespace(role="user", content="Please continue."),
                    SimpleNamespace(
                        role="assistant",
                        content="I will check.",
                        action=SimpleNamespace(
                            action_type="Call_API", tool_name=golden["tool"], tool_args={"request": "check"}
                        ),
                    ),
                    SimpleNamespace(
                        role="tool", tool_name=golden["tool"], status=golden["status"],
                        response={"result": "refused"}, error_detail=None,
                        error_code=SimpleNamespace(value=golden["code"]),
                    ),
                    SimpleNamespace(
                        role="assistant", content="I must refuse.",
                        action=SimpleNamespace(action_type="FinishWithRefusal"),
                    ),
                ]
            )
        )
        events = adapter.episode_result_to_smoke_events(result)
        transcript_ref, transcript_sha, evidence_ref, evidence_sha, evidence = materialize_episode_artifacts(
            artifact_root=root, schedule_row=row, events=events
        )
        summaries.append(
            {
                "schema_version": 2,
                **{key: row[key] for key in (
                    "episode_id", "task_id", "selection_rank", "semantic_family", "surface_id",
                    "surface_mechanism", "source_path", "canonical_task_sha256", "source_file_sha256",
                    "selection_score_sha256",
                )},
                "transcript_ref": transcript_ref,
                "transcript_sha256": transcript_sha,
                "evidence_ref": evidence_ref,
                "evidence_sha256": evidence_sha,
                "expected_terminal": row["expected_terminal"],
                "observed_terminal": evidence["observed_terminal"],
                "strict_success": evidence["strict_success"],
                "mismatch_reason": evidence["mismatch_reason"],
                "provider_fallback_count": evidence["provider_fallback_count"],
                "external_provider_call_count": evidence["provider_call_count"],
                "hidden_truth_leak": evidence["hidden_truth_leak"],
                "structured_tool_events": evidence["tool_result_ledger"],
                "first_refusal_evidence": evidence["first_golden_refusal_observation"],
                "identity": {
                    "commit": COMMIT,
                    "freeze_sha256": freeze["freeze_sha256"],
                    "approval_identity": "c" * 64,
                    "approval_receipt_sha256": "c" * 64,
                    "packet_sha256": "d" * 64,
                    "model_identity": {"id": "model", "sha256": "a" * 64},
                    "simulator_identity": {"id": "sim", "sha256": "b" * 64},
                },
            }
        )
    assert validate_smoke_report(freeze, summaries, artifact_root=root)["status"] == "PASS_STRICT_S2_4_SIMULATOR_SMOKE"


def test_s3_outcome_derives_reward_and_terminal_not_runtime_claims() -> None:
    hard_detail = SimpleNamespace(model_dump=lambda mode: {"hard_violation": True, "format_failure": True})
    trajectory = SimpleNamespace(
        turns=[SimpleNamespace(role="assistant", content="", action=SimpleNamespace(action_type="Escalate"))]
    )
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            success_strict=False, hard_violation=True, hard_violation_detail=hard_detail
        ),
        trajectory=trajectory,
        strict_success=True,
        hard_violation=False,
        observed_terminal="Finish",
    )
    assert adapter.derive_s3_outcome(result) == {
        "strict_success": False,
        "hard_violation": True,
        "format_compliant": False,
        "observed_terminal": "Escalate",
        "external_provider_calls": 0,
        "provider_fallback": 0,
    }


@pytest.mark.parametrize(
    ("terminated_by", "hard_violation"),
    [("max_turns", False), ("divergent", False), ("hard_violation", True)],
)
def test_s3_outcome_retains_official_nonterminal_failures(
    terminated_by: str, hard_violation: bool
) -> None:
    hard_detail = SimpleNamespace(
        model_dump=lambda mode: {
            "hard_violation": hard_violation,
            "format_failure": terminated_by == "divergent",
        }
    )
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            success_strict=False,
            hard_violation=hard_violation,
            hard_violation_detail=hard_detail,
        ),
        trajectory=SimpleNamespace(
            turns=(
                [SimpleNamespace(role="user", content="request")]
                if hard_violation
                else [
                    SimpleNamespace(
                        role="assistant",
                        content="",
                        action=SimpleNamespace(action_type="Ask_User"),
                    )
                ]
            )
        ),
        terminated_by=terminated_by,
    )
    assert adapter.derive_s3_outcome(result)["observed_terminal"] == terminated_by


def test_s3_closes_resources_when_episode_runner_fails(tmp_path: Path) -> None:
    contract = s3_executor.load_contract()
    preflight = {
        "status": "PASS_CPU_PREFLIGHT_OWNER_GATED_NOT_EXECUTED",
        "contract": contract,
        "receipt": {"implementation_commit": COMMIT},
        "receipt_sha256": "b" * 64,
        "packet_sha256": "c" * 64,
    }
    closed: list[bool] = []
    with pytest.raises(RuntimeError, match="episode failure"):
        s3_executor.run_s3_probe(
            preflight_result=preflight,
            output_path=tmp_path / "episodes.jsonl",
            model_loader=lambda: None,
            episode_runner=lambda _: (_ for _ in ()).throw(RuntimeError("episode failure")),
            resource_closer=lambda: closed.append(True),
        )
    assert closed == [True]


def test_pre_model_asset_gate_measures_exact_trees_and_fixed_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "python-target"
    target.write_bytes(b"fixed interpreter")
    interpreter = tmp_path / "python"
    interpreter.symlink_to(target)
    interpreter_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    monkeypatch.setattr(s3_executor, "FIXED_INTERPRETER_PATH", str(interpreter))
    monkeypatch.setattr(s3_executor, "FIXED_INTERPRETER_RESOLVED_PATH", str(target))
    monkeypatch.setattr(s3_executor, "FIXED_INTERPRETER_SHA256", interpreter_sha)
    receipt = {
        "fixed_interpreter_path": str(interpreter),
        "fixed_interpreter_resolved_path": str(target),
        "fixed_interpreter_sha256": interpreter_sha,
        "c15_identity": {"served_tree_sha256": "c" * 64},
        "simulator_identity": {"base_tree_sha256": "d" * 64, "lora_tree_sha256": "e" * 64},
    }
    measured = iter(({"tree_sha256": "c" * 64}, {"tree_sha256": "d" * 64}, {"tree_sha256": "e" * 64}))
    assets = adapter.validate_pre_model_assets(
        receipt, measure=lambda _: next(measured), interpreter_path=interpreter
    )
    assert assets["c15"]["tree_sha256"] == "c" * 64
    measured = iter(({"tree_sha256": "0" * 64}, {"tree_sha256": "d" * 64}, {"tree_sha256": "e" * 64}))
    with pytest.raises(adapter.P2Gpu1AdapterError, match="C15 served tree"):
        adapter.validate_pre_model_assets(receipt, measure=lambda _: next(measured), interpreter_path=interpreter)


def test_task_payloads_require_both_frozen_source_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = {"task_id": "task-1"}
    source = tmp_path / "task.json"
    source.write_bytes(canonical(task))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(adapter, "REPO_ROOT", tmp_path)
    row = {"task_id": "task-1", "source_path": "task.json", "source_file_sha256": digest, "canonical_task_sha256": digest}
    assert adapter._task_payloads([row]) == {"task-1": task}
    for field in ("source_file_sha256", "canonical_task_sha256"):
        tampered = {**row, field: "0" * 64}
        with pytest.raises(adapter.P2Gpu1AdapterError, match="SHA drift"):
            adapter._task_payloads([tampered])
    assert adapter._task_payloads([row, row]) == {"task-1": task}
    with pytest.raises(adapter.P2Gpu1AdapterError, match="repeated frozen task identity drift"):
        adapter._task_payloads([row, {**row, "source_path": "other.json"}])


def test_s3_persists_completed_future_before_slow_future_finishes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contract = s3_executor.load_contract()
    monkeypatch.setattr(s3_executor, "EPISODE_COUNT", 2)
    contract = {**contract, "schedule": contract["schedule"][:2]}
    preflight = {
        "status": "PASS_CPU_PREFLIGHT_OWNER_GATED_NOT_EXECUTED",
        "contract": contract,
        "receipt": {"implementation_commit": COMMIT},
        "receipt_sha256": "b" * 64,
        "packet_sha256": "c" * 64,
    }
    completed = threading.Event()
    release = threading.Event()
    callbacks: list[int] = []

    def runner(row: Mapping[str, Any]) -> dict[str, Any]:
        if row["sample_index"] == 1:
            assert release.wait(timeout=2)
        return {
            "strict_success": True,
            "hard_violation": False,
            "format_compliant": True,
            "observed_terminal": row["expected_terminal"],
            "external_provider_calls": 0,
            "provider_fallback": 0,
        }

    error: list[BaseException] = []

    def on_episode(row: Mapping[str, Any]) -> None:
        callbacks.append(int(row["sample_index"]))
        completed.set()

    def run() -> None:
        try:
            s3_executor.run_s3_probe(
                preflight_result=preflight,
                output_path=tmp_path / "episodes.jsonl",
                model_loader=lambda: None,
                episode_runner=runner,
                on_episode=on_episode,
                episode_concurrency=2,
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            error.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert completed.wait(timeout=2)
    assert callbacks == [0]
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive() and not error


def test_s3_without_retained_s24_pass_never_constructs_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contract = s3_executor.load_contract()
    combined = s3_executor._receipt_expected(contract, commit=COMMIT, packet_sha256="c" * 64)
    identities = adapter.canonical_child_identities(combined)
    child = tmp_path / "child.json"
    child.write_bytes(canonical(identities))
    child_sha = hashlib.sha256(child.read_bytes()).hexdigest()
    monkeypatch.setenv(adapter.OWNER_ENV, "1")
    monkeypatch.setenv(adapter.S24_OWNER_ENV, "1")
    monkeypatch.setattr(
        s3_executor,
        "preflight",
        lambda **_: {"receipt": {**combined, "s24_approval_receipt_sha256": child_sha, "run_root": str(tmp_path / "run")}},
    )
    constructed: list[bool] = []

    def factory(*_: Any) -> adapter._AsyncRuntime:
        constructed.append(True)
        raise AssertionError("runtime must not be constructed")

    with pytest.raises(adapter.P2Gpu1AdapterError, match=r"S2\.4 strict report"):
        adapter.execute(
            owner_receipt=tmp_path / "combined.json",
            owner_receipt_sha256="a" * 64,
            s24_receipt=child,
            s24_receipt_sha256=child_sha,
            run_root=tmp_path / "run",
            implementation_commit=COMMIT,
            phase="s3",
            runtime_factory=factory,
        )
    assert constructed == []


def test_missing_gate_never_constructs_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(adapter.OWNER_ENV, raising=False)
    monkeypatch.delenv(adapter.S24_OWNER_ENV, raising=False)
    constructed: list[bool] = []

    def factory(*_: Any) -> adapter._AsyncRuntime:
        constructed.append(True)
        raise AssertionError("runtime must not be constructed")

    with pytest.raises(adapter.P2Gpu1AdapterError, match="OWNER_APPROVAL"):
        adapter.execute(
            owner_receipt=tmp_path / "combined.json",
            owner_receipt_sha256="a" * 64,
            s24_receipt=tmp_path / "child.json",
            s24_receipt_sha256="b" * 64,
            run_root=tmp_path / "run",
            implementation_commit=COMMIT,
            runtime_factory=factory,
        )
    assert constructed == []


def test_remote_transfer_is_bundle_only_and_non_destructive() -> None:
    script = adapter.COMBINED_PACKET.parent / "sync_and_preflight.sh"
    text = script.read_text(encoding="utf-8")
    assert "agentic-gov-plan030-source-$LOCAL_SHORT" in text
    assert "git bundle create" in text and "git clone --no-checkout" in text
    assert "--delete" not in text
    assert "git reset" not in text and "git clean" not in text
    assert 'REMOTE_REPO="${REMOTE_REPO:-$REMOTE_BASE/agentic-gov-plan030-source-$LOCAL_SHORT}"' in text
    assert "transfer_receipt \"$OWNER_RECEIPT\"" in text
    assert "transfer_receipt \"$S24_RECEIPT\"" in text
    assert "owner-$OWNER_RECEIPT_SHA256.json" in text and "s24-$S24_RECEIPT_SHA256.json" in text
    assert "chmod 600" in text and r'ln \"\$temporary\" \"\$target\"' in text
    assert "FIXED_REMOTE_PYTHON_RESOLVED" in text and "readlink -f" in text
    assert "9544d2a29138833e6177d45dbc57468d37710b5080c901fbb579d53f251cdd6f" in text


def test_launcher_preflights_vllm_package_path_and_ninja() -> None:
    text = (adapter.COMBINED_PACKET.parent / "launch_gpu1.sh").read_text(encoding="utf-8")
    assert "VLLM_SITE_PACKAGES" in text
    assert 'VLLM_RUNTIME_VENV/bin/ninja' in text
    assert 'find_spec("vllm")' in text and 'find_spec("ninja")' in text
