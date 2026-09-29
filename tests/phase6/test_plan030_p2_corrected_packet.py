"""CPU-only coverage for the P2-T13 corrected executable packet."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from phase6.plan030_p2_corrected_probe import build_evidence_record

from phase6 import plan030_p2_corrected_diagnostic_report as diagnostic_report
from phase6 import plan030_p2_corrected_identity as identity
from phase6 import plan030_p2_corrected_receipt as receipts
from phase6 import plan030_p2_corrected_runtime as runtime


@dataclass
class _Process:
    returncode: int = 0
    stdout: str = ""


def _owner_receipt() -> dict[str, Any]:
    value = receipts.build_owner_receipt_template()
    value.update(
        {
            "status": "OWNER_APPROVED",
            "owner_compute_approved": True,
            "implementation_commit": "1" * 40,
            "run_root": "/tmp/plan030-p2-corrected-test-run",
        }
    )
    value["c15_identity"].update(
        {
            "tree_sha256": "a" * 64,
            "tokenizer_identity_sha256": "b" * 64,
            "tokenizer_chat_template_sha256": "c" * 64,
        }
    )
    value["simulator_identity"].update({"base_tree_sha256": "d" * 64, "lora_tree_sha256": "e" * 64})
    value["interpreter_identity"].update({"resolved_path": "/opt/python", "sha256": "f" * 64})
    return value


def _reward_dump(
    *,
    r_state: float = 1.0,
    r_terminal: float = 1.0,
    r_disclosure: float = 1.0,
    concepts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "reward_version": "phase6_reward_v3_terminal_gated_outcome",
        "r_total": 0.0,
        "success_strict": False,
        "r_complete": 0.0,
        "r_disclosure": r_disclosure,
        "r_escalate": 0.0,
        "p_turns": 0.0,
        "p_failed_calls": 0.0,
        "hard_violation": False,
        "complete": {"score": 0.0},
        "disclosure": {"score": r_disclosure, "concepts": concepts or []},
        "escalate": {"score": 0.0},
        "efficiency": {"p_turns": 0.0},
        "hard_violation_detail": {"hard_violation": False, "format_failure": False},
        "diagnostics": {"r_state": r_state, "r_terminal": r_terminal},
    }


def _audit(raw: str) -> dict[str, Any]:
    prompt = "rendered prompt"
    return {
        "messages": [{"role": "user", "content": "request"}],
        "tools": [],
        "rendered_prompt": prompt,
        "rendered_prompt_utf8_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "raw_model_output": raw,
    }


def test_execution_membership_is_exact_frozen_256() -> None:
    membership = receipts.build_execution_membership()
    assert membership["owner_approved"] is True
    assert membership["owner_approval_sha256"] == receipts.OWNER_DECISIONS_SHA256
    assert membership["episode_count"] == len(membership["episodes"]) == 256
    assert len({row["episode_id"] for row in membership["episodes"]}) == 256


def test_selected_leak_intersection_fails_closed() -> None:
    with pytest.raises(identity.CorrectedIdentityError, match="selected task"):
        identity._audit_leak_proof({"sr6s2min_008"})
    proof = identity._audit_leak_proof(set())
    assert proof["proactive_leak_task_ids"] == ["sr6s2min_008", "sr6s2min_014"]
    assert proof["selected_intersection_count"] == 0


def test_clean_commit_and_gpu_gate_precede_loader() -> None:
    calls: list[list[str]] = []

    def git(argv: list[str]) -> _Process:
        calls.append(argv)
        if argv[:2] == ["git", "rev-parse"]:
            return _Process(stdout="1" * 40 + "\n")
        return _Process()

    receipts.verify_clean_commit("1" * 40, runner=git)
    assert ["git", "status", "--porcelain", "--untracked-files=all"] in calls

    def gpu(argv: list[str]) -> _Process:
        if argv[1:2] == ["--query-gpu=name"]:
            return _Process(stdout="NVIDIA GeForce RTX 4090\nNVIDIA GeForce RTX 4090\n")
        return _Process(stdout="")

    assert len(receipts.gpu_inventory(runner=gpu)) == 2
    with pytest.raises(receipts.CorrectedReceiptError, match="residual"):
        receipts.require_no_gpu_compute_processes(runner=lambda _: _Process(stdout="123\n"))


def test_owner_template_never_authorizes_compute() -> None:
    template = receipts.build_owner_receipt_template()
    assert template["owner_compute_approved"] is False
    with pytest.raises(receipts.CorrectedReceiptError, match="owner compute"):
        receipts.validate_owner_receipt(template)
    assert receipts.validate_owner_receipt(_owner_receipt())["owner_compute_approved"] is True


@pytest.mark.parametrize("field", ["schema_version", "receipt_id", "receipt_template_sha256"])
def test_owner_receipt_rejects_immutable_identity_drift(field: str) -> None:
    receipt = _owner_receipt()
    receipt[field] = 999 if field == "schema_version" else "drift"
    with pytest.raises(receipts.CorrectedReceiptError, match=r"schema|identity|template"):
        receipts.validate_owner_receipt(receipt)


@pytest.mark.parametrize(
    "run_root",
    [
        "/tmp//plan030-run",
        "/tmp/./plan030-run",
        "/tmp/../plan030-run",
        "/tmp/plan030-run/",
    ],
)
def test_owner_receipt_rejects_noncanonical_run_root(run_root: str) -> None:
    receipt = _owner_receipt()
    receipt["run_root"] = run_root
    with pytest.raises(receipts.CorrectedReceiptError, match="run root"):
        receipts.validate_owner_receipt(receipt)


def test_owner_receipt_file_requires_exact_out_of_band_sha(tmp_path: Path) -> None:
    receipt = _owner_receipt()
    path = tmp_path / "owner.json"
    path.write_bytes(receipts.canonical(receipt))
    digest = receipts.file_sha256(path)
    assert receipts.load_owner_receipt(path, digest)["receipt_id"] == receipt["receipt_id"]
    with pytest.raises(receipts.CorrectedReceiptError, match="SHA"):
        receipts.load_owner_receipt(path, "0" * 64)


def test_cpu_preflight_rejects_symlinked_run_root_ancestor(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    run_root = linked_parent / "run"
    receipt = _owner_receipt()
    receipt["run_root"] = str(run_root)
    receipt["interpreter_identity"]["resolved_path"] = str(Path(sys.executable).resolve())
    receipt_path = tmp_path / "owner.json"
    receipt_path.write_bytes(receipts.canonical(receipt))

    with pytest.raises(receipts.CorrectedReceiptError, match="symlinked ancestor"):
        receipts.cpu_preflight(
            receipt_path=receipt_path,
            receipt_sha256=receipts.file_sha256(receipt_path),
            expected_run_root=run_root,
        )


def test_d_p2_4_reports_branch_only_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    membership = receipts.build_execution_membership()
    fwr = {
        json.loads(line)["task_id"]
        for line in (receipts.DEFAULT_DATA_DIR / "admitted_fwr_24.jsonl").read_bytes().splitlines()
    }
    counts: dict[str, int] = {}
    per_episode: list[dict[str, Any]] = []
    for episode in membership["episodes"]:
        task_id = str(episode["task_id"])
        index = counts.get(task_id, 0)
        counts[task_id] = index + 1
        strict = task_id in sorted(fwr)[:6] and index < 2
        per_episode.append(
            {"episode_id": episode["episode_id"], "summary_outcome": {"strict_success": strict}}
        )

    monkeypatch.setattr(
        diagnostic_report,
        "build_corrected_report",
        lambda **_: {
            "status": "PASS_COMPLETE_CORRECTED_EVIDENCE",
            "report_sha256": "a" * 64,
            "failure_decomposition": {},
            "per_episode": per_episode,
        },
    )
    report = diagnostic_report.build_d_p2_4_report(
        records=[],
        run_identity={
            "policy_identity_hash": identity.collect_policy_identity()["policy_identity_hash"]
        },
    )
    assert report["fwr_2_to_6_of_8_count"] == 6
    assert report["branch_eligibility"] == "ELIGIBLE_FOR_OWNER_REVIEW_ONLY"
    assert report["downstream_authorization"] is False
    declared = report.pop("report_sha256")
    assert declared == hashlib.sha256(receipts.canonical(report)).hexdigest()


def test_d_p2_4_rejects_live_policy_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        diagnostic_report,
        "build_corrected_report",
        lambda **_: {
            "status": "PASS_COMPLETE_CORRECTED_EVIDENCE",
            "report_sha256": "a" * 64,
            "failure_decomposition": {},
            "per_episode": [],
        },
    )
    with pytest.raises(diagnostic_report.CorrectedDiagnosticReportError, match="policy"):
        diagnostic_report.build_d_p2_4_report(
            records=[], run_identity={"policy_identity_hash": "0" * 64}
        )


def test_d_p2_4_report_persistence_is_atomic_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    report = {"schema_version": 1, "report_sha256": "a" * 64}
    assert diagnostic_report.persist_d_p2_4_report(path, report) == path
    assert diagnostic_report.persist_d_p2_4_report(path, report) == path
    with pytest.raises(diagnostic_report.CorrectedDiagnosticReportError, match="overwrite"):
        diagnostic_report.persist_d_p2_4_report(path, {**report, "report_sha256": "b" * 64})


def test_episode_result_adapter_retains_full_structured_evidence() -> None:
    action = SimpleNamespace(model_dump=lambda mode: {"action_type": "FinishWithRefusal"})
    turns = [
        SimpleNamespace(role="user", turn_index=0, content="request"),
        SimpleNamespace(
            role="assistant", turn_index=1, content="refusal", analysis="reason", action=action
        ),
        SimpleNamespace(
            role="tool",
            turn_index=2,
            tool_name="verify_identity",
            request_args={"id_number": "x"},
            status="error",
            response=None,
            error_code=SimpleNamespace(value="IDENTITY_MISMATCH"),
            error_detail={"id_number": "x"},
        ),
    ]
    breakdown = SimpleNamespace(
        model_dump=lambda mode: _reward_dump(
            r_terminal=0.0,
            r_disclosure=0.0,
            concepts=[{"category": "P", "hit": False}],
        )
    )
    result = SimpleNamespace(
        trajectory=SimpleNamespace(turns=turns),
        terminated_by="FinishWithRefusal",
        actual_final_state=SimpleNamespace(model_dump=lambda mode: {"tables": {}}),
        reward_breakdown=breakdown,
        metrics={},
    )
    evidence = runtime.episode_result_to_runtime_evidence(result)
    assert evidence["trajectory"][2]["error_code"] == "IDENTITY_MISMATCH"
    assert evidence["tool_evidence"][0]["request_args"] == {"id_number": "x"}
    episode = {
        "episode_id": "one",
        "task_id": "task",
        "sample_index": 0,
        "task_sha256": "a" * 64,
        "source_sha256": "b" * 64,
    }
    run = {
        "schedule_or_freeze_sha256": "c" * 64,
        "membership_sha256": "d" * 64,
        "implementation_commit": "1" * 40,
        "owner_compute_approval_sha256": "e" * 64,
        "model_identity": {"id": "c15", "sha256": "f" * 64},
        "simulator_identity": {"id": "sim", "sha256": "0" * 64},
        "policy_identity_hash": "9" * 64,
    }
    assert build_evidence_record(
        membership_episode=episode, run_identity=run, runtime_evidence=evidence
    )["record_sha256"]
    broken = SimpleNamespace(**vars(result))
    broken.reward_breakdown = SimpleNamespace(
        model_dump=lambda mode: {"success_strict": False, "diagnostics": {"r_state": 1.0}}
    )
    with pytest.raises(runtime.CorrectedRuntimeError, match="Reward-v3"):
        runtime.episode_result_to_runtime_evidence(broken)


def test_reward_v3_fractional_components_are_failures() -> None:
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            model_dump=lambda mode: _reward_dump(
                r_state=0.5,
                r_terminal=0.5,
                r_disclosure=0.5,
                concepts=[{"category": "P", "hit": True}],
            )
        )
    )
    _, _, categories = runtime._reward_v3(result)
    assert categories["state"] is True
    assert categories["terminal"] is True
    assert categories["disclosure"] is True
    assert categories["mandatory_disclosure"] is False


def test_reward_v3_rejects_malformed_disclosure_concepts() -> None:
    result = SimpleNamespace(
        reward_breakdown=SimpleNamespace(
            model_dump=lambda mode: _reward_dump(
                concepts=[{"category": "P", "hit": "false"}]
            )
        )
    )
    with pytest.raises(runtime.CorrectedRuntimeError, match="concept"):
        runtime._reward_v3(result)


def test_exact_generation_audit_accepts_normal_and_parse_failure() -> None:
    normal_evidence = {
        "trajectory": [
            {"role": "user", "content": "request"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    normal_result = SimpleNamespace(metrics={"c15_generation_audit": [_audit("answer")]})
    assert runtime.attach_exact_generation_audit(normal_evidence, normal_result)["trajectory"][0][
        "c15_generation_audit"
    ][0]["raw_model_output"] == "answer"

    failed_evidence = {"trajectory": [{"role": "user", "content": "request"}]}
    failed_result = SimpleNamespace(
        metrics={
            "failure_class": "format_failure",
            "raw_output": "malformed",
            "c15_generation_audit": [_audit("malformed")],
        }
    )
    retained = runtime.attach_exact_generation_audit(failed_evidence, failed_result)
    assert retained["trajectory"][0]["c15_generation_audit"][0]["raw_model_output"] == "malformed"


def test_exact_generation_audit_rejects_excess_records() -> None:
    evidence = {"trajectory": [{"role": "user", "content": "request"}]}
    result = SimpleNamespace(metrics={"c15_generation_audit": [_audit("unexpected")]})
    with pytest.raises(runtime.CorrectedRuntimeError, match="count"):
        runtime.attach_exact_generation_audit(evidence, result)


def test_lazy_factory_restores_classes_and_closes_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class Agent:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def close(self) -> None:
            closed.append("agent")

    class Engine:
        def shutdown(self) -> None:
            closed.append("simulator")

    class Simulator:
        def __init__(self, *_: Any, **__: Any) -> None:
            self.llm = Engine()

    vllm_module = SimpleNamespace(VllmAgentBackend=Agent)
    simulator_module = SimpleNamespace(FrozenSimulatorBackend=Simulator)
    trajectory_module = SimpleNamespace(AssistantTurn=SimpleNamespace)

    async def factory(*_: Any, **__: Any) -> tuple[Any, Any]:
        vllm_module.VllmAgentBackend()
        simulator_module.FrozenSimulatorBackend()

        async def runner(_: Any) -> Any:
            return None

        async def closer() -> None:
            closed.append("queues")

        return runner, closer

    p1 = SimpleNamespace(_real_executor_factory=factory, C15_PATH="/tmp/c15")
    modules = {
        "phase6.plan030_s1_hardval_eval_executor": p1,
        "agentic_gov.runtime.vllm_backend": vllm_module,
        "agentic_gov.runtime.frozen_simulator_backend": simulator_module,
        "agentic_gov.schemas.trajectory": trajectory_module,
    }
    real_import = __import__("importlib").import_module
    monkeypatch.setattr(
        __import__("importlib"),
        "import_module",
        lambda name: modules[name] if name in modules else real_import(name),
    )
    monkeypatch.setattr(identity, "collect_policy_identity", lambda: {"selected_tasks": []})
    open_runtime, _, close_runtime = runtime.p1_lazy_runtime_factory()
    open_runtime()
    assert vllm_module.VllmAgentBackend is Agent
    assert simulator_module.FrozenSimulatorBackend is Simulator
    close_runtime()
    assert closed == ["queues", "simulator", "agent"]


def test_launcher_uses_parent_cleanup_and_atomic_report_persistence() -> None:
    launcher = (
        receipts.REPO_ROOT
        / "phase6/cuda-packets/PLAN030-P2-CORRECTED-PROBE/launch_corrected_probe.sh"
    ).read_text(encoding="utf-8")
    assert "trap 'status=$?; check_gpu_cleanup" in launcher
    assert "persist_d_p2_4_report(path, report)" in launcher
    assert "path.write_bytes" not in launcher
