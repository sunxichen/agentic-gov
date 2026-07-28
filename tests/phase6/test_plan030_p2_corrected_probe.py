"""Focused CPU-only tests for the corrected Plan030 probe evidence layer."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import phase6.plan030_p2_corrected_probe as probe
import phase6.plan030_p2_corrected_probe_report as report
import pytest
from phase6.plan030_p2_s3_probe_freeze import canonical, sha

SHA_A = "a" * 64
SHA_B = "b" * 64
COMMIT = "1" * 40


def _policy_binding(*, tools: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {
        "effective_prompt_bytes": b"effective policy prompt\n",
        "policy_card": {
            "terminal_decision_fields": {"terminal": "structured_action"},
            "refusal_conditions": ["unsafe request"],
            "escalation_conditions": ["missing authority"],
            "mandatory_disclosure_conditions": ["disclose refusal"],
            "tool_error_code_semantics": {"DENIED": "refuse"},
        },
        "allowed_tools": tools if tools is not None else [{"name": "lookup"}],
        "hard_rules": ["do not invent state"],
        "environment": {
            "fixture_identity": {"id": "fixture-v1", "sha256": SHA_A},
            "tool_registry_identity": {"id": "tools-v1", "sha256": SHA_B},
        },
    }


def _membership(count: int = 2) -> dict[str, Any]:
    unsigned = {
        "schema_version": 1,
        "owner_approved": True,
        "owner_approval_sha256": "c" * 64,
        "episode_count": count,
        "episodes": [
            {
                "episode_id": f"corrected-{index}",
                "task_id": f"task-{index}",
                "sample_index": index,
                "task_sha256": "d" * 63 + str(index),
                "source_sha256": "e" * 63 + str(index),
            }
            for index in range(count)
        ],
    }
    return {**unsigned, "membership_sha256": sha(canonical(unsigned))}


def _controls(
    binding: dict[str, Any], membership: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    policy_hash = probe.build_policy_identity(binding)["policy_identity_hash"]
    shared = {
        "schedule_or_freeze_sha256": "f" * 64,
        "membership_sha256": membership["membership_sha256"],
        "policy_identity_hash": policy_hash,
    }
    freeze = dict(shared)
    runtime = {
        **shared,
        "implementation_commit": COMMIT,
        "owner_compute_approved": True,
        "owner_compute_approval_sha256": "7" * 64,
        "model_identity": {"id": "model", "sha256": "0" * 64},
        "simulator_identity": {"id": "simulator", "sha256": "9" * 64},
    }
    return freeze, dict(runtime), dict(runtime)


def _runtime_evidence(_: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "trajectory": [
            {"role": "user", "content": "request"},
            {"role": "assistant", "action": {"action_type": "FinishWithRefusal"}},
        ],
        "terminated_by": "FinishWithRefusal",
        "final_structured_action": {"action_type": "FinishWithRefusal"},
        "actual_final_state_identity": {"id": "state", "sha256": "8" * 64},
        "reward_v3": {
            "version": "Reward-v3",
            "breakdown": {"success_strict": False},
            "components": {"terminal": False, "state": True},
            "diagnostics": {"version": "Reward-v3"},
        },
        "tool_evidence": [{"tool": "lookup", "status": "DENIED"}],
        "summary_outcome": {
            "strict_success": False,
            "failure_categories": {
                "state": False,
                "terminal": True,
                "disclosure": None,
                "mandatory_disclosure": False,
                "format": False,
                "hard_violation": False,
                "unreliable_evidence": False,
            },
        },
    }


def _run_identity(binding: dict[str, Any], membership: dict[str, Any]) -> dict[str, Any]:
    freeze, receipt, preflight = _controls(binding, membership)
    return probe.build_run_identity(
        freeze=freeze, receipt=receipt, preflight=preflight, policy_binding=binding
    )


def test_validate_only_membership_requires_owner_approval_and_exact_count() -> None:
    membership = _membership()
    assert [
        row["episode_id"]
        for row in probe.validate_owner_approved_membership(membership, exact_episode_count=2)
    ] == [
        "corrected-0",
        "corrected-1",
    ]
    with pytest.raises(probe.CorrectedProbeError, match="missing"):
        probe.validate_owner_approved_membership(None, exact_episode_count=2)
    with pytest.raises(probe.CorrectedProbeError, match="exact episode count"):
        probe.validate_owner_approved_membership(membership, exact_episode_count=3)
    unsigned = {key: value for key, value in membership.items() if key != "membership_sha256"}
    unsigned["owner_approved"] = False
    unsigned["membership_sha256"] = sha(
        canonical({key: value for key, value in unsigned.items() if key != "membership_sha256"})
    )
    with pytest.raises(probe.CorrectedProbeError, match="owner approval"):
        probe.validate_owner_approved_membership(unsigned, exact_episode_count=2)


def test_policy_drift_fails_before_fake_backend_loads(tmp_path: Path) -> None:
    membership = _membership()
    binding = _policy_binding()
    freeze, receipt, preflight = _controls(binding, membership)
    called: list[bool] = []
    with pytest.raises(probe.CorrectedProbeError, match="policy identity drift"):
        probe.run_corrected_probe(
            freeze=freeze,
            receipt=receipt,
            preflight=preflight,
            policy_binding=_policy_binding(tools=[{"name": "different"}]),
            owner_approved_membership=membership,
            exact_episode_count=2,
            evidence_directory=tmp_path / "evidence",
            model_loader=lambda: called.append(True),
            episode_runner=_runtime_evidence,
        )
    assert called == []


def test_missing_trajectory_or_reward_components_rejects() -> None:
    membership = _membership(1)
    identity = _run_identity(_policy_binding(), membership)
    runtime = _runtime_evidence(membership["episodes"][0])
    runtime["trajectory"] = []
    with pytest.raises(probe.CorrectedProbeError, match="trajectory"):
        probe.build_evidence_record(
            membership_episode=membership["episodes"][0],
            run_identity=identity,
            runtime_evidence=runtime,
        )
    runtime = _runtime_evidence(membership["episodes"][0])
    runtime["reward_v3"].pop("components")
    with pytest.raises(probe.CorrectedProbeError, match="Reward-v3"):
        probe.build_evidence_record(
            membership_episode=membership["episodes"][0],
            run_identity=identity,
            runtime_evidence=runtime,
        )


def test_summary_only_legacy_row_cannot_resume_corrected_probe(tmp_path: Path) -> None:
    membership = _membership(1)
    identity = _run_identity(_policy_binding(), membership)
    directory = tmp_path / "evidence"
    directory.mkdir()
    (directory / "corrected-0.json").write_bytes(
        canonical({"episode_id": "corrected-0", "strict_success": True})
    )
    with pytest.raises(probe.CorrectedProbeError, match="SHA drift"):
        probe.load_resume_records(
            directory, membership_episodes=membership["episodes"], run_identity=identity
        )


def test_atomic_evidence_persistence_cleans_failed_partial_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    membership = _membership(1)
    identity = _run_identity(_policy_binding(), membership)
    record = probe.build_evidence_record(
        membership_episode=membership["episodes"][0],
        run_identity=identity,
        runtime_evidence=_runtime_evidence(membership["episodes"][0]),
    )
    directory = tmp_path / "evidence"
    monkeypatch.setattr(
        "phase6.plan030_p2_corrected_probe.os.replace",
        lambda *_: (_ for _ in ()).throw(OSError("disk failure")),
    )
    with pytest.raises(OSError, match="disk failure"):
        probe.persist_evidence_record(directory, record)
    assert not (directory / "corrected-0.json").exists()
    assert not list(directory.glob("*.claim"))
    assert not list(directory.glob(".corrected-0.json.*"))


def test_exact_resume_skips_backend_after_complete_canonical_evidence(tmp_path: Path) -> None:
    membership = _membership()
    binding = _policy_binding()
    freeze, receipt, preflight = _controls(binding, membership)
    calls: list[str] = []
    first = probe.run_corrected_probe(
        freeze=freeze,
        receipt=receipt,
        preflight=preflight,
        policy_binding=binding,
        owner_approved_membership=membership,
        exact_episode_count=2,
        evidence_directory=tmp_path / "evidence",
        model_loader=lambda: calls.append("loaded"),
        episode_runner=lambda episode: _runtime_evidence(episode),
    )
    assert len(first) == 2 and calls == ["loaded"]
    second = probe.run_corrected_probe(
        freeze=freeze,
        receipt=receipt,
        preflight=preflight,
        policy_binding=binding,
        owner_approved_membership=membership,
        exact_episode_count=2,
        evidence_directory=tmp_path / "evidence",
        model_loader=lambda: (_ for _ in ()).throw(AssertionError("must not load")),
        episode_runner=lambda _: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    assert second == first


def test_resource_releases_when_fake_backend_fails(tmp_path: Path) -> None:
    membership = _membership(1)
    binding = _policy_binding()
    freeze, receipt, preflight = _controls(binding, membership)
    closed: list[bool] = []
    with pytest.raises(RuntimeError, match="fake backend failure"):
        probe.run_corrected_probe(
            freeze=freeze,
            receipt=receipt,
            preflight=preflight,
            policy_binding=binding,
            owner_approved_membership=membership,
            exact_episode_count=1,
            evidence_directory=tmp_path / "evidence",
            model_loader=lambda: None,
            episode_runner=lambda _: (_ for _ in ()).throw(RuntimeError("fake backend failure")),
            resource_closer=lambda: closed.append(True),
        )
    assert closed == [True]


def test_report_decomposes_failures_and_marks_legacy_non_diagnostic() -> None:
    membership = _membership(1)
    binding = _policy_binding()
    identity = _run_identity(binding, membership)
    record = probe.build_evidence_record(
        membership_episode=membership["episodes"][0],
        run_identity=identity,
        runtime_evidence=_runtime_evidence(membership["episodes"][0]),
    )
    built = report.build_corrected_report(
        records=[record],
        owner_approved_membership=membership,
        exact_episode_count=1,
        run_identity=identity,
    )
    assert built["failure_decomposition"]["terminal"]["failure_count"] == 1
    assert built["failure_decomposition"]["disclosure"]["unavailable_count"] == 1
    historical = report.mark_legacy_rows_historical([{"strict_success": True} for _ in range(384)])
    assert historical["legacy_row_count"] == 384
    assert historical["corrected_branch_diagnostic"] is False
