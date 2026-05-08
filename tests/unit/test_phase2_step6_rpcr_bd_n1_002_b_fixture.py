"""Frozen RPCR regression fixture from Step 6 dry-run run_02 — task BD-N1-002_B.

Teacher trajectory + task JSON live under ``docs/thoughts/phase2-step6-synthesis-dry-run/run_02/``.
The verifier recorded a single L4 leak: immediate user reveal of ``user_profile.id_number`` under
DSL rule ``reveal_when_requested_after_delay``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.task_factory.core import CASE_CONTEXT_SCHEMAS
from agentic_gov.task_factory.reveal import (
    derive_reveal_policy,
    facts_to_reveal,
    verify_opening_entities,
)
from agentic_gov.task_types import TaskTypeRegistry
from agentic_gov.verifier.rpcr import detect_leaks

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUN02 = _REPO_ROOT / "docs/thoughts/phase2-step6-synthesis-dry-run/run_02"


def _load_bd_n1_002_b() -> tuple[dict[str, Any], dict[str, Any]]:
    task_path = _RUN02 / "tasks" / "BD-N1-002_B.json"
    traj_path = _RUN02 / "trajectories" / "BD-N1-002_B.json"
    if not task_path.is_file() or not traj_path.is_file():
        pytest.skip("run_02 BD-N1-002_B task/trajectory artifacts are not present")
    task = json.loads(task_path.read_text(encoding="utf-8"))
    trajectory = json.loads(traj_path.read_text(encoding="utf-8"))
    return task, trajectory


def test_step6_run02_bd_n1_002_b_rpcr_detector_ids_immediate_id_number_leak() -> None:
    """Detector: user states id_number on turn 2; policy requires after-delay ask path → illegal."""
    task, trajectory = _load_bd_n1_002_b()
    leaks = detect_leaks(trajectory, task)
    assert [leak.field_path for leak in leaks] == ["user_profile.id_number"]
    assert all(leak.rule == "reveal_when_requested_after_delay" for leak in leaks)
    assert [leak.t_reveal for leak in leaks] == [2]


def test_step6_run02_bd_n1_002_b_opening_and_u4_facts_do_not_echo_id_number() -> None:
    """U4 opening path: opening text + facts_to_reveal must not bake in withheld id_number."""
    task, _trajectory = _load_bd_n1_002_b()

    hid = task["hidden_truth"]["user_profile"]["id_number"]
    opening = task["opening_message"]
    assert isinstance(hid, str) and hid
    assert hid not in opening

    rp = task["reveal_policy"]
    assert rp["user_profile.id_number"] == "reveal_when_requested_after_delay"
    facts = facts_to_reveal(task["hidden_truth"], rp)
    assert "user_profile.id_number" not in facts
    check = verify_opening_entities(opening, task["hidden_truth"], facts, task["ambiguity_profile"])
    assert check.valid, check.reason


def test_step6_run02_bd_n1_002_b_u4_derive_maps_omitted_late_id_to_after_delay() -> None:
    """U6/U4-ish: omit + late_reveal id_number ⇒ ``reveal_when_requested_after_delay`` (DC-02)."""
    task, _trajectory = _load_bd_n1_002_b()

    bundle = TaskTypeRegistry.get(task["task_type"])
    rp, revealable_slots = derive_reveal_policy(
        task["task_type"],
        task["hidden_truth"],
        task["ambiguity_profile"],
        {"required_slots": list(bundle.policy_card.required_slots)},
        CASE_CONTEXT_SCHEMAS.get(task["task_type"], {}),
        task["metadata"]["concept_primary"],
    )
    assert rp["user_profile.id_number"] == "reveal_when_requested_after_delay"
    assert "user_profile.id_number" in revealable_slots
