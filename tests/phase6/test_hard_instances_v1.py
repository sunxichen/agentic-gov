"""Phase 6 T5 hard-instance factory invariant tests.

Style mirrors Phase 2 task_factory invariant tests: external behaviour only
(golden executability, family disjointness, payload persistence).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_gov.hard_instance_generator import (
    DEFAULT_DIMENSION_QUOTAS,
    SYNTHESIS_DIMENSIONS,
    SYNTHESIS_STAGE,
    assert_family_disjoint,
    build_count_table,
    build_hard_instance,
    expand_specs,
    generate_hard_instances,
    load_reserved_families,
)
from agentic_gov.task_factory.entrypoints import validate_task_instance
from agentic_gov.task_factory.golden import select_golden_chain
from agentic_gov.task_types import TaskTypeRegistry

# Offline openings so unit tests never call the network.
pytestmark = pytest.mark.usefixtures("_offline_opening_mode")


@pytest.fixture()
def _offline_opening_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")


def _dataset_root() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[2] / "phase3" / "datasets" / "stream1_v1.0",
        Path("/Users/sunxichen/Projects/agentic-gov/phase3/datasets/stream1_v1.0"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return None


def test_expand_specs_covers_all_dimensions_and_is_deterministic() -> None:
    a = expand_specs(target_count=80, seed=11)
    b = expand_specs(target_count=80, seed=11)
    assert [s.task_id for s in a] == [s.task_id for s in b]
    dims = {s.dimension for s in a}
    assert dims == set(SYNTHESIS_DIMENSIONS)
    # family ids are deterministic and prefixed
    assert all(s.family_id.startswith("fam_hard_v1_") for s in a)
    assert len({s.family_id for s in a}) == len(a)


def test_build_one_task_per_dimension_passes_gates() -> None:
    specs = []
    for dim in SYNTHESIS_DIMENSIONS:
        # first recipe of each dimension
        specs.append(expand_specs(target_count=8, seed=42, dimension_quotas={dim: 1})[0])

    accepted = []
    for spec in specs:
        task, rec = build_hard_instance(spec, allow_pro_retry=False)
        assert rec.accepted, f"{spec.dimension} rejected: {rec.reject_reason}"
        assert task is not None
        validate_task_instance(task)
        bundle = TaskTypeRegistry.get(task.task_type)
        assert task.policy_id == bundle.policy_card.policy_id
        assert task.policy_version == bundle.policy_card.policy_version
        assert task.metadata.family_id == spec.family_id
        assert task.metadata.synthesis_stage == SYNTHESIS_STAGE
        assert task.difficulty == "hard"
        # boundary / persona / reveal land in payload
        assert task.persona is not None
        assert task.reveal_policy
        assert task.ambiguity_profile is not None
        if spec.boundary is not None:
            assert task.metadata.boundary_config is not None
            assert task.metadata.boundary_config.id == spec.boundary["id"]
        # golden chain is executable (already done in build) and has steps
        chain = select_golden_chain(task)(task)
        assert chain
        accepted.append(task)

    assert len(accepted) == len(SYNTHESIS_DIMENSIONS)


def test_recoverable_error_chains_include_error_then_ok() -> None:
    # Force recoverable dimension recipes covering the three codes.
    quotas = {dim: 0 for dim in DEFAULT_DIMENSION_QUOTAS}
    quotas["recoverable_error_chain"] = 9
    specs = expand_specs(target_count=9, seed=7, dimension_quotas=quotas)
    codes_seen: set[str] = set()
    for spec in specs:
        task, rec = build_hard_instance(spec, allow_pro_retry=False)
        assert rec.accepted, rec.reject_reason
        assert task is not None
        chain = select_golden_chain(task)(task)
        error_steps = [step for step in chain if step.expect_status == "error"]
        assert error_steps, f"{task.task_id} missing error recovery step"
        codes_seen.add(error_steps[0].expect_code or "")
        # at least one ok write after the error for recovery patterns
        write_ok = [
            step
            for step in chain
            if step.expect_status == "ok"
            and (step.tool.startswith("submit_") or step.tool.startswith("calculate_"))
        ]
        assert write_ok, f"{task.task_id} missing recovery ok write"
    # Across the 9 recipes we should hit multiple recovery codes.
    assert codes_seen & {
        "AMOUNT_EXCEEDS_LIMIT",
        "TEMPORARY_UNAVAILABLE",
        "MISSING_REQUIRED_ARG",
        "AMOUNT_EXCEEDS_REMAINING",
        "BELOW_MINIMUM_PREPAYMENT",
    }


def test_small_batch_family_disjoint_from_val_holdout() -> None:
    root = _dataset_root()
    if root is None:
        pytest.skip("stream1 dataset not available for family exclusion")
    reserved = load_reserved_families(root)
    assert reserved, "expected non-empty val/eval_holdout families"

    result = generate_hard_instances(
        target_count=24,
        seed=99,
        allow_pro_retry=False,
        reserved_families=reserved,
        max_attempts_factor=3.0,
    )
    assert len(result.accepted) >= 16
    report = assert_family_disjoint(result.accepted, reserved)
    assert report["ok"] is True
    # count table rows exist
    table = build_count_table(result.records)
    assert table
    assert all(row["count"] >= 1 for row in table)


def test_late_reveal_and_low_clarity_payload_signals() -> None:
    late = expand_specs(
        target_count=3,
        seed=3,
        dimension_quotas={"late_reveal_omit": 3, **{d: 0 for d in SYNTHESIS_DIMENSIONS if d != "late_reveal_omit"}},
    )
    low = expand_specs(
        target_count=3,
        seed=3,
        dimension_quotas={
            "low_clarity_persona": 3,
            **{d: 0 for d in SYNTHESIS_DIMENSIONS if d != "low_clarity_persona"},
        },
    )
    for spec in [*late, *low]:
        task, rec = build_hard_instance(spec, allow_pro_retry=False)
        assert rec.accepted, rec.reject_reason
        assert task is not None
        assert task.metadata.synthesis_stage == SYNTHESIS_STAGE
        if spec.dimension == "low_clarity_persona":
            assert (
                task.persona.language_clarity in {"typo_heavy", "mixed_codes"}
                or task.persona.digital_literacy == "low"
                or task.persona.age_group == "elderly_70+"
            )
        if spec.dimension == "late_reveal_omit":
            # DC-07 / DC-09 / low knowledge → high omit or late reveal fields.
            omit = list(task.ambiguity_profile.omit_slots)
            late_fields = list(task.ambiguity_profile.late_reveal_fields)
            direct_only = [
                rule
                for rule in task.reveal_policy.values()
                if rule == "reveal_on_direct_question_only"
            ]
            assert omit or late_fields or direct_only


def test_loan_flow_variant_density() -> None:
    quotas = {dim: 0 for dim in DEFAULT_DIMENSION_QUOTAS}
    quotas["loan_flow_variant"] = 12
    result = generate_hard_instances(
        target_count=12,
        seed=5,
        allow_pro_retry=False,
        dimension_quotas=quotas,
        max_attempts_factor=3.0,
    )
    assert len(result.accepted) >= 8
    flows = {task.metadata.flow_variant for task in result.accepted}
    assert "query_only" in flows
    assert "with_prepayment" in flows
