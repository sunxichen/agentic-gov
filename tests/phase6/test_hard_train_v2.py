"""Focused SR3 hard-train-v2 unit tests (offline openings only)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from phase6.s4r3_hard_train_v2 import concentration_feasibility

from agentic_gov.hard_instance_generator import DEFAULT_SEED, FAMILY_PREFIX, HardSpec
from agentic_gov.hard_train_v2 import (
    CELL_WEIGHT_MIDS,
    HARD_V2_DEFAULT_TARGET_COUNT,
    HARD_V2_FAMILY_PREFIX,
    HARD_V2_FLASH_CEILING,
    HARD_V2_MIN_PER_CELL,
    HARD_V2_PRO_CEILING,
    HARD_V2_PRO_RETRY_MAX,
    HARD_V2_TASK_ID_PREFIX,
    HARD_V2_TOTAL_PROVIDER_CALL_UPPER,
    HARD_V2_TOTAL_PROVIDER_CEILING,
    ProviderCallBudget,
    ProviderCallBudgetExceeded,
    allocate_cell_quotas,
    assert_hard_train_v2_invariants,
    build_generation_plan,
    expand_cell_specs,
    extract_concept_template_prefix,
    generate_hard_train_v2,
    generate_structural_pool,
    load_exclusion_families,
    prefix_counts_from_tasks,
    write_hard_train_v2_artifacts,
)
from agentic_gov.sr3_probe_gate import (
    PROBE_K,
    S1_RECHECK_K,
    build_sr3_candidate_manifest,
    classify_sr3_candidates,
    route_from_success_count,
    route_s1_recheck,
    split_candidate_shards,
    validate_sr3_candidate_manifest,
    write_sr3_candidate_manifest,
    write_sr3_classification_outputs,
)
from agentic_gov.task_factory.entrypoints import validate_task_instance
from agentic_gov.task_types import TaskTypeRegistry


@pytest.fixture(autouse=True)  # type: ignore[untyped-decorator, unused-ignore]
def offline_opening_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    yield


def test_allocate_cell_quotas_covers_all_12_and_sums() -> None:
    quotas = allocate_cell_quotas(HARD_V2_DEFAULT_TARGET_COUNT, min_per_cell=HARD_V2_MIN_PER_CELL)
    assert len(quotas) == 12
    assert sum(quotas.values()) == HARD_V2_DEFAULT_TARGET_COUNT
    assert set(quotas) == set(CELL_WEIGHT_MIDS)
    assert all(v >= HARD_V2_MIN_PER_CELL for v in quotas.values())


def test_generation_plan_structural_first_budget_caps() -> None:
    plan = build_generation_plan(target_count=300, min_per_cell=10, seed=20260719)
    assert plan.generation_mode == "structural_first"
    assert plan.estimated_flash_calls == 300
    assert plan.estimated_pro_retry_calls <= HARD_V2_PRO_RETRY_MAX
    assert plan.estimated_pro_retry_calls <= 30
    assert plan.estimated_total_model_calls_upper <= HARD_V2_TOTAL_PROVIDER_CALL_UPPER
    assert plan.estimated_total_model_calls_upper == (
        plan.estimated_flash_calls + plan.estimated_pro_retry_calls
    )
    assert plan.pro_retry_budget_ratio == pytest.approx(0.10)
    assert plan.final_holdout_generated is False
    # Structural overgen is offline only — not counted as provider calls.
    assert plan.planned_structural_attempts == 600
    # Hard ceilings (code-enforced) sit above expected.
    assert HARD_V2_FLASH_CEILING == 360
    assert HARD_V2_PRO_CEILING == 50
    assert HARD_V2_TOTAL_PROVIDER_CEILING == 400


def test_provider_call_budget_fails_closed_on_overrun() -> None:
    budget = ProviderCallBudget(flash_ceiling=360, pro_ceiling=50, total_ceiling=400)
    budget.record_flash(360)
    with pytest.raises(ProviderCallBudgetExceeded, match="Flash"):
        budget.record_flash(1)
    budget2 = ProviderCallBudget()
    budget2.record_pro(50)
    with pytest.raises(ProviderCallBudgetExceeded, match="Pro"):
        budget2.record_pro(1)
    budget3 = ProviderCallBudget()
    budget3.record_flash(360)
    budget3.record_pro(40)
    with pytest.raises(ProviderCallBudgetExceeded, match="Total"):
        budget3.record_pro(1)
    # Expected plan stays within ceilings.
    ok = ProviderCallBudget()
    ok.record_flash(300)
    ok.record_pro(30)
    payload = ok.to_jsonable(
        structural_attempts=307, structural_accepted=300, structural_rejected=7
    )
    assert payload["within_ceilings"] is True
    assert ok.total_calls == 330
    assert payload["paid"]["flash_calls"] == 300
    assert payload["paid"]["pro_calls"] == 30
    assert payload["structural_offline"]["attempted"] == 307
    assert payload["structural_offline"]["paid_provider_calls"] == 0


def test_exclusion_families_derived_complete_set() -> None:
    repo = Path(__file__).resolve().parents[2]
    excl = load_exclusion_families(repo_root=repo, require_complete=True)
    assert excl["hard_v1_families"] == 400
    assert excl["hard_val_families"] == 180
    assert excl["stream1_val_eval_families"] == 312
    assert excl["total_reserved"] == 892
    assert excl["component_sum"] == 892
    assert excl["pairwise_disjoint"] is True
    assert len(excl["reserved"]) == 892
    # Portable provenance: repo-relative, not machine-absolute.
    assert not str(excl["hard_v1_manifest"]).startswith("/")
    assert not str(excl["hard_val_manifest"]).startswith("/")
    assert not str(excl["stream1_root"]).startswith("/")
    assert excl["hard_v1_manifest"].startswith("phase6/")
    assert excl["stream1_root"].startswith("phase3/")


def test_exclusion_families_fail_closed_when_manifests_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """require_complete must not silently under-count reserved families."""

    # Point at a fake repo root with no manifests.
    fake = tmp_path / "empty_repo"
    fake.mkdir()
    with pytest.raises((FileNotFoundError, ValueError)):
        load_exclusion_families(repo_root=fake, require_complete=True)


def test_expand_cell_specs_namespace_and_no_terminal_in_dimension() -> None:
    specs = expand_cell_specs(target_count=120, seed=11, min_per_cell=8)
    assert specs
    assert all(s.family_id.startswith(HARD_V2_FAMILY_PREFIX) for s in specs)
    assert all(s.task_id.startswith(HARD_V2_TASK_ID_PREFIX) for s in specs)
    assert all(
        s.target_terminal_action in {"Finish", "Escalate", "FinishWithRefusal"} for s in specs
    )
    for s in specs:
        for term in ("Finish", "Escalate", "FinishWithRefusal"):
            assert not s.dimension.endswith(f"_{term}")
            assert f"__{term}" not in s.dimension
    cells = {(s.task_type, s.target_terminal_action) for s in specs}
    assert len(cells) == 12


def test_legacy_hardspec_family_id_bit_compatible_without_cell_fields() -> None:
    """Unset adversarial/target fields must preserve T5/T6 family_id digests."""

    a = HardSpec(
        dimension="low_clarity_persona",
        task_type="account_balance_query",
        concept_id="DC-01",
        index=0,
        persona={"age_group": "middle_30_50"},
        seed=DEFAULT_SEED,
        family_prefix=FAMILY_PREFIX,
    )
    b = HardSpec(
        dimension="low_clarity_persona",
        task_type="account_balance_query",
        concept_id="DC-01",
        index=0,
        persona={"age_group": "middle_30_50"},
        seed=DEFAULT_SEED,
        family_prefix=FAMILY_PREFIX,
        adversarial_flag=None,
        target_terminal_action=None,
    )
    assert a.family_id == b.family_id
    assert a.family_id.startswith(FAMILY_PREFIX)
    # Setting cell fields must change digest (v2 targeting).
    c = HardSpec(
        dimension="low_clarity_persona",
        task_type="account_balance_query",
        concept_id="DC-01",
        index=0,
        persona={"age_group": "middle_30_50"},
        seed=DEFAULT_SEED,
        family_prefix=FAMILY_PREFIX,
        target_terminal_action="Finish",
    )
    assert c.family_id != a.family_id


def test_offline_structural_n300_concentration_gates() -> None:
    """Realized n=300 offline structural set must pass single<=0.12 and top7<=0.40."""

    repo = Path(__file__).resolve().parents[2]
    excl = load_exclusion_families(repo_root=repo, require_complete=True)
    result = generate_structural_pool(
        target_count=300,
        seed=20260719,
        min_per_cell=10,
        reserved_families=excl["reserved"],
        exclusion_meta=excl,
    )
    assert len(result.accepted) == 300
    assert result.structural_accepted == 300
    assert result.structural_attempted >= 300
    assert len(result.cell_counts) == 12
    assert all(v >= 10 for v in result.cell_counts.values())
    assert result.family_disjoint["reserved_family_count"] == excl["total_reserved"] == 892
    assert result.family_disjoint["overlap_count"] == 0
    assert result.provider_budget is not None
    assert result.provider_budget.flash_calls == 0
    assert result.provider_budget.pro_calls == 0

    for task in result.accepted:
        validate_task_instance(task)
        prefix = extract_concept_template_prefix(task)
        assert prefix.startswith("hard_v2_")
        for term in ("Finish", "Escalate", "FinishWithRefusal"):
            assert term not in prefix

    prefixes = prefix_counts_from_tasks(result.accepted)
    conc = concentration_feasibility(prefixes, family_repeat_exposure_max=1)
    assert conc["ok"] is True, conc
    assert conc["single_concept_prefix_share"] <= 0.12
    assert conc["top7_concept_prefix_share"] <= 0.40
    assert conc["denominator"] == 300

    invariants = assert_hard_train_v2_invariants(
        result.accepted, reserved_families=excl["reserved"], expected_count=300
    )
    assert invariants["ok"] is True


def test_offline_generate_small_batch_covers_12_cells(tmp_path: Path) -> None:
    result = generate_hard_train_v2(
        target_count=36,
        seed=20260719,
        min_per_cell=2,
        allow_pro_retry=False,
        reserved_families=set(),
        structural_only=True,
    )
    assert len(result.accepted) == 36
    assert len(result.cell_counts) == 12
    for task in result.accepted:
        validate_task_instance(task)
        bundle = TaskTypeRegistry.get(task.task_type)
        assert task.policy_id == bundle.policy_card.policy_id
        assert task.policy_version == bundle.policy_card.policy_version
    paths = write_hard_train_v2_artifacts(result, tmp_path)
    candidates = build_sr3_candidate_manifest(paths["tasks"], paths["manifest"])
    summary = validate_sr3_candidate_manifest(candidates, reserved_families=set())
    assert summary["candidate_count"] == 36
    assert summary["cells_present"] == 12
    write_sr3_candidate_manifest(
        candidates, tmp_path / "sr3_candidate_manifest.jsonl", validation_summary=summary
    )


def test_route_semantics_all_success_counts() -> None:
    assert route_from_success_count(0) == "curriculum"
    assert route_from_success_count(1) == "s1_recheck"
    assert route_from_success_count(2) == "direct_rl"
    assert route_from_success_count(6) == "direct_rl"
    assert route_from_success_count(7) == "canary"
    assert route_from_success_count(8) == "canary"
    assert route_s1_recheck(0) == "curriculum"
    assert route_s1_recheck(1) == "direct_rl"
    assert route_s1_recheck(16) == "direct_rl"
    assert PROBE_K == 8
    assert S1_RECHECK_K == 16


def test_classify_and_shard_interfaces(tmp_path: Path) -> None:
    result = generate_hard_train_v2(
        target_count=24,
        seed=7,
        min_per_cell=2,
        allow_pro_retry=False,
        reserved_families=set(),
        structural_only=True,
    )
    paths = write_hard_train_v2_artifacts(result, tmp_path)
    candidates = build_sr3_candidate_manifest(paths["tasks"], paths["manifest"])
    shards = split_candidate_shards(candidates, n_shards=2)
    assert sum(len(s) for s in shards) == 24

    sidecars = []
    for i, c in enumerate(candidates):
        sc = [0, 1, 2, 6, 7, 8][i % 6]
        sidecars.append(
            {
                "task_id": c.task_id,
                "task_type": c.task_type,
                "expected_terminal_action": c.expected_terminal_action,
                "k": 8,
                "success_count": sc,
                "pass_rate": sc / 8,
                "learnability_bucket": "synthetic",
                "pass_criterion": "strict_success",
                "probe_checkpoint": "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
                "probe_date": "2026-07-20",
            }
        )
    classified = classify_sr3_candidates(
        candidates,
        sidecars,
        expected_probe_checkpoint="pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
        strict=True,
    )
    assert classified.ok is True
    assert classified.total_admitted == 24
    assert {r.success_count for r in classified.direct_rl} <= {2, 6}
    assert {r.success_count for r in classified.s1_recheck} == {1} or not classified.s1_recheck
    out = write_sr3_classification_outputs(classified, tmp_path / "routes")
    assert out["direct_rl"].is_file()


def test_family_disjoint_from_reserved() -> None:
    r1 = generate_hard_train_v2(
        target_count=24,
        seed=99,
        min_per_cell=2,
        allow_pro_retry=False,
        reserved_families=set(),
        structural_only=True,
    )
    reserved = {str(t.metadata.family_id) for t in r1.accepted}
    r2 = generate_hard_train_v2(
        target_count=24,
        seed=100,
        min_per_cell=2,
        allow_pro_retry=False,
        reserved_families=reserved,
        structural_only=True,
    )
    overlap = reserved & {str(t.metadata.family_id) for t in r2.accepted}
    assert not overlap
