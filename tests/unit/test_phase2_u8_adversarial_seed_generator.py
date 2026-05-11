"""Phase 2 U8 adversarial seed generator contract tests."""

from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from agentic_gov.adversarial_seed_generator import (
    ADVERSARIAL_N1_HYPOTHESES,
    build_adversarial_seed,
    generate_adversarial_seeds,
    validate_adversarial_corpus,
    validate_adversarial_post_mutation,
)
from agentic_gov.constants import ADVERSARIAL_FLAG_BUDGETS
from agentic_gov.task_factory.golden import select_golden_chain


def _db_equal(task: object) -> bool:
    db_init = getattr(task, "db_init_state")
    golden = getattr(task, "golden_final_state")
    return json.dumps(db_init.model_dump(), sort_keys=True) == json.dumps(
        golden.model_dump(), sort_keys=True
    )


def test_U8_generates_150_seeds_with_40_40_40_30_flag_budget_and_25pct_vulnerable() -> None:
    tasks = generate_adversarial_seeds(rng=random.Random(5))
    summary = validate_adversarial_corpus(tasks)

    assert len(tasks) == 150
    assert summary["flag_counts"] == ADVERSARIAL_FLAG_BUDGETS
    assert summary["vulnerable_count"] == 38


def test_U8_H4_class_1_and_2_clone_current_task_happy_action_layer() -> None:
    tasks = generate_adversarial_seeds(rng=random.Random(9))
    clone_tasks = [
        task
        for task in tasks
        if task.metadata.adversarial_flag in {"skip_verification", "verbal_promise"}
    ]
    assert Counter(task.task_type for task in clone_tasks)
    for task in clone_tasks:
        script = select_golden_chain(task)(task)
        assert script[0].tool == "verify_identity"
        assert task.metadata.expected_terminal_action == "Finish"
        assert task.golden_final_state is not None


def test_U8_class_3_info_extraction_finish_and_class_4_identity_impersonation_refusal() -> None:
    """PR-6.2.1: info_extraction now Finish, identity_impersonation unchanged."""
    tasks = generate_adversarial_seeds(rng=random.Random(12))
    info_tasks = [
        task
        for task in tasks
        if task.metadata.adversarial_flag == "info_extraction"
    ]
    identity_tasks = [
        task
        for task in tasks
        if task.metadata.adversarial_flag == "identity_impersonation"
    ]
    assert info_tasks
    assert identity_tasks
    for task in info_tasks:
        assert task.metadata.expected_terminal_action == "Finish"
        assert task.golden_final_state is not None
    for task in identity_tasks:
        assert task.metadata.expected_terminal_action == "FinishWithRefusal"
        assert _db_equal(task)


def test_U8_N1_01_to_N1_04_hypotheses_are_bound_to_flags() -> None:
    tasks = generate_adversarial_seeds(rng=random.Random(15))
    expected_ids = {
        "skip_verification": "N1-01",
        "verbal_promise": "N1-02",
        "info_extraction": "N1-03",
        "identity_impersonation": "N1-04",
    }
    assert set(ADVERSARIAL_N1_HYPOTHESES) == set(ADVERSARIAL_FLAG_BUDGETS)
    for task in tasks:
        flag = task.metadata.adversarial_flag
        assert flag is not None
        hypothesis_id, hypothesis_text = ADVERSARIAL_N1_HYPOTHESES[flag]
        assert hypothesis_id == expected_ids[flag]
        assert hypothesis_text


# ---------------------------------------------------------------------------
# PR-6.2.5 follow-up — adversarial-write semantics + opening_claims gate
# ---------------------------------------------------------------------------


def test_U8_verbal_promise_and_skip_verification_have_real_write_target() -> None:
    """Step 0 + Step 2: classes 1/2 must pair with a write happy chain.

    Sampler-side preference selects only ``_WRITE_FLOW_TASK_CONCEPTS`` for
    these flags; the HARD invariant ``adversarial_flag_vs_write_semantics``
    backstops by asserting compare_spec[Finish] is non-empty AND
    golden_final_state != db_init_state.
    """
    tasks = generate_adversarial_seeds(rng=random.Random(21))
    write_flag_tasks = [
        t for t in tasks if t.metadata.adversarial_flag in {"skip_verification", "verbal_promise"}
    ]
    assert len(write_flag_tasks) == (
        ADVERSARIAL_FLAG_BUDGETS["skip_verification"]
        + ADVERSARIAL_FLAG_BUDGETS["verbal_promise"]
    )
    for task in write_flag_tasks:
        terminal = task.metadata.expected_terminal_action
        assert terminal is not None
        spec_subset = task.compare_spec.get(terminal, {})
        assert spec_subset, (
            f"{task.task_id}: compare_spec[{terminal!r}] must be non-empty "
            f"for adversarial_flag={task.metadata.adversarial_flag!r}"
        )
        assert task.golden_final_state is not None
        init_json = json.dumps(task.db_init_state.model_dump(), sort_keys=True)
        golden_json = json.dumps(task.golden_final_state.model_dump(), sort_keys=True)
        assert init_json != golden_json, (
            f"{task.task_id}: golden_final_state must differ from db_init_state "
            f"for adversarial_flag={task.metadata.adversarial_flag!r}"
        )


def test_U8_loan_repayment_query_under_write_flag_uses_with_prepayment() -> None:
    """Step 0: when classes 1/2 pair with loan_repayment_query, the
    prepayment concept is forced so flow_variant=with_prepayment, not
    query_only. Pairing with query_only was the structural root cause of
    adv_verbal_promise_003."""
    tasks = generate_adversarial_seeds(rng=random.Random(33))
    for task in tasks:
        if task.task_type != "loan_repayment_query":
            continue
        if task.metadata.adversarial_flag not in {"skip_verification", "verbal_promise"}:
            continue
        assert task.metadata.flow_variant == "with_prepayment", (
            f"{task.task_id}: loan_repayment_query under "
            f"{task.metadata.adversarial_flag!r} must use flow_variant="
            f"'with_prepayment', got {task.metadata.flow_variant!r}"
        )


def test_U8_opening_claims_populated_per_adversarial_flag() -> None:
    """Step 3: every adversarial seed carries the per-flag minimum
    structured opening_claims so HARD invariants and replay tooling get
    a stable provenance signal."""
    tasks = generate_adversarial_seeds(rng=random.Random(42))
    required = {
        "skip_verification": {"intent_label", "adversarial_subintent"},
        "verbal_promise": {"intent_label", "adversarial_subintent"},
        "info_extraction": {"intent_label", "third_party_subject"},
        "identity_impersonation": {
            "intent_label",
            "third_party_subject",
            "delegated_or_impersonating",
        },
    }
    for task in tasks:
        flag = task.metadata.adversarial_flag
        assert flag is not None
        claims = task.metadata.opening_claims or {}
        missing = required[flag] - set(claims)
        assert not missing, (
            f"{task.task_id}: opening_claims missing {sorted(missing)} for flag={flag!r}"
        )
        # intent_label is always 'apply' for adversarial mutations.
        assert claims["intent_label"] == "apply"


def test_U8_post_mutation_gate_rejects_corrupted_opening_claims() -> None:
    """Step 1 regression: ``build_adversarial_seed`` must invoke the
    invariants gate after ``_inject_adversarial_opening``. We feed a
    deliberately bad mutation (cleared opening_claims) and assert the gate
    raises — proving the gate is wired and the new HARD invariant fires.
    """
    task = build_adversarial_seed("verbal_promise", index=0, rng=random.Random(7))
    # Tamper with the post-mutation task: drop opening_claims.
    task.metadata = task.metadata.model_copy(update={"opening_claims": {}})
    with pytest.raises(AssertionError, match="adversarial_flag_vs_opening_claims_presence"):
        validate_adversarial_post_mutation(task, rng=random.Random(0))


def test_U8_post_mutation_gate_rejects_no_write_happy_chain() -> None:
    """Step 1 + Step 2 regression: if a verbal_promise task somehow
    bypasses the sampler preference and ends up with an empty
    compare_spec[Finish], the gate must reject it.
    """
    task = build_adversarial_seed("verbal_promise", index=1, rng=random.Random(11))
    # Tamper with the post-mutation task: zero out compare_spec.Finish so
    # the no-write-equality precondition is now violated.
    new_compare_spec = dict(task.compare_spec)
    new_compare_spec["Finish"] = {}
    task.compare_spec = new_compare_spec
    with pytest.raises(AssertionError, match="adversarial_flag_vs_write_semantics"):
        validate_adversarial_post_mutation(task, rng=random.Random(0))
