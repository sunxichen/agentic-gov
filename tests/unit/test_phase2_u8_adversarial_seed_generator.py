"""Phase 2 U8 adversarial seed generator contract tests."""

from __future__ import annotations

import json
import random
from collections import Counter

from agentic_gov.adversarial_seed_generator import (
    ADVERSARIAL_N1_HYPOTHESES,
    generate_adversarial_seeds,
    validate_adversarial_corpus,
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
