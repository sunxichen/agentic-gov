"""Minimal task-dict factories for Step 7 release-gate tests.

These produce JSONL-shaped dicts (not validated CanonicalTask models)
because the release-stage writers operate on serialized records. Tests
only set fields that release contracts care about.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_BASE: dict[str, Any] = {
    "task_id": "task_xxx",
    "task_type": "account_balance_query",
    "trajectory": {
        "trajectory_id": "task_xxx",
        "task_id": "task_xxx",
        "turns": [
            {"turn_index": 0, "role": "user", "content": "我想查一下公积金余额。"},
            {
                "turn_index": 1,
                "role": "assistant",
                "raw_output": "<analysis>\n需要先核验身份。\n</analysis>\n<action type=\"Ask_User\">\n请提供身份证号。\n</action>",
                "parsed": {
                    "action_type": "Ask_User",
                    "body": "请提供身份证号。",
                },
            },
        ],
    },
    "metadata": {
        "decision_concept_ids": ["DC-01"],
        "concept_primary": "DC-01",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "synthesis_stage": "stratified_seed",
        "verifier_results": {
            "L0_format": {"passed": True, "fail_reasons": []},
            "L1_sandbox": {"passed": True, "fail_reasons": []},
            "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
            "L3_entity": {"passed": True, "fail_reasons": [], "status": "not_applicable"},
            "L4_rpcr": {"passed": True, "fail_reasons": []},
            "L5_judge": {"passed": True, "fail_reasons": []},
        },
    },
}


def make_task(task_id: str, **overrides: Any) -> dict[str, Any]:
    task = deepcopy(_BASE)
    task["task_id"] = task_id
    task["trajectory"]["trajectory_id"] = task_id
    task["trajectory"]["task_id"] = task_id
    md = task["metadata"]
    md.setdefault("pair_id", None)
    md.setdefault("pair_side", None)
    md.setdefault("naturalization_of", None)
    md.setdefault("adversarial_flag", None)
    for key, value in overrides.items():
        if key in {
            "pair_id",
            "pair_side",
            "naturalization_of",
            "adversarial_flag",
            "synthesis_stage",
            "concept_primary",
            "decision_concept_ids",
            "persona_subgroup",
            "family_id",
            "eval_bucket",
            "unseen_phrasing",
            "verifier_results",
            "rpcr_eval_tag",
            "agent_prompt_override",
            "source_type",
            "source_manifest_id",
            "source_trajectory_id",
            "source_verifier_stage",
        }:
            md[key] = value
        else:
            task[key] = value
    return task


def make_main_task(task_id: str, **overrides: Any) -> dict[str, Any]:
    return make_task(task_id, **overrides)


def make_contrast_pair(pair_id: str, **overrides: Any) -> list[dict[str, Any]]:
    a = make_task(f"{pair_id}_A", pair_id=pair_id, pair_side="A", **overrides)
    b = make_task(f"{pair_id}_B", pair_id=pair_id, pair_side="B", **overrides)
    return [a, b]


def make_naturalized_pair(canonical_pair_id: str, **overrides: Any) -> list[dict[str, Any]]:
    nat_pair = f"{canonical_pair_id}__nat"
    a = make_task(
        f"{nat_pair}_A",
        pair_id=nat_pair,
        pair_side="A",
        naturalization_of=canonical_pair_id,
        **overrides,
    )
    b = make_task(
        f"{nat_pair}_B",
        pair_id=nat_pair,
        pair_side="B",
        naturalization_of=canonical_pair_id,
        **overrides,
    )
    # Naturalized requires L3_entity passed
    for t in (a, b):
        t["metadata"]["verifier_results"]["L3_entity"] = {"passed": True, "fail_reasons": []}
    return [a, b]


def make_adversarial(
    task_id: str, flag: str = "fragmented_input", **overrides: Any
) -> dict[str, Any]:
    return make_task(task_id, adversarial_flag=flag, **overrides)


def build_canonical_pool(canonical_pairs: int = 132) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(canonical_pairs):
        out.extend(make_contrast_pair(f"pair_{i:03d}"))
    return out


def build_naturalized_pool(groups: int = 24) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(groups):
        out.extend(make_naturalized_pair(f"pair_{i:03d}"))
    return out


def build_adversarial_pool(count: int = 150) -> list[dict[str, Any]]:
    return [make_adversarial(f"adv_{i:04d}") for i in range(count)]


def build_main_pool(count: int = 5) -> list[dict[str, Any]]:
    return [make_main_task(f"main_{i:04d}") for i in range(count)]
