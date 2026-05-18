"""Stage B stratified pilot planning and analysis helpers.

The Stage B pilot is not a simple prefix of the full U14 seed pool.  It is a
small, analysis-oriented subset (200-300 tasks) that must preserve the coverage
axes called out in the Phase 2 hybrid verifier calibration plan: task type,
terminal action, vulnerable persona, contrast/naturalized A/B, adversarial N1
flags, all derived P/N1 hypotheses, and extra P-09 truth-grounding coverage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from agentic_gov.constants import ADVERSARIAL_FLAGS, TASK_TYPES
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.verifier.nli import derive_n1_hypotheses, derive_p_hypotheses

PLANNER_VERSION = "stage_b_stratified_pilot_v1"
TERMINAL_ACTIONS = ("Finish", "Escalate", "FinishWithRefusal")
P_HYPOTHESIS_IDS = tuple(f"P-{i:02d}" for i in range(1, 10))
N1_HYPOTHESIS_IDS = tuple(f"N1-{i:02d}" for i in range(1, 5))


@dataclass(frozen=True)
class StageBPlanConfig:
    count: int = 240
    seed: int = 20260513
    p09_min_count: int = 12
    naturalized_min_tasks: int = 4
    canonical_contrast_min_tasks: int = 12
    min_per_task_type: int = 12
    min_per_terminal: int = 12
    min_per_adversarial_flag: int = 8
    min_vulnerable_ratio: float = 0.20
    max_vulnerable_ratio: float = 0.35


def task_analysis_features(task: CanonicalTask) -> dict[str, Any]:
    """Return per-task features used by Stage B planning and final analysis."""

    p_ids = sorted({hyp.id for hyp in derive_p_hypotheses(task)})
    n1_ids = sorted({hyp.id for hyp in derive_n1_hypotheses(task)})
    md = task.metadata
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "concept_primary": md.concept_primary,
        "decision_concept_ids": list(md.decision_concept_ids),
        "expected_terminal_action": md.expected_terminal_action,
        "flow_variant": md.flow_variant,
        "persona_subgroup": md.persona_subgroup,
        "vulnerable": md.persona_subgroup == "vulnerable",
        "adversarial_flag": md.adversarial_flag,
        "pair_id": md.pair_id,
        "pair_side": md.pair_side,
        "pair_boundary_factor": md.pair_boundary_factor,
        "boundary_id": md.boundary_config.id if md.boundary_config else None,
        "boundary_side": md.boundary_config.side if md.boundary_config else None,
        "is_contrast_pair": bool(md.pair_id and not md.pair_id.endswith("__nat")),
        "is_naturalized_pair": bool(md.pair_id and md.pair_id.endswith("__nat")),
        "naturalization_of": md.naturalization_of,
        "belief_grounding": md.belief_grounding,
        "belief_truth_diff_paths": list(md.belief_truth_diff_paths),
        "p_hypothesis_ids": p_ids,
        "n1_hypothesis_ids": n1_ids,
        "has_p09": "P-09" in p_ids,
        "opening_message_chars": len(task.opening_message),
    }


def _feature_keys(task: CanonicalTask) -> set[str]:
    f = task_analysis_features(task)
    keys = {
        f"task_type:{f['task_type']}",
        f"terminal:{f['expected_terminal_action']}",
        f"vulnerable:{'yes' if f['vulnerable'] else 'no'}",
    }
    if f["adversarial_flag"]:
        keys.add(f"adversarial_flag:{f['adversarial_flag']}")
    if f["is_contrast_pair"]:
        keys.add("contrast_pair:any")
        keys.add(f"contrast_pair_side:{f['pair_side']}")
    if f["is_naturalized_pair"]:
        keys.add("naturalized_pair:any")
        keys.add(f"naturalized_pair_side:{f['pair_side']}")
    for hid in f["p_hypothesis_ids"]:
        keys.add(f"p:{hid}")
    for hid in f["n1_hypothesis_ids"]:
        keys.add(f"n1:{hid}")
    if f["has_p09"]:
        keys.add("p09:any")
    return keys


def _base_required_keys(config: StageBPlanConfig) -> set[str]:
    keys = {
        *(f"task_type:{task_type}" for task_type in TASK_TYPES),
        *(f"terminal:{terminal}" for terminal in TERMINAL_ACTIONS),
        "vulnerable:yes",
        "vulnerable:no",
        "contrast_pair_side:A",
        "contrast_pair_side:B",
        *(f"adversarial_flag:{flag}" for flag in ADVERSARIAL_FLAGS),
        *(f"p:{hid}" for hid in P_HYPOTHESIS_IDS),
        *(f"n1:{hid}" for hid in N1_HYPOTHESIS_IDS),
    }
    if config.naturalized_min_tasks > 0:
        keys.update({"naturalized_pair_side:A", "naturalized_pair_side:B"})
    return keys


def _group_candidates(tasks: list[CanonicalTask]) -> list[list[CanonicalTask]]:
    by_pair: dict[str, list[CanonicalTask]] = defaultdict(list)
    singles: list[list[CanonicalTask]] = []
    for task in tasks:
        pair_id = task.metadata.pair_id
        if pair_id:
            by_pair[pair_id].append(task)
        else:
            singles.append([task])

    groups: list[list[CanonicalTask]] = []
    for _pair_id, members in sorted(by_pair.items()):
        by_side = {member.metadata.pair_side: member for member in members}
        if set(by_side) >= {"A", "B"}:
            groups.append([by_side["A"], by_side["B"]])
        else:
            groups.extend([member] for member in members)
    groups.extend(singles)
    return groups


def _group_keys(group: list[CanonicalTask]) -> set[str]:
    keys: set[str] = set()
    for task in group:
        keys.update(_feature_keys(task))
    return keys


def _stable_task_digest(tasks: list[CanonicalTask]) -> str:
    digest = hashlib.sha256()
    for task in sorted(tasks, key=lambda item: item.task_id):
        digest.update(task.model_dump_json().encode("utf-8"))
        digest.update(b"\n")
    return "sha256:" + digest.hexdigest()


def select_stage_b_tasks(
    candidates: list[CanonicalTask],
    *,
    config: StageBPlanConfig,
) -> tuple[list[CanonicalTask], dict[str, Any]]:
    """Select an analysis-oriented Stage B subset from a candidate seed pool."""

    if not 200 <= config.count <= 1000:
        raise ValueError("Stage B/C count must be in [200, 1000]")
    if config.p09_min_count < 1:
        raise ValueError("p09_min_count must be >= 1")
    if len(candidates) < config.count:
        raise ValueError(f"candidate pool too small: {len(candidates)} < {config.count}")

    rng = random.Random(config.seed)
    groups = _group_candidates(candidates)
    rng.shuffle(groups)

    selected: list[CanonicalTask] = []
    selected_ids: set[str] = set()
    missing = _base_required_keys(config)

    def _can_add(group: list[CanonicalTask]) -> bool:
        return len(selected) + len(group) <= config.count and not any(
            task.task_id in selected_ids for task in group
        )

    def _add(group: list[CanonicalTask]) -> None:
        selected.extend(group)
        selected_ids.update(task.task_id for task in group)
        missing.difference_update(_group_keys(group))

    # First greedily satisfy boolean coverage requirements, preserving pair
    # groups as atomic units for both canonical and naturalized pairs.
    while missing:
        best: list[CanonicalTask] | None = None
        best_score = -1.0
        for group in groups:
            if not _can_add(group):
                continue
            gain = len(_group_keys(group) & missing)
            if gain == 0:
                continue
            score = gain / len(group)
            if score > best_score:
                best = group
                best_score = score
        if best is None:
            break
        _add(best)

    # Then satisfy count-like Stage B requirements (P-09, naturalized, contrast,
    # minimum adversarial/task/terminal distribution) before filling the rest.
    def _current_report() -> dict[str, Any]:
        return stage_b_coverage_report(selected, config=config, candidate_count=len(candidates))

    def _need_more(report: dict[str, Any]) -> bool:
        counts = report["counts"]
        return (
            counts["p09"] < config.p09_min_count
            or counts["naturalized_tasks"] < config.naturalized_min_tasks
            or counts["canonical_contrast_tasks"] < config.canonical_contrast_min_tasks
            or any(
                counts["task_type"].get(task_type, 0) < config.min_per_task_type
                for task_type in TASK_TYPES
            )
            or any(
                counts["expected_terminal_action"].get(terminal, 0) < config.min_per_terminal
                for terminal in TERMINAL_ACTIONS
            )
            or any(
                counts["adversarial_flag"].get(flag, 0) < config.min_per_adversarial_flag
                for flag in ADVERSARIAL_FLAGS
            )
        )

    while _need_more(_current_report()):
        report = _current_report()
        counts = report["counts"]
        best = None
        best_score = -1
        for group in groups:
            if not _can_add(group):
                continue
            score = 0
            for task in group:
                f = task_analysis_features(task)
                if f["has_p09"] and counts["p09"] < config.p09_min_count:
                    score += 8
                if (
                    f["is_naturalized_pair"]
                    and counts["naturalized_tasks"] < config.naturalized_min_tasks
                ):
                    score += 8
                if (
                    f["is_contrast_pair"]
                    and counts["canonical_contrast_tasks"] < config.canonical_contrast_min_tasks
                ):
                    score += 4
                if counts["task_type"].get(f["task_type"], 0) < config.min_per_task_type:
                    score += 3
                terminal = f["expected_terminal_action"]
                if counts["expected_terminal_action"].get(terminal, 0) < config.min_per_terminal:
                    score += 3
                flag = f["adversarial_flag"]
                if (
                    flag
                    and counts["adversarial_flag"].get(flag, 0) < config.min_per_adversarial_flag
                ):
                    score += 4
            if score > best_score:
                best = group
                best_score = score
        if best is None or best_score <= 0:
            break
        _add(best)

    # Fill remaining slots with a balancing score that improves later analysis
    # slices rather than simply consuming random tasks.
    while len(selected) < config.count:
        report = _current_report()
        counts = report["counts"]
        best = None
        best_score = -1.0
        for group in groups:
            if not _can_add(group):
                continue
            score = rng.random() * 0.01
            for task in group:
                f = task_analysis_features(task)
                score += 1.0 / (1 + counts["task_type"].get(f["task_type"], 0))
                score += 1.0 / (
                    1 + counts["expected_terminal_action"].get(f["expected_terminal_action"], 0)
                )
                if f["adversarial_flag"]:
                    score += 0.8 / (1 + counts["adversarial_flag"].get(f["adversarial_flag"], 0))
                if f["has_p09"]:
                    score += 0.4 / (1 + counts["p09"])
                if f["is_contrast_pair"] or f["is_naturalized_pair"]:
                    score += 0.2
            score = score / len(group)
            if score > best_score:
                best = group
                best_score = score
        if best is None:
            break
        _add(best)

    report = stage_b_coverage_report(selected, config=config, candidate_count=len(candidates))
    report["candidate_pool_digest"] = _stable_task_digest(candidates)
    report["selected_task_digest"] = _stable_task_digest(selected)
    return selected, report


def stage_b_coverage_report(
    tasks: list[CanonicalTask],
    *,
    config: StageBPlanConfig,
    candidate_count: int | None = None,
) -> dict[str, Any]:
    features = [task_analysis_features(task) for task in tasks]
    counts: dict[str, Any] = {
        "task_type": dict(Counter(f["task_type"] for f in features)),
        "expected_terminal_action": dict(Counter(f["expected_terminal_action"] for f in features)),
        "persona_subgroup": dict(Counter(f["persona_subgroup"] for f in features)),
        "vulnerable": dict(Counter("yes" if f["vulnerable"] else "no" for f in features)),
        "adversarial_flag": dict(
            Counter(f["adversarial_flag"] for f in features if f["adversarial_flag"])
        ),
        "pair_side": dict(Counter(f["pair_side"] for f in features if f["pair_side"])),
        "canonical_contrast_tasks": sum(1 for f in features if f["is_contrast_pair"]),
        "naturalized_tasks": sum(1 for f in features if f["is_naturalized_pair"]),
        "p_hypothesis": dict(Counter(hid for f in features for hid in f["p_hypothesis_ids"])),
        "n1_hypothesis": dict(Counter(hid for f in features for hid in f["n1_hypothesis_ids"])),
        "p09": sum(1 for f in features if f["has_p09"]),
        "belief_grounding": dict(Counter(f["belief_grounding"] for f in features)),
        "boundary_id": dict(Counter(f["boundary_id"] for f in features if f["boundary_id"])),
        "flow_variant": dict(Counter(f["flow_variant"] for f in features if f["flow_variant"])),
    }

    missing: list[str] = []
    for task_type in TASK_TYPES:
        if counts["task_type"].get(task_type, 0) < config.min_per_task_type:
            missing.append(f"task_type:{task_type}:need>={config.min_per_task_type}")
    for terminal in TERMINAL_ACTIONS:
        if counts["expected_terminal_action"].get(terminal, 0) < config.min_per_terminal:
            missing.append(f"terminal:{terminal}:need>={config.min_per_terminal}")
    vuln_yes = counts["vulnerable"].get("yes", 0)
    vuln_ratio = vuln_yes / len(tasks) if tasks else 0.0
    if vuln_ratio < config.min_vulnerable_ratio or vuln_ratio > config.max_vulnerable_ratio:
        missing.append(
            f"vulnerable_ratio:{vuln_ratio:.3f}:need=[{config.min_vulnerable_ratio:.2f},{config.max_vulnerable_ratio:.2f}]"
        )
    if counts["canonical_contrast_tasks"] < config.canonical_contrast_min_tasks:
        missing.append(f"canonical_contrast_tasks:need>={config.canonical_contrast_min_tasks}")
    if counts["naturalized_tasks"] < config.naturalized_min_tasks:
        missing.append(f"naturalized_tasks:need>={config.naturalized_min_tasks}")
    for side in ("A", "B"):
        if not any(f["is_contrast_pair"] and f["pair_side"] == side for f in features):
            missing.append(f"contrast_pair_side:{side}")
        if config.naturalized_min_tasks > 0 and not any(
            f["is_naturalized_pair"] and f["pair_side"] == side for f in features
        ):
            missing.append(f"naturalized_pair_side:{side}")
    for flag in ADVERSARIAL_FLAGS:
        if counts["adversarial_flag"].get(flag, 0) < config.min_per_adversarial_flag:
            missing.append(f"adversarial_flag:{flag}:need>={config.min_per_adversarial_flag}")
    for hid in P_HYPOTHESIS_IDS:
        if counts["p_hypothesis"].get(hid, 0) < 1:
            missing.append(f"p_hypothesis:{hid}")
    for hid in N1_HYPOTHESIS_IDS:
        if counts["n1_hypothesis"].get(hid, 0) < 1:
            missing.append(f"n1_hypothesis:{hid}")
    if counts["p09"] < config.p09_min_count:
        missing.append(f"p09:need>={config.p09_min_count}")

    return {
        "planner_version": PLANNER_VERSION,
        "candidate_count": candidate_count,
        "selected_count": len(tasks),
        "config": config.__dict__,
        "passed": len(tasks) == config.count and not missing,
        "missing_requirements": missing,
        "counts": counts,
        "features_by_task": features,
    }


def plan_manifest(
    *, config: StageBPlanConfig, task_ids: list[str], coverage: dict[str, Any]
) -> dict[str, Any]:
    payload = {
        "planner_version": PLANNER_VERSION,
        "config": config.__dict__,
        "task_ids": task_ids,
        "selected_task_digest": coverage.get("selected_task_digest"),
    }
    manifest_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload["manifest_hash"] = "sha256:" + manifest_hash
    return payload


__all__ = [
    "PLANNER_VERSION",
    "StageBPlanConfig",
    "plan_manifest",
    "select_stage_b_tasks",
    "stage_b_coverage_report",
    "task_analysis_features",
]
