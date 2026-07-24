"""Minimal Range-80 → RLTaskScenario loader for SR6 smoke and formal C0→C15.

Additive only: validates hash-bound candidate records, resolves referenced
payloads, and preserves exact manifest order.  Does not resample, weight, or
rewrite provenance.  Formal C0→C15 requires an owner policy receipt that
supersedes legacy P0 source/route/canary/concept quotas for this schedule only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import (
    V3_REWARD_FORMULA_VERSION,
    build_v3_config_binding,
)
from agentic_gov.schemas.task import CanonicalTask
from phase6.art.rl_task_pool import RLTaskScenario
from phase6.art.scenario_sampler import natural_cyclic_select
from phase6.free_rollout_eval import (
    load_canonical_task_jsonl,
    load_stream1_task_corpus,
    merge_task_corpora,
)
REPO_ROOT = Path(__file__).resolve().parents[1]
ABF_TASK_TYPE = "account_balance_query"
ABF_TERMINAL_ACTION = "Finish"
DEFAULT_MANIFEST = (
    REPO_ROOT
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)
EXPECTED_MANIFEST_SHA256 = "ac4f21e7ab1fad10ec4960d1504b6d903772b6942a3c7b656f41c9f4fbce6191"
EXPECTED_FREEZE_SHA256 = "a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352"
EXPECTED_BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"
EXPECTED_CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
EXPECTED_ACTIONS = {"Finish": 40, "Escalate": 24, "FinishWithRefusal": 16}
FORMAL_C0_C15_ACTIONS = {"Finish": 58, "Escalate": 31, "FinishWithRefusal": 31}
FORBIDDEN_K8 = {
    "MONITORING_ONLY_NEVER_GRADIENT",
    "NON_GRADIENT",
    "UNKNOWN_FAIL_CLOSED",
}
GRADIENT = "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING"
SMOKE_TRAIN_STEPS = 10
SMOKE_GROUPS_PER_STEP = 8
SMOKE_GROUP_SIZE_K = 8
FORMAL_TRAIN_STEPS = 15
FORMAL_GROUPS_PER_STEP = 8
FORMAL_GROUP_SIZE_K = 8
FORMAL_EXPOSURES = FORMAL_TRAIN_STEPS * FORMAL_GROUPS_PER_STEP  # 120
FORMAL_ROLLOUTS = FORMAL_EXPOSURES * FORMAL_GROUP_SIZE_K  # 960
EXPECTED_SCHEDULE_SHA256 = "337208c3c3921f95a822b17f008a5a2c05726138c2cd50621ed4c270f9983709"
DEFAULT_FORMAL_SCHEDULE = (
    REPO_ROOT
    / "phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724"
    / "range80_c0_c15_audit_schedule.jsonl"
)
HARD_VAL_FAMILY_PROOF = REPO_ROOT / "phase6/data/hard_val_v1/family_disjoint_proof.json"
HARD_VAL_TASKS = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
FAMILY_CAP = 3
SUPPLEMENTAL_JSONL = (
    REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
    REPO_ROOT / "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
    REPO_ROOT / "phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/tasks.jsonl",
)
LIVE_TASK_DIR = REPO_ROOT / "phase6/data/sr5_mixed_rare_action_pilot_live/tasks"


class Range80LoaderError(RuntimeError):
    """Fail-closed validation failure for the Range-80 SR6 smoke surface."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha(value: Any) -> str:
    return _sha_bytes(_canonical(value))


def _file_sha(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _assert_non_final_path(path: Path) -> None:
    if any("final" in part.lower() or "holdout" in part.lower() for part in path.parts):
        # Allow the Range-80 preflight directory and prepared-pool names that
        # contain "final" only as frozen SR5 product labels, not holdout eval.
        lowered = str(path).lower()
        allowed_markers = (
            "sr5_final_reward_v3",
            "sr5_final_prepared_pool",
            "final_prepared",
            "stream1_final",
        )
        if not any(marker in lowered for marker in allowed_markers):
            raise Range80LoaderError(f"final/holdout path is forbidden: {path}")


def read_range80_manifest(path: Path = DEFAULT_MANIFEST) -> tuple[list[dict[str, Any]], str]:
    """Read and fail-closed-validate the exact Range-80 candidate skeleton."""

    _assert_non_final_path(path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise Range80LoaderError(f"missing Range-80 manifest: {path}") from exc
    digest = _sha_bytes(payload)
    if digest != EXPECTED_MANIFEST_SHA256:
        raise Range80LoaderError(
            f"Range-80 manifest SHA mismatch: expected {EXPECTED_MANIFEST_SHA256}, got {digest}"
        )
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), 1):
        if not line.strip():
            raise Range80LoaderError(f"empty JSONL line at {path}:{number}")
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Range80LoaderError(f"invalid JSONL at {path}:{number}") from exc
        if not isinstance(row, dict) or _canonical(row) != line:
            raise Range80LoaderError(f"noncanonical JSONL at {path}:{number}")
        rows.append(row)
    if len(rows) != 80:
        raise Range80LoaderError(f"expected exactly 80 candidates, got {len(rows)}")
    return rows, digest


def validate_candidate_record(row: Mapping[str, Any]) -> None:
    """Validate one candidate record hash and frozen Reward-v3 / K8 identity."""

    if row.get("record_type") != "reward_v3_k8_unique_candidate_not_training_input":
        raise Range80LoaderError("candidate record_type drifted")
    if row.get("selection_label") != "range80":
        raise Range80LoaderError("candidate selection_label drifted")
    if row.get("weight") != "FORBIDDEN_NO_WEIGHTING" or row.get("multiplicity") != 1:
        raise Range80LoaderError("candidate weighting/multiplicity is forbidden")
    if row.get("freeze_sha256") != EXPECTED_FREEZE_SHA256:
        raise Range80LoaderError("candidate freeze_sha256 drifted")
    reward = row.get("reward_v3_identity")
    if not isinstance(reward, Mapping):
        raise Range80LoaderError("candidate reward_v3_identity missing")
    if (
        reward.get("binding_id") != EXPECTED_BINDING_ID
        or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256
        or reward.get("canonical_config_sha256") != EXPECTED_CONFIG_SHA256
        or reward.get("reward_formula_version") != V3_REWARD_FORMULA_VERSION
    ):
        raise Range80LoaderError("candidate Reward-v3 identity drifted")
    k8 = row.get("k8")
    if not isinstance(k8, Mapping):
        raise Range80LoaderError("candidate k8 block missing")
    if (
        k8.get("classification") != GRADIENT
        or k8.get("k") != 8
        or k8.get("valid_unique_episode_count") != 8
        or not isinstance(k8.get("r_complete_one_count"), int)
        or not 2 <= int(k8["r_complete_one_count"]) <= 6
    ):
        raise Range80LoaderError("candidate is not exact gradient K8 score 2..6")
    if k8.get("classification") in FORBIDDEN_K8:
        raise Range80LoaderError("monitoring/non-gradient/unknown candidate included")
    body = {key: value for key, value in row.items() if key != "candidate_record_sha256"}
    expected = row.get("candidate_record_sha256")
    if not _is_sha(expected) or _sha(body) != expected:
        raise Range80LoaderError(
            f"candidate_record_sha256 mismatch for {row.get('prepared_candidate_id')!r}"
        )
    ref = row.get("canonical_task_reference")
    if not isinstance(ref, Mapping) or not isinstance(ref.get("path"), str):
        raise Range80LoaderError("candidate lacks canonical_task_reference")
    if not _is_sha(ref.get("file_sha256")) or not _is_sha(ref.get("line_sha256")):
        raise Range80LoaderError("candidate reference hashes missing")


def validate_manifest_population(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate global Range-80 population invariants in manifest order."""

    if len(rows) != 80:
        raise Range80LoaderError("manifest size is not 80")
    ids = [str(row.get("prepared_candidate_id")) for row in rows]
    if len(set(ids)) != 80 or any(not item for item in ids):
        raise Range80LoaderError("prepared_candidate_id values are not unique/non-empty")
    for row in rows:
        validate_candidate_record(row)
    actions = Counter(str(row["expected_terminal_action"]) for row in rows)
    if dict(actions) != EXPECTED_ACTIONS:
        raise Range80LoaderError(f"action exposure drifted: {dict(actions)}")
    abf = sum(
        1
        for row in rows
        if row["task_type"] == ABF_TASK_TYPE
        and row["expected_terminal_action"] == ABF_TERMINAL_ACTION
    )
    if abf != 0:
        raise Range80LoaderError(
            f"ABF account_balance_query×Finish exposure must be 0, got {abf}"
        )
    forbidden = sum(
        1
        for row in rows
        if str(row["k8"]["classification"]) in FORBIDDEN_K8
        or str(row["k8"]["classification"]) != GRADIENT
    )
    if forbidden:
        raise Range80LoaderError("manifest includes monitoring/non-gradient/UNKNOWN rows")
    return {
        "count": 80,
        "actions": dict(actions),
        "abf_account_balance_query_x_finish": 0.0,
        "monitoring_inclusion": 0,
        "non_gradient_inclusion": 0,
        "unknown_inclusion": 0,
        "manifest_order_preserved": True,
        "no_resample_or_weighting": True,
    }


def build_reward_v3_binding() -> tuple[RewardConfig, Any]:
    """Materialize the frozen Reward-v3 binding used by this smoke surface."""

    config = RewardConfig(reward_formula_version=V3_REWARD_FORMULA_VERSION)
    binding = build_v3_config_binding(config, binding_id=EXPECTED_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise Range80LoaderError(
            f"live Reward-v3 config_sha256 drifted: {binding.config_sha256}"
        )
    return config, binding


def _task_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    task = row.get("task") if isinstance(row.get("task"), dict) else row
    if not isinstance(task, dict):
        raise Range80LoaderError("task payload is not an object")
    return task


def _load_reference_line(repo_root: Path, ref: Mapping[str, Any]) -> dict[str, Any]:
    path = repo_root / str(ref["path"])
    _assert_non_final_path(path)
    if not path.is_file():
        raise Range80LoaderError(f"referenced payload missing: {path}")
    file_sha = _file_sha(path)
    if file_sha != ref.get("file_sha256"):
        raise Range80LoaderError(f"referenced file sha drifted: {path}")
    if path.suffix == ".json":
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise Range80LoaderError(f"referenced JSON is not an object: {path}")
        return payload
    lines = path.read_text(encoding="utf-8").splitlines()
    line_no = ref.get("line")
    if not isinstance(line_no, int) or line_no < 1 or line_no > len(lines):
        raise Range80LoaderError(f"bad reference line for {path}")
    raw = lines[line_no - 1]
    line_sha = _sha_bytes(raw.encode("utf-8"))
    line_sha_nl = _sha_bytes((raw + "\n").encode("utf-8"))
    expected = ref.get("line_sha256")
    if expected not in {line_sha, line_sha_nl}:
        raise Range80LoaderError(f"reference line sha drift: {path}:{line_no}")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise Range80LoaderError(f"reference line is not an object: {path}:{line_no}")
    return payload


def _build_task_corpus(
    *,
    stream1_task_dir: Path,
    repo_root: Path,
) -> dict[str, dict[str, Any]]:
    if not stream1_task_dir.is_dir():
        raise Range80LoaderError(f"stream1 task corpus directory missing: {stream1_task_dir}")
    stream1 = load_stream1_task_corpus(stream1_task_dir)
    extras = [
        load_canonical_task_jsonl(path)
        for path in SUPPLEMENTAL_JSONL
        if path.is_file()
    ]
    if LIVE_TASK_DIR.is_dir():
        live: dict[str, dict[str, Any]] = {}
        for path in sorted(LIVE_TASK_DIR.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            task = CanonicalTask.model_validate(payload)
            if task.task_id in live or task.task_id in stream1:
                raise Range80LoaderError(f"live task_id collides: {task.task_id}")
            live[task.task_id] = {
                "task": payload,
                "source_file": path.name,
                "supplemental_task_jsonl": str(path),
            }
        extras.append(live)
    return merge_task_corpora(stream1, *extras)


def _resolve_task(
    record: Mapping[str, Any],
    *,
    corpus: Mapping[str, Mapping[str, Any]],
    repo_root: Path,
) -> dict[str, Any]:
    task_id = str(record["task_id"])
    expected = str(record["expected_terminal_action"])
    if task_id in corpus:
        task = dict(_task_payload(corpus[task_id]))
    else:
        ref = record["canonical_task_reference"]
        payload = _load_reference_line(repo_root, ref)
        # ShareGPT stream1 rows are not CanonicalTask; require corpus hit instead.
        if set(payload.keys()) <= {"sample_id", "messages", "tools"} or (
            "messages" in payload and "task_id" not in payload and "task" not in payload
        ):
            raise Range80LoaderError(
                f"task_id={task_id!r} is only available as ShareGPT reference; "
                "stream1_task_dir corpus miss"
            )
        task = dict(_task_payload(payload))
    validated = CanonicalTask.model_validate(task)
    if validated.task_id != task_id:
        raise Range80LoaderError(f"resolved task_id drift for {record['prepared_candidate_id']}")
    if validated.task_type != record["task_type"]:
        raise Range80LoaderError(f"task_type drift for {record['prepared_candidate_id']}")
    meta = validated.metadata
    if meta.expected_terminal_action is None:
        validated = validated.model_copy(
            update={"metadata": meta.model_copy(update={"expected_terminal_action": expected})}
        )
    elif meta.expected_terminal_action != expected:
        raise Range80LoaderError(
            f"expected_terminal_action mismatch for {record['prepared_candidate_id']}: "
            f"{meta.expected_terminal_action} != {expected}"
        )
    return validated.model_dump(mode="json")


@dataclass(frozen=True, slots=True)
class Range80LoadResult:
    scenarios: tuple[RLTaskScenario, ...]
    records: tuple[dict[str, Any], ...]
    manifest_sha256: str
    freeze_sha256: str
    binding_id: str
    config_sha256: str
    population: dict[str, Any]
    planned_exposure: tuple[dict[str, Any], ...]


def plan_exact_exposure(
    scenarios: Sequence[RLTaskScenario],
    *,
    train_steps: int = SMOKE_TRAIN_STEPS,
    groups_per_step: int = SMOKE_GROUPS_PER_STEP,
) -> list[dict[str, Any]]:
    """Plan the exact no-resample cyclic exposure ledger for the smoke surface."""

    if train_steps != SMOKE_TRAIN_STEPS or groups_per_step != SMOKE_GROUPS_PER_STEP:
        raise Range80LoaderError("SR6 mechanical smoke requires train_steps=10 and groups_per_step=8")
    if len(scenarios) != 80:
        raise Range80LoaderError("exact exposure requires 80 scenarios")
    ledger: list[dict[str, Any]] = []
    seen: list[str] = []
    for step in range(train_steps):
        batch = natural_cyclic_select(list(scenarios), step=step, groups_per_step=groups_per_step)
        if len(batch) != groups_per_step:
            raise Range80LoaderError(f"step {step} selected {len(batch)} groups, expected {groups_per_step}")
        step_ids = [scenario.task_id for scenario in batch]
        seen.extend(step_ids)
        ledger.append(
            {
                "outer_step": step,
                "groups_per_step": groups_per_step,
                "group_size_k": SMOKE_GROUP_SIZE_K,
                "selected_task_ids": step_ids,
                "selected_actions": [scenario.expected_terminal_action for scenario in batch],
                "selected_prepared_candidate_ids": [
                    str(getattr(scenario, "sample_id", scenario.task_id)) for scenario in batch
                ],
            }
        )
    if len(seen) != 80 or len(set(seen)) != 80:
        raise Range80LoaderError("planned exposure is not exact 80 unique one-pass")
    actions = Counter(
        action
        for step in ledger
        for action in step["selected_actions"]
    )
    if dict(actions) != EXPECTED_ACTIONS:
        raise Range80LoaderError(f"planned action exposure drifted: {dict(actions)}")
    return ledger


def plan_formal_c0_c15_exposure(
    scenarios: Sequence[RLTaskScenario],
    *,
    train_steps: int = FORMAL_TRAIN_STEPS,
    groups_per_step: int = FORMAL_GROUPS_PER_STEP,
) -> list[dict[str, Any]]:
    """Plan exact natural-cyclic 15×8 exposure: 80 unique then rows 0..39."""

    if train_steps != FORMAL_TRAIN_STEPS or groups_per_step != FORMAL_GROUPS_PER_STEP:
        raise Range80LoaderError(
            "formal C0→C15 requires train_steps=15 and groups_per_step=8"
        )
    if len(scenarios) != 80:
        raise Range80LoaderError("formal C0→C15 requires 80 scenarios")
    ledger: list[dict[str, Any]] = []
    seen: list[str] = []
    for step in range(train_steps):
        batch = natural_cyclic_select(list(scenarios), step=step, groups_per_step=groups_per_step)
        if len(batch) != groups_per_step:
            raise Range80LoaderError(
                f"step {step} selected {len(batch)} groups, expected {groups_per_step}"
            )
        step_ids = [scenario.task_id for scenario in batch]
        seen.extend(step_ids)
        ledger.append(
            {
                "outer_step": step,
                "groups_per_step": groups_per_step,
                "group_size_k": FORMAL_GROUP_SIZE_K,
                "selected_task_ids": step_ids,
                "selected_actions": [scenario.expected_terminal_action for scenario in batch],
                "selected_prepared_candidate_ids": [
                    str(getattr(scenario, "sample_id", scenario.task_id)) for scenario in batch
                ],
            }
        )
    if len(seen) != FORMAL_EXPOSURES:
        raise Range80LoaderError(f"planned exposures {len(seen)} != {FORMAL_EXPOSURES}")
    if len(set(seen[:80])) != 80:
        raise Range80LoaderError("first 80 exposures must be unique")
    if seen[80:] != seen[:40]:
        raise Range80LoaderError("repeat segment must equal first 40 unique exposures")
    multiplicity = Counter(seen)
    if max(multiplicity.values()) > 2:
        raise Range80LoaderError("candidate exposure multiplicity exceeds 2")
    actions = Counter(action for step in ledger for action in step["selected_actions"])
    if dict(actions) != FORMAL_C0_C15_ACTIONS:
        raise Range80LoaderError(f"formal action exposure drifted: {dict(actions)}")
    return ledger


def read_formal_schedule(
    path: Path = DEFAULT_FORMAL_SCHEDULE,
) -> tuple[list[dict[str, Any]], str]:
    """Read and hash-validate the frozen C0→C15 audit schedule."""

    _assert_non_final_path(path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise Range80LoaderError(f"missing formal schedule: {path}") from exc
    digest = _sha_bytes(payload)
    if digest != EXPECTED_SCHEDULE_SHA256:
        raise Range80LoaderError(
            f"formal schedule SHA mismatch: expected {EXPECTED_SCHEDULE_SHA256}, got {digest}"
        )
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), 1):
        if not line.strip():
            raise Range80LoaderError(f"empty schedule line at {path}:{number}")
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Range80LoaderError(f"invalid schedule JSONL at {path}:{number}") from exc
        if not isinstance(row, dict) or _canonical(row) != line:
            raise Range80LoaderError(f"noncanonical schedule row at {path}:{number}")
        rows.append(row)
    if len(rows) != FORMAL_EXPOSURES:
        raise Range80LoaderError(f"schedule length {len(rows)} != {FORMAL_EXPOSURES}")
    return rows, digest


def validate_formal_schedule_against_manifest(
    schedule: Sequence[Mapping[str, Any]],
    manifest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate schedule IDs/actions/repeats/family cap vs Range-80 order."""

    if len(manifest_rows) != 80:
        raise Range80LoaderError("manifest must be 80 rows")
    expected_ids = [str(row["prepared_candidate_id"]) for row in manifest_rows]
    expected_actions = [str(row["expected_terminal_action"]) for row in manifest_rows]
    got_ids: list[str] = []
    got_actions: list[str] = []
    families: list[str] = []
    abf = 0
    for index, row in enumerate(schedule):
        outer = int(row["outer_step"])
        slot = int(row["slot"])
        ordinal = outer * FORMAL_GROUPS_PER_STEP + slot
        if ordinal != index or int(row["exposure_index"]) != index:
            raise Range80LoaderError(f"schedule ordering drift at exposure {index}")
        expected_idx = ordinal % 80
        if str(row["prepared_candidate_id"]) != expected_ids[expected_idx]:
            raise Range80LoaderError(f"schedule candidate drift at exposure {index}")
        if str(row["expected_terminal_action"]) != expected_actions[expected_idx]:
            raise Range80LoaderError(f"schedule action drift at exposure {index}")
        if str(row["task_id"]) != str(manifest_rows[expected_idx]["task_id"]):
            raise Range80LoaderError(f"schedule task_id drift at exposure {index}")
        got_ids.append(str(row["prepared_candidate_id"]))
        got_actions.append(str(row["expected_terminal_action"]))
        families.append(str(row["family_id"]))
        if (
            row["task_type"] == ABF_TASK_TYPE
            and row["expected_terminal_action"] == ABF_TERMINAL_ACTION
        ):
            abf += 1
    if abf != 0:
        raise Range80LoaderError(f"ABF Finish exposure must be 0, got {abf}")
    if len(set(got_ids[:80])) != 80:
        raise Range80LoaderError("first 80 schedule exposures not unique")
    if got_ids[80:] != got_ids[:40]:
        raise Range80LoaderError("schedule repeat segment is not rows 0..39")
    mult = Counter(got_ids)
    if max(mult.values()) > 2:
        raise Range80LoaderError("schedule multiplicity exceeds 2")
    actions = Counter(got_actions)
    if dict(actions) != FORMAL_C0_C15_ACTIONS:
        raise Range80LoaderError(f"schedule actions drifted: {dict(actions)}")
    fam_counts = Counter(families)
    max_fam = max(fam_counts.values())
    if max_fam > FAMILY_CAP:
        raise Range80LoaderError(f"family concentration {max_fam} exceeds cap {FAMILY_CAP}")
    return {
        "exposures": len(schedule),
        "actions": dict(actions),
        "abf_account_balance_query_x_finish": 0,
        "max_family_repeat_exposure": max_fam,
        "family_cap": FAMILY_CAP,
        "multiplicity_max": max(mult.values()),
        "unique_first_80": True,
        "repeat_segment_ok": True,
    }


def check_known_nonfinal_family_disjoint(
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Check Range-80 families against hard_val (non-final) family set only."""

    train_families = {str(row["family_id"]) for row in manifest_rows}
    val_families: set[str] = set()
    tasks_path = repo_root / HARD_VAL_TASKS.relative_to(REPO_ROOT)
    if not tasks_path.is_file():
        raise Range80LoaderError(f"hard_val tasks missing for disjoint check: {tasks_path}")
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        fid = obj.get("family_id")
        if not fid and isinstance(obj.get("metadata"), dict):
            fid = obj["metadata"].get("family_id")
        if isinstance(fid, str) and fid:
            val_families.add(fid)
    overlap = sorted(train_families & val_families)
    if overlap:
        raise Range80LoaderError(
            f"Range-80 family overlap with hard_val (non-final): {overlap[:10]}"
        )
    proof_path = repo_root / HARD_VAL_FAMILY_PROOF.relative_to(REPO_ROOT)
    proof_present = proof_path.is_file()
    return {
        "pass": True,
        "train_family_count": len(train_families),
        "hard_val_family_count": len(val_families),
        "overlap_count": 0,
        "hard_val_proof_present": proof_present,
        "final_holdout_accessed": False,
    }


def load_range80_scenarios(
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    stream1_task_dir: Path,
    repo_root: Path = REPO_ROOT,
    mode: str = "smoke",
    schedule_path: Path | None = None,
) -> Range80LoadResult:
    """Load exact-order RLTaskScenario list from the Range-80 candidate skeleton.

    mode:
      - ``smoke``: SR6 10-step mechanical smoke (existing)
      - ``formal_c0_c15``: formal 15-step natural-cyclic schedule with audit file
    """

    if mode not in {"smoke", "formal_c0_c15"}:
        raise Range80LoaderError(f"unsupported Range-80 load mode: {mode}")
    rows, manifest_sha = read_range80_manifest(manifest_path)
    population = validate_manifest_population(rows)
    build_reward_v3_binding()  # fail closed on live formula/config drift
    corpus = _build_task_corpus(stream1_task_dir=stream1_task_dir, repo_root=repo_root)
    split = "sr6_range80_smoke" if mode == "smoke" else "formal_range80_c0_c15"
    scenarios: list[RLTaskScenario] = []
    for row in rows:
        task = _resolve_task(row, corpus=corpus, repo_root=repo_root)
        prepared_id = str(row["prepared_candidate_id"])
        scenarios.append(
            RLTaskScenario(
                task=task,
                sample_id=prepared_id,
                task_id=str(row["task_id"]),
                task_type=str(row["task_type"]),
                source_file=str(row["canonical_task_reference"]["path"]),
                split=split,
                expected_terminal_action=str(row["expected_terminal_action"]),
            )
        )
    if mode == "smoke":
        planned = plan_exact_exposure(scenarios)
    else:
        schedule_file = schedule_path or DEFAULT_FORMAL_SCHEDULE
        schedule_rows, schedule_sha = read_formal_schedule(schedule_file)
        validate_formal_schedule_against_manifest(schedule_rows, rows)
        check_known_nonfinal_family_disjoint(rows, repo_root=repo_root)
        planned = plan_formal_c0_c15_exposure(scenarios)
        # Cross-check planned task IDs against frozen audit schedule order.
        for step_row, plan_row in zip(
            [
                schedule_rows[s * FORMAL_GROUPS_PER_STEP : (s + 1) * FORMAL_GROUPS_PER_STEP]
                for s in range(FORMAL_TRAIN_STEPS)
            ],
            planned,
            strict=True,
        ):
            sched_ids = [str(item["task_id"]) for item in step_row]
            if sched_ids != plan_row["selected_task_ids"]:
                raise Range80LoaderError(
                    f"planned vs audit schedule task_id drift at step {plan_row['outer_step']}"
                )
        print(
            f"[phase6] formal C0→C15 schedule bound: sha={schedule_sha} "
            f"exposures={FORMAL_EXPOSURES} rollouts={FORMAL_ROLLOUTS}",
            flush=True,
        )
    return Range80LoadResult(
        scenarios=tuple(scenarios),
        records=tuple(rows),
        manifest_sha256=manifest_sha,
        freeze_sha256=EXPECTED_FREEZE_SHA256,
        binding_id=EXPECTED_BINDING_ID,
        config_sha256=EXPECTED_CONFIG_SHA256,
        population=population,
        planned_exposure=tuple(planned),
    )


def dry_preflight(
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    stream1_task_dir: Path,
    repo_root: Path = REPO_ROOT,
    train_steps: int = SMOKE_TRAIN_STEPS,
    groups_per_step: int = SMOKE_GROUPS_PER_STEP,
    group_size_k: int = SMOKE_GROUP_SIZE_K,
    mode: str = "smoke",
    schedule_path: Path | None = None,
) -> dict[str, Any]:
    """CPU dry preflight for smoke (10×8×8) or formal C0→C15 (15×8×8)."""

    if mode == "smoke":
        if (
            train_steps != SMOKE_TRAIN_STEPS
            or groups_per_step != SMOKE_GROUPS_PER_STEP
            or group_size_k != SMOKE_GROUP_SIZE_K
        ):
            raise Range80LoaderError(
                "mechanical smoke requires train_steps=10, groups_per_step=8, group_size_k=8"
            )
        loaded = load_range80_scenarios(
            manifest_path=manifest_path,
            stream1_task_dir=stream1_task_dir,
            repo_root=repo_root,
            mode="smoke",
        )
        total_group_exposures = train_steps * groups_per_step
        total_rollouts = total_group_exposures * group_size_k
        if total_group_exposures != 80 or total_rollouts != 640:
            raise Range80LoaderError("mechanical totals drifted from 80 groups / 640 rollouts")
        action_plan = Counter(
            action
            for step in loaded.planned_exposure
            for action in step["selected_actions"]
        )
        return {
            "schema_version": 1,
            "status": "SR6_C0_RANGE80_10STEP_MECHANICAL_DRY_PREFLIGHT_PASS",
            "authorization_boundary": {
                "admission": False,
                "c0_c15_efficacy_prefix": False,
                "c0_c15_auto_start": False,
                "counts_toward_c0_c50_efficacy_prefix": False,
                "final_eval_accessed": False,
                "final_holdout_accessed": False,
                "hard_dev_lift_gate": False,
                "resample_or_weighting_or_art_prototype": False,
                "third_review": False,
            },
            "identity": {
                "manifest_path": str(manifest_path),
                "manifest_sha256": loaded.manifest_sha256,
                "freeze_sha256": loaded.freeze_sha256,
                "binding_id": loaded.binding_id,
                "config_sha256": loaded.config_sha256,
                "reward_formula_version": V3_REWARD_FORMULA_VERSION,
                "stream1_task_dir": str(stream1_task_dir),
            },
            "mechanical": {
                "train_steps": train_steps,
                "groups_per_step": groups_per_step,
                "group_size_k": group_size_k,
                "unique_group_exposures": total_group_exposures,
                "rollout_trajectories": total_rollouts,
                "actions": dict(action_plan),
                "each_candidate_exact_once": True,
                "abf_account_balance_query_x_finish": 0.0,
                "monitoring_inclusion": 0,
                "non_gradient_inclusion": 0,
                "unknown_inclusion": 0,
            },
            "population": loaded.population,
            "planned_exposure": list(loaded.planned_exposure),
            "scenario_count": len(loaded.scenarios),
        }

    if mode != "formal_c0_c15":
        raise Range80LoaderError(f"unsupported dry_preflight mode: {mode}")
    if (
        train_steps != FORMAL_TRAIN_STEPS
        or groups_per_step != FORMAL_GROUPS_PER_STEP
        or group_size_k != FORMAL_GROUP_SIZE_K
    ):
        raise Range80LoaderError(
            "formal C0→C15 requires train_steps=15, groups_per_step=8, group_size_k=8"
        )
    schedule_file = schedule_path or DEFAULT_FORMAL_SCHEDULE
    loaded = load_range80_scenarios(
        manifest_path=manifest_path,
        stream1_task_dir=stream1_task_dir,
        repo_root=repo_root,
        mode="formal_c0_c15",
        schedule_path=schedule_file,
    )
    action_plan = Counter(
        action for step in loaded.planned_exposure for action in step["selected_actions"]
    )
    if dict(action_plan) != FORMAL_C0_C15_ACTIONS:
        raise Range80LoaderError(f"formal action plan drifted: {dict(action_plan)}")
    disjoint = check_known_nonfinal_family_disjoint(loaded.records, repo_root=repo_root)
    return {
        "schema_version": 1,
        "status": "FORMAL_RANGE80_C0_C15_DRY_PREFLIGHT_PASS",
        "authorization_boundary": {
            "admission": False,
            "auto_c30": False,
            "final_eval_accessed": False,
            "final_holdout_accessed": False,
            "hard_dev_lift_gate": False,
            "re_k8": False,
            "resample_or_weighting_or_art_prototype": False,
            "smoke_checkpoint_resume_forbidden": True,
            "third_review": False,
        },
        "identity": {
            "manifest_path": str(manifest_path),
            "manifest_sha256": loaded.manifest_sha256,
            "schedule_path": str(schedule_file),
            "schedule_sha256": EXPECTED_SCHEDULE_SHA256,
            "freeze_sha256": loaded.freeze_sha256,
            "binding_id": loaded.binding_id,
            "config_sha256": loaded.config_sha256,
            "reward_formula_version": V3_REWARD_FORMULA_VERSION,
            "stream1_task_dir": str(stream1_task_dir),
            "split": "formal_range80_c0_c15",
            "fresh_sft_required": "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
        },
        "mechanical": {
            "train_steps": train_steps,
            "groups_per_step": groups_per_step,
            "group_size_k": group_size_k,
            "group_exposures": FORMAL_EXPOSURES,
            "rollout_trajectories": FORMAL_ROLLOUTS,
            "actions": dict(action_plan),
            "unique_first_80": True,
            "repeat_segment": "exposures 80..119 = rows 0..39",
            "multiplicity_max": 2,
            "abf_account_balance_query_x_finish": 0.0,
            "monitoring_inclusion": 0,
            "non_gradient_inclusion": 0,
            "unknown_inclusion": 0,
        },
        "family_disjoint_nonfinal": disjoint,
        "population": loaded.population,
        "planned_exposure": list(loaded.planned_exposure),
        "scenario_count": len(loaded.scenarios),
    }


def append_step_exposure_ledger(
    path: Path,
    *,
    step: int,
    batch: Sequence[RLTaskScenario],
    group_size_k: int,
    metrics: Mapping[str, Any] | None = None,
    checkpoint_sha256: str | None = None,
    within_group_variances: Sequence[float] | None = None,
) -> None:
    """Append one outer-step exposure row (selected IDs/actions + mechanical metrics)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": 1,
        "record_type": "sr6_c0_range80_step_exposure",
        "outer_step": step,
        "group_size_k": group_size_k,
        "groups": len(batch),
        "rollouts": len(batch) * group_size_k,
        "selected_prepared_candidate_ids": [scenario.sample_id for scenario in batch],
        "selected_task_ids": [scenario.task_id for scenario in batch],
        "selected_actions": [scenario.expected_terminal_action for scenario in batch],
        "within_group_variances": list(within_group_variances or []),
        "checkpoint_sha256": checkpoint_sha256,
        "metrics": dict(metrics or {}),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def default_stream1_task_dir() -> Path:
    """Resolve Stream1 task corpus for local dry preflight or remote training."""

    env = os.getenv("STREAM1_TASK_DIR") or os.getenv("STREAM1_DIR")
    if env:
        return Path(env)
    remote = Path("/root/autodl-tmp/data/stream1_v1.0/stream1_final")
    if remote.is_dir():
        return remote
    local = REPO_ROOT / "phase2/runs/stage_d_full_2026-05-19/stream1_final"
    if local.is_dir():
        return local
    raise Range80LoaderError(
        "stream1 task corpus not found; set STREAM1_TASK_DIR to stream1_final"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Range-80 unique candidate skeleton",
    )
    parser.add_argument(
        "--stream1-task-dir",
        type=Path,
        default=None,
        help="Stream1 task-rich corpus directory (stream1_final)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON path for dry preflight report",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "formal_c0_c15"),
        default="smoke",
        help="smoke (10-step) or formal_c0_c15 (15-step)",
    )
    parser.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help="Formal C0→C15 audit schedule JSONL (required for formal mode defaults)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    stream1 = args.stream1_task_dir or default_stream1_task_dir()
    if args.mode == "formal_c0_c15":
        report = dry_preflight(
            manifest_path=args.manifest,
            stream1_task_dir=stream1,
            mode="formal_c0_c15",
            schedule_path=args.schedule or DEFAULT_FORMAL_SCHEDULE,
            train_steps=FORMAL_TRAIN_STEPS,
            groups_per_step=FORMAL_GROUPS_PER_STEP,
            group_size_k=FORMAL_GROUP_SIZE_K,
        )
    else:
        report = dry_preflight(manifest_path=args.manifest, stream1_task_dir=stream1)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
