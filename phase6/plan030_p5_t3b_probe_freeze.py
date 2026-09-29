"""P5-T3b learnability probe execution freeze (CPU-only, 1800 x K8).

CPU-only freeze builder for the T3b learnability probe: it consumes the
frozen T3b membership manifest (``phase6/data/plan030_p5_t3b_members_v1/
tasks.jsonl``, split=train, 1,800 tasks) and the orchestrator-recorded GPU
receipt (sha ``2dc12c94...``), and emits the execution freeze + candidate
skeleton + 14,400-row episode schedule + the wave-1 subset (360 tasks x 8 =
2,880 episodes) that the T3b executor (``plan030_p5_t3b_probe_executor``)
and the result analyzer (``plan030_p5_t3b_probe_analyze``) consume.

W12 repin: the canonical freeze is now r2 (``FREEZE_ID``), built from the
current membership (pur×Esc L1 manual→frozen 70 swaps, a3f6c8e; tasks.jsonl
sha 8fbc21c1..., membership manifest self_sha 576ed447...) into
``freeze_v2/``.  The r1 freeze (``freeze/``) is immutable historical evidence
consumed by the cross-freeze merge analyzer; the receipt pin and the
authorized host token are unchanged.

Scope declaration (must hold): this module never loads a model, never touches
a GPU, never calls a provider, and never runs K8 / training / eval.  Freeze
construction is a pure function of committed inputs; ``verify`` recomputes
every artifact byte-for-byte (orchestrator workflow Rule 7).

Bindings (authoritative, read-only):

- membership manifest: ``phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl``
  (3,100 rows; split=train 1,800 across 12 cells x 150; may_enter_gradient
  true).  Content sha256 is bound into the freeze and re-verified by the
  executor host preflight.
- membership partition manifest: ``phase6/data/plan030_p5_t3b_partition_v1/
  membership_manifest.json`` (self_sha 576ed447...; pins tasks.jsonl sha
  8fbc21c1...).  The manifest self_sha is bound into the freeze.
- GPU receipt: ``phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence/
  owner_learnability_probe_authorization_receipt.json`` (sha
  ``2dc12c9412d0d209bc030c13078c14bbe8246f66a27bf5b32cc8c092436760d6``;
  episode budget 14,400; wave1 360 tasks x 8 = 2,880; agent ckpt720; host
  autodl-container-7a464891ed-4ec95147; JRA hybrid judge chain with
  adjudicator on).
- reward-v3 binding id ``sr5-final-prepared-pool-k8-v3-r1`` (config sha
  ``5482babb...``) - the same frozen binding the sr5/sr6 K8 classification
  evidence consumed; reuse, never re-pin.

Seed policy: each schedule row records ``episode_seed`` (a frozen constant
derived from freeze_id + task_id + rollout_index).  The executor/backends
never consume it (the pair evidence records the runtime-derived binding seed
per the sr5/sr6 K8 convention; no seed-paired / replay-equivalent claim).

Wave split: wave1 = the first 10 train tasks of every (cell, level) bucket
(36 buckets x 10 = 360 tasks = 2,880 episodes); wave2 = the remaining 1,440
tasks (11,520 episodes).  The wave-1 schedule is emitted as a separate file
for the wave-gated executor invocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    FreezeContract,
    FreezeRuntimeError,
    _canonical,
    _sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

K = 8
TRAIN_COUNT = 1800
EPISODE_COUNT = TRAIN_COUNT * K  # 14400
WAVE1_PER_BUCKET = 10
WAVE1_TASKS = 36 * WAVE1_PER_BUCKET  # 360 (12 cells x 3 levels x 10)
WAVE1_EPISODES = WAVE1_TASKS * K  # 2880
WAVE2_TASKS = TRAIN_COUNT - WAVE1_TASKS  # 1440
WAVE2_EPISODES = WAVE2_TASKS * K  # 11520
# Historical r1 freeze (built against the pre-fix membership, sha 8fd82289...):
# immutable historical evidence, never rebuilt / never overwritten.
FREEZE_ID_R1 = "p5-t3b-learnability-probe-1800x8-r1"
# Canonical repin (W12): r2 is built against the current membership
# (tasks.jsonl sha 8fbc21c1... = a3f6c8e pur×Esc L1 fix; membership manifest
# self_sha 576ed447...).  The GPU receipt pin (2dc12c94...) and the authorized
# host token are unchanged (authorization / host identity did not change).
FREEZE_ID = "p5-t3b-learnability-probe-1800x8-r2"
EPISODE_PREFIX = "P5-T3B-PROBE"
PANEL_ROLE = "P5_T3B_LEARNABILITY_PROBE"
AGENT_IDENTITY = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
AGENT_LABEL = "pre-RL-SFT-checkpoint-720"
AGENT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
SAMPLING_CLAIM = "P5_T3B_INDEPENDENT_K8_ROUTING_SAMPLE"
SAMPLING_CLAIM_FULL = SAMPLING_CLAIM + "_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT"
SEED_STRATEGY = "seeds_recorded_in_freeze_never_consumed_by_backends"
RECEIPT_SHA256 = "2dc12c9412d0d209bc030c13078c14bbe8246f66a27bf5b32cc8c092436760d6"
RECEIPT_DOCUMENT_TYPE = (
    "ORCHESTRATOR_RECORDED_OWNER_P5_T3B_LEARNABILITY_PROBE_GPU_AUTHORIZATION_RECEIPT"
)
RECEIPT_STATUS = "AUTHORIZED_P5_T3B_LEARNABILITY_PROBE_ONLY"
AUTHORIZED_HOST = "autodl_digitalcnzz"

DEFAULT_MEMBERS = REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
DEFAULT_MEMBERSHIP_MANIFEST = (
    REPO_ROOT / "phase6/data/plan030_p5_t3b_partition_v1/membership_manifest.json"
)
DEFAULT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence"
    / "owner_learnability_probe_authorization_receipt.json"
)
# r2 freeze artifacts live in freeze_v2/ — the r1 freeze/ directory is
# historical evidence for the cross-freeze merge analysis and is never
# overwritten (discipline: historical evidence is not mutated).
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence" / "freeze_v2"
)

FREEZE_FILE = "p5_t3b_probe_execution_freeze.json"
SKELETON_FILE = "p5_t3b_candidate_skeleton.jsonl"
SCHEDULE_FILE = "p5_t3b_episode_schedule.jsonl"
WAVE1_SCHEDULE_FILE = "p5_t3b_wave1_schedule.jsonl"
RECEIPT_FILE = "cpu_freeze_receipt.json"
HASHES_FILE = "hashes.json"
SUMMARY_FILE = "summary.json"

EXPECTED_ACTION_VECTOR: dict[str, int] = {
    "Finish": 600,
    "Escalate": 600,
    "FinishWithRefusal": 600,
}
EXPECTED_CELL_VECTOR: dict[str, int] = {
    "account_balance_query×Escalate": 150,
    "account_balance_query×Finish": 150,
    "account_balance_query×FinishWithRefusal": 150,
    "loan_repayment_query×Escalate": 150,
    "loan_repayment_query×Finish": 150,
    "loan_repayment_query×FinishWithRefusal": 150,
    "withdrawal_for_purchase×Escalate": 150,
    "withdrawal_for_purchase×Finish": 150,
    "withdrawal_for_purchase×FinishWithRefusal": 150,
    "withdrawal_for_rent×Escalate": 150,
    "withdrawal_for_rent×Finish": 150,
    "withdrawal_for_rent×FinishWithRefusal": 150,
}
# Boundaries NOT authorized by the GPU receipt (reviewer m2): the receipt
# authorizes provider_calls / k8 / gpu_power_on for THIS probe; everything
# else stays out of scope.
NOT_AUTHORIZED = [
    "grpo",
    "training",
    "sft",
    "merge",
    "formal_eval",
    "checkpoint_promotion",
    "holdout_entry",
    "final_membership_freeze",
    "commit",
    "push",
]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(value: Any) -> bytes:
    return _canonical(value)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FreezeRuntimeError(f"{label} missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FreezeRuntimeError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise FreezeRuntimeError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(canonical_json(value))
    os.replace(tmp, path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # canonical_json (sr5 _canonical) already appends the trailing newline;
    # do NOT add another (reviewer m4: single-newline JSONL)
    payload = b"".join(canonical_json(dict(row)) for row in rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _freeze_epoch(freeze_id: str = FREEZE_ID) -> str:
    return freeze_id.split("-r", 1)[0] + "-r" + freeze_id.rsplit("-r", 1)[-1]


def load_train_tasks(members_path: Path) -> list[dict[str, Any]]:
    """Load and validate the 1,800 train membership rows (fail-closed)."""
    rows = _read_jsonl(members_path, "T3b membership manifest")
    train = [r for r in rows if r.get("split") == "train"]
    if len(train) != TRAIN_COUNT:
        raise FreezeRuntimeError(f"train rows {len(train)} != {TRAIN_COUNT}")
    if any(r.get("may_enter_gradient") is not True for r in train):
        raise FreezeRuntimeError("every train member must set may_enter_gradient=true")
    cells = Counter(str(r.get("cell")) for r in train)
    if dict(cells) != EXPECTED_CELL_VECTOR:
        raise FreezeRuntimeError(f"train cell vector drifted: {dict(cells)}")
    actions = Counter(str(r.get("expected_terminal_action")) for r in train)
    if dict(actions) != EXPECTED_ACTION_VECTOR:
        raise FreezeRuntimeError(f"train action vector drifted: {dict(actions)}")
    task_ids = [str(r.get("task_id")) for r in train]
    if len(set(task_ids)) != TRAIN_COUNT:
        raise FreezeRuntimeError("train task_id not unique")
    return train


def build_candidate_skeleton(train: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One candidate row per train task (schedule order = members file order)."""
    skeleton: list[dict[str, Any]] = []
    for row in train:
        candidate = {
            "prepared_candidate_id": str(row["task_id"]),
            "task_id": str(row["task_id"]),
            "cell": str(row["cell"]),
            "task_type": str(row["task_type"]),
            "difficulty_level": str(row["difficulty_level"]),
            "expected_terminal_action": str(row["expected_terminal_action"]),
            "family_id": str(row["family_id"]),
            "skeleton_id": str(row["skeleton_id"]),
            "split": "train",
            "panel_role": PANEL_ROLE,
            "skeleton_row_sha256": sha256_bytes(canonical_json(row["task"])),
        }
        skeleton.append(candidate)
    return skeleton


def build_episode_schedule(
    skeleton: Sequence[Mapping[str, Any]],
    freeze_id: str = FREEZE_ID,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """14,400-row schedule + the wave-1 subset (first 10 tasks per bucket).

    Order: (cell, level) buckets in members-file order, tasks within a bucket
    in file order, K rows per task.  Wave 1 = the first ``WAVE1_PER_BUCKET``
    tasks of each of the 36 buckets.
    """
    buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for cand in skeleton:
        buckets.setdefault((str(cand["cell"]), str(cand["difficulty_level"])), []).append(cand)
    # per-cell totals are 150 (EXPECTED_CELL_VECTOR); per-level splits vary by
    # the quota trigger allocation (e.g. abq×Esc 55/55/40) — every one of the
    # 36 buckets must be non-empty and each cell must total 150
    if len(buckets) != 36 or any(not v for v in buckets.values()):
        raise FreezeRuntimeError(f"bucket layout drifted: {[(k, len(v)) for k, v in buckets.items()]}")
    per_cell: Counter[str] = Counter()
    for (cell, _level), cands in buckets.items():
        per_cell[cell] += len(cands)
    if dict(per_cell) != EXPECTED_CELL_VECTOR:
        raise FreezeRuntimeError(f"per-cell totals drifted: {dict(per_cell)}")
    schedule: list[Any] = []
    wave1: list[Any] = []
    index = 0
    for (cell, level), cands in buckets.items():
        for pos, cand in enumerate(cands):
            wave = 1 if pos < WAVE1_PER_BUCKET else 2
            for rollout_index in range(K):
                row = {
                    "episode_id": f"{EPISODE_PREFIX}-E{index:05d}",
                    "task_id": str(cand["task_id"]),
                    "prepared_candidate_id": str(cand["prepared_candidate_id"]),
                    "cell": cell,
                    "difficulty_level": level,
                    "expected_terminal_action": str(cand["expected_terminal_action"]),
                    "split": "train",
                    "wave": wave,
                    "rollout_index": rollout_index,
                    "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
                    "skeleton_row_sha256": str(cand["skeleton_row_sha256"]),
                    "episode_seed": sha256_bytes(
                        f"{freeze_id}:{cand['task_id']}:{rollout_index}".encode()
                    ),
                }
                row["episode_row_sha256"] = sha256_bytes(canonical_json(row))
                schedule.append(row)
                if wave == 1:
                    wave1.append(row)
                index += 1
    if len(schedule) != EPISODE_COUNT or len(wave1) != WAVE1_EPISODES:
        raise FreezeRuntimeError(f"schedule sizes drifted: {len(schedule)}/{len(wave1)}")
    return schedule, wave1


def _manifest_canonical(value: Any) -> bytes:
    """Partition-module canonical JSON (sorted keys, no trailing newline) —
    the membership manifest self_sha256 was computed this way."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _membership_manifest_sha256(manifest_path: Path = DEFAULT_MEMBERSHIP_MANIFEST) -> str:
    """Load the partition manifest and return its (recomputed) self_sha256."""
    payload = json.loads(manifest_path.read_bytes())
    if not isinstance(payload, dict):
        raise FreezeRuntimeError("membership manifest is not an object")
    claimed = str(payload.get("self_sha256") or "")
    recomputed = sha256_bytes(_manifest_canonical({k: v for k, v in payload.items() if k != "self_sha256"}))
    if not claimed or claimed != recomputed:
        raise FreezeRuntimeError(
            f"membership manifest self_sha256 drift: {claimed} != {recomputed}"
        )
    tasks_pin = payload.get("input_pins", {}).get("tasks", {})
    if not isinstance(tasks_pin, Mapping):
        raise FreezeRuntimeError("membership manifest lacks input_pins.tasks")
    return claimed


def build_freeze(
    members_path: Path = DEFAULT_MEMBERS,
    receipt_path: Path = DEFAULT_RECEIPT,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    freeze_id: str = FREEZE_ID,
) -> dict[str, Any]:
    """Emit the full freeze + schedule + wave-1 subset + receipts (CPU-only)."""
    train = load_train_tasks(members_path)
    skeleton = build_candidate_skeleton(train)
    schedule, wave1 = build_episode_schedule(skeleton, freeze_id=freeze_id)

    members_bytes = members_path.read_bytes()
    manifest_sha = _membership_manifest_sha256()
    receipt = json.loads(receipt_path.read_bytes())
    if not isinstance(receipt, dict):
        raise FreezeRuntimeError("GPU receipt is not an object")
    if sha256_bytes(receipt_path.read_bytes()) != RECEIPT_SHA256:
        raise FreezeRuntimeError("GPU receipt SHA-256 drift (not pinned)")
    if receipt.get("document_type") != RECEIPT_DOCUMENT_TYPE:
        raise FreezeRuntimeError("GPU receipt document type drift")
    if receipt.get("status") != RECEIPT_STATUS:
        raise FreezeRuntimeError("GPU receipt status drift")
    exact = receipt.get("exact_bindings")
    if not isinstance(exact, Mapping):
        raise FreezeRuntimeError("GPU receipt lacks exact_bindings")
    if exact.get("episode_budget") != EPISODE_COUNT:
        raise FreezeRuntimeError("receipt episode_budget drift")
    train_pool = str(exact.get("train_pool") or "")
    if not train_pool.startswith(str(members_path.relative_to(REPO_ROOT))):
        raise FreezeRuntimeError(f"receipt train_pool drift: {train_pool!r}")

    skeleton_bytes = b"".join(canonical_json(dict(r)) for r in skeleton)
    schedule_bytes = b"".join(canonical_json(dict(r)) for r in schedule)
    wave1_bytes = b"".join(canonical_json(dict(r)) for r in wave1)
    freeze: dict[str, Any] = {
        "schema_version": 1,
        "freeze_id": freeze_id,
        "panel_role": PANEL_ROLE,
        "k": K,
        "candidate_count": TRAIN_COUNT,
        "episode_count": EPISODE_COUNT,
        "wave1_tasks": WAVE1_TASKS,
        "wave1_episodes": WAVE1_EPISODES,
        "wave2_tasks": WAVE2_TASKS,
        "wave2_episodes": WAVE2_EPISODES,
        "sampling_claim": SAMPLING_CLAIM_FULL,
        "seed_strategy": SEED_STRATEGY,
        "membership_binding": {
            "path": str(members_path),
            "sha256": sha256_bytes(members_bytes),
            "manifest_sha256": manifest_sha,
            "rows": len(train),
            "verified": True,
        },
        "receipt_binding": {
            "path": str(receipt_path),
            "sha256": RECEIPT_SHA256,
            "owner_decision_id": str(receipt.get("owner_decision_id")),
            "episode_budget": EPISODE_COUNT,
            "wave1_episodes": WAVE1_EPISODES,
            "host": str(exact.get("host")),
            "judge_chain": str(exact.get("judge_chain")),
        },
        "agent_identity": {
            "checkpoint_identity": AGENT_IDENTITY,
            "label": AGENT_LABEL,
            "path": AGENT_PATH,
            "lora_path": None,
        },
        "simulator": {"base": SIMULATOR_BASE, "lora": SIMULATOR_LORA},
        "reward_v3_k8_contract": {
            "authoritative_reward": {
                "binding_id": EXPECTED_BINDING_ID,
                "config_sha256": EXPECTED_CONFIG_SHA256,
            }
        },
        "skeleton": {
            "file": SKELETON_FILE,
            "sha256": sha256_bytes(skeleton_bytes),
            "rows": TRAIN_COUNT,
        },
        "episodes": {
            "schedule_file": SCHEDULE_FILE,
            "schedule_sha256": sha256_bytes(schedule_bytes),
            "k": K,
            "rows": EPISODE_COUNT,
            "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
        },
        "wave1": {
            "schedule_file": WAVE1_SCHEDULE_FILE,
            "schedule_sha256": sha256_bytes(wave1_bytes),
            "rows": WAVE1_EPISODES,
            "tasks": WAVE1_TASKS,
        },
        "not_authorized": NOT_AUTHORIZED,
    }
    freeze_sha = sha256_bytes(canonical_json(freeze))
    freeze["self_sha256"] = freeze_sha

    evidence_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(evidence_dir / FREEZE_FILE, freeze)
    _write_jsonl(evidence_dir / SKELETON_FILE, skeleton)
    _write_jsonl(evidence_dir / SCHEDULE_FILE, schedule)
    _write_jsonl(evidence_dir / WAVE1_SCHEDULE_FILE, wave1)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    # m1 (reviewer): files map stores the FILE BYTE hashes; the freeze's
    # payload self-hash (self_sha256) is listed separately
    file_hashes = {
        FREEZE_FILE: sha256_bytes((evidence_dir / FREEZE_FILE).read_bytes()),
        SKELETON_FILE: sha256_bytes((evidence_dir / SKELETON_FILE).read_bytes()),
        SCHEDULE_FILE: sha256_bytes((evidence_dir / SCHEDULE_FILE).read_bytes()),
        WAVE1_SCHEDULE_FILE: sha256_bytes((evidence_dir / WAVE1_SCHEDULE_FILE).read_bytes()),
    }
    hashes = {
        "schema_version": 1,
        "freeze_id": freeze_id,
        "membership_sha256": sha256_bytes(members_bytes),
        "membership_manifest_sha256": manifest_sha,
        "receipt_sha256": RECEIPT_SHA256,
        "freeze_self_sha256": freeze_sha,
        "skeleton_sha256": sha256_bytes(skeleton_bytes),
        "schedule_sha256": sha256_bytes(schedule_bytes),
        "wave1_schedule_sha256": sha256_bytes(wave1_bytes),
        "files": file_hashes,
    }
    _atomic_write(evidence_dir / HASHES_FILE, hashes)
    receipt_out = {
        "schema_version": 1,
        "freeze_id": freeze_id,
        "freeze_sha256": freeze_sha,
        "receipt_sha256": RECEIPT_SHA256,
        "membership_sha256": sha256_bytes(members_bytes),
        "rows": {"train": TRAIN_COUNT, "episodes": EPISODE_COUNT, "wave1_episodes": WAVE1_EPISODES},
        "zero_provider": True,
        "zero_cuda": True,
        "not_authorized": NOT_AUTHORIZED,
    }
    _atomic_write(evidence_dir / RECEIPT_FILE, receipt_out)
    summary = {
        "schema_version": 1,
        "status": "FROZEN_READY_FOR_HOST_PREFLIGHT",
        "freeze_id": freeze_id,
        "freeze_sha256": freeze_sha,
        "evidence_dir": str(evidence_dir),
        "membership_sha256": sha256_bytes(members_bytes),
        "membership_manifest_sha256": manifest_sha,
        "counts": {
            "train": TRAIN_COUNT,
            "episodes": EPISODE_COUNT,
            "wave1_tasks": WAVE1_TASKS,
            "wave1_episodes": WAVE1_EPISODES,
            "wave2_tasks": WAVE2_TASKS,
            "wave2_episodes": WAVE2_EPISODES,
        },
        "cells": dict(Counter(str(r["cell"]) for r in skeleton)),
        "action_vector": dict(Counter(str(r["expected_terminal_action"]) for r in skeleton)),
    }
    _atomic_write(evidence_dir / SUMMARY_FILE, summary)
    return summary


def verify_freeze_self_hash(freeze: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in freeze.items() if k != "self_sha256"}
    expected = sha256_bytes(canonical_json(payload))
    actual = str(freeze.get("self_sha256") or "")
    if actual != expected:
        raise FreezeRuntimeError(f"freeze self-hash drift: {actual} != {expected}")
    return actual


def load_t3b_freeze_contract(
    freeze_path: Path,
    skeleton_path: Path,
    schedule_path: Path,
    wave1_path: Path | None = None,
) -> FreezeContract:
    """Validate the T3b freeze into a runtime FreezeContract (executor input)."""
    freeze_bytes = freeze_path.read_bytes()
    freeze = json.loads(freeze_bytes)
    if not isinstance(freeze, dict) or _canonical(freeze) != freeze_bytes:
        raise FreezeRuntimeError("T3b freeze JSON is not canonical")
    skeleton = _read_jsonl(skeleton_path, "T3b skeleton")
    schedule = _read_jsonl(schedule_path, "T3b schedule")
    freeze_sha256 = verify_freeze_self_hash(freeze)
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    skeleton_spec, episode_spec = freeze.get("skeleton"), freeze.get("episodes")
    if (
        not isinstance(reward, Mapping)
        or not isinstance(skeleton_spec, Mapping)
        or not isinstance(episode_spec, Mapping)
    ):
        raise FreezeRuntimeError("T3b freeze lacks reward/skeleton/episodes")
    if reward.get("binding_id") != EXPECTED_BINDING_ID or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256:
        raise FreezeRuntimeError("T3b freeze Reward-v3 identity drifted")
    skeleton_hash, schedule_hash = _sha(skeleton_path.read_bytes()), _sha(schedule_path.read_bytes())
    if skeleton_spec.get("sha256") != skeleton_hash or episode_spec.get("schedule_sha256") != schedule_hash:
        raise FreezeRuntimeError("T3b freeze skeleton/schedule hash mismatch")
    if len(skeleton) != TRAIN_COUNT or len(schedule) != EPISODE_COUNT or episode_spec.get("k") != K:
        raise FreezeRuntimeError(f"T3b freeze must be exactly {TRAIN_COUNT} candidates x K={K}")
    candidate_ids = {row.get("prepared_candidate_id") for row in skeleton}
    if len(candidate_ids) != TRAIN_COUNT or any(
        not isinstance(item, str) or not item for item in candidate_ids
    ):
        raise FreezeRuntimeError("T3b skeleton candidate identity is malformed")
    vector = Counter(row.get("expected_terminal_action") for row in skeleton)
    if dict(vector) != EXPECTED_ACTION_VECTOR:
        raise FreezeRuntimeError(f"T3b skeleton action vector drifted: {dict(vector)}")
    roles = Counter(row.get("panel_role") for row in skeleton)
    if dict(roles) != {PANEL_ROLE: TRAIN_COUNT}:
        raise FreezeRuntimeError("T3b panel_role counts drifted")
    expected_keys = {(row["prepared_candidate_id"], index) for row in skeleton for index in range(K)}
    actual_keys: set[tuple[Any, Any]] = set()
    for row in schedule:
        key = (row.get("prepared_candidate_id"), row.get("rollout_index"))
        if (
            key in actual_keys
            or key not in expected_keys
            or row.get("status") != "K8_EPISODE_PENDING_NOT_EXECUTED"
        ):
            raise FreezeRuntimeError("T3b schedule has duplicate, extra, or malformed episode")
        if row.get("skeleton_row_sha256") not in {item.get("skeleton_row_sha256") for item in skeleton}:
            raise FreezeRuntimeError("T3b schedule skeleton binding drifted")
        actual_keys.add(key)
    if actual_keys != expected_keys or len({row.get("episode_id") for row in schedule}) != EPISODE_COUNT:
        raise FreezeRuntimeError("T3b schedule is not an exact 1800 x 8 bijection")
    if freeze.get("agent_identity", {}).get("checkpoint_identity") != AGENT_IDENTITY:
        raise FreezeRuntimeError("T3b agent identity drifted in freeze")
    if wave1_path is not None:
        wave1 = _read_jsonl(wave1_path, "T3b wave-1 schedule")
        if len(wave1) != WAVE1_EPISODES:
            raise FreezeRuntimeError(f"T3b wave-1 schedule rows {len(wave1)} != {WAVE1_EPISODES}")
        wave1_ids = {str(row.get("episode_id")) for row in wave1}
        schedule_ids = {str(row.get("episode_id")) for row in schedule}
        if not wave1_ids <= schedule_ids:
            raise FreezeRuntimeError("T3b wave-1 episodes not a subset of the schedule")
        if any(str(row.get("wave")) != "1" for row in wave1):
            raise FreezeRuntimeError("T3b wave-1 schedule contains non-wave-1 rows")
        wave1_tasks = {str(row.get("task_id")) for row in wave1}
        if len(wave1_tasks) != WAVE1_TASKS:
            raise FreezeRuntimeError(f"T3b wave-1 task count {len(wave1_tasks)} != {WAVE1_TASKS}")
    return FreezeContract(
        freeze_sha256=freeze_sha256,
        binding_id=EXPECTED_BINDING_ID,
        config_sha256=EXPECTED_CONFIG_SHA256,
        skeleton_sha256=skeleton_hash,
        schedule_sha256=schedule_hash,
        skeleton=tuple(skeleton),
        schedule=tuple(schedule),
    )


def deterministic_two_worker_partition(
    contract: FreezeContract,
    episode_ids: set[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Exact half split by frozen schedule order (candidates stay whole).

    The T2 probe's 576+576 shards are the 1,152-episode case of this same
    function; the T3b full schedule partitions 7,200+7,200, and a wave subset
    (e.g. wave1 = 2,880) partitions 1,440+1,440.
    """
    schedule = (
        [row for row in contract.schedule if str(row["episode_id"]) in episode_ids]
        if episode_ids is not None
        else list(contract.schedule)
    )
    if not schedule:
        raise FreezeRuntimeError("empty episode subset for partition")
    ordered_candidates: list[str] = []
    seen: set[str] = set()
    for row in schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)
    mid = len(ordered_candidates) // 2
    shard_candidates = {
        "0": set(ordered_candidates[:mid]),
        "1": set(ordered_candidates[mid:]),
    }
    partitions: dict[str, list[str]] = {"0": [], "1": []}
    for row in schedule:
        candidate = str(row["prepared_candidate_id"])
        partitions["0" if candidate in shard_candidates["0"] else "1"].append(
            str(row["episode_id"])
        )
    n0, n1 = len(partitions["0"]), len(partitions["1"])
    if n0 != n1 or n0 != len(schedule) // 2:
        # Dual-shard keeps candidates whole (all K replicates on one GPU).
        # Subsets with an odd candidate count (e.g. one task × K=8) cannot
        # form exact halves — expand to an even task count or use single-shard.
        raise FreezeRuntimeError(
            f"T3b deterministic partition is not exact halves ({n0}+{n1}); "
            f"candidates={len(ordered_candidates)} episodes={len(schedule)} "
            f"(dual-shard requires even candidate count so each shard gets "
            f"whole K-groups)"
        )
    if set(partitions["0"]) & set(partitions["1"]):
        raise FreezeRuntimeError("T3b deterministic partition overlaps")
    if set(partitions["0"]) | set(partitions["1"]) != {str(row["episode_id"]) for row in schedule}:
        raise FreezeRuntimeError("T3b deterministic partition is not a bijection")
    return {"0": tuple(partitions["0"]), "1": tuple(partitions["1"])}


def verify_freeze(
    members_path: Path = DEFAULT_MEMBERS,
    receipt_path: Path = DEFAULT_RECEIPT,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    freeze_id: str = FREEZE_ID,
) -> dict[str, Any]:
    """Recompute every artifact byte-for-byte from committed inputs."""
    train = load_train_tasks(members_path)
    skeleton = build_candidate_skeleton(train)
    schedule, wave1 = build_episode_schedule(skeleton, freeze_id=freeze_id)
    freeze = json.loads((evidence_dir / FREEZE_FILE).read_bytes())
    if freeze.get("freeze_id") != freeze_id:
        raise FreezeRuntimeError("freeze_id drift in verify")
    verify_freeze_self_hash(freeze)
    members_sha = sha256_bytes(members_path.read_bytes())
    if freeze.get("membership_binding", {}).get("sha256") != members_sha:
        raise FreezeRuntimeError("membership binding sha drift in verify")
    manifest_sha = _membership_manifest_sha256()
    if freeze.get("membership_binding", {}).get("manifest_sha256") != manifest_sha:
        raise FreezeRuntimeError("membership manifest binding sha drift in verify")
    skeleton_bytes = b"".join(canonical_json(dict(r)) for r in skeleton)
    schedule_bytes = b"".join(canonical_json(dict(r)) for r in schedule)
    wave1_bytes = b"".join(canonical_json(dict(r)) for r in wave1)
    if (evidence_dir / SKELETON_FILE).read_bytes() != skeleton_bytes:
        raise FreezeRuntimeError("skeleton file drifted in verify")
    if (evidence_dir / SCHEDULE_FILE).read_bytes() != schedule_bytes:
        raise FreezeRuntimeError("schedule file drifted in verify")
    if (evidence_dir / WAVE1_SCHEDULE_FILE).read_bytes() != wave1_bytes:
        raise FreezeRuntimeError("wave-1 schedule file drifted in verify")
    contract = load_t3b_freeze_contract(
        evidence_dir / FREEZE_FILE,
        evidence_dir / SKELETON_FILE,
        evidence_dir / SCHEDULE_FILE,
        wave1_path=evidence_dir / WAVE1_SCHEDULE_FILE,
    )
    if contract.freeze_sha256 != freeze.get("self_sha256"):
        raise FreezeRuntimeError("contract freeze sha mismatch")
    full = deterministic_two_worker_partition(contract)
    if len(full["0"]) != EPISODE_COUNT // 2 or len(full["1"]) != EPISODE_COUNT // 2:
        raise FreezeRuntimeError("full partition is not 7200+7200")
    wave1_ids = {str(row["episode_id"]) for row in wave1}
    wave1_part = deterministic_two_worker_partition(contract, episode_ids=wave1_ids)
    if len(wave1_part["0"]) != WAVE1_EPISODES // 2 or len(wave1_part["1"]) != WAVE1_EPISODES // 2:
        raise FreezeRuntimeError("wave-1 partition is not 1440+1440")
    return {
        "status": "VERIFY_PASS",
        "freeze_id": freeze_id,
        "freeze_sha256": contract.freeze_sha256,
        "skeleton_sha256": contract.skeleton_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "wave1_schedule_sha256": sha256_bytes(wave1_bytes),
        "membership_sha256": members_sha,
        "membership_manifest_sha256": manifest_sha,
        "counts": {
            "train": TRAIN_COUNT,
            "episodes": EPISODE_COUNT,
            "wave1_tasks": WAVE1_TASKS,
            "wave1_episodes": WAVE1_EPISODES,
            "partition_full": (len(full["0"]), len(full["1"])),
            "partition_wave1": (len(wave1_part["0"]), len(wave1_part["1"])),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--members", type=Path, default=DEFAULT_MEMBERS)
        p.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
        p.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = build_freeze(args.members, args.receipt, args.evidence_dir)
        else:
            result = verify_freeze(args.members, args.receipt, args.evidence_dir)
    except FreezeRuntimeError as exc:
        print(f"P5_T3B_PROBE_FREEZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
