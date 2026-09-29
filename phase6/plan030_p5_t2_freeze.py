"""P5-T2 difficulty-calibration probe execution freeze (144 × 8, single arm).

CPU-only freeze builder for the T2 difficulty-calibration probe: it consumes
the real P5-T3a pilot manifest (144 tasks, 12 cells x 12) and the frozen
probe-request packet, and emits the execution freeze + candidate skeleton +
1,152-row episode schedule that the T2 executor (``plan030_p5_t2_executor``)
and the result analyzer (``plan030_p5_t2_analyze``) consume.

Scope declaration (must hold): this module never loads a model, never touches
a GPU, never calls a provider, and never runs K8 / training / eval.  Freeze
construction is a pure function of committed/synthetic inputs; ``verify``
recomputes every artifact byte-for-byte (orchestrator workflow Rule 7).

Bindings (authoritative, read-only):

- probe packet: ``phase6/artifacts/plan030_p5_t2_probe_spec_evidence/
  probe_request_packet.json`` (self-sha ``1f440804...``, 144 rows, K=8,
  1,152 episodes, checkpoint ``pre-rl-sft:qwen3-4b:checkpoint-720:
  merged_4b_ckpt720``).
- GPU receipt: ``phase6/artifacts/plan030_p5_t2_probe_evidence/
  owner_probe_gpu_authorization_receipt.json`` (binds the same packet sha,
  1,152 episodes, judge config ``5482babb...``).
- reward-v3 binding id ``sr5-final-prepared-pool-k8-v3-r1`` with config sha
  ``5482babb...`` (the same frozen binding the sr5/sr6 K8 classification
  evidence consumed; reuse, never re-pin).

Manifest binding convention: the freeze fails closed on the packet's
``task_manifest.manifest_sha256`` (canonical content identity of the 144
rows).  The packet additionally pins ``task_manifest.source_sha256`` (raw
bytes of the out-of-repo origin file ``p5_real_pilot_manifest.jsonl``); the
repo-committed ``tasks.jsonl`` reproduces ``manifest_sha256`` byte-identically
but not ``source_sha256`` (byte-layout differs).  That divergence is recorded
explicitly in the freeze payload (``manifest_binding.source_sha256_verified``
= false, ``orchestrator_decision_required`` = true) instead of being silently
dropped - see the handoff report for the full upstream-fact objection.

Seed policy: each schedule row records ``episode_seed`` (a frozen constant
derived from FREEZE_ID + task_id + rollout_index).  The executor/backends
never consume it (the pair evidence records the runtime-derived binding seed
per the sr5/sr6 K8 convention; no seed-paired / replay-equivalent claim).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t2_probe_spec import (
    DIFFICULTY_LEVELS,
    all_cells,
    canonical,
    cell_key,
    file_sha256,
    sha256_bytes,
)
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
CANDIDATE_COUNT = 144
EPISODE_COUNT = CANDIDATE_COUNT * K  # 1152
WORKER_EPISODES = EPISODE_COUNT // 2  # 576
FREEZE_ID = "p5-t2-difficulty-probe-144x8-r1"
EPISODE_PREFIX = "P5-T2"
PANEL_ROLE = "P5_T2_DIFFICULTY_PROBE"
AGENT_IDENTITY = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
AGENT_LABEL = "pre-RL-SFT-checkpoint-720"
AGENT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
SAMPLING_CLAIM = "P5_T2_INDEPENDENT_K8_ROUTING_SAMPLE"
SAMPLING_CLAIM_FULL = SAMPLING_CLAIM + "_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT"
SEED_STRATEGY = "seeds_recorded_in_pair_never_consumed_by_backends"
PACKET_SELF_SHA256 = "1f4408045c142e873473b04e79dbf405777e1fd41d2b188ad3b9560cc8125889"
PACKET_DOCUMENT_TYPE = "PLAN030_P5_T2_PROBE_REQUEST_PACKET"

DEFAULT_MANIFEST = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"
DEFAULT_PACKET = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t2_probe_spec_evidence/probe_request_packet.json"
)
DEFAULT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t2_probe_evidence/owner_probe_gpu_authorization_receipt.json"
)
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t2_probe_freeze_evidence"

FREEZE_FILE = "p5_t2_execution_freeze.json"
SKELETON_FILE = "p5_t2_candidate_skeleton.jsonl"
SCHEDULE_FILE = "p5_t2_episode_schedule.jsonl"
RECEIPT_FILE = "cpu_freeze_receipt.json"
HASHES_FILE = "hashes.json"
SUMMARY_FILE = "summary.json"

EXPECTED_ACTION_VECTOR: dict[str, int] = {
    "Finish": 48,
    "Escalate": 48,
    "FinishWithRefusal": 48,
}
EXPECTED_DIFFICULTY_COUNTS: dict[str, int] = {"L1": 48, "L2": 48, "L3": 48}
NOT_AUTHORIZED = [
    "grpo",
    "training",
    "sft",
    "merge",
    "formal_eval",
    "checkpoint_promotion",
    "commit",
    "push",
    "provider_calls",
    "model_load",
    "k8_execution",
    "cuda",
]


class T2FreezeError(RuntimeError):
    """Unsafe T2 freeze construction or validation failure."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise T2FreezeError(message)


def _read_json(path: Path, label: str = "JSON") -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T2FreezeError(f"{label} is not valid JSON: {path}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    assert isinstance(value, dict)
    return value


def _read_jsonl(path: Path, label: str = "JSONL") -> list[dict[str, Any]]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T2FreezeError(f"invalid {label} row {number}: {path}") from exc
        if not isinstance(value, dict):
            raise T2FreezeError(f"non-object {label} row {number}: {path}")
        if _canonical(value) != line:
            raise T2FreezeError(f"noncanonical {label} row {number}: {path}")
        rows.append(value)
    return rows


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _write_summary_json(path: Path, value: Mapping[str, Any]) -> str:
    """Validity-gate convention (canonical JSON without trailing newline)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value)).rstrip(b"\n")
    path.write_bytes(payload)
    return _sha(payload)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def episode_seed(task_id: str, rollout_index: int) -> int:
    """Frozen constant seed; recorded in the schedule, never consumed by backends.

    Deliberately derived only from frozen constants (FREEZE_ID + task_id +
    rollout_index) so that it does not depend on the freeze's own hash (which
    would make the freeze self-hash circular).
    """
    return int.from_bytes(
        hashlib.sha256(f"{FREEZE_ID}:{task_id}:{rollout_index}".encode()).digest()[:8], "big"
    )


@dataclass(frozen=True, slots=True)
class T2ManifestRow:
    """One pilot task row as the freeze sees it (structural fields only)."""

    task_id: str
    task_type: str
    terminal: str
    cell: str
    difficulty_level: str
    family_id: str
    line_no: int
    row_sha256: str
    payload_sha256: str

    def as_manifest_entry(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "terminal": self.terminal,
            "cell": self.cell,
            "difficulty_level": self.difficulty_level,
            "family_id": self.family_id,
        }


def load_t2_manifest(path: Path) -> tuple[list[T2ManifestRow], dict[str, Any]]:
    """Load and structurally validate the pilot manifest (fail-closed).

    Row format contract (the P5-T3a live pilot ``tasks.jsonl``): one JSON
    object per line with ``difficulty_level`` / ``cell`` / ``expected_terminal_
    action`` / ``family_id`` at top level and a full CanonicalTask payload
    under ``task``.  The manifest-entry extraction mirrors
    ``plan030_p5_t2_probe_spec.load_pilot_manifest`` exactly so that
    ``manifest_sha256`` reproduces the packet's pinned value.
    """

    _require(path.is_file() and not path.is_symlink(), f"pilot manifest missing: {path}")
    raw = path.read_bytes()
    source_sha256 = sha256_bytes(raw)
    rows: list[T2ManifestRow] = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise T2FreezeError(f"blank pilot manifest row: line {line_no}")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T2FreezeError(f"invalid pilot manifest row: line {line_no}") from exc
        _require(isinstance(payload, dict), f"pilot manifest row must be an object: {line_no}")
        assert isinstance(payload, dict)
        task = payload.get("task")
        _require(
            isinstance(task, Mapping) and {"task_id", "task_type", "metadata"} <= set(task),
            f"pilot manifest row {line_no}: 'task' must be a canonical task payload",
        )
        assert isinstance(task, Mapping)
        metadata = task.get("metadata")
        _require(
            isinstance(metadata, Mapping)
            and isinstance(metadata.get("expected_terminal_action"), str)
            and isinstance(metadata.get("family_id"), str),
            f"pilot manifest row {line_no}: task.metadata malformed",
        )
        assert isinstance(metadata, Mapping)
        task_id = str(task["task_id"])
        task_type = str(task["task_type"])
        terminal = str(metadata["expected_terminal_action"])
        difficulty = payload.get("difficulty_level")
        _require(difficulty in DIFFICULTY_LEVELS, f"row {line_no}: difficulty_level must be L1/L2/L3")
        family_id = str(metadata["family_id"])
        _require(bool(family_id), f"row {line_no}: metadata.family_id must be non-empty")
        _require(bool(task_id), f"row {line_no}: task_id must be non-empty")
        _require(task_type != "None", f"row {line_no}: task_type missing")
        # Top-level row fields must agree with the canonical task metadata.
        _require(
            payload.get("expected_terminal_action") in (None, terminal),
            f"row {line_no}: row/terminal drift",
        )
        _require(
            payload.get("family_id") in (None, family_id),
            f"row {line_no}: row/family drift",
        )
        rows.append(
            T2ManifestRow(
                task_id=task_id,
                task_type=task_type,
                terminal=terminal,
                cell=cell_key(task_type, terminal),
                difficulty_level=str(difficulty),
                family_id=family_id,
                line_no=line_no,
                row_sha256=sha256_bytes(line),
                payload_sha256=sha256_bytes(canonical(dict(task))),
            )
        )
    ids = [row.task_id for row in rows]
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    _require(not duplicates, f"duplicate task_ids in pilot manifest: {duplicates}")
    entry_bytes = canonical([row.as_manifest_entry() for row in rows])
    return rows, {
        "source_sha256": source_sha256,
        "manifest_sha256": sha256_bytes(entry_bytes),
        "row_count": len(rows),
        "task_ids": [row.task_id for row in rows],
    }


def _load_packet(packet_path: Path) -> dict[str, Any]:
    packet = _read_json(packet_path, "probe packet")
    _require(
        packet.get("document_type") == PACKET_DOCUMENT_TYPE,
        "probe packet document_type drift",
    )
    self_sha = packet.get("packet_self_sha256")
    _require(_is_sha256(self_sha), "probe packet self-sha is not a sha256 hex digest")
    assert isinstance(self_sha, str)
    if packet.get("k") != K:
        raise T2FreezeError(f"packet k must be {K}")
    if packet.get("episodes") != EPISODE_COUNT:
        raise T2FreezeError(f"packet episodes must be {EPISODE_COUNT}")
    manifest = packet.get("task_manifest")
    _require(
        isinstance(manifest, Mapping)
        and isinstance(manifest.get("manifest_sha256"), str)
        and isinstance(manifest.get("source_sha256"), str),
        "packet task_manifest malformed",
    )
    arm = packet.get("arm")
    _require(
        isinstance(arm, Mapping) and arm.get("checkpoint_identity") == AGENT_IDENTITY,
        "packet arm checkpoint identity must be the ckpt720 identity",
    )
    judge = packet.get("judge_config")
    _require(
        isinstance(judge, Mapping) and judge.get("judge_config_sha256") == EXPECTED_CONFIG_SHA256,
        "packet judge_config_sha256 must equal the frozen v3 binding",
    )
    return packet


def _check_coverage(rows: Sequence[T2ManifestRow]) -> dict[str, Any]:
    counts = dict(Counter(row.cell for row in rows))
    missing = [cell for cell in all_cells() if counts.get(cell, 0) < 1]
    _require(not missing, f"12-cell coverage FAIL-CLOSED, missing cells: {missing}")
    return {"cell_counts": counts, "all_12_covered": True}


def _skeleton_row(
    row: T2ManifestRow,
    *,
    manifest_sha256: str,
    packet_self_sha256: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "p5_t2_difficulty_probe_candidate",
        "prepared_candidate_id": row.task_id,
        "task_id": row.task_id,
        "task_type": row.task_type,
        "expected_terminal_action": row.terminal,
        "cell": row.cell,
        "difficulty_level": row.difficulty_level,
        "family_id": row.family_id,
        "panel_role": PANEL_ROLE,
        "manifest_row_sha256": row.row_sha256,
        "task_payload_sha256": row.payload_sha256,
        "manifest_sha256": manifest_sha256,
        "packet_self_sha256": packet_self_sha256,
        "k": K,
        "sampling_claim": SAMPLING_CLAIM_FULL,
        "authorization_boundary": "P5_T2_DIFFICULTY_PROBE_ONLY_NOT_ADMISSION_NOT_TRAINING_NOT_C30",
        "weight": "FORBIDDEN_NO_WEIGHTING",
        "multiplicity": 1,
    }
    record["skeleton_row_sha256"] = _sha(_canonical(record))
    return record


def build_t2_skeleton(
    rows: Sequence[T2ManifestRow],
    *,
    manifest_sha256: str,
    packet_self_sha256: str,
) -> list[dict[str, Any]]:
    skeleton = [
        _skeleton_row(row, manifest_sha256=manifest_sha256, packet_self_sha256=packet_self_sha256)
        for row in sorted(rows, key=lambda item: item.task_id)
    ]
    if len(skeleton) != CANDIDATE_COUNT:
        raise T2FreezeError(f"skeleton is not exact {CANDIDATE_COUNT}")
    if len({row["prepared_candidate_id"] for row in skeleton}) != CANDIDATE_COUNT:
        raise T2FreezeError("skeleton candidate identity is not unique")
    return skeleton


def build_t2_schedule(skeleton: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """1,152 episode rows; episode_id = P5-T2:<task_id>:<rollout_index>."""
    schedule: list[dict[str, Any]] = []
    for row in sorted(skeleton, key=lambda item: str(item["task_id"])):
        task_id = str(row["task_id"])
        for index in range(K):
            episode: dict[str, Any] = {
                "schema_version": 1,
                "episode_id": f"{EPISODE_PREFIX}:{task_id}:{index}",
                "prepared_candidate_id": task_id,
                "task_id": task_id,
                "rollout_index": index,
                "expected_terminal_action": row["expected_terminal_action"],
                "panel_role": str(row["panel_role"]),
                "skeleton_row_sha256": row["skeleton_row_sha256"],
                "episode_seed": episode_seed(task_id, index),
                "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
                "sampling_claim": SAMPLING_CLAIM_FULL,
            }
            episode["episode_row_sha256"] = _sha(_canonical(episode))
            schedule.append(episode)
    if len(schedule) != EPISODE_COUNT:
        raise T2FreezeError(f"schedule is not exact {EPISODE_COUNT} (got {len(schedule)})")
    if len({row["episode_id"] for row in schedule}) != EPISODE_COUNT:
        raise T2FreezeError("episode_id collision in schedule")
    return schedule


def _source_label(path: Path) -> str:
    """Repo-relative posix label; outside-repo inputs degrade to basename only.

    Absolute paths are live values and must never enter a hashed payload
    (Rule 7); a plain basename carries provenance without leaking the path.
    """

    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def build_t2_freeze(
    *,
    manifest_path: Path,
    packet_path: Path,
    out_dir: Path,
    k: int = K,
) -> dict[str, Any]:
    """Build the T2 execution freeze payload (pure function; raises on drift).

    Returns a dict with keys: skeleton / schedule / freeze / meta / skeleton_
    sha256 / schedule_sha256 / freeze_sha256.
    """
    _require(k == K, f"k must be {K} for the T2 probe freeze")
    packet = _load_packet(packet_path)
    rows, meta = load_t2_manifest(manifest_path)
    _require(
        meta["row_count"] == packet["task_manifest"]["row_count"],
        "manifest row_count drifts from packet",
    )
    if meta["manifest_sha256"] != packet["task_manifest"]["manifest_sha256"]:
        raise T2FreezeError(
            "manifest_sha256 drifts from packet (content identity): "
            f"{meta['manifest_sha256']} != {packet['task_manifest']['manifest_sha256']}"
        )
    coverage = _check_coverage(rows)
    difficulty_counts = dict(Counter(row.difficulty_level for row in rows))
    _require(
        difficulty_counts == EXPECTED_DIFFICULTY_COUNTS,
        f"difficulty mix drifted: {difficulty_counts}",
    )
    action_vector = dict(Counter(row.terminal for row in rows))
    _require(
        action_vector == EXPECTED_ACTION_VECTOR,
        f"action vector drifted: {action_vector}",
    )
    source_verified = meta["source_sha256"] == packet["task_manifest"]["source_sha256"]
    source_note = (
        "the packet/receipt pin task_manifest.source_sha256 (raw bytes of the "
        "out-of-repo origin file p5_real_pilot_manifest.jsonl); the repo-committed "
        "tasks.jsonl reproduces manifest_sha256 byte-identically but its raw bytes "
        "hash differently. Content identity is bound and verified; the source-sha "
        "divergence is recorded for orchestrator decision (never silently dropped)."
    )
    skeleton = build_t2_skeleton(
        rows, manifest_sha256=meta["manifest_sha256"], packet_self_sha256=packet["packet_self_sha256"]
    )
    schedule = build_t2_schedule(skeleton)
    skeleton_sha = _sha(b"".join(_canonical(row) for row in skeleton))
    schedule_sha = _sha(b"".join(_canonical(row) for row in schedule))

    packet_file_sha = file_sha256(packet_path)
    manifest_label = _source_label(manifest_path)
    packet_label = _source_label(packet_path)
    not_claimed = [
        *(
            "seed_paired_with_sft_k8",
            "replay_equivalent_generation",
            "automatic_admission",
            "automatic_training",
            "C30",
        ),
        *NOT_AUTHORIZED,
    ]
    freeze: dict[str, Any] = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "status": "PREPARED",
        "authorization_boundary": {
            "cpu_only_preflight": True,
            "cuda": False,
            "k8_execution": False,
            "model_load": False,
            "provider_calls": False,
            "training": False,
            "sft": False,
            "grpo": False,
            "formal_eval": False,
            "task_generation": False,
            "admission": False,
            "seed_paired_claim": False,
            "replay_equivalent_claim": False,
        },
        "agent_identity": {
            "label": AGENT_LABEL,
            "checkpoint_identity": AGENT_IDENTITY,
            "agent_path": AGENT_PATH,
            "agent_lora_path": None,
            "remote_path_pinned": True,
            "note": (
                "single-arm probe: pre-RL SFT checkpoint-720 (the historical arm-A "
                "identity of the sr5/sr6 K8 classification reports); never C15"
            ),
        },
        "panel": {
            "role": PANEL_ROLE,
            "count": CANDIDATE_COUNT,
            "cells": coverage["cell_counts"],
            "all_12_covered": coverage["all_12_covered"],
            "difficulty_counts": difficulty_counts,
            "actions": action_vector,
            "k": K,
            "episodes": EPISODE_COUNT,
            "unique_tasks": True,
        },
        "reward_v3_k8_contract": {
            "authoritative_reward": {
                "binding_id": EXPECTED_BINDING_ID,
                "config_sha256": EXPECTED_CONFIG_SHA256,
                "canonical_config_sha256": EXPECTED_CONFIG_SHA256,
                "reward_formula_version": "phase6_reward_v3_terminal_gated_outcome",
            },
            "judge_config": {
                "adjudicator_on": True,
                "judge_config_sha256": EXPECTED_CONFIG_SHA256,
                "strict_success": (
                    "state_and_terminal_and_complete_and_disclosure_no_hard_or_format_failure"
                ),
                "terminal_matching": "exact_case_sensitive",
                "note": "judge pins mirrored from the probe packet (parity, fail-closed)",
            },
            "outcome_formula": "R_complete = R_state x R_terminal",
            "legacy_success_count": "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED",
            "classification_after_exact_complete_k8_only": {
                "0_to_1": "HOLD",
                "2_to_6": "LEARNABLE_BAND",
                "7_to_8": "SATURATED",
                "incomplete": "UNKNOWN",
            },
            "not_authorized": [
                "admission",
                "training",
                "C30",
                "final_holdout",
                "final_eval",
                "automatic_admission",
            ],
        },
        "skeleton": {
            "count": CANDIDATE_COUNT,
            "file": SKELETON_FILE,
            "sha256": skeleton_sha,
            "action_vector": action_vector,
        },
        "episodes": {
            "count": EPISODE_COUNT,
            "k": K,
            "file": SCHEDULE_FILE,
            "schedule_sha256": schedule_sha,
            "max_turns_per_episode": 15,
            "partition": {"worker_episodes": WORKER_EPISODES, "workers": 2},
        },
        "sampling": {
            "claim": SAMPLING_CLAIM,
            "seed_strategy": SEED_STRATEGY,
            "episode_seed_derivation": (
                "episode_seed = sha256(FREEZE_ID:task_id:rollout_index)[:8] as int; "
                "recorded in the schedule row, never consumed by executor/backends"
            ),
            "not_claimed": not_claimed,
            "reason": (
                "Prior SFT K8 runtime recorded episode seeds but executor discarded "
                "them before backend generation; T2 records episode_seed as a frozen "
                "constant and the executor explicitly deletes it (del seed). No "
                "seed-paired, no replay-equivalent claim (same family as "
                "C15_INDEPENDENT_K8_ROUTING_SAMPLE)."
            ),
        },
        "manifest_binding": {
            "manifest_sha256": meta["manifest_sha256"],
            "source_sha256": meta["source_sha256"],
            "packet_manifest_sha256": packet["task_manifest"]["manifest_sha256"],
            "packet_source_sha256": packet["task_manifest"]["source_sha256"],
            "source_sha256_verified": source_verified,
            "orchestrator_decision_required": not source_verified,
            "note": source_note,
        },
        "runtime_requirements": {
            "execution_mode": (
                "LOCAL_GPU_VLLM_AGENT_WITH_CKPT720_MERGED_BASE_AND_FROZEN_SIMULATOR"
            ),
            "external_provider_call_budget": 0,
            "provider_fallback": False,
            "agent_base": AGENT_PATH,
            "agent_lora_path": None,
            "simulator_base": SIMULATOR_BASE,
            "simulator_lora": SIMULATOR_LORA,
            "hard_wallclock_cap_seconds": "OWNER_MONITORED_NO_TOTAL_CAP",
            "reuse": [
                "phase6/sr5_final_reward_v3_k8_runtime.py",
                "phase6/sr6_c15_rek8_executor.py patterns",
                "phase6/free_rollout_eval.py task corpus helpers",
            ],
            "do_not_reuse": ["legacy 120-task combined analyzer"],
        },
        "input_hashes": {
            manifest_label: {
                "source_sha256": meta["source_sha256"],
                "manifest_sha256": meta["manifest_sha256"],
            },
            packet_label: {
                "packet_self_sha256": packet["packet_self_sha256"],
                "file_sha256": packet_file_sha,
            },
        },
    }
    freeze_sha = _sha(_canonical(dict(freeze)).rstrip(b"\n"))
    freeze["freeze_sha256"] = freeze_sha
    return {
        "skeleton": skeleton,
        "schedule": schedule,
        "freeze": freeze,
        "meta": meta,
        "skeleton_sha256": skeleton_sha,
        "schedule_sha256": schedule_sha,
        "freeze_sha256": freeze_sha,
    }


def _freeze_without_self_hash(freeze: Mapping[str, Any]) -> dict[str, Any]:
    without = dict(freeze)
    without.pop("freeze_sha256", None)
    return without


def verify_freeze_self_hash(freeze: Mapping[str, Any]) -> str:
    claimed = freeze.get("freeze_sha256")
    _require(_is_sha256(claimed), "freeze_sha256 missing or malformed")
    assert isinstance(claimed, str)
    computed = _sha(_canonical(_freeze_without_self_hash(freeze)).rstrip(b"\n"))
    if computed != claimed:
        raise T2FreezeError(f"freeze self-hash drift: {computed} != {claimed}")
    return computed


def write_t2_freeze(
    *,
    manifest_path: Path,
    packet_path: Path,
    out_dir: Path,
    k: int = K,
) -> dict[str, str]:
    """Deterministically write freeze artifacts into out_dir (staging + atomic).

    Refuses to overwrite an existing destination (same policy as the c15rek8
    freeze writer).
    """
    payload = build_t2_freeze(
        manifest_path=manifest_path, packet_path=packet_path, out_dir=out_dir, k=k
    )
    freeze = dict(payload["freeze"])
    freeze["skeleton"] = dict(freeze["skeleton"])
    freeze["episodes"] = dict(freeze["episodes"])
    freeze["skeleton"]["sha256"] = payload["skeleton_sha256"]
    freeze["episodes"]["schedule_sha256"] = payload["schedule_sha256"]
    freeze.pop("freeze_sha256", None)
    freeze_sha = _sha(_canonical(freeze).rstrip(b"\n"))
    if freeze_sha != payload["freeze_sha256"]:
        raise T2FreezeError("freeze hash changed after skeleton/episodes fill-in")
    freeze["freeze_sha256"] = freeze_sha

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise T2FreezeError(f"refusing to overwrite existing freeze destination: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-", dir=out_dir.parent))
    try:
        skel_sha = _write_jsonl(stage / SKELETON_FILE, payload["skeleton"])
        sched_sha = _write_jsonl(stage / SCHEDULE_FILE, payload["schedule"])
        freeze_file_sha = _write_json(stage / FREEZE_FILE, freeze)
        receipt = {
            "schema_version": 1,
            "status": "P5_T2_CPU_FREEZE_PREPARED_NOT_EXECUTED",
            "freeze_id": FREEZE_ID,
            "freeze_sha256": freeze_sha,
            "skeleton_sha256": skel_sha,
            "schedule_sha256": sched_sha,
            "candidate_count": CANDIDATE_COUNT,
            "episode_count": EPISODE_COUNT,
            "k": K,
            "actions": EXPECTED_ACTION_VECTOR,
            "difficulty_counts": EXPECTED_DIFFICULTY_COUNTS,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "agent_identity": AGENT_IDENTITY,
            "packet_self_sha256": PACKET_SELF_SHA256,
            "sampling_claim": SAMPLING_CLAIM_FULL,
            "authorization_boundary": freeze["authorization_boundary"],
            "not_started": NOT_AUTHORIZED,
            "manifest_binding": freeze["manifest_binding"],
        }
        receipt_sha = _write_json(stage / RECEIPT_FILE, receipt)
        hashes = {
            SKELETON_FILE: skel_sha,
            SCHEDULE_FILE: sched_sha,
            FREEZE_FILE: freeze_file_sha,
            RECEIPT_FILE: receipt_sha,
        }
        _write_json(stage / HASHES_FILE, hashes)
        summary = {
            "schema_version": 1,
            "freeze_id": FREEZE_ID,
            "status": "P5_T2_CPU_FREEZE_WRITTEN_NOT_EXECUTED",
            "files": sorted(hashes),
            "output_sha256": hashes,
            "freeze_sha256": freeze_sha,
            "episode_count": EPISODE_COUNT,
            "provider_calls": 0,
            "cuda": False,
            "model_load": False,
            "k8_executed": False,
            "training": False,
            "note": (
                "single-level self-hash; payload contains no timestamps, no absolute "
                "paths, and no live worktree digests (Rule 7)"
            ),
        }
        summary_without = {key: value for key, value in summary.items() if key != "self_sha256"}
        summary["self_sha256"] = _sha(_canonical(summary_without).rstrip(b"\n"))
        _write_summary_json(stage / SUMMARY_FILE, summary)
        if out_dir.exists():
            raise T2FreezeError("destination appeared while staging")
        os.replace(stage, out_dir)
        stage = None  # type: ignore[assignment]
        return dict(sorted(hashes.items()))
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def load_t2_freeze_contract(
    freeze_path: Path,
    skeleton_path: Path,
    schedule_path: Path,
) -> FreezeContract:
    """Validate the T2 freeze into a runtime FreezeContract (executor input)."""
    freeze_bytes = freeze_path.read_bytes()
    freeze = json.loads(freeze_bytes)
    if not isinstance(freeze, dict) or _canonical(freeze) != freeze_bytes:
        raise FreezeRuntimeError("T2 freeze JSON is not canonical")
    skeleton = _read_jsonl(skeleton_path, "T2 skeleton")
    schedule = _read_jsonl(schedule_path, "T2 schedule")
    freeze_sha256 = verify_freeze_self_hash(freeze)
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {})
    skeleton_spec, episode_spec = freeze.get("skeleton"), freeze.get("episodes")
    if (
        not isinstance(reward, Mapping)
        or not isinstance(skeleton_spec, Mapping)
        or not isinstance(episode_spec, Mapping)
    ):
        raise FreezeRuntimeError("T2 freeze lacks reward/skeleton/episodes")
    if reward.get("binding_id") != EXPECTED_BINDING_ID or reward.get("config_sha256") != EXPECTED_CONFIG_SHA256:
        raise FreezeRuntimeError("T2 freeze Reward-v3 identity drifted")
    skeleton_hash, schedule_hash = _sha(skeleton_path.read_bytes()), _sha(schedule_path.read_bytes())
    if skeleton_spec.get("sha256") != skeleton_hash or episode_spec.get("schedule_sha256") != schedule_hash:
        raise FreezeRuntimeError("T2 freeze skeleton/schedule hash mismatch")
    if len(skeleton) != CANDIDATE_COUNT or len(schedule) != EPISODE_COUNT or episode_spec.get("k") != K:
        raise FreezeRuntimeError(f"T2 freeze must be exactly {CANDIDATE_COUNT} candidates x K={K}")
    candidate_ids = {row.get("prepared_candidate_id") for row in skeleton}
    if len(candidate_ids) != CANDIDATE_COUNT or any(
        not isinstance(item, str) or not item for item in candidate_ids
    ):
        raise FreezeRuntimeError("T2 skeleton candidate identity is malformed")
    vector = Counter(row.get("expected_terminal_action") for row in skeleton)
    if dict(vector) != EXPECTED_ACTION_VECTOR:
        raise FreezeRuntimeError(f"T2 skeleton action vector drifted: {dict(vector)}")
    roles = Counter(row.get("panel_role") for row in skeleton)
    if dict(roles) != {PANEL_ROLE: CANDIDATE_COUNT}:
        raise FreezeRuntimeError("T2 panel_role counts drifted")
    expected_keys = {(row["prepared_candidate_id"], index) for row in skeleton for index in range(K)}
    actual_keys: set[tuple[Any, Any]] = set()
    for row in schedule:
        key = (row.get("prepared_candidate_id"), row.get("rollout_index"))
        if (
            key in actual_keys
            or key not in expected_keys
            or row.get("status") != "K8_EPISODE_PENDING_NOT_EXECUTED"
        ):
            raise FreezeRuntimeError("T2 schedule has duplicate, extra, or malformed episode")
        if row.get("skeleton_row_sha256") not in {item.get("skeleton_row_sha256") for item in skeleton}:
            raise FreezeRuntimeError("T2 schedule skeleton binding drifted")
        actual_keys.add(key)
    if actual_keys != expected_keys or len({row.get("episode_id") for row in schedule}) != EPISODE_COUNT:
        raise FreezeRuntimeError("T2 schedule is not an exact 144 x 8 bijection")
    if freeze.get("agent_identity", {}).get("checkpoint_identity") != AGENT_IDENTITY:
        raise FreezeRuntimeError("T2 agent identity drifted in freeze")
    return FreezeContract(
        freeze_sha256=freeze_sha256,
        binding_id=EXPECTED_BINDING_ID,
        config_sha256=EXPECTED_CONFIG_SHA256,
        skeleton_sha256=skeleton_hash,
        schedule_sha256=schedule_hash,
        skeleton=tuple(skeleton),
        schedule=tuple(schedule),
    )


def deterministic_two_worker_partition(contract: FreezeContract) -> dict[str, tuple[str, ...]]:
    """Exact 576+576 partition by frozen schedule order (candidates stay whole)."""
    if len(contract.schedule) != EPISODE_COUNT:
        raise FreezeRuntimeError(f"T2 partition requires the exact {EPISODE_COUNT}-episode schedule")
    ordered_candidates: list[str] = []
    seen: set[str] = set()
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)
    if len(ordered_candidates) != CANDIDATE_COUNT:
        raise FreezeRuntimeError("T2 partition candidate order is not an exact 144-bijection")
    mid = CANDIDATE_COUNT // 2  # 72
    shard_candidates = {
        "0": set(ordered_candidates[:mid]),
        "1": set(ordered_candidates[mid:]),
    }
    partitions: dict[str, list[str]] = {"0": [], "1": []}
    for row in contract.schedule:
        candidate = str(row["prepared_candidate_id"])
        if candidate in shard_candidates["0"]:
            partitions["0"].append(str(row["episode_id"]))
        else:
            partitions["1"].append(str(row["episode_id"]))
    if len(partitions["0"]) != WORKER_EPISODES or len(partitions["1"]) != WORKER_EPISODES:
        raise FreezeRuntimeError("T2 deterministic partition is not 576+576")
    if set(partitions["0"]) & set(partitions["1"]):
        raise FreezeRuntimeError("T2 deterministic partition overlaps")
    if set(partitions["0"]) | set(partitions["1"]) != {
        str(row["episode_id"]) for row in contract.schedule
    }:
        raise FreezeRuntimeError("T2 deterministic partition does not cover the schedule")
    return {key: tuple(value) for key, value in partitions.items()}


def _payload_live_value_scan(freeze: Mapping[str, Any]) -> list[str]:
    """Rule 7 scan: no timestamps / absolute repo paths / live-measure keys."""
    findings: list[str] = []
    repo_prefix = str(REPO_ROOT.resolve())

    def walk(value: Any, keypath: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, f"{keypath}.{key}" if keypath else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{keypath}[{index}]")
        elif isinstance(value, str):
            lowered = value.lower()
            if any(token in lowered for token in ("measured_at", "timestamp", "utcnow", "measured_utc")):
                findings.append(f"{keypath}: live-measure token")
            if repo_prefix in value or "/users/" in lowered or "/home/" in lowered:
                findings.append(f"{keypath}: absolute local path")
    walk(freeze, "")
    return findings


def verify_t2_freeze(
    *,
    out_dir: Path,
    manifest_path: Path,
    packet_path: Path,
    k: int = K,
) -> dict[str, Any]:
    """Rebuild every freeze artifact in memory and require byte identity."""
    out_dir = Path(out_dir)
    expected = build_t2_freeze(
        manifest_path=manifest_path, packet_path=packet_path, out_dir=out_dir, k=k
    )
    freeze = dict(expected["freeze"])
    freeze["skeleton"] = dict(freeze["skeleton"])
    freeze["episodes"] = dict(freeze["episodes"])
    freeze["skeleton"]["sha256"] = expected["skeleton_sha256"]
    freeze["episodes"]["schedule_sha256"] = expected["schedule_sha256"]
    freeze.pop("freeze_sha256", None)
    freeze_sha = _sha(_canonical(freeze).rstrip(b"\n"))
    if freeze_sha != expected["freeze_sha256"]:
        raise T2FreezeError("freeze hash changed after skeleton/episodes fill-in")
    freeze["freeze_sha256"] = freeze_sha

    expected_files: dict[str, bytes] = {
        SKELETON_FILE: b"".join(_canonical(row) for row in expected["skeleton"]),
        SCHEDULE_FILE: b"".join(_canonical(row) for row in expected["schedule"]),
        FREEZE_FILE: _canonical(freeze),
    }
    for name, payload in expected_files.items():
        path = out_dir / name
        if not path.is_file() or path.read_bytes() != payload:
            raise T2FreezeError(f"persisted T2 freeze artifact drift: {path}")
    contract = load_t2_freeze_contract(
        out_dir / FREEZE_FILE, out_dir / SKELETON_FILE, out_dir / SCHEDULE_FILE
    )
    partition = deterministic_two_worker_partition(contract)
    live = _payload_live_value_scan(freeze)
    if live:
        raise T2FreezeError(f"freeze payload contains live measurement values: {live}")
    for name in (RECEIPT_FILE, HASHES_FILE, SUMMARY_FILE):
        if not (out_dir / name).is_file():
            raise T2FreezeError(f"missing freeze evidence artifact: {out_dir / name}")
    summary = _read_json(out_dir / SUMMARY_FILE, "freeze summary")
    claimed = summary.get("self_sha256")
    _require(_is_sha256(claimed), "summary self-hash missing or malformed")
    without = {key: value for key, value in summary.items() if key != "self_sha256"}
    if _sha(_canonical(without).rstrip(b"\n")) != claimed:
        raise T2FreezeError("summary self-hash drift")
    if summary.get("k8_executed") is not False or summary.get("cuda") is not False:
        raise T2FreezeError("summary must declare no execution")
    return {
        "status": "PASS",
        "out_dir": str(out_dir),
        "freeze_sha256": contract.freeze_sha256,
        "skeleton_sha256": contract.skeleton_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "schedule_rows": len(contract.schedule),
        "partition": {"0": len(partition["0"]), "1": len(partition["1"])},
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "build":
            hashes = write_t2_freeze(
                manifest_path=args.manifest,
                packet_path=args.packet,
                out_dir=args.out_dir,
            )
            result = {"status": "PASS", "hashes": hashes}
        else:
            result = verify_t2_freeze(
                out_dir=args.out_dir, manifest_path=args.manifest, packet_path=args.packet
            )
            result = {"status": "PASS", **{k: v for k, v in result.items() if k != "status"}}
    except (T2FreezeError, FreezeRuntimeError, OSError) as exc:
        print(f"P5_T2_FREEZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
