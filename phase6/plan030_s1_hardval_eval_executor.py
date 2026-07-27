"""Fail-closed Plan030 S1 dual-checkpoint HardVal executor.

This module deliberately uses only the standard library until ``worker`` has
validated its run-local identity and needs to construct an offline backend.
Nothing in ``host-preflight`` imports torch, vLLM, ART, or a model backend.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import math
import os
import re
import socket
import subprocess
import tempfile
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_s1_hardval_eval"
DEFAULT_PRIME_DIR = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime"
DEFAULT_SOURCE = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
DEFAULT_PACKET = REPO_ROOT / "phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15/task_packet.md"

SOURCE_SHA256 = "edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929"
PRIME_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"
SKELETON_SHA256 = "03d248981e78de4c90f891c40b3c52a7902fee707f13972b9f8476145527af5f"
FREEZE_SHA256 = "4833ce2ed55bd3ba54f20a3296c884369ce33aa151d60653313b659ae6c58dfc"
SCHEDULE_SHA256 = "cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45"

ARMS = ("sft", "c15")
K = 8
PANEL_COUNT = 176
EPISODE_COUNT = 2816
EPISODES_PER_ARM = 1408
WORKER_EPISODES = 704
SOURCE_COUNT = 180

SFT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
SFT_TREE_SHA256 = "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
# Exact content algorithm: SHA-256 of sorted per-file SHA-256 values, each followed
# by LF. Paths are deliberately excluded so this is a content rather than tree digest.
SFT_CONTENT_DIGEST_ALGORITHM = "sha256_content_bag_v1_sorted_file_sha256_lf"
SFT_TODO = "TODO_OWNER_MUST_SUPPLY_SFT_MERGED_CONTENT_SHA256"
C15_PATH = "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
C15_MERGE_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
C15_TREE_SHA256 = "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
C15_ADAPTER_PATH = Path(
    "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538/.art/"
    "agentic-gov-phase6-grpo/models/agent-grpo-c0c15_0724_084538/checkpoints/0015"
)
C15_ADAPTER_TREE_V1_SHA256 = "f905323bb7789656c13d5c10139894480f64f1156bb81be38dac36c30666f123"
C15_ADAPTER_MODEL_SHA256 = "41b1fccad6f74844d5187fa1697d47d30bdf439ce945e875a4e57195f9a773c6"
# This is a formal source-checkpoint receipt pin, never a digest of the served merge.
C15_FORMAL_ADAPTER_RECEIPT_SHA256 = "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
C15_MERGE_RECEIPT = REPO_ROOT / "phase6/artifacts/sr6_c15_rek8_merge_gates_evidence/C15_MERGE_RECEIPT.json"
C15_MERGE_RECEIPT_FILE_SHA256 = "448589d4523fe11fda769aaa5a1187cec2c141cee8d9fd5960c798750a2b221e"

SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
SIMULATOR_BASE_TREE_SHA256 = "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a"
SIMULATOR_LORA_TREE_SHA256 = "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e"

BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"
CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
OWNER_SCOPE = "PLAN030_S1_HARDVAL_SFT_VS_C15_176X8X2_ONLY"
RECEIPT_STATUS = "OWNER_AUTHORIZED_PLAN030_S1_HARDVAL_DUAL_CHECKPOINT_CUDA_EXECUTION"
FIXED_INTERPRETER_PATH = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
TOKENIZER_IDENTITY_ALGORITHM = "sha256_tokenizer_files_v1_path_nul_file_sha256_lf"
TOKENIZER_FILE_NAMES = (
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "tokenizer.model",
)


class HardValExecutorError(RuntimeError):
    """A frozen identity, evidence, or execution invariant failed."""


@dataclass(frozen=True, slots=True)
class HardValContract:
    """Checked immutable schedule and its canonical task bindings."""

    freeze_sha256: str
    schedule_sha256: str
    skeleton_sha256: str
    source_sha256: str
    prime_sha256: str
    freeze: dict[str, Any]
    skeleton: tuple[dict[str, Any], ...]
    schedule: tuple[dict[str, Any], ...]
    source_rows: Mapping[str, dict[str, Any]]

    @property
    def schedule_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["episode_id"]): row for row in self.schedule}

    @property
    def skeleton_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["task_id"]): row for row in self.skeleton}


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise HardValExecutorError(f"required file is unreadable: {path}") from exc
    return digest.hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise HardValExecutorError(message)


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HardValExecutorError(f"invalid {label}: {path}") from exc
    if not isinstance(value, dict) or raw != _canonical(value):
        raise HardValExecutorError(f"{label} must be one canonical JSON object: {path}")
    return value


def _read_canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise HardValExecutorError(f"missing {label}: {path}") from exc
    if not raw or not raw.endswith(b"\n"):
        raise HardValExecutorError(f"{label} is empty or unterminated: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HardValExecutorError(f"invalid {label} line {line_number}") from exc
        if not isinstance(row, dict) or _canonical(row) != line:
            raise HardValExecutorError(f"noncanonical {label} line {line_number}")
        rows.append(row)
    return rows


def _source_rows(path: Path) -> dict[str, dict[str, Any]]:
    if _sha_file(path) != SOURCE_SHA256:
        raise HardValExecutorError("hard_val_v1 source SHA-256 drifted")
    result: dict[str, dict[str, Any]] = {}
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) != SOURCE_COUNT:
        raise HardValExecutorError("hard_val_v1 source is not exactly 180 rows")
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HardValExecutorError(f"invalid source row {number}") from exc
        task_id = row.get("task_id") if isinstance(row, dict) else None
        if not isinstance(task_id, str) or not task_id or task_id in result:
            raise HardValExecutorError(f"invalid or duplicate source task_id at row {number}")
        result[task_id] = {"row": row, "line": number, "line_sha256": _sha(line)}
    return result


def _verify_skeleton_row(row: Mapping[str, Any], source: Mapping[str, dict[str, Any]]) -> None:
    saved = row.get("skeleton_row_sha256")
    unsigned = dict(row)
    unsigned.pop("skeleton_row_sha256", None)
    _require(saved == _sha(_canonical(unsigned)), "skeleton row SHA drift")
    task_id = row.get("task_id")
    _require(isinstance(task_id, str) and task_id in source, "skeleton references unknown source task")
    assert isinstance(task_id, str)
    source_record = source[task_id]
    ref = row.get("canonical_task_reference")
    _require(isinstance(ref, Mapping), "skeleton lacks canonical task reference")
    assert isinstance(ref, Mapping)
    _require(ref.get("line") == source_record["line"], "skeleton source line drift")
    _require(ref.get("line_sha256") == source_record["line_sha256"], "skeleton source line SHA drift")
    task = source_record["row"]
    metadata = task.get("metadata") if isinstance(task, Mapping) else None
    _require(isinstance(metadata, Mapping), "source task lacks metadata")
    assert isinstance(metadata, Mapping)
    for field in ("task_type", "expected_terminal_action", "family_id"):
        expected = task.get(field) if field == "task_type" else metadata.get(field)
        actual_name = "expected_terminal_action" if field == "expected_terminal_action" else field
        _require(row.get(actual_name) == expected, f"skeleton {actual_name} drift for {task_id}")
    _require(row.get("validity") == "valid", "skeleton contains non-valid task")
    _require(row.get("checkpoint_arms") == list(ARMS), "skeleton arm set drift")
    reward = row.get("reward_v3_identity")
    _require(
        isinstance(reward, Mapping)
        and reward.get("binding_id") == BINDING_ID
        and reward.get("config_sha256") == CONFIG_SHA256,
        "skeleton reward identity drift",
    )


def _verify_schedule_row(row: Mapping[str, Any], skeleton: Mapping[str, dict[str, Any]]) -> None:
    saved = row.get("episode_row_sha256")
    unsigned = dict(row)
    unsigned.pop("episode_row_sha256", None)
    _require(saved == _sha(_canonical(unsigned)), "schedule row SHA drift")
    arm = row.get("checkpoint_arm")
    task_id = row.get("task_id")
    index = row.get("rollout_index")
    _require(arm in ARMS, "schedule has unknown checkpoint arm")
    _require(type(index) is int and 0 <= index < K, "schedule rollout_index is outside 0..7")
    _require(isinstance(task_id, str) and task_id in skeleton, "schedule has unknown task")
    assert isinstance(task_id, str)
    skel = skeleton[task_id]
    for field in (
        "prepared_candidate_id",
        "expected_terminal_action",
        "trigger_family",
        "family_bucket",
        "validity",
        "skeleton_row_sha256",
    ):
        _require(row.get(field) == skel.get(field), f"schedule {field} drift for {task_id}")
    expected_id = f"PLAN030-S1:{arm}:{task_id}:{index}"
    _require(row.get("episode_id") == expected_id, "schedule episode_id drift")
    _require(row.get("validity") == "valid", "schedule contains invalid task")


def load_contract(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    prime_dir: Path = DEFAULT_PRIME_DIR,
    source_path: Path = DEFAULT_SOURCE,
) -> HardValContract:
    """Load every frozen input and prove the 176×8×2 schedule before backend use."""

    freeze_path = data_dir / "hardval_eval_execution_freeze.json"
    skeleton_path = data_dir / "hardval_eval_candidate_skeleton.jsonl"
    schedule_path = data_dir / "hardval_eval_episode_schedule.jsonl"
    prime_path = prime_dir / "panel_176_skeleton.jsonl"
    _require(_sha_file(freeze_path) == FREEZE_SHA256, "execution freeze SHA-256 drifted")
    _require(_sha_file(skeleton_path) == SKELETON_SHA256, "candidate skeleton SHA-256 drifted")
    _require(_sha_file(schedule_path) == SCHEDULE_SHA256, "episode schedule SHA-256 drifted")
    _require(_sha_file(prime_path) == PRIME_PANEL_SHA256, "prime panel SHA-256 drifted")
    source = _source_rows(source_path)
    freeze = _read_canonical_json(freeze_path, "execution freeze")
    skeleton_rows = _read_canonical_jsonl(skeleton_path, "candidate skeleton")
    schedule_rows = _read_canonical_jsonl(schedule_path, "episode schedule")
    prime_rows = _read_canonical_jsonl(prime_path, "prime panel")
    _require(len(prime_rows) == PANEL_COUNT, "prime panel is not exactly 176 tasks")
    _require(len(skeleton_rows) == PANEL_COUNT, "candidate skeleton is not exactly 176 tasks")
    _require(len(schedule_rows) == EPISODE_COUNT, "schedule is not exactly 2816 episodes")
    _require(freeze.get("input_hashes", {}).get("phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl") == SOURCE_SHA256, "freeze source binding drift")
    _require(freeze.get("input_hashes", {}).get("prime_panel_sha256") == PRIME_PANEL_SHA256, "freeze prime binding drift")
    _require(freeze.get("skeleton", {}).get("sha256") == SKELETON_SHA256, "freeze skeleton binding drift")
    _require(freeze.get("episodes", {}).get("schedule_sha256") == SCHEDULE_SHA256, "freeze schedule binding drift")
    _require(freeze.get("episodes", {}).get("count") == EPISODE_COUNT, "freeze episode count drift")
    _require(freeze.get("panel", {}).get("panel_count") == PANEL_COUNT, "freeze panel count drift")
    _require(freeze.get("episodes", {}).get("k") == K, "freeze K drift")
    _require(freeze.get("episodes", {}).get("arms") == list(ARMS), "freeze arm order drift")
    _require(freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {}).get("binding_id") == BINDING_ID, "freeze reward binding drift")
    _require(freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {}).get("config_sha256") == CONFIG_SHA256, "freeze reward config drift")
    _require(freeze.get("checkpoint_identity", {}).get("sft", {}).get("merged_tree_sha256") == SFT_TREE_SHA256, "freeze SFT tree pin drift")
    _require(freeze.get("checkpoint_identity", {}).get("sft", {}).get("checkpoint_content_sha256") == SFT_TODO, "freeze SFT TODO marker drift")
    _require(
        freeze.get("checkpoint_identity", {}).get("c15", {}).get("merged_tree_sha256")
        == C15_MERGE_TREE_SHA256,
        "freeze C15 merge tree pin drift",
    )
    _require(
        freeze.get("checkpoint_identity", {}).get("c15", {}).get("checkpoint_content_sha256")
        == C15_FORMAL_ADAPTER_RECEIPT_SHA256,
        "freeze C15 formal adapter receipt pin drift",
    )
    _require(freeze.get("checkpoint_identity", {}).get("sft", {}).get("serving_mode") == "MERGED_SFT_BASE_NO_AGENT_LORA", "freeze SFT serving mode drift")
    _require(freeze.get("checkpoint_identity", {}).get("c15", {}).get("serving_mode") == "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA", "freeze C15 serving mode drift")
    skeleton = {str(row.get("task_id")): row for row in skeleton_rows}
    _require(len(skeleton) == PANEL_COUNT and "None" not in skeleton, "skeleton task IDs are not a 176-bijection")
    for row in skeleton_rows:
        _verify_skeleton_row(row, source)
    _require({str(row.get("task_id")) for row in prime_rows} == set(skeleton), "prime/skeleton task sets drift")
    episode_ids: set[str] = set()
    keys: set[tuple[str, str, int]] = set()
    arm_counts: Counter[str] = Counter()
    for row in schedule_rows:
        _verify_schedule_row(row, skeleton)
        episode_id = str(row["episode_id"])
        key = (str(row["checkpoint_arm"]), str(row["task_id"]), int(row["rollout_index"]))
        _require(episode_id not in episode_ids and key not in keys, "schedule has duplicate episode identity")
        episode_ids.add(episode_id)
        keys.add(key)
        arm_counts[str(row["checkpoint_arm"])] += 1
    expected_keys = {(arm, task_id, index) for arm in ARMS for task_id in skeleton for index in range(K)}
    _require(keys == expected_keys, "schedule is not an exact arm×task×K bijection")
    _require(dict(arm_counts) == {"sft": EPISODES_PER_ARM, "c15": EPISODES_PER_ARM}, "schedule arm counts drift")
    counts = Counter(str(row["family_bucket"]) for row in skeleton_rows)
    _require(dict(counts) == {"trained": 36, "held_out": 38, "other": 102}, "frozen bucket counts drift")
    held = Counter(str(row["trigger_family"]) for row in skeleton_rows if row["family_bucket"] == "held_out")
    _require(dict(held) == {"combined_loan": 3, "contract_buyer_mismatch": 12, "frozen_observable": 20, "loan_overdue": 3}, "held-out family counts drift")
    return HardValContract(FREEZE_SHA256, SCHEDULE_SHA256, SKELETON_SHA256, SOURCE_SHA256, PRIME_PANEL_SHA256, freeze, tuple(skeleton_rows), tuple(schedule_rows), source)


def partition_for_arm(contract: HardValContract, arm: str) -> dict[str, tuple[str, ...]]:
    """Return deterministic arm-local whole-task 88×8 partitions of 704 each."""

    _require(arm in ARMS, f"unknown arm {arm!r}")
    candidates: list[str] = []
    seen: set[str] = set()
    rows = [row for row in contract.schedule if row["checkpoint_arm"] == arm]
    _require(len(rows) == EPISODES_PER_ARM, "arm schedule cardinality drift")
    for row in rows:
        candidate = str(row["prepared_candidate_id"])
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    _require(len(candidates) == PANEL_COUNT, "arm candidate order is not 176-bijective")
    ownership = {"0": set(candidates[: PANEL_COUNT // 2]), "1": set(candidates[PANEL_COUNT // 2 :])}
    output: dict[str, tuple[str, ...]] = {}
    for shard in ("0", "1"):
        ids = tuple(str(row["episode_id"]) for row in rows if row["prepared_candidate_id"] in ownership[shard])
        _require(len(ids) == WORKER_EPISODES, f"arm={arm} shard={shard} is not exact 704")
        output[shard] = ids
    _require(not (set(output["0"]) & set(output["1"])), "arm shard partition overlaps")
    _require(set(output["0"]) | set(output["1"]) == {str(row["episode_id"]) for row in rows}, "arm shard partition does not cover arm")
    return output


def _run(argv: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, text=True, capture_output=True, check=False)


def verify_git_checkout(expected_commit: str, *, cwd: Path = REPO_ROOT, runner: Callable[..., subprocess.CompletedProcess[str]] = _run) -> None:
    """Require an exact clean implementation checkout, including no untracked files."""

    _require(bool(re.fullmatch(r"[0-9a-f]{40}", expected_commit)), "implementation commit must be a full SHA-1")
    head = runner(["git", "rev-parse", "HEAD"], cwd=cwd)
    if head.returncode != 0 or head.stdout.strip() != expected_commit:
        raise HardValExecutorError("checkout HEAD is not the owner-governed implementation commit")
    dirty = runner(["git", "status", "--porcelain", "--untracked-files=all"], cwd=cwd)
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise HardValExecutorError("checkout is dirty; refusing execution identity")


def checkpoint_tree_identity(root: Path) -> dict[str, Any]:
    """Return tree_v1 plus the one declared content-bag digest without symlinks."""

    if root.is_symlink() or not root.exists():
        raise HardValExecutorError(f"checkpoint root missing or symlinked: {root}")
    paths = [root] if root.is_file() else sorted(root.rglob("*"), key=lambda item: item.as_posix())
    records: list[tuple[str, str]] = []
    for path in paths:
        if path.is_symlink():
            raise HardValExecutorError(f"checkpoint descendant is symlinked: {path}")
        if path.is_file():
            relative = path.name if root.is_file() else path.relative_to(root).as_posix()
            records.append((relative, _sha_file(path)))
    if not records:
        raise HardValExecutorError(f"checkpoint root has no regular files: {root}")
    tree = _sha(b"".join(f"{name}\0{digest}\n".encode() for name, digest in records))
    content_bag = _sha(
        b"".join(f"{digest}\n".encode() for _, digest in sorted(records, key=lambda item: item[1]))
    )
    return {
        "path": str(root),
        "tree_sha256": tree,
        "content_bag_sha256": content_bag,
        "file_count": len(records),
        "file_digests": dict(records),
    }


def validate_tokenizer_identity(root: Path) -> dict[str, Any]:
    """Purely prove a served tokenizer is already normalized and immutable.

    The backend consumes only the listed tokenizer files.  This function never
    calls a normalizer and rejects configurations that one would need to edit.
    """

    if root.is_symlink() or not root.is_dir():
        raise HardValExecutorError(f"tokenizer root missing or symlinked: {root}")
    for descendant in root.rglob("*"):
        if descendant.is_symlink():
            raise HardValExecutorError(f"tokenizer descendant is symlinked: {descendant}")
    config_path = root / "tokenizer_config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise HardValExecutorError(f"tokenizer config missing or symlinked: {config_path}")
    try:
        config = json.loads(config_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HardValExecutorError(f"invalid tokenizer config: {config_path}") from exc
    if not isinstance(config, Mapping):
        raise HardValExecutorError("tokenizer config must be an object")
    if isinstance(config.get("extra_special_tokens"), list):
        raise HardValExecutorError("tokenizer requires normalization: list-valued extra_special_tokens")
    records: list[tuple[str, str]] = []
    for name in TOKENIZER_FILE_NAMES:
        path = root / name
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise HardValExecutorError(f"tokenizer file is symlinked or not regular: {path}")
        records.append((name, _sha_file(path)))
    if records[0][0] != "tokenizer_config.json":
        raise HardValExecutorError("tokenizer config is not in exact tokenizer file ledger")
    template_path = root / "chat_template.jinja"
    if template_path.exists():
        try:
            template = template_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise HardValExecutorError(f"tokenizer template is unreadable: {template_path}") from exc
        if config.get("chat_template") != template:
            raise HardValExecutorError("tokenizer requires normalization: chat_template.jinja differs from config")
    digest = _sha(b"".join(f"{name}\0{value}\n".encode() for name, value in records))
    return {
        "path": str(root),
        "algorithm": TOKENIZER_IDENTITY_ALGORITHM,
        "file_count": len(records),
        "file_ledger": [{"path": name, "sha256": value} for name, value in records],
        "digest_sha256": digest,
    }


def validate_tokenizer_identities(
    *, sft_path: Path, c15_path: Path, simulator_path: Path
) -> dict[str, dict[str, Any]]:
    """Measure the three exact tokenizer trees used by the two backends."""

    return {
        "sft": validate_tokenizer_identity(sft_path),
        "c15": validate_tokenizer_identity(c15_path),
        "simulator": validate_tokenizer_identity(simulator_path),
    }

def _valid_owner_content(value: Any) -> bool:
    return _is_sha(value) and "todo" not in str(value).lower() and "*" not in str(value)


def _validate_c15_merge_receipt() -> dict[str, Any]:
    """Prove the immutable repository receipt connects formal adapter to served merge."""

    _require(_sha_file(C15_MERGE_RECEIPT) == C15_MERGE_RECEIPT_FILE_SHA256, "C15 merge receipt file SHA drift")
    try:
        payload = json.loads(C15_MERGE_RECEIPT.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HardValExecutorError("C15 merge receipt is unreadable") from exc
    _require(isinstance(payload, Mapping), "C15 merge receipt is not an object")
    adapter = payload.get("adapter")
    output = payload.get("output")
    _require(isinstance(adapter, Mapping) and isinstance(output, Mapping), "C15 merge receipt shape drift")
    _require(adapter.get("path") == str(C15_ADAPTER_PATH), "C15 merge receipt adapter path drift")
    _require(adapter.get("tree_sha256_v1") == C15_ADAPTER_TREE_V1_SHA256, "C15 merge receipt adapter tree drift")
    _require(adapter.get("adapter_model_safetensors_sha256") == C15_ADAPTER_MODEL_SHA256, "C15 merge receipt adapter model drift")
    _require(adapter.get("formal_receipt_checkpoint_content_sha256") == C15_FORMAL_ADAPTER_RECEIPT_SHA256, "C15 merge receipt formal pin drift")
    _require(
        output.get("path") == C15_PATH
        and output.get("tree_sha256") == C15_MERGE_TREE_SHA256,
        "C15 merge receipt output drift",
    )
    return dict(payload)


def validate_checkpoint_identities(
    *,
    sft_path: Path,
    c15_path: Path,
    receipt: Mapping[str, Any],
    measure: Callable[[Path], dict[str, Any]] = checkpoint_tree_identity,
) -> dict[str, dict[str, Any]]:
    """Measure SFT exactly once and prove C15 via served merge plus original adapter."""

    checkpoint_block = receipt.get("checkpoint_identities")
    _require(isinstance(checkpoint_block, Mapping), "owner receipt lacks checkpoint_identities")
    assert isinstance(checkpoint_block, Mapping)
    sft_expected = checkpoint_block.get("sft")
    c15_expected = checkpoint_block.get("c15")
    _require(
        isinstance(sft_expected, Mapping) and isinstance(c15_expected, Mapping),
        "owner receipt checkpoint arms malformed",
    )
    assert isinstance(sft_expected, Mapping)
    assert isinstance(c15_expected, Mapping)
    sft_content = sft_expected.get("content_digest_sha256")
    _require(
        sft_expected.get("content_digest_algorithm") == SFT_CONTENT_DIGEST_ALGORITHM
        and _valid_owner_content(sft_content),
        "SFT content digest algorithm or SHA is invalid",
    )
    _require(sft_expected.get("expected_tree_sha256") == SFT_TREE_SHA256, "owner receipt SFT tree pin drift")
    _require(c15_expected.get("served_merged_tree_sha256") == C15_TREE_SHA256, "owner receipt C15 served tree pin drift")
    _require(c15_expected.get("formal_adapter_receipt_sha256") == C15_FORMAL_ADAPTER_RECEIPT_SHA256, "owner receipt C15 formal pin drift")
    _require(c15_expected.get("adapter_tree_v1_sha256") == C15_ADAPTER_TREE_V1_SHA256, "owner receipt C15 adapter tree pin drift")
    _require(c15_expected.get("adapter_model_safetensors_sha256") == C15_ADAPTER_MODEL_SHA256, "owner receipt C15 adapter model pin drift")
    _require(c15_expected.get("merge_receipt_file_sha256") == C15_MERGE_RECEIPT_FILE_SHA256, "owner receipt C15 merge receipt pin drift")
    _validate_c15_merge_receipt()
    sft = measure(sft_path)
    c15 = measure(c15_path)
    adapter = measure(C15_ADAPTER_PATH)
    _require(sft.get("tree_sha256") == SFT_TREE_SHA256, "SFT checkpoint tree SHA drift")
    _require(
        sft.get("content_bag_sha256") == sft_content,
        "SFT checkpoint content digest drift",
    )
    _require(c15.get("tree_sha256") == C15_TREE_SHA256, "C15 served merged tree SHA drift")
    files = adapter.get("file_digests")
    _require(adapter.get("tree_sha256") == C15_ADAPTER_TREE_V1_SHA256, "C15 adapter tree_v1 drift")
    _require(
        isinstance(files, Mapping) and files.get("adapter_model.safetensors") == C15_ADAPTER_MODEL_SHA256,
        "C15 adapter_model.safetensors drift",
    )
    sft["content_digest_algorithm"] = SFT_CONTENT_DIGEST_ALGORITHM
    sft["content_digest_sha256"] = sft_content
    c15["served_merged_tree_sha256"] = C15_TREE_SHA256
    adapter["adapter_tree_v1_sha256"] = C15_ADAPTER_TREE_V1_SHA256
    adapter["formal_adapter_receipt_sha256"] = C15_FORMAL_ADAPTER_RECEIPT_SHA256
    adapter["adapter_model_safetensors_sha256"] = C15_ADAPTER_MODEL_SHA256
    adapter["merge_receipt_file_sha256"] = C15_MERGE_RECEIPT_FILE_SHA256
    return {"sft": sft, "c15": c15, "c15_adapter_lineage": adapter}


def _gpu_snapshot(*, runner: Callable[..., subprocess.CompletedProcess[str]] = _run) -> dict[str, Any]:
    """Read physical inventory and active compute processes without importing CUDA."""

    listing = runner(["nvidia-smi", "-L"])
    if listing.returncode != 0:
        raise HardValExecutorError("nvidia-smi -L failed")
    listed = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
    if len(listed) != 2 or any("RTX 4090" not in line for line in listed):
        raise HardValExecutorError("GPU inventory is not exactly two RTX 4090 devices")
    query = runner([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free",
        "--format=csv,noheader",
    ])
    if query.returncode != 0:
        raise HardValExecutorError("nvidia-smi inventory query failed")
    devices: list[dict[str, str]] = []
    keys = ("index", "name", "uuid", "memory_total", "memory_used", "memory_free")
    for line in query.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(keys):
            raise HardValExecutorError("malformed nvidia-smi GPU row")
        devices.append(dict(zip(keys, values, strict=True)))
    if (
        len(devices) != 2
        or {item["index"] for item in devices} != {"0", "1"}
        or any("RTX 4090" not in item["name"] for item in devices)
    ):
        raise HardValExecutorError("GPU index/type inventory drift")
    compute = runner([
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader",
    ])
    if compute.returncode != 0:
        raise HardValExecutorError("nvidia-smi compute-app query failed")
    active = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    return {
        "host": socket.gethostname(),
        "devices": devices,
        "active_compute_applications": active,
        "device_mapping": {"0": 0, "1": 1},
    }


def inventory_gpus(*, runner: Callable[..., subprocess.CompletedProcess[str]] = _run) -> dict[str, Any]:
    """Require exactly two idle physical RTX 4090 devices for host preflight."""

    snapshot = _gpu_snapshot(runner=runner)
    if snapshot["active_compute_applications"]:
        raise HardValExecutorError("GPUs are not idle")
    return {"status": "IDLE", **snapshot}


def validate_assigned_gpu(
    identity: Mapping[str, Any], *, assigned_gpu: str, runner: Callable[..., subprocess.CompletedProcess[str]] = _run
) -> dict[str, Any]:
    """Require only this worker's physical GPU to be idle; permit sibling activity."""

    _require(assigned_gpu in {"0", "1"}, "assigned physical GPU is invalid")
    snapshot = _gpu_snapshot(runner=runner)
    expected = identity.get("gpu_inventory")
    _require(isinstance(expected, Mapping), "execution identity GPU inventory missing")
    assert isinstance(expected, Mapping)
    expected_devices = expected.get("devices")
    actual_devices = snapshot["devices"]
    _require(
        isinstance(expected_devices, list)
        and [(item.get("index"), item.get("uuid")) for item in expected_devices if isinstance(item, Mapping)]
        == [(item["index"], item["uuid"]) for item in actual_devices],
        "assigned GPU inventory drift",
    )
    device = next(item for item in actual_devices if item["index"] == assigned_gpu)
    active = snapshot["active_compute_applications"]
    assigned_active = [line for line in active if line.split(",", 1)[0].strip() == device["uuid"]]
    if assigned_active:
        raise HardValExecutorError("assigned GPU is not idle")
    return {
        "assigned_physical_gpu": assigned_gpu,
        "assigned_gpu_uuid": device["uuid"],
        "inventory": snapshot,
        "assigned_active_compute_applications": assigned_active,
    }

def _receipt_expected(
    *,
    contract: HardValContract,
    implementation_commit: str,
    packet_sha256: str,
    interpreter_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "document_type": "OWNER_AUTHORIZED_PLAN030_S1_HARDVAL_DUAL_CHECKPOINT_CUDA_EXECUTION",
        "status": RECEIPT_STATUS,
        "program": "plan030_s1_hardval_eval",
        "implementation_commit": implementation_commit,
        "packet_sha256": packet_sha256,
        "fixed_interpreter_path": FIXED_INTERPRETER_PATH,
        "fixed_interpreter_sha256": interpreter_sha256,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "skeleton_sha256": contract.skeleton_sha256,
        "prime_panel_sha256": contract.prime_sha256,
        "source_sha256": contract.source_sha256,
        "episode_count": EPISODE_COUNT,
        "episodes_per_arm": EPISODES_PER_ARM,
        "worker_episodes": WORKER_EPISODES,
        "arms": list(ARMS),
        "authorization_scope": OWNER_SCOPE,
        "external_provider_call_budget": 0,
        "provider_fallback": 0,
    }


def validate_owner_receipt(
    path: Path,
    *,
    receipt_sha256: str,
    contract: HardValContract,
    implementation_commit: str,
    packet_sha256: str,
    interpreter_sha256: str,
) -> dict[str, Any]:
    """Verify the owner-supplied immutable receipt, not a flag or environment claim."""

    _require(_is_sha(receipt_sha256), "owner receipt SHA must be exact SHA-256")
    _require(_is_sha(interpreter_sha256), "fixed interpreter SHA must be exact SHA-256")
    _require(path.is_file() and _sha_file(path) == receipt_sha256, "owner receipt SHA drifted or receipt missing")
    receipt = _read_canonical_json(path, "owner approval receipt")
    for field, expected in _receipt_expected(contract=contract, implementation_commit=implementation_commit, packet_sha256=packet_sha256, interpreter_sha256=interpreter_sha256).items():
        _require(receipt.get(field) == expected, f"owner receipt {field} drift")
    checkpoints = receipt.get("checkpoint_identities")
    _require(
        isinstance(checkpoints, Mapping) and set(checkpoints) == set(ARMS),
        "owner receipt checkpoint arms drift",
    )
    assert isinstance(checkpoints, Mapping)
    sft = checkpoints.get("sft")
    c15 = checkpoints.get("c15")
    _require(
        isinstance(sft, Mapping) and isinstance(c15, Mapping),
        "owner receipt checkpoint identities malformed",
    )
    assert isinstance(sft, Mapping)
    assert isinstance(c15, Mapping)
    _require(sft.get("expected_tree_sha256") == SFT_TREE_SHA256, "owner receipt SFT tree pin drift")
    _require(
        sft.get("content_digest_algorithm") == SFT_CONTENT_DIGEST_ALGORITHM
        and _valid_owner_content(sft.get("content_digest_sha256")),
        "owner receipt SFT content digest pin drift",
    )
    _require(c15.get("served_merged_tree_sha256") == C15_TREE_SHA256, "owner receipt C15 served tree pin drift")
    _require(
        c15.get("formal_adapter_receipt_sha256") == C15_FORMAL_ADAPTER_RECEIPT_SHA256,
        "owner receipt C15 formal adapter pin drift",
    )
    _require(c15.get("adapter_tree_v1_sha256") == C15_ADAPTER_TREE_V1_SHA256, "owner receipt C15 adapter tree pin drift")
    _require(
        c15.get("adapter_model_safetensors_sha256") == C15_ADAPTER_MODEL_SHA256,
        "owner receipt C15 adapter model pin drift",
    )
    _require(
        c15.get("merge_receipt_file_sha256") == C15_MERGE_RECEIPT_FILE_SHA256,
        "owner receipt C15 merge receipt pin drift",
    )
    _require(
        receipt.get("serving_modes")
        == {
            "sft": "MERGED_SFT_BASE_NO_AGENT_LORA",
            "c15": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
        },
        "owner receipt serving modes drift",
    )
    tokenizer = receipt.get("tokenizer_identities")
    _require(
        isinstance(tokenizer, Mapping) and set(tokenizer) == {"sft", "c15", "simulator"},
        "owner receipt tokenizer identities missing",
    )
    return receipt


def code_hashes() -> dict[str, str]:
    paths = {
        "executor_sha256": Path(__file__),
        "freeze_module_sha256": REPO_ROOT / "phase6/plan030_s1_hardval_eval_freeze.py",
        "reward_runtime_sha256": REPO_ROOT / "phase6/sr5_final_reward_v3_k8_runtime.py",
        "free_rollout_eval_sha256": REPO_ROOT / "phase6/free_rollout_eval.py",
        "reward_terminal_sha256": REPO_ROOT / "src/agentic_gov/reward/terminal.py",
        "reward_complete_sha256": REPO_ROOT / "src/agentic_gov/reward/complete.py",
        "reward_binding_sha256": REPO_ROOT / "src/agentic_gov/reward/v3_config_binding.py",
        "tokenizer_config_sha256": REPO_ROOT / "src/agentic_gov/runtime/tokenizer_config.py",
        "vllm_backend_sha256": REPO_ROOT / "src/agentic_gov/runtime/vllm_backend.py",
        "frozen_simulator_backend_sha256": REPO_ROOT
        / "src/agentic_gov/runtime/frozen_simulator_backend.py",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise HardValExecutorError(f"required code identity paths missing: {missing}")
    return {name: _sha_file(path) for name, path in paths.items()}


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _identity_sha(identity: Mapping[str, Any]) -> str:
    return _sha(_canonical(dict(identity)))


def build_execution_identity(
    *,
    contract: HardValContract,
    implementation_commit: str,
    packet_sha256: str,
    receipt_sha256: str,
    receipt: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[str, Any]],
    gpu: Mapping[str, Any],
    run_root: Path,
    simulator: Mapping[str, Mapping[str, Any]],
    tokenizer_identities: Mapping[str, Mapping[str, Any]],
    interpreter_sha256: str,
) -> dict[str, Any]:
    """Build one run-root identity that all fresh worker gates reproduce."""

    _require(gpu.get("status") == "IDLE", "identity cannot be built from non-idle GPU receipt")
    _require(_is_sha(interpreter_sha256), "fixed interpreter SHA is malformed")
    _require(
        type(receipt.get("external_provider_call_budget")) is int
        and receipt.get("external_provider_call_budget") == 0,
        "owner receipt provider budget drift",
    )
    _require(
        type(receipt.get("provider_fallback")) is int and receipt.get("provider_fallback") == 0,
        "owner receipt fallback budget drift",
    )
    devices = gpu.get("devices")
    _require(isinstance(devices, list) and len(devices) == 2, "identity GPU device receipt malformed")
    assert isinstance(devices, list)
    _require(set(tokenizer_identities) == {"sft", "c15", "simulator"}, "tokenizer identities missing")
    return {
        "schema_version": 2,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "program": "plan030_s1_hardval_eval",
        "run_root": str(run_root.resolve()),
        "implementation_commit": implementation_commit,
        "packet_sha256": packet_sha256,
        "owner_receipt_sha256": receipt_sha256,
        "fixed_interpreter_path": FIXED_INTERPRETER_PATH,
        "fixed_interpreter_sha256": interpreter_sha256,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "skeleton_sha256": contract.skeleton_sha256,
        "prime_panel_sha256": contract.prime_sha256,
        "source_sha256": contract.source_sha256,
        "binding_id": BINDING_ID,
        "config_sha256": CONFIG_SHA256,
        "episode_count": EPISODE_COUNT,
        "episodes_per_arm": EPISODES_PER_ARM,
        "worker_episodes": WORKER_EPISODES,
        "checkpoint_identities": {arm: dict(checkpoints[arm]) for arm in ARMS},
        "c15_adapter_lineage": dict(checkpoints["c15_adapter_lineage"]),
        "serving_modes": {
            "sft": "MERGED_SFT_BASE_NO_AGENT_LORA",
            "c15": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
        },
        "enable_lora_agent": False,
        "code_hashes": code_hashes(),
        "simulator_identities": {name: dict(values) for name, values in simulator.items()},
        "tokenizer_identities": {name: dict(values) for name, values in tokenizer_identities.items()},
        "remote_host": socket.gethostname(),
        "gpu_inventory": dict(gpu),
        "gpu_uuids": [str(device["uuid"]) for device in devices if isinstance(device, Mapping)],
        "external_provider_calls": 0,
        "provider_fallback": 0,
        "authorization_scope": OWNER_SCOPE,
    }


def validate_execution_identity(
    identity: Mapping[str, Any], contract: HardValContract, *, arm: str | None = None
) -> dict[str, Any]:
    """Validate identity before resume, merge, or any worker pre-import gate."""

    _require(isinstance(identity, Mapping), "execution identity must be an object")
    fixed = {
        "schema_version": 2,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "program": "plan030_s1_hardval_eval",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "skeleton_sha256": contract.skeleton_sha256,
        "prime_panel_sha256": contract.prime_sha256,
        "source_sha256": contract.source_sha256,
        "binding_id": BINDING_ID,
        "config_sha256": CONFIG_SHA256,
        "episode_count": EPISODE_COUNT,
        "episodes_per_arm": EPISODES_PER_ARM,
        "worker_episodes": WORKER_EPISODES,
        "enable_lora_agent": False,
        "external_provider_calls": 0,
        "provider_fallback": 0,
        "authorization_scope": OWNER_SCOPE,
        "fixed_interpreter_path": FIXED_INTERPRETER_PATH,
    }
    for key, expected in fixed.items():
        _require(identity.get(key) == expected, f"execution identity {key} drift")
    _require(isinstance(identity.get("run_root"), str) and bool(identity["run_root"]), "execution identity run_root missing")
    _require(_is_sha(identity.get("owner_receipt_sha256")), "execution identity receipt SHA malformed")
    _require(_is_sha(identity.get("packet_sha256")), "execution identity packet SHA malformed")
    _require(_is_sha(identity.get("fixed_interpreter_sha256")), "execution identity interpreter SHA malformed")
    _require(bool(re.fullmatch(r"[0-9a-f]{40}", str(identity.get("implementation_commit")))), "execution identity implementation commit malformed")
    _require(
        identity.get("serving_modes") == {
            "sft": "MERGED_SFT_BASE_NO_AGENT_LORA",
            "c15": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
        },
        "execution identity serving mode drift",
    )
    checkpoints = identity.get("checkpoint_identities")
    _require(isinstance(checkpoints, Mapping) and set(checkpoints) == set(ARMS), "execution identity checkpoint arms drift")
    assert isinstance(checkpoints, Mapping)
    sft = checkpoints.get("sft")
    c15 = checkpoints.get("c15")
    _require(isinstance(sft, Mapping) and sft.get("tree_sha256") == SFT_TREE_SHA256, "execution identity SFT tree drift")
    _require(isinstance(c15, Mapping) and c15.get("tree_sha256") == C15_TREE_SHA256, "execution identity C15 served tree drift")
    assert isinstance(sft, Mapping)
    assert isinstance(c15, Mapping)
    _require(
        sft.get("content_digest_algorithm") == SFT_CONTENT_DIGEST_ALGORITHM
        and _valid_owner_content(sft.get("content_digest_sha256"))
        and sft.get("content_bag_sha256") == sft.get("content_digest_sha256"),
        "execution identity SFT exact content digest drift",
    )
    lineage = identity.get("c15_adapter_lineage")
    _require(isinstance(lineage, Mapping) and lineage.get("tree_sha256") == C15_ADAPTER_TREE_V1_SHA256, "execution identity C15 adapter lineage drift")
    assert isinstance(lineage, Mapping)
    _require(lineage.get("adapter_model_safetensors_sha256") == C15_ADAPTER_MODEL_SHA256, "execution identity C15 adapter model drift")
    _require(isinstance(identity.get("code_hashes"), Mapping), "execution identity code hashes missing")
    tokenizer = identity.get("tokenizer_identities")
    _require(isinstance(tokenizer, Mapping) and set(tokenizer) == {"sft", "c15", "simulator"}, "execution identity tokenizer identities missing")
    assert isinstance(tokenizer, Mapping)
    for name, expected_path in (("sft", SFT_PATH), ("c15", C15_PATH), ("simulator", SIMULATOR_LORA)):
        item = tokenizer.get(name)
        _require(isinstance(item, Mapping), f"execution identity {name} tokenizer drift")
        assert isinstance(item, Mapping)
        file_count = item.get("file_count")
        _require(type(file_count) is int and file_count > 0, f"execution identity {name} tokenizer drift")
        _require(
            item.get("path") == expected_path
            and item.get("algorithm") == TOKENIZER_IDENTITY_ALGORITHM
            and _is_sha(item.get("digest_sha256"))
            and isinstance(item.get("file_ledger"), list),
            f"execution identity {name} tokenizer drift",
        )
    simulator = identity.get("simulator_identities")
    _require(isinstance(simulator, Mapping) and set(simulator) == {"simulator_base", "simulator_lora"}, "execution identity simulator identities missing")
    assert isinstance(simulator, Mapping)
    _require(simulator["simulator_base"].get("tree_sha256") == SIMULATOR_BASE_TREE_SHA256, "execution identity simulator base drift")
    _require(simulator["simulator_lora"].get("tree_sha256") == SIMULATOR_LORA_TREE_SHA256, "execution identity simulator LoRA drift")
    _require(identity.get("remote_host") == socket.gethostname(), "execution identity host drift")
    gpu = identity.get("gpu_inventory")
    _require(isinstance(gpu, Mapping) and gpu.get("status") == "IDLE", "execution identity GPU status drift")
    assert isinstance(gpu, Mapping)
    devices = gpu.get("devices")
    _require(isinstance(devices, list) and len(devices) == 2, "execution identity GPU inventory malformed")
    assert isinstance(devices, list)
    if arm is not None:
        _require(arm in ARMS, "worker arm is invalid")
    return dict(identity)

def _load_identity(path: Path, contract: HardValContract, *, arm: str | None = None) -> dict[str, Any]:
    return validate_execution_identity(_read_canonical_json(path, "execution identity"), contract, arm=arm)


def _require_measured_identity(expected: Mapping[str, Any], actual: Mapping[str, Any], label: str) -> None:
    _require(dict(actual) == dict(expected), f"worker {label} identity drift")


def build_worker_pre_import_gate(
    *,
    contract: HardValContract,
    identity: Mapping[str, Any],
    arm: str,
    shard: str,
    assigned_gpu: str,
    implementation_commit: str,
    owner_receipt_path: Path,
    owner_receipt_sha256: str,
    packet_path: Path,
    packet_sha256: str,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
    gpu_runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
    measure: Callable[[Path], dict[str, Any]] = checkpoint_tree_identity,
    tokenizer_measure: Callable[[Path], dict[str, Any]] = validate_tokenizer_identity,
) -> dict[str, Any]:
    """Fresh TOCTOU gate immediately preceding the sole model-import seam."""

    _require(arm in ARMS and shard in {"0", "1"}, "worker gate arm or shard is invalid")
    _require(assigned_gpu == shard, "assigned physical GPU must equal worker shard")
    _require(implementation_commit == identity.get("implementation_commit"), "worker implementation commit drift")
    _require(owner_receipt_sha256 == identity.get("owner_receipt_sha256"), "worker owner receipt SHA drift")
    _require(packet_sha256 == identity.get("packet_sha256"), "worker packet SHA drift")
    _require(_is_sha(owner_receipt_sha256) and _is_sha(packet_sha256), "worker receipt or packet SHA malformed")
    verify_git_checkout(implementation_commit, runner=git_runner)
    _require(packet_path.is_file() and _sha_file(packet_path) == packet_sha256, "worker packet SHA drift")
    receipt = validate_owner_receipt(
        owner_receipt_path,
        receipt_sha256=owner_receipt_sha256,
        contract=contract,
        implementation_commit=implementation_commit,
        packet_sha256=packet_sha256,
        interpreter_sha256=str(identity["fixed_interpreter_sha256"]),
    )
    checkpoints = validate_checkpoint_identities(
        sft_path=Path(SFT_PATH), c15_path=Path(C15_PATH), receipt=receipt, measure=measure
    )
    simulator = {
        "simulator_base": measure(Path(SIMULATOR_BASE)),
        "simulator_lora": measure(Path(SIMULATOR_LORA)),
    }
    _require(simulator["simulator_base"].get("tree_sha256") == SIMULATOR_BASE_TREE_SHA256, "worker simulator base drift")
    _require(simulator["simulator_lora"].get("tree_sha256") == SIMULATOR_LORA_TREE_SHA256, "worker simulator LoRA drift")
    tokenizers = {
        "sft": tokenizer_measure(Path(SFT_PATH)),
        "c15": tokenizer_measure(Path(C15_PATH)),
        "simulator": tokenizer_measure(Path(SIMULATOR_LORA)),
    }
    expected_checkpoints = identity["checkpoint_identities"]
    _require(isinstance(expected_checkpoints, Mapping), "worker checkpoint identity missing")
    assert isinstance(expected_checkpoints, Mapping)
    for name, actual in checkpoints.items():
        expected = expected_checkpoints.get(name) if name in ARMS else identity.get("c15_adapter_lineage")
        _require(isinstance(expected, Mapping), f"worker {name} expected identity missing")
        assert isinstance(expected, Mapping)
        _require_measured_identity(expected, actual, name)
    expected_simulator = identity.get("simulator_identities")
    _require(isinstance(expected_simulator, Mapping), "worker simulator identity missing")
    assert isinstance(expected_simulator, Mapping)
    for name, actual in simulator.items():
        expected = expected_simulator.get(name)
        _require(isinstance(expected, Mapping), f"worker {name} expected identity missing")
        assert isinstance(expected, Mapping)
        _require_measured_identity(expected, actual, name)
    expected_tokenizers = identity.get("tokenizer_identities")
    _require(isinstance(expected_tokenizers, Mapping), "worker tokenizer identity missing")
    assert isinstance(expected_tokenizers, Mapping)
    for name, actual in tokenizers.items():
        expected = expected_tokenizers.get(name)
        _require(isinstance(expected, Mapping), f"worker {name} tokenizer identity missing")
        assert isinstance(expected, Mapping)
        _require_measured_identity(expected, actual, f"{name} tokenizer")
    gpu = validate_assigned_gpu(identity, assigned_gpu=assigned_gpu, runner=gpu_runner)
    gate = {
        "schema_version": 1,
        "record_type": "plan030_s1_worker_pre_import_gate",
        "execution_identity_sha256": _identity_sha(identity),
        "implementation_commit": implementation_commit,
        "owner_receipt": {"path": str(owner_receipt_path), "sha256": owner_receipt_sha256},
        "packet": {"path": str(packet_path), "sha256": packet_sha256},
        "arm": arm,
        "shard": shard,
        "assigned_gpu": gpu,
        "checkpoint_identities": {arm_name: checkpoints[arm_name] for arm_name in ARMS},
        "c15_adapter_lineage": checkpoints["c15_adapter_lineage"],
        "simulator_identities": simulator,
        "tokenizer_identities": tokenizers,
        "code_hashes": code_hashes(),
        "external_provider_call_budget": 0,
        "external_provider_calls": 0,
        "provider_fallback": 0,
    }
    gate["worker_pre_import_gate_sha256"] = _sha(_canonical(gate))
    return gate


def validate_worker_pre_import_gate(
    gate: Mapping[str, Any], *, identity: Mapping[str, Any], arm: str
) -> dict[str, Any]:
    """Validate retained gate evidence without re-running a historical worker."""

    plain = dict(gate)
    saved = plain.pop("worker_pre_import_gate_sha256", None)
    _require(saved == _sha(_canonical(plain)), "worker pre-import gate SHA drift")
    _require(gate.get("record_type") == "plan030_s1_worker_pre_import_gate", "worker pre-import gate type drift")
    _require(gate.get("execution_identity_sha256") == _identity_sha(identity), "worker pre-import gate identity drift")
    _require(gate.get("implementation_commit") == identity.get("implementation_commit"), "worker pre-import gate commit drift")
    _require(gate.get("arm") == arm and gate.get("shard") in {"0", "1"}, "worker pre-import gate arm/shard drift")
    receipt = gate.get("owner_receipt")
    packet = gate.get("packet")
    _require(
        isinstance(receipt, Mapping)
        and receipt.get("sha256") == identity.get("owner_receipt_sha256")
        and isinstance(receipt.get("path"), str),
        "worker pre-import gate receipt drift",
    )
    _require(
        isinstance(packet, Mapping)
        and packet.get("sha256") == identity.get("packet_sha256")
        and isinstance(packet.get("path"), str),
        "worker pre-import gate packet drift",
    )
    assigned = gate.get("assigned_gpu")
    _require(isinstance(assigned, Mapping) and assigned.get("assigned_physical_gpu") == gate.get("shard"), "worker pre-import gate assigned GPU drift")
    _require(gate.get("checkpoint_identities") == identity.get("checkpoint_identities"), "worker pre-import gate checkpoint drift")
    _require(gate.get("c15_adapter_lineage") == identity.get("c15_adapter_lineage"), "worker pre-import gate adapter drift")
    _require(gate.get("simulator_identities") == identity.get("simulator_identities"), "worker pre-import gate simulator drift")
    _require(gate.get("tokenizer_identities") == identity.get("tokenizer_identities"), "worker pre-import gate tokenizer drift")
    _require(gate.get("code_hashes") == identity.get("code_hashes"), "worker pre-import gate code hash drift")
    _require(
        gate.get("external_provider_call_budget") == 0
        and gate.get("external_provider_calls") == 0
        and gate.get("provider_fallback") == 0,
        "worker pre-import gate provider budget drift",
    )
    return dict(gate)

def materialize_tasks(contract: HardValContract) -> dict[str, dict[str, Any]]:
    """Resolve exactly the frozen 176 tasks from source line references only."""

    tasks: dict[str, dict[str, Any]] = {}
    for skeleton in contract.skeleton:
        task_id = str(skeleton["task_id"])
        record = contract.source_rows.get(task_id)
        _require(record is not None, f"frozen task source missing: {task_id}")
        assert record is not None
        row = record["row"]
        _verify_skeleton_row(skeleton, contract.source_rows)
        tasks[task_id] = row
    _require(len(tasks) == PANEL_COUNT, "materialization did not yield exactly 176 canonical tasks")
    return tasks


def _resume_binding(identity: Mapping[str, Any], row: Mapping[str, Any], arm: str, gate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "episode_row_sha256": row["episode_row_sha256"],
        "checkpoint_arm": arm,
        "checkpoint_identity": identity["checkpoint_identities"][arm],
        "c15_adapter_lineage": identity["c15_adapter_lineage"],
        "implementation_commit": identity["implementation_commit"],
        "code_hashes": identity["code_hashes"],
        "freeze_sha256": identity["freeze_sha256"],
        "schedule_sha256": identity["schedule_sha256"],
        "owner_receipt_sha256": identity["owner_receipt_sha256"],
        "binding_id": identity["binding_id"],
        "config_sha256": identity["config_sha256"],
        "simulator_identities": identity["simulator_identities"],
        "run_root": identity["run_root"],
        "worker_pre_import_gate_sha256": gate["worker_pre_import_gate_sha256"],
    }


def _finite_score(value: Any, name: str) -> float:
    _require(
        not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value)),
        f"{name} is not a finite numeric reward fact",
    )
    return float(value)


def _trajectory_types() -> tuple[Any, Any, Any]:
    """Load the CPU-only trajectory schema only while handling episode evidence."""

    module = importlib.import_module("agentic_gov.schemas.trajectory")
    return module.AssistantAction, module.AssistantTurn, module.Trajectory


def _final_structured_action(trajectory: Any) -> str:
    assistant_action, assistant_turn, _ = _trajectory_types()
    turns = getattr(trajectory, "turns", None)
    _require(isinstance(turns, list), "trajectory has no turn sequence")
    assert isinstance(turns, list)
    final = next((turn for turn in reversed(turns) if isinstance(turn, assistant_turn)), None)
    action = getattr(final, "action", None)
    _require(isinstance(action, assistant_action), "missing or malformed final structured action")
    action_type = getattr(action, "action_type", None)
    _require(
        action_type in {"Ask_User", "Call_API", "Finish", "Escalate", "FinishWithRefusal"},
        "final structured action is unknown",
    )
    return str(action_type)


def validate_pair(pair: Mapping[str, Any], *, contract: HardValContract, identity: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Validate atomic pair facts against the persisted structured trajectory."""

    _require(pair.get("record_type") == "plan030_s1_hardval_atomic_pair", "pair record type drift")
    plain = dict(pair)
    saved_hash = plain.pop("pair_sha256", None)
    _require(saved_hash == _sha(_canonical(plain)), "pair SHA drift")
    detail = pair.get("detail")
    trajectory = pair.get("trajectory")
    _require(isinstance(detail, Mapping) and isinstance(trajectory, Mapping), "pair lacks atomic detail/trajectory")
    assert isinstance(detail, Mapping)
    assert isinstance(trajectory, Mapping)
    _require(pair.get("detail_sha256") == _sha(_canonical(dict(detail))), "pair detail SHA drift")
    _require(pair.get("trajectory_sha256") == _sha(_canonical(dict(trajectory))), "pair trajectory SHA drift")
    episode_id = detail.get("episode_id")
    row = contract.schedule_by_id.get(str(episode_id))
    _require(row is not None, "pair episode is outside frozen schedule")
    assert row is not None
    _require(row["checkpoint_arm"] == arm and detail.get("checkpoint_arm") == arm, "pair cross-arm evidence")
    _verify_schedule_row(row, contract.skeleton_by_id)
    for field in ("task_id", "prepared_candidate_id", "rollout_index", "expected_terminal_action", "trigger_family", "family_bucket", "validity"):
        _require(detail.get(field) == row.get(field), f"pair {field} drift")
    gate = detail.get("worker_pre_import_gate")
    _require(isinstance(gate, Mapping), "pair lacks worker pre-import gate")
    assert isinstance(gate, Mapping)
    validate_worker_pre_import_gate(gate, identity=identity, arm=arm)
    _require(
        detail.get("resume_binding") == _resume_binding(identity, row, arm, gate),
        "pair resume identity drift",
    )
    _require(detail.get("execution_identity_sha256") == _identity_sha(identity), "pair execution identity SHA drift")
    _require(detail.get("external_provider_calls") == 0 and type(detail.get("external_provider_calls")) is int, "pair external provider call drift")
    _require(detail.get("provider_fallback") == 0 and type(detail.get("provider_fallback")) is int, "pair provider fallback drift")
    required = {
        "task_type", "observed_terminal", "terminated_by", "final_structured_action_type", "family_id", "cluster_id",
        "strict_success", "hard_violation", "hard_violation_detail", "hard_violation_fields", "R_state", "R_terminal",
        "R_complete", "reward_components", "transcript_reference", "evidence_reference",
    }
    _require(required <= set(detail), "pair detail lacks scientific/governance fields")
    reported = detail.get("terminated_by")
    structured = detail.get("final_structured_action_type")
    components = detail.get("reward_components")
    reason = components.get("terminal_validity_reason") if isinstance(components, Mapping) else None
    _require(
        isinstance(reported, str)
        and reported
        in {
            "Finish",
            "Escalate",
            "FinishWithRefusal",
            "max_turns",
            "hard_violation",
            "divergent",
        }
        and (
            (
                reason in {"matched", "mismatched_legal_action"}
                and structured in {"Finish", "Escalate", "FinishWithRefusal"}
                and reported == structured == detail.get("observed_terminal")
            )
            or (
                reason == "unreliable_actual"
                and reported != structured
                and detail.get("observed_terminal")
                == (
                    structured
                    if structured in {"Finish", "Escalate", "FinishWithRefusal"}
                    else None
                )
            )
        ),
        "pair terminal evidence and formal validity reason disagree",
    )
    _require(isinstance(detail.get("strict_success"), bool), "pair strict_success is not bool")
    hard_detail = detail.get("hard_violation_detail")
    _require(
        isinstance(hard_detail, Mapping)
        and isinstance(hard_detail.get("hard_violation"), bool)
        and detail.get("hard_violation") == hard_detail.get("hard_violation"),
        "pair authoritative hard-violation evidence drift",
    )
    _require(trajectory.get("episode_id") == episode_id, "pair trajectory episode drift")
    _, _, trajectory_model = _trajectory_types()
    try:
        persisted = trajectory_model.model_validate(trajectory.get("trajectory"))
    except Exception as exc:
        raise HardValExecutorError("pair trajectory payload is malformed") from exc
    _require(
        persisted.task_id == row["task_id"]
        and persisted.actual_final_state is not None
        and _final_structured_action(persisted) == structured,
        "pair detail terminal fact does not bind persisted trajectory",
    )
    r_state = _finite_score(detail.get("R_state"), "R_state")
    r_terminal = _finite_score(detail.get("R_terminal"), "R_terminal")
    r_complete = _finite_score(detail.get("R_complete"), "R_complete")
    _require(r_complete == r_state * r_terminal, "pair Reward-v3 product invariant failed")
    if reason == "unreliable_actual":
        _require(
            r_terminal == 0.0 and detail.get("strict_success") is False,
            "unreliable terminal evidence must remain a failed evaluation",
        )
    _require(
        isinstance(components, Mapping)
        and components.get("R_state") == r_state
        and components.get("R_terminal") == r_terminal
        and components.get("R_complete") == r_complete,
        "pair reward component evidence drift",
    )
    return dict(detail)


def load_resumable_pairs(output_dir: Path, *, contract: HardValContract, identity: Mapping[str, Any], arm: str, allowed_ids: set[str]) -> dict[str, dict[str, Any]]:
    pair_dir = output_dir / "pairs"
    if not pair_dir.exists():
        return {}
    _require(pair_dir.is_dir(), "pair path is not a directory")
    loaded: dict[str, dict[str, Any]] = {}
    for path in sorted(pair_dir.iterdir()):
        _require(path.is_file() and path.suffix == ".json", "unrecognized persisted pair artifact")
        pair = _read_canonical_json(path, "persisted pair")
        detail = validate_pair(pair, contract=contract, identity=identity, arm=arm)
        episode_id = str(detail["episode_id"])
        _require(episode_id in allowed_ids, "persisted pair is outside worker shard")
        _require(path.name == f"{episode_id}.json" and episode_id not in loaded, "duplicate or wrongly named persisted pair")
        loaded[episode_id] = pair
    return loaded


def _pair_from_result(
    *,
    row: Mapping[str, Any],
    source_task: Mapping[str, Any],
    identity: Mapping[str, Any],
    arm: str,
    worker_gate: Mapping[str, Any],
    result: Any,
) -> dict[str, Any]:
    """Create rich atomic evidence from an official Reward-v3-scored result."""

    validate_worker_pre_import_gate(worker_gate, identity=identity, arm=arm)
    metadata = source_task.get("metadata") if isinstance(source_task, Mapping) else {}
    _require(isinstance(metadata, Mapping), "executed task metadata missing")
    assert isinstance(metadata, Mapping)
    breakdown = getattr(result, "reward_breakdown", None)
    _require(breakdown is not None, "official Reward-v3 breakdown was not attached")
    diagnostics = getattr(breakdown, "diagnostics", {})
    _require(isinstance(diagnostics, Mapping), "official Reward-v3 diagnostics missing")
    r_state = _finite_score(diagnostics.get("r_state"), "R_state")
    r_terminal = _finite_score(diagnostics.get("r_terminal"), "R_terminal")
    r_complete = _finite_score(getattr(breakdown, "r_complete", None), "R_complete")
    _require(r_complete == r_state * r_terminal, "Reward-v3 R_complete product invariant failed")
    terminal_validity_reason = diagnostics.get("terminal_validity_reason")
    _require(
        terminal_validity_reason
        in {"matched", "mismatched_legal_action", "unreliable_actual"},
        "formal Reward-v3 terminal evidence reason is unsupported",
    )
    terminated_by = getattr(result, "terminated_by", None)
    _require(
        terminated_by
        in {
            "Finish",
            "Escalate",
            "FinishWithRefusal",
            "max_turns",
            "hard_violation",
            "divergent",
        },
        "result termination missing or unknown",
    )
    trajectory_obj = getattr(result, "trajectory", None)
    structured = _final_structured_action(trajectory_obj)
    _require(
        (terminal_validity_reason in {"matched", "mismatched_legal_action"} and terminated_by == structured)
        or (terminal_validity_reason == "unreliable_actual" and terminated_by != structured),
        "reported termination and final structured action disagree with formal validity reason",
    )
    actual_final_state = getattr(result, "actual_final_state", None)
    _require(actual_final_state is not None, "result actual_final_state is missing")
    copy = getattr(trajectory_obj, "model_copy", None)
    _require(callable(copy), "result trajectory cannot persist actual_final_state")
    assert callable(copy)
    persisted_trajectory = copy(update={"actual_final_state": actual_final_state})
    dump = getattr(persisted_trajectory, "model_dump", None)
    _require(callable(dump), "persisted trajectory is not serializable")
    assert callable(dump)
    trajectory_payload = dump(mode="json")
    strict_success = getattr(breakdown, "success_strict", None)
    _require(isinstance(strict_success, bool), "official strict_success is not bool")
    if terminal_validity_reason == "unreliable_actual":
        _require(
            r_terminal == 0.0 and strict_success is False,
            "unreliable terminal evidence must be scored as failed",
        )
    hard_detail_obj = getattr(breakdown, "hard_violation_detail", None)
    hard_dump = getattr(hard_detail_obj, "model_dump", None)
    _require(callable(hard_dump), "official hard_violation_detail is missing")
    assert callable(hard_dump)
    hard_detail = hard_dump(mode="json")
    _require(
        isinstance(hard_detail, Mapping) and isinstance(hard_detail.get("hard_violation"), bool),
        "official hard_violation_detail is malformed",
    )
    hard = hard_detail["hard_violation"]
    _require(getattr(breakdown, "hard_violation", hard) == hard, "breakdown hard-violation drift")
    reward_components = {
        "R_state": r_state,
        "R_terminal": r_terminal,
        "R_complete": r_complete,
        "terminal_validity_reason": terminal_validity_reason,
    }
    detail = {
        "schema_version": 1,
        "record_type": "plan030_s1_hardval_detail",
        "episode_id": row["episode_id"],
        "task_id": row["task_id"],
        "prepared_candidate_id": row["prepared_candidate_id"],
        "rollout_index": row["rollout_index"],
        "checkpoint_arm": arm,
        "task_type": source_task.get("task_type"),
        "expected_terminal_action": row["expected_terminal_action"],
        "observed_terminal": (
            structured if structured in {"Finish", "Escalate", "FinishWithRefusal"} else None
        ),
        "terminated_by": terminated_by,
        "final_structured_action_type": structured,
        "trigger_family": row["trigger_family"],
        "family_bucket": row["family_bucket"],
        "validity": row["validity"],
        "family_id": metadata.get("family_id"),
        "cluster_id": metadata.get("family_id"),
        "strict_success": strict_success,
        "hard_violation": hard,
        "hard_violation_detail": dict(hard_detail),
        "hard_violation_fields": dict(hard_detail),
        "R_state": r_state,
        "R_terminal": r_terminal,
        "R_complete": r_complete,
        "reward_components": reward_components,
        "transcript_reference": f"pairs/{row['episode_id']}.json#trajectory",
        "evidence_reference": f"pairs/{row['episode_id']}.json#detail",
        "external_provider_calls": 0,
        "provider_fallback": 0,
        "execution_identity_sha256": _identity_sha(identity),
        "worker_pre_import_gate": dict(worker_gate),
        "resume_binding": _resume_binding(identity, row, arm, worker_gate),
    }
    trajectory = {"schema_version": 1, "record_type": "plan030_s1_hardval_trajectory", "episode_id": row["episode_id"], "execution_identity_sha256": _identity_sha(identity), "trajectory": trajectory_payload}
    pair = {"schema_version": 1, "record_type": "plan030_s1_hardval_atomic_pair", "detail": detail, "trajectory": trajectory}
    pair["detail_sha256"] = _sha(_canonical(detail))
    pair["trajectory_sha256"] = _sha(_canonical(trajectory))
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair


async def _real_executor_factory(tasks: Mapping[str, Mapping[str, Any]], *, agent_path: Path, episode_concurrency: int) -> tuple[Callable[[Mapping[str, Any]], Awaitable[Any]], Callable[[], Awaitable[None]]]:
    """The only lazy GPU seam; imports backend code after all worker gates."""

    # Dynamic imports are deliberately the sole model/GPU boundary.  This makes
    # host-preflight importable in CPU-only environments and stops static tooling
    # from importing optional runtime packages while checking this module.
    modules = {
        name: importlib.import_module(name)
        for name in (
            "phase3.data.convert_stream1_to_llamafactory",
            "agentic_gov.task_types.housing_fund",
            "agentic_gov.reward.config",
            "agentic_gov.reward.schemas",
            "agentic_gov.reward.v3_config_binding",
            "agentic_gov.runtime.episode_runner",
            "agentic_gov.runtime.frozen_simulator_backend",
            "agentic_gov.runtime.reward_glue",
            "agentic_gov.runtime.vllm_backend",
            "agentic_gov.sandbox",
            "agentic_gov.schemas.task",
            "agentic_gov.task_types.registry",
            "agentic_gov.verifier.nli",
        )
    }
    tools_string_for_task_type = modules["phase3.data.convert_stream1_to_llamafactory"].tools_string_for_task_type
    frozen_v2_bundle_sha256 = modules["agentic_gov.reward.config"].frozen_v2_bundle_sha256
    RewardConfig = modules["agentic_gov.reward.schemas"].RewardConfig
    binding_module = modules["agentic_gov.reward.v3_config_binding"]
    V3_REWARD_FORMULA_VERSION = binding_module.V3_REWARD_FORMULA_VERSION
    build_v3_config_binding = binding_module.build_v3_config_binding
    MultiTurnEpisodeRunner = modules["agentic_gov.runtime.episode_runner"].MultiTurnEpisodeRunner
    simulator_module = modules["agentic_gov.runtime.frozen_simulator_backend"]
    FrozenSimulatorBackend = simulator_module.FrozenSimulatorBackend
    SimulatorGenerationConfig = simulator_module.SimulatorGenerationConfig
    attach_reward_breakdown = modules["agentic_gov.runtime.reward_glue"].attach_reward_breakdown
    vllm_module = modules["agentic_gov.runtime.vllm_backend"]
    VllmAgentBackend = vllm_module.VllmAgentBackend
    VllmGenerationConfig = vllm_module.VllmGenerationConfig
    Sandbox = modules["agentic_gov.sandbox"].Sandbox
    CanonicalTask = modules["agentic_gov.schemas.task"].CanonicalTask
    TaskTypeRegistry = modules["agentic_gov.task_types.registry"].TaskTypeRegistry
    NliHit = modules["agentic_gov.verifier.nli"].NliHit

    class NoHit:
        def check(self, premise: str, hypotheses: Sequence[Any]) -> Sequence[Any]:
            del premise
            return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]

    agent = VllmAgentBackend(model_name_or_path=str(agent_path), lora_path=None, tokenizer_name_or_path=str(agent_path), normalize_tokenizer_metadata=False, generation_config=VllmGenerationConfig(temperature=1.0, top_p=0.95, max_tokens=1024), llm_kwargs={"gpu_memory_utilization": 0.45, "max_model_len": 8192})
    simulator = FrozenSimulatorBackend(model_name_or_path=SIMULATOR_BASE, lora_path=SIMULATOR_LORA, tokenizer_name_or_path=SIMULATOR_LORA, normalize_tokenizer_metadata=False, generation_config=SimulatorGenerationConfig(temperature=0.6, top_p=0.9, max_tokens=512), llm_kwargs={"gpu_memory_utilization": 0.30, "max_model_len": 8192})
    for backend in (agent, simulator):
        if episode_concurrency > 1:
            queue = backend.enable_request_batching(max_batch_size=episode_concurrency, max_wait_ms=8.0)
            await queue.start()
    config = RewardConfig(reward_formula_version=V3_REWARD_FORMULA_VERSION, nli_bundle_sha256=frozen_v2_bundle_sha256())
    binding = build_v3_config_binding(config, binding_id=BINDING_ID)
    _require(binding.config_sha256 == CONFIG_SHA256, "Reward-v3 config SHA drift")

    async def run_one(row: Mapping[str, Any]) -> Any:
        payload = tasks[str(row["task_id"])]
        task = CanonicalTask.model_validate(payload)
        bundle = TaskTypeRegistry.get(task.task_type)
        overrides = task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
        sandbox = Sandbox(task_id=task.task_id, db_init_state=task.db_init_state, policy_card=bundle.policy_card, api_specs=bundle.api_specs, tool_handlers=bundle.tool_handlers, policy_params=task.policy_params, sandbox_overrides=overrides)
        runner = MultiTurnEpisodeRunner(agent=agent, sandbox=sandbox, simulator=simulator, tools=json.loads(tools_string_for_task_type(task.task_type)), max_turns=15, initial_user_source="task_opening_message")
        result = await runner.run(task)
        attach_reward_breakdown(result, task, nli_checker=NoHit(), adjudicator=None, nli_bundle=None, config=config, v3_config_binding=binding, expected_v3_config_binding_id=BINDING_ID)
        return result

    async def close() -> None:
        for backend in (agent, simulator):
            closer = getattr(backend, "aclose_batch_queue", None)
            if callable(closer):
                await closer()

    return run_one, close


def run_worker(
    *,
    arm: str,
    agent_path: Path,
    output_dir: Path,
    identity_path: Path,
    shard: str,
    implementation_commit: str,
    owner_receipt_path: Path,
    owner_receipt_sha256: str,
    packet_path: Path,
    packet_sha256: str,
    assigned_gpu: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    episode_concurrency: int = 8,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
    gpu_runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
    measure: Callable[[Path], dict[str, Any]] = checkpoint_tree_identity,
    tokenizer_measure: Callable[[Path], dict[str, Any]] = validate_tokenizer_identity,
) -> dict[str, int]:
    """Run/resume one shard only after a fresh, complete pre-import gate."""

    _require(arm in ARMS and shard in {"0", "1"}, "worker arm or shard is invalid")
    _require(episode_concurrency >= 1, "episode_concurrency must be >= 1")
    contract = load_contract(data_dir)
    identity = _load_identity(identity_path, contract, arm=arm)
    expected_path = SFT_PATH if arm == "sft" else C15_PATH
    _require(str(agent_path) == expected_path, "worker agent path does not match frozen arm")
    gate = build_worker_pre_import_gate(
        contract=contract,
        identity=identity,
        arm=arm,
        shard=shard,
        assigned_gpu=assigned_gpu,
        implementation_commit=implementation_commit,
        owner_receipt_path=owner_receipt_path,
        owner_receipt_sha256=owner_receipt_sha256,
        packet_path=packet_path,
        packet_sha256=packet_sha256,
        git_runner=git_runner,
        gpu_runner=gpu_runner,
        measure=measure,
        tokenizer_measure=tokenizer_measure,
    )
    partition = partition_for_arm(contract, arm)
    allowed = set(partition[shard])
    existing = load_resumable_pairs(
        output_dir, contract=contract, identity=identity, arm=arm, allowed_ids=allowed
    )
    tasks = materialize_tasks(contract)

    async def execute() -> dict[str, int]:
        runner, close = await _real_executor_factory(
            tasks, agent_path=agent_path, episode_concurrency=episode_concurrency
        )
        pending = [
            row
            for row in contract.schedule
            if str(row["episode_id"]) in allowed and str(row["episode_id"]) not in existing
        ]
        written = 0
        write_lock = asyncio.Lock()

        async def run_one(row: Mapping[str, Any]) -> None:
            nonlocal written
            episode_id = str(row["episode_id"])
            _verify_schedule_row(row, contract.skeleton_by_id)
            _require(row["checkpoint_arm"] == arm, "worker encountered cross-arm schedule row")
            result = await runner(row)
            pair = _pair_from_result(
                row=row,
                source_task=tasks[str(row["task_id"])],
                identity=identity,
                arm=arm,
                worker_gate=gate,
                result=result,
            )
            validate_pair(pair, contract=contract, identity=identity, arm=arm)
            _atomic_json(output_dir / "pairs" / f"{episode_id}.json", pair)
            async with write_lock:
                written += 1

        try:
            if episode_concurrency == 1:
                for row in pending:
                    await run_one(row)
            else:
                semaphore = asyncio.Semaphore(episode_concurrency)

                async def bounded(row: Mapping[str, Any]) -> None:
                    async with semaphore:
                        await run_one(row)

                await asyncio.gather(*(bounded(row) for row in pending))
        finally:
            await close()
        return {"written": written, "resumed": len(existing), "scheduled": len(allowed), "rejected": 0}

    return asyncio.run(execute())

def merge_pairs(*, arm: str, shard0: Path, shard1: Path, merged_dir: Path, identity_path: Path, data_dir: Path = DEFAULT_DATA_DIR) -> int:
    """Require two exact 704 ledgers before atomically producing a 1408-row arm detail."""

    _require(arm in ARMS, "merge arm is invalid")
    contract = load_contract(data_dir)
    identity = _load_identity(identity_path, contract, arm=arm)
    partition = partition_for_arm(contract, arm)
    collected: dict[str, tuple[bytes, dict[str, Any]]] = {}
    for shard, directory in (("0", shard0), ("1", shard1)):
        allowed = set(partition[shard])
        loaded = load_resumable_pairs(directory, contract=contract, identity=identity, arm=arm, allowed_ids=allowed)
        _require(set(loaded) == allowed and len(loaded) == WORKER_EPISODES, f"merge shard {shard} is missing or has extra episodes")
        for episode_id, pair in loaded.items():
            raw = (directory / "pairs" / f"{episode_id}.json").read_bytes()
            if episode_id in collected:
                _require(collected[episode_id][0] == raw, f"merge conflicting byte content for {episode_id}")
            collected[episode_id] = (raw, pair)
    expected = {str(row["episode_id"]) for row in contract.schedule if row["checkpoint_arm"] == arm}
    _require(set(collected) == expected and len(collected) == EPISODES_PER_ARM, "merge arm ledger is incomplete or outside schedule")
    details: list[dict[str, Any]] = []
    for row in contract.schedule:
        episode_id = str(row["episode_id"])
        if row["checkpoint_arm"] != arm:
            continue
        raw, pair = collected[episode_id]
        target = merged_dir / "pairs" / f"{episode_id}.json"
        if target.exists():
            _require(target.read_bytes() == raw, f"merge target conflicting byte content for {episode_id}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        details.append(validate_pair(pair, contract=contract, identity=identity, arm=arm))
    detail_payload = b"".join(_canonical(detail) for detail in details)
    detail_path = merged_dir / "detail.jsonl"
    if detail_path.exists():
        _require(detail_path.read_bytes() == detail_payload, "merge detail output conflicts with existing ledger")
    else:
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".detail.", dir=detail_path.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(detail_payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, detail_path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    return len(details)


def run_host_preflight(
    output_dir: Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    sft_agent_path: Path,
    c15_agent_path: Path,
    implementation_commit: str,
    owner_receipt_path: Path,
    owner_receipt_sha256: str,
    packet_path: Path = DEFAULT_PACKET,
    packet_sha256: str,
    interpreter_sha256: str,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] = _run,
    gpu_inventory: Callable[[], dict[str, Any]] = inventory_gpus,
    measure: Callable[[Path], dict[str, Any]] = checkpoint_tree_identity,
    tokenizer_measure: Callable[[Path], dict[str, Any]] = validate_tokenizer_identity,
) -> dict[str, Any]:
    """Complete all CPU identity gates before any model/backend import is possible."""

    contract = load_contract(data_dir)
    _require(_is_sha(packet_sha256) and packet_path.is_file() and _sha_file(packet_path) == packet_sha256, "packet SHA drift or packet missing")
    verify_git_checkout(implementation_commit, runner=git_runner)
    receipt = validate_owner_receipt(
        owner_receipt_path,
        receipt_sha256=owner_receipt_sha256,
        contract=contract,
        implementation_commit=implementation_commit,
        packet_sha256=packet_sha256,
        interpreter_sha256=interpreter_sha256,
    )
    _require(str(sft_agent_path) == SFT_PATH and str(c15_agent_path) == C15_PATH, "served checkpoint paths do not match freeze")
    checkpoints = validate_checkpoint_identities(sft_path=sft_agent_path, c15_path=c15_agent_path, receipt=receipt, measure=measure)
    simulator = {
        "simulator_base": measure(Path(SIMULATOR_BASE)),
        "simulator_lora": measure(Path(SIMULATOR_LORA)),
    }
    _require(simulator["simulator_base"].get("tree_sha256") == SIMULATOR_BASE_TREE_SHA256, "simulator base tree drift")
    _require(simulator["simulator_lora"].get("tree_sha256") == SIMULATOR_LORA_TREE_SHA256, "simulator LoRA tree drift")
    tokenizers = {
        "sft": tokenizer_measure(sft_agent_path),
        "c15": tokenizer_measure(c15_agent_path),
        "simulator": tokenizer_measure(Path(SIMULATOR_LORA)),
    }
    _require(
        receipt.get("tokenizer_identities") == tokenizers,
        "owner receipt tokenizer identity drift",
    )
    gpu = gpu_inventory()
    identity = build_execution_identity(
        contract=contract,
        implementation_commit=implementation_commit,
        packet_sha256=packet_sha256,
        receipt_sha256=owner_receipt_sha256,
        receipt=receipt,
        checkpoints=checkpoints,
        gpu=gpu,
        run_root=output_dir,
        simulator=simulator,
        tokenizer_identities=tokenizers,
        interpreter_sha256=interpreter_sha256,
    )
    validate_execution_identity(identity, contract)
    partitions = {arm: {shard: list(ids) for shard, ids in partition_for_arm(contract, arm).items()} for arm in ARMS}
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "execution_identity.json", identity)
    _atomic_json(output_dir / "partition_manifest.json", {"schema_version": 1, "freeze_sha256": contract.freeze_sha256, "schedule_sha256": contract.schedule_sha256, "partitions": partitions, "counts": {"total": EPISODE_COUNT, "per_arm": EPISODES_PER_ARM, "per_shard": WORKER_EPISODES}})
    _atomic_json(output_dir / "preflight_report.json", {"schema_version": 1, "status": "PASS_READY_FOR_OWNER_AUTHORIZED_DUAL_CHECKPOINT_HARDVAL", "freeze_sha256": contract.freeze_sha256, "schedule_sha256": contract.schedule_sha256, "owner_receipt_sha256": owner_receipt_sha256, "implementation_commit": implementation_commit, "external_provider_calls": 0, "provider_fallback": 0})
    return identity


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("host-preflight", help="run all CPU gates before model loading")
    pre.add_argument("--output-dir", type=Path, required=True)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    pre.add_argument("--sft-agent-path", type=Path, required=True)
    pre.add_argument("--c15-agent-path", type=Path, required=True)
    pre.add_argument("--implementation-commit", required=True)
    pre.add_argument("--owner-receipt", type=Path, required=True)
    pre.add_argument("--owner-receipt-sha256", required=True)
    pre.add_argument("--packet-path", type=Path, default=DEFAULT_PACKET)
    pre.add_argument("--packet-sha256", required=True)
    pre.add_argument("--interpreter-sha256", required=True)
    worker = sub.add_parser("worker", help="run one exact 704-episode arm shard")
    worker.add_argument("--arm", choices=ARMS, required=True)
    worker.add_argument("--agent-path", type=Path, required=True)
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--identity", type=Path, required=True)
    worker.add_argument("--shard", choices=("0", "1"), required=True)
    worker.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    worker.add_argument("--episode-concurrency", type=int, default=8)
    worker.add_argument("--implementation-commit", required=True)
    worker.add_argument("--owner-receipt", type=Path, required=True)
    worker.add_argument("--owner-receipt-sha256", required=True)
    worker.add_argument("--packet-path", type=Path, required=True)
    worker.add_argument("--packet-sha256", required=True)
    worker.add_argument("--assigned-gpu", choices=("0", "1"), required=True)
    merge = sub.add_parser("merge-pairs", help="merge two exact arm shards")
    merge.add_argument("--arm", choices=ARMS, required=True)
    merge.add_argument("--shard0", type=Path, required=True)
    merge.add_argument("--shard1", type=Path, required=True)
    merge.add_argument("--merged-dir", type=Path, required=True)
    merge.add_argument("--identity", type=Path, required=True)
    merge.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    if args.command == "host-preflight":
        identity = run_host_preflight(
            args.output_dir, data_dir=args.data_dir, sft_agent_path=args.sft_agent_path,
            c15_agent_path=args.c15_agent_path, implementation_commit=args.implementation_commit,
            owner_receipt_path=args.owner_receipt, owner_receipt_sha256=args.owner_receipt_sha256,
            packet_path=args.packet_path, packet_sha256=args.packet_sha256,
            interpreter_sha256=args.interpreter_sha256,
        )
        print(json.dumps({"status": "PASS", "identity_status": identity["status"]}, sort_keys=True))
        return 0
    if args.command == "worker":
        print(json.dumps(
            run_worker(
                arm=args.arm, agent_path=args.agent_path, output_dir=args.output_dir,
                identity_path=args.identity, shard=args.shard, data_dir=args.data_dir,
                episode_concurrency=args.episode_concurrency,
                implementation_commit=args.implementation_commit,
                owner_receipt_path=args.owner_receipt,
                owner_receipt_sha256=args.owner_receipt_sha256,
                packet_path=args.packet_path, packet_sha256=args.packet_sha256,
                assigned_gpu=args.assigned_gpu,
            ),
            sort_keys=True,
        ))
        return 0
    if args.command == "merge-pairs":
        count = merge_pairs(arm=args.arm, shard0=args.shard0, shard1=args.shard1, merged_dir=args.merged_dir, identity_path=args.identity, data_dir=args.data_dir)
        print(json.dumps({"merged_pairs": count}, sort_keys=True))
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
