"""Shared CPU-only helpers for Plan 030 P3-T6 packet construction.

No CUDA, model load, SFT, K8, GRPO, provider, or eval execution.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Upstream frozen pins (file SHA-256 of accepted sources).
T3_ACCEPTED_TRAJECTORIES_SHA256 = "57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814"
T3_REQUEST_FREEZE_SHA256 = "1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6"
T3_GENERATION_MANIFEST_SHA256 = "8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908"
T4_FREEZE_SHA256 = "52ce279b002826c06c4dd790f52b4dca602baa6add2982dd4421d9233de97072"
T4_MEMBERSHIP_SHA256 = "0f0d862481a797a1f0cf37461634489d92c23fc043f3747a57968c0ccbcc32dd"
# Nested old-SFT main referenced by all 144 T4 retention membership rows.
# Gitignored (phase2/releases/*) so exact-commit deploy must transfer + pin-verify.
RETENTION_NESTED_SOURCE_REL = (
    "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl"
)
RETENTION_NESTED_SOURCE_SHA256 = (
    "14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724"
)
RETENTION_NESTED_SOURCE_SIZE_BYTES = 62081946
T5C_ACCEPTED_TASK_FREEZE_SHA256 = "61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912"
T5C_K8_SCHEDULE_FREEZE_SHA256 = "1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087"
T5C_STYLE_POLICY_IDENTITY = "e42dd3658bb9274a0c61521b2622984135b07d4ec9c2af48144d54aae1803897"
P2_CLOSURE_SHA256 = "266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77"
P2_CORRECTED_LIVE_POLICY_IDENTITY = (
    "fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16"
)
P2_PROBE_SCHEDULE_SHA256 = "df4e53de510d6d9b79e85b43bf4c773ebf4ad41116d1e62311a2b9ef7494af99"
P2_PROBE_FREEZE_SHA256 = "62d76f657f3978e0cd9abcfb3d3e87475478e170f1dccc7cf28207f28e56e08c"
HARD_VAL_PRIME_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"
S1_SCHEDULE_SHA256 = "cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45"
REWARD_BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"
REWARD_CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"

C15_RUN_NAME = "c0c15_0724_084538"
C15_CHECKPOINT = "0015"
C15_CHECKPOINT_CONTENT_SHA256 = "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
C15_MERGED_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
)
C15_MERGED_AGENT_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
C15_SERVED_MERGED_TREE_SHA256 = "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
SIMULATOR_BASE = "/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B"
SIMULATOR_LORA = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
FIXED_INTERPRETER = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"

FWR_ROW_COUNT = 144
RETENTION_ROW_COUNT = 144
PATCH_ROW_COUNT = 288
LEARNING_RATE = 5e-6
LEARNING_RATE_MAX = 5e-6
NUM_EPOCHS = 1
# Owner-bound ART native TrainableModel.train_sft pin (P3-T8): exact batch 2,
# one epoch, no gradient accumulation ⇒ 288/2 = 144 optimizer steps.
ART_TRAIN_SFT_BATCH_SIZE = 2
ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS = 1
ART_TRAIN_SFT_OPTIMIZER_STEPS = PATCH_ROW_COUNT // ART_TRAIN_SFT_BATCH_SIZE  # 144
K = 8

PROBE_TASKS = 32
PROBE_EPISODES = PROBE_TASKS * K  # 256
HARDVAL_TASKS = 176
HARDVAL_EPISODES = HARDVAL_TASKS * K  # 1408
SURFACE_TASKS = 12
SURFACE_EPISODES = SURFACE_TASKS * K  # 96
ABSENT_TASKS = 16
ABSENT_EPISODES = ABSENT_TASKS * K  # 128

C15_FWRP_ARM_EPISODES = (
    PROBE_EPISODES + HARDVAL_EPISODES + SURFACE_EPISODES + ABSENT_EPISODES
)  # 1888
C15_REFRESH_EPISODES_NORMAL = HARDVAL_EPISODES + SURFACE_EPISODES + ABSENT_EPISODES  # 1632
EPISODE_CEILING_NORMAL = C15_FWRP_ARM_EPISODES + C15_REFRESH_EPISODES_NORMAL  # 3520
EPISODE_CEILING_MAX = EPISODE_CEILING_NORMAL + PROBE_EPISODES  # 3776

SURFACE_DIAGNOSTIC_LABEL = "WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT"
CHECKPOINT_START = "C15"
CHECKPOINT_PATCHED = "C15-FWRP"
CHECKPOINT_CANARY = "C20-FWRP"
CHECKPOINT_EXTENSION = "C25-FWRP"

TRAINING_SAMPLE_ORDER_SEED = "PLAN030_P3_T6_TRAINING_ORDER_V1"
TRAINING_SAMPLE_ORDER_ALGORITHM = "stable_source_order_fwr_then_retention_v1"
SCHEDULE_SEED = 20260730
PROGRAM_ID = "plan030_p3_t6_packet_v1"
TASK_ID = "P3-T6"
FREEZE_ID = "plan030-p3-t6-gpua-fwrp-packet-v1"

DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_t6_packet_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_t6_evidence"
DEFAULT_PACKET_DIR = REPO_ROOT / "phase6/cuda-packets/PLAN030-P3-GPUA-FWRP"

T3_DIR = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1"
T4_DIR = REPO_ROOT / "phase6/data/plan030_p3_retention_v1"
T5C_DIR = REPO_ROOT / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1"
P2_PROBE_DIR = REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1"
HARD_VAL_PRIME_DIR = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime"
S1_HARDVAL_DIR = REPO_ROOT / "phase6/data/plan030_s1_hardval_eval"
P2_CLOSURE_PATH = (
    REPO_ROOT / "phase6/artifacts/plan030_p2_corrected_execution_evidence/P2_branch_b_closure.json"
)
CONTRACT_DIR = REPO_ROOT / "phase6/data/plan030_p3_contract_v1"

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


class P3T6Error(RuntimeError):
    """Fail-closed construction or validation error for P3-T6."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise P3T6Error(message)


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def is_commit(value: Any) -> bool:
    return isinstance(value, str) and bool(_COMMIT.fullmatch(value))


def canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), f"required regular file missing: {path}")
    return sha256_bytes(path.read_bytes())


def verify_retention_nested_source(*, repo_root: Path | None = None) -> dict[str, Any]:
    """Fail closed unless the gitignored nested retention source matches the pin.

    All 144 T4 retention rows re-resolve into this single whole-file pin. Missing,
    symlinked, size-drifted, or digest-drifted sources must block before train.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / RETENTION_NESTED_SOURCE_REL
    require(
        path.exists() and path.is_file() and not path.is_symlink(),
        f"retention nested source missing: {RETENTION_NESTED_SOURCE_REL}",
    )
    size = path.stat().st_size
    require(
        size == RETENTION_NESTED_SOURCE_SIZE_BYTES,
        (
            "retention nested source size drift: "
            f"expected {RETENTION_NESTED_SOURCE_SIZE_BYTES}, got {size}"
        ),
    )
    actual = file_sha256(path)
    require(
        actual == RETENTION_NESTED_SOURCE_SHA256,
        (
            "retention nested source digest drift: "
            f"expected {RETENTION_NESTED_SOURCE_SHA256}, got {actual}"
        ),
    )
    return {
        "status": "RETENTION_NESTED_SOURCE_PIN_MATCH",
        "path": RETENTION_NESTED_SOURCE_REL,
        "sha256": actual,
        "size_bytes": size,
        "gitignored": True,
    }


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(dict(value))
    path.write_bytes(payload)
    return sha256_bytes(payload)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"JSON object required: {path}")
    assert isinstance(value, dict)
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        item = json.loads(line)
        require(
            isinstance(item, dict) and canonical(item) == line,
            f"noncanonical JSONL {path}:{number}",
        )
        rows.append(item)
    return rows


def relative_to_repo(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def tree_sha256(root: Path) -> str:
    """Deterministic tree digest: sorted relpath NUL file-sha LF."""
    require(root.is_dir() and not root.is_symlink(), f"tree root missing: {root}")
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            entries.append(f"{rel}\0{file_sha256(path)}\n")
    return sha256_bytes("".join(entries).encode("utf-8"))


def episode_seed_sha256(
    *,
    program: str,
    arm: str,
    panel: str,
    task_id: str,
    sample_index: int,
    schedule_seed: int,
) -> str:
    material = (
        f"{program}|{arm}|{panel}|{task_id}|{sample_index}|{schedule_seed}|plan030-p3-t6-k8-v1"
    )
    return sha256_bytes(material.encode("utf-8"))


def pin_file(path: Path, expected: str, label: str) -> str:
    actual = file_sha256(path)
    require(actual == expected, f"{label} hash drift: expected {expected}, got {actual}")
    return actual


# Code-identity status labels (Rule 2). Canonical definitions live in
# plan030_receipt_binding; re-exported here for report/common consumers.
CODE_IDENTITY_BY_MANIFEST = "CODE_IDENTITY_BY_MANIFEST"
CODE_IDENTITY_BY_CLEAN_GIT = "CODE_IDENTITY_BY_CLEAN_GIT"
CODE_IDENTITY_UNVERIFIED = "CODE_IDENTITY_UNVERIFIED"
