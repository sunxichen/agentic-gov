"""Shared CPU-safe helpers for Plan 030 P3-T8 train/eval drivers.

No CUDA, model load, SFT, K8, provider, or network at import time.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    ART_TRAIN_SFT_BATCH_SIZE,
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    C15_MERGED_AGENT_PATH,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_PACKET_DIR,
    EPISODE_CEILING_NORMAL,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_ROW_COUNT,
    PROGRAM_ID,
    REPO_ROOT,
    SURFACE_DIAGNOSTIC_LABEL,
    TRAINING_SAMPLE_ORDER_ALGORITHM,
    TRAINING_SAMPLE_ORDER_SEED,
    P3T6Error,
    canonical,
    file_sha256,
    is_sha256,
    read_json,
    read_jsonl,
    require,
    sha256_bytes,
    tree_sha256,
    write_json,
    write_jsonl,
)
from phase6.plan030_p3_t6_executor import (
    DEFAULT_EVIDENCE_HASHES,
    REQUIRED_PACKET_DIGEST_RELS,
    assert_gpu_idle,
    cpu_preflight,
    load_expected_packet_digests,
    packet_sha256,
    verify_packet_data_digests,
)

# Re-export T6 primitives under T8 names for driver clarity.
__all__ = [
    "ART_TRAIN_SFT_BATCH_SIZE",
    "ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS",
    "ART_TRAIN_SFT_OPTIMIZER_STEPS",
    "C15_LINEAGE_LORA_ALPHA",
    "C15_LINEAGE_LORA_RANK",
    "C15_MERGED_AGENT_PATH",
    "CHECKPOINT_PATCHED",
    "CHECKPOINT_START",
    "DEFAULT_DATA_DIR",
    "DEFAULT_EVIDENCE_DIR",
    "DEFAULT_EVIDENCE_HASHES",
    "DEFAULT_PACKET_DIR",
    "DEFAULT_T8_EVIDENCE_DIR",
    "EPISODE_CEILING_NORMAL",
    "EVAL_WALL_CLOCK_HOURS_MAX",
    "LEARNING_RATE",
    "LEARNING_RATE_MAX",
    "LORA_RESOLUTION_RULE",
    "NUM_EPOCHS",
    "OWNER_APPROVAL_ENV",
    "OWNER_LAUNCH_ENV",
    "PATCH_ROW_COUNT",
    "PROGRAM_ID",
    "REPO_ROOT",
    "REQUIRED_PACKET_DIGEST_RELS",
    "SCHEDULE_MANIFEST_FILES",
    "SURFACE_DIAGNOSTIC_LABEL",
    "T8_PROGRAM_ID",
    "T8_TASK_ID",
    "T9_EPISODE_REQUIRED_FIELDS",
    "TOTAL_WALL_CLOCK_HOURS_MAX",
    "TRAINING_SAMPLE_ORDER_ALGORITHM",
    "TRAINING_SAMPLE_ORDER_SEED",
    "TRAIN_WALL_CLOCK_HOURS_MAX",
    "P3T8Error",
    "WallClockGuard",
    "assert_gpu_idle",
    "canonical",
    "cpu_preflight",
    "file_sha256",
    "is_sha256",
    "load_expected_packet_digests",
    "packet_sha256",
    "read_json",
    "read_jsonl",
    "require",
    "resolve_lora_rank_alpha",
    "sha256_bytes",
    "tree_sha256",
    "validate_t9_episode_record",
    "verify_packet_data_digests",
    "write_json",
    "write_jsonl",
]

T8_TASK_ID = "P3-T8"
T8_PROGRAM_ID = "plan030_p3_t8_driver_v1"
DEFAULT_T8_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_t8_driver_evidence"

OWNER_APPROVAL_ENV = "PLAN030_P3_GPUA_OWNER_APPROVAL"
OWNER_LAUNCH_ENV = "PLAN030_P3_GPUA_LAUNCH_APPROVAL"

TRAIN_WALL_CLOCK_HOURS_MAX = 1.5
EVAL_WALL_CLOCK_HOURS_MAX = 4.0
TOTAL_WALL_CLOCK_HOURS_MAX = 5.5

# C15 lineage LoRA geometry (SFT path qwen3_4b_lora_r128 + ART Phase6ModelConfig +
# historical adapter_config.json in phase6 evidence: r=128, lora_alpha=64).
C15_LINEAGE_LORA_RANK = 128
C15_LINEAGE_LORA_ALPHA = 64
LORA_RESOLUTION_RULE = "MATCH_C15_LINEAGE_OR_OWNER_PIN"

# Frozen schedule_manifest.json "files" keys → relative schedule paths.
SCHEDULE_MANIFEST_FILES: dict[str, str] = {
    "c15_fwrp_probe": "schedules/c15_fwrp_probe_k8_schedule.jsonl",
    "c15_fwrp_hardval": "schedules/c15_fwrp_hardval_k8_schedule.jsonl",
    "c15_fwrp_surface": "schedules/c15_fwrp_surface_k8_schedule.jsonl",
    "c15_fwrp_absent": "schedules/c15_fwrp_absent_k8_schedule.jsonl",
    "c15_hardval": "schedules/c15_hardval_k8_schedule.jsonl",
    "c15_surface": "schedules/c15_surface_k8_schedule.jsonl",
    "c15_absent": "schedules/c15_absent_k8_schedule.jsonl",
}

# Fields plan030_p3_t6_report.py needs for D-P3-6 / T9 mechanical gate, plus joins.
T9_EPISODE_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "program",
    "episode_id",
    "checkpoint_arm",
    "panel",
    "task_id",
    "sample_index",
    "k",
    "episode_seed_sha256",
    "strict_success",
    "terminal_match",
    "disclosure_success",
    "mandatory_disclosure_success",
    "format_ok",
    "hard_violation",
    "turns",
    "failed_calls",
    "semantic_family_id",
    "training_stratum_id",
    "governed_role",
    "measurement_label",
    "expected_terminal",
    "observed_terminal",
    "may_enter_gradient",
)


class P3T8Error(P3T6Error):
    """Fail-closed driver error for P3-T8."""


class WallClockGuard:
    """Fail-closed wall-clock self-enforcement (monotonic)."""

    def __init__(
        self,
        *,
        label: str,
        hours_max: float,
        parent: WallClockGuard | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        if hours_max <= 0:
            raise P3T8Error(f"{label}: hours_max must be positive")
        self.label = label
        self.hours_max = float(hours_max)
        self.parent = parent
        self._clock = clock
        self.started = float(self._clock())
        self.aborted = False

    def elapsed_hours(self) -> float:
        return (float(self._clock()) - self.started) / 3600.0

    def remaining_hours(self) -> float:
        return self.hours_max - self.elapsed_hours()

    def check(self, *, at: str) -> None:
        if self.parent is not None:
            self.parent.check(at=f"{self.label}/{at}")
        elapsed = self.elapsed_hours()
        if elapsed >= self.hours_max:
            self.aborted = True
            raise P3T8Error(
                f"wall-clock exceeded for {self.label} at {at}: {elapsed:.6f}h >= {self.hours_max}h"
            )

    def snapshot(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "hours_max": self.hours_max,
            "elapsed_hours": self.elapsed_hours(),
            "remaining_hours": self.remaining_hours(),
            "aborted": self.aborted,
        }


def resolve_lora_rank_alpha(
    *,
    lora_config: Mapping[str, Any],
    receipt: Mapping[str, Any] | None = None,
    adapter_config_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve LoRA rank/alpha under MATCH_C15_LINEAGE_OR_OWNER_PIN.

    Order:
    1. Owner receipt training.lora_rank / lora_alpha (ints)
    2. On-disk adapter_config.json at the C15 lineage path (if provided and valid)
    3. Documented C15 lineage pin (rank=128, alpha=64)

    If the frozen config still carries the symbolic slot and no resolution source
    can pin integers, fail closed (should not happen once lineage pin is active).
    """
    hp_raw = lora_config.get("hyperparameters")
    require(isinstance(hp_raw, Mapping), "lora_training_config.hyperparameters required")
    assert isinstance(hp_raw, Mapping)
    hp = dict(hp_raw)
    raw_rank = hp.get("lora_rank")
    raw_alpha = hp.get("lora_alpha")

    source = "frozen_config_numeric"
    rank: int | None = raw_rank if isinstance(raw_rank, int) else None
    alpha: int | None = raw_alpha if isinstance(raw_alpha, int) else None

    if receipt is not None:
        training_raw = receipt.get("training")
        if isinstance(training_raw, Mapping):
            tr = dict(training_raw)
            if isinstance(tr.get("lora_rank"), int) and isinstance(tr.get("lora_alpha"), int):
                rank = int(tr["lora_rank"])
                alpha = int(tr["lora_alpha"])
                source = "owner_receipt.training"

    if (rank is None or alpha is None) and adapter_config_path is not None:
        path = Path(adapter_config_path)
        if path.is_file() and not path.is_symlink():
            cfg = read_json(path)
            if isinstance(cfg.get("r"), int) and isinstance(cfg.get("lora_alpha"), int):
                rank = int(cfg["r"])
                alpha = int(cfg["lora_alpha"])
                source = f"adapter_config:{path.as_posix()}"

    if rank is None or alpha is None:
        # Lineage pin: C15 descends from qwen3_4b_lora_r128 + ART Phase6ModelConfig
        # (lora_rank=128, lora_alpha=64). Historical adapter_config.json in phase6
        # evidence confirms r=128, lora_alpha=64.
        if raw_rank == LORA_RESOLUTION_RULE or raw_alpha == LORA_RESOLUTION_RULE:
            rank = C15_LINEAGE_LORA_RANK
            alpha = C15_LINEAGE_LORA_ALPHA
            source = "c15_lineage_pin_r128_a64"
        else:
            raise P3T8Error(
                "LoRA rank/alpha unresolvable: frozen config is not numeric and "
                "no owner pin / adapter_config / lineage slot available"
            )

    require(isinstance(rank, int) and rank > 0, f"invalid lora_rank: {rank!r}")
    require(isinstance(alpha, int) and alpha > 0, f"invalid lora_alpha: {alpha!r}")
    return {
        "lora_rank": rank,
        "lora_alpha": alpha,
        "resolution_rule": LORA_RESOLUTION_RULE,
        "resolution_source": source,
        "c15_lineage_defaults": {
            "lora_rank": C15_LINEAGE_LORA_RANK,
            "lora_alpha": C15_LINEAGE_LORA_ALPHA,
        },
    }


def validate_t9_episode_record(record: Mapping[str, Any]) -> None:
    missing = [f for f in T9_EPISODE_REQUIRED_FIELDS if f not in record]
    require(not missing, f"T9 episode record missing fields: {missing}")
    require(record.get("schema_version") == 1, "episode schema_version must be 1")
    require(isinstance(record.get("strict_success"), bool), "strict_success must be bool")
    require(isinstance(record.get("terminal_match"), bool), "terminal_match must be bool")
    require(isinstance(record.get("disclosure_success"), bool), "disclosure_success must be bool")
    require(
        isinstance(record.get("mandatory_disclosure_success"), bool),
        "mandatory_disclosure_success must be bool",
    )
    require(isinstance(record.get("format_ok"), bool), "format_ok must be bool")
    require(isinstance(record.get("hard_violation"), bool), "hard_violation must be bool")
    require(isinstance(record.get("turns"), int) and int(record["turns"]) >= 0, "turns")
    require(
        isinstance(record.get("failed_calls"), int) and int(record["failed_calls"]) >= 0,
        "failed_calls",
    )
    require(record.get("k") == 8, "k must be 8")
    require(record.get("may_enter_gradient") is False, "eval episodes must not enter gradient")
    require(is_sha256(record.get("episode_seed_sha256")), "episode_seed_sha256")
    require(record.get("checkpoint_arm") in {CHECKPOINT_START, CHECKPOINT_PATCHED}, "arm")


def load_schedule_manifest(data_dir: Path) -> dict[str, Any]:
    return read_json(Path(data_dir) / "schedule_manifest.json")


def load_all_schedules(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load the seven frozen schedules exactly; fail closed on count/arm drift."""
    data_dir = Path(data_dir)
    manifest = load_schedule_manifest(data_dir)
    files_raw = manifest.get("files")
    require(isinstance(files_raw, Mapping), "schedule_manifest.files required")
    assert isinstance(files_raw, Mapping)
    require(set(files_raw) == set(SCHEDULE_MANIFEST_FILES), "schedule_manifest files key drift")
    out: dict[str, list[dict[str, Any]]] = {}
    for key, rel in SCHEDULE_MANIFEST_FILES.items():
        require(files_raw.get(key) == rel, f"schedule_manifest path drift for {key}")
        path = data_dir / rel
        rows = read_jsonl(path)
        out[key] = rows
    # Exact counts from frozen contract.
    require(len(out["c15_fwrp_probe"]) == 256, "probe count drift")
    require(len(out["c15_fwrp_hardval"]) == 1408, "fwrp hardval count drift")
    require(len(out["c15_fwrp_surface"]) == 96, "fwrp surface count drift")
    require(len(out["c15_fwrp_absent"]) == 128, "fwrp absent count drift")
    require(len(out["c15_hardval"]) == 1408, "c15 hardval count drift")
    require(len(out["c15_surface"]) == 96, "c15 surface count drift")
    require(len(out["c15_absent"]) == 128, "c15 absent count drift")
    total = sum(len(v) for v in out.values())
    require(total == EPISODE_CEILING_NORMAL, f"episode ceiling drift: {total}")
    require(manifest.get("new_episode_ceiling") == EPISODE_CEILING_NORMAL, "manifest ceiling")
    require(manifest.get("probe_c15_reuse") is True, "probe must be REUSE (no C15 probe schedule)")
    require("c15_probe" not in out, "C15 probe schedule must not exist under reuse")
    for row in out["c15_fwrp_surface"] + out["c15_surface"]:
        require(
            row.get("measurement_label") == SURFACE_DIAGNOSTIC_LABEL,
            "surface diagnostic label mandatory",
        )
    return out


def require_owner_gates(*, cpu_dry_run: bool, require_launch: bool = False) -> None:
    if cpu_dry_run:
        return
    import os

    if os.environ.get(OWNER_APPROVAL_ENV) != "1":
        raise P3T8Error(f"REFUSING: {OWNER_APPROVAL_ENV} must be 1 for live execution")
    if require_launch and os.environ.get(OWNER_LAUNCH_ENV) != "1":
        raise P3T8Error(f"REFUSING: {OWNER_LAUNCH_ENV} must be 1 for launch pipeline")


def ensure_empty_run_root(run_root: Path, *, allow_existing_empty: bool = False) -> Path:
    run_root = Path(run_root)
    require(str(run_root).startswith("/"), "run_root must be absolute")
    if run_root.exists():
        require(run_root.is_dir() and not run_root.is_symlink(), "run_root must be a directory")
        if allow_existing_empty:
            residual = [p for p in run_root.iterdir() if not p.name.startswith(".")]
            require(not residual, f"run_root not empty for resume: {run_root}")
        else:
            raise P3T8Error(f"run_root already exists (no overwrite): {run_root}")
    else:
        run_root.mkdir(parents=True, mode=0o700)
    return run_root


def write_evidence_hashes(evidence_dir: Path, files: Mapping[str, str]) -> str:
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    return write_json(evidence_dir / "hashes.json", {"files": dict(files)})
