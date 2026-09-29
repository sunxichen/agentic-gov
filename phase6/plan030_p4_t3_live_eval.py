"""P4-T3 live eval handoff: 8 schedules / 4288 episodes, formal-26 as hardval slice.

CPU-safe at import. Live vLLM path imports heavy deps only after receipt+env+runtime gates.
Live execution is an exact 2-GPU parallel two-arm design (P4-T4): the parent stays
CUDA/model-load free, spawns one subprocess worker per arm (C15 -> physical GPU 0,
C15-FWRP2 -> physical GPU 1), fail-closes on any worker failure, and only promotes
validated staging into the canonical 8-file order after both arms pass.
Panel-level episode concurrency inside each worker: first episode serial, then
ThreadPoolExecutor (default 8).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol, cast

from phase6.plan030_p4_t3_eval_driver import (
    load_executable_schedules,
    load_formal_reporting_subset,
)
from phase6.plan030_p4_t3_live_train import (
    DEFAULT_EPISODE_CONCURRENCY,
    assert_run_root_bound_to_receipt,
    composition_sha256,
    is_sha256,
    load_freeze,
    require_live_env_gates,
    validate_live_receipt,
)
from phase6.plan030_p4_t3_packet import (
    ARMS,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    EXECUTABLE_SCHEDULE_KEYS,
    FORMAL_HELDOUT_ESCALATE_V2_TASKS,
    FORMAL_HELDOUT_EXECUTION_MODE,
    PER_ARM_EPISODES,
    PROGRAM_ID,
    REPO_ROOT,
    STALE_FORMAL_SCHEDULE_NAMES,
    SURFACE_DIAGNOSTIC_LABEL,
    T9_EPISODE_REQUIRED_FIELDS,
    TASK_ID,
    TWO_ARM_EPISODES,
    P4T3Error,
    canonical,
    file_sha256,
    read_json,
    read_jsonl,
    require,
    sha256_bytes,
    write_json,
    write_jsonl,
)
from phase6.plan030_p4_t3_task_catalog import (
    UNIQUE_EVAL_TASKS,
    assert_catalog_covers_schedules,
    build_probe48_reuse_invalidation,
    build_task_catalog_for_schedules,
)

SCHEMA_VERSION = 1
LIVE_EVAL_PROGRAM = "plan030_p4_t3_live_eval_v1"
EVAL_WALL_CLOCK_HOURS_MAX = 4.0

EpisodeBackend = Callable[[Mapping[str, Any]], Mapping[str, Any]]
_LIVE_EVAL_BACKEND_FACTORY: Callable[..., EpisodeBackend] | None = None
_EVAL_RUNTIME_GATE_IMPL: Callable[..., dict[str, Any]] | None = None
_IDENTITY_BUNDLE_IMPL: Callable[..., dict[str, Any]] | None = None
C15_MERGED_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
)

# ---------------------------------------------------------------------------
# P4-T4 exact 2-GPU parallel two-arm execution constants (deterministic)
# ---------------------------------------------------------------------------

DUAL_GPU_EXECUTION_MODE = "DUAL_GPU_PARALLEL_TWO_ARM_V1"
ARM_PHYSICAL_GPU_MAP: dict[str, int] = {CHECKPOINT_START: 0, CHECKPOINT_PATCHED: 1}
ARM_TAGS: dict[str, str] = {CHECKPOINT_START: "c15", CHECKPOINT_PATCHED: "c15_fwrp2"}
ARM_SCHEDULE_KEYS: dict[str, tuple[str, ...]] = {
    CHECKPOINT_START: ("c15_probe48", "c15_hardval", "c15_absdel32", "c15_surface"),
    CHECKPOINT_PATCHED: (
        "c15_fwrp2_probe48",
        "c15_fwrp2_hardval",
        "c15_fwrp2_absdel32",
        "c15_fwrp2_surface",
    ),
}
SCHEDULE_KEY_ARM: dict[str, str] = {
    key: arm for arm, keys in ARM_SCHEDULE_KEYS.items() for key in keys
}
ATTEMPT1_FORBIDDEN_TREE = "f45e493601ab0845c1ab5ae531cbab3978935bf703e5643fbb9eb33408a2084c"
# ZMQ/IPC unix socket paths must stay below the 108-byte sun_path limit.
UNIX_SOCKET_PATH_MAX = 107
WORKER_TMPDIR_LEN_MAX = 40


class ArmWorkerHandle(Protocol):
    """Minimal async handle for one arm worker (subprocess or test fake)."""

    def poll(self) -> int | None: ...

    def wait(self) -> int: ...

    def terminate(self) -> None: ...


ArmWorkerRunner = Callable[[Mapping[str, Any]], ArmWorkerHandle]
_ARM_WORKER_RUNNER_IMPL: ArmWorkerRunner | None = None
_ARM_EXECUTOR_IMPL: Callable[..., None] | None = None


def set_arm_worker_runner_impl(fn: ArmWorkerRunner | None) -> None:
    """Test-only: inject a fake arm worker subprocess runner."""
    global _ARM_WORKER_RUNNER_IMPL
    _ARM_WORKER_RUNNER_IMPL = fn


def set_arm_executor_impl(fn: Callable[..., None] | None) -> None:
    """Test-only: inject a fake per-arm runtime executor (no CUDA/model load)."""
    global _ARM_EXECUTOR_IMPL
    _ARM_EXECUTOR_IMPL = fn


_GIT_HEAD_RESOLVER: Callable[[], str] | None = None


def set_git_head_resolver(fn: Callable[[], str] | None) -> None:
    """Test-only: inject implementation-commit (git HEAD) resolver."""
    global _GIT_HEAD_RESOLVER
    _GIT_HEAD_RESOLVER = fn


def resolve_implementation_commit() -> str:
    """Exact implementation commit = actual git HEAD of this checkout (40-hex)."""
    if _GIT_HEAD_RESOLVER is not None:
        head = str(_GIT_HEAD_RESOLVER())
    else:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    require(
        len(head) == 40 and all(c in "0123456789abcdef" for c in head),
        f"git HEAD is not exact 40-hex: {head!r}",
    )
    return head


def set_live_eval_backend_factory(fn: Callable[..., EpisodeBackend] | None) -> None:
    """Test-only override of the default live backend factory."""
    global _LIVE_EVAL_BACKEND_FACTORY
    _LIVE_EVAL_BACKEND_FACTORY = fn


def set_eval_runtime_gate_impl(fn: Callable[..., dict[str, Any]] | None) -> None:
    """Test-only: inject eval runtime identity gate."""
    global _EVAL_RUNTIME_GATE_IMPL
    _EVAL_RUNTIME_GATE_IMPL = fn


def set_identity_bundle_impl(fn: Callable[..., dict[str, Any]] | None) -> None:
    """Test-only: inject identity bundle binder."""
    global _IDENTITY_BUNDLE_IMPL
    _IDENTITY_BUNDLE_IMPL = fn


def resolve_episode_concurrency(receipt: Mapping[str, Any] | None) -> int:
    """Owner-pinned episode concurrency; default 8."""
    if receipt is None:
        return DEFAULT_EPISODE_CONCURRENCY
    raw = receipt.get("episode_concurrency")
    if raw is None and isinstance(receipt.get("eval"), Mapping):
        eval_block = receipt["eval"]
        assert isinstance(eval_block, Mapping)
        raw = eval_block.get("episode_concurrency")
    if raw is None:
        return DEFAULT_EPISODE_CONCURRENCY
    require(
        isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1,
        f"episode_concurrency must be int >= 1, got {raw!r}",
    )
    return int(raw)


def gate_eval_runtime_identity(
    receipt: Mapping[str, Any],
    *,
    train_checkpoint_dir: Path | None,
    train_checkpoint_tree_sha256: str | None,
    merged_path: Path | None,
    merged_tree_sha256: str | None,
    c15_merged_path: Path,
) -> dict[str, Any]:
    """Runtime identity before any heavy open_runtime / model action (eval phase)."""
    if _EVAL_RUNTIME_GATE_IMPL is not None:
        return dict(
            _EVAL_RUNTIME_GATE_IMPL(
                receipt=receipt,
                phase="eval",
                train_checkpoint_dir=train_checkpoint_dir,
                train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
                merged_path=merged_path,
                merged_tree_sha256=merged_tree_sha256,
                c15_merged_path=c15_merged_path,
            )
        )
    from phase6.plan030_p3_t8_runtime_identity import gate_runtime_before_phase

    runtime_gate = gate_runtime_before_phase(receipt=receipt, phase="eval")

    identity: dict[str, Any]
    if _IDENTITY_BUNDLE_IMPL is not None:
        identity = dict(
            _IDENTITY_BUNDLE_IMPL(
                receipt=receipt,
                train_checkpoint_dir=train_checkpoint_dir,
                train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
                merged_path=merged_path,
                merged_tree_sha256=merged_tree_sha256,
                c15_merged_path=c15_merged_path,
            )
        )
    else:
        # File-only exact checks + P3 bind_identity_bundle when adapter tree present.
        identity = _bind_p4_eval_identity(
            receipt=receipt,
            train_checkpoint_dir=train_checkpoint_dir,
            train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
            merged_path=merged_path,
            merged_tree_sha256=merged_tree_sha256,
            c15_merged_path=c15_merged_path,
        )
    return {
        "status": "EVAL_RUNTIME_GATE_PASS",
        "runtime_gate": runtime_gate,
        "identity_bundle": identity,
    }


def _bind_p4_eval_identity(
    *,
    receipt: Mapping[str, Any],
    train_checkpoint_dir: Path | None,
    train_checkpoint_tree_sha256: str | None,
    merged_path: Path | None,
    merged_tree_sha256: str | None,
    c15_merged_path: Path,
) -> dict[str, Any]:
    """Exact file-only identity binding for P4 (C15 + adapter + merged C15-FWRP2)."""
    from phase6.plan030_p3_t8_live_eval_factory import bind_identity_bundle

    require(
        train_checkpoint_tree_sha256 is not None and is_sha256(train_checkpoint_tree_sha256),
        "adapter tree",
    )
    require(merged_path is not None, "merged path")
    require(merged_tree_sha256 is not None and is_sha256(merged_tree_sha256), "merged tree")
    assert train_checkpoint_tree_sha256 is not None
    assert merged_path is not None and merged_tree_sha256 is not None
    adapter_dir = (
        Path(train_checkpoint_dir) if train_checkpoint_dir is not None else Path("/nonexistent")
    )
    # When adapter dir absent (rare), bind_identity_bundle would fail; require dir for live.
    require(adapter_dir.is_dir(), f"adapter dir required for identity bind: {adapter_dir}")
    bound = bind_identity_bundle(
        receipt=receipt,
        train_checkpoint_dir=adapter_dir,
        train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
        c15_merged_path=Path(c15_merged_path),
        c15_fwrp_merged_path=Path(merged_path),
        c15_fwrp_merged_tree_sha256=merged_tree_sha256,
    )
    require(isinstance(bound, dict), "identity bundle must be dict")
    return dict(bound)


def build_default_p4_live_eval_backend(
    *,
    catalog: Mapping[str, Mapping[str, Any]],
    c15_merged_path: Path,
    c15_fwrp2_merged_path: Path,
    c15_fwrp2_merged_tree_sha256: str,
    train_adapter_tree_sha256: str | None = None,
    episode_concurrency: int = DEFAULT_EPISODE_CONCURRENCY,
    require_cuda: bool = True,
) -> tuple[EpisodeBackend, dict[str, Any], Callable[[], None]]:
    """Lazy default vLLM dual-arm backend for P4 (C15 + C15-FWRP2 merged, enable_lora=false).

    TEST-ONLY COMPATIBILITY SEAM: unreachable in production. The production live
    path is the dual-GPU parallel two-arm orchestration (run_dual_gpu_eval);
    this serial single-process factory is retained only for injected-backend
    tests. Reuses P3 low-level ``_open_runtime_for_agent`` /
    ``outcome_from_episode_result`` only. Task payloads come exclusively from
    the P4 catalog (all scheduled IDs).
    """
    import threading

    from phase6.plan030_p3_t6_common import tree_sha256
    from phase6.plan030_p3_t8_live_eval_factory import (
        _open_runtime_for_agent,
        outcome_from_episode_result,
    )

    c15_path = Path(c15_merged_path)
    fwrp2_path = Path(c15_fwrp2_merged_path)
    require(c15_path.is_dir(), f"C15 merged base missing: {c15_path}")
    require(fwrp2_path.is_dir(), f"C15-FWRP2 merged missing: {fwrp2_path}")
    require(fwrp2_path.name == "C15-FWRP2", "merged leaf must be C15-FWRP2")
    actual_merged = tree_sha256(fwrp2_path)
    require(
        actual_merged == c15_fwrp2_merged_tree_sha256,
        f"merged tree drift: expected {c15_fwrp2_merged_tree_sha256}, got {actual_merged}",
    )
    require(len(catalog) == UNIQUE_EVAL_TASKS, f"catalog must be {UNIQUE_EVAL_TASKS} unique tasks")
    sample = next(iter(catalog.values()))
    require(isinstance(sample, Mapping), "catalog payload must be mapping")

    if require_cuda:
        import importlib.util

        require(importlib.util.find_spec("torch") is not None, "torch unavailable")
        import torch

        require(torch.cuda.is_available(), "CUDA unavailable for live K8")

    arm_lock = threading.Lock()
    state: dict[str, Any] = {"arm": None, "run": None, "close": None}

    def close_all() -> None:
        closer = state.get("close")
        if callable(closer):
            closer()
        state["arm"] = None
        state["run"] = None
        state["close"] = None

    def ensure_arm(arm: str) -> Callable[[Mapping[str, Any]], Any]:
        require(arm in {CHECKPOINT_START, CHECKPOINT_PATCHED}, f"bad arm: {arm}")
        with arm_lock:
            existing = state.get("run")
            if state.get("arm") == arm and callable(existing):
                return cast(Callable[[Mapping[str, Any]], Any], existing)
            close_all()
            agent_path = fwrp2_path if arm == CHECKPOINT_PATCHED else c15_path
            opened_run, opened_close, _serving = _open_runtime_for_agent(
                tasks=catalog,
                agent_model_path=agent_path,
                agent_lora_path=None,  # merged-form both arms
                episode_concurrency=episode_concurrency,
            )
            typed_run: Callable[[Mapping[str, Any]], Any] = opened_run
            state["arm"] = arm
            state["run"] = typed_run
            state["close"] = opened_close
            return typed_run

    def backend(row: Mapping[str, Any]) -> dict[str, Any]:
        require(row.get("k") == 8, "k must be 8")
        require(row.get("may_enter_gradient") is False, "eval gradient leak")
        require(is_sha256(row.get("episode_seed_sha256")), "episode_seed")
        require(str(row["task_id"]) in catalog, f"task not in catalog: {row['task_id']}")
        arm = str(row["checkpoint_arm"])
        require(arm in {CHECKPOINT_START, CHECKPOINT_PATCHED}, f"bad arm: {arm}")
        require(arm != "C15-FWRP", "no C15-FWRP arm")
        run_fn = ensure_arm(arm)
        result = run_fn(row)
        out = outcome_from_episode_result(result, schedule_row=row)
        require(isinstance(out, dict), "outcome mapping")
        typed_out: dict[str, Any] = out
        return typed_out

    meta = {
        "factory": "plan030_p4_t3_live_eval.build_default_p4_live_eval_backend",
        "test_only_compatibility_seam": True,
        "task_count": len(catalog),
        "unique_eval_tasks": UNIQUE_EVAL_TASKS,
        "c15_merged_path": str(c15_path),
        "c15_fwrp2_merged_path": str(fwrp2_path),
        "c15_fwrp2_merged_tree_sha256": c15_fwrp2_merged_tree_sha256,
        "train_adapter_tree_sha256": train_adapter_tree_sha256,
        "episode_concurrency": episode_concurrency,
        "serving_form": "merged_bf16_enable_lora_false_both_arms",
        "arms": [CHECKPOINT_START, CHECKPOINT_PATCHED],
        "k8_live_wiring": True,
    }
    return backend, meta, close_all


def synthetic_outcome_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    seed = str(row["episode_seed_sha256"])
    nibble = int(seed[:2], 16)
    strict = (nibble % 8) >= 5
    format_ok = nibble != 0x13
    hard = nibble == 0x7F
    return {
        "strict_success": strict and format_ok and not hard,
        "disclosure_success": strict,
        "mandatory_disclosure_success": strict,
        "format_ok": format_ok,
        "hard_violation": hard,
        "turns": 4 + (nibble % 5),
        "failed_calls": 0 if format_ok else 1,
        "observed_terminal": row.get("expected_terminal") if strict else "Escalate",
        "terminal_match": strict,
        "cpu_dry_run": True,
    }


def build_t9_episode_record(
    schedule_row: Mapping[str, Any],
    *,
    outcome: Mapping[str, Any],
) -> dict[str, Any]:
    require(schedule_row.get("may_enter_gradient") is False, "eval row entered gradient")
    require(schedule_row.get("k") == 8, "k must be 8")
    require(schedule_row.get("program") == PROGRAM_ID, "schedule program must be P4-T3")
    require(is_sha256(schedule_row.get("episode_seed_sha256")), "episode_seed")
    observed = outcome.get("observed_terminal")
    expected = schedule_row.get("expected_terminal")
    terminal_match = bool(outcome.get("terminal_match", observed == expected))
    record: dict[str, Any] = {
        "schema_version": 1,
        "program": PROGRAM_ID,
        "task_id_driver": TASK_ID,
        "episode_id": schedule_row["episode_id"],
        "checkpoint_arm": schedule_row["checkpoint_arm"],
        "panel": schedule_row["panel"],
        "task_id": schedule_row["task_id"],
        "sample_index": schedule_row["sample_index"],
        "task_index": schedule_row.get("task_index"),
        "k": 8,
        "episode_seed_sha256": schedule_row["episode_seed_sha256"],
        "schedule_seed": schedule_row.get("schedule_seed"),
        "strict_success": bool(outcome["strict_success"]),
        "terminal_match": terminal_match,
        "disclosure_success": bool(outcome["disclosure_success"]),
        "mandatory_disclosure_success": bool(outcome["mandatory_disclosure_success"]),
        "format_ok": bool(outcome["format_ok"]),
        "hard_violation": bool(outcome["hard_violation"]),
        "turns": int(outcome["turns"]),
        "failed_calls": int(outcome["failed_calls"]),
        "semantic_family_id": schedule_row.get("semantic_family_id"),
        "training_stratum_id": schedule_row.get("training_stratum_id"),
        "governed_role": schedule_row.get("governed_role"),
        "measurement_label": schedule_row.get("measurement_label"),
        "expected_terminal": expected,
        "observed_terminal": observed,
        "may_enter_gradient": False,
        "episode_row_sha256": schedule_row.get("episode_row_sha256"),
        "task_binding_sha256": schedule_row.get("task_binding_sha256"),
        "cpu_dry_run": bool(outcome.get("cpu_dry_run", False)),
    }
    require(record["program"] != "plan030_p3_t6_packet_v1", "P3 program contamination")
    require(record["checkpoint_arm"] in {CHECKPOINT_START, CHECKPOINT_PATCHED}, "arm set")
    require(record["checkpoint_arm"] != "C15-FWRP", "no C15-FWRP arm label")
    if schedule_row.get("panel") == "surface_diagnostic_12":
        require(
            record["measurement_label"] == SURFACE_DIAGNOSTIC_LABEL,
            "surface label",
        )
    for field in T9_EPISODE_REQUIRED_FIELDS:
        require(field in record, f"T9 field missing: {field}")
    record["record_sha256"] = sha256_bytes(canonical(record))
    return record


def _run_schedule_subset(
    *,
    keys: Sequence[str],
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    backend: EpisodeBackend,
    out_root: Path,
    episode_concurrency: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Execute the given schedule keys in frozen order; panel-level concurrency.

    Within each panel: first episode runs serially (runtime init), then remaining
    episodes via ThreadPoolExecutor up to episode_concurrency. Output order matches
    the frozen schedule exactly.
    """
    require(episode_concurrency >= 1, "episode_concurrency must be >= 1")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    per_key: dict[str, int] = {}
    for key in keys:
        rows = list(schedules[key])
        n = len(rows)
        panel_records: list[dict[str, Any] | None] = [None] * n

        def _one(index: int, row: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
            outcome = backend(row)
            return index, build_t9_episode_record(row, outcome=outcome)

        if episode_concurrency == 1 or n <= 1:
            for index, row in enumerate(rows):
                idx, record = _one(index, row)
                panel_records[idx] = record
        else:
            # First episode serial so concurrent workers never race model construction.
            idx0, rec0 = _one(0, rows[0])
            panel_records[idx0] = rec0
            if n > 1:
                workers = min(episode_concurrency, n - 1)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_one, i, row) for i, row in enumerate(rows[1:], start=1)]
                    for fut in as_completed(futures):
                        idx, record = fut.result()
                        panel_records[idx] = record

        require(all(r is not None for r in panel_records), f"{key}: missing concurrent record")
        ordered = [r for r in panel_records if r is not None]
        for row, rec in zip(rows, ordered, strict=True):
            require(rec["episode_id"] == row["episode_id"], f"{key}: order drift")
        per_key[key] = len(ordered)
        all_records.extend(ordered)
        write_jsonl(out_root / f"{key}_episodes.jsonl", ordered)
        write_json(
            out_root / f"{key}_panel_manifest.json",
            {
                "schedule_key": key,
                "episode_count": len(ordered),
                "episode_concurrency": episode_concurrency,
            },
        )
    return all_records, per_key


def run_arm_schedules(
    *,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    backend: EpisodeBackend,
    out_root: Path,
    episode_concurrency: int,
) -> dict[str, Any]:
    """Worker-side execution of exactly one arm's frozen schedule subset."""
    keys = tuple(schedules.keys())
    require(bool(keys), "arm schedule subset must be non-empty")
    for key in keys:
        require(key in SCHEDULE_KEY_ARM, f"unknown schedule key: {key}")
    arms = {SCHEDULE_KEY_ARM[key] for key in keys}
    require(len(arms) == 1, f"arm worker schedules must be single-arm: {sorted(arms)}")
    all_records, per_key = _run_schedule_subset(
        keys=keys,
        schedules=schedules,
        backend=backend,
        out_root=out_root,
        episode_concurrency=episode_concurrency,
    )
    ids = [r["episode_id"] for r in all_records]
    require(len(ids) == len(set(ids)), "duplicate episode_id in arm subset")
    return {
        "arm": next(iter(arms)),
        "total": len(all_records),
        "per_schedule": per_key,
        "records": all_records,
        "episode_concurrency": episode_concurrency,
    }


def run_all_schedules(
    *,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    backend: EpisodeBackend,
    eval_root: Path,
    episode_concurrency: int = DEFAULT_EPISODE_CONCURRENCY,
) -> dict[str, Any]:
    """Execute all 8 schedules; panel-level concurrency with exact frozen order.

    Within each panel: first episode runs serially (runtime init), then remaining
    episodes via ThreadPoolExecutor up to episode_concurrency. Output order matches
    the frozen schedule exactly (4288 unique).
    """
    require(episode_concurrency >= 1, "episode_concurrency must be >= 1")
    eval_root = Path(eval_root)
    eval_root.mkdir(parents=True, exist_ok=True)
    all_records, per_key = _run_schedule_subset(
        keys=EXECUTABLE_SCHEDULE_KEYS,
        schedules=schedules,
        backend=backend,
        out_root=eval_root,
        episode_concurrency=episode_concurrency,
    )

    ids = [r["episode_id"] for r in all_records]
    require(len(ids) == TWO_ARM_EPISODES, f"episode count {len(ids)} != 4288")
    require(len(ids) == len(set(ids)), "duplicate episode_id")
    require(sum(per_key.values()) == TWO_ARM_EPISODES, "per-key sum")
    for arm in ARMS:
        prefix = ARM_TAGS[arm]
        arm_n = sum(per_key[f"{prefix}_{p}"] for p in ("probe48", "hardval", "absdel32", "surface"))
        require(arm_n == PER_ARM_EPISODES, f"{arm} count")
    return {
        "total": len(all_records),
        "per_schedule": per_key,
        "records": all_records,
        "unique_episode_ids": len(set(ids)),
        "episode_concurrency": episode_concurrency,
    }


# ---------------------------------------------------------------------------
# P4-T4 dual-GPU parallel two-arm machinery
# ---------------------------------------------------------------------------


def assert_worker_tmpdir_safe(tmpdir: str) -> None:
    """Short per-worker TMPDIR so ZMQ/IPC unix sockets stay under sun_path limit."""
    require(bool(tmpdir), "worker TMPDIR required (short, per-worker)")
    require(os.path.isabs(tmpdir), f"worker TMPDIR must be absolute: {tmpdir!r}")
    require(
        len(tmpdir) <= WORKER_TMPDIR_LEN_MAX,
        f"worker TMPDIR too long ({len(tmpdir)} > {WORKER_TMPDIR_LEN_MAX}); "
        "ZMQ unix socket paths would exceed the 108-byte limit",
    )
    probe = os.path.join(tmpdir, "z", "s" * 60 + ".sock")
    require(
        len(probe) <= UNIX_SOCKET_PATH_MAX,
        f"worker TMPDIR socket probe {len(probe)} > {UNIX_SOCKET_PATH_MAX}: {tmpdir!r}",
    )


def validate_dualgpu_eval_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze_contract_sha256: str,
    composition_sha256_value: str,
    run_root: Path,
    episode_concurrency: int,
    train_checkpoint_tree_sha256: str | None = None,
    merged_tree_sha256: str | None = None,
    train_report_path: Path | None = None,
    merge_report_path: Path | None = None,
    expected_implementation_commit: str,
) -> dict[str, Any]:
    """Exact dual-GPU eval/finalize receipt gate (fail-closed before any worker spawn)."""
    validate_live_receipt(
        receipt,
        freeze_contract_sha256=freeze_contract_sha256,
        composition_sha256_value=composition_sha256_value,
    )
    run_root = Path(run_root)
    require(str(receipt.get("run_root")) == str(run_root), "dual-GPU receipt run_root mismatch")
    require(receipt.get("eval_finalize_only") is True, "scope must be eval/finalize only")
    require(receipt.get("continuation_authorized") is True, "continuation not authorized")
    require(receipt.get("fresh_retraining_authorized") is False, "retraining must be forbidden")
    require(receipt.get("retrain_authorized") is not True, "retrain must not be authorized")
    require(receipt.get("fresh_remerge_authorized") is False, "remerge must be forbidden")
    require(receipt.get("remerge_authorized") is not True, "remerge must not be authorized")
    require(receipt.get("attempt1_output_admitted") is False, "attempt1 must stay unadmitted")
    require(
        receipt.get("attempt1_checkpoint_reuse_authorized") is not True,
        "attempt1 checkpoint reuse forbidden",
    )
    require(
        receipt.get("episode_concurrency") == episode_concurrency,
        "top-level episode_concurrency mismatch",
    )
    eval_block = receipt.get("eval")
    require(isinstance(eval_block, Mapping), "receipt eval block required")
    assert isinstance(eval_block, Mapping)
    require(
        eval_block.get("execution_mode") == DUAL_GPU_EXECUTION_MODE,
        "eval execution_mode must be dual-GPU parallel two-arm",
    )
    require(
        eval_block.get("arm_physical_gpu_mapping") == dict(ARM_PHYSICAL_GPU_MAP),
        "arm→physical GPU mapping must be exactly C15→0, C15-FWRP2→1",
    )
    require(eval_block.get("arms") == list(ARMS), "eval arms must be C15 + C15-FWRP2")
    require(eval_block.get("gpu_count") == 2, "dual-GPU eval requires exactly 2 GPUs")
    require(
        eval_block.get("single_card_execution") is not True,
        "single-card execution requires an owner-visible exception and is not this receipt",
    )
    plan = eval_block.get("two_card_utilization_plan")
    require(
        isinstance(plan, str) and bool(plan.strip()),
        "two-card utilization plan statement required",
    )
    require(
        eval_block.get("episode_concurrency") == episode_concurrency,
        "eval episode_concurrency mismatch",
    )
    require(eval_block.get("per_arm_episodes") == PER_ARM_EPISODES, "per-arm 2144")
    require(eval_block.get("two_arm_episodes") == TWO_ARM_EPISODES, "two-arm 4288")
    require(
        eval_block.get("executable_schedules") == len(EXECUTABLE_SCHEDULE_KEYS),
        "8 executable schedules",
    )

    train_admitted = receipt.get("admitted_train_output")
    require(isinstance(train_admitted, Mapping), "admitted_train_output required")
    assert isinstance(train_admitted, Mapping)
    require(str(train_admitted.get("run_root")) == str(run_root), "admitted train run_root")
    train_tree = train_admitted.get("checkpoint_tree_sha256")
    require(is_sha256(train_tree), "admitted train tree sha")
    require(train_tree != ATTEMPT1_FORBIDDEN_TREE, "attempt1 tree remains forbidden")
    if train_checkpoint_tree_sha256 is not None:
        require(
            train_tree == train_checkpoint_tree_sha256,
            "admitted train tree != live adapter tree",
        )
    train_original = train_admitted.get("original_train_receipt_sha256")
    require(is_sha256(train_original), "admitted original train receipt sha")
    require(
        receipt.get("continuation_from_train_receipt_sha256") == train_original,
        "top-level original train receipt mismatch",
    )
    require(
        is_sha256(train_admitted.get("train_driver_report_file_sha256")),
        "admitted train report file sha",
    )
    require(
        is_sha256(train_admitted.get("train_driver_report_self_sha256")),
        "admitted train report self sha",
    )
    if train_report_path is not None:
        path = Path(train_report_path)
        require(path.is_file(), f"admitted train report missing: {path}")
        require(
            file_sha256(path) == train_admitted["train_driver_report_file_sha256"],
            "admitted train report file sha mismatch",
        )
        train_report = read_json(path)
        require(
            train_report.get("report_sha256") == train_admitted["train_driver_report_self_sha256"],
            "admitted train report self-hash mismatch",
        )

    merge_admitted = receipt.get("admitted_merge_output")
    require(isinstance(merge_admitted, Mapping), "admitted_merge_output required")
    assert isinstance(merge_admitted, Mapping)
    require(str(merge_admitted.get("run_root")) == str(run_root), "admitted merge run_root")
    merged_tree = merge_admitted.get("merged_tree_sha256")
    require(is_sha256(merged_tree), "admitted merged tree sha")
    if merged_tree_sha256 is not None:
        require(merged_tree == merged_tree_sha256, "admitted merged tree != live merged tree")
    merge_receipt = merge_admitted.get("merge_receipt_sha256")
    require(is_sha256(merge_receipt), "admitted merge receipt sha")
    require(
        receipt.get("continuation_from_merge_receipt_sha256") == merge_receipt,
        "top-level middle merge receipt mismatch",
    )
    require(
        merge_receipt != train_original,
        "merge receipt must differ from original train receipt",
    )
    require(
        is_sha256(merge_admitted.get("merge_report_file_sha256")),
        "admitted merge report file sha",
    )
    require(
        is_sha256(merge_admitted.get("merge_report_self_sha256")),
        "admitted merge report self sha",
    )
    if merge_report_path is not None:
        path = Path(merge_report_path)
        require(path.is_file(), f"admitted merge report missing: {path}")
        require(
            file_sha256(path) == merge_admitted["merge_report_file_sha256"],
            "admitted merge report file sha mismatch",
        )
        merge_report = read_json(path)
        require(
            merge_report.get("report_sha256") == merge_admitted["merge_report_self_sha256"],
            "admitted merge report self-hash mismatch",
        )
    commit = receipt.get("implementation_commit")
    require(
        isinstance(commit, str)
        and len(commit) == 40
        and all(c in "0123456789abcdef" for c in commit),
        "implementation_commit must be exact 40-hex",
    )
    require(
        isinstance(expected_implementation_commit, str)
        and len(expected_implementation_commit) == 40
        and all(c in "0123456789abcdef" for c in expected_implementation_commit),
        "expected_implementation_commit must be exact 40-hex (mandatory)",
    )
    require(
        commit == expected_implementation_commit,
        "implementation_commit mismatch vs actual checkout HEAD",
    )
    wall_clock = receipt.get("eval_wall_clock_hours_max")
    require(
        isinstance(wall_clock, (int, float))
        and not isinstance(wall_clock, bool)
        and float(wall_clock) == EVAL_WALL_CLOCK_HOURS_MAX,
        f"eval_wall_clock_hours_max must be exactly {EVAL_WALL_CLOCK_HOURS_MAX}",
    )
    return {
        "status": "RECEIPT_VALID_FOR_DUAL_GPU_PARALLEL_EVAL",
        "execution_mode": DUAL_GPU_EXECUTION_MODE,
        "arm_physical_gpu_mapping": dict(ARM_PHYSICAL_GPU_MAP),
        "episode_concurrency": episode_concurrency,
        "original_train_receipt_sha256": train_original,
        "merge_receipt_sha256": merge_receipt,
        "implementation_commit": commit,
        "eval_wall_clock_hours_max": EVAL_WALL_CLOCK_HOURS_MAX,
        "retrain": False,
        "remerge": False,
    }


def assert_fresh_eval_destination(
    *,
    eval_root: Path,
    run_root: Path,
    quarantine_existing: bool = False,
) -> dict[str, Any]:
    """Fail-closed freshness preflight for the canonical eval destination.

    Runs before ANY eval-root write. The quarantined partial C15 probe48 panel
    (384 rows, owner shutdown) must never be mixed into a fresh formal run.
    Default: require fresh/empty. Explicit quarantine-before-start moves the
    ENTIRE prior eval directory atomically (single rename) and additively under
    run_root/quarantine/ with a collision-safe manifest covering every preserved
    file (prior gates, logs, and unknown files included).
    """
    eval_root = Path(eval_root)
    if not eval_root.exists():
        return {
            "status": "FRESH_EMPTY_EVAL_DESTINATION",
            "leftover_count": 0,
            "quarantine_executed": False,
        }
    require(
        eval_root.is_dir() and not eval_root.is_symlink(),
        f"eval destination is not a regular directory: {eval_root}",
    )
    names = sorted(p.name for p in eval_root.iterdir())
    if not names:
        return {
            "status": "FRESH_EMPTY_EVAL_DESTINATION",
            "leftover_count": 0,
            "quarantine_executed": False,
        }
    require(
        quarantine_existing,
        "canonical eval destination is not fresh/empty; refusing to mix prior partial "
        f"panels into a fresh formal run ({len(names)} top-level entrant(s): {names}). "
        "Explicit quarantine-before-start required.",
    )
    quarantine_root = Path(run_root) / "quarantine"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    nonce = time.time_ns()
    qroot = quarantine_root / f"pre_start_eval_leftovers_{nonce}"
    while qroot.exists():
        nonce += 1
        qroot = quarantine_root / f"pre_start_eval_leftovers_{nonce}"
    qroot.mkdir()
    moved = qroot / "eval"
    shutil.move(str(eval_root), str(moved))
    entries: list[dict[str, Any]] = []
    for path in sorted(f for f in moved.rglob("*") if f.is_file()):
        entry: dict[str, Any] = {
            "relpath": path.relative_to(moved).as_posix(),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
        if path.name.endswith("_episodes.jsonl"):
            entry["rows"] = len(path.read_bytes().splitlines())
        entries.append(entry)
    manifest = {
        "status": "QUARANTINE_BEFORE_START_EXECUTED",
        "reason": (
            "entire prior eval directory moved atomically/additively before fresh "
            "formal run; all gates/logs/unknown files preserved; never mixed"
        ),
        "moved_from": str(eval_root),
        "moved_to": str(moved),
        "entries": entries,
        "file_count": len(entries),
    }
    write_json(qroot / "quarantine_manifest.json", manifest)
    return {
        "status": "QUARANTINE_BEFORE_START_EXECUTED",
        "leftover_count": len(names),
        "file_count": len(entries),
        "quarantine_executed": True,
        "quarantine_dir": str(qroot),
    }


def build_worker_specs(
    *,
    eval_root: Path,
    staging_root: Path,
    data_dir: Path,
    run_root: Path,
    receipt_path: Path,
    receipt_sha256: str,
    merged_path: Path,
    merged_tree_sha256: str,
    c15_merged_path: Path,
    train_checkpoint_dir: Path | None,
    train_checkpoint_tree_sha256: str | None,
    episode_concurrency: int,
    expected_implementation_commit: str,
    worker_tmp_root: str = "/tmp",
    base_env: Mapping[str, str] | None = None,
    python_bin: str | None = None,
) -> list[dict[str, Any]]:
    """Deterministic per-arm worker specs (C15→GPU0 first, C15-FWRP2→GPU1 second)."""
    require(is_sha256(receipt_sha256), "receipt_sha256 must be 64-hex for worker binding")
    require(
        len(expected_implementation_commit) == 40
        and all(c in "0123456789abcdef" for c in expected_implementation_commit),
        "expected_implementation_commit must be exact 40-hex",
    )
    specs: list[dict[str, Any]] = []
    for arm in ARMS:
        tag = ARM_TAGS[arm]
        gpu = ARM_PHYSICAL_GPU_MAP[arm]
        tmpdir = f"{worker_tmp_root.rstrip('/')}/p4c-{receipt_sha256[:8]}-{tag}"
        assert_worker_tmpdir_safe(tmpdir)
        env = dict(base_env if base_env is not None else os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["TMPDIR"] = tmpdir
        # Forced (never setdefault): guarantees no-fork-of-CUDA spawn semantics
        # even if the parent environment carries a preset value.
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        staging_dir = Path(staging_root) / tag
        log_path = Path(eval_root) / "logs" / f"worker_{tag}.log"
        command = [
            python_bin or sys.executable,
            "-m",
            "phase6.plan030_p4_t3_live_eval",
            "--arm-worker",
            arm,
            "--staging-dir",
            str(staging_dir),
            "--data-dir",
            str(data_dir),
            "--run-root",
            str(run_root),
            "--owner-receipt",
            str(receipt_path),
            "--owner-receipt-sha256",
            receipt_sha256,
            "--cuda-visible-devices",
            str(gpu),
            "--worker-tmpdir",
            tmpdir,
            "--merged-path",
            str(merged_path),
            "--merged-tree-sha256",
            merged_tree_sha256,
            "--c15-merged-path",
            str(c15_merged_path),
            "--episode-concurrency",
            str(episode_concurrency),
            "--expected-implementation-commit",
            expected_implementation_commit,
        ]
        if train_checkpoint_dir is not None:
            command += ["--train-checkpoint-dir", str(train_checkpoint_dir)]
        if train_checkpoint_tree_sha256 is not None:
            command += ["--train-checkpoint-tree-sha256", train_checkpoint_tree_sha256]
        specs.append(
            {
                "arm": arm,
                "arm_tag": tag,
                "physical_gpu": gpu,
                "cuda_visible_devices": str(gpu),
                "tmpdir": tmpdir,
                "schedule_keys": list(ARM_SCHEDULE_KEYS[arm]),
                "staging_dir": str(staging_dir),
                "log_path": str(log_path),
                "data_dir": str(data_dir),
                "run_root": str(run_root),
                "receipt_path": str(receipt_path),
                "receipt_sha256": receipt_sha256,
                "merged_path": str(merged_path),
                "merged_tree_sha256": merged_tree_sha256,
                "c15_merged_path": str(c15_merged_path),
                "train_checkpoint_dir": (
                    str(train_checkpoint_dir) if train_checkpoint_dir is not None else None
                ),
                "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
                "episode_concurrency": episode_concurrency,
                "expected_implementation_commit": expected_implementation_commit,
                "command": command,
                "env": env,
            }
        )
    require(len(specs) == 2, "exactly two arm worker specs required")
    require(
        [s["physical_gpu"] for s in specs] == [0, 1],
        "deterministic GPU mapping C15→0, C15-FWRP2→1",
    )
    return specs


class _PopenArmWorkerHandle:
    """Production handle: spawned subprocess in its own process group (no CUDA fork)."""

    TERMINATE_GRACE_SECONDS = 30.0

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        log_file: Any,
        terminate_grace_seconds: float = TERMINATE_GRACE_SECONDS,
    ) -> None:
        self._proc = proc
        self._log = log_file
        self._grace = float(terminate_grace_seconds)
        # Cache while the leader exists. Its process group may outlive the leader.
        self._pgid = os.getpgid(proc.pid)

    def poll(self) -> int | None:
        return self._proc.poll()

    def _group_exists(self) -> bool:
        try:
            os.killpg(self._pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _signal_group(self, sig: signal.Signals) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._pgid, sig)

    def _drain_group(self) -> None:
        """Stop lingering descendants even when the group leader already exited."""
        if not self._group_exists():
            return
        self._signal_group(signal.SIGTERM)
        deadline = time.monotonic() + self._grace
        while self._group_exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        if self._group_exists():
            self._signal_group(signal.SIGKILL)
            kill_deadline = time.monotonic() + max(1.0, self._grace)
            while self._group_exists() and time.monotonic() < kill_deadline:
                time.sleep(0.02)
        require(not self._group_exists(), f"worker process group {self._pgid} survived cleanup")

    def wait(self) -> int:
        rc = self._proc.wait()
        self._drain_group()
        if not self._log.closed:
            self._log.close()
        return int(rc)

    def terminate(self) -> None:
        """SIGTERM then SIGKILL the cached whole process group; verify/reap."""
        self._signal_group(signal.SIGTERM)
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=self._grace)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                self._proc.wait()
        self._drain_group()
        require(
            self._proc.poll() is not None,
            f"worker process {self._proc.pid} survived SIGTERM/SIGKILL escalation",
        )
        if not self._log.closed:
            self._log.close()


def default_arm_worker_runner(spec: Mapping[str, Any]) -> ArmWorkerHandle:
    """Spawn one arm worker subprocess with per-arm CUDA visibility + short TMPDIR."""
    log_path = Path(str(spec["log_path"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("ab")
    proc = subprocess.Popen(
        [str(part) for part in cast(Sequence[Any], spec["command"])],
        env={str(k): str(v) for k, v in cast(Mapping[str, Any], spec["env"]).items()},
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    grace = float(
        cast(Any, spec).get(
            "terminate_grace_seconds", _PopenArmWorkerHandle.TERMINATE_GRACE_SECONDS
        )
    )
    return _PopenArmWorkerHandle(proc, log_file, terminate_grace_seconds=grace)


def execute_dual_gpu_workers(
    specs: Sequence[Mapping[str, Any]],
    *,
    runner: ArmWorkerRunner | None = None,
    wall_clock_seconds: float,
) -> list[dict[str, Any]]:
    """Launch both arm workers concurrently; fail-closed on any exit path.

    Every started process group is cleaned up on ANY BaseException (spawn
    failure of the second worker, KeyboardInterrupt/SystemExit, poll error,
    wall-clock timeout): siblings are terminated (SIGTERM->SIGKILL escalation
    inside the handle) and reaped before the error propagates. Staging/logs are
    preserved; no canonical eval output is published on failure.
    """
    impl = runner or _ARM_WORKER_RUNNER_IMPL or default_arm_worker_runner
    require(len(specs) == 2, "exactly two arm workers required")
    require(
        isinstance(wall_clock_seconds, (int, float)) and wall_clock_seconds > 0,
        "wall_clock_seconds must be a positive receipt-bound budget",
    )
    deadline = time.monotonic() + float(wall_clock_seconds)
    handles: list[tuple[Mapping[str, Any], ArmWorkerHandle]] = []
    results: dict[str, int | None] = {str(spec["arm"]): None for spec in specs}
    failure = False
    timed_out = False

    def _cleanup_all() -> None:
        for _spec, handle in handles:
            with contextlib.suppress(Exception):
                handle.terminate()
        for spec, handle in handles:
            with contextlib.suppress(Exception):
                rc = handle.wait()
                if results[str(spec["arm"])] is None:
                    results[str(spec["arm"])] = rc

    try:
        # Spawn phase: a failure spawning worker N cleans up workers 0..N-1.
        for spec in specs:
            handles.append((spec, impl(spec)))
        pending = list(range(len(handles)))
        while pending:
            if time.monotonic() >= deadline:
                timed_out = True
                failure = True
                break
            for index in list(pending):
                spec, handle = handles[index]
                rc = handle.poll()
                if rc is None:
                    continue
                results[str(spec["arm"])] = rc
                pending.remove(index)
                if rc != 0:
                    failure = True
            if failure:
                break
            time.sleep(0.05)
        if failure:
            for index in pending:
                handles[index][1].terminate()
        # Reap every worker and close every log on success, failure, and timeout.
        for spec, handle in handles:
            rc = handle.wait()
            if results[str(spec["arm"])] is None:
                results[str(spec["arm"])] = rc
    except BaseException:
        _cleanup_all()
        raise
    worker_results = [
        {
            "arm": str(spec["arm"]),
            "physical_gpu": spec["physical_gpu"],
            "returncode": results[str(spec["arm"])],
            "log_path": str(spec["log_path"]),
        }
        for spec, _ in handles
    ]
    if timed_out:
        raise P4T3Error(
            f"dual-GPU arm workers exceeded receipt-bound wall clock "
            f"({wall_clock_seconds}s); all process groups terminated and reaped; "
            f"staging and worker logs preserved; canonical eval NOT published: "
            f"{worker_results}"
        )
    if failure or any(rc != 0 for rc in results.values()):
        raise P4T3Error(
            "dual-GPU arm worker failure; sibling terminated; staging and worker logs "
            f"preserved; canonical eval NOT published: {worker_results}"
        )
    return worker_results


# Frozen schedule-bound fields every staged record must match exactly.
SCHEDULE_BOUND_RECORD_FIELDS: tuple[str, ...] = (
    "task_id",
    "task_index",
    "sample_index",
    "panel",
    "expected_terminal",
    "schedule_seed",
    "task_binding_sha256",
    "semantic_family_id",
    "training_stratum_id",
    "governed_role",
    "measurement_label",
)


def validate_arm_staging(
    *,
    arm: str,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    staging_dir: Path,
    expected_receipt_sha256: str,
    expected_episode_concurrency: int,
) -> dict[str, Any]:
    """Exact validation of one arm's staged output vs the frozen schedules.

    Compares every schedule-bound field per record (not just counts/ids), and
    recomputes record_sha256 over each staged record's own content. Also
    validates the worker manifest (GPU mapping, receipt sha, concurrency).
    """
    require(arm in ARM_SCHEDULE_KEYS, f"bad arm: {arm}")
    expected_gpu = ARM_PHYSICAL_GPU_MAP[arm]
    staging_dir = Path(staging_dir)
    total = 0
    per_key: dict[str, int] = {}
    for key in ARM_SCHEDULE_KEYS[arm]:
        sched_rows = list(schedules[key])
        ep_path = staging_dir / f"{key}_episodes.jsonl"
        require(ep_path.is_file(), f"staged episodes missing: {ep_path}")
        records = read_jsonl(ep_path)
        require(
            len(records) == len(sched_rows),
            f"{key}: staged {len(records)} != frozen {len(sched_rows)}",
        )
        for rec, srow in zip(records, sched_rows, strict=True):
            require(rec.get("episode_id") == srow.get("episode_id"), f"{key}: id order drift")
            require(
                rec.get("episode_row_sha256") == srow.get("episode_row_sha256"),
                f"{key}: episode row hash drift",
            )
            require(
                rec.get("episode_seed_sha256") == srow.get("episode_seed_sha256"),
                f"{key}: episode seed drift",
            )
            for field in SCHEDULE_BOUND_RECORD_FIELDS:
                require(
                    rec.get(field) == srow.get(field),
                    f"{key}: schedule-bound field drift: {field}",
                )
            require(rec.get("k") == 8, f"{key}: k must be 8")
            require(rec.get("may_enter_gradient") is False, f"{key}: gradient leak")
            require(rec.get("checkpoint_arm") == arm, f"{key}: arm label drift")
            recomputed = sha256_bytes(
                canonical({k: v for k, v in rec.items() if k != "record_sha256"})
            )
            require(
                rec.get("record_sha256") == recomputed,
                f"{key}: record_sha256 recompute mismatch (content not self-consistent)",
            )
        manifest_path = staging_dir / f"{key}_panel_manifest.json"
        require(manifest_path.is_file(), f"staged panel manifest missing: {manifest_path}")
        manifest = read_json(manifest_path)
        require(manifest.get("schedule_key") == key, f"{key}: manifest key drift")
        require(
            manifest.get("episode_count") == len(sched_rows),
            f"{key}: manifest count drift",
        )
        require(
            manifest.get("episode_concurrency") == expected_episode_concurrency,
            f"{key}: manifest concurrency drift",
        )
        total += len(records)
        per_key[key] = len(records)
    require(total == PER_ARM_EPISODES, f"{arm} staged {total} != {PER_ARM_EPISODES}")
    worker_manifest_path = staging_dir / "worker_manifest.json"
    require(
        worker_manifest_path.is_file(),
        f"worker manifest missing: {worker_manifest_path}",
    )
    worker_manifest = read_json(worker_manifest_path)
    require(worker_manifest.get("status") == "ARM_WORKER_OK", f"{arm}: worker status")
    require(worker_manifest.get("arm") == arm, f"{arm}: worker manifest arm drift")
    require(
        worker_manifest.get("physical_gpu") == expected_gpu,
        f"{arm}: worker manifest GPU must be {expected_gpu}",
    )
    require(
        worker_manifest.get("cuda_visible_devices") == str(expected_gpu),
        f"{arm}: worker manifest CUDA_VISIBLE_DEVICES drift",
    )
    require(
        worker_manifest.get("receipt_sha256") == expected_receipt_sha256,
        f"{arm}: worker manifest receipt sha drift",
    )
    require(
        worker_manifest.get("episode_concurrency") == expected_episode_concurrency,
        f"{arm}: worker manifest concurrency drift",
    )
    require(
        worker_manifest.get("per_arm_episodes") == PER_ARM_EPISODES,
        f"{arm}: worker manifest episode count drift",
    )
    require(
        worker_manifest.get("per_schedule") == per_key,
        f"{arm}: worker manifest per-schedule drift",
    )
    return {"arm": arm, "total": total, "per_schedule": per_key}


def promote_staging_to_canonical(
    *,
    staging_root: Path,
    eval_root: Path,
    copy_impl: Callable[[Path, Path], Any] = shutil.copyfile,
) -> dict[str, Any]:
    """Deterministically copy validated staging into canonical 8-file order.

    No-partial guarantee: the freshness preflight guarantees no pre-existing
    canonical episode/manifest files, so any failure mid-promotion rolls back
    exactly the files written by this attempt (staging is never touched).
    """
    promoted: list[str] = []
    written: list[Path] = []
    try:
        for key in EXECUTABLE_SCHEDULE_KEYS:
            tag = ARM_TAGS[SCHEDULE_KEY_ARM[key]]
            for suffix in (f"{key}_episodes.jsonl", f"{key}_panel_manifest.json"):
                src = Path(staging_root) / tag / suffix
                require(src.is_file(), f"validated staging file missing: {src}")
                dest = Path(eval_root) / suffix
                tmp = dest.with_name(dest.name + ".tmp")
                copy_impl(src, tmp)
                os.replace(tmp, dest)
                written.append(dest)
                promoted.append(suffix)
    except BaseException as exc:
        for dest in written:
            dest.unlink(missing_ok=True)
        for stray in Path(eval_root).glob("*.tmp"):
            stray.unlink(missing_ok=True)
        raise P4T3Error(
            f"promotion failed ({exc!r}); rolled back {len(written)} partial canonical "
            "file(s); staging preserved; canonical eval NOT published"
        ) from exc
    require(len(promoted) == 16, "16 canonical files (8 episodes + 8 manifests)")
    return {"promoted_files": promoted, "file_count": len(promoted)}


def default_arm_executor(
    *,
    arm: str,
    arm_schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    catalog: Mapping[str, Mapping[str, Any]],
    staging_dir: Path,
    episode_concurrency: int,
    agent_path: Path,
    require_cuda: bool = True,
) -> None:
    """Worker-side: open exactly one arm runtime (agent + frozen simulator) and run it."""
    from phase6.plan030_p3_t8_live_eval_factory import (
        _open_runtime_for_agent,
        outcome_from_episode_result,
    )

    agent = Path(agent_path)
    require(agent.is_dir(), f"agent model path missing: {agent}")
    if require_cuda:
        import importlib.util

        require(importlib.util.find_spec("torch") is not None, "torch unavailable")
        import torch

        require(torch.cuda.is_available(), f"CUDA unavailable for {arm} worker")
        require(
            torch.cuda.device_count() == 1,
            f"{arm} worker must see exactly one GPU, sees {torch.cuda.device_count()}",
        )
    run_fn, close_fn, _serving = _open_runtime_for_agent(
        tasks=catalog,
        agent_model_path=agent,
        agent_lora_path=None,  # merged-form both arms
        episode_concurrency=episode_concurrency,
    )

    def backend(row: Mapping[str, Any]) -> dict[str, Any]:
        require(row.get("k") == 8, "k must be 8")
        require(row.get("may_enter_gradient") is False, "eval gradient leak")
        require(is_sha256(row.get("episode_seed_sha256")), "episode_seed")
        require(str(row["task_id"]) in catalog, f"task not in catalog: {row['task_id']}")
        require(
            str(row["checkpoint_arm"]) == arm,
            f"{arm} worker received foreign-arm row: {row['checkpoint_arm']}",
        )
        out = outcome_from_episode_result(run_fn(row), schedule_row=row)
        require(isinstance(out, dict), "outcome mapping")
        typed_outcome: dict[str, Any] = out
        return typed_outcome

    try:
        run_arm_schedules(
            schedules=arm_schedules,
            backend=backend,
            out_root=Path(staging_dir),
            episode_concurrency=episode_concurrency,
        )
    finally:
        close_fn()


def run_arm_worker(
    *,
    arm: str,
    staging_dir: Path,
    data_dir: Path,
    run_root: Path,
    receipt_path: Path,
    receipt_sha256: str,
    cuda_visible_devices: str,
    worker_tmpdir: str,
    merged_path: Path,
    merged_tree_sha256: str,
    c15_merged_path: Path,
    train_checkpoint_dir: Path | None = None,
    train_checkpoint_tree_sha256: str | None = None,
    episode_concurrency: int = DEFAULT_EPISODE_CONCURRENCY,
    expected_implementation_commit: str,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single-arm worker entry: gates → one runtime → four frozen schedules → staging."""
    env = os.environ if environ is None else environ
    require(arm in ARM_SCHEDULE_KEYS, f"bad arm: {arm}")
    expected_gpu = ARM_PHYSICAL_GPU_MAP[arm]
    require(
        str(cuda_visible_devices) == str(expected_gpu),
        f"{arm} must be pinned to physical GPU {expected_gpu}",
    )
    require(
        env.get("CUDA_VISIBLE_DEVICES") == str(expected_gpu),
        f"{arm} worker CUDA_VISIBLE_DEVICES must be exactly {expected_gpu}, "
        f"got {env.get('CUDA_VISIBLE_DEVICES')!r}",
    )
    require(
        env.get("CUDA_DEVICE_ORDER") in {None, "PCI_BUS_ID"},
        "CUDA_DEVICE_ORDER must be PCI_BUS_ID",
    )
    require(
        env.get("TMPDIR") == worker_tmpdir,
        "worker TMPDIR mismatch vs parent assignment",
    )
    require(
        env.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn",
        "worker VLLM_WORKER_MULTIPROC_METHOD must be forced to spawn",
    )
    assert_worker_tmpdir_safe(worker_tmpdir)
    tdir = Path(worker_tmpdir)
    if tdir.exists():
        require(
            tdir.is_dir() and not any(tdir.iterdir()),
            f"worker TMPDIR must be fresh/empty (stale ZMQ/shm residue forbidden): {tdir}",
        )
    else:
        tdir.mkdir(parents=True)
    actual_head = resolve_implementation_commit()
    require(
        actual_head == expected_implementation_commit,
        f"worker checkout HEAD {actual_head} != expected implementation commit "
        f"{expected_implementation_commit}",
    )
    receipt_path = Path(receipt_path)
    require(file_sha256(receipt_path) == receipt_sha256, "worker receipt sha mismatch")
    receipt = read_json(receipt_path)
    freeze = load_freeze(data_dir=Path(data_dir))
    comp = composition_sha256(data_dir=Path(data_dir))
    gate = validate_dualgpu_eval_receipt(
        receipt,
        freeze_contract_sha256=str(freeze["freeze_contract_sha256"]),
        composition_sha256_value=comp,
        run_root=Path(run_root),
        episode_concurrency=episode_concurrency,
        train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
        merged_tree_sha256=merged_tree_sha256,
        train_report_path=Path(run_root) / "train" / "train_driver_report.json",
        merge_report_path=Path(run_root) / "merged" / "merge_report.json",
        expected_implementation_commit=expected_implementation_commit,
    )
    schedules = load_executable_schedules(data_dir=Path(data_dir))
    catalog = build_task_catalog_for_schedules(schedules)
    assert_catalog_covers_schedules(schedules, catalog)
    arm_schedules = {key: schedules[key] for key in ARM_SCHEDULE_KEYS[arm]}
    sdir = Path(staging_dir)
    if sdir.exists():
        require(not any(sdir.iterdir()), f"worker staging dir not empty (fail-closed): {sdir}")
    sdir.mkdir(parents=True, exist_ok=True)
    agent_path = Path(merged_path) if arm == CHECKPOINT_PATCHED else Path(c15_merged_path)
    executor = _ARM_EXECUTOR_IMPL or default_arm_executor
    executor(
        arm=arm,
        arm_schedules=arm_schedules,
        catalog=catalog,
        staging_dir=sdir,
        episode_concurrency=episode_concurrency,
        agent_path=agent_path,
        require_cuda=True,
    )
    per_key: dict[str, int] = {}
    total = 0
    for key in ARM_SCHEDULE_KEYS[arm]:
        count = len(read_jsonl(sdir / f"{key}_episodes.jsonl"))
        per_key[key] = count
        total += count
    manifest: dict[str, Any] = {
        "status": "ARM_WORKER_OK",
        "arm": arm,
        "physical_gpu": expected_gpu,
        "cuda_visible_devices": str(expected_gpu),
        "tmpdir": worker_tmpdir,
        "episode_concurrency": episode_concurrency,
        "per_arm_episodes": total,
        "per_schedule": per_key,
        "receipt_gate": gate["status"],
        "receipt_sha256": receipt_sha256,
        "implementation_commit": expected_implementation_commit,
    }
    write_json(sdir / "worker_manifest.json", manifest)
    validate_arm_staging(
        arm=arm,
        schedules=schedules,
        staging_dir=sdir,
        expected_receipt_sha256=receipt_sha256,
        expected_episode_concurrency=episode_concurrency,
    )
    return manifest


def run_dual_gpu_eval(
    *,
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    eval_root: Path,
    run_root: Path,
    data_dir: Path,
    receipt_path: Path,
    receipt_sha256: str,
    episode_concurrency: int,
    merged_path: Path,
    merged_tree_sha256: str,
    c15_merged_path: Path,
    train_checkpoint_dir: Path | None,
    train_checkpoint_tree_sha256: str | None,
    expected_implementation_commit: str,
    wall_clock_seconds: float = EVAL_WALL_CLOCK_HOURS_MAX * 3600,
    worker_tmp_root: str = "/tmp",
) -> dict[str, Any]:
    """Parent orchestration: spawn → barrier → validate → promote (CUDA-free parent)."""
    require(is_sha256(receipt_sha256), "receipt_sha256 64-hex required for worker binding")
    from phase6.plan030_p3_t6_common import tree_sha256

    actual_merged = tree_sha256(Path(merged_path))
    require(
        actual_merged == merged_tree_sha256,
        "merged tree drift before dual-GPU spawn",
    )
    eval_root = Path(eval_root)
    staging_root = eval_root / "staging"
    require(
        not staging_root.exists(),
        f"staging root must not pre-exist (fail-closed): {staging_root}",
    )
    specs = build_worker_specs(
        eval_root=eval_root,
        staging_root=staging_root,
        data_dir=Path(data_dir),
        run_root=Path(run_root),
        receipt_path=Path(receipt_path),
        receipt_sha256=receipt_sha256,
        merged_path=Path(merged_path),
        merged_tree_sha256=merged_tree_sha256,
        c15_merged_path=Path(c15_merged_path),
        train_checkpoint_dir=train_checkpoint_dir,
        train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
        episode_concurrency=episode_concurrency,
        expected_implementation_commit=expected_implementation_commit,
        worker_tmp_root=worker_tmp_root,
    )
    for spec in specs:
        sdir = Path(str(spec["staging_dir"]))
        require(not sdir.exists(), f"staging dir must not pre-exist: {sdir}")
        sdir.mkdir(parents=True)
        tdir = Path(str(spec["tmpdir"]))
        if tdir.exists():
            require(
                tdir.is_dir() and not any(tdir.iterdir()),
                f"worker TMPDIR must be fresh/empty before spawn: {tdir}",
            )
        else:
            tdir.mkdir(parents=True)
    worker_results = execute_dual_gpu_workers(specs, wall_clock_seconds=wall_clock_seconds)
    validations = {
        arm: validate_arm_staging(
            arm=arm,
            schedules=schedules,
            staging_dir=staging_root / ARM_TAGS[arm],
            expected_receipt_sha256=receipt_sha256,
            expected_episode_concurrency=episode_concurrency,
        )
        for arm in ARMS
    }
    promotion = promote_staging_to_canonical(staging_root=staging_root, eval_root=eval_root)
    all_records: list[dict[str, Any]] = []
    per_key: dict[str, int] = {}
    for key in EXECUTABLE_SCHEDULE_KEYS:
        rows = read_jsonl(eval_root / f"{key}_episodes.jsonl")
        per_key[key] = len(rows)
        all_records.extend(rows)
    ids = [r["episode_id"] for r in all_records]
    require(len(ids) == TWO_ARM_EPISODES, f"episode count {len(ids)} != 4288")
    require(len(ids) == len(set(ids)), "duplicate episode_id")
    for arm in ARMS:
        prefix = ARM_TAGS[arm]
        arm_n = sum(per_key[f"{prefix}_{p}"] for p in ("probe48", "hardval", "absdel32", "surface"))
        require(arm_n == PER_ARM_EPISODES, f"{arm} count")
    dual_gpu_execution = {
        "execution_mode": DUAL_GPU_EXECUTION_MODE,
        "arm_physical_gpu_mapping": dict(ARM_PHYSICAL_GPU_MAP),
        "workers": 2,
        "per_arm_episode_concurrency": episode_concurrency,
        "per_arm_episodes": PER_ARM_EPISODES,
        "wall_clock_seconds_budget": wall_clock_seconds,
        "implementation_commit": expected_implementation_commit,
        "retrain": False,
        "remerge": False,
        "worker_results": worker_results,
        "worker_logs": {
            ARM_TAGS[arm]: str(eval_root / "logs" / f"worker_{ARM_TAGS[arm]}.log") for arm in ARMS
        },
        "staging_root": str(staging_root),
        "staging_preserved": True,
        "arm_validations": {arm: {"total": v["total"]} for arm, v in validations.items()},
        "promotion": promotion,
    }
    return {
        "total": len(all_records),
        "per_schedule": per_key,
        "records": all_records,
        "unique_episode_ids": len(set(ids)),
        "episode_concurrency": episode_concurrency,
        "dual_gpu_execution": dual_gpu_execution,
    }


def formal_slice_report(
    *,
    records: Sequence[Mapping[str, Any]],
    formal_task_ids: Sequence[str],
) -> dict[str, Any]:
    wanted = set(formal_task_ids)
    require(len(wanted) == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "formal 26")
    by_arm: dict[str, list[Mapping[str, Any]]] = {CHECKPOINT_START: [], CHECKPOINT_PATCHED: []}
    for rec in records:
        if str(rec.get("task_id")) not in wanted:
            continue
        require(rec.get("panel") == "hard_val_v1_prime", "formal must come from hardval panel")
        arm = str(rec["checkpoint_arm"])
        by_arm.setdefault(arm, []).append(rec)
    for arm, rows in by_arm.items():
        require(len(rows) == FORMAL_HELDOUT_ESCALATE_V2_TASKS * 8, f"{arm} formal slice 208")
    return {
        "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
        "task_count": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
        "episodes_per_arm": FORMAL_HELDOUT_ESCALATE_V2_TASKS * 8,
        "additional_executions": 0,
        "arms": {arm: len(rows) for arm, rows in by_arm.items()},
    }


def run_live_eval(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    run_root: Path,
    receipt: Mapping[str, Any] | None = None,
    receipt_sha256: str | None = None,
    train_checkpoint_tree_sha256: str | None = None,
    train_checkpoint_dir: Path | None = None,
    merged_path: Path | None = None,
    merged_tree_sha256: str | None = None,
    c15_merged_path: Path | None = None,
    cpu_dry_run: bool = False,
    require_launch: bool = True,
    backend: EpisodeBackend | None = None,
    episode_concurrency: int | None = None,
    receipt_path: Path | None = None,
    quarantine_existing_eval: bool = False,
    expected_implementation_commit: str | None = None,
    worker_tmp_root: str = "/tmp",
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    run_root = Path(run_root)
    freeze = load_freeze(data_dir=data_dir)
    freeze_sha = str(freeze["freeze_contract_sha256"])
    comp_sha = composition_sha256(data_dir=data_dir)
    close_live: Callable[[], None] | None = None
    factory_meta: dict[str, Any] | None = None
    runtime_identity: dict[str, Any] | None = None
    run_root_report: dict[str, Any] | None = None
    conc = (
        episode_concurrency
        if episode_concurrency is not None
        else resolve_episode_concurrency(receipt)
    )
    require(conc >= 1, "episode_concurrency")

    if not cpu_dry_run:
        require_live_env_gates(require_launch=require_launch)
        require(receipt is not None, "receipt required")
        assert receipt is not None
        validate_live_receipt(
            receipt,
            freeze_contract_sha256=freeze_sha,
            composition_sha256_value=comp_sha,
        )
        # Pin concurrency from receipt when live.
        receipt_conc = resolve_episode_concurrency(receipt)
        if episode_concurrency is not None:
            require(episode_concurrency == receipt_conc, "episode_concurrency vs receipt")
        conc = receipt_conc
        require(
            train_checkpoint_tree_sha256 is not None and is_sha256(train_checkpoint_tree_sha256),
            "train adapter tree required",
        )
        require(merged_path is not None, "merged_path required for live eval")
        require(
            merged_tree_sha256 is not None and is_sha256(merged_tree_sha256),
            "merged_tree_sha256 required",
        )
        if receipt_sha256 is not None or receipt.get("run_root") or receipt.get("run_root_prefix"):
            sha = receipt_sha256 or str(receipt.get("receipt_sha256") or "")
            if is_sha256(sha) and (receipt.get("run_root") or receipt.get("run_root_prefix")):
                bound = assert_run_root_bound_to_receipt(
                    receipt=receipt, receipt_sha256=sha, run_root=run_root
                )
                run_root = bound
                run_root_report = {"status": "RUN_ROOT_BOUND", "run_root": str(run_root)}

        # Runtime identity BEFORE heavy open_runtime / model action.
        runtime_identity = gate_eval_runtime_identity(
            receipt,
            train_checkpoint_dir=train_checkpoint_dir,
            train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
            merged_path=merged_path,
            merged_tree_sha256=merged_tree_sha256,
            c15_merged_path=Path(c15_merged_path or C15_MERGED_AGENT_PATH),
        )

    schedules = load_executable_schedules(data_dir=data_dir)
    for stale in STALE_FORMAL_SCHEDULE_NAMES:
        require(not (data_dir / "schedules" / stale).exists(), f"stale formal: {stale}")
    require(set(schedules) == set(EXECUTABLE_SCHEDULE_KEYS), "8 schedules")

    catalog = build_task_catalog_for_schedules(schedules)
    catalog_proof = assert_catalog_covers_schedules(schedules, catalog)
    require(catalog_proof["scheduled_unique_tasks"] == UNIQUE_EVAL_TASKS, "unique tasks 268")
    reuse_inv = build_probe48_reuse_invalidation(data_dir=data_dir)
    require(reuse_inv["c15_probe_rerun_intentional"] is True, "probe rerun")
    require(reuse_inv["p3_c15_probe_reuse_authorized"] is False, "no p3 reuse")

    subset = load_formal_reporting_subset(data_dir=data_dir)
    formal_ids = [str(t) for t in subset["task_ids"]]

    eval_root = run_root / "eval"

    in_process = cpu_dry_run or backend is not None or _LIVE_EVAL_BACKEND_FACTORY is not None
    dual_gate: dict[str, Any] | None = None
    bound_receipt_sha = ""
    expected_commit = ""
    if not in_process:
        # Dual-GPU receipt gate BEFORE any quarantine or eval-root write.
        assert merged_path is not None and merged_tree_sha256 is not None
        assert receipt is not None
        require(receipt_path is not None, "receipt_path required for dual-GPU live eval")
        assert receipt_path is not None
        bound_receipt_sha = receipt_sha256 or str(receipt.get("receipt_sha256") or "")
        require(is_sha256(bound_receipt_sha), "receipt sha required for dual-GPU live eval")
        expected_commit = expected_implementation_commit or resolve_implementation_commit()
        actual_head = resolve_implementation_commit()
        require(
            actual_head == expected_commit,
            f"parent checkout HEAD {actual_head} != expected implementation commit "
            f"{expected_commit}",
        )
        dual_gate = validate_dualgpu_eval_receipt(
            receipt,
            freeze_contract_sha256=freeze_sha,
            composition_sha256_value=comp_sha,
            run_root=run_root,
            episode_concurrency=conc,
            train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
            merged_tree_sha256=merged_tree_sha256,
            train_report_path=run_root / "train" / "train_driver_report.json",
            merge_report_path=run_root / "merged" / "merge_report.json",
            expected_implementation_commit=expected_commit,
        )

    # Freshness/quarantine preflight runs before ANY eval-root write, on every
    # path (dual-GPU production, injected-backend seam, and cpu dry run).
    freshness = assert_fresh_eval_destination(
        eval_root=eval_root,
        run_root=run_root,
        quarantine_existing=quarantine_existing_eval,
    )
    eval_root.mkdir(parents=True, exist_ok=True)
    write_json(eval_root / "probe48_reuse_invalidation.json", reuse_inv)
    write_json(eval_root / "task_catalog_proof.json", catalog_proof)
    if runtime_identity is not None:
        write_json(eval_root / "runtime_identity_gate.json", runtime_identity)
    if run_root_report is not None:
        write_json(eval_root / "run_root_binding.json", run_root_report)
    if dual_gate is not None:
        write_json(eval_root / "dual_gpu_receipt_gate.json", dual_gate)

    dual_gpu_execution: dict[str, Any] | None = None
    if in_process:
        if backend is None:
            if cpu_dry_run:
                backend = synthetic_outcome_for_row
            else:
                assert merged_path is not None and merged_tree_sha256 is not None
                assert _LIVE_EVAL_BACKEND_FACTORY is not None
                backend = _LIVE_EVAL_BACKEND_FACTORY(
                    catalog=catalog,
                    c15_merged_path=Path(c15_merged_path or C15_MERGED_AGENT_PATH),
                    c15_fwrp2_merged_path=Path(merged_path),
                    c15_fwrp2_merged_tree_sha256=merged_tree_sha256,
                    train_adapter_tree_sha256=train_checkpoint_tree_sha256,
                    episode_concurrency=conc,
                )
        try:
            traversal = run_all_schedules(
                schedules=schedules,
                backend=backend,
                eval_root=eval_root,
                episode_concurrency=conc,
            )
        finally:
            if close_live is not None:
                close_live()
    else:
        # Exact 2-GPU parallel two-arm execution. The parent stays CUDA/model-load
        # free; each arm runs in its own subprocess worker on its assigned GPU.
        assert merged_path is not None and merged_tree_sha256 is not None
        assert receipt is not None and receipt_path is not None
        assert dual_gate is not None
        traversal = run_dual_gpu_eval(
            schedules=schedules,
            eval_root=eval_root,
            run_root=run_root,
            data_dir=data_dir,
            receipt_path=receipt_path,
            receipt_sha256=bound_receipt_sha,
            episode_concurrency=conc,
            merged_path=merged_path,
            merged_tree_sha256=merged_tree_sha256,
            c15_merged_path=Path(c15_merged_path or C15_MERGED_AGENT_PATH),
            train_checkpoint_dir=train_checkpoint_dir,
            train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
            expected_implementation_commit=expected_commit,
            wall_clock_seconds=EVAL_WALL_CLOCK_HOURS_MAX * 3600,
            worker_tmp_root=worker_tmp_root,
        )
        dual_gpu_execution = dict(traversal["dual_gpu_execution"])
        dual_gpu_execution["destination_preflight"] = freshness

    formal = formal_slice_report(records=traversal["records"], formal_task_ids=formal_ids)
    for arm in ARMS:
        arm_recs = [
            r
            for r in traversal["records"]
            if r["checkpoint_arm"] == arm
            and r["panel"] == "hard_val_v1_prime"
            and str(r["task_id"]) in set(formal_ids)
        ]
        write_jsonl(
            eval_root / f"formal_heldout_escalate_v2_slice_{arm.replace('-', '_').lower()}.jsonl",
            arm_recs,
        )

    k8_executed = not cpu_dry_run
    adapter_path_s = str(train_checkpoint_dir) if train_checkpoint_dir else None
    report = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "live_program": LIVE_EVAL_PROGRAM,
        "task_id": TASK_ID,
        "status": "CPU_DRY_RUN_EVAL_OK" if cpu_dry_run else "LIVE_EVAL_OK",
        "cpu_dry_run": cpu_dry_run,
        "episode_counts": {
            "total": traversal["total"],
            "per_arm": PER_ARM_EPISODES,
            "two_arm": TWO_ARM_EPISODES,
            "per_schedule": traversal["per_schedule"],
            "unique_episode_ids": traversal["unique_episode_ids"],
        },
        "episode_concurrency": conc,
        "unique_eval_tasks": UNIQUE_EVAL_TASKS,
        "c15_probe_rerun": True,
        "probe48_reuse_invalidation_sha256": reuse_inv["invalidation_sha256"],
        "formal_heldout_escalate_v2": formal,
        "catalog_proof": catalog_proof,
        "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "train_adapter_tree_sha256": train_checkpoint_tree_sha256,
        "train_checkpoint_dir": adapter_path_s,
        "adapter_path": adapter_path_s,
        "merged_path": str(merged_path) if merged_path else None,
        "merged_tree_sha256": merged_tree_sha256,
        "factory_meta": factory_meta,
        "dual_gpu_execution": dual_gpu_execution,
        "runtime_identity": runtime_identity,
        "run_root_binding": run_root_report,
        "freeze_contract_sha256": freeze_sha,
        "composition_sha256": comp_sha,
        "receipt_sha256": receipt_sha256
        if is_sha256(receipt_sha256)
        else (receipt.get("receipt_sha256") if receipt else None),
        "k8_executed": k8_executed,
        "model_load": not cpu_dry_run,
        "eval_executed": k8_executed,
        "provider_calls": 0,
        "scientific": not cpu_dry_run,
        "p3_contamination": {
            "row_count_288": False,
            "optimizer_steps_144": False,
            "label_c15_fwrp": False,
            "program_p3_t6": False,
            "unique_tasks_296": False,
        },
    }
    report["report_sha256"] = sha256_bytes(
        canonical({k: v for k, v in report.items() if k != "report_sha256"})
    )
    write_json(eval_root / "eval_driver_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 live eval handoff")
    parser.add_argument("--live-execute", action="store_true")
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--run-root", type=Path, required=False)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--train-checkpoint-tree-sha256", default=None)
    parser.add_argument("--train-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--merged-path", type=Path, default=None)
    parser.add_argument("--merged-tree-sha256", default=None)
    parser.add_argument("--c15-merged-path", type=Path, default=None)
    parser.add_argument("--episode-concurrency", type=int, default=None)
    parser.add_argument("--arm-worker", choices=list(ARMS), default=None)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--worker-tmpdir", default=None)
    parser.add_argument("--quarantine-existing-eval", action="store_true")
    parser.add_argument("--expected-implementation-commit", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.arm_worker is not None:
        require(args.staging_dir is not None, "staging dir required for arm worker")
        require(args.owner_receipt is not None, "worker receipt required")
        require(args.owner_receipt_sha256 is not None, "worker receipt sha required")
        require(args.run_root is not None, "run_root required for arm worker")
        require(args.cuda_visible_devices is not None, "worker GPU pin required")
        require(args.worker_tmpdir is not None, "worker TMPDIR pin required")
        require(args.merged_path is not None, "merged path required for arm worker")
        require(args.merged_tree_sha256 is not None, "merged tree required for arm worker")
        require(
            args.expected_implementation_commit is not None,
            "worker requires --expected-implementation-commit",
        )
        assert args.staging_dir is not None and args.owner_receipt is not None
        assert args.owner_receipt_sha256 is not None and args.run_root is not None
        assert args.cuda_visible_devices is not None and args.worker_tmpdir is not None
        assert args.merged_path is not None and args.merged_tree_sha256 is not None
        assert args.expected_implementation_commit is not None
        manifest = run_arm_worker(
            arm=args.arm_worker,
            staging_dir=args.staging_dir,
            data_dir=args.data_dir,
            run_root=args.run_root,
            receipt_path=args.owner_receipt,
            receipt_sha256=args.owner_receipt_sha256,
            cuda_visible_devices=args.cuda_visible_devices,
            worker_tmpdir=args.worker_tmpdir,
            merged_path=args.merged_path,
            merged_tree_sha256=args.merged_tree_sha256,
            c15_merged_path=Path(args.c15_merged_path or C15_MERGED_AGENT_PATH),
            train_checkpoint_dir=args.train_checkpoint_dir,
            train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
            episode_concurrency=args.episode_concurrency or DEFAULT_EPISODE_CONCURRENCY,
            expected_implementation_commit=args.expected_implementation_commit,
        )
        print(canonical(manifest).decode(), end="")
        return 0

    if args.cpu_dry_run:
        require(args.run_root is not None, "run_root required")
        assert args.run_root is not None
        report = run_live_eval(
            data_dir=args.data_dir,
            run_root=args.run_root,
            cpu_dry_run=True,
            require_launch=False,
            episode_concurrency=args.episode_concurrency,
        )
        print(canonical(report).decode(), end="")
        return 0

    if not args.live_execute:
        print(
            canonical(
                {
                    "status": "LIVE_EVAL_IDLE",
                    "program": PROGRAM_ID,
                    "two_arm_episodes": TWO_ARM_EPISODES,
                    "per_arm_episodes": PER_ARM_EPISODES,
                    "executable_schedules": 8,
                    "unique_eval_tasks": UNIQUE_EVAL_TASKS,
                    "formal_mode": FORMAL_HELDOUT_EXECUTION_MODE,
                    "default_episode_concurrency": DEFAULT_EPISODE_CONCURRENCY,
                    "dual_gpu_execution_mode": DUAL_GPU_EXECUTION_MODE,
                    "arm_physical_gpu_mapping": dict(ARM_PHYSICAL_GPU_MAP),
                    "execution_authorized": False,
                }
            ).decode(),
            end="",
        )
        return 0

    if not args.i_have_owner_approval:
        raise SystemExit("REFUSING: live eval requires --i-have-owner-approval")
    require(args.owner_receipt is not None, "receipt")
    require(args.owner_receipt_sha256 is not None, "receipt sha")
    require(args.run_root is not None, "run_root")
    assert args.owner_receipt is not None and args.owner_receipt_sha256 is not None
    assert args.run_root is not None
    actual = file_sha256(args.owner_receipt)
    require(actual == args.owner_receipt_sha256, "receipt sha mismatch")
    require(is_sha256(args.owner_receipt_sha256), "receipt sha must be 64-hex")
    receipt = read_json(args.owner_receipt)
    bound_root = assert_run_root_bound_to_receipt(
        receipt=receipt,
        receipt_sha256=args.owner_receipt_sha256,
        run_root=args.run_root,
    )
    report = run_live_eval(
        data_dir=args.data_dir,
        run_root=bound_root,
        receipt=receipt,
        receipt_sha256=args.owner_receipt_sha256,
        train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
        train_checkpoint_dir=args.train_checkpoint_dir,
        merged_path=args.merged_path,
        merged_tree_sha256=args.merged_tree_sha256,
        c15_merged_path=args.c15_merged_path,
        cpu_dry_run=False,
        require_launch=True,
        episode_concurrency=args.episode_concurrency,
        receipt_path=args.owner_receipt,
        quarantine_existing_eval=args.quarantine_existing_eval,
        expected_implementation_commit=args.expected_implementation_commit,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
