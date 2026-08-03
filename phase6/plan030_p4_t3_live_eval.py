"""P4-T3 live eval handoff: 8 schedules / 4288 episodes, formal-26 as hardval slice.

CPU-safe at import. Live vLLM path imports heavy deps only after receipt+env+runtime gates.
Panel-level episode concurrency: first episode serial, then ThreadPoolExecutor (default 8).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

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
    STALE_FORMAL_SCHEDULE_NAMES,
    SURFACE_DIAGNOSTIC_LABEL,
    T9_EPISODE_REQUIRED_FIELDS,
    TASK_ID,
    TWO_ARM_EPISODES,
    canonical,
    file_sha256,
    read_json,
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

    require(train_checkpoint_tree_sha256 is not None and is_sha256(train_checkpoint_tree_sha256), "adapter tree")
    require(merged_path is not None, "merged path")
    require(merged_tree_sha256 is not None and is_sha256(merged_tree_sha256), "merged tree")
    assert train_checkpoint_tree_sha256 is not None
    assert merged_path is not None and merged_tree_sha256 is not None
    adapter_dir = Path(train_checkpoint_dir) if train_checkpoint_dir is not None else Path("/nonexistent")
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

    Reuses P3 low-level ``_open_runtime_for_agent`` / ``outcome_from_episode_result`` only.
    Task payloads come exclusively from the P4 catalog (all scheduled IDs).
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
            state["arm"] = arm
            state["run"] = opened_run
            state["close"] = opened_close
            return cast(Callable[[Mapping[str, Any]], Any], opened_run)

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
        return cast(dict[str, Any], out)

    meta = {
        "factory": "plan030_p4_t3_live_eval.build_default_p4_live_eval_backend",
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
    all_records: list[dict[str, Any]] = []
    per_key: dict[str, int] = {}
    for key in EXECUTABLE_SCHEDULE_KEYS:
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
                    futures = [
                        pool.submit(_one, i, row) for i, row in enumerate(rows[1:], start=1)
                    ]
                    for fut in as_completed(futures):
                        idx, record = fut.result()
                        panel_records[idx] = record

        require(all(r is not None for r in panel_records), f"{key}: missing concurrent record")
        ordered = [r for r in panel_records if r is not None]
        for row, rec in zip(rows, ordered, strict=True):
            require(rec["episode_id"] == row["episode_id"], f"{key}: order drift")
        per_key[key] = len(ordered)
        all_records.extend(ordered)
        write_jsonl(eval_root / f"{key}_episodes.jsonl", ordered)
        write_json(
            eval_root / f"{key}_panel_manifest.json",
            {
                "schedule_key": key,
                "episode_count": len(ordered),
                "episode_concurrency": episode_concurrency,
            },
        )

    ids = [r["episode_id"] for r in all_records]
    require(len(ids) == TWO_ARM_EPISODES, f"episode count {len(ids)} != 4288")
    require(len(ids) == len(set(ids)), "duplicate episode_id")
    require(sum(per_key.values()) == TWO_ARM_EPISODES, "per-key sum")
    for arm in ARMS:
        prefix = "c15" if arm == "C15" else "c15_fwrp2"
        arm_n = sum(per_key[f"{prefix}_{p}"] for p in ("probe48", "hardval", "absdel32", "surface"))
        require(arm_n == PER_ARM_EPISODES, f"{arm} count")
    return {
        "total": len(all_records),
        "per_schedule": per_key,
        "records": all_records,
        "unique_episode_ids": len(set(ids)),
        "episode_concurrency": episode_concurrency,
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
    eval_root.mkdir(parents=True, exist_ok=True)
    write_json(eval_root / "probe48_reuse_invalidation.json", reuse_inv)
    write_json(eval_root / "task_catalog_proof.json", catalog_proof)
    if runtime_identity is not None:
        write_json(eval_root / "runtime_identity_gate.json", runtime_identity)
    if run_root_report is not None:
        write_json(eval_root / "run_root_binding.json", run_root_report)

    if backend is None:
        if cpu_dry_run:
            backend = synthetic_outcome_for_row
        else:
            assert merged_path is not None and merged_tree_sha256 is not None
            if _LIVE_EVAL_BACKEND_FACTORY is not None:
                backend = _LIVE_EVAL_BACKEND_FACTORY(
                    catalog=catalog,
                    c15_merged_path=Path(c15_merged_path or C15_MERGED_AGENT_PATH),
                    c15_fwrp2_merged_path=Path(merged_path),
                    c15_fwrp2_merged_tree_sha256=merged_tree_sha256,
                    train_adapter_tree_sha256=train_checkpoint_tree_sha256,
                    episode_concurrency=conc,
                )
            else:
                backend, factory_meta, close_live = build_default_p4_live_eval_backend(
                    catalog=catalog,
                    c15_merged_path=Path(c15_merged_path or C15_MERGED_AGENT_PATH),
                    c15_fwrp2_merged_path=Path(merged_path),
                    c15_fwrp2_merged_tree_sha256=merged_tree_sha256,
                    train_adapter_tree_sha256=train_checkpoint_tree_sha256,
                    episode_concurrency=conc,
                    require_cuda=True,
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
        "runtime_identity": runtime_identity,
        "run_root_binding": run_root_report,
        "freeze_contract_sha256": freeze_sha,
        "composition_sha256": comp_sha,
        "receipt_sha256": receipt_sha256 if is_sha256(receipt_sha256) else (
            receipt.get("receipt_sha256") if receipt else None
        ),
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
    args = parser.parse_args(list(argv) if argv is not None else None)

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
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
