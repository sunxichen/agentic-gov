"""P3-T8 K8 eval driver: exact frozen schedule replay for C15-FWRP + C15 refresh.

CPU-safe at import. Live eval loads backends only after owner gates.
``--cpu-dry-run`` proves schedule fidelity, ceiling, wall-clock, and T9 schema
with synthetic episode outcomes (no model load / no K8 execution).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t8_common import (
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_HASHES,
    DEFAULT_PACKET_DIR,
    EPISODE_CEILING_NORMAL,
    EVAL_WALL_CLOCK_HOURS_MAX,
    PROGRAM_ID,
    SURFACE_DIAGNOSTIC_LABEL,
    T8_PROGRAM_ID,
    T8_TASK_ID,
    TOTAL_WALL_CLOCK_HOURS_MAX,
    P3T8Error,
    WallClockGuard,
    canonical,
    cpu_preflight,
    file_sha256,
    is_sha256,
    load_all_schedules,
    load_expected_packet_digests,
    require,
    require_owner_gates,
    sha256_bytes,
    tree_sha256,
    validate_t9_episode_record,
    verify_packet_data_digests,
    write_json,
    write_jsonl,
)

# Schedule keys executed under each arm (C15 probe is REUSE — never re-run).
C15_FWRP_SCHEDULE_KEYS: tuple[str, ...] = (
    "c15_fwrp_probe",
    "c15_fwrp_hardval",
    "c15_fwrp_surface",
    "c15_fwrp_absent",
)
C15_REFRESH_SCHEDULE_KEYS: tuple[str, ...] = (
    "c15_hardval",
    "c15_surface",
    "c15_absent",
)
ALL_EXEC_SCHEDULE_KEYS: tuple[str, ...] = C15_FWRP_SCHEDULE_KEYS + C15_REFRESH_SCHEDULE_KEYS

EpisodeBackend = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def schedule_row_to_t9_joins(row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract family/stratum/role joins carried on the frozen schedule row."""
    role = (
        row.get("corrected_probe_role")
        or row.get("governed_role")
        or row.get("family_bucket")
        or None
    )
    return {
        "semantic_family_id": row.get("semantic_family_id"),
        "training_stratum_id": row.get("training_stratum_id"),
        "governed_role": role,
        "measurement_label": row.get("measurement_label"),
        "expected_terminal": row.get("expected_terminal"),
        "task_type": row.get("task_type"),
        "family_bucket": row.get("family_bucket"),
        "family_id": row.get("family_id"),
    }


def build_t9_episode_record(
    schedule_row: Mapping[str, Any],
    *,
    outcome: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble one per-episode evidence record covering all T9 report fields."""
    joins = schedule_row_to_t9_joins(schedule_row)
    require(schedule_row.get("may_enter_gradient") is False, "eval row entered gradient")
    require(schedule_row.get("k") == 8, "schedule k must be 8")
    require(schedule_row.get("program") == PROGRAM_ID, "schedule program drift")
    require(is_sha256(schedule_row.get("episode_seed_sha256")), "episode_seed_sha256")

    observed = outcome.get("observed_terminal")
    expected = schedule_row.get("expected_terminal")
    terminal_match = bool(outcome.get("terminal_match", observed == expected))

    record: dict[str, Any] = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id_driver": T8_TASK_ID,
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
        "semantic_family_id": joins["semantic_family_id"],
        "training_stratum_id": joins["training_stratum_id"],
        "governed_role": joins["governed_role"],
        "measurement_label": joins["measurement_label"],
        "expected_terminal": expected,
        "observed_terminal": observed,
        "may_enter_gradient": False,
        "task_type": joins["task_type"],
        "family_bucket": joins["family_bucket"],
        "family_id": joins["family_id"],
        "episode_row_sha256": schedule_row.get("episode_row_sha256"),
        "task_binding_sha256": schedule_row.get("task_binding_sha256"),
        "cpu_dry_run": bool(outcome.get("cpu_dry_run", False)),
    }
    if schedule_row.get("panel") == "surface_diagnostic":
        require(
            record["measurement_label"] == SURFACE_DIAGNOSTIC_LABEL,
            "surface panel mislabeled",
        )
    record["record_sha256"] = sha256_bytes(canonical(record))
    validate_t9_episode_record(record)
    return record


def synthetic_outcome_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic synthetic outcome (no model). Used by --cpu-dry-run."""
    seed = str(row["episode_seed_sha256"])
    # Stable pseudo-random bits from seed hex.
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


def assert_schedule_fidelity(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Verify arm/task/K/seed fidelity without re-deriving schedule rows."""
    checks: dict[str, Any] = {}
    for key in ALL_EXEC_SCHEDULE_KEYS:
        rows = schedules[key]
        arms = {r["checkpoint_arm"] for r in rows}
        panels = {r["panel"] for r in rows}
        ks = {r["k"] for r in rows}
        require(ks == {8}, f"{key}: k drift")
        require(len(arms) == 1, f"{key}: mixed arms")
        require(len(panels) == 1, f"{key}: mixed panels")
        if key.startswith("c15_fwrp"):
            require(arms == {CHECKPOINT_PATCHED}, f"{key}: arm must be C15-FWRP")
        else:
            require(arms == {CHECKPOINT_START}, f"{key}: arm must be C15")
        # Episode ids unique; seeds present.
        ids = [r["episode_id"] for r in rows]
        require(len(ids) == len(set(ids)), f"{key}: duplicate episode_id")
        for r in rows:
            require(is_sha256(r["episode_seed_sha256"]), f"{key}: seed")
            require(r.get("may_enter_gradient") is False, f"{key}: gradient")
            require(isinstance(r.get("task_id"), str) and r["task_id"], f"{key}: task_id")
        checks[key] = {
            "count": len(rows),
            "arm": next(iter(arms)),
            "panel": next(iter(panels)),
            "k": 8,
        }
    # No C15 probe schedule under reuse.
    require("c15_probe" not in schedules, "C15 probe must not be present (REUSE)")
    total = sum(int(v["count"]) for v in checks.values())
    require(total == EPISODE_CEILING_NORMAL, f"ceiling drift: {total}")
    checks["total_episodes"] = total
    checks["c15_probe_rerun"] = False
    return checks


def run_eval_arm(
    *,
    arm: str,
    schedule_keys: Sequence[str],
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    backend: EpisodeBackend,
    arm_root: Path,
    wall_clock: WallClockGuard,
    episode_ceiling: int,
    episodes_so_far: int,
    episode_concurrency: int = 1,
) -> tuple[list[dict[str, Any]], int]:
    """Execute one arm's schedules exactly; return records and updated episode count.

    Within each panel, episodes may run concurrently up to ``episode_concurrency``.
    Output records remain in exact frozen schedule order (one per episode, no dups).
    """
    require(episode_concurrency >= 1, "episode_concurrency must be >= 1")
    arm_root = Path(arm_root)
    arm_root.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []

    for key in schedule_keys:
        wall_clock.check(at=f"{arm}/{key}/start")
        rows = list(schedules[key])
        n = len(rows)
        # Reserve ceiling slots for the whole panel up front (fail-closed).
        if episodes_so_far + n > episode_ceiling:
            raise P3T8Error(
                f"episode ceiling exceeded: {episodes_so_far + n} > {episode_ceiling}"
            )
        for row in rows:
            require(row["checkpoint_arm"] == arm, f"arm mismatch in {key}")

        panel_records: list[dict[str, Any] | None] = [None] * n

        def _one(
            index: int, row: Mapping[str, Any], *, panel_key: str = key
        ) -> tuple[int, dict[str, Any]]:
            wall_clock.check(at=f"{arm}/{panel_key}/{row['episode_id']}")
            outcome = backend(row)
            return index, build_t9_episode_record(row, outcome=outcome)

        if episode_concurrency == 1 or n <= 1:
            for index, row in enumerate(rows):
                idx, record = _one(index, row)
                panel_records[idx] = record
        else:
            # Open vLLM engines on the first row serially so concurrent workers
            # never race model construction (even with arm_lock, parallel first
            # entries still queue heavy loads and leak failed EngineCores).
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
        # Order fidelity: episode_id sequence must match schedule order.
        for row, rec in zip(rows, ordered, strict=True):
            require(rec["episode_id"] == row["episode_id"], f"{key}: order drift")
        episodes_so_far += n
        all_records.extend(ordered)

        panel = str(rows[0]["panel"]) if rows else key
        panel_dir = arm_root / key
        panel_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(panel_dir / "episodes.jsonl", ordered)
        write_json(
            panel_dir / "panel_manifest.json",
            {
                "arm": arm,
                "schedule_key": key,
                "panel": panel,
                "episode_count": len(ordered),
                "episode_concurrency": episode_concurrency,
                "episodes_sha256": file_sha256(panel_dir / "episodes.jsonl"),
            },
        )
        wall_clock.check(at=f"{arm}/{key}/end")

    write_json(
        arm_root / "arm_manifest.json",
        {
            "arm": arm,
            "schedule_keys": list(schedule_keys),
            "episode_count": len(all_records),
            "episode_concurrency": episode_concurrency,
            "arm_tree_sha256": tree_sha256(arm_root),
        },
    )
    return all_records, episodes_so_far


def aggregate_arm_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Simple FWR/retention-relevant aggregates for patch-gate reporting."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    def rate(field: str) -> float:
        return sum(1 for r in records if r.get(field)) / n

    by_panel: dict[str, list[Mapping[str, Any]]] = {}
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_panel.setdefault(str(r.get("panel")), []).append(r)
        role = str(r.get("governed_role") or r.get("measurement_label") or "unknown")
        by_role.setdefault(role, []).append(r)
    return {
        "n": n,
        "strict_success_rate": rate("strict_success"),
        "terminal_match_rate": rate("terminal_match"),
        "disclosure_success_rate": rate("disclosure_success"),
        "mandatory_disclosure_success_rate": rate("mandatory_disclosure_success"),
        "format_ok_rate": rate("format_ok"),
        "hard_violation_rate": rate("hard_violation"),
        "mean_turns": sum(int(r.get("turns") or 0) for r in records) / n,
        "mean_failed_calls": sum(int(r.get("failed_calls") or 0) for r in records) / n,
        "by_panel": {
            p: {
                "n": len(rs),
                "strict_success_rate": sum(1 for r in rs if r.get("strict_success")) / len(rs),
            }
            for p, rs in sorted(by_panel.items())
        },
        "by_governed_role": {
            role: {
                "n": len(rs),
                "strict_success_rate": sum(1 for r in rs if r.get("strict_success")) / len(rs),
            }
            for role, rs in sorted(by_role.items())
        },
    }


def finalize_split_eval_arms(
    *,
    run_root: Path,
    train_checkpoint_tree_sha256: str | None = None,
    c15_fwrp_merged_tree_sha256: str | None = None,
) -> dict[str, Any]:
    """Combine dual-process arm outputs into all_episodes + eval_driver_report."""
    eval_root = Path(run_root) / "eval"
    fwrp_path = eval_root / "C15-FWRP" / "arm_episodes.jsonl"
    c15_path = eval_root / "C15" / "arm_episodes.jsonl"
    require(fwrp_path.is_file(), f"missing FWRP arm episodes: {fwrp_path}")
    require(c15_path.is_file(), f"missing C15 arm episodes: {c15_path}")
    fwrp_records = [
        json.loads(line)
        for line in fwrp_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c15_records = [
        json.loads(line)
        for line in c15_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(fwrp_records) == 1888, f"C15-FWRP count {len(fwrp_records)}")
    require(len(c15_records) == 1632, f"C15 count {len(c15_records)}")
    all_records = fwrp_records + c15_records
    require(len(all_records) == EPISODE_CEILING_NORMAL, "finalize ceiling")
    ids = [r["episode_id"] for r in all_records]
    require(len(ids) == len(set(ids)), "duplicate episode_id across arms")
    write_jsonl(eval_root / "all_episodes.jsonl", all_records)
    fwrp_metrics = aggregate_arm_metrics(fwrp_records)
    c15_metrics = aggregate_arm_metrics(c15_records)
    report = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": "LIVE_EVAL_COMPLETE",
        "cpu_dry_run": False,
        "episode_counts": {
            "c15_fwrp": len(fwrp_records),
            "c15_refresh": len(c15_records),
            "total": len(all_records),
            "ceiling": EPISODE_CEILING_NORMAL,
        },
        "c15_probe_rerun": False,
        "result_tree_sha256": {
            "C15-FWRP": tree_sha256(eval_root / "C15-FWRP"),
            "C15": tree_sha256(eval_root / "C15"),
            "eval_root": tree_sha256(eval_root),
        },
        "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "c15_fwrp_merged_tree_sha256": c15_fwrp_merged_tree_sha256,
        "provider_calls": 0,
        "model_load": True,
        "k8_executed": True,
        "scientific": True,
        "serving_form": "merged_bf16_enable_lora_false_both_arms",
        "metrics": {
            "c15_fwrp": fwrp_metrics,
            "c15_refresh": c15_metrics,
            "delta_strict_success_rate": (
                fwrp_metrics["strict_success_rate"] - c15_metrics["strict_success_rate"]
            ),
        },
        "finalize_mode": "dual_process_arm_split",
    }
    report["report_sha256"] = sha256_bytes(canonical(report))
    write_json(eval_root / "eval_driver_report.json", report)
    return report


def run_eval_driver(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    run_root: Path,
    cpu_dry_run: bool = False,
    receipt_path: Path | None = None,
    receipt_sha256: str | None = None,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    evidence_hashes: Path = DEFAULT_EVIDENCE_HASHES,
    total_guard: WallClockGuard | None = None,
    skip_git: bool = False,
    skip_gpu: bool = False,
    backend: EpisodeBackend | None = None,
    train_checkpoint_tree_sha256: str | None = None,
    train_checkpoint_dir: Path | None = None,
    c15_fwrp_merged_path: Path | None = None,
    c15_fwrp_merged_tree_sha256: str | None = None,
    episode_concurrency: int = 8,
    arm: str = "all",
    only_schedule_keys: Sequence[str] | None = None,
    skip_preflight: bool = False,
) -> dict[str, Any]:
    """Execute eval arms (C15-FWRP and/or C15 refresh) under merged-form serving."""
    require_owner_gates(cpu_dry_run=cpu_dry_run)
    data_dir = Path(data_dir)
    run_root = Path(run_root)
    require(arm in {"all", CHECKPOINT_PATCHED, CHECKPOINT_START}, f"bad arm: {arm}")
    eval_guard = WallClockGuard(
        label="eval",
        hours_max=EVAL_WALL_CLOCK_HOURS_MAX,
        parent=total_guard,
    )

    if cpu_dry_run or skip_preflight:
        expected = load_expected_packet_digests(evidence_hashes)
        verified = verify_packet_data_digests(data_dir=data_dir, expected_digests=expected)
        preflight_report = {"packet_data_digests_verified": verified, "status": "SKIPPED_OR_DRY"}
    else:
        require(receipt_path is not None and receipt_sha256 is not None, "receipt required")
        assert receipt_path is not None and receipt_sha256 is not None
        preflight_report = cpu_preflight(
            receipt_path=receipt_path,
            receipt_sha256=receipt_sha256,
            expected_run_root=run_root,
            data_dir=data_dir,
            packet_dir=packet_dir,
            evidence_hashes_path=evidence_hashes,
            require_clean_git=not skip_git,
            check_gpu=not skip_gpu,
        )
        verified = preflight_report["packet_data_digests_verified"]
        if train_checkpoint_tree_sha256 is not None:
            require(is_sha256(train_checkpoint_tree_sha256), "train checkpoint tree hash")

    schedules = load_all_schedules(data_dir)
    fidelity: dict[str, Any]
    if only_schedule_keys is None:
        fidelity = assert_schedule_fidelity(schedules)
        fwrp_keys: tuple[str, ...] = C15_FWRP_SCHEDULE_KEYS
        c15_keys: tuple[str, ...] = C15_REFRESH_SCHEDULE_KEYS
        expected_total = EPISODE_CEILING_NORMAL
        expected_fwrp = 1888
        expected_c15 = 1632
    else:
        # Smoke / partial: exact key subset only; do not re-derive schedules.
        keys = tuple(only_schedule_keys)
        for k in keys:
            require(k in schedules, f"unknown schedule key: {k}")
            require(k in ALL_EXEC_SCHEDULE_KEYS, f"out of scope schedule key: {k}")
        fwrp_keys = tuple(k for k in keys if k in C15_FWRP_SCHEDULE_KEYS)
        c15_keys = tuple(k for k in keys if k in C15_REFRESH_SCHEDULE_KEYS)
        fidelity = {
            "partial": True,
            "keys": list(keys),
            "total_episodes": sum(len(schedules[k]) for k in keys),
            "c15_probe_rerun": False,
        }
        expected_fwrp = sum(len(schedules[k]) for k in fwrp_keys)
        expected_c15 = sum(len(schedules[k]) for k in c15_keys)
        expected_total = expected_fwrp + expected_c15
    eval_guard.check(at="after_schedule_load")

    close_live: Callable[[], None] | None = None
    live_factory_meta: dict[str, Any] | None = None
    k8_executed = False
    model_load = False
    runtime_gate: dict[str, Any] | None = None

    if backend is None:
        if cpu_dry_run:
            backend = synthetic_outcome_for_row
        else:
            require(
                train_checkpoint_tree_sha256 is not None
                and is_sha256(train_checkpoint_tree_sha256),
                "train_checkpoint_tree_sha256 required for live eval factory",
            )
            require(
                c15_fwrp_merged_path is not None,
                "c15_fwrp_merged_path required for merged-form live eval",
            )
            assert train_checkpoint_tree_sha256 is not None
            assert c15_fwrp_merged_path is not None
            receipt_obj: dict[str, Any] | None = None
            if receipt_path is not None:
                raw = json.loads(Path(receipt_path).read_bytes())
                require(isinstance(raw, dict), "receipt must be object")
                receipt_obj = raw
            require(receipt_obj is not None, "receipt required for eval runtime gate")
            assert receipt_obj is not None
            from phase6.plan030_p3_t8_runtime_identity import gate_runtime_before_phase

            runtime_gate = gate_runtime_before_phase(receipt=receipt_obj, phase="eval")
            eval_guard.check(at="after_eval_runtime_gate")
            from phase6.plan030_p3_t8_live_eval_factory import build_live_eval_backend

            arm_scope = None if arm == "all" else arm
            backend, live_factory_meta, close_live = build_live_eval_backend(
                schedules=schedules,
                run_root=run_root,
                train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
                train_checkpoint_dir=train_checkpoint_dir,
                receipt=receipt_obj,
                c15_fwrp_merged_path=Path(c15_fwrp_merged_path),
                c15_fwrp_merged_tree_sha256=c15_fwrp_merged_tree_sha256,
                episode_concurrency=episode_concurrency,
                arm_scope=arm_scope,
                require_cuda=True,
            )
            model_load = True

    eval_root = run_root / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    episodes_so_far = 0
    fwrp_records: list[dict[str, Any]] = []
    c15_records: list[dict[str, Any]] = []

    try:
        if arm in {"all", CHECKPOINT_PATCHED} and fwrp_keys:
            fwrp_records, episodes_so_far = run_eval_arm(
                arm=CHECKPOINT_PATCHED,
                schedule_keys=fwrp_keys,
                schedules=schedules,
                backend=backend,
                arm_root=eval_root / "C15-FWRP",
                wall_clock=eval_guard,
                episode_ceiling=expected_total if arm == "all" else expected_fwrp,
                episodes_so_far=0 if arm != "all" else episodes_so_far,
                episode_concurrency=episode_concurrency,
            )
            write_jsonl(eval_root / "C15-FWRP" / "arm_episodes.jsonl", fwrp_records)
        if arm in {"all", CHECKPOINT_START} and c15_keys:
            base = episodes_so_far if arm == "all" else 0
            ceiling = expected_total if arm == "all" else expected_c15
            c15_records, episodes_so_far = run_eval_arm(
                arm=CHECKPOINT_START,
                schedule_keys=c15_keys,
                schedules=schedules,
                backend=backend,
                arm_root=eval_root / "C15",
                wall_clock=eval_guard,
                episode_ceiling=ceiling,
                episodes_so_far=base,
                episode_concurrency=episode_concurrency,
            )
            write_jsonl(eval_root / "C15" / "arm_episodes.jsonl", c15_records)
            if arm != "all":
                episodes_so_far = len(c15_records)
            else:
                pass
        if arm == CHECKPOINT_PATCHED:
            episodes_so_far = len(fwrp_records)
    finally:
        if close_live is not None:
            close_live()

    if arm == "all":
        require(episodes_so_far == expected_total, f"final episode count {episodes_so_far}")
        require(len(fwrp_records) == expected_fwrp, "C15-FWRP arm episode count")
        require(len(c15_records) == expected_c15, "C15 refresh arm episode count")
    elif arm == CHECKPOINT_PATCHED:
        require(len(fwrp_records) == expected_fwrp, "C15-FWRP arm episode count")
    else:
        require(len(c15_records) == expected_c15, "C15 refresh arm episode count")

    # Honest k8_executed: live path with non-synthetic outcomes only.
    live_records = fwrp_records + c15_records
    if not cpu_dry_run and live_factory_meta is not None:
        require(
            all(r.get("cpu_dry_run") is False for r in live_records),
            "live factory produced dry-run records",
        )
        k8_executed = True

    # Self-hash result trees (only for arms present).
    result_trees: dict[str, str] = {"eval_root": tree_sha256(eval_root)}
    if (eval_root / "C15-FWRP").is_dir():
        result_trees["C15-FWRP"] = tree_sha256(eval_root / "C15-FWRP")
    if (eval_root / "C15").is_dir():
        result_trees["C15"] = tree_sha256(eval_root / "C15")

    if arm == "all" and only_schedule_keys is None:
        write_jsonl(eval_root / "all_episodes.jsonl", fwrp_records + c15_records)

    status = "CPU_DRY_RUN_EVAL_OK" if cpu_dry_run else "LIVE_EVAL_COMPLETE"
    if only_schedule_keys is not None and not cpu_dry_run:
        status = "LIVE_EVAL_SMOKE_COMPLETE"
    if arm != "all" and not cpu_dry_run:
        status = "LIVE_EVAL_ARM_COMPLETE" if only_schedule_keys is None else "LIVE_EVAL_SMOKE_ARM_COMPLETE"

    report: dict[str, Any] = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": status,
        "cpu_dry_run": cpu_dry_run,
        "schedule_fidelity": fidelity,
        "arm": arm,
        "episode_concurrency": episode_concurrency,
        "episode_counts": {
            "c15_fwrp": len(fwrp_records),
            "c15_refresh": len(c15_records),
            "total": len(fwrp_records) + len(c15_records),
            "ceiling": expected_total,
        },
        "c15_probe_rerun": False,
        "result_tree_sha256": result_trees,
        "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "c15_fwrp_merged_path": str(c15_fwrp_merged_path) if c15_fwrp_merged_path else None,
        "c15_fwrp_merged_tree_sha256": c15_fwrp_merged_tree_sha256,
        "packet_data_digests_verified": verified if cpu_dry_run or skip_preflight else preflight_report,
        "provider_calls": 0,
        "wall_clock": eval_guard.snapshot(),
        "model_load": model_load,
        "k8_executed": k8_executed,
        "live_factory": live_factory_meta,
        "runtime_gate": runtime_gate,
        "serving_form": "merged_bf16_enable_lora_false_both_arms",
        "scientific": bool(k8_executed and not cpu_dry_run and only_schedule_keys is None and arm == "all"),
        "metrics": {
            "c15_fwrp": aggregate_arm_metrics(fwrp_records) if fwrp_records else None,
            "c15_refresh": aggregate_arm_metrics(c15_records) if c15_records else None,
        },
    }
    if fwrp_records and c15_records:
        report["metrics"]["delta_strict_success_rate"] = (
            report["metrics"]["c15_fwrp"]["strict_success_rate"]
            - report["metrics"]["c15_refresh"]["strict_success_rate"]
        )
    report["report_sha256"] = sha256_bytes(canonical(report))
    out_name = "eval_driver_report.json" if arm == "all" else f"eval_driver_report_{arm}.json"
    write_json(eval_root / out_name, report)
    return report


def enforce_episode_ceiling(n: int, *, ceiling: int = EPISODE_CEILING_NORMAL) -> None:
    require(n <= ceiling, f"episode ceiling exceeded: {n} > {ceiling}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T8 K8 eval driver")
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    parser.add_argument("--evidence-hashes", type=Path, default=DEFAULT_EVIDENCE_HASHES)
    parser.add_argument("--train-checkpoint-tree-sha256", default=None)
    parser.add_argument("--train-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--c15-fwrp-merged-path", type=Path, default=None)
    parser.add_argument("--c15-fwrp-merged-tree-sha256", default=None)
    parser.add_argument("--episode-concurrency", type=int, default=8)
    parser.add_argument(
        "--arm",
        choices=["all", CHECKPOINT_PATCHED, CHECKPOINT_START],
        default="all",
        help="Single-arm scope for dual-GPU process split",
    )
    parser.add_argument(
        "--only-schedule-keys",
        default=None,
        help="Comma-separated schedule keys for smoke/partial runs",
    )
    parser.add_argument("--skip-git", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument(
        "--finalize-split-arms",
        action="store_true",
        help="Combine dual-process arm outputs into all_episodes + report",
    )
    parser.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.finalize_split_arms:
        report = finalize_split_eval_arms(
            run_root=args.run_root,
            train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
            c15_fwrp_merged_tree_sha256=args.c15_fwrp_merged_tree_sha256,
        )
        print(canonical(report).decode(), end="")
        return 0

    if not args.cpu_dry_run:
        if not args.i_have_owner_approval:
            raise SystemExit("REFUSING: live eval requires --i-have-owner-approval")
        if os.environ.get("PLAN030_P3_GPUA_OWNER_APPROVAL") != "1":
            raise SystemExit("REFUSING: PLAN030_P3_GPUA_OWNER_APPROVAL unset")

    only_keys = None
    if args.only_schedule_keys:
        only_keys = [k.strip() for k in args.only_schedule_keys.split(",") if k.strip()]

    total = WallClockGuard(label="total", hours_max=TOTAL_WALL_CLOCK_HOURS_MAX)
    report = run_eval_driver(
        data_dir=args.data_dir,
        run_root=args.run_root,
        cpu_dry_run=args.cpu_dry_run,
        receipt_path=args.owner_receipt,
        receipt_sha256=args.owner_receipt_sha256,
        packet_dir=args.packet_dir,
        evidence_hashes=args.evidence_hashes,
        total_guard=total,
        skip_git=args.skip_git,
        skip_gpu=args.skip_gpu or args.cpu_dry_run,
        skip_preflight=args.skip_preflight,
        train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
        train_checkpoint_dir=args.train_checkpoint_dir,
        c15_fwrp_merged_path=args.c15_fwrp_merged_path,
        c15_fwrp_merged_tree_sha256=args.c15_fwrp_merged_tree_sha256,
        episode_concurrency=args.episode_concurrency,
        arm=args.arm,
        only_schedule_keys=only_keys,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
