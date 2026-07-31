"""P3-T8 K8 eval driver: exact frozen schedule replay for C15-FWRP + C15 refresh.

CPU-safe at import. Live eval loads backends only after owner gates.
``--cpu-dry-run`` proves schedule fidelity, ceiling, wall-clock, and T9 schema
with synthetic episode outcomes (no model load / no K8 execution).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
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
) -> tuple[list[dict[str, Any]], int]:
    """Execute one arm's schedules exactly; return records and updated episode count."""
    arm_root = Path(arm_root)
    arm_root.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []

    for key in schedule_keys:
        wall_clock.check(at=f"{arm}/{key}/start")
        rows = schedules[key]
        panel_records: list[dict[str, Any]] = []
        for row in rows:
            episodes_so_far += 1
            if episodes_so_far > episode_ceiling:
                raise P3T8Error(f"episode ceiling exceeded: {episodes_so_far} > {episode_ceiling}")
            wall_clock.check(at=f"{arm}/{key}/{row['episode_id']}")
            require(row["checkpoint_arm"] == arm, f"arm mismatch in {key}")
            outcome = backend(row)
            record = build_t9_episode_record(row, outcome=outcome)
            panel_records.append(record)
            all_records.append(record)

        panel = str(rows[0]["panel"]) if rows else key
        panel_dir = arm_root / key
        panel_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(panel_dir / "episodes.jsonl", panel_records)
        write_json(
            panel_dir / "panel_manifest.json",
            {
                "arm": arm,
                "schedule_key": key,
                "panel": panel,
                "episode_count": len(panel_records),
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
            "arm_tree_sha256": tree_sha256(arm_root),
        },
    )
    return all_records, episodes_so_far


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
) -> dict[str, Any]:
    """Execute both eval arms (C15-FWRP full + C15 refresh)."""
    require_owner_gates(cpu_dry_run=cpu_dry_run)
    data_dir = Path(data_dir)
    run_root = Path(run_root)
    eval_guard = WallClockGuard(
        label="eval",
        hours_max=EVAL_WALL_CLOCK_HOURS_MAX,
        parent=total_guard,
    )

    if cpu_dry_run:
        expected = load_expected_packet_digests(evidence_hashes)
        verified = verify_packet_data_digests(data_dir=data_dir, expected_digests=expected)
        preflight_report = None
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
    fidelity = assert_schedule_fidelity(schedules)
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
            assert train_checkpoint_tree_sha256 is not None
            receipt_obj: dict[str, Any] | None = None
            if receipt_path is not None:
                import json as _json

                raw = _json.loads(Path(receipt_path).read_bytes())
                require(isinstance(raw, dict), "receipt must be object")
                receipt_obj = raw
            # Pre-import dual-runtime / host-asset gate (eval interpreter phase).
            require(receipt_obj is not None, "receipt required for eval runtime gate")
            assert receipt_obj is not None
            from phase6.plan030_p3_t8_runtime_identity import gate_runtime_before_phase

            runtime_gate = gate_runtime_before_phase(receipt=receipt_obj, phase="eval")
            eval_guard.check(at="after_eval_runtime_gate")
            from phase6.plan030_p3_t8_live_eval_factory import build_live_eval_backend

            backend, live_factory_meta, close_live = build_live_eval_backend(
                schedules=schedules,
                run_root=run_root,
                train_checkpoint_tree_sha256=train_checkpoint_tree_sha256,
                receipt=receipt_obj,
                require_cuda=True,
            )
            model_load = True

    eval_root = run_root / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    episodes_so_far = 0

    try:
        fwrp_records, episodes_so_far = run_eval_arm(
            arm=CHECKPOINT_PATCHED,
            schedule_keys=C15_FWRP_SCHEDULE_KEYS,
            schedules=schedules,
            backend=backend,
            arm_root=eval_root / "C15-FWRP",
            wall_clock=eval_guard,
            episode_ceiling=EPISODE_CEILING_NORMAL,
            episodes_so_far=episodes_so_far,
        )
        c15_records, episodes_so_far = run_eval_arm(
            arm=CHECKPOINT_START,
            schedule_keys=C15_REFRESH_SCHEDULE_KEYS,
            schedules=schedules,
            backend=backend,
            arm_root=eval_root / "C15",
            wall_clock=eval_guard,
            episode_ceiling=EPISODE_CEILING_NORMAL,
            episodes_so_far=episodes_so_far,
        )
    finally:
        if close_live is not None:
            close_live()

    require(episodes_so_far == EPISODE_CEILING_NORMAL, f"final episode count {episodes_so_far}")
    require(len(fwrp_records) == 1888, "C15-FWRP arm episode count")
    require(len(c15_records) == 1632, "C15 refresh arm episode count")

    # Honest k8_executed: live path with non-synthetic outcomes only.
    if not cpu_dry_run:
        k8_executed = (
            any(r.get("cpu_dry_run") is False for r in (fwrp_records + c15_records)[:1])
            and live_factory_meta is not None
        )
        # All live records must be non-dry-run when factory is used.
        if live_factory_meta is not None:
            require(
                all(r.get("cpu_dry_run") is False for r in fwrp_records + c15_records),
                "live factory produced dry-run records",
            )
            k8_executed = True

    # Self-hash result trees.
    fwrp_tree = tree_sha256(eval_root / "C15-FWRP")
    c15_tree = tree_sha256(eval_root / "C15")
    write_jsonl(eval_root / "all_episodes.jsonl", fwrp_records + c15_records)

    report = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": "CPU_DRY_RUN_EVAL_OK" if cpu_dry_run else "LIVE_EVAL_COMPLETE",
        "cpu_dry_run": cpu_dry_run,
        "schedule_fidelity": fidelity,
        "episode_counts": {
            "c15_fwrp": len(fwrp_records),
            "c15_refresh": len(c15_records),
            "total": episodes_so_far,
            "ceiling": EPISODE_CEILING_NORMAL,
        },
        "c15_probe_rerun": False,
        "result_tree_sha256": {
            "C15-FWRP": fwrp_tree,
            "C15": c15_tree,
            "eval_root": tree_sha256(eval_root),
        },
        "train_checkpoint_tree_sha256": train_checkpoint_tree_sha256,
        "packet_data_digests_verified": verified if cpu_dry_run else preflight_report,
        "provider_calls": 0,
        "wall_clock": eval_guard.snapshot(),
        "model_load": model_load,
        "k8_executed": k8_executed,
        "live_factory": live_factory_meta,
        "runtime_gate": runtime_gate,
        "scientific": bool(k8_executed and not cpu_dry_run),
    }
    report["report_sha256"] = sha256_bytes(canonical(report))
    write_json(eval_root / "eval_driver_report.json", report)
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
    parser.add_argument("--skip-git", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.cpu_dry_run:
        if not args.i_have_owner_approval:
            raise SystemExit("REFUSING: live eval requires --i-have-owner-approval")
        if os.environ.get("PLAN030_P3_GPUA_OWNER_APPROVAL") != "1":
            raise SystemExit("REFUSING: PLAN030_P3_GPUA_OWNER_APPROVAL unset")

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
        train_checkpoint_tree_sha256=args.train_checkpoint_tree_sha256,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
