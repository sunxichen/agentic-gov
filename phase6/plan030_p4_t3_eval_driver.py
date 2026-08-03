"""P4-T3 eval driver scaffold: two-arm schedules + formal-26 hard-val reporting slice.

CPU-safe. Consumes only the 8 executable arm schedules. Formal Escalate-v2 metrics
are computed by filtering hard_val episode results by the reporting-subset task_ids.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_packet import (
    ARMS,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    EXECUTABLE_SCHEDULE_KEYS,
    FORMAL_HELDOUT_ESCALATE_V2_TASKS,
    FORMAL_HELDOUT_EXECUTION_MODE,
    PER_ARM_EPISODES,
    PROGRAM_ID,
    REPO_ROOT,
    STALE_FORMAL_SCHEDULE_NAMES,
    T9_EPISODE_REQUIRED_FIELDS,
    TASK_ID,
    TWO_ARM_EPISODES,
    P4T3Error,
    assert_execution_fail_closed,
    build_execution_gate,
    canonical,
    read_json,
    read_jsonl,
    require,
)
from phase6.plan030_p4_t3_train_driver import (
    composition_sha256,
    load_owner_gpu_c_receipt,
    load_packet_freeze,
    validate_owner_gpu_c_receipt,
)

SCHEMA_VERSION = 1
DRIVER_PROGRAM_ID = "plan030_p4_t3_eval_driver_v1"
DEFAULT_DRIVER_EVIDENCE = REPO_ROOT / "phase6/artifacts/plan030_p4_t3_driver_evidence"


def load_executable_schedules(
    *, data_dir: Path = DEFAULT_DATA_DIR
) -> dict[str, list[dict[str, Any]]]:
    data_dir = Path(data_dir)
    manifest = read_json(data_dir / "schedule_manifest.json")
    files_raw = manifest.get("files")
    require(isinstance(files_raw, Mapping), "schedule_manifest.files required")
    assert isinstance(files_raw, Mapping)
    files = {str(k): str(v) for k, v in files_raw.items()}
    require(set(files) == set(EXECUTABLE_SCHEDULE_KEYS), "executable schedule key drift")
    out: dict[str, list[dict[str, Any]]] = {}
    for key in EXECUTABLE_SCHEDULE_KEYS:
        rel = files[key]
        rows = read_jsonl(data_dir / rel)
        out[key] = rows
    for stale in STALE_FORMAL_SCHEDULE_NAMES:
        require(
            not (data_dir / "schedules" / stale).exists(),
            f"stale formal schedule must not exist: {stale}",
        )
    total = sum(len(v) for v in out.values())
    require(total == TWO_ARM_EPISODES, f"two-arm total {total} != {TWO_ARM_EPISODES}")
    return out


def load_formal_reporting_subset(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    subset = read_json(Path(data_dir) / "formal_heldout_escalate_v2_reporting_subset.json")
    require(subset.get("execution_mode") == FORMAL_HELDOUT_EXECUTION_MODE, "subset mode")
    require(subset.get("task_count") == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "subset count")
    task_ids = subset.get("task_ids")
    require(isinstance(task_ids, list), "task_ids list")
    assert isinstance(task_ids, list)
    require(len(task_ids) == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "task_ids")
    members = subset.get("members")
    require(isinstance(members, list) and bool(members), "subset members")
    assert isinstance(members, list)
    for m in members:
        require(isinstance(m, Mapping), "member mapping")
        assert isinstance(m, Mapping)
        require(m.get("fresh_episode_seeds_defined") is False, "no fresh seeds")
        require(m.get("inherits_hard_val_episode_seeds") is True, "inherit hardval seeds")
    return subset


def slice_formal_from_hardval_episodes(
    hardval_episodes: Sequence[Mapping[str, Any]],
    *,
    formal_task_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Filter hard-val episode *results* to formal-26 task_ids (reporting only)."""
    wanted = set(formal_task_ids)
    require(len(wanted) == FORMAL_HELDOUT_ESCALATE_V2_TASKS, "formal id set size")
    sliced = [dict(ep) for ep in hardval_episodes if str(ep.get("task_id")) in wanted]
    # Expect K=8 samples per formal task when full hardval results are present.
    return sliced


def cpu_preflight(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    data_dir = Path(data_dir)
    schedules = load_executable_schedules(data_dir=data_dir)
    subset = load_formal_reporting_subset(data_dir=data_dir)
    budget = read_json(data_dir / "eval_budget.json")
    require(budget["per_arm_episodes"] == PER_ARM_EPISODES == 2144, "budget per-arm")
    require(budget["two_arm_episodes"] == TWO_ARM_EPISODES == 4288, "budget two-arm")
    require(budget["executable_panels_per_arm"] == 4, "4 panels")
    require(
        budget["panels"]["formal_heldout_escalate_v2"]["executable"] is False,
        "formal not executable",
    )
    # Formal ids ⊆ hardval schedule task_ids.
    hardval_ids = {str(r["task_id"]) for r in schedules["c15_hardval"]}
    formal_ids = [str(t) for t in subset["task_ids"]]
    require(set(formal_ids).issubset(hardval_ids), "formal not subset of hardval")
    # No duplicate formal executable episodes.
    require(len(schedules) == 8, "8 schedules")
    for arm in ARMS:
        prefix = "c15" if arm == "C15" else "c15_fwrp2"
        arm_n = (
            len(schedules[f"{prefix}_probe48"])
            + len(schedules[f"{prefix}_hardval"])
            + len(schedules[f"{prefix}_absdel32"])
            + len(schedules[f"{prefix}_surface"])
        )
        require(arm_n == PER_ARM_EPISODES, f"{arm} episodes")
    gate = assert_execution_fail_closed(build_execution_gate())
    return {
        "schema_version": SCHEMA_VERSION,
        "driver_program": DRIVER_PROGRAM_ID,
        "status": "CPU_EVAL_PREFLIGHT_PASS_EXECUTION_NOT_AUTHORIZED",
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "arms": list(ARMS),
        "executable_schedules": 8,
        "per_arm_episodes": PER_ARM_EPISODES,
        "two_arm_episodes": TWO_ARM_EPISODES,
        "formal_heldout": {
            "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
            "task_count": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
            "subset_of_hardval": True,
            "additional_episodes": 0,
            "fresh_episode_seeds": False,
        },
        "t9_episode_required_fields": list(T9_EPISODE_REQUIRED_FIELDS),
        "execution_gate": gate["status"],
        "execution_authorized": False,
        "eval_executed": False,
        "k8_executed": False,
        "model_load": False,
        "cuda": False,
        "provider_calls": 0,
    }


def dry_run_formal_slice(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """CPU dry-run: demonstrate formal metrics filter over hardval schedule rows."""
    schedules = load_executable_schedules(data_dir=data_dir)
    subset = load_formal_reporting_subset(data_dir=data_dir)
    # Use schedule rows as stand-ins for episode results (task_id/sample_index only).
    for arm_key in ("c15_hardval", "c15_fwrp2_hardval"):
        sliced = slice_formal_from_hardval_episodes(
            schedules[arm_key], formal_task_ids=subset["task_ids"]
        )
        require(
            len(sliced) == FORMAL_HELDOUT_ESCALATE_V2_TASKS * 8,
            f"{arm_key} formal slice must be 208 rows from hardval schedule",
        )
        seeds = {r.get("episode_seed_sha256") for r in sliced}
        # Seeds come from hardval panel, not a separate formal panel.
        require(all(r.get("panel") == "hard_val_v1_prime" for r in sliced), "panel must be hardval")
        require(len(seeds) == len(sliced), "unique hardval seeds retained")
    return {
        "status": "DRY_RUN_FORMAL_SLICE_OK",
        "formal_tasks": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
        "episodes_per_arm_from_hardval_slice": FORMAL_HELDOUT_ESCALATE_V2_TASKS * 8,
        "execution_mode": FORMAL_HELDOUT_EXECUTION_MODE,
        "fresh_formal_schedule_present": False,
        "eval_executed": False,
    }


def execute_eval(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    freeze = load_packet_freeze(data_dir=data_dir)
    comp_sha = composition_sha256(data_dir=data_dir)
    if receipt is None:
        receipt = load_owner_gpu_c_receipt(evidence_dir=evidence_dir)
    validate_owner_gpu_c_receipt(
        receipt,
        freeze_contract_sha256=str(freeze["freeze_contract_sha256"]),
        composition_sha256_value=comp_sha,
    )
    raise P4T3Error(
        "GPU-C receipt validated bindings, but live K8/eval is not executed "
        "from the CPU packet module. Use the authorized GPU session launcher."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 eval driver (CPU default)")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.preflight:
        print(canonical(cpu_preflight(data_dir=args.data_dir)).decode(), end="")
        return 0
    if args.dry_run:
        pre = cpu_preflight(data_dir=args.data_dir)
        dry = dry_run_formal_slice(data_dir=args.data_dir)
        print(canonical({"preflight": pre, "dry_run": dry}).decode(), end="")
        return 0
    if args.execute:
        try:
            execute_eval(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        except P4T3Error as exc:
            print(
                canonical(
                    {
                        "status": "EXECUTE_FAIL_CLOSED",
                        "error": type(exc).__name__,
                        "message": str(exc)[:300],
                        "eval_executed": False,
                        "k8_executed": False,
                    }
                ).decode(),
                end="",
            )
            return 2
        return 0

    print(
        canonical(
            {
                "status": "DRIVER_IDLE",
                "driver_program": DRIVER_PROGRAM_ID,
                "program": PROGRAM_ID,
                "per_arm_episodes": PER_ARM_EPISODES,
                "two_arm_episodes": TWO_ARM_EPISODES,
                "execution_authorized": False,
            }
        ).decode(),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
