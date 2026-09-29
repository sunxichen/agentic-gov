"""P3-T8 owner-gated pipeline helpers: dry-run in-process; live is shell-split.

Live GPU-A must not call train+eval under one Python interpreter. The launch
script runs ART-venv train, then vLLM-venv eval, then this module's
``finalize_split_pipeline`` (CPU-safe) to emit PIPELINE_COMPLETE.

``run_pipeline`` remains for CPU dry-run wiring only; live invocation fails closed.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t8_common import (
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_HASHES,
    DEFAULT_PACKET_DIR,
    DEFAULT_T8_EVIDENCE_DIR,
    EPISODE_CEILING_NORMAL,
    OWNER_APPROVAL_ENV,
    OWNER_LAUNCH_ENV,
    T8_PROGRAM_ID,
    T8_TASK_ID,
    TOTAL_WALL_CLOCK_HOURS_MAX,
    P3T8Error,
    WallClockGuard,
    assert_gpu_idle,
    canonical,
    file_sha256,
    is_sha256,
    read_json,
    require,
    sha256_bytes,
    write_json,
)
from phase6.plan030_p3_t8_eval_driver import run_eval_driver
from phase6.plan030_p3_t8_train_driver import run_train_driver


def finalize_split_pipeline(
    *,
    run_root: Path,
    receipt_sha256: str | None = None,
    train_report_path: Path | None = None,
    eval_report_path: Path | None = None,
    skip_gpu: bool = False,
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    """CPU-safe finalizer after split train/eval processes write their reports.

    Emits PIPELINE_COMPLETE only when sft_executed and k8_executed are true,
    episode count is 3520, and C15 probe was not re-run.
    """
    run_root = Path(run_root)
    train_path = Path(train_report_path or (run_root / "train" / "train_driver_report.json"))
    eval_path = Path(eval_report_path or (run_root / "eval" / "eval_driver_report.json"))
    require(train_path.is_file(), f"train report missing: {train_path}")
    require(eval_path.is_file(), f"eval report missing: {eval_path}")
    train_report = read_json(train_path)
    eval_report = read_json(eval_path)

    train_result = train_report.get("train_result") or {}
    require(isinstance(train_result, Mapping), "train_result missing")
    assert isinstance(train_result, Mapping)
    train_tree = train_result.get("checkpoint_tree_sha256")
    require(is_sha256(train_tree), "train checkpoint_tree_sha256 invalid")
    # Eval must have been handed the exact train tree (no re-derivation).
    eval_bound = eval_report.get("train_checkpoint_tree_sha256")
    if eval_bound is not None:
        require(
            eval_bound == train_tree,
            f"eval train-tree handoff drift: train={train_tree} eval={eval_bound}",
        )

    require(
        eval_report.get("episode_counts", {}).get("total") == EPISODE_CEILING_NORMAL,
        "pipeline episode ceiling drift",
    )
    require(eval_report.get("c15_probe_rerun") is False, "C15 probe must not re-run")

    sft_executed = bool(train_result.get("sft_executed"))
    train_model_load = bool(train_result.get("model_load"))
    train_cuda = bool(train_result.get("cuda"))
    k8_executed = bool(eval_report.get("k8_executed"))
    eval_model_load = bool(eval_report.get("model_load"))
    model_load = train_model_load or eval_model_load
    cuda = train_cuda or (k8_executed and not cpu_dry_run)

    residual_gpu: dict[str, Any]
    if cpu_dry_run or skip_gpu:
        residual_gpu = {"status": "GPU_CHECK_SKIPPED_DRY_RUN", "active_pids": []}
    else:
        residual_gpu = assert_gpu_idle()

    if cpu_dry_run:
        status = "CPU_DRY_RUN_PIPELINE_OK"
    elif sft_executed and k8_executed:
        status = "PIPELINE_COMPLETE"
    else:
        status = "PIPELINE_PARTIAL_EXECUTION_NOT_SCIENTIFIC"
        require(
            False,
            "PIPELINE_COMPLETE requires sft_executed and k8_executed both true "
            f"(sft_executed={sft_executed}, k8_executed={k8_executed})",
        )

    pack = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": status,
        "cpu_dry_run": cpu_dry_run,
        "execution_mode": "split_process" if not cpu_dry_run else "in_process_dry_run",
        "run_root": str(run_root),
        "receipt_sha256": receipt_sha256,
        "train_report_sha256": train_report.get("report_sha256"),
        "eval_report_sha256": eval_report.get("report_sha256"),
        "train_checkpoint_tree_sha256": train_tree,
        "eval_result_tree_sha256": eval_report.get("result_tree_sha256"),
        "episode_counts": eval_report.get("episode_counts"),
        "lora_resolution": train_report.get("lora_resolution"),
        "train_backend": train_result.get("backend"),
        "residual_gpu": residual_gpu,
        "provider_calls": 0,
        "cuda": cuda,
        "model_load": model_load,
        "sft": sft_executed,
        "k8": k8_executed,
        "sft_executed": sft_executed,
        "k8_executed": k8_executed,
        "execution_authorized": bool(sft_executed and k8_executed and not cpu_dry_run),
        "not_authorized": [
            "Bridge-32",
            "GRPO",
            "C20-FWRP",
            "C25-FWRP",
            "full_hard_val_v2",
        ],
    }
    pack["pipeline_sha256"] = sha256_bytes(canonical(pack))
    write_json(run_root / "pipeline_report.json", pack)
    return pack


def run_pipeline(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    run_root: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    evidence_hashes: Path = DEFAULT_EVIDENCE_HASHES,
    cpu_dry_run: bool = False,
    skip_git: bool = False,
    skip_gpu: bool = False,
    require_launch_env: bool = True,
    allow_in_process_live: bool = False,
) -> dict[str, Any]:
    """CPU dry-run in-process sequence, or refuse live in-process by default.

    Live scientific execution must use the split shell (ART train python +
    vLLM eval python). Set ``allow_in_process_live`` only for controlled tests.
    """
    if not cpu_dry_run and not allow_in_process_live:
        raise P3T8Error(
            "REFUSING: live T8 must use split ART-train / vLLM-eval processes "
            "(launch_gpua_fwrp.sh). In-process run_pipeline is CPU dry-run only."
        )

    if not cpu_dry_run:
        if os.environ.get(OWNER_APPROVAL_ENV) != "1":
            raise P3T8Error(f"REFUSING: {OWNER_APPROVAL_ENV} unset")
        if require_launch_env and os.environ.get(OWNER_LAUNCH_ENV) != "1":
            raise P3T8Error(f"REFUSING: {OWNER_LAUNCH_ENV} unset")

    run_root = Path(run_root)
    total = WallClockGuard(label="total", hours_max=TOTAL_WALL_CLOCK_HOURS_MAX)

    if not cpu_dry_run and not skip_gpu:
        assert_gpu_idle()

    if not run_root.exists():
        run_root.mkdir(parents=True, mode=0o700)
    elif not cpu_dry_run:
        residual = [p for p in run_root.iterdir() if not p.name.startswith(".")]
        require(not residual, f"run_root must be empty for fresh pipeline: {run_root}")

    train_report = run_train_driver(
        data_dir=data_dir,
        run_root=run_root,
        cpu_dry_run=cpu_dry_run,
        receipt_path=receipt_path if not cpu_dry_run else None,
        receipt_sha256=receipt_sha256 if not cpu_dry_run else None,
        packet_dir=packet_dir,
        evidence_hashes=evidence_hashes,
        total_guard=total,
        skip_git=skip_git or cpu_dry_run,
        skip_gpu=skip_gpu or cpu_dry_run,
    )
    total.check(at="after_train")
    train_tree = train_report["train_result"]["checkpoint_tree_sha256"]
    require(isinstance(train_tree, str) and len(train_tree) == 64, "train tree hash")
    write_json(
        run_root / "train" / "handoff_checkpoint_tree.json",
        {"train_checkpoint_tree_sha256": train_tree},
    )

    run_eval_driver(
        data_dir=data_dir,
        run_root=run_root,
        cpu_dry_run=cpu_dry_run,
        receipt_path=receipt_path if not cpu_dry_run else None,
        receipt_sha256=receipt_sha256 if not cpu_dry_run else None,
        packet_dir=packet_dir,
        evidence_hashes=evidence_hashes,
        total_guard=total,
        skip_git=skip_git or cpu_dry_run,
        skip_gpu=skip_gpu or cpu_dry_run,
        train_checkpoint_tree_sha256=train_tree,
    )
    total.check(at="after_eval")

    pack = finalize_split_pipeline(
        run_root=run_root,
        receipt_sha256=receipt_sha256 if not cpu_dry_run else None,
        skip_gpu=skip_gpu or cpu_dry_run,
        cpu_dry_run=cpu_dry_run,
    )
    pack["wall_clock_total"] = total.snapshot()
    pack["execution_mode"] = "in_process_dry_run" if cpu_dry_run else "in_process_live_test_only"
    pack["pipeline_sha256"] = sha256_bytes(
        canonical({k: v for k, v in pack.items() if k != "pipeline_sha256"})
    )
    write_json(run_root / "pipeline_report.json", pack)
    return pack


def write_driver_build_evidence(
    *,
    evidence_dir: Path = DEFAULT_T8_EVIDENCE_DIR,
    module_paths: Sequence[Path],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Additive CPU build receipt for the T8 driver modules (no execution side effects)."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for path in module_paths:
        path = Path(path)
        require(path.is_file(), f"module missing: {path}")
        rel = path.name
        files[rel] = file_sha256(path)

    receipt = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": "CPU_DRIVER_BUILD_COMPLETE_EXECUTION_NOT_AUTHORIZED",
        "execution_authorized": False,
        "cuda": False,
        "model_load": False,
        "sft": False,
        "k8": False,
        "eval_execution": False,
        "provider_calls": 0,
        "module_files": files,
        "frozen_packet_data_dir": "phase6/data/plan030_p3_t6_packet_v1",
        "frozen_packet_unmodified": True,
        "episode_ceiling": EPISODE_CEILING_NORMAL,
        "lora_resolution_rule": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
        "lora_lineage_pin": {"lora_rank": 128, "lora_alpha": 64},
        "extra": extra or {},
    }
    receipt["receipt_sha256"] = sha256_bytes(
        canonical({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    )
    write_json(evidence_dir / "cpu_build_receipt.json", receipt)
    files["cpu_build_receipt.json"] = file_sha256(evidence_dir / "cpu_build_receipt.json")
    write_json(evidence_dir / "hashes.json", {"files": files})
    return {
        "evidence_dir": str(evidence_dir),
        "files": files,
        "receipt_sha256": receipt["receipt_sha256"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T8 pipeline / split finalizer")
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--finalize-split", action="store_true")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    parser.add_argument("--evidence-hashes", type=Path, default=DEFAULT_EVIDENCE_HASHES)
    parser.add_argument("--skip-git", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    parser.add_argument("--i-have-owner-launch-approval", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.finalize_split:
        pack = finalize_split_pipeline(
            run_root=args.run_root,
            receipt_sha256=args.owner_receipt_sha256,
            skip_gpu=args.skip_gpu or args.cpu_dry_run,
            cpu_dry_run=args.cpu_dry_run,
        )
        print(canonical(pack).decode(), end="")
        return 0

    if not args.cpu_dry_run:
        if not args.i_have_owner_approval or not args.i_have_owner_launch_approval:
            raise SystemExit("REFUSING: live pipeline requires both owner approval flags")
        if not args.owner_receipt or not args.owner_receipt_sha256:
            raise SystemExit("REFUSING: owner receipt required for live pipeline")
        raise SystemExit(
            "REFUSING: live T8 must use split shell launch (ART train + vLLM eval); "
            "use --cpu-dry-run or --finalize-split"
        )

    pack = run_pipeline(
        receipt_path=args.owner_receipt or Path("/dev/null"),
        receipt_sha256=args.owner_receipt_sha256 or ("0" * 64),
        run_root=args.run_root,
        data_dir=args.data_dir,
        packet_dir=args.packet_dir,
        evidence_hashes=args.evidence_hashes,
        cpu_dry_run=args.cpu_dry_run,
        skip_git=args.skip_git,
        skip_gpu=args.skip_gpu or args.cpu_dry_run,
        require_launch_env=not args.cpu_dry_run,
    )
    print(canonical(pack).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
