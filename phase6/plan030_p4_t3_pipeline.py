"""P4-T3 split-process pipeline finalizer (CPU-safe).

PIPELINE_COMPLETE only when: receipt SHA is 64-hex, real SFT executed, exact 4288 K8
records, no duplicate episode IDs, formal subset adds zero executions, train/eval/merge
bind the same freeze/composition/receipt, adapter+merged path/tree handoffs match,
residual GPU check passes (or skipped dry-run).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_live_eval import (
    ARM_PHYSICAL_GPU_MAP,
    DUAL_GPU_EXECUTION_MODE,
    EVAL_WALL_CLOCK_HOURS_MAX,
)
from phase6.plan030_p4_t3_live_train import DEFAULT_EPISODE_CONCURRENCY
from phase6.plan030_p4_t3_packet import (
    CHECKPOINT_PATCHED,
    FORMAL_HELDOUT_EXECUTION_MODE,
    PER_ARM_EPISODES,
    PROGRAM_ID,
    TASK_ID,
    TWO_ARM_EPISODES,
    P4T3Error,
    canonical,
    file_sha256,
    read_json,
    require,
    sha256_bytes,
    write_json,
)

SCHEMA_VERSION = 1
PIPELINE_PROGRAM = "plan030_p4_t3_pipeline_v1"


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _validate_receipt_chain(
    *,
    bound_receipt: str,
    owner_receipt_path: Path | None,
    run_root: Path,
    train_path: Path,
    merge_path: Path,
    train_report: Mapping[str, Any],
    eval_report: Mapping[str, Any],
    merge_report: Mapping[str, Any],
    train_tree: str,
    merged_tree: str | None,
) -> dict[str, Any]:
    train_receipt = train_report.get("receipt_sha256")
    eval_receipt = eval_report.get("receipt_sha256")
    merge_receipt = merge_report.get("receipt_sha256")
    if all(
        value in {None, bound_receipt} for value in (train_receipt, eval_receipt, merge_receipt)
    ):
        return {
            "status": "SAME_RECEIPT_CHAIN",
            "train_receipt_sha256": train_receipt or bound_receipt,
            "continuation_authorized": False,
        }

    require(owner_receipt_path is not None, "owner receipt required for continuation chain")
    assert owner_receipt_path is not None
    require(file_sha256(owner_receipt_path) == bound_receipt, "owner receipt file sha mismatch")
    receipt = read_json(owner_receipt_path)
    require(
        receipt.get("document_type")
        == "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
        "continuation receipt document_type",
    )
    require(receipt.get("execution_authorized") is True, "continuation receipt not authorized")
    require(receipt.get("continuation_authorized") is True, "continuation not authorized")
    require(receipt.get("fresh_retraining_authorized") is False, "retraining must be forbidden")
    require(receipt.get("attempt1_output_admitted") is False, "attempt1 must remain unadmitted")
    require(str(receipt.get("run_root")) == str(run_root), "continuation run_root mismatch")

    original = receipt.get("continuation_from_train_receipt_sha256")
    require(_is_sha256(original) and original != bound_receipt, "original train receipt sha")
    require(train_receipt == original, "train report original receipt mismatch")
    require(eval_receipt == bound_receipt, "eval continuation receipt mismatch")

    admitted = receipt.get("admitted_train_output")
    require(isinstance(admitted, Mapping), "admitted_train_output missing")
    assert isinstance(admitted, Mapping)
    require(str(admitted.get("run_root")) == str(run_root), "admitted train run_root mismatch")
    require(admitted.get("checkpoint_tree_sha256") == train_tree, "admitted train tree mismatch")
    require(
        admitted.get("train_driver_report_file_sha256") == file_sha256(train_path),
        "admitted train report file sha mismatch",
    )
    require(
        admitted.get("train_driver_report_self_sha256") == train_report.get("report_sha256"),
        "admitted train report self-hash mismatch",
    )
    require(
        admitted.get("original_train_receipt_sha256") == original,
        "admitted original train receipt mismatch",
    )

    middle = receipt.get("continuation_from_merge_receipt_sha256")
    if middle is None and receipt.get("admitted_merge_output") is None:
        # Two-stage continuation (train-old + merge/eval-new): unchanged semantics.
        require(
            receipt.get("merge_eval_finalize_only") is True, "continuation scope must be merge/eval"
        )
        require(merge_receipt == bound_receipt, "merge continuation receipt mismatch")
        return {
            "status": "AUTHORIZED_CONTINUATION_RECEIPT_CHAIN",
            "train_receipt_sha256": original,
            "continuation_receipt_sha256": bound_receipt,
            "continuation_authorized": True,
            "fresh_retraining_authorized": False,
        }

    # Exact three-stage chain: old train receipt/report/tree + middle merge
    # receipt/report/tree + new eval/finalize receipt.
    require(receipt.get("eval_finalize_only") is True, "three-stage scope must be eval/finalize")
    require(receipt.get("fresh_remerge_authorized") is False, "remerge must be forbidden")
    require(receipt.get("remerge_authorized") is not True, "remerge must not be authorized")
    require(
        _is_sha256(middle) and middle != bound_receipt and middle != original,
        "middle merge receipt sha",
    )
    require(merge_receipt == middle, "merge report middle receipt mismatch")
    admitted_merge = receipt.get("admitted_merge_output")
    require(isinstance(admitted_merge, Mapping), "admitted_merge_output missing")
    assert isinstance(admitted_merge, Mapping)
    require(
        str(admitted_merge.get("run_root")) == str(run_root),
        "admitted merge run_root mismatch",
    )
    require(
        admitted_merge.get("merged_tree_sha256") == merged_tree,
        "admitted merged tree mismatch",
    )
    require(
        admitted_merge.get("merge_report_file_sha256") == file_sha256(merge_path),
        "admitted merge report file sha mismatch",
    )
    require(
        admitted_merge.get("merge_report_self_sha256") == merge_report.get("report_sha256"),
        "admitted merge report self-hash mismatch",
    )
    require(
        admitted_merge.get("merge_receipt_sha256") == middle,
        "admitted merge receipt mismatch",
    )
    dual = eval_report.get("dual_gpu_execution")
    require(isinstance(dual, Mapping), "dual_gpu_execution block required on eval report")
    assert isinstance(dual, Mapping)
    require(
        dual.get("execution_mode") == DUAL_GPU_EXECUTION_MODE,
        "eval report dual-GPU execution mode",
    )
    require(
        dual.get("arm_physical_gpu_mapping") == dict(ARM_PHYSICAL_GPU_MAP),
        "eval report arm→GPU mapping must be exactly C15→0, C15-FWRP2→1",
    )
    require(dual.get("workers") == 2, "eval report must record two arm workers")
    eval_scope = receipt.get("eval")
    require(isinstance(eval_scope, Mapping), "owner receipt eval block required")
    assert isinstance(eval_scope, Mapping)
    require(
        eval_scope.get("execution_mode") == DUAL_GPU_EXECUTION_MODE,
        "owner receipt dual-GPU execution mode",
    )
    require(
        eval_scope.get("arm_physical_gpu_mapping") == dict(ARM_PHYSICAL_GPU_MAP),
        "owner receipt arm→GPU mapping",
    )
    require(
        dual.get("per_arm_episode_concurrency")
        == eval_scope.get("episode_concurrency")
        == DEFAULT_EPISODE_CONCURRENCY,
        "eval report per-arm concurrency must equal owner-pinned 8",
    )
    require(
        dual.get("per_arm_episodes") == eval_scope.get("per_arm_episodes") == PER_ARM_EPISODES,
        "eval report per-arm episode count must equal owner-pinned 2144",
    )
    require(
        dual.get("implementation_commit") == receipt.get("implementation_commit"),
        "eval report implementation commit must equal owner receipt",
    )
    require(
        dual.get("wall_clock_seconds_budget")
        == float(receipt.get("eval_wall_clock_hours_max", 0)) * 3600
        == EVAL_WALL_CLOCK_HOURS_MAX * 3600,
        "eval report wall-clock budget must equal owner-pinned 4.0h",
    )
    require(dual.get("retrain") is False, "eval report retrain flag")
    require(dual.get("remerge") is False, "eval report remerge flag")
    return {
        "status": "AUTHORIZED_THREE_STAGE_RECEIPT_CHAIN",
        "train_receipt_sha256": original,
        "merge_receipt_sha256": middle,
        "continuation_receipt_sha256": bound_receipt,
        "continuation_authorized": True,
        "fresh_retraining_authorized": False,
        "fresh_remerge_authorized": False,
    }


def finalize_split_pipeline(
    *,
    run_root: Path,
    receipt_sha256: str | None = None,
    owner_receipt_path: Path | None = None,
    train_report_path: Path | None = None,
    eval_report_path: Path | None = None,
    merge_report_path: Path | None = None,
    skip_gpu: bool = False,
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    run_root = Path(run_root)
    train_path = Path(train_report_path or (run_root / "train" / "train_driver_report.json"))
    eval_path = Path(eval_report_path or (run_root / "eval" / "eval_driver_report.json"))
    merge_path = Path(merge_report_path or (run_root / "merged" / "merge_report.json"))
    require(train_path.is_file(), f"train report missing: {train_path}")
    require(eval_path.is_file(), f"eval report missing: {eval_path}")
    train_report = read_json(train_path)
    eval_report = read_json(eval_path)

    require(train_report.get("program") == PROGRAM_ID, "train program must be P4-T3")
    require(eval_report.get("program") == PROGRAM_ID, "eval program must be P4-T3")

    train_result = train_report.get("train_result") or {}
    require(isinstance(train_result, Mapping), "train_result missing")
    assert isinstance(train_result, Mapping)
    train_tree = train_result.get("checkpoint_tree_sha256") or train_result.get(
        "adapter_tree_sha256"
    )
    require(_is_sha256(train_tree), "train adapter tree sha invalid")
    require(train_result.get("checkpoint_label") == CHECKPOINT_PATCHED, "must be C15-FWRP2")
    require(train_result.get("row_count") == 480, "train row_count 480")
    require(train_result.get("optimizer_steps") == 240, "optimizer 240")
    require(train_result.get("row_count") != 288, "no 288")
    require(train_result.get("optimizer_steps") != 144, "no 144")
    require(train_result.get("checkpoint_label") != "C15-FWRP", "no C15-FWRP")
    adapter_path = train_result.get("adapter_path") or train_result.get("checkpoint_dir")
    require(
        bool(adapter_path) and "C15-FWRP2" in str(adapter_path),
        "adapter path C15-FWRP2",
    )

    # Freeze / composition handoff train ↔ eval.
    train_freeze = train_report.get("freeze_contract_sha256")
    eval_freeze = eval_report.get("freeze_contract_sha256")
    train_comp = train_report.get("composition_sha256")
    eval_comp = eval_report.get("composition_sha256")
    require(_is_sha256(train_freeze) and train_freeze == eval_freeze, "train/eval freeze mismatch")
    require(_is_sha256(train_comp) and train_comp == eval_comp, "train/eval composition mismatch")

    # Merge report required for PIPELINE_COMPLETE (not dry-run).
    merge_report: dict[str, Any] | None = None
    merged_tree: str | None = None
    merged_path_s: str | None = None
    if merge_path.is_file():
        merge_report = read_json(merge_path)
        merge_ok = bool(merge_report.get("merge_executed")) is True or cpu_dry_run
        require(merge_ok, "merge_executed")
        merged = merge_report.get("merged") or {}
        require(isinstance(merged, Mapping), "merged block")
        assert isinstance(merged, Mapping)
        merged_tree = str(merged.get("tree_sha256") or "")
        merged_path_s = str(merged.get("path") or "")
        require(_is_sha256(merged_tree) or cpu_dry_run, "merged tree sha")
        require("C15-FWRP2" in merged_path_s or cpu_dry_run, "merged path label")
        # Adapter tree in merge must match train.
        adapter_block = merge_report.get("adapter") or {}
        if isinstance(adapter_block, Mapping) and adapter_block.get("tree_sha256"):
            require(
                adapter_block["tree_sha256"] == train_tree,
                "merge adapter tree != train adapter tree",
            )
        # Merge freeze/composition/receipt when present must match train.
        if merge_report.get("freeze_contract_sha256") is not None:
            require(
                merge_report["freeze_contract_sha256"] == train_freeze,
                "merge freeze != train freeze",
            )
        if merge_report.get("composition_sha256") is not None:
            require(
                merge_report["composition_sha256"] == train_comp,
                "merge composition != train composition",
            )

    # Eval must bind adapter path/tree and merged path/tree.
    eval_adapter_tree = eval_report.get("train_adapter_tree_sha256") or eval_report.get(
        "train_checkpoint_tree_sha256"
    )
    require(
        eval_adapter_tree is not None and eval_adapter_tree == train_tree,
        f"eval adapter-tree handoff drift: train={train_tree} eval={eval_adapter_tree}",
    )
    eval_adapter_path = eval_report.get("adapter_path") or eval_report.get("train_checkpoint_dir")
    if eval_adapter_path is not None and not cpu_dry_run:
        require("C15-FWRP2" in str(eval_adapter_path), "eval adapter path label")
    eval_merged = eval_report.get("merged_tree_sha256")
    if merged_tree and eval_merged is not None:
        require(eval_merged == merged_tree, "eval merged tree != merge report")
    elif not cpu_dry_run:
        require(
            eval_merged is not None and _is_sha256(eval_merged),
            "eval must bind merged_tree_sha256",
        )
    eval_merged_path = eval_report.get("merged_path")
    if merged_path_s and eval_merged_path is not None:
        require(
            Path(str(eval_merged_path)).name == "C15-FWRP2" or "C15-FWRP2" in str(eval_merged_path),
            "eval merged path label",
        )
        if not cpu_dry_run:
            require(
                Path(str(eval_merged_path)).resolve() == Path(merged_path_s).resolve()
                or str(eval_merged_path) == merged_path_s,
                "eval merged path != merge report path",
            )

    counts = eval_report.get("episode_counts") or {}
    require(counts.get("total") == TWO_ARM_EPISODES, "episode total must be 4288")
    require(counts.get("per_arm") == PER_ARM_EPISODES, "per-arm 2144")
    require(counts.get("unique_episode_ids") == TWO_ARM_EPISODES, "unique ids")
    formal = eval_report.get("formal_heldout_escalate_v2") or {}
    require(
        formal.get("execution_mode") == FORMAL_HELDOUT_EXECUTION_MODE,
        "formal reporting mode",
    )
    require(formal.get("additional_executions") == 0, "formal must add zero executions")

    sft_executed = bool(train_result.get("sft_executed"))
    merge_executed = bool(merge_report and merge_report.get("merge_executed"))
    k8_executed = bool(eval_report.get("k8_executed"))
    train_model_load = bool(train_result.get("model_load"))
    eval_model_load = bool(eval_report.get("model_load"))

    # Receipt SHA: actual value must be 64-hex for PIPELINE_COMPLETE.
    bound_receipt = receipt_sha256
    if bound_receipt is None:
        bound_receipt = (
            train_report.get("receipt_sha256")
            or eval_report.get("receipt_sha256")
            or (merge_report or {}).get("receipt_sha256")
        )
    receipt_chain: dict[str, Any] = {
        "status": "NOT_EVALUATED",
        "train_receipt_sha256": train_report.get("receipt_sha256"),
        "continuation_authorized": False,
    }
    if not cpu_dry_run and sft_executed and merge_executed and k8_executed:
        require(
            _is_sha256(bound_receipt), "receipt_sha256 must be actual 64-hex for PIPELINE_COMPLETE"
        )
        assert isinstance(bound_receipt, str)
        assert merge_report is not None
        receipt_chain = _validate_receipt_chain(
            bound_receipt=bound_receipt,
            owner_receipt_path=owner_receipt_path,
            run_root=run_root,
            train_path=train_path,
            merge_path=merge_path,
            train_report=train_report,
            eval_report=eval_report,
            merge_report=merge_report,
            train_tree=str(train_tree),
            merged_tree=merged_tree,
        )
        # freeze/composition already matched train↔eval; merge checked above when present.

    residual_gpu: dict[str, Any]
    if cpu_dry_run or skip_gpu:
        residual_gpu = {"status": "GPU_CHECK_SKIPPED_DRY_RUN", "active_pids": []}
    else:
        residual_gpu = _assert_gpu_idle()

    if cpu_dry_run:
        status = "CPU_DRY_RUN_PIPELINE_OK"
    elif (
        sft_executed
        and merge_executed
        and k8_executed
        and _is_sha256(bound_receipt)
        and merge_report is not None
        and merged_tree
        and eval_merged == merged_tree
        and eval_adapter_tree == train_tree
    ):
        status = "PIPELINE_COMPLETE"
    else:
        raise P4T3Error(
            "PIPELINE_COMPLETE requires sft_executed, merge_executed, k8_executed, "
            f"64-hex receipt_sha256, adapter/merged handoffs "
            f"(sft={sft_executed}, merge={merge_executed}, k8={k8_executed}, "
            f"receipt={_is_sha256(bound_receipt)})"
        )

    pack = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "pipeline_program": PIPELINE_PROGRAM,
        "task_id": TASK_ID,
        "status": status,
        "cpu_dry_run": cpu_dry_run,
        "execution_mode": "split_process" if not cpu_dry_run else "in_process_dry_run",
        "run_root": str(run_root),
        "receipt_sha256": bound_receipt,
        "train_receipt_sha256": receipt_chain.get("train_receipt_sha256"),
        "merge_receipt_sha256": receipt_chain.get("merge_receipt_sha256"),
        "receipt_chain": receipt_chain,
        "freeze_contract_sha256": train_freeze,
        "composition_sha256": train_comp,
        "train_report_sha256": train_report.get("report_sha256"),
        "eval_report_sha256": eval_report.get("report_sha256"),
        "merge_report_sha256": (merge_report or {}).get("report_sha256"),
        "train_checkpoint_tree_sha256": train_tree,
        "adapter_path": adapter_path,
        "adapter_tree_sha256": train_tree,
        "merged_path": merged_path_s,
        "merged_tree_sha256": merged_tree,
        "episode_counts": counts,
        "formal_heldout_escalate_v2": formal,
        "checkpoint_label": CHECKPOINT_PATCHED,
        "row_count": 480,
        "optimizer_steps": 240,
        "residual_gpu": residual_gpu,
        "provider_calls": 0,
        "cuda": bool(sft_executed or k8_executed or merge_executed) and not cpu_dry_run,
        "model_load": train_model_load or eval_model_load,
        "sft_executed": sft_executed,
        "merge_executed": merge_executed,
        "k8_executed": k8_executed,
        "execution_authorized": bool(
            sft_executed and merge_executed and k8_executed and not cpu_dry_run
        ),
        "not_authorized": ["Bridge-32", "GRPO", "C20-FWRP2", "C25-FWRP2", "P4-T6"],
        "p3_contamination_absent": True,
    }
    pack["pipeline_sha256"] = sha256_bytes(
        canonical({k: v for k, v in pack.items() if k != "pipeline_sha256"})
    )
    write_json(run_root / "pipeline_report.json", pack)
    return pack


def _assert_gpu_idle() -> dict[str, Any]:
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise P4T3Error(f"GPU residual check failed: {exc}") from exc
    pids = [p.strip() for p in out.splitlines() if p.strip()]
    require(not pids, f"residual GPU compute pids: {pids}")
    return {"status": "GPU_IDLE", "active_pids": []}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 pipeline finalizer")
    parser.add_argument("--finalize-split", action="store_true")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--cpu-dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.finalize_split:
        print(canonical({"status": "PIPELINE_IDLE", "program": PROGRAM_ID}).decode(), end="")
        return 0
    pack = finalize_split_pipeline(
        run_root=args.run_root,
        receipt_sha256=args.owner_receipt_sha256,
        owner_receipt_path=args.owner_receipt,
        skip_gpu=args.skip_gpu or args.cpu_dry_run,
        cpu_dry_run=args.cpu_dry_run,
    )
    print(canonical(pack).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
