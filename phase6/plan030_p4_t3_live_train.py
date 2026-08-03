"""P4-T3 live ART train handoff: C15 → C15-FWRP2 on frozen 480-row composition.

Additive. Does not import P3-T8 scientific 288-row constants into P4 semantics.
Heavy ART/torch imports occur only inside live paths after receipt+env+runtime gates.
Default/CPU paths never load models.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_art_adapter import (
    materialize_all_supervised_examples,
    train_sft_hyperparameters,
)
from phase6.plan030_p4_t3_art_native_train import assert_no_p3_scientific_contamination
from phase6.plan030_p4_t3_packet import (
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    BATCH_SIZE,
    CHECKPOINT_NEVER,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_V2_ROWS,
    PROGRAM_ID,
    SHUFFLE,
    TASK_ID,
    P4T3Error,
    canonical,
    file_sha256,
    read_json,
    require,
    sha256_bytes,
    write_json,
    write_jsonl,
)

SCHEMA_VERSION = 1
LIVE_TRAIN_PROGRAM = "plan030_p4_t3_live_train_v1"
OWNER_APPROVAL_ENV = "PLAN030_P4_GPUC_OWNER_APPROVAL"
OWNER_LAUNCH_ENV = "PLAN030_P4_GPUC_LAUNCH_APPROVAL"
C15_LINEAGE_LORA_RANK = 128
C15_LINEAGE_LORA_ALPHA = 64
C15_MERGED_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
)
TRAIN_WALL_CLOCK_HOURS_MAX = 1.5
DEFAULT_EPISODE_CONCURRENCY = 8

# Injectable for tests (never import art/torch at module level).
LiveTrainFn = Callable[..., dict[str, Any]]
_LIVE_TRAIN_IMPL: LiveTrainFn | None = None
_RUNTIME_GATE_IMPL: Callable[..., dict[str, Any]] | None = None
_RUN_ROOT_BIND_IMPL: Callable[..., Path] | None = None


def set_live_train_impl(fn: LiveTrainFn | None) -> None:
    """Test-only: inject a fake ART train implementation."""
    global _LIVE_TRAIN_IMPL
    _LIVE_TRAIN_IMPL = fn


def set_runtime_gate_impl(fn: Callable[..., dict[str, Any]] | None) -> None:
    """Test-only: inject runtime identity gate (skips real dual-interpreter/host measure)."""
    global _RUNTIME_GATE_IMPL
    _RUNTIME_GATE_IMPL = fn


def set_run_root_bind_impl(fn: Callable[..., Path] | None) -> None:
    """Test-only: inject run-root binding validator."""
    global _RUN_ROOT_BIND_IMPL
    _RUN_ROOT_BIND_IMPL = fn


def composition_sha256(*, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    return str(file_sha256(Path(data_dir) / "training_composition_480.jsonl"))


def load_freeze(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    value = read_json(Path(data_dir) / "packet_freeze.json")
    require(isinstance(value, dict), "freeze object")
    assert isinstance(value, dict)
    return value


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def validate_live_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze_contract_sha256: str,
    composition_sha256_value: str,
) -> dict[str, Any]:
    require(
        receipt.get("document_type")
        == "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
        "GPU-C receipt document_type mismatch",
    )
    require(receipt.get("task_id") == TASK_ID, "receipt task_id")
    require(receipt.get("program") == PROGRAM_ID, "receipt program")
    require(receipt.get("execution_authorized") is True, "receipt not authorized")
    require(receipt.get("owner_compute_approved") is True, "owner_compute_approved")
    require(
        receipt.get("freeze_contract_sha256") == freeze_contract_sha256,
        "freeze_contract_sha256 mismatch",
    )
    require(
        receipt.get("composition_sha256") == composition_sha256_value,
        "composition_sha256 mismatch",
    )
    require(receipt.get("row_count") == PATCH_V2_ROWS, "row_count must be 480")
    require(receipt.get("optimizer_steps") == ART_TRAIN_SFT_OPTIMIZER_STEPS, "optimizer_steps")
    require(receipt.get("batch_size") == BATCH_SIZE, "batch_size")
    require(receipt.get("shuffle") is False, "shuffle")
    require(receipt.get("num_epochs") == NUM_EPOCHS, "epochs")
    require(float(receipt.get("learning_rate", 0)) <= float(LEARNING_RATE_MAX), "lr")
    require(receipt.get("starting_checkpoint_label") == CHECKPOINT_START, "start")
    require(receipt.get("output_checkpoint_label") == CHECKPOINT_PATCHED, "out")
    require(receipt.get("never_start_from") == CHECKPOINT_NEVER, "never C15-FWRP")
    require(receipt.get("external_provider_call_budget", 0) == 0, "provider budget")
    require(receipt.get("grpo_authorized") is not True, "GRPO forbidden")
    require(receipt.get("bridge_authorized") is not True, "Bridge forbidden")
    return {"status": "RECEIPT_VALID_FOR_LIVE_TRAIN"}


def require_live_env_gates(*, require_launch: bool = True) -> None:
    if os.environ.get(OWNER_APPROVAL_ENV) != "1":
        raise P4T3Error(f"REFUSING: {OWNER_APPROVAL_ENV} unset")
    if require_launch and os.environ.get(OWNER_LAUNCH_ENV) != "1":
        raise P4T3Error(f"REFUSING: {OWNER_LAUNCH_ENV} unset")


def assert_run_root_bound_to_receipt(
    *,
    receipt: Mapping[str, Any],
    receipt_sha256: str,
    run_root: Path,
) -> Path:
    """Rule 3: live entrypoints must not trust shell alone for run_root binding."""
    if _RUN_ROOT_BIND_IMPL is not None:
        return Path(_RUN_ROOT_BIND_IMPL(receipt=receipt, receipt_sha256=receipt_sha256, run_root=run_root))
    from phase6.plan030_receipt_binding import validate_resolved_run_root

    require(is_sha256(receipt_sha256), "receipt_sha256 must be 64-hex")
    resolved = validate_resolved_run_root(
        receipt,
        receipt_sha256=receipt_sha256,
        run_root=run_root,
    )
    require(str(resolved) == str(Path(run_root)), "run_root mismatch vs receipt binding")
    return Path(resolved)


def gate_train_runtime_identity(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Proven runtime identity before any heavy ART/torch import (train phase)."""
    if _RUNTIME_GATE_IMPL is not None:
        return dict(_RUNTIME_GATE_IMPL(receipt=receipt, phase="train"))
    from phase6.plan030_p3_t8_runtime_identity import (
        gate_runtime_before_phase,
        require_art_native_training_block,
        require_positive_batch_size,
    )

    training = require_art_native_training_block(receipt)
    batch = require_positive_batch_size(receipt)
    require(batch == BATCH_SIZE, f"training.batch_size must be {BATCH_SIZE}")
    require(receipt.get("batch_size") == BATCH_SIZE, "receipt batch_size pin")
    # Prefer receipt training.optimizer_steps when present; else top-level.
    train_steps = training.get("optimizer_steps", receipt.get("optimizer_steps"))
    if train_steps is not None:
        require(int(train_steps) == ART_TRAIN_SFT_OPTIMIZER_STEPS, "training optimizer_steps 240")
    runtime_gate = gate_runtime_before_phase(receipt=receipt, phase="train")
    return {
        "status": "TRAIN_RUNTIME_GATE_PASS",
        "training": training,
        "batch_size": batch,
        "runtime_gate": runtime_gate,
    }


def _default_art_train_impl(
    *,
    examples: Sequence[Mapping[str, Any]],
    run_root: Path,
    lora_rank: int,
    lora_alpha: int,
    base_model: str,
) -> dict[str, Any]:
    """P4-native ART train (never calls P3 run_art_native_train_sft)."""
    from phase6.plan030_p3_t8_common import WallClockGuard
    from phase6.plan030_p4_t3_art_native_train import run_p4_art_native_train_sft

    guard = WallClockGuard(label="p4_t3_train", hours_max=TRAIN_WALL_CLOCK_HOURS_MAX)
    return run_p4_art_native_train_sft(
        examples=list(examples),
        batch_size=BATCH_SIZE,
        run_root=run_root,
        wall_clock=guard,
        learning_rate=LEARNING_RATE,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        base_model=base_model,
        expected_row_count=PATCH_V2_ROWS,
    )


def run_live_train(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    run_root: Path,
    receipt: Mapping[str, Any],
    receipt_sha256: str | None = None,
    require_launch: bool = True,
    base_model: str = C15_MERGED_AGENT_PATH,
    lora_rank: int = C15_LINEAGE_LORA_RANK,
    lora_alpha: int = C15_LINEAGE_LORA_ALPHA,
) -> dict[str, Any]:
    """Live path: receipt+env+runtime gates → materialize 480 → single train_sft.

    Never LLaMAFactory / HF Trainer / GRPO / provider.
    Runtime gates run after receipt validation and before ART/torch imports.
    """
    require_live_env_gates(require_launch=require_launch)
    data_dir = Path(data_dir)
    run_root = Path(run_root)
    freeze = load_freeze(data_dir=data_dir)
    freeze_sha = str(freeze["freeze_contract_sha256"])
    comp_sha = composition_sha256(data_dir=data_dir)
    validate_live_receipt(
        receipt,
        freeze_contract_sha256=freeze_sha,
        composition_sha256_value=comp_sha,
    )

    # Rule-3 run-root binding (when receipt carries run_root / run_root_prefix).
    run_root_report: dict[str, Any] | None = None
    if receipt_sha256 is not None or receipt.get("run_root") or receipt.get("run_root_prefix"):
        sha = receipt_sha256 or str(receipt.get("receipt_sha256") or "")
        if is_sha256(sha) and (receipt.get("run_root") or receipt.get("run_root_prefix")):
            bound = assert_run_root_bound_to_receipt(
                receipt=receipt, receipt_sha256=sha, run_root=run_root
            )
            run_root = bound
            run_root_report = {"status": "RUN_ROOT_BOUND", "run_root": str(run_root)}

    # Proven runtime identity BEFORE any heavy ART/torch import.
    runtime_identity = gate_train_runtime_identity(receipt)

    examples, binding = materialize_all_supervised_examples(data_dir=data_dir)
    require(len(examples) == PATCH_V2_ROWS, "must materialize 480")
    require(binding["optimizer_steps"] == 240, "optimizer steps")
    require(binding["output_checkpoint_label"] == CHECKPOINT_PATCHED, "label")
    require(binding["never_start_from"] == CHECKPOINT_NEVER, "never FWRP")
    require(CHECKPOINT_NEVER not in {CHECKPOINT_START, CHECKPOINT_PATCHED}, "label collision")

    train_dir = run_root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_dir / "supervised_examples_480.jsonl", examples)
    write_json(train_dir / "composition_binding.json", binding)
    write_json(train_dir / "runtime_identity_gate.json", runtime_identity)
    if run_root_report is not None:
        write_json(train_dir / "run_root_binding.json", run_root_report)
    # Gradient membership only (no message content in membership file).
    membership = [
        {
            "training_row_id": e["training_row_id"],
            "sample_order_index": e["sample_order_index"],
            "example_sha256": e["example_sha256"],
            "row_kind": e["row_kind"],
            "may_enter_gradient": True,
        }
        for e in examples
    ]
    write_jsonl(train_dir / "gradient_membership.jsonl", membership)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "live_program": LIVE_TRAIN_PROGRAM,
        "task_id": TASK_ID,
        "backend": "art_native_train_sft",
        "row_count": PATCH_V2_ROWS,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "shuffle": SHUFFLE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "never_start_from": CHECKPOINT_NEVER,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "base_model": base_model,
        "freeze_contract_sha256": freeze_sha,
        "composition_sha256": comp_sha,
        "forbidden": ["LLaMAFactory", "HF_Trainer", "GRPO", "provider", "Bridge"],
        "p3_288_contamination_forbidden": True,
    }
    write_json(train_dir / "train_plan.json", plan)

    impl = _LIVE_TRAIN_IMPL or _default_art_train_impl
    art_result = impl(
        examples=examples,
        run_root=run_root,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        base_model=base_model,
    )
    require(isinstance(art_result, Mapping), "art result mapping")
    # Mechanical verification of actual promoted path — no relabeling.
    ckpt_dir = Path(str(art_result.get("checkpoint_dir") or ""))
    require(ckpt_dir.is_dir(), "checkpoint_dir must exist")
    require(ckpt_dir.name == "C15-FWRP2", "promoted leaf must be C15-FWRP2")
    require(
        (ckpt_dir.parent / "C15-FWRP").exists() is False or ckpt_dir.name == "C15-FWRP2",
        "must not promote to bare C15-FWRP",
    )
    require(art_result.get("checkpoint_label") == "C15-FWRP2", "art result label")
    require(art_result.get("row_count") == 480, "art result rows")
    require(art_result.get("optimizer_steps") == 240, "art result steps")
    require(art_result.get("p3_run_art_native_train_sft_used") is not True, "no P3 runner")
    tree = art_result.get("checkpoint_tree_sha256") or art_result.get("adapter_tree_sha256")
    require(isinstance(tree, str) and len(tree) == 64, "adapter tree sha")
    train_result = {
        "status": art_result.get("status") or "LIVE_TRAIN_OK",
        "backend": "art_native_train_sft",
        "checkpoint_label": str(art_result["checkpoint_label"]),
        "starting_checkpoint_label": CHECKPOINT_START,
        "never_start_from": CHECKPOINT_NEVER,
        "checkpoint_tree_sha256": tree,
        "adapter_tree_sha256": tree,
        "checkpoint_dir": str(ckpt_dir),
        "adapter_path": str(art_result.get("adapter_path") or ckpt_dir),
        "row_count": int(art_result["row_count"]),
        "optimizer_steps": int(art_result["optimizer_steps"]),
        "batch_size": BATCH_SIZE,
        "shuffle": SHUFFLE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "sft_executed": bool(art_result.get("sft_executed", True)),
        "model_load": bool(art_result.get("model_load", True)),
        "cuda": bool(art_result.get("cuda", True)),
        "provider_calls": 0,
        "scientific": True,
        "p3_run_art_native_train_sft_used": False,
    }
    require(train_result["checkpoint_label"] == "C15-FWRP2", "must promote C15-FWRP2")
    require(train_result["row_count"] == 480, "row_count")
    require(train_result["optimizer_steps"] == 240, "optimizer_steps")
    require(train_result["checkpoint_label"] != "C15-FWRP", "no C15-FWRP label")
    require(train_result["row_count"] != 288, "no 288 contamination")
    require(train_result["optimizer_steps"] != 144, "no 144 contamination")

    report = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "live_program": LIVE_TRAIN_PROGRAM,
        "task_id": TASK_ID,
        "status": train_result["status"],
        "composition_binding": binding,
        "train_result": train_result,
        "train_plan": plan,
        "runtime_identity": runtime_identity,
        "run_root_binding": run_root_report,
        "freeze_contract_sha256": freeze_sha,
        "composition_sha256": comp_sha,
        "receipt_sha256": receipt_sha256 if is_sha256(receipt_sha256) else receipt.get("receipt_sha256"),
        "provider_calls": 0,
        "execution_authorized": True,
        "training_executed": bool(train_result["sft_executed"]),
    }
    assert_no_p3_scientific_contamination(report)
    report["report_sha256"] = sha256_bytes(
        canonical({k: v for k, v in report.items() if k != "report_sha256"})
    )
    write_json(train_dir / "train_driver_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 live ART train handoff")
    parser.add_argument("--live-execute", action="store_true")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    parser.add_argument("--owner-receipt", type=Path, required=False)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--run-root", type=Path, required=False)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.live_execute:
        print(
            canonical(
                {
                    "status": "LIVE_TRAIN_IDLE",
                    "program": PROGRAM_ID,
                    "row_count": PATCH_V2_ROWS,
                    "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
                    "output_checkpoint_label": CHECKPOINT_PATCHED,
                    "execution_authorized": False,
                    "hyperparameters": train_sft_hyperparameters(),
                }
            ).decode(),
            end="",
        )
        return 0

    if not args.i_have_owner_approval:
        raise SystemExit("REFUSING: live train requires --i-have-owner-approval")
    require(args.owner_receipt is not None, "owner receipt required")
    require(args.owner_receipt_sha256 is not None, "owner receipt sha required")
    require(args.run_root is not None, "run_root required")
    assert args.owner_receipt is not None and args.owner_receipt_sha256 is not None
    assert args.run_root is not None
    actual = file_sha256(args.owner_receipt)
    require(actual == args.owner_receipt_sha256, "receipt sha mismatch")
    require(is_sha256(args.owner_receipt_sha256), "receipt sha must be 64-hex")
    receipt = read_json(args.owner_receipt)
    # Always bind run_root to receipt on the live CLI path (shell is not sole authority).
    bound_root = assert_run_root_bound_to_receipt(
        receipt=receipt,
        receipt_sha256=args.owner_receipt_sha256,
        run_root=args.run_root,
    )
    report = run_live_train(
        data_dir=args.data_dir,
        run_root=bound_root,
        receipt=receipt,
        receipt_sha256=args.owner_receipt_sha256,
        require_launch=True,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
