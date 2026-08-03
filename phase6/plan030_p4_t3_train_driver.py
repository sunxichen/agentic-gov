"""P4-T3 train driver scaffold: C15 → C15-FWRP2 on frozen 480-row composition.

CPU-safe default/dry-run/preflight. Live train_sft requires an exact owner GPU-C
receipt binding freeze_contract_sha256 + composition SHA. Never mutates P3-T8.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_art_adapter import (
    ADAPTER_PROGRAM_ID,
    audit_resolve_all,
    materialize_supervised_example,
    resolve_composition_row,
    train_sft_hyperparameters,
)
from phase6.plan030_p4_t3_packet import (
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
    OWNER_GPU_C_RECEIPT_REL,
    PATCH_V2_ROWS,
    PROGRAM_ID,
    REPO_ROOT,
    SHUFFLE,
    TASK_ID,
    P4T3Error,
    assert_execution_fail_closed,
    build_execution_gate,
    canonical,
    file_sha256,
    read_json,
    read_jsonl,
    require,
    write_json,
)

SCHEMA_VERSION = 1
DRIVER_PROGRAM_ID = "plan030_p4_t3_train_driver_v1"
DEFAULT_DRIVER_EVIDENCE = REPO_ROOT / "phase6/artifacts/plan030_p4_t3_driver_evidence"


def load_packet_freeze(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    return read_json(Path(data_dir) / "packet_freeze.json")


def composition_sha256(*, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    return file_sha256(Path(data_dir) / "training_composition_480.jsonl")


def validate_owner_gpu_c_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze_contract_sha256: str,
    composition_sha256_value: str,
) -> dict[str, Any]:
    """Fail closed unless exact owner GPU-C receipt bindings match."""
    require(
        receipt.get("document_type")
        == "ORCHESTRATOR_RECORDED_OWNER_P4_T3_GPU_C_EXECUTION_AUTHORIZATION_RECEIPT",
        "GPU-C receipt document_type mismatch",
    )
    require(receipt.get("task_id") == TASK_ID, "GPU-C receipt task_id mismatch")
    require(receipt.get("program") == PROGRAM_ID, "GPU-C receipt program mismatch")
    require(receipt.get("execution_authorized") is True, "GPU-C receipt not authorized")
    require(
        receipt.get("freeze_contract_sha256") == freeze_contract_sha256,
        "GPU-C receipt freeze_contract_sha256 mismatch",
    )
    require(
        receipt.get("composition_sha256") == composition_sha256_value,
        "GPU-C receipt composition_sha256 mismatch",
    )
    require(receipt.get("row_count") == PATCH_V2_ROWS, "GPU-C receipt row_count mismatch")
    require(
        receipt.get("optimizer_steps") == ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "GPU-C receipt optimizer_steps mismatch",
    )
    require(receipt.get("starting_checkpoint_label") == CHECKPOINT_START, "start ckpt")
    require(receipt.get("output_checkpoint_label") == CHECKPOINT_PATCHED, "output ckpt")
    require(receipt.get("never_start_from") == CHECKPOINT_NEVER, "never C15-FWRP")
    return {"status": "RECEIPT_VALID", "execution_authorized": True}


def load_owner_gpu_c_receipt(*, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    path = Path(evidence_dir) / "owner_gpu_c_execution_authorization_receipt.json"
    # Also accept canonical relative path under repo.
    alt = REPO_ROOT / OWNER_GPU_C_RECEIPT_REL
    candidate = path if path.is_file() else alt
    require(candidate.is_file() and not candidate.is_symlink(), "owner GPU-C receipt missing")
    return read_json(candidate)


def cpu_preflight(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    data_dir = Path(data_dir)
    freeze = load_packet_freeze(data_dir=data_dir)
    require(freeze.get("execution_authorized") is False, "packet still fail-closed default")
    require(freeze.get("program") == PROGRAM_ID, "freeze program")
    comp_sha = composition_sha256(data_dir=data_dir)
    rows = read_jsonl(data_dir / "training_composition_480.jsonl")
    require(len(rows) == PATCH_V2_ROWS, "composition 480")
    require(all(r.get("program") == PROGRAM_ID for r in rows), "row program")
    require(all(r.get("may_enter_gradient") is True for r in rows), "gradient membership")
    hp = train_sft_hyperparameters()
    require(hp["row_count"] == 480, "hp row_count")
    require(hp["optimizer_steps"] == 240, "hp optimizer_steps")
    require(hp["batch_size"] == 2, "hp batch")
    require(hp["shuffle"] is False, "hp shuffle")
    require(hp["num_train_epochs"] == 1, "hp epochs")
    require(float(hp["learning_rate"]) <= float(LEARNING_RATE_MAX), "hp lr")
    require(hp["starting_checkpoint_label"] == CHECKPOINT_START, "hp start")
    require(hp["output_checkpoint_label"] == CHECKPOINT_PATCHED, "hp out")
    require(hp["never_start_from"] == CHECKPOINT_NEVER, "hp never")
    gate = assert_execution_fail_closed(build_execution_gate())
    return {
        "schema_version": SCHEMA_VERSION,
        "driver_program": DRIVER_PROGRAM_ID,
        "status": "CPU_PREFLIGHT_PASS_EXECUTION_NOT_AUTHORIZED",
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "row_count": PATCH_V2_ROWS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "batch_size": BATCH_SIZE,
        "shuffle": SHUFFLE,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "composition_sha256": comp_sha,
        "adapter_program": ADAPTER_PROGRAM_ID,
        "execution_gate": gate["status"],
        "execution_authorized": False,
        "training_executed": False,
        "model_load": False,
        "cuda": False,
        "provider_calls": 0,
    }


def dry_run_materialize_first_n(*, data_dir: Path = DEFAULT_DATA_DIR, n: int = 3) -> dict[str, Any]:
    """CPU dry-run: resolve first n rows and count messages; never train."""
    rows = read_jsonl(Path(data_dir) / "training_composition_480.jsonl")
    source_cache: dict[str, list[bytes]] = {}
    nested_line_cache: dict[str, list[bytes]] = {}
    nested_source_verified: dict[str, str] = {}
    examples: list[dict[str, Any]] = []
    for row in rows[:n]:
        resolved = resolve_composition_row(
            row,
            source_cache=source_cache,
            nested_line_cache=nested_line_cache,
            nested_source_verified=nested_source_verified,
            materialize_turns=True,
        )
        example = materialize_supervised_example(resolved)
        examples.append(
            {
                "training_row_id": example["training_row_id"],
                "row_kind": example["row_kind"],
                "message_count": example["message_count"],
                "assistant_turn_count": example["assistant_turn_count"],
                "content_kind": example["content_kind"],
                # Explicitly omit messages content from dry-run report.
            }
        )
    return {
        "status": "DRY_RUN_MATERIALIZE_OK",
        "n": n,
        "examples_meta": examples,
        "messages_content_included": False,
        "training_executed": False,
        "execution_authorized": False,
    }


def execute_train_sft(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Live path: validates receipt then refuses without real ART runtime in this CPU packet.

    This function remains uncallable in default flows. Even with a valid receipt it
    does not import CUDA/model code here; a future GPU session may replace the
    final handoff. Fail closed unless receipt validates.
    """
    freeze = load_packet_freeze(data_dir=data_dir)
    comp_sha = composition_sha256(data_dir=data_dir)
    if receipt is None:
        receipt = load_owner_gpu_c_receipt(evidence_dir=evidence_dir)
    validate_owner_gpu_c_receipt(
        receipt,
        freeze_contract_sha256=str(freeze["freeze_contract_sha256"]),
        composition_sha256_value=comp_sha,
    )
    # Receipt valid, but this CPU worktree must not load models.
    raise P4T3Error(
        "GPU-C receipt validated bindings, but live ART train_sft is not executed "
        "from the CPU packet module. Use the authorized GPU session launcher."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 train driver (CPU default)")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-all", action="store_true", help="full 480 resolve audit")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="require exact owner GPU-C receipt; still fail closed on CPU host",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.preflight:
        print(canonical(cpu_preflight(data_dir=args.data_dir)).decode(), end="")
        return 0
    if args.dry_run:
        pre = cpu_preflight(data_dir=args.data_dir)
        dry = dry_run_materialize_first_n(data_dir=args.data_dir, n=3)
        print(canonical({"preflight": pre, "dry_run": dry}).decode(), end="")
        return 0
    if args.audit_all:
        report = audit_resolve_all(data_dir=args.data_dir, materialize_turns=True)
        out = DEFAULT_DRIVER_EVIDENCE / "train_resolve_audit.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        # Strip any accidental turns (audit already excludes content).
        write_json(out, report)
        print(canonical(report).decode(), end="")
        return 0 if report["status"] == "PASS_ALL_480" else 2
    if args.execute:
        try:
            execute_train_sft(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        except P4T3Error as exc:
            print(
                canonical(
                    {
                        "status": "EXECUTE_FAIL_CLOSED",
                        "error": type(exc).__name__,
                        "message": str(exc)[:300],
                        "execution_authorized": False,
                        "training_executed": False,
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
                "row_count": PATCH_V2_ROWS,
                "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
                "execution_authorized": False,
            }
        ).decode(),
        end="",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
