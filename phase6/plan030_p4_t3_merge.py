"""P4-T3 owner-gated PEFT→BF16 merge: C15 base + C15-FWRP2 adapter → merged tree.

Additive. Lazy heavy imports. Binds exact train adapter tree; no SR6 hardcoded
pair gates. Fails closed on receipt/base/adapter mismatch; never overwrites.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_live_train import (
    C15_MERGED_AGENT_PATH,
    assert_run_root_bound_to_receipt,
    composition_sha256,
    gate_train_runtime_identity,
    is_sha256,
    load_freeze,
    require_live_env_gates,
    validate_live_receipt,
)
from phase6.plan030_p4_t3_packet import (
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    PROGRAM_ID,
    TASK_ID,
    P4T3Error,
    canonical,
    file_sha256,
    read_json,
    require,
    sha256_bytes,
    write_json,
)

SCHEMA_VERSION = 1
MERGE_PROGRAM = "plan030_p4_t3_merge_v1"
MERGE_WALL_CLOCK_HOURS_MAX = 0.5  # within 5.5h total; train 1.5 + merge 0.5 + eval 4 = 6 max → keep merge tight; launcher total still 5.5
C15_BASE_TREE_PIN = (
    "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"  # served merged
)
# Alternate content tree pin used in some frozen identities:
C15_CONTENT_TREE_PIN = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree_v1(root: Path) -> dict[str, Any]:
    require(root.exists() and not root.is_symlink(), f"missing or symlink: {root}")
    records: list[tuple[str, str]] = []
    if root.is_file():
        records.append((root.name, _file_sha(root)))
    else:
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            require(not path.is_symlink(), f"symlink forbidden: {path}")
            if path.is_file():
                records.append((path.relative_to(root).as_posix(), _file_sha(path)))
    require(bool(records), f"empty tree: {root}")
    stream = b"".join(f"{rel}\0{digest}\n".encode() for rel, digest in records)
    return {
        "path": str(root),
        "tree_sha256": hashlib.sha256(stream).hexdigest(),
        "file_count": len(records),
        "file_ledger": {rel: digest for rel, digest in records},
    }


def validate_merge_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze_contract_sha256: str,
    composition_sha256_value: str,
) -> None:
    validate_live_receipt(
        receipt,
        freeze_contract_sha256=freeze_contract_sha256,
        composition_sha256_value=composition_sha256_value,
    )
    # Optional exact base pin when present on receipt.
    base = receipt.get("c15_identity") or receipt.get("base_model")
    if isinstance(base, Mapping):
        path = base.get("merged_path") or base.get("path")
        if path is not None:
            require(str(path) == C15_MERGED_AGENT_PATH or Path(str(path)).is_dir(), "base path")


def run_merge(
    *,
    base_path: Path,
    adapter_path: Path,
    output_path: Path,
    expected_adapter_tree_sha256: str,
    receipt: Mapping[str, Any] | None = None,
    receipt_sha256: str | None = None,
    freeze_contract_sha256: str | None = None,
    composition_sha256_value: str | None = None,
    require_launch: bool = True,
    dtype_name: str = "bfloat16",
    allow_non_autodl: bool = False,
    run_root: Path | None = None,
) -> dict[str, Any]:
    """Merge PEFT adapter into BF16 full weights under output_path (C15-FWRP2)."""
    runtime_identity: dict[str, Any] | None = None
    if receipt is not None:
        require_live_env_gates(require_launch=require_launch)
        require(freeze_contract_sha256 is not None, "freeze sha")
        require(composition_sha256_value is not None, "comp sha")
        assert freeze_contract_sha256 is not None and composition_sha256_value is not None
        validate_merge_receipt(
            receipt,
            freeze_contract_sha256=freeze_contract_sha256,
            composition_sha256_value=composition_sha256_value,
        )
        # Runtime identity before peft/torch imports.
        runtime_identity = gate_train_runtime_identity(receipt)
        if (
            run_root is not None
            and is_sha256(receipt_sha256)
            and (receipt.get("run_root") or receipt.get("run_root_prefix"))
        ):
            assert receipt_sha256 is not None
            assert_run_root_bound_to_receipt(
                receipt=receipt, receipt_sha256=receipt_sha256, run_root=run_root
            )

    base_path = Path(base_path)
    adapter_path = Path(adapter_path)
    output_path = Path(output_path)
    require(base_path.is_dir() and not base_path.is_symlink(), "base dir")
    require(adapter_path.is_dir() and not adapter_path.is_symlink(), "adapter dir")
    require(output_path.name == "C15-FWRP2", "merged output leaf must be C15-FWRP2")
    require("merged" in output_path.parts, "merged output under .../merged/C15-FWRP2")
    if output_path.exists():
        raise P4T3Error(f"refusing to overwrite existing merge output: {output_path}")
    # On GPU hosts require autodl-tmp; tests may set allow_non_autodl.
    if not allow_non_autodl and str(output_path.resolve()).startswith("/root/"):
        require(
            str(output_path.resolve()).startswith("/root/autodl-tmp/"),
            "output must live under /root/autodl-tmp on CUDA hosts",
        )

    base_tree = sha256_tree_v1(base_path)
    adapter_tree = sha256_tree_v1(adapter_path)
    require(
        adapter_tree["tree_sha256"] == expected_adapter_tree_sha256,
        f"adapter tree mismatch: expected {expected_adapter_tree_sha256}, got {adapter_tree['tree_sha256']}",
    )
    # Base must match one of the known C15 served/content pins when measurable.
    base_ok = base_tree["tree_sha256"] in {C15_BASE_TREE_PIN, C15_CONTENT_TREE_PIN}
    if receipt is not None:
        c15 = (
            receipt.get("c15_identity") if isinstance(receipt.get("c15_identity"), Mapping) else {}
        )
        assert isinstance(c15, Mapping) or c15 == {}
        pin = c15.get("served_merged_tree_sha256") or c15.get("merged_tree_sha256")
        if isinstance(pin, str) and len(pin) == 64:
            require(base_tree["tree_sha256"] == pin, "receipt base tree pin mismatch")
            base_ok = True
    require(base_ok, f"unrecognized C15 base tree: {base_tree['tree_sha256']}")

    adapter_model = adapter_path / "adapter_model.safetensors"
    # Some ART checkpoints may use different weight filenames — accept adapter_config presence.
    require(
        adapter_model.is_file() or (adapter_path / "adapter_config.json").is_file(),
        "adapter weights/config missing",
    )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    require(dtype_name in {"bfloat16", "float16"}, "dtype")

    stage_parent = output_path.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="p4t3_merge_stage_", dir=str(stage_parent)))
    try:
        base = AutoModelForCausalLM.from_pretrained(
            str(base_path),
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        peft_model = PeftModel.from_pretrained(base, str(adapter_path))
        merged = peft_model.merge_and_unload()
        for name, param in merged.named_parameters():
            if not torch.isfinite(param.detach()).all():
                raise P4T3Error(f"non-finite weights in {name}")
        merged.save_pretrained(str(stage), safe_serialization=True)
        for name in (
            "chat_template.jinja",
            "generation_config.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        ):
            src = base_path / name
            if src.is_file():
                shutil.copy2(src, stage / name)
        if not (stage / "tokenizer.json").is_file():
            tokenizer = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=True)
            tokenizer.save_pretrained(str(stage))
        del peft_model, merged, base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        weight_files = list(stage.glob("*.safetensors"))
        require(bool(weight_files), "merged stage has no safetensors")
        os.replace(stage, output_path)
        stage = None  # type: ignore[assignment]
    finally:
        if stage is not None and Path(stage).exists():
            shutil.rmtree(stage, ignore_errors=True)

    out_tree = sha256_tree_v1(output_path)
    report = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "merge_program": MERGE_PROGRAM,
        "task_id": TASK_ID,
        "status": "MERGE_COMPLETE",
        "dtype": dtype_name,
        "merge_api": "peft.PeftModel.merge_and_unload",
        "safe_serialization": True,
        "finite_weight_scan": True,
        "starting_checkpoint_label": CHECKPOINT_START,
        "adapter_label": CHECKPOINT_PATCHED,
        "merged_label": CHECKPOINT_PATCHED,
        "base": {
            "path": str(base_path),
            "tree_sha256": base_tree["tree_sha256"],
            "file_count": base_tree["file_count"],
        },
        "adapter": {
            "path": str(adapter_path),
            "tree_sha256": adapter_tree["tree_sha256"],
            "file_count": adapter_tree["file_count"],
            "expected_tree_sha256": expected_adapter_tree_sha256,
        },
        "merged": {
            "path": str(output_path),
            "tree_sha256": out_tree["tree_sha256"],
            "file_count": out_tree["file_count"],
        },
        "runtime_identity": runtime_identity,
        "freeze_contract_sha256": freeze_contract_sha256,
        "composition_sha256": composition_sha256_value,
        "receipt_sha256": receipt_sha256 if is_sha256(receipt_sha256) else (
            receipt.get("receipt_sha256") if receipt else None
        ),
        "provider_calls": 0,
        "execution_authorized": receipt is not None,
        "merge_executed": True,
        "model_load": True,
        "cuda": bool(__import__("torch").cuda.is_available()),
    }
    report["report_sha256"] = sha256_bytes(
        canonical({k: v for k, v in report.items() if k != "report_sha256"})
    )
    write_json(output_path.parent / "merge_report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 PEFT merge handoff")
    parser.add_argument("--live-execute", action="store_true")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--base-path", type=Path, default=Path(C15_MERGED_AGENT_PATH))
    parser.add_argument("--adapter-path", type=Path, required=False)
    parser.add_argument("--adapter-tree-sha256", default=None)
    parser.add_argument("--output-path", type=Path, required=False)
    parser.add_argument("--run-root", type=Path, required=False)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--allow-non-autodl", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.live_execute:
        print(
            canonical(
                {
                    "status": "MERGE_IDLE",
                    "program": PROGRAM_ID,
                    "merged_label": CHECKPOINT_PATCHED,
                    "execution_authorized": False,
                }
            ).decode(),
            end="",
        )
        return 0

    if not args.i_have_owner_approval:
        raise SystemExit("REFUSING: merge requires --i-have-owner-approval")
    require(args.owner_receipt is not None, "receipt")
    require(args.owner_receipt_sha256 is not None, "receipt sha")
    require(args.adapter_path is not None, "adapter")
    require(args.adapter_tree_sha256 is not None, "adapter tree")
    assert args.owner_receipt is not None and args.adapter_path is not None
    assert args.adapter_tree_sha256 is not None and args.owner_receipt_sha256 is not None
    actual = file_sha256(args.owner_receipt)
    require(actual == args.owner_receipt_sha256, "receipt sha mismatch")
    require(is_sha256(args.owner_receipt_sha256), "receipt sha must be 64-hex")
    receipt = read_json(args.owner_receipt)
    freeze = load_freeze(data_dir=args.data_dir)
    if args.output_path is not None:
        out = args.output_path
    else:
        require(args.run_root is not None, "run_root or output_path")
        assert args.run_root is not None
        out = Path(args.run_root) / "merged" / CHECKPOINT_PATCHED
    bound_root: Path | None = args.run_root
    if bound_root is not None:
        bound_root = assert_run_root_bound_to_receipt(
            receipt=receipt,
            receipt_sha256=args.owner_receipt_sha256,
            run_root=bound_root,
        )
    report = run_merge(
        base_path=args.base_path,
        adapter_path=args.adapter_path,
        output_path=out,
        expected_adapter_tree_sha256=args.adapter_tree_sha256,
        receipt=receipt,
        receipt_sha256=args.owner_receipt_sha256,
        freeze_contract_sha256=str(freeze["freeze_contract_sha256"]),
        composition_sha256_value=composition_sha256(data_dir=args.data_dir),
        allow_non_autodl=args.allow_non_autodl,
        run_root=bound_root,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
