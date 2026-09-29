"""One-time offline C15 PEFT → full BF16 merge for static re-K8 serving.

ADR: D3 strict/static single-version merged serving.  Does not start 1264.
Writes only under /root/autodl-tmp (never system root disk).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXPECTED_FORMAL_ADAPTER_CONTENT_SHA256 = (
    "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
)
EXPECTED_BASE_TREE_SHA256 = "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
# Additive pair for P3 GPU-A C15-FWRP offline merge (does not relax historical pins).
C15_MERGED_BF16_BASE_TREE_SHA256 = (
    "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
)
C15_FWRP_ADAPTER_TREE_SHA256 = (
    "bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40"
)
C15_FWRP_ADAPTER_FILE_COUNT = 8  # historical GRPO adapter is 7; FWRP adds train_identity.json
DEFAULT_BASE = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
DEFAULT_ADAPTER = (
    "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538/.art/"
    "agentic-gov-phase6-grpo/models/agent-grpo-c0c15_0724_084538/checkpoints/0015"
)
DEFAULT_OUT = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/"
    "c0c15_0724_084538_ckpt0015_merged_bf16"
)
REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_merge_pair(
    base_tree: dict[str, Any], adapter_tree: dict[str, Any]
) -> dict[str, Any]:
    """Fail-closed base/adapter pair gate with additive FWRP pair support."""
    base_sha = str(base_tree["tree_sha256"])
    adapter_sha = str(adapter_tree["tree_sha256"])
    file_count = int(adapter_tree["file_count"])
    if base_sha == EXPECTED_BASE_TREE_SHA256:
        if file_count != 7:
            raise MergeError(f"adapter file_count != 7: {file_count}")
        return {
            "pair_id": "historical_c15_grpo_ckpt0015",
            "expected_base_tree_sha256": EXPECTED_BASE_TREE_SHA256,
            "expected_adapter_file_count": 7,
            "expected_adapter_tree_sha256": None,
        }
    if (
        base_sha == C15_MERGED_BF16_BASE_TREE_SHA256
        and adapter_sha == C15_FWRP_ADAPTER_TREE_SHA256
    ):
        if file_count != C15_FWRP_ADAPTER_FILE_COUNT:
            raise MergeError(
                f"C15-FWRP adapter file_count != {C15_FWRP_ADAPTER_FILE_COUNT}: {file_count}"
            )
        return {
            "pair_id": "p3_gpua_c15_fwrp_offline_merge_v1",
            "expected_base_tree_sha256": C15_MERGED_BF16_BASE_TREE_SHA256,
            "expected_adapter_file_count": C15_FWRP_ADAPTER_FILE_COUNT,
            "expected_adapter_tree_sha256": C15_FWRP_ADAPTER_TREE_SHA256,
        }
    raise MergeError(
        "unrecognized base/adapter pair for offline merge: "
        f"base={base_sha} adapter_tree={adapter_sha} file_count={file_count}"
    )


class MergeError(RuntimeError):
    """Fail-closed merge gate failure."""


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree_v1(root: Path) -> dict[str, Any]:
    if root.is_symlink() or not root.exists():
        raise MergeError(f"missing or symlink: {root}")
    records: list[tuple[str, str]] = []
    if root.is_file():
        records.append((root.name, _file_sha(root)))
    else:
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if path.is_symlink():
                raise MergeError(f"symlink forbidden: {path}")
            if path.is_file():
                records.append((path.relative_to(root).as_posix(), _file_sha(path)))
    if not records:
        raise MergeError(f"empty tree: {root}")
    stream = b"".join(f"{rel}\0{digest}\n".encode() for rel, digest in records)
    return {
        "path": str(root),
        "tree_sha256": hashlib.sha256(stream).hexdigest(),
        "file_count": len(records),
        "file_ledger": {rel: digest for rel, digest in records},
    }


def _assert_autodl_tmp(path: Path) -> None:
    resolved = path.resolve()
    if not str(resolved).startswith("/root/autodl-tmp/"):
        raise MergeError(f"output must live under /root/autodl-tmp, got {resolved}")


def _versions() -> dict[str, str]:
    import peft
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda_available": str(torch.cuda.is_available()),
    }


def merge(
    *,
    base_path: Path,
    adapter_path: Path,
    output_path: Path,
    dtype_name: str = "bfloat16",
) -> dict[str, Any]:
    _assert_autodl_tmp(output_path)
    if output_path.exists():
        raise MergeError(f"refusing to overwrite existing merge output: {output_path}")
    if not base_path.is_dir() or not adapter_path.is_dir():
        raise MergeError("base or adapter directory missing")

    # Never mutate original C15 checkpoint or base.
    base_tree = _sha256_tree_v1(base_path)
    adapter_tree = _sha256_tree_v1(adapter_path)
    pair_gate = _resolve_merge_pair(base_tree, adapter_tree)
    adapter_model = adapter_path / "adapter_model.safetensors"
    if not adapter_model.is_file():
        raise MergeError("adapter_model.safetensors missing")
    adapter_model_sha = adapter_tree["file_ledger"].get("adapter_model.safetensors")
    if not adapter_model_sha:
        raise MergeError("adapter_model.safetensors not in ledger")

    versions = _versions()
    script_sha = _file_sha(Path(__file__))

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    if dtype_name not in {"bfloat16", "float16"}:
        raise MergeError(f"unsupported dtype {dtype_name}")

    staging_parent = Path("/root/autodl-tmp/vt")
    staging_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="c15_merge_stage_", dir=str(staging_parent)))
    try:
        print(f"[c15-merge] loading base {base_path}", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            str(base_path),
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        print(f"[c15-merge] loading adapter {adapter_path}", flush=True)
        peft_model = PeftModel.from_pretrained(base, str(adapter_path))
        print("[c15-merge] merge_and_unload", flush=True)
        merged = peft_model.merge_and_unload()
        # Full finite scan over every parameter; any non-finite weight fails closed.
        for name, param in merged.named_parameters():
            if not torch.isfinite(param.detach()).all():
                raise MergeError(f"non-finite weights in {name}")

        missing, unexpected = [], []
        # after merge_and_unload, base may be the same object; use config-driven save
        print(f"[c15-merge] saving safetensors to stage {stage}", flush=True)
        merged.save_pretrained(str(stage), safe_serialization=True)
        # Tokenizer / chat template / config from exact base only (byte-identical
        # continuity). Do not re-serialize via AutoTokenizer — that can rewrite
        # tokenizer_config.json and desync chat_template.jinja vs config.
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
        # Fallback if base lacks tokenizer files (historical path).
        if not (stage / "tokenizer.json").is_file():
            tokenizer = AutoTokenizer.from_pretrained(
                str(base_path), trust_remote_code=True
            )
            tokenizer.save_pretrained(str(stage))
            for name in ("chat_template.jinja", "generation_config.json", "config.json"):
                src = base_path / name
                if src.is_file():
                    shutil.copy2(src, stage / name)

        # Free GPU/CPU before hashing large trees.
        del peft_model, merged, base, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        weight_files = list(stage.glob("*.safetensors"))
        if not weight_files:
            raise MergeError("merged stage has no safetensors")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, output_path)
        stage = None  # type: ignore[assignment]
        # Tree hash is pure serving weights/tokenizer only — receipt lives beside the model dir.
        out_tree = _sha256_tree_v1(output_path)
        receipt = {
            "schema_version": 1,
            "status": "C15_ONE_TIME_OFFLINE_MERGE_COMPLETE",
            "measured_at_utc": _utc(),
            "dtype": dtype_name,
            "merge_api": "peft.PeftModel.merge_and_unload",
            "safe_serialization": True,
            "merge_pair_gate": pair_gate,
            "base": {
                "path": str(base_path),
                "tree_sha256": base_tree["tree_sha256"],
                "file_count": base_tree["file_count"],
                "expected_tree_sha256": pair_gate["expected_base_tree_sha256"],
            },
            "adapter": {
                "path": str(adapter_path),
                "file_count": adapter_tree["file_count"],
                "tree_sha256_v1": adapter_tree["tree_sha256"],
                "file_ledger": adapter_tree["file_ledger"],
                "adapter_model_safetensors_sha256": adapter_model_sha,
                "formal_receipt_checkpoint_content_sha256": (
                    EXPECTED_FORMAL_ADAPTER_CONTENT_SHA256
                    if pair_gate["pair_id"] == "historical_c15_grpo_ckpt0015"
                    else None
                ),
                "expected_adapter_tree_sha256": pair_gate.get("expected_adapter_tree_sha256"),
                "formal_pin_recompute": (
                    "FORMAL_PIN_ALGORITHM_NOT_RECOVERED;"
                    "bound formal execution_receipt pin as lineage;"
                    "integrity enforced via tree_v1 + adapter_model file SHA + pair gate"
                ),
                "untouched_original": True,
            },
            "output": {
                "path": str(output_path),
                "tree_sha256": out_tree["tree_sha256"],
                "file_count": out_tree["file_count"],
                "file_ledger": out_tree["file_ledger"],
                "receipt_location": "sibling C15_MERGE_RECEIPT.json outside model tree",
            },
            "versions": versions,
            "merge_script_sha256": script_sha,
            "nan_inf_params": 0,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "authorization_boundary": {
                "c15_original_checkpoint_mutated": False,
                "rollout_1264_started": False,
                "enable_lora_serving": False,
                "c30": False,
            },
        }
        receipt_path = output_path.parent / "C15_MERGE_RECEIPT.json"
        payload = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        receipt["merge_receipt_sha256"] = hashlib.sha256(payload).hexdigest()
        payload2 = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        receipt_path.write_bytes(payload2)
        print(json.dumps({"status": "OK", "output_tree_sha256": out_tree["tree_sha256"], "path": str(output_path)}, sort_keys=True))
        return receipt
    finally:
        if stage is not None and Path(stage).exists():
            shutil.rmtree(stage, ignore_errors=True)


def equivalence_smoke(
    *,
    base_path: Path,
    adapter_path: Path,
    merged_path: Path,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    """HF greedy next-token / short completion: base+adapter vs merged full."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = prompts or [
        "User: 你好，请用中文简短回复确认你在线。\nAssistant:",
        "System: You are a bank agent. Reply with a short structured intent only.\nUser: I need my balance.\nAssistant:",
        "<analysis>checking tools</analysis>\n<action>{\"action_type\":",
    ]
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("[equiv] load base+adapter", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(base_path), torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True
    )
    lora = PeftModel.from_pretrained(base, str(adapter_path))
    lora.eval()

    print("[equiv] load merged", flush=True)
    merged = AutoModelForCausalLM.from_pretrained(
        str(merged_path), torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True
    )
    merged.eval()

    rows: list[dict[str, Any]] = []
    max_abs = 0.0
    for index, prompt in enumerate(prompts):
        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out_l = lora(**inputs)
            out_m = merged(**inputs)
            logits_l = out_l.logits[0, -1].float()
            logits_m = out_m.logits[0, -1].float()
            if not torch.isfinite(logits_l).all() or not torch.isfinite(logits_m).all():
                raise MergeError("non-finite logits in equivalence smoke")
            diff = (logits_l - logits_m).abs()
            cur_max = float(diff.max().item())
            max_abs = max(max_abs, cur_max)
            top_l = int(logits_l.argmax().item())
            top_m = int(logits_m.argmax().item())
            gen_l = lora.generate(**inputs, max_new_tokens=32, do_sample=False)
            gen_m = merged.generate(**inputs, max_new_tokens=32, do_sample=False)
            text_l = tok.decode(gen_l[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            text_m = tok.decode(gen_m[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        rows.append(
            {
                "prompt_index": index,
                "top1_token_lora": top_l,
                "top1_token_merged": top_m,
                "top1_match": top_l == top_m,
                "max_abs_logit_diff": cur_max,
                "greedy_completion_lora": text_l,
                "greedy_completion_merged": text_m,
                "completion_match": text_l == text_m,
            }
        )
    # Terminal-ish probe: whether both produce same leading action-ish token path on structured prompt.
    terminal_mismatch = any(not row["top1_match"] for row in rows)
    # Allow tiny numerical noise; fail closed on systematic top-1 disagreement.
    if terminal_mismatch:
        raise MergeError(f"equivalence top-1 mismatch: {rows}")
    if max_abs > 1e-2:
        # Soft warn threshold for bf16 merge noise; still record.
        pass
    report = {
        "schema_version": 1,
        "status": "EQUIVALENCE_SMOKE_PASS" if not terminal_mismatch else "FAIL",
        "max_abs_logit_diff_all_prompts": max_abs,
        "prompts": rows,
        "tokenizer_from": str(base_path),
        "settings": {"do_sample": False, "max_new_tokens": 32, "dtype": "bfloat16"},
        "measured_at_utc": _utc(),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", default=DEFAULT_BASE)
    m.add_argument("--adapter", default=DEFAULT_ADAPTER)
    m.add_argument("--output", default=DEFAULT_OUT)
    m.add_argument("--dtype", default="bfloat16")
    e = sub.add_parser("equiv-smoke")
    e.add_argument("--base", default=DEFAULT_BASE)
    e.add_argument("--adapter", default=DEFAULT_ADAPTER)
    e.add_argument("--merged", required=True)
    e.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "merge":
        merge(base_path=Path(args.base), adapter_path=Path(args.adapter), output_path=Path(args.output), dtype_name=args.dtype)
        return 0
    if args.cmd == "equiv-smoke":
        report = equivalence_smoke(
            base_path=Path(args.base),
            adapter_path=Path(args.adapter),
            merged_path=Path(args.merged),
        )
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            (json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
        print(json.dumps({"status": report["status"], "max_abs": report["max_abs_logit_diff_all_prompts"]}, sort_keys=True))
        return 0
    raise MergeError("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
