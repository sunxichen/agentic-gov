"""Seed Phase 6 RL from the Phase 3 SFT checkpoint.

Preferred route (route 0): merge LLaMA-Factory LoRA checkpoint-720 into the Qwen
base model and use the merged model path as ART ``base_model``.  This avoids
adapter-format ambiguity between LLaMA-Factory and ART/Unsloth.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir


@dataclass(frozen=True, slots=True)
class MergeConfig:
    base_model: str
    lora_path: Path
    output_dir: Path
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    safe_serialization: bool = True


def merge_lora_into_base(config: MergeConfig) -> Path:
    """Merge PEFT LoRA into a full HF model directory on the CUDA server."""

    try:
        import torch
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:  # pragma: no cover - server-only dependency
        raise RuntimeError(
            "merge_lora_into_base requires torch, transformers and peft in the CUDA server venv"
        ) from exc

    dtype = getattr(torch, config.torch_dtype)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=config.trust_remote_code,
    )
    model = PeftModel.from_pretrained(base, str(config.lora_path))
    merged = model.merge_and_unload()
    merged.save_pretrained(
        str(config.output_dir),
        safe_serialization=config.safe_serialization,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        trust_remote_code=config.trust_remote_code,
    )
    tokenizer.save_pretrained(str(config.output_dir))
    normalize_tokenizer_config(config.output_dir)
    write_seed_manifest(config.output_dir, config)
    return config.output_dir


def normalize_tokenizer_config(model_dir: Path) -> None:
    """Backwards-compatible wrapper for tokenizer metadata normalization."""

    normalize_tokenizer_dir(model_dir)


def seed_art_checkpoint_from_adapter(
    *,
    adapter_dir: Path,
    art_checkpoint_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Fallback route 1: copy an existing adapter into ART checkpoint 0000."""

    if art_checkpoint_dir.exists():
        if not overwrite:
            raise FileExistsError(f"ART checkpoint already exists: {art_checkpoint_dir}")
        shutil.rmtree(art_checkpoint_dir)
    art_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        src = adapter_dir / name
        if not src.exists():
            raise FileNotFoundError(f"missing adapter file: {src}")
        shutil.copy2(src, art_checkpoint_dir / name)
    return art_checkpoint_dir


def write_seed_manifest(output_dir: Path, config: MergeConfig) -> None:
    payload: dict[str, Any] = {
        "route": "merge_lora_into_base",
        "base_model": config.base_model,
        "lora_path": str(config.lora_path),
        "output_dir": str(config.output_dir),
        "torch_dtype": config.torch_dtype,
        "trust_remote_code": config.trust_remote_code,
        "safe_serialization": config.safe_serialization,
    }
    (output_dir / "phase6_seed_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 ART seed checkpoint utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)

    merge = sub.add_parser("merge", help="Merge SFT LoRA into base model")
    merge.add_argument("--base-model", required=True)
    merge.add_argument("--lora-path", required=True)
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--torch-dtype", default="bfloat16")

    copy = sub.add_parser("copy-adapter", help="Fallback: copy adapter to ART checkpoint")
    copy.add_argument("--adapter-dir", required=True)
    copy.add_argument("--art-checkpoint-dir", required=True)
    copy.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    if args.cmd == "merge":
        out = merge_lora_into_base(
            MergeConfig(
                base_model=args.base_model,
                lora_path=Path(args.lora_path),
                output_dir=Path(args.output_dir),
                torch_dtype=args.torch_dtype,
            )
        )
        print(out)
        return 0
    if args.cmd == "copy-adapter":
        out = seed_art_checkpoint_from_adapter(
            adapter_dir=Path(args.adapter_dir),
            art_checkpoint_dir=Path(args.art_checkpoint_dir),
            overwrite=args.overwrite,
        )
        print(out)
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "MergeConfig",
    "merge_lora_into_base",
    "normalize_tokenizer_config",
    "seed_art_checkpoint_from_adapter",
    "write_seed_manifest",
]
