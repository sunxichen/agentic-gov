"""Server-side vLLM batch generation for Phase 3 L1/L2 eval.

Generates next assistant turns from gold prefixes.  The script writes three
JSONL files:

  * ``generated.jsonl``: model outputs, consumed by L1/L2 evaluators
  * ``gold.jsonl``: matching gold assistant turns for L2 exact/action metrics
  * ``manifest.jsonl``: original manifest rows replicated per generated case

Run this on the CUDA server, not on the local M1 development machine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def build_generation_cases(
    dataset_rows: list[dict[str, Any]],
    *,
    manifest_rows: list[dict[str, Any]] | None = None,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (prompt_cases, gold_rows, case_manifest_rows)."""

    manifest_by_id = {str(r.get("sample_id")): r for r in (manifest_rows or [])}
    cases: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    case_manifest: list[dict[str, Any]] = []
    for row in dataset_rows:
        sample_id = str(row.get("sample_id"))
        messages = row.get("messages")
        if not isinstance(messages, list):
            continue
        tools_raw = row.get("tools")
        tools: list[dict[str, Any]] = []
        if tools_raw:
            tools = json.loads(tools_raw) if isinstance(tools_raw, str) else list(tools_raw)
        assistant_ord = 0
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            case_id = f"{sample_id}::assistant_{assistant_ord:02d}"
            assistant_ord += 1
            prefix = messages[:idx]
            # Skip malformed examples where the assistant would be asked to
            # generate without any user/observation context.
            if not prefix:
                continue
            cases.append({"sample_id": case_id, "messages": prefix, "tools": tools})
            gold.append({"sample_id": case_id, "content": str(msg.get("content") or "")})
            meta = dict(manifest_by_id.get(sample_id, {"sample_id": sample_id}))
            meta["sample_id"] = case_id
            meta["source_sample_id"] = sample_id
            meta["assistant_turn_index"] = idx
            case_manifest.append(meta)
            if max_cases is not None and len(cases) >= max_cases:
                return cases, gold, case_manifest
    return cases, gold, case_manifest


def run_generation(
    *,
    dataset_path: Path,
    manifest_path: Path | None,
    out_dir: Path,
    model_name_or_path: str,
    lora_path: str | None,
    tokenizer_name_or_path: str | None,
    max_cases: int | None,
    batch_size: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    rows = _read_jsonl(dataset_path)
    manifest = _read_jsonl(manifest_path) if manifest_path else []
    cases, gold, case_manifest = build_generation_cases(
        rows, manifest_rows=manifest, max_cases=max_cases
    )
    backend = VllmAgentBackend(
        model_name_or_path=model_name_or_path,
        lora_path=lora_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        generation_config=VllmGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        ),
    )

    generated: list[dict[str, Any]] = []
    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        prompts = [backend.render_prompt(c["messages"], c["tools"]) for c in chunk]
        texts = backend.generate_batch(prompts)
        for case, text in zip(chunk, texts, strict=False):
            generated.append({"sample_id": case["sample_id"], "content": text})

    _write_jsonl(out_dir / "generated.jsonl", generated)
    _write_jsonl(out_dir / "gold.jsonl", gold)
    _write_jsonl(out_dir / "manifest.jsonl", case_manifest)
    report = {
        "dataset_path": str(dataset_path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "out_dir": str(out_dir),
        "model_name_or_path": model_name_or_path,
        "lora_path": lora_path,
        "n_cases": len(cases),
        "n_generated": len(generated),
    }
    (out_dir / "generation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate Phase 3 L1/L2 next-action eval outputs with vLLM."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="JSONL split, e.g. splits/eval_holdout/agent_sft_eval_holdout.jsonl",
    )
    parser.add_argument("--manifest", help="Matching manifest JSONL for cohort breakdowns")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", required=True, help="Base model path on the CUDA server")
    parser.add_argument("--lora-path", help="LoRA adapter checkpoint path")
    parser.add_argument("--tokenizer", help="Tokenizer path; defaults to --model")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    report = run_generation(
        dataset_path=Path(args.dataset),
        manifest_path=Path(args.manifest) if args.manifest else None,
        out_dir=Path(args.out_dir),
        model_name_or_path=args.model,
        lora_path=args.lora_path,
        tokenizer_name_or_path=args.tokenizer,
        max_cases=args.max_cases,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
