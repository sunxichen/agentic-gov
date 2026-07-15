"""Phase 6 A4 seed-checkpoint verification utilities.

This module runs the A4 route-0 gate from
``research-proposal/phase6-grpo-art-integration-spec.md``:

1. Optional baseline: normal vLLM serving ``base + LLaMA-Factory LoRA``.
2. Required candidate: ART/OpenPipe serving the merged SFT model as
   ``TrainableModel.base_model``.
3. Report comparison.

All CUDA-heavy imports stay inside mode-specific functions so local lint/tests
can import the module without vLLM/ART installed.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type
from phase3.eval.l3_scripted_rollout_eval import (
    _extract_scripted_user_turns,
    _load_stream1_rows,
    _make_sandbox,
    _read_jsonl,
    _strict_success,
    _summarize,
)

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner, ScriptedReplaySimulator
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn

from .model_config import Phase6BackendConfig, Phase6ModelConfig, register_model_with_backend
from .trajectory_adapter import messages_for_model


class ARTAgentBackend:
    """AgentBackend backed by ART's OpenAI-compatible client."""

    def __init__(
        self,
        model: Any,
        *,
        temperature: float,
        top_p: float,
        max_completion_tokens: int,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_completion_tokens = max_completion_tokens

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        # Match the known-good Phase 3 SFT/vLLM rendering path: ShareGPT
        # messages + native Qwen tools template.  Do not inject a hand-rolled
        # tools system prompt, and do not add a Qwen3 hard-switch unless the SFT
        # template is proven to have used the same rendered token sequence.
        client = self.model.openai_client()
        response = await client.chat.completions.create(
            model=self.model.get_inference_name(),
            messages=messages_for_model(messages),
            tools=tools,
            max_completion_tokens=self.max_completion_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return AssistantTurn(
            turn_index=len(messages),
            content=response.choices[0].message.content or "",
        )


async def run_art_l3_eval(
    *,
    stream1_dir: Path,
    manifest: Path,
    out_dir: Path,
    merged_model: str,
    art_backend_dir: Path,
    art_model_name: str,
    art_project: str,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_seq_length: int,
    art_load_in_4bit: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run L3 scripted replay through ART/vLLM with merged model as base."""

    out_dir.mkdir(parents=True, exist_ok=True)
    normalize_tokenizer_dir(merged_model)
    model, backend = await register_model_with_backend(
        Phase6ModelConfig(
            name=art_model_name,
            project=art_project,
            base_model=merged_model,
            # This is inference-only verification of a fully merged SFT model.
            # Do not ask ART/Unsloth to create/train an extra LoRA adapter here;
            # that path may resolve model names through HF even when base_model
            # itself is a local directory.
            include_lora_config=False,
            # Do not request ART's dedicated trainer/inference split here; use
            # the visible GPU(s).
            trainer_gpu_ids=None,
            inference_gpu_ids=None,
            max_seq_length=max_seq_length,
            max_lora_rank=128,
            # ART's default get_model_config sets load_in_4bit=True.  For A4
            # seed verification we serve a local already-merged full model and
            # do not train; loading bf16 directly avoids Unsloth attempting to
            # resolve/download a 4-bit variant from HF/ModelScope.
            extra_init_args={"load_in_4bit": art_load_in_4bit},
        ),
        Phase6BackendConfig(path=art_backend_dir),
    )
    try:
        print(f"[art] registered base_model={merged_model}", flush=True)
        print(f"[art] inference_name={model.get_inference_name()}", flush=True)
        print(f"[art] step={await model.get_step()}", flush=True)

        agent = ARTAgentBackend(
            model,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_tokens,
        )
        return await _run_l3_eval_with_agent(
            agent=agent,
            stream1_dir=stream1_dir,
            manifest=manifest,
            out_dir=out_dir,
            max_turns=max_turns,
            run_config={
                "mode": "art_vllm_merged_seed_verify",
                "merged_model": merged_model,
                "art_backend_dir": str(art_backend_dir),
                "art_model_name": art_model_name,
                "art_project": art_project,
                "max_seq_length": max_seq_length,
                "art_load_in_4bit": art_load_in_4bit,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            resume=resume,
        )
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result


async def run_vllm_l3_eval(
    *,
    stream1_dir: Path,
    manifest: Path,
    out_dir: Path,
    model_name_or_path: str,
    lora_path: str | None,
    tokenizer_name_or_path: str | None,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    resume: bool = False,
) -> dict[str, Any]:
    """Run L3 scripted replay through the project's normal vLLM backend."""

    from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig

    agent = VllmAgentBackend(
        model_name_or_path=model_name_or_path,
        lora_path=lora_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        generation_config=VllmGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        ),
        llm_kwargs={
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
        },
    )
    try:
        return await _run_l3_eval_with_agent(
            agent=agent,
            stream1_dir=stream1_dir,
            manifest=manifest,
            out_dir=out_dir,
            max_turns=max_turns,
            run_config={
                "mode": "normal_vllm_l3",
                "model_name_or_path": model_name_or_path,
                "lora_path": lora_path,
                "tokenizer_name_or_path": tokenizer_name_or_path,
                "max_model_len": max_model_len,
                "gpu_memory_utilization": gpu_memory_utilization,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            resume=resume,
        )
    finally:
        close = getattr(agent, "close", None)
        if callable(close):
            close()


async def _run_l3_eval_with_agent(
    *,
    agent: Any,
    stream1_dir: Path,
    manifest: Path,
    out_dir: Path,
    max_turns: int,
    run_config: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stream1_rows = _load_stream1_rows(stream1_dir)
    manifest_rows = _read_jsonl(manifest)
    detail_path = out_dir / "l3_scripted_detail.jsonl"

    existing_by_task_id: dict[str, dict[str, Any]] = {}
    if resume and detail_path.exists():
        for row in _load_detail_rows(out_dir):
            task_id = str(row.get("task_id") or "")
            if task_id:
                existing_by_task_id[task_id] = row
        print(
            f"[resume] loaded {len(existing_by_task_id)} completed rows from {detail_path}",
            flush=True,
        )
    else:
        detail_path.write_text("", encoding="utf-8")

    detail_rows: list[dict[str, Any]] = []
    for idx, meta in enumerate(manifest_rows, start=1):
        task_id = str(meta.get("task_id") or "")
        if task_id in existing_by_task_id:
            row = existing_by_task_id[task_id]
            print(
                f"[{idx}/{len(manifest_rows)}] resume-skip "
                f"task_id={row.get('task_id')} "
                f"terminated_by={row.get('terminated_by')} "
                f"strict_success={row.get('strict_success')}",
                flush=True,
            )
        else:
            row = await _run_one_l3_row(
                agent=agent,
                stream1_rows=stream1_rows,
                meta=meta,
                max_turns=max_turns,
            )
            existing_by_task_id[task_id] = row
            with detail_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            print(
                f"[{idx}/{len(manifest_rows)}] "
                f"task_id={row.get('task_id')} "
                f"terminated_by={row.get('terminated_by')} "
                f"strict_success={row.get('strict_success')} "
                f"turn_count={row.get('turn_count')}",
                flush=True,
            )
        detail_rows.append(row)

    # Rewrite in manifest order after a complete run so comparisons zip rows
    # deterministically even after one or more interrupted/resumed attempts.
    with detail_path.open("w", encoding="utf-8") as fh:
        for row in detail_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "scripted_replay": _summarize(detail_rows),
        "run_config": {
            **run_config,
            "stream1_dir": str(stream1_dir),
            "manifest": str(manifest),
            "out_dir": str(out_dir),
            "max_turns": max_turns,
        },
    }
    (out_dir / "l3_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["scripted_replay"], ensure_ascii=False, indent=2), flush=True)
    return report


async def _run_one_l3_row(
    *,
    agent: Any,
    stream1_rows: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    max_turns: int,
) -> dict[str, Any]:
    task_id = str(meta.get("task_id") or "")
    base = _base_detail_row(meta, task_id)
    stream1_row = stream1_rows.get(task_id)
    if not stream1_row:
        return {
            **base,
            "strict_success": False,
            "r_complete": 0.0,
            "terminated_by": "hard_violation",
            "turn_count": 0,
            "fail_reasons": ["missing_task"],
        }

    task_payload = (
        stream1_row.get("task") if isinstance(stream1_row.get("task"), dict) else stream1_row
    )
    raw_traj = stream1_row.get("trajectory") or stream1_row.get("gold_trajectory") or {}
    user_turns = _extract_scripted_user_turns(raw_traj)
    if not user_turns:
        return {
            **base,
            "strict_success": False,
            "r_complete": 0.0,
            "terminated_by": "divergent",
            "turn_count": 0,
            "fail_reasons": ["missing_scripted_user_turns"],
        }

    task = CanonicalTask.model_validate(task_payload)
    runner = MultiTurnEpisodeRunner(
        agent=agent,
        sandbox=_make_sandbox(task),
        simulator=ScriptedReplaySimulator(user_turns),
        tools=json.loads(tools_string_for_task_type(task.task_type)),
        max_turns=max_turns,
    )
    result = await runner.run(task)
    ok, r_complete, reasons = _strict_success(task, result)
    row = {
        **base,
        "strict_success": ok,
        "r_complete": r_complete,
        "terminated_by": result.terminated_by,
        "turn_count": len(result.trajectory.turns),
        "fail_reasons": reasons,
        "failure_class": result.metrics.get("failure_class"),
    }
    if "raw_output" in result.metrics:
        row["raw_output"] = result.metrics.get("raw_output")
    if "error" in result.metrics:
        row["error"] = result.metrics.get("error")
    return row


def _base_detail_row(meta: dict[str, Any], task_id: str) -> dict[str, Any]:
    return {
        "sample_id": meta.get("sample_id"),
        "task_id": task_id,
        **{
            key: meta.get(key)
            for key in (
                "source_file",
                "persona_subgroup",
                "task_type",
                "expected_terminal_action",
                "decision_concept_primary",
                "flow_variant",
            )
        },
    }


def write_balanced_manifest(
    *,
    source_manifest: Path,
    output_manifest: Path,
    per_task_type: int,
) -> Path:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_jsonl(source_manifest):
        groups[str(row.get("task_type") or "<unknown>")].append(row)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as fh:
        for task_type in sorted(groups):
            for row in groups[task_type][:per_task_type]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "wrote": str(output_manifest),
                "per_task_type": per_task_type,
                "counts": {
                    key: min(len(value), per_task_type) for key, value in sorted(groups.items())
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return output_manifest


def compare_reports(
    *,
    baseline_dir: Path,
    candidate_dir: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    baseline_report = _load_report(baseline_dir)
    candidate_report = _load_report(candidate_dir)
    baseline_rows = _load_detail_rows(baseline_dir)
    candidate_rows = _load_detail_rows(candidate_dir)

    diffs = []
    for base_row, cand_row in zip(baseline_rows, candidate_rows, strict=False):
        if (
            base_row.get("task_id") != cand_row.get("task_id")
            or base_row.get("strict_success") != cand_row.get("strict_success")
            or base_row.get("terminated_by") != cand_row.get("terminated_by")
            or base_row.get("failure_class") != cand_row.get("failure_class")
        ):
            diffs.append(
                {
                    "task_id": base_row.get("task_id"),
                    "task_type": base_row.get("task_type"),
                    "baseline": {
                        "strict_success": base_row.get("strict_success"),
                        "terminated_by": base_row.get("terminated_by"),
                        "failure_class": base_row.get("failure_class"),
                        "fail_reasons": base_row.get("fail_reasons"),
                    },
                    "candidate": {
                        "strict_success": cand_row.get("strict_success"),
                        "terminated_by": cand_row.get("terminated_by"),
                        "failure_class": cand_row.get("failure_class"),
                        "fail_reasons": cand_row.get("fail_reasons"),
                    },
                }
            )

    baseline_summary = baseline_report["scripted_replay"]
    candidate_summary = candidate_report["scripted_replay"]
    comparison = {
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "baseline": _compact_summary(baseline_summary),
        "candidate": _compact_summary(candidate_summary),
        "delta": {
            "strict_success_rate": candidate_summary["strict_success_rate"]
            - baseline_summary["strict_success_rate"],
            "hard_violation_rate": candidate_summary["hard_violation_rate"]
            - baseline_summary["hard_violation_rate"],
            "n_divergent": candidate_summary.get("n_divergent", 0)
            - baseline_summary.get("n_divergent", 0),
            "n_completed": candidate_summary.get("n_completed", 0)
            - baseline_summary.get("n_completed", 0),
        },
        "per_task_diffs_count": len(diffs),
        "per_task_diffs_preview": diffs[:50],
    }
    text = json.dumps(comparison, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    return comparison


def _compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_evaluated": summary.get("n_evaluated"),
        "strict_success_rate": summary.get("strict_success_rate"),
        "hard_violation_rate": summary.get("hard_violation_rate"),
        "n_divergent": summary.get("n_divergent"),
        "n_completed": summary.get("n_completed"),
        "by_task_type": summary.get("by_task_type"),
    }


def _load_report(run_dir: Path) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads((run_dir / "l3_report.json").read_text(encoding="utf-8")),
    )


def _load_detail_rows(run_dir: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in (run_dir / "l3_scripted_detail.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stream1-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--resume", action="store_true", help="Resume from existing l3_scripted_detail.jsonl rows."
    )


def _hard_exit_after_report(code: int) -> None:
    """Flush stdio and terminate the process immediately.

    Used by the GPU-serving CLI commands (vllm-l3 / art-l3) once the L3 report
    is already written to disk.  vLLM/ART spawn worker processes and background
    threads that can fail to join at normal interpreter shutdown, hanging the
    process and holding GPU memory.  ``os._exit`` bypasses atexit/thread joins
    so the next pipeline stage (a separate process) can proceed.
    """

    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 A4 seed L3 verification")
    sub = parser.add_subparsers(dest="cmd", required=True)

    manifest = sub.add_parser("make-balanced-manifest")
    manifest.add_argument("--source-manifest", required=True)
    manifest.add_argument("--output-manifest", required=True)
    manifest.add_argument("--per-task-type", type=int, default=8)

    vllm = sub.add_parser("vllm-l3")
    _add_common_eval_args(vllm)
    vllm.add_argument("--model", required=True)
    vllm.add_argument("--lora-path")
    vllm.add_argument("--tokenizer")
    vllm.add_argument("--max-model-len", type=int, default=8192)
    vllm.add_argument("--gpu-memory-utilization", type=float, default=0.90)

    art = sub.add_parser("art-l3")
    _add_common_eval_args(art)
    art.add_argument("--merged-model", required=True)
    art.add_argument("--art-backend-dir", default=".art_seed_verify")
    art.add_argument("--art-model-name", default="agent-grpo-seed-verify")
    art.add_argument("--art-project", default="agentic-gov-phase6-seed-verify")
    art.add_argument("--max-seq-length", type=int, default=8192)
    art.add_argument(
        "--art-load-in-4bit",
        action="store_true",
        help=(
            "Use ART/Unsloth load_in_4bit=True for seed verify. Default is false "
            "so local merged full models load without Unsloth trying to resolve "
            "a 4-bit model online."
        ),
    )

    compare = sub.add_parser("compare")
    compare.add_argument("--baseline-dir", required=True)
    compare.add_argument("--candidate-dir", required=True)
    compare.add_argument("--output-path")

    args = parser.parse_args()
    if args.cmd == "make-balanced-manifest":
        write_balanced_manifest(
            source_manifest=Path(args.source_manifest),
            output_manifest=Path(args.output_manifest),
            per_task_type=args.per_task_type,
        )
        return 0
    if args.cmd == "vllm-l3":
        asyncio.run(
            run_vllm_l3_eval(
                stream1_dir=Path(args.stream1_dir),
                manifest=Path(args.manifest),
                out_dir=Path(args.out_dir),
                model_name_or_path=args.model,
                lora_path=args.lora_path,
                tokenizer_name_or_path=args.tokenizer,
                max_turns=args.max_turns,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                resume=args.resume,
            )
        )
        # The report is already flushed to disk inside run_vllm_l3_eval.  vLLM
        # spawns EngineCore worker processes/threads that can fail to join at
        # interpreter shutdown, hanging the process (and pinning GPU memory)
        # AFTER a complete run.  Because seed_verify.sh runs each stage as a
        # SEPARATE `python -m` process, stage 2 (ART) cannot start until this
        # process exits.  Hard-exit so a lingering vLLM worker never blocks the
        # pipeline.  Safe: this is a one-shot eval CLI with nothing left to do.
        _hard_exit_after_report(0)
    if args.cmd == "art-l3":
        asyncio.run(
            run_art_l3_eval(
                stream1_dir=Path(args.stream1_dir),
                manifest=Path(args.manifest),
                out_dir=Path(args.out_dir),
                merged_model=args.merged_model,
                art_backend_dir=Path(args.art_backend_dir),
                art_model_name=args.art_model_name,
                art_project=args.art_project,
                max_turns=args.max_turns,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                max_seq_length=args.max_seq_length,
                art_load_in_4bit=args.art_load_in_4bit,
                resume=args.resume,
            )
        )
        # Same rationale as vllm-l3: ART/unsloth also keeps a vLLM server and
        # background tasks alive; hard-exit once the report is on disk so the
        # `compare` stage (next separate process) is never blocked.
        _hard_exit_after_report(0)
    if args.cmd == "compare":
        compare_reports(
            baseline_dir=Path(args.baseline_dir),
            candidate_dir=Path(args.candidate_dir),
            output_path=Path(args.output_path) if args.output_path else None,
        )
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(_cli())
