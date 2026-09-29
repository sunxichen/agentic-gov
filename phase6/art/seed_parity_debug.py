"""Fine-grained Phase 6 A4 seed-parity diagnostics.

This module complements ``phase6.art.seed_verify_l3``.  It is designed for the
CUDA server but keeps GPU-heavy imports inside subcommands:

* ``prompt-diff``: no GPU required.  Reconstructs representative gold-runtime
  history prefixes and compares chat-template token ids across tokenizers and
  rendering variants.
* ``hf-logits``: GPU recommended.  Compares next-token logits for
  HF(base+LoRA) vs HF(merged) on the exact same rendered prompt.

The one-command launcher is ``scripts/phase6_seed_parity_autodl.sh``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, cast

from phase3.data.convert_stream1_to_llamafactory import (
    STREAM1_FILES,
    tools_string_for_task_type,
)

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir
from agentic_gov.schemas.task import CanonicalTask


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_stream1_rows(stream1_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for file_name in STREAM1_FILES.values():
        path = stream1_dir / file_name
        for row in _read_jsonl(path):
            task = row.get("task") if isinstance(row.get("task"), dict) else row
            task_id = task.get("task_id") if isinstance(task, dict) else None
            if isinstance(task_id, str):
                out[task_id] = row
    return out


def _task_payload(row: dict[str, Any]) -> dict[str, Any]:
    task = row.get("task") if isinstance(row.get("task"), dict) else row
    return cast(dict[str, Any], task)


def _task_from_row(row: dict[str, Any]) -> CanonicalTask:
    return CanonicalTask.model_validate(_task_payload(row))


def _unwrap_ids(result: Any) -> list[int]:
    if isinstance(result, list) and result and isinstance(result[0], list):
        return cast(list[int], result[0])
    if isinstance(result, list):
        return cast(list[int], result)
    if hasattr(result, "input_ids"):
        return cast(list[int], result.input_ids)
    try:
        return cast(list[int], result["input_ids"])
    except Exception as exc:  # pragma: no cover - defensive
        raise TypeError(f"cannot extract input_ids from {type(result)!r}") from exc


def _tool_content(turn: dict[str, Any]) -> str:
    payload: dict[str, Any] = {"status": turn.get("status")}
    if turn.get("status") == "ok":
        payload["response"] = turn.get("response") or {}
    else:
        payload["error_code"] = turn.get("error_code")
        payload["error_detail"] = turn.get("error_detail")
    return json.dumps(payload, ensure_ascii=False)


def _turn_to_runtime_message(turn: dict[str, Any]) -> dict[str, str] | None:
    role = turn.get("role")
    if role == "user":
        return {"role": "user", "content": str(turn.get("content") or "")}
    if role == "assistant":
        return {
            "role": "assistant",
            "content": str(turn.get("raw_output") or turn.get("content") or ""),
        }
    if role in {"tool", "observation"}:
        # Runtime stores tool results as ShareGPT observation; vLLM/HF Qwen
        # templates render them after observation->tool remapping.
        return {"role": "observation", "content": _tool_content(turn)}
    return None


def _observation_as_tool(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {**msg, "role": "tool"} if msg.get("role") == "observation" else dict(msg)
        for msg in messages
    ]


def _assistant_prefixes_from_gold(
    row: dict[str, Any], *, max_prefixes: int | None
) -> list[dict[str, Any]]:
    raw_traj = row.get("trajectory") or row.get("gold_trajectory") or {}
    turns = raw_traj.get("turns") if isinstance(raw_traj, dict) else None
    if not isinstance(turns, list):
        return []
    prefixes: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        if turn.get("role") == "assistant":
            prefixes.append(
                {
                    "turn_index": turn.get("turn_index"),
                    "history": [dict(m) for m in history],
                    "gold_assistant_head": str(turn.get("raw_output") or "")[:500],
                }
            )
            if max_prefixes is not None and len(prefixes) >= max_prefixes:
                break
        msg = _turn_to_runtime_message(turn)
        if msg is not None:
            history.append(msg)
    return prefixes


def _render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]],
    tokenize: bool,
    enable_thinking: bool | None = None,
) -> str | list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": True,
        "tools": tools,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    result = tokenizer.apply_chat_template(_observation_as_tool(messages), **kwargs)
    if tokenize:
        return _unwrap_ids(result)
    return cast(str, result)


def _diff_ids(
    a: list[int], b: list[int], tokenizer: Any, *, label_a: str, label_b: str
) -> dict[str, Any]:
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    out: dict[str, Any] = {
        "label_a": label_a,
        "label_b": label_b,
        "identical": a == b,
        "len_a": len(a),
        "len_b": len(b),
        "common_prefix": common,
    }
    if a != b:
        lo = max(0, common - 10)
        hi_a = min(len(a), common + 10)
        hi_b = min(len(b), common + 10)
        out["a_context_ids"] = a[lo:hi_a]
        out["b_context_ids"] = b[lo:hi_b]
        out["a_context_text"] = tokenizer.decode(a[lo:hi_a], skip_special_tokens=False)
        out["b_context_text"] = tokenizer.decode(b[lo:hi_b], skip_special_tokens=False)
    return out


def _load_tokenizer(path: str) -> Any:
    from transformers import AutoTokenizer

    normalize_tokenizer_dir(path)
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def run_prompt_diff(
    *,
    stream1_dir: Path,
    manifest: Path,
    output_path: Path,
    base_tokenizer: str,
    agent_tokenizer: str,
    merged_tokenizer: str,
    task_ids: list[str],
    max_tasks: int,
    max_prefixes_per_task: int,
) -> dict[str, Any]:
    rows = _load_stream1_rows(stream1_dir)
    manifest_rows = _read_jsonl(manifest)
    if task_ids:
        selected_ids = task_ids
    else:
        selected_ids = [
            str(r.get("task_id")) for r in manifest_rows[:max_tasks] if r.get("task_id")
        ]

    tokenizers = {
        "base_tokenizer": _load_tokenizer(base_tokenizer),
        "agent_tokenizer": _load_tokenizer(agent_tokenizer),
        "merged_tokenizer": _load_tokenizer(merged_tokenizer),
    }
    tokenizer_paths = {
        "base_tokenizer": base_tokenizer,
        "agent_tokenizer": agent_tokenizer,
        "merged_tokenizer": merged_tokenizer,
    }

    reports: list[dict[str, Any]] = []
    aggregate = {
        "agent_vs_merged_all_identical": True,
        "base_vs_merged_all_identical": True,
        "enable_thinking_false_changes_any": False,
        "n_prefixes": 0,
    }
    for task_id in selected_ids:
        row = rows.get(task_id)
        if row is None:
            reports.append({"task_id": task_id, "error": "missing_stream1_row"})
            continue
        task = _task_from_row(row)
        tools = json.loads(tools_string_for_task_type(task.task_type))
        prefixes = _assistant_prefixes_from_gold(row, max_prefixes=max_prefixes_per_task)
        task_report: dict[str, Any] = {
            "task_id": task_id,
            "task_type": task.task_type,
            "n_prefixes": len(prefixes),
            "prefixes": [],
        }
        for prefix in prefixes:
            messages = cast(list[dict[str, str]], prefix["history"])
            ids_agent = cast(
                list[int],
                _render_chat(tokenizers["agent_tokenizer"], messages, tools=tools, tokenize=True),
            )
            ids_merged = cast(
                list[int],
                _render_chat(tokenizers["merged_tokenizer"], messages, tools=tools, tokenize=True),
            )
            ids_base = cast(
                list[int],
                _render_chat(tokenizers["base_tokenizer"], messages, tools=tools, tokenize=True),
            )
            ids_think_false = cast(
                list[int],
                _render_chat(
                    tokenizers["merged_tokenizer"],
                    messages,
                    tools=tools,
                    tokenize=True,
                    enable_thinking=False,
                ),
            )
            agent_vs_merged = _diff_ids(
                ids_agent,
                ids_merged,
                tokenizers["merged_tokenizer"],
                label_a="agent_tokenizer",
                label_b="merged_tokenizer",
            )
            base_vs_merged = _diff_ids(
                ids_base,
                ids_merged,
                tokenizers["merged_tokenizer"],
                label_a="base_tokenizer",
                label_b="merged_tokenizer",
            )
            no_think_vs_false = _diff_ids(
                ids_merged,
                ids_think_false,
                tokenizers["merged_tokenizer"],
                label_a="no_enable_thinking_kwarg",
                label_b="enable_thinking_false",
            )
            aggregate["n_prefixes"] += 1
            aggregate["agent_vs_merged_all_identical"] = bool(
                aggregate["agent_vs_merged_all_identical"] and agent_vs_merged["identical"]
            )
            aggregate["base_vs_merged_all_identical"] = bool(
                aggregate["base_vs_merged_all_identical"] and base_vs_merged["identical"]
            )
            aggregate["enable_thinking_false_changes_any"] = bool(
                aggregate["enable_thinking_false_changes_any"] or not no_think_vs_false["identical"]
            )
            task_report["prefixes"].append(
                {
                    "turn_index": prefix.get("turn_index"),
                    "history_len": len(messages),
                    "agent_vs_merged": agent_vs_merged,
                    "base_vs_merged": base_vs_merged,
                    "no_think_vs_enable_false": no_think_vs_false,
                    "rendered_prompt_head": cast(
                        str,
                        _render_chat(
                            tokenizers["merged_tokenizer"], messages, tools=tools, tokenize=False
                        ),
                    )[:2000],
                    "gold_assistant_head": prefix.get("gold_assistant_head"),
                }
            )
        reports.append(task_report)

    payload: dict[str, Any] = {
        "kind": "prompt_token_diff",
        "stream1_dir": str(stream1_dir),
        "manifest": str(manifest),
        "tokenizer_paths": tokenizer_paths,
        "aggregate": aggregate,
        "tasks": reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"wrote": str(output_path), "aggregate": aggregate}, ensure_ascii=False, indent=2
        ),
        flush=True,
    )
    return payload


def _render_first_prompt(
    *,
    stream1_dir: Path,
    task_id: str,
    tokenizer_path: str,
) -> tuple[list[int], str, CanonicalTask]:
    rows = _load_stream1_rows(stream1_dir)
    row = rows[task_id]
    task = _task_from_row(row)
    tools = json.loads(tools_string_for_task_type(task.task_type))
    prefixes = _assistant_prefixes_from_gold(row, max_prefixes=1)
    if not prefixes:
        raise RuntimeError(f"no assistant prefix found for task_id={task_id}")
    tok = _load_tokenizer(tokenizer_path)
    messages = cast(list[dict[str, str]], prefixes[0]["history"])
    ids = cast(list[int], _render_chat(tok, messages, tools=tools, tokenize=True))
    text = cast(str, _render_chat(tok, messages, tools=tools, tokenize=False))
    return ids, text, task


def _topk_from_logits(logits: Any, tokenizer: Any, *, k: int) -> list[dict[str, Any]]:
    import torch

    values, indices = torch.topk(logits.float(), k=k)
    return [
        {
            "rank": i + 1,
            "token_id": int(idx),
            "logit": float(val),
            "token": tokenizer.decode([int(idx)], skip_special_tokens=False),
        }
        for i, (idx, val) in enumerate(zip(indices.tolist(), values.tolist(), strict=False))
    ]


def run_hf_logits(
    *,
    stream1_dir: Path,
    output_path: Path,
    base_model: str,
    lora_path: str,
    merged_model: str,
    tokenizer_path: str,
    task_ids: list[str],
    dtype: str,
    top_k: int,
) -> dict[str, Any]:
    import torch

    # PEFT 0.14+/ART envs may have torchao installed even when its C++/Python
    # version is incompatible with the local torch build.  PEFT's LoRA module
    # dispatcher probes torchao before falling back to ordinary torch Linear
    # modules, and some versions raise ImportError instead of simply returning
    # False.  Logit parity does not need torchao at all, so force-disable that
    # optional dispatcher locally rather than requiring users to mutate the ART
    # venv.
    try:  # pragma: no cover - server-env compatibility shim
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_torchao_available = lambda: False  # type: ignore[assignment]
        try:
            import peft.tuners.lora.torchao as peft_lora_torchao

            peft_lora_torchao.is_torchao_available = lambda: False  # type: ignore[assignment]
        except Exception:
            pass
    except Exception:
        pass

    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    normalize_tokenizer_dir(merged_model)
    tok = _load_tokenizer(tokenizer_path)
    torch_dtype = getattr(torch, dtype)
    cases: list[dict[str, Any]] = []
    for task_id in task_ids:
        ids, prompt_text, task = _render_first_prompt(
            stream1_dir=stream1_dir,
            task_id=task_id,
            tokenizer_path=tokenizer_path,
        )
        input_ids = torch.tensor([ids], dtype=torch.long)
        if torch.cuda.is_available():
            input_ids = input_ids.cuda()

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        lora_model = PeftModel.from_pretrained(base, lora_path)
        lora_model.eval()
        with torch.inference_mode():
            logits_lora = lora_model(input_ids=input_ids).logits[0, -1].detach().float().cpu()
        del lora_model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        merged = AutoModelForCausalLM.from_pretrained(
            merged_model,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        merged.eval()
        with torch.inference_mode():
            logits_merged = merged(input_ids=input_ids).logits[0, -1].detach().float().cpu()
        del merged
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        diff = (logits_lora - logits_merged).abs()
        cases.append(
            {
                "task_id": task_id,
                "task_type": task.task_type,
                "prompt_token_count": len(ids),
                "prompt_head": prompt_text[:2000],
                "max_abs_logit_diff": float(diff.max().item()),
                "mean_abs_logit_diff": float(diff.mean().item()),
                "rmse_logit_diff": float(
                    math.sqrt(torch.mean((logits_lora - logits_merged) ** 2).item())
                ),
                "top_lora": _topk_from_logits(logits_lora, tok, k=top_k),
                "top_merged": _topk_from_logits(logits_merged, tok, k=top_k),
                "argmax_equal": int(torch.argmax(logits_lora).item())
                == int(torch.argmax(logits_merged).item()),
            }
        )

    payload = {
        "kind": "hf_logits_parity",
        "base_model": base_model,
        "lora_path": lora_path,
        "merged_model": merged_model,
        "tokenizer_path": tokenizer_path,
        "dtype": dtype,
        "cases": cases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"wrote": str(output_path), "n_cases": len(cases)}, ensure_ascii=False, indent=2
        ),
        flush=True,
    )
    return payload


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 seed parity fine-grained diagnostics")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prompt = sub.add_parser("prompt-diff")
    prompt.add_argument("--stream1-dir", required=True)
    prompt.add_argument("--manifest", required=True)
    prompt.add_argument("--output-path", required=True)
    prompt.add_argument("--base-tokenizer", required=True)
    prompt.add_argument("--agent-tokenizer", required=True)
    prompt.add_argument("--merged-tokenizer", required=True)
    prompt.add_argument("--task-id", action="append", default=[])
    prompt.add_argument("--max-tasks", type=int, default=4)
    prompt.add_argument("--max-prefixes-per-task", type=int, default=4)

    logits = sub.add_parser("hf-logits")
    logits.add_argument("--stream1-dir", required=True)
    logits.add_argument("--output-path", required=True)
    logits.add_argument("--base-model", required=True)
    logits.add_argument("--lora-path", required=True)
    logits.add_argument("--merged-model", required=True)
    logits.add_argument("--tokenizer", required=True)
    logits.add_argument("--task-id", action="append", required=True)
    logits.add_argument("--dtype", default="bfloat16")
    logits.add_argument("--top-k", type=int, default=10)

    args = parser.parse_args()
    if args.cmd == "prompt-diff":
        run_prompt_diff(
            stream1_dir=Path(args.stream1_dir),
            manifest=Path(args.manifest),
            output_path=Path(args.output_path),
            base_tokenizer=args.base_tokenizer,
            agent_tokenizer=args.agent_tokenizer,
            merged_tokenizer=args.merged_tokenizer,
            task_ids=list(args.task_id or []),
            max_tasks=args.max_tasks,
            max_prefixes_per_task=args.max_prefixes_per_task,
        )
        return 0
    if args.cmd == "hf-logits":
        run_hf_logits(
            stream1_dir=Path(args.stream1_dir),
            output_path=Path(args.output_path),
            base_model=args.base_model,
            lora_path=args.lora_path,
            merged_model=args.merged_model,
            tokenizer_path=args.tokenizer,
            task_ids=list(args.task_id or []),
            dtype=args.dtype,
            top_k=args.top_k,
        )
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(_cli())
