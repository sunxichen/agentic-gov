"""Phase 3/6 train-vs-inference token-diff gate (experiment-note 011 §7.4).

Authoritative consistency check behind the Phase 6 A4 seed-verify story:

    (1) TRAINING truth   = LLaMA-Factory ``template: qwen`` ``encode_multiturn``
                           (the exact token sequence the SFT trainer saw)
    (2) INFERENCE render = model dir ``chat_template.jinja`` via
                           ``tokenizer.apply_chat_template(..., tools=...)``
                           (what vLLM / ART actually feed the model)

If (1) and (2) are not token-identical, train/inference skew exists regardless
of how good downstream metrics look.  This script turns "I think it's aligned"
into "I proved it" by diffing the two token id sequences position-by-position.

Two modes:

* ``lf-vs-jinja`` (default, the real §7.4 gate): requires ``llamafactory``
  installed in the env.  Compares LF Python template encode vs jinja render.
* ``jinja-variants`` (no LF needed): compares the jinja render under the
  *actual* inference recipe (no thinking kwarg) vs ``enable_thinking=False``.
  Demonstrates that the kwarg INSERTS tokens (the 0.0 -> 0.6875 hard-violation
  regression we hit), so it must stay off for a ``template: qwen`` checkpoint.

Data source: the real Phase 3 ShareGPT rows (``agent_sft_*.jsonl``) so the diff
exercises representative multi-turn + tool-call + observation conversations.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, cast

from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir


def _read_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(cast(dict[str, Any], json.loads(line)))
        if len(rows) >= limit:
            break
    if not rows:
        raise RuntimeError(f"dataset file is empty: {path}")
    return rows


def _parse_tools(tools_field: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Return (tools_list_for_jinja, tools_json_str_for_lf)."""

    if not tools_field:
        return None, None
    if isinstance(tools_field, str):
        parsed = json.loads(tools_field)
        return (parsed if isinstance(parsed, list) else None), tools_field
    if isinstance(tools_field, list):
        return tools_field, json.dumps(tools_field, ensure_ascii=False)
    return None, None


def _remap_observation_to_tool(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """LlamaFactory ShareGPT ``observation`` role -> model-native ``tool`` role."""

    return [{**m, "role": "tool"} if m.get("role") == "observation" else dict(m) for m in messages]


def _parse_role_map(spec: str | None) -> dict[str, str]:
    """Parse ``agent=user,simulator=assistant`` into a role-rename map.

    Simulator SFT uses custom ShareGPT roles (``agent``/``simulator``) that LF's
    loader maps to ``user``/``assistant`` via dataset_info tags (see note 013).
    This replicates that mapping so both the LF and jinja sides see canonical roles.
    """

    out: dict[str, str] = {}
    if not spec:
        return out
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        key, _, value = pair.partition("=")
        key, value = key.strip(), value.strip()
        if key and value:
            out[key] = value
    return out


def _apply_role_map(
    messages: list[dict[str, str]], role_map: dict[str, str]
) -> list[dict[str, str]]:
    if not role_map:
        return [dict(m) for m in messages]
    return [{**m, "role": role_map.get(m.get("role", ""), m.get("role", ""))} for m in messages]


def _unwrap_ids(result: Any) -> list[int]:
    if isinstance(result, list) and result and isinstance(result[0], list):
        return cast(list[int], result[0])
    if isinstance(result, list):
        return cast(list[int], result)
    if hasattr(result, "input_ids"):
        return cast(list[int], result.input_ids)
    with contextlib.suppress(KeyError, TypeError, IndexError):
        return cast(list[int], result["input_ids"])
    raise TypeError(f"cannot extract input_ids from {type(result)!r}")


def jinja_render_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]] | None,
    enable_thinking: bool | None,
    system: str | None = None,
) -> list[int]:
    """Render the FULL conversation the way vLLM/ART feed the model.

    ``enable_thinking=None`` means: do not pass the kwarg at all (this is the
    fixed inference recipe in ``vllm_backend.py`` / ``seed_verify_l3.py``).
    ``system`` (when given) is prepended as a system message -- used for datasets
    that carry system text in a separate column (e.g. simulator SFT).
    """

    msgs = _remap_observation_to_tool(messages)
    if system is not None:
        msgs = [{"role": "system", "content": system}, *msgs]
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
    if tools is not None:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    result = tokenizer.apply_chat_template(msgs, **kwargs)
    return _unwrap_ids(result)


def lf_train_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools_str: str | None,
    lf_template: str,
    system_override: str | None = None,
) -> list[int]:
    """The exact token sequence LLaMA-Factory's trainer builds for these turns.

    Concatenates ``encode_multiturn`` (prompt_ids + response_ids) per round,
    which is precisely the trainer input_ids construction.  ``system_override``
    supplies system text from a separate dataset column (e.g. simulator SFT),
    matching how LF feeds the ``system`` column to ``encode_multiturn``.
    """

    try:
        from llamafactory.data.template import get_template_and_fix_tokenizer
        from llamafactory.hparams import DataArguments
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "lf-vs-jinja mode requires `llamafactory` installed in this env. "
            "Run on the training server, or use --mode jinja-variants."
        ) from exc

    data_args = DataArguments(template=lf_template)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)

    system: str | None = system_override
    body: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "system":
            system = str(msg.get("content", ""))
        else:
            body.append({"role": str(msg.get("role")), "content": str(msg.get("content", ""))})

    encoded = template.encode_multiturn(
        tokenizer,
        body,
        system=system,
        tools=tools_str,
    )
    train_ids: list[int] = []
    for pair in encoded:
        prompt_ids, response_ids = pair
        train_ids.extend(prompt_ids)
        train_ids.extend(response_ids)
    return train_ids


def lf_train_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools_str: str | None,
    lf_template: str,
    system_override: str | None = None,
) -> str:
    """Decode the LF training token sequence back to text for eyeball diffing."""

    ids = lf_train_ids(
        tokenizer,
        messages,
        tools_str=tools_str,
        lf_template=lf_template,
        system_override=system_override,
    )
    return cast(str, tokenizer.decode(ids, skip_special_tokens=False))


def jinja_render_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]] | None,
    enable_thinking: bool | None,
    system: str | None = None,
) -> str:
    """Render the full conversation as a string the way vLLM/ART feed the model."""

    msgs = _remap_observation_to_tool(messages)
    if system is not None:
        msgs = [{"role": "system", "content": system}, *msgs]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if tools is not None:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return cast(str, tokenizer.apply_chat_template(msgs, **kwargs))


def diff_ids(
    a: list[int],
    b: list[int],
    *,
    tokenizer: Any,
    label_a: str,
    label_b: str,
    context: int = 12,
) -> dict[str, Any]:
    common = 0
    for x, y in zip(a, b, strict=False):
        if x == y:
            common += 1
        else:
            break
    identical = a == b
    report: dict[str, Any] = {
        "identical": identical,
        "len_a": len(a),
        "len_b": len(b),
        "common_prefix": common,
        "label_a": label_a,
        "label_b": label_b,
    }
    if not identical:
        lo = max(0, common - context)
        a_ctx = a[lo : common + context]
        b_ctx = b[lo : common + context]
        report["first_divergence_index"] = common
        report["context_decoded"] = {
            label_a: tokenizer.decode(a_ctx, skip_special_tokens=False),
            label_b: tokenizer.decode(b_ctx, skip_special_tokens=False),
        }
        report["context_ids"] = {label_a: a_ctx, label_b: b_ctx}
    return report


def _load_tokenizer(name: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError("transformers not installed in this env") from exc
    normalize_tokenizer_dir(name)
    return AutoTokenizer.from_pretrained(name, trust_remote_code=True)


def run(
    *,
    dataset_path: Path,
    tokenizer_name: str,
    mode: str,
    lf_template: str,
    num_rows: int,
    jinja_enable_thinking: bool | None,
    role_map: dict[str, str] | None = None,
    system_field: str | None = None,
) -> int:
    tokenizer = _load_tokenizer(tokenizer_name)
    rows = _read_rows(dataset_path, num_rows)
    role_map = role_map or {}

    any_divergent = False
    results: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            print(f"SKIP row {i}: no messages", file=sys.stderr)
            continue
        messages = _apply_role_map(messages, role_map)
        tools_list, tools_str = _parse_tools(row.get("tools"))
        system_text: str | None = None
        if system_field:
            raw_system = row.get(system_field)
            system_text = raw_system if isinstance(raw_system, str) and raw_system else None

        if mode == "lf-vs-jinja":
            train = lf_train_ids(
                tokenizer,
                messages,
                tools_str=tools_str,
                lf_template=lf_template,
                system_override=system_text,
            )
            infer = jinja_render_ids(
                tokenizer,
                messages,
                tools=tools_list,
                enable_thinking=jinja_enable_thinking,
                system=system_text,
            )
            rep = diff_ids(
                train,
                infer,
                tokenizer=tokenizer,
                label_a=f"train[lf:{lf_template}]",
                label_b="infer[jinja]",
            )
        elif mode == "jinja-variants":
            no_kwarg = jinja_render_ids(
                tokenizer, messages, tools=tools_list, enable_thinking=None, system=system_text
            )
            thinking_off = jinja_render_ids(
                tokenizer, messages, tools=tools_list, enable_thinking=False, system=system_text
            )
            rep = diff_ids(
                no_kwarg,
                thinking_off,
                tokenizer=tokenizer,
                label_a="jinja[no-kwarg]",
                label_b="jinja[enable_thinking=False]",
            )
        elif mode == "dump":
            # Eyeball the full rendered strings side by side so we can author an
            # equivalent jinja (tools / observation segments included).
            train_txt = lf_train_text(
                tokenizer,
                messages,
                tools_str=tools_str,
                lf_template=lf_template,
                system_override=system_text,
            )
            infer_txt = jinja_render_text(
                tokenizer,
                messages,
                tools=tools_list,
                enable_thinking=jinja_enable_thinking,
                system=system_text,
            )
            print(f"\n========== row {i} sample_id={row.get('sample_id')} ==========")
            print(f"---------- TRAIN[lf:{lf_template}] ----------")
            print(train_txt)
            print("---------- INFER[jinja] ----------")
            print(infer_txt)
            rep = {"identical": train_txt == infer_txt}
        else:
            raise AssertionError(mode)

        rep["row_index"] = i
        rep["sample_id"] = row.get("sample_id")
        results.append(rep)
        any_divergent = any_divergent or not rep["identical"]

    if mode == "dump":
        # Dump mode is for human inspection; the JSON summary is noise.
        return 1 if any_divergent else 0

    summary = {
        "mode": mode,
        "tokenizer": tokenizer_name,
        "dataset": str(dataset_path),
        "rows_checked": len(results),
        "rows_divergent": sum(1 for r in results if not r["identical"]),
        "verdict": "DIVERGENT" if any_divergent else "IDENTICAL",
    }
    print(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2))
    return 1 if any_divergent else 0


def _resolve_dataset(dataset_dir: Path, dataset: str) -> Path:
    info_path = dataset_dir / "dataset_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        spec = info.get(dataset)
        if isinstance(spec, dict) and "file_name" in spec:
            return dataset_dir / str(spec["file_name"])
    direct = dataset_dir / f"{dataset}.jsonl"
    if direct.exists():
        return direct
    raise FileNotFoundError(
        f"could not resolve dataset {dataset!r} under {dataset_dir} "
        "(no dataset_info.json entry and no <dataset>.jsonl)"
    )


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Train(LF template) vs inference(jinja) token-diff gate (note 011 §7.4)."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="LlamaFactory dataset_dir (folder with agent_sft_*.jsonl + dataset_info.json).",
    )
    parser.add_argument("--dataset", default="agent_sft_main")
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Tokenizer/model path. Use the MERGED model dir to validate the candidate, "
        "or the base Qwen3-8B dir to validate the baseline.",
    )
    parser.add_argument(
        "--mode",
        choices=["lf-vs-jinja", "jinja-variants", "dump"],
        default="lf-vs-jinja",
    )
    parser.add_argument("--lf-template", default="qwen")
    parser.add_argument("--num-rows", type=int, default=8)
    parser.add_argument(
        "--jinja-enable-thinking",
        choices=["unset", "true", "false"],
        default="unset",
        help="lf-vs-jinja only: how the jinja side passes enable_thinking. "
        "'unset' matches the fixed inference recipe (no kwarg).",
    )
    parser.add_argument(
        "--role-map",
        default=None,
        help="Rename ShareGPT roles before rendering, e.g. "
        "'agent=user,simulator=assistant' for simulator SFT (see note 013).",
    )
    parser.add_argument(
        "--system-field",
        default=None,
        help="Row key holding system text in a separate column (e.g. 'system' for "
        "simulator SFT). Prepended as a system message on both LF and jinja sides.",
    )
    args = parser.parse_args()

    enable_map: dict[str, bool | None] = {"unset": None, "true": True, "false": False}
    dataset_path = _resolve_dataset(Path(args.dataset_dir), args.dataset)
    return run(
        dataset_path=dataset_path,
        tokenizer_name=args.tokenizer,
        mode=args.mode,
        lf_template=args.lf_template,
        num_rows=args.num_rows,
        jinja_enable_thinking=enable_map[args.jinja_enable_thinking],
        role_map=_parse_role_map(args.role_map),
        system_field=args.system_field,
    )


if __name__ == "__main__":
    raise SystemExit(_cli())
