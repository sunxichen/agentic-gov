"""Phase 3 tokenization smoke test (B6 / plan §7.4).

Hard pre-flight gate.  Run before any real Agent SFT or Simulator SFT
launch.  Failure = do NOT start training.

Assertions (all 5 are hard):

  1. assistant turn label != -100              (the trainer learns it)
  2. user turn label == -100                   (the trainer ignores it)
  3. observation (tool) turn label == -100     (the trainer ignores it)
  4. tools schema is in the prompt but masked  (label all -100)
  5. ``<analysis>...</analysis>`` content from previous assistant
     turns is preserved in the rendered history string — i.e. the
     chosen ``template`` (default: ``qwen``) does NOT strip it.

The script intentionally does NOT require LlamaFactory itself to be
installed.  It mirrors the tokenization recipe that LF uses for
ShareGPT data so the same per-role mask logic gets exercised end-to-end.

Portability notes (Qwen3 + transformers):

  * Role mapping — LlamaFactory's ShareGPT format uses ``observation``
    for tool results, but Qwen3's Jinja chat template only handles
    ``system / user / assistant / tool``.  Unknown roles are silently
    dropped, which would make tool results invisible in the rendered
    conversation.  We remap ``observation`` → ``tool`` before calling
    ``apply_chat_template``.

  * ``enable_thinking=False`` — Qwen3's template conditionally injects
    ``<think>…</think>`` into the last assistant turn via ``loop.last``.
    Because the smoke test truncates the message list at different
    points for prefix-alignment, the same assistant turn can be
    ``loop.last=True`` in one call but ``False`` in another, breaking
    token-position alignment.  Disabling thinking mode makes rendering
    deterministic across truncation boundaries.  We intentionally do
    NOT map ``<analysis>`` to ``<think>`` because Qwen3 may strip
    historical ``<think>`` blocks, which would destroy multi-turn
    reasoning context.

  * BatchEncoding unwrap — some ``transformers`` versions / custom
    tokenizers (``trust_remote_code=True``) return a ``BatchEncoding``
    (``UserDict`` subclass, not ``dict``) from
    ``apply_chat_template(tokenize=True)``.  We extract the plain
    ``List[int]`` before doing token-position arithmetic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

# Standalone (no LlamaFactory dependency).  We use the model's
# native chat template via ``transformers.AutoTokenizer``.  If the model
# weights are not pulled locally, the user must point ``--tokenizer`` at
# a local snapshot or pre-cache it.


def _read_first_row(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"dataset file not found: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            return cast(dict[str, Any], json.loads(line))
    raise RuntimeError(f"dataset file is empty: {path}")


def _remap_observation_to_tool(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Map LlamaFactory ``observation`` role to the model-native ``tool`` role.

    LlamaFactory's ShareGPT formatter uses ``observation`` for tool results,
    but Qwen3's chat template only handles ``system / user / assistant / tool``.
    Passing ``observation`` through verbatim causes the template to silently
    drop those turns, breaking prefix-alignment in the per-role mask logic.
    """

    out: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "observation":
            out.append({**msg, "role": "tool"})
        else:
            out.append(msg)
    return out


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tokenize: bool,
    add_generation_prompt: bool,
    tools: list[dict[str, Any]] | None,
) -> Any:
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
        # Disable thinking mode so the template does not conditionally inject
        # ``<think>…</think>`` into the last assistant turn (which changes
        # depending on where the message list is truncated and breaks
        # prefix-alignment across incremental renderings).
        "enable_thinking": False,
    }
    if tools is not None:
        kwargs["tools"] = tools
    try:
        result = tokenizer.apply_chat_template(
            _remap_observation_to_tool(messages), **kwargs,
        )
    except TypeError as exc:
        if tools is None:
            raise
        raise RuntimeError(
            "tokenizer.apply_chat_template does not accept tools=; "
            "this template cannot satisfy B6 assertion #4"
        ) from exc
    # Some transformers versions / custom tokenizers (trust_remote_code)
    # return a BatchEncoding (UserDict subclass) or similar mapping instead
    # of a plain ``List[int]`` when ``tokenize=True``.  Unwrap robustly.
    if tokenize and not isinstance(result, (str, list)):
        if hasattr(result, "input_ids"):
            result = result.input_ids
        elif hasattr(result, "__getitem__"):
            try:
                result = result["input_ids"]
            except (KeyError, TypeError, IndexError):
                pass
    if tokenize and isinstance(result, list) and result and isinstance(result[0], list):
        result = result[0]
    return result


def _tokenize_with_role_mask(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]] | None,
) -> tuple[list[int], list[int], str]:
    """Return (input_ids, labels, rendered_string).

    Per-turn masking strategy (matches LlamaFactory ShareGPT formatter):
      * Render the full conversation once to produce ``rendered`` so we
        can inspect that <analysis> blocks survive in history.
      * For each *assistant* turn, render the conversation truncated to
        the turn before, then render again including the assistant
        turn; the diff is the set of assistant-bearing token positions
        whose labels are set to the input_id.  Every other position is
        labeled -100.
    """

    full_ids: list[int] = _apply_chat_template(
        tokenizer,
        messages,
        tokenize=True,
        add_generation_prompt=False,
        tools=tools,
    )
    full_rendered: str = _apply_chat_template(
        tokenizer,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=tools,
    )
    labels = [-100] * len(full_ids)

    for idx, turn in enumerate(messages):
        if turn.get("role") != "assistant":
            continue
        prefix_ids = _apply_chat_template(
            tokenizer,
            messages[:idx],
            tokenize=True,
            add_generation_prompt=True,
            tools=tools,
        )
        prefix_plus_ids = _apply_chat_template(
            tokenizer,
            messages[: idx + 1],
            tokenize=True,
            add_generation_prompt=False,
            tools=tools,
        )
        start = len(prefix_ids)
        end = len(prefix_plus_ids)
        # Sanity: prefix_plus_ids should be a prefix-extension of prefix_ids;
        # if the tokenizer's chat_template merges tokens across boundaries
        # we fall back to a longest-common-prefix calculation.
        common_len = 0
        for a, b in zip(prefix_ids, prefix_plus_ids, strict=False):
            if a == b:
                common_len += 1
            else:
                break
        start = min(start, common_len)
        end = min(end, len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
    return full_ids, labels, full_rendered


def smoke_test(*, dataset_path: Path, tokenizer_name: str) -> int:
    """Returns 0 on full pass, non-zero on first failure."""

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print(
            "FAIL: transformers not installed; install with `pip install transformers`",
            file=sys.stderr,
        )
        return 4

    row = _read_first_row(dataset_path)
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        print(f"FAIL: row has no messages: {row}", file=sys.stderr)
        return 2
    tools_field = row.get("tools")
    tools_payload: list[dict[str, Any]] | None = None
    if tools_field:
        try:
            parsed_tools = json.loads(tools_field) if isinstance(tools_field, str) else tools_field
        except json.JSONDecodeError as exc:
            print(f"FAIL: tools field is not valid JSON: {exc}", file=sys.stderr)
            return 5
        if not isinstance(parsed_tools, list):
            print("FAIL: tools field must decode to a list", file=sys.stderr)
            return 5
        tools_payload = parsed_tools

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    try:
        full_ids, labels, rendered = _tokenize_with_role_mask(
            tokenizer,
            messages,
            tools=tools_payload,
        )
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 5

    # Assertion 1: at least one assistant token has label != -100.
    assistant_label_ct = sum(1 for lab in labels if lab != -100)
    if assistant_label_ct == 0:
        print("FAIL: no assistant tokens contribute to loss (assertion #1)", file=sys.stderr)
        return 11

    # Assertion 2+3: every user / observation segment is masked.
    # Re-derive per-turn ranges to inspect.
    failures: list[str] = []
    for idx, turn in enumerate(messages):
        if turn.get("role") not in {"user", "observation"}:
            continue
        if idx == 0:
            # The very first message has no prefix; its start position is 0.
            prefix_ids = []
        else:
            prefix_ids = _apply_chat_template(
                tokenizer,
                messages[:idx],
                tokenize=True,
                add_generation_prompt=False,
                tools=tools_payload,
            )
        prefix_plus_ids = _apply_chat_template(
            tokenizer,
            messages[: idx + 1],
            tokenize=True,
            add_generation_prompt=False,
            tools=tools_payload,
        )
        start = len(prefix_ids)
        end = len(prefix_plus_ids)
        for pos in range(start, min(end, len(labels))):
            if labels[pos] != -100:
                failures.append(
                    f"  - turn {idx} role={turn.get('role')!r} pos={pos} label != -100"
                )
                break
    if failures:
        print("FAIL: non-assistant turn contributes to loss (assertion #2 / #3):", file=sys.stderr)
        for f in failures:
            print(f, file=sys.stderr)
        return 12

    # Assertion 4: ``tools`` schema is present in the prompt, masked.
    # We do not have a canonical "tools tokens" range; instead select a
    # stable schema string that appears in the rendered prompt but not in any
    # assistant content, then verify it never appears in label-bearing text.
    if tools_payload:
        assistant_text = "\n".join(
            str(msg.get("content", "")) for msg in messages if msg.get("role") == "assistant"
        )
        candidates: list[str] = []
        for tool in tools_payload:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function")
            if not isinstance(fn, dict):
                continue
            for value in (fn.get("name"), fn.get("description")):
                if isinstance(value, str) and value:
                    candidates.append(value)
            params = fn.get("parameters")
            if isinstance(params, dict):
                props = params.get("properties")
                if isinstance(props, dict):
                    candidates.extend(str(name) for name in props)
        probe = next(
            (
                candidate
                for candidate in candidates
                if candidate in rendered and candidate not in assistant_text
            ),
            None,
        )
        if probe is None:
            print(
                "FAIL: no tools schema string was rendered exclusively outside assistant "
                "content (assertion #4)",
                file=sys.stderr,
            )
            return 13
        labeled_text = tokenizer.decode(
            [tok_id for tok_id, label in zip(full_ids, labels, strict=False) if label != -100],
            skip_special_tokens=False,
        )
        if probe in labeled_text:
            print(
                "FAIL: tools schema appears unmasked (assertion #4)",
                file=sys.stderr,
            )
            return 13

    # Assertion 5: <analysis> blocks survive in rendered history.
    historic_analysis_in_messages = [
        msg
        for msg in messages[:-1]
        if msg.get("role") == "assistant" and "<analysis>" in str(msg.get("content", ""))
    ]
    if historic_analysis_in_messages and "<analysis>" not in rendered:
        print(
            "FAIL: <analysis> block stripped from rendered history (assertion #5). "
            "If you intended this, switch to a custom chat_template per plan §7.4.",
            file=sys.stderr,
        )
        return 14

    print(
        json.dumps(
            {
                "status": "ok",
                "dataset": str(dataset_path),
                "tokenizer": tokenizer_name,
                "n_tokens": len(full_ids),
                "n_assistant_label_tokens": assistant_label_ct,
                "n_messages": len(messages),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 tokenization smoke test (B6).")
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="LlamaFactory dataset_dir (the folder containing agent_sft_*.jsonl).",
    )
    parser.add_argument(
        "--dataset",
        default="agent_sft_main",
        help="Logical dataset name (must match a key in dataset_info.json).",
    )
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-8B",
        help="Tokenizer name or local path (default: Qwen/Qwen3-8B).",
    )
    args = parser.parse_args()

    info_path = Path(args.dataset_dir) / "dataset_info.json"
    if not info_path.exists():
        print(f"FAIL: dataset_info.json missing under {args.dataset_dir}", file=sys.stderr)
        return 3
    info = json.loads(info_path.read_text(encoding="utf-8"))
    spec = info.get(args.dataset)
    if not isinstance(spec, dict) or "file_name" not in spec:
        print(f"FAIL: dataset {args.dataset!r} not in dataset_info.json", file=sys.stderr)
        return 3
    dataset_path = Path(args.dataset_dir) / spec["file_name"]
    return smoke_test(dataset_path=dataset_path, tokenizer_name=args.tokenizer)


if __name__ == "__main__":
    raise SystemExit(_cli())
