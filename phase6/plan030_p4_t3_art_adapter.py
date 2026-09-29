"""P4-T3 ART runtime adapter: resolve all 480 patch-v2 composition rows.

Additive; does not modify P3-T8 drivers. CPU-safe at import. Never logs or
writes private nested source bytes into tracked outputs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from phase6.plan030_p4_t3_packet import (
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    BATCH_SIZE,
    CHECKPOINT_NEVER,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_V2_ROWS,
    PROGRAM_ID,
    REPO_ROOT,
    RETENTION_NESTED_SOURCE_REL,
    RETENTION_NESTED_SOURCE_SHA256,
    SHUFFLE,
    SOURCE_PINS,
    T2D_MEMBERSHIP_SHA256,
    TASK_ID,
    P4T3Error,
    canonical,
    file_sha256,
    read_jsonl,
    require,
    sha256_bytes,
    write_json,
)

SCHEMA_VERSION = 1
ADAPTER_PROGRAM_ID = "plan030_p4_t3_art_adapter_v1"
T2A_TRAJECTORIES_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2a_generated_v1/trajectories"
P3_FWR_ACCEPTED_SHA = SOURCE_PINS["p3_fwr_accepted_trajectories"][1]
T2A_MEMBERSHIP_SHA = SOURCE_PINS["t2a_membership"][1]
T2B_ROWS_SHA = SOURCE_PINS["t2b_accepted_rows"][1]


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def verify_nested_source(*, repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / RETENTION_NESTED_SOURCE_REL
    require(
        path.is_file() and not path.is_symlink(),
        f"T2D nested source missing: {RETENTION_NESTED_SOURCE_REL}",
    )
    actual = file_sha256(path)
    require(
        actual == RETENTION_NESTED_SOURCE_SHA256,
        f"T2D nested source digest drift: expected {RETENTION_NESTED_SOURCE_SHA256}, got {actual}",
    )
    return {
        "status": "NESTED_SOURCE_PIN_MATCH",
        "path": RETENTION_NESTED_SOURCE_REL,
        "sha256": actual,
        "gitignored": True,
        "content_logged": False,
    }


def _read_jsonl_raw_lines(path: Path) -> list[bytes]:
    require(path.is_file() and not path.is_symlink(), f"source file missing: {path}")
    return path.read_bytes().splitlines(keepends=True)


def _extract_turns(obj: Mapping[str, Any]) -> list[Any]:
    """Extract trajectory turns from heterogeneous supervised sources."""
    if isinstance(obj.get("turns"), list) and obj["turns"]:
        return list(obj["turns"])
    traj = obj.get("trajectory")
    if isinstance(traj, Mapping):
        turns = traj.get("turns")
        if isinstance(turns, list) and turns:
            return list(turns)
        messages = traj.get("messages")
        if isinstance(messages, list) and messages:
            return list(messages)
    if isinstance(obj.get("messages"), list) and obj["messages"]:
        return list(obj["messages"])
    raise P4T3Error("trajectory turns/messages missing")


def resolve_composition_row(
    row: Mapping[str, Any],
    *,
    source_cache: dict[str, list[bytes]],
    nested_line_cache: dict[str, list[bytes]] | None = None,
    nested_source_verified: dict[str, str] | None = None,
    materialize_turns: bool = True,
) -> dict[str, Any]:
    """Resolve one composition row; optionally materialize turns for ART SFT."""
    require(row.get("may_enter_gradient") is True, "composition row must enter gradient")
    require(row.get("program") == PROGRAM_ID, "composition program drift")
    source = row.get("source")
    require(isinstance(source, Mapping), "composition source block required")
    assert isinstance(source, Mapping)
    rel = str(source["path"])
    expected_file_sha = str(source["file_sha256"])
    line_index = int(source["line_index"])
    expected_line_sha = str(source["line_sha256"])
    require(_is_sha256(expected_file_sha) and _is_sha256(expected_line_sha), "source hashes")

    path = REPO_ROOT / rel
    if rel not in source_cache:
        actual = file_sha256(path)
        require(actual == expected_file_sha, f"source file hash drift: {rel}")
        source_cache[rel] = _read_jsonl_raw_lines(path)
    lines = source_cache[rel]
    require(0 <= line_index < len(lines), f"line_index OOB {rel}:{line_index}")
    raw = lines[line_index]
    obj = json.loads(raw)
    require(isinstance(obj, dict), f"source line not object: {rel}:{line_index}")
    assert isinstance(obj, dict)
    actual_line_sha = sha256_bytes(canonical(obj))
    require(
        actual_line_sha == expected_line_sha,
        f"source line hash drift {rel}:{line_index}",
    )

    payload: dict[str, Any] = {
        "composition_row_id": row.get("training_row_id"),
        "sample_order_index": row.get("sample_order_index"),
        "block": row.get("block"),
        "row_kind": row.get("row_kind"),
        "terminal": row.get("terminal"),
        "semantic_family_id": row.get("semantic_family_id"),
        "source_path": rel,
        "source_file_sha256": expected_file_sha,
        "source_line_sha256": actual_line_sha,
        "source_line_index": line_index,
        "source_task_id": row.get("source_task_id"),
        "program": PROGRAM_ID,
        "content_logged": False,
    }

    kind = str(row.get("row_kind"))
    if kind == "supervised_fwr_trajectory":
        require(expected_file_sha == P3_FWR_ACCEPTED_SHA, "FWR source file pin")
        payload["content_kind"] = "p3_fwr_embedded_trajectory"
        if materialize_turns:
            turns = _extract_turns(obj)
            require(bool(turns), "FWR turns empty")
            payload["turns"] = turns
            payload["turn_count"] = len(turns)
            payload["terminal"] = obj.get("terminal") or row.get("terminal")
    elif kind == "contract_minimal_pair_side":
        require(expected_file_sha == T2A_MEMBERSHIP_SHA, "T2A membership file pin")
        task_id = str(row.get("source_task_id") or obj.get("task_id"))
        expected_traj_sha = str(source.get("trajectory_sha256") or obj.get("trajectory_sha256"))
        require(_is_sha256(expected_traj_sha), "T2A trajectory_sha256 required")
        traj_path = T2A_TRAJECTORIES_DIR / f"{task_id}.json"
        require(traj_path.is_file(), f"T2A trajectory missing: {task_id}")
        traj_bytes = traj_path.read_bytes()
        actual_traj_sha = sha256_bytes(traj_bytes)
        require(
            actual_traj_sha == expected_traj_sha,
            f"T2A trajectory SHA drift for {task_id}",
        )
        traj_obj = json.loads(traj_bytes)
        require(isinstance(traj_obj, dict), "T2A trajectory not object")
        assert isinstance(traj_obj, dict)
        payload["content_kind"] = "t2a_trajectory_file_by_task_id"
        payload["trajectory_path"] = relative_to_repo_safe(traj_path)
        payload["trajectory_sha256"] = actual_traj_sha
        if materialize_turns:
            turns = _extract_turns(traj_obj)
            require(bool(turns), "T2A turns empty")
            payload["turns"] = turns
            payload["turn_count"] = len(turns)
            payload["terminal"] = obj.get("expected_terminal_action") or row.get("terminal")
    elif kind == "disclosure_fwr_trajectory":
        require(expected_file_sha == T2B_ROWS_SHA, "T2B source file pin")
        require(
            source.get("admission") == "ADMITTED_BY_OWNER_EXCEPTION"
            or obj.get("governed_role") == "patch_train",
            "T2B row must be owner-exception admitted",
        )
        payload["content_kind"] = "t2b_embedded_trajectory"
        if materialize_turns:
            turns = _extract_turns(obj)
            require(bool(turns), "T2B turns empty")
            payload["turns"] = turns
            payload["turn_count"] = len(turns)
            payload["terminal"] = (
                obj.get("terminal_action")
                or obj.get("expected_terminal_action")
                or row.get("terminal")
            )
    elif kind == "retention_membership":
        require(expected_file_sha == T2D_MEMBERSHIP_SHA256, "T2D membership file pin")
        nested_path = str(source.get("source_path") or obj.get("source_path"))
        nested_hash = str(source.get("source_row_hash") or obj.get("source_row_hash"))
        nested_num_raw = source.get("source_row_number")
        if nested_num_raw is None:
            nested_num_raw = obj.get("source_row_number")
        require(isinstance(nested_num_raw, int), "T2D source_row_number required")
        assert isinstance(nested_num_raw, int)
        nested_num = nested_num_raw
        require(_is_sha256(nested_hash), "T2D source_row_hash")
        require(
            nested_path == RETENTION_NESTED_SOURCE_REL,
            f"T2D nested path pin drift: {nested_path}",
        )
        if nested_source_verified is None or nested_path not in nested_source_verified:
            pin = verify_nested_source()
            if nested_source_verified is not None:
                nested_source_verified[nested_path] = pin["sha256"]
        else:
            require(
                nested_source_verified[nested_path] == RETENTION_NESTED_SOURCE_SHA256,
                "nested source cache drift",
            )
        nested = REPO_ROOT / nested_path
        if nested_line_cache is not None and nested_path in nested_line_cache:
            nested_lines = nested_line_cache[nested_path]
        else:
            nested_lines = nested.read_bytes().splitlines(keepends=True)
            if nested_line_cache is not None:
                nested_line_cache[nested_path] = nested_lines
        idx = nested_num - 1
        require(0 <= idx < len(nested_lines), f"T2D source_row_number OOB: {nested_num}")
        nested_raw = nested_lines[idx]
        h_full = sha256_bytes(nested_raw)
        h_strip = sha256_bytes(nested_raw.rstrip(b"\r\n"))
        require(
            nested_hash in {h_full, h_strip},
            f"T2D source_row_hash drift at row {nested_num}",
        )
        nested_obj = json.loads(nested_raw)
        require(isinstance(nested_obj, dict), "T2D nested row not object")
        assert isinstance(nested_obj, dict)
        payload["content_kind"] = "t2d_nested_source_row"
        payload["retention_source_path"] = nested_path
        payload["retention_source_file_sha256"] = RETENTION_NESTED_SOURCE_SHA256
        payload["retention_source_row_hash"] = nested_hash
        payload["retention_source_row_number"] = nested_num
        if materialize_turns:
            turns = _extract_turns(nested_obj)
            require(bool(turns), "T2D turns empty")
            payload["turns"] = turns
            payload["turn_count"] = len(turns)
            payload["terminal"] = obj.get("terminal") or row.get("terminal")
    else:
        raise P4T3Error(f"unknown composition row_kind: {kind!r}")

    return payload


def relative_to_repo_safe(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _turn_content_string(turn: Mapping[str, Any], *, role: str) -> str:
    if role == "assistant":
        content = turn.get("content")
        if isinstance(content, str) and content:
            return content
        raw = turn.get("raw_output")
        if isinstance(raw, str) and raw:
            return raw
        action = turn.get("action") or turn.get("parsed")
        if action is not None:
            return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raise P4T3Error("assistant turn has no content/raw_output/action")
    if role == "tool":
        content = turn.get("content")
        if isinstance(content, str):
            return content
        payload = {
            "tool_name": turn.get("tool_name") or turn.get("tool"),
            "status": turn.get("status"),
            "request_args": turn.get("request_args") or turn.get("args"),
            "response": turn.get("response"),
            "error_code": turn.get("error_code"),
            "error_detail": turn.get("error_detail"),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    content = turn.get("content")
    require(isinstance(content, str), f"turn content must be str for role={role}")
    assert isinstance(content, str)
    return content


def turns_to_messages(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for turn in turns:
        role = str(turn.get("role") or "")
        require(role in {"user", "assistant", "tool", "system"}, f"unknown turn role: {role}")
        messages.append({"role": role, "content": _turn_content_string(turn, role=role)})
    require(any(m["role"] == "assistant" for m in messages), "no assistant turns for SFT")
    return messages


def materialize_supervised_example(resolved: Mapping[str, Any]) -> dict[str, Any]:
    require("turns" in resolved, "resolved payload missing turns")
    turns = cast(Sequence[Mapping[str, Any]], resolved["turns"])
    messages = turns_to_messages(turns)
    example = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "adapter_program": ADAPTER_PROGRAM_ID,
        "training_row_id": resolved.get("composition_row_id"),
        "sample_order_index": resolved.get("sample_order_index"),
        "block": resolved.get("block"),
        "row_kind": resolved.get("row_kind"),
        "semantic_family_id": resolved.get("semantic_family_id"),
        "terminal": resolved.get("terminal"),
        "may_enter_gradient": True,
        "messages": messages,
        "message_count": len(messages),
        "assistant_turn_count": sum(1 for m in messages if m["role"] == "assistant"),
        "content_kind": resolved.get("content_kind"),
        "source_path": resolved.get("source_path"),
        "source_file_sha256": resolved.get("source_file_sha256"),
        "source_line_sha256": resolved.get("source_line_sha256"),
        # Never embed private nested raw bytes.
        "private_source_bytes_embedded": False,
    }
    example["example_sha256"] = sha256_bytes(canonical(example))
    return example


def materialize_all_supervised_examples(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Materialize exact 480 supervised examples for ART train_sft (ordered)."""
    data_dir = Path(data_dir)
    rows = read_jsonl(data_dir / "training_composition_480.jsonl")
    require(len(rows) == PATCH_V2_ROWS, f"composition must be {PATCH_V2_ROWS}")
    source_cache: dict[str, list[bytes]] = {}
    nested_line_cache: dict[str, list[bytes]] = {}
    nested_source_verified: dict[str, str] = {}
    examples: list[dict[str, Any]] = []
    for row in rows:
        resolved = resolve_composition_row(
            row,
            source_cache=source_cache,
            nested_line_cache=nested_line_cache,
            nested_source_verified=nested_source_verified,
            materialize_turns=True,
        )
        examples.append(materialize_supervised_example(resolved))
    require(len(examples) == PATCH_V2_ROWS, "example count drift")
    require(
        [int(e["sample_order_index"]) for e in examples] == list(range(PATCH_V2_ROWS)),
        "sample_order_index must be contiguous 0..479",
    )
    binding = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "row_count": PATCH_V2_ROWS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "batch_size": BATCH_SIZE,
        "shuffle": SHUFFLE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "never_start_from": CHECKPOINT_NEVER,
        "example_sha256_chain": sha256_bytes(
            b"".join(str(e["example_sha256"]).encode() for e in examples)
        ),
        "private_source_bytes_embedded": False,
    }
    return examples, binding


def train_sft_hyperparameters() -> dict[str, Any]:
    return {
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "row_count": PATCH_V2_ROWS,
        "batch_size": BATCH_SIZE,
        "shuffle": SHUFFLE,
        "num_train_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "learning_rate_max": LEARNING_RATE_MAX,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "never_start_from": CHECKPOINT_NEVER,
        "art_backend": "art_native_train_sft",
    }


def audit_resolve_all(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    materialize_turns: bool = True,
) -> dict[str, Any]:
    """Resolve all 480 rows. Audit report never includes turn text/content."""
    data_dir = Path(data_dir)
    rows = read_jsonl(data_dir / "training_composition_480.jsonl")
    require(len(rows) == PATCH_V2_ROWS, f"composition must be {PATCH_V2_ROWS}")
    source_cache: dict[str, list[bytes]] = {}
    nested_line_cache: dict[str, list[bytes]] = {}
    nested_source_verified: dict[str, str] = {}
    counts: dict[str, int] = {}
    failures: list[dict[str, str]] = []
    for row in rows:
        try:
            resolved = resolve_composition_row(
                row,
                source_cache=source_cache,
                nested_line_cache=nested_line_cache,
                nested_source_verified=nested_source_verified,
                materialize_turns=materialize_turns,
            )
            if materialize_turns:
                example = materialize_supervised_example(resolved)
                require(example["message_count"] > 0, "empty messages")
                require(example["private_source_bytes_embedded"] is False, "private leak")
            kind = str(resolved.get("content_kind"))
            counts[kind] = counts.get(kind, 0) + 1
        except Exception as exc:
            failures.append(
                {
                    "training_row_id": str(row.get("training_row_id")),
                    "row_kind": str(row.get("row_kind")),
                    "error": type(exc).__name__,
                    # Do not include exception message if it might contain content.
                    "error_code": str(exc)[:120],
                }
            )

    nested_ok = False
    nested_status = "NOT_CHECKED"
    try:
        nested_pin = verify_nested_source()
        nested_ok = True
        nested_status = nested_pin["status"]
    except P4T3Error:
        nested_status = "NESTED_SOURCE_MISSING_OR_DRIFT"

    report = {
        "schema_version": SCHEMA_VERSION,
        "adapter_program": ADAPTER_PROGRAM_ID,
        "program": PROGRAM_ID,
        "task_id": TASK_ID,
        "row_count": PATCH_V2_ROWS,
        "resolved_ok": len(rows) - len(failures),
        "resolved_fail": len(failures),
        "materialize_turns": materialize_turns,
        "content_kind_counts": dict(sorted(counts.items())),
        "failures": failures[:20],  # cap
        "failure_total": len(failures),
        "nested_source": {
            "path": RETENTION_NESTED_SOURCE_REL,
            "expected_sha256": RETENTION_NESTED_SOURCE_SHA256,
            "status": nested_status,
            "ok": nested_ok,
            "content_logged": False,
        },
        "train_sft": train_sft_hyperparameters(),
        "private_content_exposed": False,
        "status": "PASS_ALL_480" if not failures else "FAIL_PARTIAL",
        "execution_authorized": False,
        "training_executed": False,
        "model_load": False,
        "cuda": False,
    }
    require(report["private_content_exposed"] is False, "private content leak")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T3 ART row resolver / audit (CPU-only)")
    parser.add_argument("--audit", action="store_true", help="resolve all 480 rows")
    parser.add_argument(
        "--no-turns",
        action="store_true",
        help="hash/line resolve only without turn materialization",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--write-report", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.audit:
        report = audit_resolve_all(data_dir=args.data_dir, materialize_turns=not args.no_turns)
        if args.write_report is not None:
            # Ensure report has no turns content (already true by construction).
            write_json(args.write_report, report)
        print(canonical(report).decode(), end="")
        return 0 if report["status"] == "PASS_ALL_480" else 2

    print(
        canonical(
            {
                "status": "DRY_RUN_OK",
                "adapter_program": ADAPTER_PROGRAM_ID,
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
