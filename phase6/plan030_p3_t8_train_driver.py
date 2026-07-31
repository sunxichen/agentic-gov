"""P3-T8 SFT train driver: C15 → C15-FWRP on the frozen 288-row composition.

CPU-safe at import. Live training uses ART native ``TrainableModel.train_sft``
only after owner gates + dual-runtime/host-asset identity checks.
``--cpu-dry-run`` exercises wiring on synthetic fixtures without model load.
No LLaMAFactory. No direct HF Trainer live path.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    C15_CHECKPOINT_CONTENT_SHA256,
    C15_MERGED_AGENT_PATH,
    RETENTION_NESTED_SOURCE_REL,
    RETENTION_NESTED_SOURCE_SHA256,
    T3_ACCEPTED_TRAJECTORIES_SHA256,
    T4_MEMBERSHIP_SHA256,
    verify_retention_nested_source,
)
from phase6.plan030_p3_t8_art_adapter import (
    ART_BACKEND,
    build_lora_config_mapping,
    run_art_native_train_sft,
    supervised_examples_to_trajectory_payloads,
)
from phase6.plan030_p3_t8_common import (
    ART_TRAIN_SFT_BATCH_SIZE,
    ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
    ART_TRAIN_SFT_OPTIMIZER_STEPS,
    CHECKPOINT_PATCHED,
    CHECKPOINT_START,
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_HASHES,
    DEFAULT_PACKET_DIR,
    LEARNING_RATE,
    LEARNING_RATE_MAX,
    NUM_EPOCHS,
    PATCH_ROW_COUNT,
    PROGRAM_ID,
    REPO_ROOT,
    T8_PROGRAM_ID,
    T8_TASK_ID,
    TOTAL_WALL_CLOCK_HOURS_MAX,
    TRAIN_WALL_CLOCK_HOURS_MAX,
    TRAINING_SAMPLE_ORDER_ALGORITHM,
    TRAINING_SAMPLE_ORDER_SEED,
    P3T8Error,
    WallClockGuard,
    canonical,
    cpu_preflight,
    file_sha256,
    is_sha256,
    load_expected_packet_digests,
    read_json,
    read_jsonl,
    require,
    require_owner_gates,
    resolve_lora_rank_alpha,
    sha256_bytes,
    tree_sha256,
    verify_packet_data_digests,
    write_json,
    write_jsonl,
)
from phase6.plan030_p3_t8_runtime_identity import (
    gate_runtime_before_phase,
    require_art_native_training_block,
    require_positive_batch_size,
)


def _repo_path(rel: str) -> Path:
    path = REPO_ROOT / rel
    return path


def _read_jsonl_raw_lines(path: Path) -> list[bytes]:
    require(path.is_file() and not path.is_symlink(), f"source file missing: {path}")
    return path.read_bytes().splitlines(keepends=True)


def verify_source_file_hash(path: Path, expected_sha: str, label: str) -> str:
    actual = file_sha256(path)
    require(actual == expected_sha, f"{label} hash drift: expected {expected_sha}, got {actual}")
    return actual


def resolve_composition_row(
    row: Mapping[str, Any],
    *,
    source_cache: dict[str, list[bytes]],
    nested_line_cache: dict[str, list[bytes]] | None = None,
    nested_source_verified: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Re-resolve one composition row's hash-referenced source; verify before use."""
    require(row.get("may_enter_gradient") is True, "composition row must enter gradient")
    require(row.get("program") == PROGRAM_ID, "composition program drift")
    source = row.get("source")
    require(isinstance(source, Mapping), "composition source block required")
    assert isinstance(source, Mapping)
    rel = str(source["path"])
    expected_file_sha = str(source["file_sha256"])
    line_index = int(source["line_index"])
    expected_line_sha = str(source["line_sha256"])
    require(is_sha256(expected_file_sha) and is_sha256(expected_line_sha), "source hashes")

    path = _repo_path(rel)
    if rel not in source_cache:
        verify_source_file_hash(path, expected_file_sha, rel)
        source_cache[rel] = _read_jsonl_raw_lines(path)
    lines = source_cache[rel]
    require(0 <= line_index < len(lines), f"line_index out of range for {rel}: {line_index}")
    raw = lines[line_index]
    # line_sha256 is sha of canonical JSON object (T6 freeze convention).
    obj = json.loads(raw)
    require(isinstance(obj, dict), f"source line not object: {rel}:{line_index}")
    assert isinstance(obj, dict)
    actual_line_sha = sha256_bytes(canonical(obj))
    require(
        actual_line_sha == expected_line_sha,
        f"source line hash drift {rel}:{line_index}: expected {expected_line_sha}, got {actual_line_sha}",
    )

    payload: dict[str, Any] = {
        "composition_row": dict(row),
        "source_object": obj,
        "source_file_sha256": expected_file_sha,
        "source_line_sha256": actual_line_sha,
        "source_path": rel,
        "source_line_index": line_index,
    }

    if row.get("row_kind") == "supervised_fwr_trajectory":
        require(expected_file_sha == T3_ACCEPTED_TRAJECTORIES_SHA256, "FWR source file pin")
        traj = obj.get("trajectory")
        require(isinstance(traj, Mapping), "FWR trajectory missing")
        assert isinstance(traj, Mapping)
        turns_raw = traj.get("turns")
        require(isinstance(turns_raw, list), "FWR turns missing")
        assert isinstance(turns_raw, list)
        require(bool(turns_raw), "FWR turns empty")
        payload["turns"] = turns_raw
        payload["terminal"] = obj.get("terminal") or row.get("terminal")
        payload["content_kind"] = "fwr_trajectory_turns"
    elif row.get("row_kind") == "retention_membership":
        require(expected_file_sha == T4_MEMBERSHIP_SHA256, "retention membership file pin")
        nested_path = str(source.get("source_path") or obj.get("source_path"))
        nested_hash = str(source.get("source_row_hash") or obj.get("source_row_hash"))
        nested_num_raw = source.get("source_row_number")
        if nested_num_raw is None:
            nested_num_raw = obj.get("source_row_number")
        require(isinstance(nested_num_raw, int), "retention source_row_number required")
        assert isinstance(nested_num_raw, int)
        nested_num = nested_num_raw
        require(is_sha256(nested_hash), "retention source_row_hash")
        require(
            nested_path == RETENTION_NESTED_SOURCE_REL,
            (
                "retention nested source path pin: "
                f"expected {RETENTION_NESTED_SOURCE_REL}, got {nested_path}"
            ),
        )
        nested = _repo_path(nested_path)
        # Whole-file digest pin before any per-row materialization (gitignored asset).
        if nested_source_verified is None or nested_path not in nested_source_verified:
            pin = verify_retention_nested_source(repo_root=REPO_ROOT)
            if nested_source_verified is not None:
                nested_source_verified[nested_path] = pin["sha256"]
        else:
            require(
                nested_source_verified[nested_path] == RETENTION_NESTED_SOURCE_SHA256,
                "retention nested source digest pin cache drift",
            )
        if nested_line_cache is not None and nested_path in nested_line_cache:
            nested_lines = nested_line_cache[nested_path]
        else:
            nested_lines = nested.read_bytes().splitlines(keepends=True)
            if nested_line_cache is not None:
                nested_line_cache[nested_path] = nested_lines
        # source_row_number is 1-indexed in T4 membership.
        idx = nested_num - 1
        require(0 <= idx < len(nested_lines), f"retention source_row_number OOB: {nested_num}")
        nested_raw = nested_lines[idx]
        # Accept either raw-line or rstrip hashing (membership pin uses content hash).
        h_full = sha256_bytes(nested_raw)
        h_strip = sha256_bytes(nested_raw.rstrip(b"\r\n"))
        require(
            nested_hash in {h_full, h_strip},
            f"retention source_row_hash drift at {nested_path}:{nested_num}",
        )
        nested_obj = json.loads(nested_raw)
        require(isinstance(nested_obj, dict), "retention source row not object")
        assert isinstance(nested_obj, dict)
        turns: list[Any] | None = None
        traj_nested = nested_obj.get("trajectory")
        if isinstance(traj_nested, Mapping):
            turns_candidate = traj_nested.get("turns")
            if isinstance(turns_candidate, list):
                turns = turns_candidate
        elif isinstance(nested_obj.get("messages"), list):
            turns = nested_obj["messages"]
        require(isinstance(turns, list), "retention turns/messages missing")
        assert isinstance(turns, list)
        require(bool(turns), "retention turns/messages empty")
        payload["turns"] = turns
        payload["terminal"] = obj.get("terminal") or row.get("terminal")
        payload["content_kind"] = "retention_source_row"
        payload["retention_source_path"] = nested_path
        payload["retention_source_file_sha256"] = RETENTION_NESTED_SOURCE_SHA256
        payload["retention_source_row_hash"] = nested_hash
        payload["retention_source_row_number"] = nested_num
    else:
        raise P3T8Error(f"unknown composition row_kind: {row.get('row_kind')!r}")

    return payload


def _turn_content_string(turn: Mapping[str, Any], *, role: str) -> str:
    """Normalize heterogeneous turn payloads into a single training content string."""
    if role == "assistant":
        content = turn.get("content")
        if isinstance(content, str) and content:
            return content
        raw = turn.get("raw_output")
        if isinstance(raw, str) and raw:
            return raw
        # Last resort: serialize structured assistant action (still deterministic).
        action = turn.get("action") or turn.get("parsed")
        if action is not None:
            return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raise P3T8Error("assistant turn has no content/raw_output/action")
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
    # user / system
    content = turn.get("content")
    require(isinstance(content, str), f"turn content must be str for role={role}")
    assert isinstance(content, str)
    return content


def turns_to_messages(turns: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Materialize chat messages from trajectory turns (C15 content-string lineage)."""
    messages: list[dict[str, str]] = []
    for turn in turns:
        role = str(turn.get("role") or "")
        require(role in {"user", "assistant", "tool", "system"}, f"unknown turn role: {role}")
        content = _turn_content_string(turn, role=role)
        messages.append({"role": role, "content": content})
    require(any(m["role"] == "assistant" for m in messages), "no assistant turns for SFT")
    return messages


def materialize_supervised_example(
    resolved: Mapping[str, Any],
    *,
    tokenizer_identity: str,
    chat_template_identity: str,
) -> dict[str, Any]:
    row = resolved["composition_row"]
    messages = turns_to_messages(resolved["turns"])
    example = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "training_row_id": row["training_row_id"],
        "sample_order_index": row["sample_order_index"],
        "composition_index": row["composition_index"],
        "block": row["block"],
        "row_kind": row["row_kind"],
        "semantic_family_id": row.get("semantic_family_id"),
        "training_stratum_id": row.get("training_stratum_id"),
        "terminal": resolved.get("terminal") or row.get("terminal"),
        "may_enter_gradient": True,
        "messages": messages,
        "message_count": len(messages),
        "assistant_turn_count": sum(1 for m in messages if m["role"] == "assistant"),
        "source_path": resolved["source_path"],
        "source_file_sha256": resolved["source_file_sha256"],
        "source_line_sha256": resolved["source_line_sha256"],
        "training_row_binding_sha256": row["training_row_binding_sha256"],
        "tokenizer_identity": tokenizer_identity,
        "chat_template_identity": chat_template_identity,
        "content_kind": resolved["content_kind"],
    }
    example["example_sha256"] = sha256_bytes(canonical(example))
    return example


def load_and_materialize_composition(
    *,
    data_dir: Path,
    tokenizer_identity: str = "CPU_DRY_RUN_NO_TOKENIZER",
    chat_template_identity: str = "CPU_DRY_RUN_NO_CHAT_TEMPLATE",
    wall_clock: WallClockGuard | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load frozen 288 rows, re-resolve sources, materialize supervised examples."""
    data_dir = Path(data_dir)
    composition_path = data_dir / "training_composition_288.jsonl"
    meta_path = data_dir / "training_composition_meta.json"
    lora_path = data_dir / "lora_training_config.json"

    rows = read_jsonl(composition_path)
    meta = read_json(meta_path)
    lora = read_json(lora_path)

    require(len(rows) == PATCH_ROW_COUNT, f"composition not {PATCH_ROW_COUNT} rows")
    require(meta.get("row_count") == PATCH_ROW_COUNT, "meta row_count drift")
    require(meta.get("num_epochs") == NUM_EPOCHS, "meta epochs must be 1")
    require(float(meta.get("learning_rate", 99)) == LEARNING_RATE, "meta LR drift")
    require(float(meta.get("learning_rate", 99)) <= LEARNING_RATE_MAX, "meta LR exceeds cap")
    require(
        meta.get("sample_order_seed") == TRAINING_SAMPLE_ORDER_SEED,
        "sample order seed drift",
    )
    require(
        meta.get("algorithm") == TRAINING_SAMPLE_ORDER_ALGORITHM,
        "sample order algorithm drift",
    )
    require(
        [r["sample_order_index"] for r in rows] == list(range(PATCH_ROW_COUNT)),
        "sample_order_index must be contiguous 0..287",
    )
    require(
        all(r.get("may_enter_gradient") is True for r in rows), "non-gradient row in composition"
    )
    require(lora.get("output_checkpoint_label") == CHECKPOINT_PATCHED, "output label drift")
    require(lora.get("starting_checkpoint_label") == CHECKPOINT_START, "start label drift")
    require(int(lora["hyperparameters"]["num_train_epochs"]) == NUM_EPOCHS, "epochs")
    require(float(lora["hyperparameters"]["learning_rate"]) <= LEARNING_RATE_MAX, "LR cap")

    # Fail closed on the gitignored nested retention source *before* any row work.
    nested_pin = verify_retention_nested_source(repo_root=REPO_ROOT)

    source_cache: dict[str, list[bytes]] = {}
    nested_line_cache: dict[str, list[bytes]] = {}
    nested_source_verified: dict[str, str] = {
        nested_pin["path"]: nested_pin["sha256"],
    }
    examples: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        if wall_clock is not None and i % 32 == 0:
            wall_clock.check(at=f"materialize_row_{i}")
        require(int(row["sample_order_index"]) == i, f"order drift at {i}")
        resolved = resolve_composition_row(
            row,
            source_cache=source_cache,
            nested_line_cache=nested_line_cache,
            nested_source_verified=nested_source_verified,
        )
        examples.append(
            materialize_supervised_example(
                resolved,
                tokenizer_identity=tokenizer_identity,
                chat_template_identity=chat_template_identity,
            )
        )

    require(len(examples) == PATCH_ROW_COUNT, "materialized example count drift")
    gradient_ids = [e["training_row_id"] for e in examples]
    require(len(set(gradient_ids)) == PATCH_ROW_COUNT, "duplicate training_row_id")
    return examples, {
        "composition_sha256": file_sha256(composition_path),
        "composition_meta_sha256": file_sha256(meta_path),
        "lora_training_config_sha256": file_sha256(lora_path),
        "row_count": PATCH_ROW_COUNT,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
        "sample_order_algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "starting_checkpoint_label": CHECKPOINT_START,
        "c15_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "source_files_verified": sorted(source_cache),
        "retention_nested_source": nested_pin,
    }


def _dry_run_train(
    *,
    examples: Sequence[Mapping[str, Any]],
    lora_resolution: Mapping[str, Any],
    run_root: Path,
    wall_clock: WallClockGuard,
) -> dict[str, Any]:
    """Synthetic train path: no model load; prove ordering, hashing, ceiling."""
    wall_clock.check(at="dry_run_train_start")
    ckpt_dir = run_root / "checkpoints" / CHECKPOINT_PATCHED
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic synthetic artifact tree (not a real adapter).
    marker = {
        "schema_version": 1,
        "status": "CPU_DRY_RUN_SYNTHETIC_CHECKPOINT",
        "label": CHECKPOINT_PATCHED,
        "row_count": len(examples),
        "sample_order_indices": [e["sample_order_index"] for e in examples],
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "lora_rank": lora_resolution["lora_rank"],
        "lora_alpha": lora_resolution["lora_alpha"],
        "lora_resolution_source": lora_resolution["resolution_source"],
        "model_load": False,
        "cuda": False,
        "sft": False,
        "provider_calls": 0,
        "example_sha256_chain": sha256_bytes(
            b"".join(e["example_sha256"].encode() for e in examples)
        ),
    }
    write_json(ckpt_dir / "dry_run_marker.json", marker)
    write_jsonl(
        ckpt_dir / "gradient_membership.jsonl",
        [
            {
                "training_row_id": e["training_row_id"],
                "sample_order_index": e["sample_order_index"],
                "example_sha256": e["example_sha256"],
            }
            for e in examples
        ],
    )
    wall_clock.check(at="dry_run_train_end")
    tree = tree_sha256(ckpt_dir)
    return {
        "status": "CPU_DRY_RUN_TRAIN_OK",
        "backend": ART_BACKEND,
        "checkpoint_label": CHECKPOINT_PATCHED,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_tree_sha256": tree,
        "model_load": False,
        "cuda": False,
        "sft_executed": False,
        "scientific": False,
        "row_count": len(examples),
        "lora": dict(lora_resolution),
        "wall_clock": wall_clock.snapshot(),
    }


def _live_train_owner_gated(
    *,
    examples: Sequence[Mapping[str, Any]],
    lora_resolution: Mapping[str, Any],
    run_root: Path,
    receipt: Mapping[str, Any],
    wall_clock: WallClockGuard,
) -> dict[str, Any]:
    """Owner-gated live SFT via ART native train_sft (no HF Trainer / LLaMAFactory).

    Sequence: receipt training-block gate → dual-runtime/host-asset gate →
    prepare audit bundle → single train_sft call under wall-clock caps.
    """
    wall_clock.check(at="live_train_prepare")
    require(receipt.get("execution_authorized") is True, "receipt not execution_authorized")
    require(receipt.get("owner_compute_approved") is True, "owner_compute_approved required")

    training = require_art_native_training_block(receipt)
    batch_size = require_positive_batch_size(receipt)
    require(
        batch_size == ART_TRAIN_SFT_BATCH_SIZE,
        f"batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE}",
    )

    # Pre-import gate: assets + train interpreter + ART source identity.
    runtime_gate = gate_runtime_before_phase(receipt=receipt, phase="train")
    wall_clock.check(at="live_train_after_runtime_gate")

    prep_dir = run_root / "train_prepare"
    prep_dir.mkdir(parents=True, exist_ok=True)
    examples_path = prep_dir / "supervised_examples_288.jsonl"
    write_jsonl(examples_path, list(examples))
    traj_payloads = supervised_examples_to_trajectory_payloads(examples)
    write_jsonl(prep_dir / "art_trajectory_payloads.jsonl", traj_payloads)
    lora_map = build_lora_config_mapping(
        rank=int(lora_resolution["lora_rank"]),
        alpha=int(lora_resolution["lora_alpha"]),
        dropout=float(training.get("lora_dropout", 0.05)),
    )
    plan = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "backend": ART_BACKEND,
        "starting_checkpoint_label": CHECKPOINT_START,
        "output_checkpoint_label": CHECKPOINT_PATCHED,
        "c15_merged_agent_path": C15_MERGED_AGENT_PATH,
        "c15_adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "batch_size": batch_size,
        "gradient_accumulation_steps": ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS,
        "optimizer_steps": ART_TRAIN_SFT_OPTIMIZER_STEPS,
        "shuffle": False,
        "lr_schedule": "constant_no_warmup",
        "row_count": len(examples),
        "lora": lora_map,
        "lora_resolution": dict(lora_resolution),
        "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
        "sample_order_algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
        "examples_sha256": file_sha256(examples_path),
        "provider_budget": 0,
        "train_wall_clock_hours_max": TRAIN_WALL_CLOCK_HOURS_MAX,
        "assistant_only_masking": "delegated_to_art_response_only_labels",
        "forbidden_helpers": ["train_sft_from_file", "create_sft_dataset_iterator"],
        "runtime_gate_status": runtime_gate.get("status"),
    }
    write_json(prep_dir / "train_plan.json", plan)
    wall_clock.check(at="live_train_before_art_backend")

    result = run_art_native_train_sft(
        examples=examples,
        batch_size=batch_size,
        run_root=run_root,
        wall_clock=wall_clock,
        learning_rate=LEARNING_RATE,
        lora_rank=int(lora_resolution["lora_rank"]),
        lora_alpha=int(lora_resolution["lora_alpha"]),
        lora_dropout=float(training.get("lora_dropout", 0.05)),
        base_model=C15_MERGED_AGENT_PATH,
        expected_row_count=PATCH_ROW_COUNT,
    )
    result["runtime_gate"] = runtime_gate
    result["lora_resolution"] = dict(lora_resolution)
    result["plan"] = plan
    return result


# HF Trainer live path is intentionally unreachable. Wall-clock is enforced by
# WallClockGuard + asyncio.wait_for around the single ART train_sft call.


def run_train_driver(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    run_root: Path,
    cpu_dry_run: bool = False,
    receipt_path: Path | None = None,
    receipt_sha256: str | None = None,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    evidence_hashes: Path = DEFAULT_EVIDENCE_HASHES,
    total_guard: WallClockGuard | None = None,
    skip_git: bool = False,
    skip_gpu: bool = False,
    adapter_config_path: Path | None = None,
) -> dict[str, Any]:
    """Execute train driver (dry-run or owner-gated live)."""
    require_owner_gates(cpu_dry_run=cpu_dry_run)
    data_dir = Path(data_dir)
    run_root = Path(run_root)

    train_guard = WallClockGuard(
        label="train",
        hours_max=TRAIN_WALL_CLOCK_HOURS_MAX,
        parent=total_guard,
    )

    receipt: dict[str, Any] | None = None
    preflight_report: dict[str, Any] | None = None
    if cpu_dry_run:
        # Digest verify only (no full owner receipt).
        expected = load_expected_packet_digests(evidence_hashes)
        verified = verify_packet_data_digests(data_dir=data_dir, expected_digests=expected)
        tokenizer_id = "CPU_DRY_RUN_NO_TOKENIZER"
        chat_id = "CPU_DRY_RUN_NO_CHAT_TEMPLATE"
    else:
        require(receipt_path is not None and receipt_sha256 is not None, "receipt required")
        assert receipt_path is not None and receipt_sha256 is not None
        preflight_report = cpu_preflight(
            receipt_path=receipt_path,
            receipt_sha256=receipt_sha256,
            expected_run_root=run_root,
            data_dir=data_dir,
            packet_dir=packet_dir,
            evidence_hashes_path=evidence_hashes,
            require_clean_git=not skip_git,
            check_gpu=not skip_gpu,
        )
        receipt = json.loads(Path(receipt_path).read_bytes())
        require(isinstance(receipt, dict), "receipt must be object")
        c15 = receipt.get("c15_identity")
        require(isinstance(c15, Mapping), "c15_identity required")
        assert isinstance(c15, Mapping)
        tokenizer_id = str(c15.get("tokenizer_identity_sha256") or "")
        chat_id = str(c15.get("tokenizer_chat_template_sha256") or "")
        require(is_sha256(tokenizer_id), "tokenizer identity required on receipt")
        require(is_sha256(chat_id), "chat template identity required on receipt")
        verified = preflight_report["packet_data_digests_verified"]
        if not run_root.exists():
            run_root.mkdir(parents=True, mode=0o700)

    train_guard.check(at="after_preflight")
    lora_cfg = read_json(data_dir / "lora_training_config.json")
    lora_resolution = resolve_lora_rank_alpha(
        lora_config=lora_cfg,
        receipt=receipt,
        adapter_config_path=adapter_config_path,
    )

    examples, binding = load_and_materialize_composition(
        data_dir=data_dir,
        tokenizer_identity=tokenizer_id,
        chat_template_identity=chat_id,
        wall_clock=train_guard,
    )
    # Gradient path contains ONLY the 288 composition rows.
    require(len(examples) == PATCH_ROW_COUNT, "gradient path row count drift")

    examples_dir = run_root / "train"
    examples_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(examples_dir / "supervised_examples.jsonl", examples)
    write_json(examples_dir / "composition_binding.json", binding)
    write_json(examples_dir / "lora_resolution.json", lora_resolution)

    if cpu_dry_run:
        train_result = _dry_run_train(
            examples=examples,
            lora_resolution=lora_resolution,
            run_root=run_root,
            wall_clock=train_guard,
        )
    else:
        assert receipt is not None
        train_result = _live_train_owner_gated(
            examples=examples,
            lora_resolution=lora_resolution,
            run_root=run_root,
            receipt=receipt,
            wall_clock=train_guard,
        )

    report = {
        "schema_version": 1,
        "program": T8_PROGRAM_ID,
        "task_id": T8_TASK_ID,
        "status": train_result["status"],
        "cpu_dry_run": cpu_dry_run,
        "composition_binding": binding,
        "lora_resolution": lora_resolution,
        "train_result": train_result,
        "packet_data_digests_verified": verified if cpu_dry_run else preflight_report,
        "provider_calls": 0,
        "external_provider_call_budget": 0,
        "wall_clock": train_guard.snapshot(),
    }
    report["report_sha256"] = sha256_bytes(canonical(report))
    write_json(examples_dir / "train_driver_report.json", report)
    return report


def build_synthetic_tiny_composition(tmp: Path) -> Path:
    """Build a tiny synthetic composition tree for unit tests (not the frozen packet)."""
    data = tmp / "synthetic_packet"
    (data / "schedules").mkdir(parents=True)
    # Two synthetic source files.
    fwr_src = tmp / "fwr_src.jsonl"
    ret_mem = tmp / "ret_mem.jsonl"
    ret_src = tmp / "ret_src.jsonl"

    fwr_obj = {
        "request_id": "SYN-FWR-0",
        "task_id": "syn_fwr_0",
        "terminal": "FinishWithRefusal",
        "semantic_family_id": "contract_not_filed",
        "training_stratum_id": "contract_not_filed__tool_evidence_primary",
        "trajectory": {
            "turns": [
                {"role": "user", "content": "hello", "turn_index": 0},
                {"role": "assistant", "content": "refuse", "turn_index": 1},
            ]
        },
    }
    write_jsonl(fwr_src, [fwr_obj])
    fwr_line_sha = sha256_bytes(canonical(fwr_obj))
    fwr_file_sha = file_sha256(fwr_src)

    ret_payload = {
        "sample_id": "syn_ret_0",
        "trajectory": {
            "turns": [
                {"role": "user", "content": "balance?", "turn_index": 0},
                {"role": "assistant", "content": "ok", "turn_index": 1},
            ]
        },
    }
    # Write retention source with keepends for hash.
    ret_src.parent.mkdir(parents=True, exist_ok=True)
    ret_line = canonical(ret_payload)
    ret_src.write_bytes(ret_line)
    ret_row_hash = sha256_bytes(ret_line)

    mem_obj = {
        "retention_id": "syn_ret_0",
        "task_id": "syn_task_ret",
        "terminal": "Finish",
        "semantic_family_id": "UNKNOWN_NON_TRIGGER",
        "source_path": str(ret_src.relative_to(REPO_ROOT))
        if ret_src.is_relative_to(REPO_ROOT)
        else str(ret_src),
        "source_row_hash": ret_row_hash,
        "source_row_number": 1,
        "governed_role": "retention",
    }
    # If ret_src is outside repo, use absolute path via a wrapper in tmp under repo?
    # Tests pass absolute by monkeypatching _repo_path — keep relative via content only.
    write_jsonl(ret_mem, [mem_obj])
    mem_line_sha = sha256_bytes(canonical(mem_obj))
    mem_file_sha = file_sha256(ret_mem)

    # For synthetic tests we call resolve with patched paths directly, not via frozen packet.
    meta = {
        "schema_version": 1,
        "program": PROGRAM_ID,
        "row_count": 2,
        "num_epochs": 1,
        "learning_rate": LEARNING_RATE,
        "learning_rate_max": LEARNING_RATE_MAX,
        "sample_order_seed": TRAINING_SAMPLE_ORDER_SEED,
        "algorithm": TRAINING_SAMPLE_ORDER_ALGORITHM,
    }
    write_json(data / "training_composition_meta.json", meta)
    write_json(
        data / "lora_training_config.json",
        {
            "schema_version": 1,
            "starting_checkpoint_label": CHECKPOINT_START,
            "output_checkpoint_label": CHECKPOINT_PATCHED,
            "hyperparameters": {
                "learning_rate": LEARNING_RATE,
                "learning_rate_max": LEARNING_RATE_MAX,
                "num_train_epochs": 1,
                "lora_rank": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
                "lora_alpha": "MATCH_C15_LINEAGE_OR_OWNER_PIN",
                "row_count": 2,
            },
            "c15_identity": {"adapter_content_sha256": C15_CHECKPOINT_CONTENT_SHA256},
        },
    )
    # Stash paths for tests.
    write_json(
        data / "synthetic_paths.json",
        {
            "fwr_src": str(fwr_src),
            "ret_mem": str(ret_mem),
            "ret_src": str(ret_src),
            "fwr_file_sha": fwr_file_sha,
            "fwr_line_sha": fwr_line_sha,
            "mem_file_sha": mem_file_sha,
            "mem_line_sha": mem_line_sha,
            "ret_row_hash": ret_row_hash,
        },
    )
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P3-T8 SFT train driver")
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--owner-receipt-sha256", default=None)
    parser.add_argument("--packet-dir", type=Path, default=DEFAULT_PACKET_DIR)
    parser.add_argument("--evidence-hashes", type=Path, default=DEFAULT_EVIDENCE_HASHES)
    parser.add_argument("--skip-git", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--adapter-config", type=Path, default=None)
    parser.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.cpu_dry_run:
        if not args.i_have_owner_approval:
            raise SystemExit("REFUSING: live train requires --i-have-owner-approval")
        if os.environ.get("PLAN030_P3_GPUA_OWNER_APPROVAL") != "1":
            raise SystemExit("REFUSING: PLAN030_P3_GPUA_OWNER_APPROVAL unset")

    total = WallClockGuard(label="total", hours_max=TOTAL_WALL_CLOCK_HOURS_MAX)
    report = run_train_driver(
        data_dir=args.data_dir,
        run_root=args.run_root,
        cpu_dry_run=args.cpu_dry_run,
        receipt_path=args.owner_receipt,
        receipt_sha256=args.owner_receipt_sha256,
        packet_dir=args.packet_dir,
        evidence_hashes=args.evidence_hashes,
        total_guard=total,
        skip_git=args.skip_git,
        skip_gpu=args.skip_gpu or args.cpu_dry_run,
        adapter_config_path=args.adapter_config,
    )
    print(canonical(report).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
