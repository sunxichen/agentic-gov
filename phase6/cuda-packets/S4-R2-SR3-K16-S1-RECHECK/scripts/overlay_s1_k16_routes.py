#!/usr/bin/env python3
"""Fail-closed K=16 s1_recheck overlay onto frozen K=8 SR3 classification.

Preserves original K=8 classification artifacts; writes effective K=16 outcomes
to a separate overlay directory. Does not rewrite hard_train_v2 or K=8 evidence.

Repo root: phase6/artifacts/s4r2_sr3_dev_evidence/k16_s1_recheck_draft/scripts
→ parents[5]. Standalone ``--help`` must work with PYTHONPATH unset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Prevent accidental __pycache__ under the draft tree when this script is imported/run.
sys.dont_write_bytecode = True

# scripts/ -> k16_s1_recheck_draft/ -> s4r2_sr3_dev_evidence/ -> artifacts/ -> phase6/ -> REPO
REPO = Path(__file__).resolve().parents[5]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agentic_gov.sr3_probe_gate import (  # type: ignore[import-untyped]  # noqa: E402
    S1_RECHECK_K,
    SR3CandidateRow,
    SR3ClassificationResult,
    SR3ClassifiedRow,
    apply_s1_recheck_results,
    write_sr3_classification_outputs,
)
from agentic_gov.t7_probe_gate import _read_jsonl  # type: ignore[import-untyped]  # noqa: E402

FROZEN_PROBE_CHECKPOINT = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
FROZEN_PASS_CRITERION = "strict_success"
FROZEN_PASS_CRITERION_EXPR = "strict_success==1"
FROZEN_K = S1_RECHECK_K  # 16
FROZEN_N_TASKS = 18
FROZEN_N_DETAILS = FROZEN_N_TASKS * FROZEN_K  # 288
PLACEHOLDER_PROBE_DATES = frozenset(
    {
        "",
        "tbd",
        "TBD",
        "TBD_ON_CUDA_POWER_ON",
        "todo",
        "TODO",
        "none",
        "None",
        "null",
        "NULL",
        "placeholder",
    }
)
FROZEN_SAMPLING_PARAMS: dict[str, Any] = {
    "agent_max_tokens": 1024,
    "agent_temperature": 1.0,
    "agent_top_p": 0.95,
    "max_turns": 15,
    "rollouts_per_task": 16,
    "simulator_max_tokens": 512,
    "simulator_temperature": 0.6,
    "simulator_top_p": 0.9,
}
REQUIRED_SIDECAR_FIELDS = (
    "task_id",
    "success_count",
    "pass_rate",
    "k",
    "probe_checkpoint",
    "pass_criterion",
    "probe_date",
    "sampling_params",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fail(msg: str) -> None:
    raise SystemExit(f"fail-closed: {msg}")


def _is_under(child: Path, parent: Path) -> bool:
    """True if child is parent or nested anywhere under parent."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _load_classified(path: Path) -> list[SR3ClassifiedRow]:
    rows_out: list[SR3ClassifiedRow] = []
    fields = set(SR3CandidateRow.__dataclass_fields__)
    for r in _read_jsonl(path):
        payload = {k: r.get(k) for k in fields}
        cand = SR3CandidateRow(**payload)
        rows_out.append(
            SR3ClassifiedRow(
                candidate=cand,
                success_count=int(r["success_count"]),
                pass_rate=float(r["pass_rate"]),
                k=int(r["k"]),
                route_bucket=r["route_bucket"],
                destination=r["destination"],
                probe_checkpoint=str(r["probe_checkpoint"]),
                pass_criterion=str(r["pass_criterion"]),
            )
        )
    return rows_out


def _normalize_pass_criterion(value: Any) -> str:
    s = str(value or "").strip()
    if s in {FROZEN_PASS_CRITERION, FROZEN_PASS_CRITERION_EXPR}:
        return FROZEN_PASS_CRITERION_EXPR
    return s


def _sampling_matches(actual: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(actual, dict):
        return False
    for key, exp in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        if isinstance(exp, float):
            try:
                if not math.isclose(float(got), exp, rel_tol=0.0, abs_tol=1e-9):
                    return False
            except (TypeError, ValueError):
                return False
        else:
            if got != exp:
                return False
    return True


def _require_exact_int(value: Any, *, field: str, context: str) -> int:
    """Accept only true int (not bool, not string-coerced)."""
    if type(value) is not int:
        _fail(
            f"{context} {field} must be exact int (not bool/str); got {value!r} ({type(value).__name__})"
        )
    return int(value)


def _require_strict_success_flag(value: Any, *, context: str) -> bool:
    """Accept only bool or integer 0/1 (reject other ints/strings/coercion)."""
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    _fail(
        f"{context} strict_success must be bool or integer 0/1 only; "
        f"got {value!r} ({type(value).__name__})"
    )
    return False  # pragma: no cover — _fail always raises


def validate_k16_sidecar_row(
    row: dict[str, Any],
    *,
    expected_probe_date: str | None,
) -> str:
    """Return probe_date; raise SystemExit on any contract violation.

    Checkpoint is always validated against FROZEN_PROBE_CHECKPOINT (not caller-overridable).
    """
    for field in REQUIRED_SIDECAR_FIELDS:
        if field not in row or row[field] is None:
            _fail(f"sidecar missing required field {field!r} task_id={row.get('task_id')!r}")

    tid = str(row["task_id"])
    if not tid:
        _fail("sidecar empty task_id")

    k = _require_exact_int(row["k"], field="k", context=f"sidecar {tid}")
    if k != FROZEN_K:
        _fail(f"sidecar k != {FROZEN_K} for {tid}: {k}")

    if str(row["probe_checkpoint"]) != FROZEN_PROBE_CHECKPOINT:
        _fail(
            f"sidecar checkpoint mismatch for {tid}: "
            f"{row['probe_checkpoint']!r} != {FROZEN_PROBE_CHECKPOINT!r}"
        )

    crit = _normalize_pass_criterion(row["pass_criterion"])
    if crit != FROZEN_PASS_CRITERION_EXPR:
        _fail(
            f"sidecar pass_criterion must be {FROZEN_PASS_CRITERION!r} or "
            f"{FROZEN_PASS_CRITERION_EXPR!r} for {tid}; got {row['pass_criterion']!r}"
        )

    if not _sampling_matches(row.get("sampling_params"), FROZEN_SAMPLING_PARAMS):
        _fail(
            f"sidecar sampling_params mismatch for {tid}: "
            f"got {row.get('sampling_params')!r} expected {FROZEN_SAMPLING_PARAMS!r}"
        )

    sc = _require_exact_int(row["success_count"], field="success_count", context=f"sidecar {tid}")
    if sc < 0 or sc > FROZEN_K:
        _fail(f"sidecar success_count out of range for {tid}: {sc}")

    try:
        if type(row["pass_rate"]) is bool:
            raise TypeError("bool")
        pr = float(row["pass_rate"])
    except (TypeError, ValueError):
        _fail(f"sidecar pass_rate not float for {tid}")
    expected_pr = sc / float(FROZEN_K)
    if not math.isclose(pr, expected_pr, rel_tol=0.0, abs_tol=1e-9):
        _fail(
            f"sidecar pass_rate != success_count/{FROZEN_K} for {tid}: "
            f"pass_rate={pr} success_count={sc} expected={expected_pr}"
        )

    probe_date = str(row["probe_date"]).strip()
    if probe_date in PLACEHOLDER_PROBE_DATES or probe_date.upper().startswith("TBD"):
        _fail(f"sidecar probe_date is placeholder for {tid}: {probe_date!r}")
    if expected_probe_date is not None and probe_date != expected_probe_date:
        _fail(
            f"sidecar probe_date inconsistent for {tid}: {probe_date!r} != {expected_probe_date!r}"
        )
    return probe_date


def validate_k16_details(
    detail_rows: list[dict[str, Any]],
    *,
    expected_task_ids: set[str],
    expected_probe_date: str,
    task_type_by_id: dict[str, str],
) -> dict[str, Any]:
    """Fail-closed detail contract: 288 rows, 16 indices/task, lineage match."""
    if len(detail_rows) != FROZEN_N_DETAILS:
        _fail(f"detail row count {len(detail_rows)} != {FROZEN_N_DETAILS}")

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, row in enumerate(detail_rows):
        tid = str(row.get("task_id") or "")
        if not tid:
            _fail(f"detail row index {i} missing task_id")
        by_task[tid].append(row)

    if set(by_task) != expected_task_ids:
        missing = sorted(expected_task_ids - set(by_task))
        extra = sorted(set(by_task) - expected_task_ids)
        _fail(f"detail task_id set mismatch missing={missing} extra={extra}")

    expected_indices = set(range(FROZEN_K))
    for tid in sorted(expected_task_ids):
        rows = by_task[tid]
        if len(rows) != FROZEN_K:
            _fail(f"detail count for {tid} is {len(rows)} != {FROZEN_K}")
        indices: list[int] = []
        for row in rows:
            if "rollout_index" not in row:
                _fail(f"detail missing rollout_index for {tid}")
            idx = _require_exact_int(
                row["rollout_index"], field="rollout_index", context=f"detail {tid}"
            )
            indices.append(idx)

            # Optional lineage fields: if present, must match frozen contract.
            if "k" in row and row["k"] is not None:
                k_detail = _require_exact_int(row["k"], field="k", context=f"detail {tid}")
                if k_detail != FROZEN_K:
                    _fail(f"detail k != {FROZEN_K} for {tid}")
            if (
                "probe_checkpoint" in row
                and row["probe_checkpoint"] is not None
                and str(row["probe_checkpoint"]) != FROZEN_PROBE_CHECKPOINT
            ):
                _fail(f"detail checkpoint mismatch for {tid}")
            if (
                "pass_criterion" in row
                and row["pass_criterion"] is not None
                and _normalize_pass_criterion(row["pass_criterion"]) != FROZEN_PASS_CRITERION_EXPR
            ):
                _fail(f"detail pass_criterion mismatch for {tid}")
            if "probe_date" in row and row["probe_date"] is not None:
                pd = str(row["probe_date"]).strip()
                if pd != expected_probe_date:
                    _fail(
                        f"detail probe_date mismatch for {tid}: {pd!r} != {expected_probe_date!r}"
                    )
            if "task_type" in row and row["task_type"] is not None:
                exp_tt = task_type_by_id.get(tid)
                if exp_tt is not None and str(row["task_type"]) != exp_tt:
                    _fail(
                        f"detail task_type mismatch for {tid}: {row['task_type']!r} != {exp_tt!r}"
                    )
            if "strict_success" not in row:
                _fail(f"detail missing strict_success for {tid} rollout {idx}")
            _require_strict_success_flag(
                row["strict_success"], context=f"detail {tid} rollout {idx}"
            )

        if len(indices) != len(set(indices)):
            _fail(f"detail duplicate rollout_index for {tid}: {indices}")
        if set(indices) != expected_indices:
            _fail(
                f"detail rollout_index set for {tid} must be 0..{FROZEN_K - 1}, "
                f"got {sorted(set(indices))}"
            )

    return {
        "n_detail_rows": len(detail_rows),
        "n_tasks": len(by_task),
        "rollouts_per_task": FROZEN_K,
        "probe_date": expected_probe_date,
        "probe_checkpoint": FROZEN_PROBE_CHECKPOINT,
        "pass_criterion": FROZEN_PASS_CRITERION_EXPR,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--k8-classification-dir",
        type=Path,
        required=True,
        help="Immutable K=8 classification/ directory (read-only)",
    )
    p.add_argument(
        "--k16-sidecar",
        type=Path,
        action="append",
        required=True,
        help="K=16 learnability_sidecar.jsonl (repeat for shards)",
    )
    p.add_argument(
        "--detail",
        type=Path,
        action="append",
        required=True,
        dest="details",
        help="K=16 free_rollout_detail.jsonl (repeat for shards); required before overlay",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New overlay output dir (must not equal or nest under k8 classification dir)",
    )
    p.add_argument(
        "--expected-s1-count",
        type=int,
        default=FROZEN_N_TASKS,
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate sidecars+details against K8 s1 queue; do not write overlay",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    k8_dir = args.k8_classification_dir.resolve()
    out_dir = args.output_dir.resolve()
    if _is_under(out_dir, k8_dir):
        _fail(
            "output-dir must not equal or nest under k8-classification-dir "
            f"(output_dir={out_dir} k8={k8_dir})"
        )
    if not args.validate_only and out_dir.exists() and any(out_dir.iterdir()):
        _fail(f"output-dir not empty: {out_dir}")

    s1_path = k8_dir / "s1_recheck_queue.jsonl"
    direct_path = k8_dir / "direct_rl_manifest.jsonl"
    curriculum_path = k8_dir / "curriculum_manifest.jsonl"
    canary_path = k8_dir / "canary_manifest.jsonl"
    rejected_path = k8_dir / "rejected_manifest.jsonl"
    for path in (s1_path, direct_path, curriculum_path, canary_path):
        if not path.is_file():
            _fail(f"missing required K=8 artifact: {path}")

    k8_input_hashes = {
        "s1_recheck_queue.jsonl": sha256_file(s1_path),
        "direct_rl_manifest.jsonl": sha256_file(direct_path),
        "curriculum_manifest.jsonl": sha256_file(curriculum_path),
        "canary_manifest.jsonl": sha256_file(canary_path),
    }
    if rejected_path.is_file():
        k8_input_hashes["rejected_manifest.jsonl"] = sha256_file(rejected_path)

    s1_rows = _load_classified(s1_path)
    if len(s1_rows) != args.expected_s1_count:
        _fail(f"s1_recheck count {len(s1_rows)} != expected {args.expected_s1_count}")
    for row in s1_rows:
        if row.k != 8 or row.success_count != 1 or row.route_bucket != "s1_recheck":
            _fail(
                f"invalid s1 row task_id={row.candidate.task_id} "
                f"k={row.k} sc={row.success_count} bucket={row.route_bucket}"
            )

    expected_ids = {r.candidate.task_id for r in s1_rows}
    task_type_by_id = {r.candidate.task_id: r.candidate.task_type for r in s1_rows}

    # --- sidecars ---
    sidecar_paths = [Path(p).resolve() for p in args.k16_sidecar]
    k16_sidecar_hashes = {str(p): sha256_file(p) for p in sidecar_paths}
    k16_sidecars: list[dict[str, Any]] = []
    for path in sidecar_paths:
        k16_sidecars.extend(_read_jsonl(path))

    by_tid: dict[str, dict[str, Any]] = {}
    probe_date: str | None = None
    for r in k16_sidecars:
        tid = str(r.get("task_id") or "")
        if not tid:
            _fail("K=16 sidecar row missing task_id")
        if tid in by_tid:
            _fail(f"duplicate K=16 sidecar for {tid}")
        probe_date = validate_k16_sidecar_row(
            r,
            expected_probe_date=probe_date,
        )
        # Normalize criterion expression for apply_s1_recheck_results consumers.
        r = dict(r)
        r["pass_criterion"] = FROZEN_PASS_CRITERION_EXPR
        by_tid[tid] = r

    if set(by_tid) != expected_ids:
        missing = sorted(expected_ids - set(by_tid))
        extra = sorted(set(by_tid) - expected_ids)
        _fail(f"K=16 sidecar task_id set mismatch missing={missing} extra={extra}")
    assert probe_date is not None

    # --- details (required before overlay) ---
    detail_paths = [Path(p).resolve() for p in args.details]
    k16_detail_hashes = {str(p): sha256_file(p) for p in detail_paths}
    detail_rows: list[dict[str, Any]] = []
    for path in detail_paths:
        detail_rows.extend(_read_jsonl(path))
    detail_report = validate_k16_details(
        detail_rows,
        expected_task_ids=expected_ids,
        expected_probe_date=probe_date,
        task_type_by_id=task_type_by_id,
    )

    # Cross-check success_count vs detail strict_success when present.
    details_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        details_by_task[str(row["task_id"])].append(row)
    for tid, sc_row in by_tid.items():
        sc = _require_exact_int(
            sc_row["success_count"], field="success_count", context=f"sidecar {tid}"
        )
        succ = sum(
            1
            for d in details_by_task[tid]
            if _require_strict_success_flag(d["strict_success"], context=f"detail {tid}")
        )
        if succ != sc:
            _fail(f"detail strict_success sum {succ} != sidecar success_count {sc} for {tid}")

    if args.validate_only:
        print(
            json.dumps(
                {
                    "ok": True,
                    "validate_only": True,
                    "probe_date": probe_date,
                    "probe_checkpoint": FROZEN_PROBE_CHECKPOINT,
                    "n_sidecars": len(by_tid),
                    "detail_report": detail_report,
                    "k8_input_sha256": k8_input_hashes,
                    "k16_sidecar_sha256": k16_sidecar_hashes,
                    "k16_detail_sha256": k16_detail_hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    resolved = apply_s1_recheck_results(
        s1_rows,
        list(by_tid.values()),
        expected_probe_checkpoint=FROZEN_PROBE_CHECKPOINT,
    )

    direct = _load_classified(direct_path) + resolved["direct_rl"]
    curriculum = _load_classified(curriculum_path) + resolved["curriculum"]
    canary = _load_classified(canary_path)
    rejected: list[dict[str, Any]] = _read_jsonl(rejected_path) if rejected_path.is_file() else []

    def _key(r: SR3ClassifiedRow) -> str:
        return str(r.candidate.task_id)

    n_direct_k8 = len(_load_classified(direct_path))
    n_curriculum_k8 = len(_load_classified(curriculum_path))

    result = SR3ClassificationResult(
        ok=True,
        strict=True,
        direct_rl=sorted(direct, key=_key),
        s1_recheck=[],  # fully resolved
        curriculum=sorted(curriculum, key=_key),
        canary=sorted(canary, key=_key),
        rejected=sorted(rejected, key=lambda r: str(r.get("task_id") or "")),
    )
    if result.total_admitted != 300:
        _fail(f"total_admitted={result.total_admitted} != 300 after overlay")
    if len(result.s1_recheck) != 0:
        _fail("s1_recheck must be empty after K=16 overlay")

    out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "k8_classification_dir": str(k8_dir),
        "k8_input_sha256": k8_input_hashes,
        "k16_sidecar_paths": [str(p) for p in sidecar_paths],
        "k16_sidecar_sha256": k16_sidecar_hashes,
        "k16_detail_paths": [str(p) for p in detail_paths],
        "k16_detail_sha256": k16_detail_hashes,
        "probe_checkpoint": FROZEN_PROBE_CHECKPOINT,
        "pass_criterion": FROZEN_PASS_CRITERION_EXPR,
        "sampling_params": FROZEN_SAMPLING_PARAMS,
        "probe_date": probe_date,
        "k": FROZEN_K,
        "detail_report": detail_report,
        "s1_resolved_to_direct_rl": len(resolved["direct_rl"]),
        "s1_resolved_to_curriculum": len(resolved["curriculum"]),
        "effective_routes": {
            "direct_rl": len(result.direct_rl),
            "s1_recheck": 0,
            "curriculum": len(result.curriculum),
            "canary": len(result.canary),
            "rejected": len(result.rejected),
        },
        "k8_routes_preserved_inputs": {
            "direct_rl_k8": n_direct_k8,
            "curriculum_k8": n_curriculum_k8,
            "canary_k8": len(canary),
            "s1_recheck_k8": len(s1_rows),
        },
        "preserve_original_k8": True,
        "note": "Original K=8 classification left untouched; this dir is effective post-K16.",
    }
    (out_dir / "overlay_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    shutil.copy2(s1_path, out_dir / "k8_s1_recheck_queue_readonly_copy.jsonl")

    paths = write_sr3_classification_outputs(result, out_dir)
    summary_path = paths["summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["overlay"] = "s1_k16_effective"
    summary["s1_recheck_resolved"] = True
    summary["s1_recheck_remaining"] = 0
    summary["k16_resolved_direct_rl"] = len(resolved["direct_rl"])
    summary["k16_resolved_curriculum"] = len(resolved["curriculum"])
    summary["probe_date"] = probe_date
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "provenance": provenance,
                "outputs": {k: str(v) for k, v in paths.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
