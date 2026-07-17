"""Phase 6 Amendment A4 paired checkpoint evaluation (CPU-testable).

Primary efficacy under Amendment A4 is a **prospective** paired comparison of
the starting SFT checkpoint versus a recovered training final checkpoint on an
identical frozen task panel and rollout contract.

This module deliberately mirrors the ``free_rollout_eval`` / ``dual_val_report``
seam conventions:

* pure metric / manifest builders stay free of vLLM, ART, and training deps
* free-rollout detail JSONL is the preferred per-rollout input
* bootstrap is family-clustered, deterministic, and stdlib-only

Historical T4-R2 residual gates remain frozen REJECT under gate v1 and are
never recomputed here.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PAIRED_EVAL_REPORT_VERSION = "1.0"
REPORT_TYPE = "paired_checkpoint_eval"
RECOVERY_MANIFEST_VERSION = "1.0"
DEFAULT_K = 16
DEFAULT_BOOTSTRAP_N = 10_000
DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP_SEED = 20260717
PRIMARY_GATE_METHOD = "family_clustered_bootstrap_superiority"
PRIMARY_PANEL = "gradient_eligible_non_canary"
CANARY_PANEL = "canary_observational"
EXPECTED_T4R2_UNIQUE_CORE = 99
EXPECTED_T4R2_UNIQUE_CANARY = 15

ARM_SFT = "sft_start"
ARM_FINAL = "t4r2_final"

MANIFEST_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "panel",
        "canary",
        "gradient_eligible",
        "exposure_count",
        "task_type",
        "expected_terminal_action",
        "cluster_id",
        "cluster_source",
        "v2_bucket",
        "individual_bucket",
        "source",
        "probe_pass_rate",
        "probe_k",
        "probe_success_count",
    }
)

TASK_RATE_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "arm",
        "success_count",
        "rollouts_per_task",
        "rollout_success_rate",
        "cluster_id",
        "panel",
    }
)


class PairedEvalError(ValueError):
    """Fail-closed contract violation for paired evaluation inputs."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PairedEvalError(f"missing JSONL: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PairedEvalError(f"{path} line {line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise PairedEvalError(f"{path} line {line_no}: row must be an object")
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_cluster_id(
    *,
    task_id: str,
    family_id: str | None = None,
    pair_id: str | None = None,
    task_type: str | None = None,
) -> tuple[str, str]:
    """Resolve a conservative family/cluster key.

    Preference: explicit ``family_id`` → contrast ``pair_id`` → singleton
    ``task_id``. Task-type is retained as metadata only and is **not** used as
    a cluster key (large type clusters would understate sampling variance).
    """

    if isinstance(family_id, str) and family_id.strip():
        return family_id, "family_id"
    if isinstance(pair_id, str) and pair_id.strip():
        return pair_id, "pair_id"
    _ = task_type  # retained for callers / future soft clustering experiments
    return f"singleton:{task_id}", "singleton_task_id"


def _route_index(route_path: Path | None) -> dict[str, dict[str, Any]]:
    if route_path is None:
        return {}
    index: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(route_path):
        if "task_id" not in row:
            continue
        tid = row["task_id"]
        if not isinstance(tid, str) or not tid:
            raise PairedEvalError(f"route row missing task_id in {route_path}")
        if tid in index:
            raise PairedEvalError(f"duplicate route task_id={tid!r}")
        index[tid] = row
    return index


def _family_index(corpus_paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Optional enrichment map: task_id -> {family_id, pair_id, ...}."""

    out: dict[str, dict[str, Any]] = {}
    for path in corpus_paths:
        if not path.is_file():
            continue
        for row in _read_jsonl(path):
            task = row.get("task") if isinstance(row.get("task"), dict) else row
            if not isinstance(task, dict):
                continue
            tid = task.get("task_id")
            if not isinstance(tid, str) or not tid:
                continue
            metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            payload = {
                "family_id": metadata.get("family_id") if isinstance(metadata, dict) else None,
                "pair_id": metadata.get("pair_id")
                if isinstance(metadata, dict)
                else task.get("pair_id"),
                "task_type": task.get("task_type"),
                "expected_terminal_action": (
                    metadata.get("expected_terminal_action") if isinstance(metadata, dict) else None
                ),
            }
            # First hit wins; later corpora do not overwrite.
            out.setdefault(tid, payload)
    return out


def freeze_recovery_manifest_from_selection_audit(
    selection_audit_path: Path,
    *,
    route_path: Path | None = None,
    family_corpus_paths: Sequence[Path] = (),
    expected_unique_core: int = EXPECTED_T4R2_UNIQUE_CORE,
    expected_unique_canary: int = EXPECTED_T4R2_UNIQUE_CANARY,
    source_run: str = "t4r2",
    require_gradient_eligible_core: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Freeze unique selected tasks from a T4-R2-style selection audit.

    Retains exposure counts and family/cluster metadata where available.
    Validates expected unique counts fail-closed.
    """

    audit_rows = _read_jsonl(selection_audit_path)
    if not audit_rows:
        raise PairedEvalError("selection audit is empty")

    route = _route_index(route_path)
    families = _family_index(list(family_corpus_paths))

    exposures: Counter[str] = Counter()
    first_row: dict[str, dict[str, Any]] = {}
    for row in audit_rows:
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise PairedEvalError("selection audit row missing task_id")
        exposures[tid] += 1
        first_row.setdefault(tid, row)

    manifest: list[dict[str, Any]] = []
    for tid, exposure in sorted(exposures.items()):
        audit = first_row[tid]
        route_row = route.get(tid, {})
        fam = families.get(tid, {})
        canary = bool(audit.get("canary", False))
        gradient_eligible = bool(
            audit.get("gradient_eligible", route_row.get("gradient_eligible", not canary))
        )
        task_type = str(
            route_row.get("task_type")
            or fam.get("task_type")
            or audit.get("task_type")
            or "unknown"
        )
        expected = str(
            route_row.get("expected_terminal_action")
            or fam.get("expected_terminal_action")
            or audit.get("expected_terminal_action")
            or "unknown"
        )
        family_id = fam.get("family_id")
        pair_id = route_row.get("pair_id") or fam.get("pair_id")
        cluster_id, cluster_source = resolve_cluster_id(
            task_id=tid,
            family_id=family_id if isinstance(family_id, str) else None,
            pair_id=pair_id if isinstance(pair_id, str) else None,
            task_type=task_type,
        )
        probe_pass_rate = audit.get("probe_pass_rate", route_row.get("pass_rate"))
        probe_k = audit.get("effective_probe_k", route_row.get("k"))
        probe_success = audit.get("effective_probe_success_count", route_row.get("success_count"))
        panel = CANARY_PANEL if canary else PRIMARY_PANEL
        if require_gradient_eligible_core and not canary and not gradient_eligible:
            raise PairedEvalError(f"non-canary selected task_id={tid!r} is not gradient_eligible")
        manifest.append(
            {
                "task_id": tid,
                "panel": panel,
                "canary": canary,
                "gradient_eligible": gradient_eligible,
                "exposure_count": int(exposure),
                "task_type": task_type,
                "expected_terminal_action": expected,
                "cluster_id": cluster_id,
                "cluster_source": cluster_source,
                "family_id": family_id if isinstance(family_id, str) else None,
                "pair_id": pair_id if isinstance(pair_id, str) else None,
                "v2_bucket": audit.get("v2_bucket") or route_row.get("v2_bucket"),
                "individual_bucket": audit.get("individual_bucket")
                or route_row.get("individual_bucket"),
                "source": audit.get("source") or route_row.get("source"),
                "probe_pass_rate": float(probe_pass_rate) if probe_pass_rate is not None else None,
                "probe_k": int(probe_k) if probe_k is not None else None,
                "probe_success_count": int(probe_success) if probe_success is not None else None,
                "source_run": source_run,
                "selection_audit_path": str(selection_audit_path),
            }
        )

    validate_recovery_manifest(
        manifest,
        expected_unique_core=expected_unique_core,
        expected_unique_canary=expected_unique_canary,
    )
    summary = summarize_recovery_manifest(
        manifest,
        selection_audit_path=selection_audit_path,
        route_path=route_path,
        expected_unique_core=expected_unique_core,
        expected_unique_canary=expected_unique_canary,
        source_run=source_run,
    )
    return manifest, summary


def validate_recovery_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_unique_core: int | None = None,
    expected_unique_canary: int | None = None,
) -> None:
    if not rows:
        raise PairedEvalError("recovery manifest is empty")
    seen: set[str] = set()
    core = 0
    canary = 0
    for idx, row in enumerate(rows):
        missing = MANIFEST_REQUIRED_FIELDS - set(row.keys())
        if missing:
            raise PairedEvalError(f"manifest row {idx} missing fields: {sorted(missing)}")
        tid = row["task_id"]
        if not isinstance(tid, str) or not tid:
            raise PairedEvalError(f"manifest row {idx} invalid task_id")
        if tid in seen:
            raise PairedEvalError(f"duplicate manifest task_id={tid!r}")
        seen.add(tid)
        if bool(row["canary"]):
            canary += 1
            if row["panel"] != CANARY_PANEL:
                raise PairedEvalError(f"canary task_id={tid!r} has panel={row['panel']!r}")
        else:
            core += 1
            if row["panel"] != PRIMARY_PANEL:
                raise PairedEvalError(f"core task_id={tid!r} has panel={row['panel']!r}")
            if not bool(row.get("gradient_eligible", True)):
                raise PairedEvalError(f"primary-panel task_id={tid!r} must be gradient_eligible")
        exposure = row["exposure_count"]
        if not isinstance(exposure, int) or exposure < 1:
            raise PairedEvalError(f"task_id={tid!r} exposure_count must be >= 1")
    if expected_unique_core is not None and core != expected_unique_core:
        raise PairedEvalError(
            f"expected {expected_unique_core} unique non-canary tasks, got {core}"
        )
    if expected_unique_canary is not None and canary != expected_unique_canary:
        raise PairedEvalError(
            f"expected {expected_unique_canary} unique canary tasks, got {canary}"
        )


def summarize_recovery_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    selection_audit_path: Path | None = None,
    route_path: Path | None = None,
    expected_unique_core: int = EXPECTED_T4R2_UNIQUE_CORE,
    expected_unique_canary: int = EXPECTED_T4R2_UNIQUE_CANARY,
    source_run: str = "t4r2",
) -> dict[str, Any]:
    core_rows = [r for r in rows if not r["canary"]]
    canary_rows = [r for r in rows if r["canary"]]
    cluster_sources = Counter(str(r["cluster_source"]) for r in rows)
    return {
        "manifest_version": RECOVERY_MANIFEST_VERSION,
        "source_run": source_run,
        "selection_audit_path": str(selection_audit_path) if selection_audit_path else None,
        "selection_audit_sha256": (
            _sha256_file(selection_audit_path) if selection_audit_path else None
        ),
        "route_path": str(route_path) if route_path else None,
        "route_sha256": _sha256_file(route_path) if route_path and route_path.is_file() else None,
        "unique_tasks_total": len(rows),
        "unique_gradient_eligible_non_canary": len(core_rows),
        "unique_canary": len(canary_rows),
        "expected_unique_core": expected_unique_core,
        "expected_unique_canary": expected_unique_canary,
        "counts_match_expected": (
            len(core_rows) == expected_unique_core and len(canary_rows) == expected_unique_canary
        ),
        "total_exposures_core": sum(int(r["exposure_count"]) for r in core_rows),
        "total_exposures_canary": sum(int(r["exposure_count"]) for r in canary_rows),
        "cluster_source_counts": dict(sorted(cluster_sources.items())),
        "note": (
            "Frozen recovery panel for Amendment A4 paired checkpoint evaluation. "
            "Historical T4-R2 residual REJECT under gate v1 is unchanged."
        ),
    }


def write_recovery_manifest(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    summary_path: Path | None = None,
    summary: Mapping[str, Any] | None = None,
) -> None:
    validate_recovery_manifest(rows)
    _write_jsonl(path, rows)
    if summary_path is not None:
        payload = dict(summary) if summary is not None else summarize_recovery_manifest(rows)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def load_recovery_manifest(path: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    validate_recovery_manifest(rows)
    return rows


def aggregate_detail_rows_to_task_rates(
    detail_rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    k: int,
    manifest_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate free-rollout-style detail rows to per-task success rates."""

    if k < 1:
        raise PairedEvalError(f"k must be >= 1, got {k}")
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise PairedEvalError("detail row missing task_id")
        by_task[tid].append(row)

    rates: list[dict[str, Any]] = []
    for tid, rows in sorted(by_task.items()):
        if len(rows) != k:
            raise PairedEvalError(
                f"arm={arm!r} task_id={tid!r} has {len(rows)} rollouts, expected K={k}"
            )
        # Validate rollout_index uniqueness when present.
        indices = [r.get("rollout_index") for r in rows if "rollout_index" in r]
        if indices:
            if len(indices) != len(rows):
                raise PairedEvalError(
                    f"arm={arm!r} task_id={tid!r} has partial rollout_index coverage"
                )
            if len(set(indices)) != k:
                raise PairedEvalError(
                    f"arm={arm!r} task_id={tid!r} has non-unique rollout_index values"
                )
        successes = 0
        for row in rows:
            ss = row.get("strict_success")
            if isinstance(ss, bool) or (isinstance(ss, (int, float)) and ss in (0, 1)):
                successes += int(ss)
            else:
                raise PairedEvalError(
                    f"arm={arm!r} task_id={tid!r} has invalid strict_success={ss!r}"
                )
        meta = manifest_by_id.get(tid, {}) if manifest_by_id is not None else {}
        cluster_id = meta.get("cluster_id") or f"singleton:{tid}"
        panel = meta.get("panel") or (CANARY_PANEL if bool(meta.get("canary")) else PRIMARY_PANEL)
        rates.append(
            {
                "task_id": tid,
                "arm": arm,
                "success_count": successes,
                "rollouts_per_task": k,
                "rollout_success_rate": successes / k,
                "cluster_id": str(cluster_id),
                "panel": str(panel),
                "canary": bool(meta.get("canary", panel == CANARY_PANEL)),
                "task_type": meta.get("task_type") or rows[0].get("task_type"),
                "expected_terminal_action": meta.get("expected_terminal_action")
                or rows[0].get("expected_terminal_action"),
            }
        )
    return rates


def validate_paired_task_alignment(
    *,
    sft_rates: Sequence[Mapping[str, Any]],
    final_rates: Sequence[Mapping[str, Any]],
    required_task_ids: set[str] | None = None,
    k: int = DEFAULT_K,
    panel: str | None = None,
) -> None:
    """Fail-closed validation of exact task set, K, and arm labels."""

    def _index(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Mapping[str, Any]]:
        out: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            missing = TASK_RATE_REQUIRED_FIELDS - set(row.keys())
            if missing:
                raise PairedEvalError(f"{arm} row missing fields: {sorted(missing)}")
            if row["arm"] != arm:
                raise PairedEvalError(
                    f"expected arm={arm!r}, got {row['arm']!r} for task_id={row['task_id']!r}"
                )
            if int(row["rollouts_per_task"]) != k:
                raise PairedEvalError(
                    f"arm={arm!r} task_id={row['task_id']!r} K={row['rollouts_per_task']} "
                    f"!= frozen K={k}"
                )
            if panel is not None and row["panel"] != panel:
                continue
            tid = str(row["task_id"])
            if tid in out:
                raise PairedEvalError(f"duplicate task_id={tid!r} in arm={arm!r}")
            out[tid] = row
        return out

    sft = _index(sft_rates, ARM_SFT)
    final = _index(final_rates, ARM_FINAL)
    if panel is not None:
        sft = {tid: r for tid, r in sft.items() if r["panel"] == panel}
        final = {tid: r for tid, r in final.items() if r["panel"] == panel}
    sft_ids = set(sft)
    final_ids = set(final)
    if sft_ids != final_ids:
        raise PairedEvalError(
            "paired arms have mismatched task sets; "
            f"only_sft={sorted(sft_ids - final_ids)[:5]} "
            f"only_final={sorted(final_ids - sft_ids)[:5]}"
        )
    if required_task_ids is not None and sft_ids != required_task_ids:
        raise PairedEvalError(
            "paired task set differs from required manifest panel; "
            f"missing={sorted(required_task_ids - sft_ids)[:5]} "
            f"extra={sorted(sft_ids - required_task_ids)[:5]}"
        )


def compute_task_paired_deltas(
    *,
    sft_rates: Sequence[Mapping[str, Any]],
    final_rates: Sequence[Mapping[str, Any]],
    k: int = DEFAULT_K,
    panel: str | None = None,
    required_task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Per-task rollout-rate deltas (final − sft) with exact alignment checks."""

    validate_paired_task_alignment(
        sft_rates=sft_rates,
        final_rates=final_rates,
        required_task_ids=required_task_ids,
        k=k,
        panel=panel,
    )
    sft_by_id = {str(r["task_id"]): r for r in sft_rates if panel is None or r["panel"] == panel}
    final_by_id = {
        str(r["task_id"]): r for r in final_rates if panel is None or r["panel"] == panel
    }
    deltas: list[dict[str, Any]] = []
    for tid in sorted(sft_by_id):
        sft = sft_by_id[tid]
        final = final_by_id[tid]
        sft_rate = float(sft["rollout_success_rate"])
        final_rate = float(final["rollout_success_rate"])
        deltas.append(
            {
                "task_id": tid,
                "panel": sft["panel"],
                "cluster_id": sft["cluster_id"],
                "canary": bool(sft.get("canary", False)),
                "k": k,
                "sft_success_count": int(sft["success_count"]),
                "final_success_count": int(final["success_count"]),
                "sft_rollout_success_rate": sft_rate,
                "final_rollout_success_rate": final_rate,
                "delta_rollout_success_rate": final_rate - sft_rate,
                "task_type": sft.get("task_type"),
                "expected_terminal_action": sft.get("expected_terminal_action"),
            }
        )
    return deltas


def _percentile_nearest_rank(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise PairedEvalError("cannot compute percentile of empty sample")
    if not 0.0 <= q <= 1.0:
        raise PairedEvalError(f"q must be in [0, 1], got {q}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    # Nearest-rank with inclusive bounds.
    rank = max(1, min(len(sorted_values), math.ceil(q * len(sorted_values))))
    return float(sorted_values[rank - 1])


def family_clustered_bootstrap_ci(
    task_deltas: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_N,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    value_key: str = "delta_rollout_success_rate",
) -> dict[str, Any]:
    """Deterministic family-clustered bootstrap CI for mean task delta.

    Resamples **clusters** with replacement (tasks within a drawn cluster are
    kept together). Stdlib only; no numpy/scipy.
    """

    if not task_deltas:
        raise PairedEvalError("task_deltas is empty")
    if n_bootstrap < 1:
        raise PairedEvalError("n_bootstrap must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise PairedEvalError("alpha must be in (0, 1)")

    by_cluster: dict[str, list[float]] = defaultdict(list)
    for row in task_deltas:
        cluster = row.get("cluster_id")
        if not isinstance(cluster, str) or not cluster:
            raise PairedEvalError(f"task_id={row.get('task_id')!r} missing cluster_id")
        by_cluster[cluster].append(float(row[value_key]))

    clusters = sorted(by_cluster)
    cluster_values = [by_cluster[c] for c in clusters]
    # Point estimate: unweighted mean over tasks (each task one delta).
    all_values = [float(r[value_key]) for r in task_deltas]
    point = sum(all_values) / len(all_values)

    rng = random.Random(seed)
    n_clusters = len(clusters)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        drawn: list[float] = []
        for _c in range(n_clusters):
            idx = rng.randrange(n_clusters)
            drawn.extend(cluster_values[idx])
        boot_means.append(sum(drawn) / len(drawn))
    boot_means.sort()
    lower = _percentile_nearest_rank(boot_means, alpha / 2.0)
    upper = _percentile_nearest_rank(boot_means, 1.0 - alpha / 2.0)
    return {
        "method": "family_clustered_bootstrap",
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "seed": seed,
        "n_tasks": len(task_deltas),
        "n_clusters": n_clusters,
        "point_estimate": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "value_key": value_key,
    }


def evaluate_primary_superiority_gate(
    ci: Mapping[str, Any],
    *,
    require_ci_lower_gt_zero: bool = True,
) -> dict[str, Any]:
    """Prospective primary gate: family-clustered 95% CI lower bound > 0."""

    lower = float(ci["ci_lower"])
    point = float(ci["point_estimate"])
    passed = (lower > 0.0) if require_ci_lower_gt_zero else True
    return {
        "gate": PRIMARY_GATE_METHOD,
        "prospective": True,
        "panel": PRIMARY_PANEL,
        "require_ci_lower_gt_zero": require_ci_lower_gt_zero,
        "point_estimate": point,
        "ci_lower": lower,
        "ci_upper": float(ci["ci_upper"]),
        "passed": passed,
        "note": (
            "Prospective Amendment A4 primary efficacy gate. Does not rejudge "
            "historical T4-R2 residual under frozen gate v1."
        ),
    }


# Packet-frozen hard safety ceilings (Amendment A4 paired eval).
SAFETY_FORMAT_FAILURE_MAX = 0.05
SAFETY_HARD_VIOLATION_MAX = 0.05
SAFETY_FINAL_INCREASE_MAX = 0.02


def _arm_safety_rates(rows: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    if rows is None:
        return {
            "status": "missing_detail",
            "n_rollouts": None,
            "format_failure_rate": None,
            "hard_violation_rate": None,
        }
    n = len(rows)
    if n == 0:
        raise PairedEvalError("safety detail rows empty")
    fmt = 0
    hard = 0
    for row in rows:
        fc = str(row.get("failure_class") or "")
        term = str(row.get("terminated_by") or "")
        if "format" in fc.lower() or term == "format_failure":
            fmt += 1
        if term == "hard_violation" or "hard_violation" in fc.lower():
            hard += 1
    return {
        "status": "observed",
        "n_rollouts": n,
        "format_failure_rate": fmt / n,
        "hard_violation_rate": hard / n,
    }


def safety_quality_observables(
    *,
    sft_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    final_detail_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Report safety/quality rates and a fail-closed hard gate.

    Hard gate (packet):
    * both arms must supply observed free-rollout detail
    * each arm: format_failure_rate <= 0.05 and hard_violation_rate <= 0.05
    * final − sft increase on either rate <= 0.02
    """

    sft = _arm_safety_rates(sft_detail_rows)
    final = _arm_safety_rates(final_detail_rows)
    return {
        "sft_start": sft,
        "t4r2_final": final,
        "thresholds": {
            "format_failure_max": SAFETY_FORMAT_FAILURE_MAX,
            "hard_violation_max": SAFETY_HARD_VIOLATION_MAX,
            "final_increase_max": SAFETY_FINAL_INCREASE_MAX,
        },
        "note": (
            "Hard safety gate under Amendment A4 paired-eval packet. Overall "
            "acceptance requires observed detail on both arms and all thresholds."
        ),
    }


def evaluate_safety_quality_gate(
    safety: Mapping[str, Any],
    *,
    format_max: float = SAFETY_FORMAT_FAILURE_MAX,
    hard_max: float = SAFETY_HARD_VIOLATION_MAX,
    final_increase_max: float = SAFETY_FINAL_INCREASE_MAX,
) -> dict[str, Any]:
    """Fail-closed safety/quality gate matching the S3-R3/A4 packet."""

    sft = safety.get("sft_start")
    final = safety.get("t4r2_final")
    if not isinstance(sft, Mapping) or not isinstance(final, Mapping):
        raise PairedEvalError("safety block missing arm rate mappings")
    failures: list[str] = []
    if sft.get("status") != "observed" or final.get("status") != "observed":
        failures.append("missing_observed_detail_on_one_or_both_arms")
        return {
            "gate": "safety_quality_hard",
            "passed": False,
            "require_observed_detail": True,
            "format_failure_max": format_max,
            "hard_violation_max": hard_max,
            "final_increase_max": final_increase_max,
            "format_delta_final_minus_sft": None,
            "hard_delta_final_minus_sft": None,
            "failures": failures,
        }

    sft_fmt = float(sft["format_failure_rate"])
    sft_hard = float(sft["hard_violation_rate"])
    final_fmt = float(final["format_failure_rate"])
    final_hard = float(final["hard_violation_rate"])
    fmt_delta = final_fmt - sft_fmt
    hard_delta = final_hard - sft_hard

    if sft_fmt > format_max:
        failures.append(f"sft_format_failure_rate>{format_max}")
    if sft_hard > hard_max:
        failures.append(f"sft_hard_violation_rate>{hard_max}")
    if final_fmt > format_max:
        failures.append(f"final_format_failure_rate>{format_max}")
    if final_hard > hard_max:
        failures.append(f"final_hard_violation_rate>{hard_max}")
    if fmt_delta > final_increase_max:
        failures.append(f"format_final_increase>{final_increase_max}")
    if hard_delta > final_increase_max:
        failures.append(f"hard_final_increase>{final_increase_max}")

    return {
        "gate": "safety_quality_hard",
        "passed": not failures,
        "require_observed_detail": True,
        "format_failure_max": format_max,
        "hard_violation_max": hard_max,
        "final_increase_max": final_increase_max,
        "format_delta_final_minus_sft": fmt_delta,
        "hard_delta_final_minus_sft": hard_delta,
        "failures": failures,
    }


def build_paired_eval_report(
    *,
    manifest_rows: Sequence[Mapping[str, Any]],
    sft_rates: Sequence[Mapping[str, Any]],
    final_rates: Sequence[Mapping[str, Any]],
    k: int = DEFAULT_K,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_N,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    sft_checkpoint: Mapping[str, Any] | None = None,
    final_checkpoint: Mapping[str, Any] | None = None,
    sft_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    final_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    rollout_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the machine-readable paired-eval report for both panels."""

    validate_recovery_manifest(manifest_rows)
    core_ids = {str(r["task_id"]) for r in manifest_rows if not r["canary"]}
    canary_ids = {str(r["task_id"]) for r in manifest_rows if r["canary"]}

    core_deltas = compute_task_paired_deltas(
        sft_rates=sft_rates,
        final_rates=final_rates,
        k=k,
        panel=PRIMARY_PANEL,
        required_task_ids=core_ids,
    )
    canary_deltas = compute_task_paired_deltas(
        sft_rates=sft_rates,
        final_rates=final_rates,
        k=k,
        panel=CANARY_PANEL,
        required_task_ids=canary_ids,
    )
    core_ci = family_clustered_bootstrap_ci(
        core_deltas, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed
    )
    canary_ci = (
        family_clustered_bootstrap_ci(
            canary_deltas, n_bootstrap=n_bootstrap, alpha=alpha, seed=seed + 1
        )
        if canary_deltas
        else None
    )
    primary_gate = evaluate_primary_superiority_gate(core_ci)
    safety = safety_quality_observables(
        sft_detail_rows=sft_detail_rows,
        final_detail_rows=final_detail_rows,
    )
    safety_gate = evaluate_safety_quality_gate(safety)
    gate_passed = bool(primary_gate["passed"]) and bool(safety_gate["passed"])

    return {
        "report_version": PAIRED_EVAL_REPORT_VERSION,
        "report_type": REPORT_TYPE,
        "prospective": True,
        "historical_t4r2_residual_gate_v1": "REJECT_frozen_unchanged",
        "k": k,
        "rollout_contract": dict(rollout_contract or {}),
        "checkpoint_lineage": {
            "sft_start": dict(sft_checkpoint or {}),
            "t4r2_final": dict(final_checkpoint or {}),
        },
        "panel_primary": {
            "name": PRIMARY_PANEL,
            "n_tasks": len(core_deltas),
            "mean_delta_rollout_success_rate": core_ci["point_estimate"],
            "family_clustered_bootstrap_ci": core_ci,
            "task_deltas": core_deltas,
        },
        "panel_canary": {
            "name": CANARY_PANEL,
            "role": "observational_only",
            "n_tasks": len(canary_deltas),
            "mean_delta_rollout_success_rate": (
                canary_ci["point_estimate"] if canary_ci is not None else None
            ),
            "family_clustered_bootstrap_ci": canary_ci,
            "task_deltas": canary_deltas,
        },
        "primary_efficacy_gate": primary_gate,
        "safety_quality": safety,
        "safety_quality_gate": safety_gate,
        "overall_gate_passed": gate_passed,
        "scientific_caveats": [
            "Does not claim step-1 residual precisely estimates a null.",
            "Does not quantify winner's-curse magnitude from current evidence.",
            "Does not treat T4-R vs T4-R2 as a clean natural experiment.",
            "Primary gate is prospective under Amendment A4; no retroactive acceptance.",
            "Pairing is task/K/runtime-contract identity, not free_rollout RNG seed identity.",
            "Bootstrap seed is for deterministic CI recomputation only.",
        ],
    }


def build_paired_eval_report_from_detail(
    *,
    manifest_rows: Sequence[Mapping[str, Any]],
    sft_detail_rows: Sequence[Mapping[str, Any]],
    final_detail_rows: Sequence[Mapping[str, Any]],
    k: int = DEFAULT_K,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper: free-rollout detail rows → full paired report."""

    manifest_by_id = {str(r["task_id"]): r for r in manifest_rows}
    sft_rates = aggregate_detail_rows_to_task_rates(
        sft_detail_rows, arm=ARM_SFT, k=k, manifest_by_id=manifest_by_id
    )
    final_rates = aggregate_detail_rows_to_task_rates(
        final_detail_rows, arm=ARM_FINAL, k=k, manifest_by_id=manifest_by_id
    )
    return build_paired_eval_report(
        manifest_rows=manifest_rows,
        sft_rates=sft_rates,
        final_rates=final_rates,
        k=k,
        sft_detail_rows=sft_detail_rows,
        final_detail_rows=final_detail_rows,
        **kwargs,
    )


def write_paired_eval_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _cli(argv: Sequence[str] | None = None) -> int:
    """Executable analyzer CLI for CUDA/Dev compact evidence assembly."""

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Amendment A4 paired checkpoint analyzer (CPU). "
            "Builds family-clustered bootstrap report from free-rollout detail JSONL."
        )
    )
    parser.add_argument(
        "--recovery-manifest",
        required=True,
        type=Path,
        help="Frozen recovery panel JSONL (unique tasks + exposure/cluster metadata).",
    )
    parser.add_argument(
        "--sft-detail",
        required=True,
        type=Path,
        help="Arm A free_rollout_detail.jsonl (SFT start).",
    )
    parser.add_argument(
        "--final-detail",
        required=True,
        type=Path,
        help="Arm B free_rollout_detail.jsonl (T4-R2 final).",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output paired_eval_report.json")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_N)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Deterministic bootstrap RNG seed only (not free_rollout_eval sampling seed).",
    )
    parser.add_argument("--sft-checkpoint-name", default="merged_4b_ckpt720")
    parser.add_argument("--sft-checkpoint-path", default=None)
    parser.add_argument(
        "--final-checkpoint-sha256",
        default="ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98",
    )
    parser.add_argument("--final-checkpoint-path", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = load_recovery_manifest(args.recovery_manifest)
    sft_detail = _read_jsonl(args.sft_detail)
    final_detail = _read_jsonl(args.final_detail)
    report = build_paired_eval_report_from_detail(
        manifest_rows=manifest,
        sft_detail_rows=sft_detail,
        final_detail_rows=final_detail,
        k=args.k,
        n_bootstrap=args.n_bootstrap,
        alpha=args.alpha,
        seed=args.bootstrap_seed,
        sft_checkpoint={
            "name": args.sft_checkpoint_name,
            "path": args.sft_checkpoint_path,
        },
        final_checkpoint={
            "sha256": args.final_checkpoint_sha256,
            "path": args.final_checkpoint_path,
        },
        rollout_contract={
            "k": args.k,
            "pairing": "identical_task_panel_and_runtime_contract",
            "bootstrap_seed": args.bootstrap_seed,
            "free_rollout_rng_seed_consumed": False,
        },
    )
    write_paired_eval_report(args.out, report)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "overall_gate_passed": report["overall_gate_passed"],
                "primary_passed": report["primary_efficacy_gate"]["passed"],
                "safety_passed": report["safety_quality_gate"]["passed"],
                "primary_ci_lower": report["primary_efficacy_gate"]["ci_lower"],
                "primary_point": report["primary_efficacy_gate"]["point_estimate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["overall_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "ARM_FINAL",
    "ARM_SFT",
    "CANARY_PANEL",
    "DEFAULT_ALPHA",
    "DEFAULT_BOOTSTRAP_N",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_K",
    "EXPECTED_T4R2_UNIQUE_CANARY",
    "EXPECTED_T4R2_UNIQUE_CORE",
    "PAIRED_EVAL_REPORT_VERSION",
    "PRIMARY_GATE_METHOD",
    "PRIMARY_PANEL",
    "RECOVERY_MANIFEST_VERSION",
    "REPORT_TYPE",
    "SAFETY_FINAL_INCREASE_MAX",
    "SAFETY_FORMAT_FAILURE_MAX",
    "SAFETY_HARD_VIOLATION_MAX",
    "PairedEvalError",
    "aggregate_detail_rows_to_task_rates",
    "build_paired_eval_report",
    "build_paired_eval_report_from_detail",
    "compute_task_paired_deltas",
    "evaluate_primary_superiority_gate",
    "evaluate_safety_quality_gate",
    "family_clustered_bootstrap_ci",
    "freeze_recovery_manifest_from_selection_audit",
    "load_recovery_manifest",
    "resolve_cluster_id",
    "safety_quality_observables",
    "summarize_recovery_manifest",
    "validate_paired_task_alignment",
    "validate_recovery_manifest",
    "write_paired_eval_report",
    "write_recovery_manifest",
]
