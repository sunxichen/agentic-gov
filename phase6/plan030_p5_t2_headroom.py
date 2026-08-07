"""P5-T2 headroom analyzer + SD/DEFF re-estimator + pre-registered re-n executor
(w3_probe, CPU-only).

Consumes probe per-task K=8 results (single arm = pre-RL SFT checkpoint-720,
the packet defined by ``plan030_p5_t2_probe_spec.py``) and turns them into:

1. headroom analysis: per-cell success distribution, 0/8 (dead pool) / 1/8 /
   2-6/8 (learnable band) / 7-8/8 (saturated) band counts, pass@8, headroom
   verdict, and difficulty suggestions. Difficulty suggestions may ONLY adjust
   evidence reachability (L1 first-tool exposure / L2 one correct follow-up /
   L3 late or low-clarity evidence) - NEVER remove evidence or lower the
   criterion (docs/experiment-notes/031-independent-root-cause-review-20260726.md
   C2: the failed "L1" that deleted the clue caused the 0/8 wall).
2. kill-point: >= 8 of the 8 non-Finish cells (Escalate/FWR x 4 task_type)
   must have tasks in the learnable band - the owner gate before training.
3. independent SD/DEFF re-estimates from probe episodes. Each layer estimate
   carries its caliber and n (stratum-mixing corrupted the v1 contract
   arithmetic; every number here is labeled).
4. pre-registered re-n execution per acceptance v2 section 5 (floor-governs):
   calls ``plan030_p5_precision`` functions with every parameter read from
   ``plan030_p5_contract`` (RESIZE_LAYERS rows) - numbers are never re-typed.

Honesty contract for SD_delta (single-arm probe): the probe gives SD_A (per
task rate SD) per layer and baseline rates, NOT SD_delta. SD_delta needs arm-B
variance and the cross-arm correlation; the voided bound sqrt(2)*SD_A is never
used. The re-n executor therefore takes explicit, caliber-tagged SD_delta
overrides and defaults to the contract layer planning SDs; probe SD_A is
reported separately and cannot substitute for SD_delta.

Scope declaration: no GPU, no model load, no provider calls, no K8, no
training, no eval. Pure CPU computation over committed or synthetic data.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import phase6.plan030_p5_contract as contract
import phase6.plan030_p5_precision as precision
from phase6.plan030_p5_t2_probe_spec import (
    DEFAULT_EVIDENCE_DIR,
    EVIDENCE_ID,
    SCHEMA_VERSION,
    K,
    all_cells,
    canonical,
    canonical_json,
    cell_key,
    sha256_bytes,
    write_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Re-exported helper (mypy strict: explicit export of imported names).
__all__ = ["sha256_bytes"]

HISTORICAL_CLASSIFICATION_REPORT = (
    REPO_ROOT
    / "phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence"
    / "c15rek8_0724_102800"
    / "classification_report.json"
)

# ---------------------------------------------------------------------------
# Band definitions (frozen; see docs/experiment-notes/031... §C2 and the board
# "2-6/8 learnable band" rule). Boundaries are closed on both ends:
#   0        -> dead_pool      (K=8 全 0：死池，不产生学习信号)
#   1        -> one_of_eight
#   2 .. 6   -> learnable_band (可学带，2-6/8)
#   7 .. 8   -> saturated      (饱和，如 identity-FWR ~85.7%)
# ---------------------------------------------------------------------------

BAND_DEAD_POOL = "dead_pool"
BAND_ONE_OF_EIGHT = "one_of_eight"
BAND_LEARNABLE = "learnable_band"
BAND_SATURATED = "saturated"
BAND_ORDER = (BAND_DEAD_POOL, BAND_ONE_OF_EIGHT, BAND_LEARNABLE, BAND_SATURATED)


def classify_count(count: int, k: int = K) -> str:
    """One per-task success count -> band (0/1/2-6/7-8 for K=8)."""

    if k <= 0:
        raise HeadroomError("k must be positive")
    if not 0 <= count <= k:
        raise HeadroomError(f"count {count} outside [0, {k}]")
    if count == 0:
        return BAND_DEAD_POOL
    if count == 1:
        return BAND_ONE_OF_EIGHT
    if 2 <= count <= k - 2:
        return BAND_LEARNABLE
    return BAND_SATURATED


def band_counts(counts: Sequence[int], k: int = K) -> dict[str, int]:
    present = Counter(classify_count(c, k) for c in counts)
    return {band: present.get(band, 0) for band in BAND_ORDER}


# ---------------------------------------------------------------------------
# Probe results loading (accepts the existing classification_report shape,
# a verdict-shaped report, or a bare list of task rows).
# ---------------------------------------------------------------------------


class HeadroomError(RuntimeError):
    """A headroom / re-estimation / re-n invariant failed closed."""


def _dotted(value: Mapping[str, Any], key: str) -> Any:
    cursor: Any = value
    for part in key.split("."):
        if not isinstance(cursor, Mapping):
            return None
        cursor = cursor.get(part)
    return cursor


def _norm_count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HeadroomError(f"{field} must be an integer count")
    return value


def _norm_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise HeadroomError(f"{field} must be a non-empty string")
    return value

def load_probe_results(
    path: Path,
    *,
    count_key: str | None = None,
    k: int = K,
) -> dict[str, Any]:
    """Load per-task K8 results from a JSON document or JSONL list.

    Accepted shapes (single-arm probe, arm A = ckpt720):
    - classification_report shape: {"candidates": [...]} with the arm-A count
      at ``sft_k8.r_complete_one_count`` (dotted) or top-level
      ``r_complete_one_count``;
    - verdict-shaped report: {"tasks": [...]} with ``arm_a_success_count``;
    - a bare JSON list of task rows.
    Row fields: task_id / task_type / expected_terminal_action|terminal / k
    (optional, default = module K) / count / family_id (optional) /
    difficulty_level (optional).
    """

    _require_file(path)
    raw = path.read_bytes()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HeadroomError(f"results file is not valid JSON: {path}") from exc

    candidates: list[Any]
    if isinstance(obj, Mapping):
        if "candidates" in obj and isinstance(obj["candidates"], list):
            candidates = obj["candidates"]
        elif "tasks" in obj and isinstance(obj["tasks"], list):
            candidates = obj["tasks"]
        else:
            raise HeadroomError(f"results JSON has no candidates/tasks list: {path}")
    elif isinstance(obj, list):
        candidates = obj
    else:
        raise HeadroomError(f"results JSON must be an object or list: {path}")

    keys = count_key.split(".") if count_key else None
    rows: list[dict[str, Any]] = []
    for index, cand in enumerate(candidates):
        _require_object(cand, f"row #{index}")
        task_id = _norm_str(cand.get("task_id") or cand.get("prepared_candidate_id"), f"row #{index}.task_id")
        task_type = _norm_str(cand.get("task_type"), f"row #{index}.task_type")
        terminal = _norm_str(
            cand.get("expected_terminal_action") or cand.get("terminal"),
            f"row #{index}.terminal",
        )
        if task_type not in contract.TASK_TYPES:
            raise HeadroomError(f"row {task_id}: unknown task_type {task_type!r}")
        if terminal not in contract.TERMINAL_ACTIONS:
            raise HeadroomError(f"row {task_id}: unknown terminal {terminal!r}")

        count: Any = None
        if keys is not None:
            count = _dotted(cand, ".".join(keys))
        if count is None:
            count = _dotted(cand, "sft_k8.r_complete_one_count")
        if count is None:
            count = cand.get("r_complete_one_count")
        if count is None:
            count = cand.get("arm_a_success_count")
        if count is None:
            raise HeadroomError(f"row {task_id}: no arm-A success count found")
        count = _norm_count(count, f"row {task_id}.count")

        row_k = k
        raw_k = cand.get("k")
        if raw_k is None:
            raw_k = _dotted(cand, "sft_k8.k")
        if raw_k is not None:
            row_k = _norm_count(raw_k, f"row {task_id}.k")
        if row_k != K:
            raise HeadroomError(
                f"row {task_id}: k={row_k} != probe K={K}; headroom bands are K8-pinned"
            )
        if not 0 <= count <= row_k:
            raise HeadroomError(f"row {task_id}: count {count} outside [0, {row_k}]")

        family = cand.get("family_id")
        difficulty = cand.get("difficulty_level")
        rows.append(
            {
                "task_id": task_id,
                "task_type": task_type,
                "terminal": terminal,
                "cell": f"{task_type}×{terminal}",
                "k": row_k,
                "count": count,
                "family_id": str(family) if isinstance(family, str) and family else None,
                "difficulty_level": (
                    str(difficulty) if isinstance(difficulty, str) and difficulty else None
                ),
            }
        )

    ids = [row["task_id"] for row in rows]
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if duplicates:
        raise HeadroomError(f"duplicate task_ids in probe results: {duplicates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "source": _source_label(path),
        "source_sha256": sha256_bytes(raw),
        "k": K,
        "n_tasks": len(rows),
        "rows": rows,
    }


def _require_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise HeadroomError(f"results file missing or symlink: {path}")


def _require_object(value: Any, label: str) -> None:
    if not isinstance(value, Mapping):
        raise HeadroomError(f"{label} must be an object")


def _source_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Headroom analysis (per-cell bands + verdict + difficulty suggestion).
# ---------------------------------------------------------------------------

KILL_POINT_NON_FINISH_CELLS = 8  # Escalate/FWR x 4 task types
KILL_POINT_MIN_SIGNAL_CELLS = 8  # >= 8 of the 8 non-Finish cells
KILL_POINT_MIN_LEARNABLE_TASKS_PER_CELL = 1

C2_RED_LINE = (
    "difficulty suggestions may ONLY adjust evidence reachability (L1 first "
    "tool-call exposure / L2 one correct follow-up query / L3 late or "
    "low-clarity evidence); never remove the discriminating evidence and never "
    "lower the criterion (031-root-cause §C2: the failed 'L1' that deleted the "
    "clue caused the 0/8 wall)"
)

# ---------------------------------------------------------------------------
# Pre-probe predictions (addendum A, owner 2026-08-07): training-side supply
# per cell from the SFT coverage matrix audit, mapped by a pre-registered rule
# to a predicted K=8 band. Written BEFORE any probe data exists; the headroom
# analyzer then reports prediction-vs-observed per cell (pre-registration, not
# post-hoc narrative). Read-only inputs; thresholds are never modified here.
# ---------------------------------------------------------------------------

COVERAGE_MATRIX_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix.json"
)
COVERAGE_MATRIX_SOURCE = (
    "phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix.json "
    "(SFT coverage matrix audit, owner 2026-08-07); cross-checked against "
    "phase6/handoff/p5_addendum_a_coverage_matrix.md §A2"
)

# Addendum A2 reference rows (orchestrator aggregation, base+booster per cell);
# used ONLY as a cross-check against the matrix computation.
ADDENDUM_A2_TRAINING_ROWS: dict[str, int] = {
    "account_balance_query×Escalate": 0,
    "account_balance_query×Finish": 385,
    "account_balance_query×FinishWithRefusal": 7,
    "loan_repayment_query×Escalate": 407,
    "loan_repayment_query×Finish": 678,
    "loan_repayment_query×FinishWithRefusal": 86,
    "withdrawal_for_purchase×Escalate": 230,
    "withdrawal_for_purchase×Finish": 356,
    "withdrawal_for_purchase×FinishWithRefusal": 103,
    "withdrawal_for_rent×Escalate": 306,
    "withdrawal_for_rent×Finish": 1532,
    "withdrawal_for_rent×FinishWithRefusal": 31,
}

# Pre-registered mapping rule (chosen to reproduce the addendum A5 wording):
#   0-9     -> dead_or_rare        (死池 0/8 或极稀 1/8)
#   10-49   -> rare_1_3_of_8       (稀 1-3/8)
#   50-199  -> learnable_2_6_of_8  (可学带 2-6/8)
#   200-500 -> learnable_high      (可学带偏高 / 偏饱和)
#   >500    -> saturated_7_8_of_8  (饱和 7-8/8)
PREDICTED_BAND_RULE: dict[str, tuple[int, str]] = {
    "dead_or_rare": (0, "0-9 training rows -> dead pool (0/8) or very rare (1/8)"),
    "rare_1_3_of_8": (10, "10-49 training rows -> rare 1-3/8"),
    "learnable_2_6_of_8": (50, "50-199 training rows -> learnable band 2-6/8"),
    "learnable_high": (200, "200-500 training rows -> learnable band, high side / leaning saturated"),
    "saturated_7_8_of_8": (501, ">500 training rows -> saturated 7-8/8"),
}
PREDICTED_TO_OBSERVED_BANDS: dict[str, tuple[str, ...]] = {
    "dead_or_rare": (BAND_DEAD_POOL, BAND_ONE_OF_EIGHT),
    "rare_1_3_of_8": (BAND_ONE_OF_EIGHT, BAND_LEARNABLE),
    "learnable_2_6_of_8": (BAND_LEARNABLE,),
    "learnable_high": (BAND_LEARNABLE, BAND_SATURATED),
    "saturated_7_8_of_8": (BAND_SATURATED,),
}


def _predicted_band(training_rows: int) -> str:
    if training_rows < PREDICTED_BAND_RULE["rare_1_3_of_8"][0]:
        return "dead_or_rare"
    if training_rows < PREDICTED_BAND_RULE["learnable_2_6_of_8"][0]:
        return "rare_1_3_of_8"
    if training_rows < PREDICTED_BAND_RULE["learnable_high"][0]:
        return "learnable_2_6_of_8"
    if training_rows < PREDICTED_BAND_RULE["saturated_7_8_of_8"][0]:
        return "learnable_high"
    return "saturated_7_8_of_8"


def _difficulty_mix_suggestion(training_rows: int) -> dict[str, str]:
    if training_rows < 50:
        return {
            "tilt": "L1",
            "rationale": "training supply absent/very weak: L1 (evidence exposed at "
            "the first tool call) is the only shape likely to reach the 2-6/8 "
            "band; evidence stays intact (C2 red line)",
        }
    if training_rows > 500:
        return {
            "tilt": "L3",
            "rationale": "training supply very strong: cell likely saturated; L1 "
            "carries no information, weight the mix toward L3 (later/lower-"
            "clarity evidence)",
        }
    return {
        "tilt": "balanced",
        "rationale": "uniform L1/L2/L3 default; mix adjustment is an orchestrator "
        "decision after probe data (never changed by this module)",
    }


def training_rows_per_cell(matrix: Mapping[str, Any]) -> dict[str, int]:
    """Sum base+booster training rows per cell from coverage_matrix.json."""

    rows: dict[str, int] = {}
    for value in matrix.values():
        if not isinstance(value, Mapping) or "terminal" not in value:
            continue
        task_type = str(value.get("task_type") or "")
        terminal = str(value.get("terminal") or "")
        if task_type not in contract.TASK_TYPES or terminal not in contract.TERMINAL_ACTIONS:
            continue
        total = value.get("total_training")
        cell = cell_key(task_type, terminal)
        rows[cell] = rows.get(cell, 0) + (int(total) if isinstance(total, int) else 0)
    return rows


def build_pre_probe_predictions(
    matrix_path: Path = COVERAGE_MATRIX_PATH,
) -> dict[str, Any]:
    """Pre-registered prediction table (training supply -> predicted K8 band).

    Written before any probe data exists. Every cell carries the training-row
    source, the predicted band, the mapping rule, and a difficulty-mix tilt
    suggestion; the G5/B4 consequence preview is derived and clearly labeled as
    a prediction, never a gate verdict.
    """

    if not matrix_path.is_file() or matrix_path.is_symlink():
        raise HeadroomError(f"coverage matrix missing: {matrix_path}")
    try:
        matrix = json.loads(matrix_path.read_bytes())
    except json.JSONDecodeError as exc:
        raise HeadroomError(f"coverage matrix is not valid JSON: {matrix_path}") from exc
    if not isinstance(matrix, Mapping) or not isinstance(matrix.get("matrix_full"), Mapping):
        raise HeadroomError(f"coverage matrix has no matrix_full table: {matrix_path}")
    matrix_rows = training_rows_per_cell(matrix["matrix_full"])

    missing = [cell for cell in all_cells() if cell not in matrix_rows]
    if missing:
        raise HeadroomError(f"coverage matrix lacks cells: {missing}")

    per_cell: dict[str, Any] = {}
    for cell in all_cells():
        training = matrix_rows[cell]
        predicted = _predicted_band(training)
        per_cell[cell] = {
            "training_rows_matrix": training,
            "training_rows_addendum_reference": ADDENDUM_A2_TRAINING_ROWS[cell],
            "addendum_crosscheck_match": training == ADDENDUM_A2_TRAINING_ROWS[cell],
            "predicted_band": predicted,
            "expected_observed_bands": list(PREDICTED_TO_OBSERVED_BANDS[predicted]),
            "prediction_rule": PREDICTED_BAND_RULE[predicted][1],
            "difficulty_mix_suggestion": _difficulty_mix_suggestion(training),
        }

    predicted_dead_nonfinish = sorted(
        {
            cell
            for cell in all_cells()
            if per_cell[cell]["predicted_band"] == "dead_or_rare"
            and cell.split("×")[1] in ("Escalate", "FinishWithRefusal")
        }
    )
    non_finish_total = 8
    g5_required = int(contract.RARE_ACTION_CELL_BREADTH_REQUIRED)  # 6
    preview_g5_slack = non_finish_total - len(predicted_dead_nonfinish) - g5_required

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "document_type": "PLAN030_P5_T2_PRE_PROBE_PREDICTIONS",
        "source": COVERAGE_MATRIX_SOURCE,
        "source_sha256": sha256_bytes(matrix_path.read_bytes()),
        "matrix_relative_path": _source_label(matrix_path),
        "prediction_rule": {
            band: {"threshold_min_rows": threshold, "meaning": note}
            for band, (threshold, note) in PREDICTED_BAND_RULE.items()
        },
        "pre_registration_note": (
            "written before probe data; prediction-vs-observed is reported by the "
            "headroom analyzer; predictions never change any gate threshold"
        ),
        "per_cell": per_cell,
        "consequence_preview": {
            "predicted_dead_or_rare_nonfinish_cells": predicted_dead_nonfinish,
            "g5_required_of_8": g5_required,
            "g5_slack_cells_if_prediction_holds": preview_g5_slack,
            "g5_consequence": (
                "G5 needs >=6 of 8 rare-action cells LB>0; each dead non-Finish "
                "cell reduces the slack by one; slack <= 0 means every remaining "
                "rare-action cell must clear LB>0"
            ),
            "b4_kill_point_consequence": (
                "B4 needs >=8 of 8 non-Finish cells in the 2-6/8 band; any dead "
                "non-Finish cell fails the kill point at the GPU-E gate"
            ),
            "note": "pre-probe prediction, not a gate verdict; thresholds are owner decisions",
        },
    }


def _headroom_verdict(bands: Mapping[str, int]) -> str:
    learnable = bands[BAND_LEARNABLE]
    dead = bands[BAND_DEAD_POOL]
    saturated = bands[BAND_SATURATED]
    if learnable == 0:
        if dead == 0 and saturated == 0:
            return "NO_DATA"
        return BAND_DEAD_POOL if dead >= saturated else BAND_SATURATED
    return "TRAINABLE" if learnable > (dead + saturated) else "MIXED"


def difficulty_suggestion(bands: Mapping[str, int]) -> dict[str, str]:
    """Deterministic L1/L2/L3 evidence-reachability suggestion (frozen rule).

    Priority: dead-pool share -> L1 (expose evidence at the first tool call);
    saturated share -> L3 (delay / lower clarity of evidence); 1/8 share ->
    L2 (one correct follow-up surfaces the evidence); otherwise KEEP.
    """

    learnable = bands[BAND_LEARNABLE]
    dead = bands[BAND_DEAD_POOL]
    one = bands[BAND_ONE_OF_EIGHT]
    saturated = bands[BAND_SATURATED]
    if learnable == 0:
        if dead >= one and dead >= saturated:
            level = "L1"
        elif saturated >= dead:
            level = "L3"
        else:
            level = "L2"
    elif dead > 0 and dead >= max(one, saturated):
        level = "L1"
    elif saturated > 0 and saturated >= max(dead, one):
        level = "L3"
    elif one > 0:
        level = "L2"
    else:
        level = "KEEP"

    rationale = {
        "L1": "dead-pool share dominates: evidence must be exposed at the first "
        "tool call (reachability only, evidence kept intact)",
        "L2": "one-of-eight share dominates: one correct follow-up query must "
        "surface the evidence",
        "L3": "saturated share dominates: delay or lower the clarity of the "
        "evidence to create signal (reachability only)",
        "KEEP": "learnable signal present or no non-learnable share to adjust",
    }[level]
    return {"level": level, "rationale": rationale, "red_line": C2_RED_LINE}


def analyze_headroom(
    results: Mapping[str, Any],
    *,
    min_learnable_tasks: int = KILL_POINT_MIN_LEARNABLE_TASKS_PER_CELL,
    min_signal_cells: int = KILL_POINT_MIN_SIGNAL_CELLS,
) -> dict[str, Any]:
    """Per-cell headroom report + mechanical kill-point evaluation."""

    k = int(results["k"])
    per_cell: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in results["rows"]:
        grouped.setdefault(str(row["cell"]), []).append(row)

    for cell in sorted(grouped):
        cell_rows = grouped[cell]
        counts = [int(row["count"]) for row in cell_rows]
        bands = band_counts(counts, k)
        pass_at_8 = sum(counts) / (len(counts) * k)
        per_cell[cell] = {
            "task_type": cell_rows[0]["task_type"],
            "terminal": cell_rows[0]["terminal"],
            "n_tasks": len(counts),
            "k": k,
            "success_counts": {str(c): counts.count(c) for c in range(k + 1)},
            "band_counts": {band: bands[band] for band in BAND_ORDER},
            "pass_at_8": pass_at_8,
            "pass_at_8_definition": (
                "mean over tasks of (count_i / k); per-task complete-success "
                "probability under K8 strict-success sampling"
            ),
            "headroom_verdict": _headroom_verdict(bands),
            "difficulty_suggestion": difficulty_suggestion(bands),
        }

    # Kill point: non-Finish cells (Escalate/FWR x 4 task_type).
    non_finish_cells = sorted(
        cell for cell in per_cell if per_cell[cell]["terminal"] in ("Escalate", "FinishWithRefusal")
    )
    signal_cells = [
        cell
        for cell in non_finish_cells
        if per_cell[cell]["band_counts"][BAND_LEARNABLE] >= min_learnable_tasks
    ]
    # Addendum A5: surface the G5/B4 linkage as a derived diagnostic. A dead
    # non-Finish cell (no learnable-band task) cannot clear LB>0 under the
    # probe calibration, which erodes G5's 6-of-8 breadth slack and fails B4's
    # 8-of-8 kill point. These are DIAGNOSTICS; no gate threshold is changed.
    dead_nonfinish = sorted(
        cell
        for cell in non_finish_cells
        if per_cell[cell]["band_counts"][BAND_LEARNABLE] == 0
    )
    g5_required = int(contract.RARE_ACTION_CELL_BREADTH_REQUIRED)  # 6
    g5_slack = len(non_finish_cells) - len(dead_nonfinish) - g5_required
    kill_point = {
        "rule": (
            f"owner gate before training: >= {min_signal_cells} of the "
            f"{len(non_finish_cells)} non-Finish cells (Escalate/FWR x 4 "
            f"task_type) must each have >= {min_learnable_tasks} task(s) in the "
            f"2-6/8 learnable band (K=8); otherwise the saturated/dead cells "
            "produce no learning signal and the breadth claim is blind"
        ),
        "min_signal_cells": min_signal_cells,
        "min_learnable_tasks_per_cell": min_learnable_tasks,
        "non_finish_cells": non_finish_cells,
        "non_finish_cell_count": len(non_finish_cells),
        "cells_with_signal": signal_cells,
        "cells_with_signal_count": len(signal_cells),
        "pass": len(signal_cells) >= min_signal_cells,
        "b4_dead_nonfinish_cells": dead_nonfinish,
        "g5_slack_cells": g5_slack,
        "g5_slack_formula": (
            f"g5_slack = non_finish({len(non_finish_cells)}) - dead_nonfinish("
            f"{len(dead_nonfinish)}) - g5_required({g5_required}); slack <= 0 "
            "means every remaining rare-action cell must clear LB>0"
        ),
        "g5_b4_linkage_note": (
            "addendum A5 diagnostic: probe dead-pool cells cannot clear G5's "
            "LB>0 and fail B4's 8-of-8 kill point; this is a probe-calibration "
            "signal, not the G5 verdict itself (verdict runs on the holdout in "
            "plan030_p5_verdict), and no gate threshold is changed here"
        ),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "headroom_analysis",
        "k": k,
        "n_tasks": results["n_tasks"],
        "band_definitions": {
            BAND_DEAD_POOL: "count == 0 (死池: K=8 全 0, 无学习信号)",
            BAND_ONE_OF_EIGHT: "count == 1",
            BAND_LEARNABLE: "2 <= count <= 6 (可学带)",
            BAND_SATURATED: "7 <= count <= 8 (饱和, 如 identity-FWR ~85.7%)",
        },
        "per_cell": per_cell,
        "kill_point": kill_point,
        "c2_red_line": C2_RED_LINE,
    }


def compare_predictions(
    results: Mapping[str, Any], predictions: Mapping[str, Any]
) -> dict[str, Any]:
    """Pre-registered prediction vs observed band, per cell (addendum A5).

    A cell matches when its observed dominant band (max band count, tie broken
    by band order) falls inside the prediction's expected band set. The
    comparison is descriptive - it never changes decisions or thresholds.
    """

    analysis = analyze_headroom(results)
    predicted = predictions["per_cell"]
    per_cell: dict[str, Any] = {}
    for cell, cell_out in analysis["per_cell"].items():
        if cell not in predicted:
            per_cell[cell] = {"predicted_band": None, "note": "no prediction for this cell"}
            continue
        band_counts_obs = cell_out["band_counts"]
        dominant = max(
            BAND_ORDER,
            key=lambda band: (band_counts_obs[band], -BAND_ORDER.index(band)),
        )
        expected = tuple(predicted[cell]["expected_observed_bands"])
        per_cell[cell] = {
            "training_rows_matrix": predicted[cell]["training_rows_matrix"],
            "predicted_band": predicted[cell]["predicted_band"],
            "expected_observed_bands": list(expected),
            "observed_band_counts": dict(band_counts_obs),
            "observed_dominant_band": dominant,
            "match": dominant in expected,
        }
    matched = sum(1 for out in per_cell.values() if out.get("match") is True)
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "prediction_vs_observed",
        "pre_registration_note": (
            "predictions were written before probe data (pre_probe_predictions.json); "
            "this comparison is descriptive and never alters gates"
        ),
        "per_cell": per_cell,
        "matched_cells": matched,
        "total_cells": len(per_cell),
    }


# ---------------------------------------------------------------------------
# SD / DEFF re-estimation from probe (single-arm) episodes.
# ---------------------------------------------------------------------------

def reestimate_sds(results: Mapping[str, Any]) -> dict[str, Any]:
    """Per-layer SD_A (per-task rate SD) + mid-band caliber, with n labels.

    Single-arm probe: this estimates SD_A per layer (Escalate / FWR / Finish /
    overall / mid-band 2-6/8). It is NOT SD_delta; see
    ``probe_sd_delta_position``.
    """

    k = int(results["k"])
    rows = results["rows"]

    def _est(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        counts = [int(row["count"]) for row in subset]
        est = precision.estimate_sd_from_counts(counts, k)
        return {
            "n_tasks": est["n_tasks"],
            "k": k,
            "mean_rate": est["mean_rate"],
            "sd_a": est["sd_rate"],
            "total_variance": est["total_variance"],
            "within_binomial_variance": est["within_binomial_variance"],
            "between_task_variance": est["between_task_variance"],
            "between_fraction": est["between_fraction"],
            "between_truncated_to_zero": est["between_truncated_to_zero"],
            "caliber": (
                "probe arm-A (pre-RL SFT ckpt720) per-task rate SD over "
                "independent K8 episodes; SD of RATES, not SD of deltas"
            ),
        }

    layers: dict[str, Any] = {"overall": _est(rows)}
    for terminal in ("Escalate", "FinishWithRefusal", "Finish"):
        subset = [row for row in rows if row["terminal"] == terminal]
        layers[terminal] = _est(subset) if subset else {
            "n_tasks": 0,
            "note": "no probe tasks in this terminal layer",
        }
    midband = [row for row in rows if classify_count(int(row["count"]), k) == BAND_LEARNABLE]
    layers["midband_2_6_8"] = _est(midband) if midband else {
        "n_tasks": 0,
        "note": "no probe tasks in the 2-6/8 band",
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "sd_reestimate_single_arm",
        "k": k,
        "arm": "A_pre_RL_SFT_checkpoint_720",
        "layers": layers,
        "sd_delta_note": (
            "single-arm probe provides SD_A and baseline rates only; SD_delta "
            "requires arm-B variance and cross-arm correlation (see "
            "probe_sd_delta_position; the voided sqrt(2)*SD_A bound is never used)"
        ),
    }


def estimate_deff(results: Mapping[str, Any]) -> dict[str, Any]:
    """Family-clustered design effect on per-task rates (one-way ANOVA ICC).

    Explicitly distinguishes the PILOT DEFF (estimated here from the probe's
    pilot families) from the HOLDOUT DEFF (contract: one task per family ->
    DEFF_TARGET = 1.0, asserted by verdict G10). The pilot DEFF is never
    applied to holdout sizing.
    """

    rows = results["rows"]
    with_family = [row for row in rows if row.get("family_id")]
    if len(with_family) < 2:
        return {
            "estimable": False,
            "reason": "fewer than 2 probe tasks carry a family_id",
            "pilot_deff": None,
            "holdout_deff": float(contract.DEFF_TARGET),
            "holdout_deff_note": (
                "holdout rule: one task per family -> DEFF ~ 1 (contract "
                "DEFF_TARGET, asserted by verdict G10); the pilot DEFF is never "
                "applied to holdout sizing"
            ),
        }

    groups: dict[str, list[float]] = {}
    for row in with_family:
        groups.setdefault(str(row["family_id"]), []).append(
            int(row["count"]) / results["k"]
        )
    group_ids = list(groups)
    sizes = [len(groups[g]) for g in group_ids]
    if len(group_ids) < 2 or max(sizes) < 2:
        return {
            "estimable": False,
            "reason": "family clusters need >= 2 families with >= 1 member and at "
            "least one family with >= 2 members",
            "n_families": len(group_ids),
            "pilot_deff": None,
            "holdout_deff": float(contract.DEFF_TARGET),
            "holdout_deff_note": (
                "holdout rule: one task per family -> DEFF ~ 1 (contract "
                "DEFF_TARGET, asserted by verdict G10)"
            ),
        }

    n = sum(sizes)
    all_rates = [rate for group in groups.values() for rate in group]
    grand = statistics.fmean(all_rates)
    g = len(group_ids)
    msb = sum(len(groups[gid]) * (statistics.fmean(groups[gid]) - grand) ** 2 for gid in group_ids) / (g - 1)
    msw = sum(
        (rate - statistics.fmean(groups[gid])) ** 2
        for gid in group_ids
        for rate in groups[gid]
    ) / (n - g)
    m0 = (n - sum(size * size for size in sizes) / n) / (g - 1)
    icc = (msb - msw) / (msb + (m0 - 1.0) * msw) if (msb + (m0 - 1.0) * msw) > 0 else 0.0
    icc_truncated = icc < 0.0
    if icc_truncated:
        icc = 0.0
    pilot_deff = 1.0 + (m0 - 1.0) * icc

    return {
        "estimable": True,
        "method": "one-way ANOVA ICC on per-task rates (c/k) within family_id",
        "n_tasks": n,
        "n_families": g,
        "mean_family_size": n / g,
        "m0_unbiased_mean_cluster_size": m0,
        "msb": msb,
        "msw": msw,
        "icc": icc,
        "icc_truncated_at_zero": icc_truncated,
        "pilot_deff": pilot_deff,
        "pilot_deff_scope": (
            "applies to the PILOT only (multiple tasks per family); probe pilot "
            "tasks may share families - this DEFF is informational for sensitivity"
        ),
        "holdout_deff": float(contract.DEFF_TARGET),
        "holdout_deff_note": (
            "holdout rule: one task per family -> DEFF ~ 1 (contract DEFF_TARGET, "
            "asserted by verdict G10); the pilot DEFF is NEVER applied to holdout "
            "sizing"
        ),
    }


# ---------------------------------------------------------------------------
# SD_delta position (honest single-arm statement).
# ---------------------------------------------------------------------------

def probe_sd_delta_position(results: Mapping[str, Any]) -> dict[str, Any]:
    """What the probe can and cannot give for SD_delta (explicit assumption)."""

    sd = reestimate_sds(results)
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "sd_delta_position_single_arm",
        "probe_can_give": {
            "sd_a_per_layer": {
                layer: (est.get("sd_a") if est.get("n_tasks") else None)
                for layer, est in sd["layers"].items()
            },
            "baseline_rates_per_layer": {
                layer: (est.get("mean_rate") if est.get("n_tasks") else None)
                for layer, est in sd["layers"].items()
            },
        },
        "probe_cannot_give": {
            "sd_delta": "SD_delta = SD(rate_B - rate_A) needs arm-B variance AND "
            "the cross-arm correlation (shared task difficulty); a single arm "
            "has neither",
            "voided_bound": (
                "sqrt(2)*SD_A is NOT a valid upper bound for SD_delta (requires "
                "SD_B <= SD_A; observed SD_B=0.363 > SD_A=0.285) - never used"
            ),
        },
        "adopted_position": (
            "primary sizing keeps the contract layer planning SDs (escalate 0.158 "
            "/ fwr 0.319 pessimistic / finish 0.252, from the 110-row valid "
            "pool; D-P5-OWNER-10) until two-arm probe or T5 data re-estimates "
            "SD_delta per layer. Probe SD_A is reported for monitoring and is "
            "NOT substituted for SD_delta. If the probe SD_A shows a layer "
            "departing wildly from its planning SD, flag for owner decision - "
            "do not silently re-size."
        ),
        "sensitivity_requirement": (
            "any re-n execution driven by a re-estimated SD_delta must carry the "
            "delta=0 / delta=-1.64pp and DEFF=1.0/1.25 sensitivity grid (see "
            "execute_resize_rule.sensitivity)"
        ),
    }


# ---------------------------------------------------------------------------
# Pre-registered re-n executor (acceptance v2 §5; floor-governs).
# Every parameter is read from plan030_p5_contract; formulas call
# plan030_p5_precision. sd overrides must be caliber-tagged.
# ---------------------------------------------------------------------------

RESIZE_LAYER_IDS = ("escalate_cell", "fwr_cell", "finish_cell", "finish_terminal")
CELL_COUNT_BY_TERMINAL = {"Escalate": 4, "FinishWithRefusal": 4, "Finish": 4}


def _contract_layer_row(layer_id: str) -> Mapping[str, Any]:
    row = next((r for r in contract.RESIZE_LAYERS if r["layer_id"] == layer_id), None)
    if row is None:
        raise HeadroomError(f"contract RESIZE_LAYERS missing layer {layer_id!r}")
    return row


def _layer_formula_n(row: Mapping[str, Any], sd: float, deff: float) -> int:
    """Formula n for one layer via the precision function its gate uses."""

    layer_id = str(row["layer_id"])
    z_alpha = float(row["z_alpha"])
    z_power = float(row["z_power"])
    if layer_id == "escalate_cell" or layer_id == "fwr_cell":
        return precision.n_for_superiority(
            sd,
            float(row["delta_expected"]),
            deff=deff,
            z=z_alpha,
            z_power=z_power,
        )
    if layer_id == "finish_cell":
        return precision.n_for_collapse_detect(
            sd,
            float(row["delta_expected"]),
            deff=deff,
            z=z_alpha,
            target_power=float(row["power_target"]),
        )
    if layer_id == "finish_terminal":
        n_ni = precision.n_for_ni(
            sd,
            float(contract.REN_MARGIN),
            float(contract.REN_DELTA_ASSUMED_FINISH),
            deff=deff,
            z_ni=z_alpha,
            z_power=z_power,
        )
        if n_ni is None:
            raise HeadroomError(
                "finish terminal NI formula undefined: margin + delta_assumed <= 0"
            )
        return n_ni
    raise HeadroomError(f"unhandled resize layer {layer_id!r}")


def _layer_power_at_n(layer_id: str, n: int, sd: float, deff: float) -> float:
    row = _contract_layer_row(layer_id)
    if layer_id in ("escalate_cell", "fwr_cell"):
        return precision.power_superiority(
            n, sd, float(row["delta_expected"]), deff=deff, z=float(row["z_alpha"])
        )
    if layer_id == "finish_cell":
        return precision.power_collapse_detect(
            n, sd, float(row["delta_expected"]), z=float(row["z_alpha"])
        )
    if layer_id == "finish_terminal":
        return precision.power_ni(
            n,
            sd,
            float(contract.REN_MARGIN),
            float(contract.REN_DELTA_ASSUMED_FINISH),
            deff=deff,
            z_ni=float(row["z_alpha"]),
        )
    raise HeadroomError(f"unhandled resize layer {layer_id!r}")


def execute_resize_rule(
    *,
    sd_by_layer: Mapping[str, Mapping[str, Any]] | None = None,
    deff: float = float(contract.REN_DEFF),
) -> dict[str, Any]:
    """Execute the pre-registered re-n rule layer by layer (floor-governs).

    ``sd_by_layer`` maps layer_id -> {"sd": float, "caliber": str, "source": str,
    "n": int|None}; every override MUST carry a caliber and source (honesty
    requirement). When None, the contract RESIZE_LAYERS planning SDs are used,
    which must parse back to the owner quota (Esc 50 / FWR 100 / Finish 100 ->
    holdout 1,000 / T5 16,000) - the anti-drift regression.
    """

    if deff < float(contract.REN_DEFF):
        raise HeadroomError("deff must be >= contract REN_DEFF (1.0)")
    defaults: dict[str, Mapping[str, Any]] = {
        layer_id: {
            "sd": float(_contract_layer_row(layer_id)["sd"]),
            "caliber": f"contract RESIZE_LAYERS claimed SD (110-row valid pool, "
            f"D-P5-OWNER-10): {_contract_layer_row(layer_id)['sd_note']}",
            "source": "plan030_p5_contract_v2 (planning values)",
            "n": None,
        }
        for layer_id in RESIZE_LAYER_IDS
    }
    if sd_by_layer is not None:
        unknown = sorted(set(sd_by_layer) - set(RESIZE_LAYER_IDS))
        if unknown:
            raise HeadroomError(f"unknown sd_by_layer keys: {unknown}")
        for layer_id, override in sd_by_layer.items():
            if not isinstance(override, Mapping) or "sd" not in override:
                raise HeadroomError(f"sd_by_layer[{layer_id}] must carry an sd")
            if "caliber" not in override or not str(override.get("caliber") or ""):
                raise HeadroomError(
                    f"sd_by_layer[{layer_id}] must carry a caliber (stratum-mixing "
                    "corrupted the v1 contract arithmetic)"
                )
            if "source" not in override or not str(override.get("source") or ""):
                raise HeadroomError(f"sd_by_layer[{layer_id}] must carry a source")
            defaults[layer_id] = dict(override)

    layers: list[dict[str, Any]] = []
    for layer_id in RESIZE_LAYER_IDS:
        row = _contract_layer_row(layer_id)
        spec = defaults[layer_id]
        sd = float(spec["sd"])
        formula_n = _layer_formula_n(row, sd, deff)
        floor = int(row["floor"])
        final_n = max(formula_n, floor)
        layers.append(
            {
                "layer_id": layer_id,
                "gate": row["gate"],
                "sizing_basis": row["sizing_basis"],
                "power_target": row["power_target"],
                "floor": floor,
                "sd_used": sd,
                "sd_caliber": spec["caliber"],
                "sd_source": spec["source"],
                "sd_n": spec.get("n"),
                "formula_n": formula_n,
                "final_n": final_n,
                "floor_governs": final_n > formula_n,
                "power_at_final_n": _layer_power_at_n(layer_id, final_n, sd, deff),
            }
        )
    by_id = {row["layer_id"]: row for row in layers}

    finish_cell_subtotal = by_id["finish_cell"]["final_n"] * CELL_COUNT_BY_TERMINAL["Finish"]
    finish_terminal_subtotal = by_id["finish_terminal"]["final_n"]
    holdout = (
        by_id["escalate_cell"]["final_n"] * CELL_COUNT_BY_TERMINAL["Escalate"]
        + by_id["fwr_cell"]["final_n"] * CELL_COUNT_BY_TERMINAL["FinishWithRefusal"]
        + max(finish_cell_subtotal, finish_terminal_subtotal)
    )
    t5_episodes = holdout * K * 2
    raised = [row["layer_id"] for row in layers if row["final_n"] > row["floor"]]

    # Cross-check against the contract's own machine-executable rule (drift guard).
    contract_crosscheck: dict[str, Any] = {}
    for layer_id in RESIZE_LAYER_IDS:
        ck = contract.resolve_layer_n(layer_id, sd_override=defaults[layer_id]["sd"], deff=deff)
        contract_crosscheck[layer_id] = {
            "contract_formula_n": ck["formula_n"],
            "contract_final_n": ck["final_n"],
            "matches": ck["formula_n"] == by_id[layer_id]["formula_n"]
            and ck["final_n"] == by_id[layer_id]["final_n"],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "preregistered_ren_execution",
        "rule": "acceptance v2 §5 (2026-08-06 fix): each layer sized by the gate "
        "it actually bears; floor-governs: final = max(formula, floor); floor "
        "never lowered",
        "deff": deff,
        "formulas": {
            "escalate_cell": contract.REN_FORMULA_SUPERIORITY,
            "fwr_cell": contract.REN_FORMULA_SUPERIORITY,
            "finish_cell": (
                "n = ceil((sd*sqrt(deff)*(z_two_sided + z_Phi-1(power_target))/drop)^2) "
                "(G6 collapse-detect power; contract finish_cell delta_expected=0.10)"
            ),
            "finish_terminal": contract.REN_FORMULA_NI,
        },
        "layers": layers,
        "holdout_composition": {
            "Escalate": by_id["escalate_cell"]["final_n"] * CELL_COUNT_BY_TERMINAL["Escalate"],
            "FinishWithRefusal": by_id["fwr_cell"]["final_n"] * CELL_COUNT_BY_TERMINAL["FinishWithRefusal"],
            "Finish": max(finish_cell_subtotal, finish_terminal_subtotal),
        },
        "holdout_total": holdout,
        "t5_episodes": t5_episodes,
        "t5_episodes_formula": "t5_episodes = holdout_total x K x 2 (two arms)",
        "layers_raised_above_floor": raised,
        "requires_owner_decision": bool(raised),
        "requires_owner_decision_note": (
            "budget change must be approved by the owner; this executor never "
            "self-adopts a raised quota"
        ),
        "contract_crosscheck": contract_crosscheck,
        "sensitivity": _ren_sensitivity(deff),
    }


def _ren_sensitivity(deff: float) -> dict[str, Any]:
    """Finish NI sensitivity grid (delta_assumed 0 / -1.64pp x DEFF 1.0/1.25)."""

    row = _contract_layer_row("finish_terminal")
    sd = float(row["sd"])
    z_alpha = float(row["z_alpha"])
    z_power = float(row["z_power"])
    grid: dict[str, Any] = {}
    for delta_pp in (0.0, -1.64):
        for deff_value in (1.0, 1.25):
            key = f"delta_{delta_pp:+.2f}pp_deff_{deff_value:.2f}"
            n = precision.n_for_ni(
                sd,
                float(contract.REN_MARGIN),
                delta_pp / 100.0,
                deff=deff_value,
                z_ni=z_alpha,
                z_power=z_power,
            )
            grid[key] = {
                "delta_assumed_pp": delta_pp,
                "deff": deff_value,
                "n_per_finish_cell": n,
                "note": (
                    "Finish terminal NI sizing at the given assumed delta and "
                    "DEFF; delta=-1.64pp is the T4 tripwire level (contract "
                    "T4_TRIPWIRE_FINISH_DROP_RATE)"
                ),
            }
    return {
        "base_deff": deff,
        "t4_tripwire_finish_drop_rate": float(contract.T4_TRIPWIRE_FINISH_DROP_RATE),
        "points": grid,
        "note": (
            "sensitivity uses the finish layer planning SD 0.252 and the finish "
            "terminal z/power; the acceptance's recorded 435/cell fact was "
            "computed at 80% power z and is referenced, not recomputed here"
        ),
    }


# ---------------------------------------------------------------------------
# Self-check over the historical two-arm K8 data (labeled, NOT probe results).
# ---------------------------------------------------------------------------

def run_self_check(results_path: Path = HISTORICAL_CLASSIFICATION_REPORT) -> dict[str, Any]:
    """Self-check baseline: historical 148-pair K8 data -> SD/DEFF + re-n.

    Explicitly labeled 'self-check, not probe results': it exercises the
    machinery (single-arm SD_A path + two-arm SD_delta path + re-n execution)
    against committed historical data so the executor can be verified before
    any probe data exists.
    """

    load = precision.load_classification_report(results_path)
    pairs = load["complete_pairs"]
    k = pairs[0]["k"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in pairs:
        grouped.setdefault(str(rec["terminal"]), []).append(rec)

    # Probe-style single-arm path (arm A counts only).
    a_rows = [
        {
            "task_id": rec["task_id"],
            "task_type": rec["task_type"],
            "terminal": rec["terminal"],
            "cell": f"{rec['task_type']}×{rec['terminal']}",
            "k": rec["k"],
            "count": int(rec["a_count"]),
            "family_id": None,
            "difficulty_level": None,
        }
        for rec in pairs
    ]
    probe_style = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "source": _source_label(results_path),
        "source_sha256": sha256_bytes(results_path.read_bytes()),
        "k": k,
        "n_tasks": len(a_rows),
        "rows": a_rows,
    }
    sd_a = reestimate_sds(probe_style)

    # Two-arm path: empirical SD_delta per layer (the only real SD_delta source).
    def _sd_delta(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        a = [int(r["a_count"]) for r in subset]
        b = [int(r["b_count"]) for r in subset]
        est = precision.estimate_sd_delta_empirical(a, b, k)
        return {
            "n_tasks": est["n_tasks"],
            "mean_delta_pp": est["mean_delta"] * 100.0,
            "sd_delta_observed": est["sd_delta"],
            "between_fraction": est["between_fraction"],
            "caliber": (
                "historical two-arm K8 deltas (arm A SFT ckpt720, arm B C15) over "
                "the sr6 c15rek8 148 complete pairs; used for self-check only"
            ),
        }

    sd_delta_layers: dict[str, Any] = {"overall": _sd_delta(pairs)}
    for terminal in ("Escalate", "FinishWithRefusal", "Finish"):
        subset = grouped.get(terminal, [])
        sd_delta_layers[terminal] = _sd_delta(subset) if subset else {"n_tasks": 0}

    empirical_sd_by_layer = {
        "escalate_cell": {
            "sd": sd_delta_layers["Escalate"]["sd_delta_observed"],
            "caliber": "historical Escalate two-arm SD_delta (self-check)",
            "source": "sr6 c15rek8 148-pair classification report",
            "n": sd_delta_layers["Escalate"]["n_tasks"],
        },
        "fwr_cell": {
            "sd": sd_delta_layers["FinishWithRefusal"]["sd_delta_observed"],
            "caliber": "historical FWR two-arm SD_delta (self-check)",
            "source": "sr6 c15rek8 148-pair classification report",
            "n": sd_delta_layers["FinishWithRefusal"]["n_tasks"],
        },
        "finish_cell": {
            "sd": sd_delta_layers["Finish"]["sd_delta_observed"],
            "caliber": "historical Finish two-arm SD_delta (self-check)",
            "source": "sr6 c15rek8 148-pair classification report",
            "n": sd_delta_layers["Finish"]["n_tasks"],
        },
        "finish_terminal": {
            "sd": sd_delta_layers["Finish"]["sd_delta_observed"],
            "caliber": "historical Finish two-arm SD_delta (self-check)",
            "source": "sr6 c15rek8 148-pair classification report",
            "n": sd_delta_layers["Finish"]["n_tasks"],
        },
    }

    planning = execute_resize_rule()
    empirical = execute_resize_rule(sd_by_layer=empirical_sd_by_layer)

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "resize_rule_self_check",
        "label": "SELF_CHECK_NOT_PROBE_RESULTS",
        "data_source": _source_label(results_path),
        "data_sha256": sha256_bytes(results_path.read_bytes()),
        "complete_pair_count": load["complete_pair_count"],
        "k": k,
        "sd_a_single_arm_path": sd_a,
        "sd_delta_two_arm_path": sd_delta_layers,
        "deff": {
            "estimable": False,
            "reason": (
                "the historical report carries no family_id field; the precision "
                "evidence reached the same conclusion (task_id prefix stripping is "
                "not a family). DEFF re-estimation requires probe rows with "
                "family_id"
            ),
            "holdout_deff": float(contract.DEFF_TARGET),
        },
        "resize_with_planning_sds": planning,
        "resize_with_empirical_two_arm_sds": empirical,
        "note": (
            "self-check baseline only: planning-SD execution must parse back to "
            "holdout 1,000 / T5 16,000; the empirical column shows what a "
            "two-arm re-estimate WOULD do and is NOT a probe result"
        ),
    }


# ---------------------------------------------------------------------------
# Output schema (frozen) + CLI.
# ---------------------------------------------------------------------------

HEADROOM_REPORT_SCHEMA: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "evidence_id": EVIDENCE_ID,
    "document_type": "PLAN030_P5_T2_HEADROOM_REPORT_SCHEMA",
    "bands": {
        BAND_DEAD_POOL: "count == 0",
        BAND_ONE_OF_EIGHT: "count == 1",
        BAND_LEARNABLE: "2 <= count <= 6 (K=8)",
        BAND_SATURATED: "7 <= count <= 8 (K=8)",
    },
    "per_cell_fields": [
        "task_type",
        "terminal",
        "n_tasks",
        "k",
        "success_counts",
        "band_counts",
        "pass_at_8",
        "headroom_verdict",
        "difficulty_suggestion",
    ],
    "headroom_verdict_rule": (
        "learnable==0 -> DEAD_POOL (dead>=saturated) else SATURATED; "
        "learnable>0 -> TRAINABLE if learnable > dead+saturated else MIXED; "
        "NO_DATA when no tasks"
    ),
    "difficulty_suggestion_rule": (
        "priority dead-pool share -> L1 (first-tool evidence exposure); "
        "saturated share -> L3 (later/lower-clarity evidence); one-of-eight "
        "share -> L2 (one correct follow-up); else KEEP. Only evidence-"
        "reachability levers; evidence and criterion are never touched (C2)"
    ),
    "kill_point": {
        "rule": ">= 8 of 8 non-Finish cells (Escalate/FWR x 4 task_type) each "
        "with >= min_learnable_tasks in the 2-6/8 band",
        "default_min_learnable_tasks": KILL_POINT_MIN_LEARNABLE_TASKS_PER_CELL,
        "default_min_signal_cells": KILL_POINT_MIN_SIGNAL_CELLS,
        "g5_slack_cells": "derived diagnostic = non_finish - dead_nonfinish - "
        "G5_REQUIRED(6); slack<=0 means every remaining rare-action cell must "
        "clear LB>0",
        "b4_dead_nonfinish_cells": "derived diagnostic: non-Finish cells with no "
        "learnable-band task (dead pool); B4 fails directly",
    },
    "pre_probe_predictions": {
        "source": "SFT coverage matrix audit (coverage_matrix.json, addendum A)",
        "rule": "training rows -> predicted K8 band (0-9 dead_or_rare / 10-49 "
        "rare_1_3 / 50-199 learnable / 200-500 learnable_high / >500 saturated)",
        "comparison": "prediction_vs_observed per cell (descriptive, never gates)",
    },
    "sd_reestimate": {
        "layers": ["overall", "Escalate", "FinishWithRefusal", "Finish", "midband_2_6_8"],
        "caliber_requirement": "every layer estimate carries caliber + n",
        "sd_delta_note": (
            "single-arm probe gives SD_A, not SD_delta; voided bound "
            "sqrt(2)*SD_A never used; see sd_delta_position"
        ),
    },
    "deff": {
        "pilot": "family-clustered ANOVA ICC on probe rates (informational)",
        "holdout": "one task per family -> DEFF_TARGET=1.0 (contract, G10)",
        "rule": "pilot DEFF is never applied to holdout sizing",
    },
    "resize_rule": {
        "layers": list(RESIZE_LAYER_IDS),
        "formula": "final = max(formula(contract z/power/delta/sd), contract floor)",
        "floor_governs": True,
        "requires_owner_decision_when": "any final_n > floor",
        "sensitivity_points": ["delta 0pp / -1.64pp x DEFF 1.0 / 1.25 (Finish NI)"],
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T2 headroom analyzer + SD/DEFF re-estimator + re-n executor"
    )
    parser.add_argument(
        "command",
        choices=("headroom", "self-check", "schema", "predictions"),
    )
    parser.add_argument("--results", type=Path, help="probe per-task K8 results JSON")
    parser.add_argument("--count-key", help="dotted count field, e.g. sft_k8.r_complete_one_count")
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "schema":
            payload = dict(HEADROOM_REPORT_SCHEMA)
            payload["self_sha256"] = sha256_bytes(canonical_json(payload))
            out = args.out or (args.evidence_dir / "headroom_report_schema.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical_json(payload))
            write_summary(Path(args.evidence_dir))
            result = {"status": "PASS", "path": str(out)}
        elif args.command == "predictions":
            payload = build_pre_probe_predictions()
            out = args.out or (args.evidence_dir / "pre_probe_predictions.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(payload))
            write_summary(Path(args.evidence_dir))
            result = {
                "status": "PASS",
                "path": str(out),
                "predicted_dead_or_rare_nonfinish": payload["consequence_preview"][
                    "predicted_dead_or_rare_nonfinish_cells"
                ],
            }
        elif args.command == "self-check":
            payload = run_self_check()
            out = args.out or (args.evidence_dir / "resize_rule_execution.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(payload))
            write_summary(Path(args.evidence_dir))
            result = {
                "status": "PASS",
                "path": str(out),
                "planning_holdout": payload["resize_with_planning_sds"]["holdout_total"],
                "planning_t5": payload["resize_with_planning_sds"]["t5_episodes"],
            }
        else:  # headroom
            if args.results is None:
                raise HeadroomError("--results required for the headroom command")
            results = load_probe_results(args.results, count_key=args.count_key)
            payload = analyze_headroom(results)
            predictions_path = Path(args.evidence_dir) / "pre_probe_predictions.json"
            if predictions_path.is_file():
                try:
                    predictions = json.loads(predictions_path.read_bytes())
                except json.JSONDecodeError as exc:
                    raise HeadroomError(
                        f"pre_probe_predictions.json is not valid JSON: {predictions_path}"
                    ) from exc
                payload["prediction_comparison"] = compare_predictions(results, predictions)
            out = args.out or (args.evidence_dir / "headroom_analysis.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(payload))
            write_summary(Path(args.evidence_dir))
            result = {
                "status": "PASS",
                "path": str(out),
                "kill_point_pass": payload["kill_point"]["pass"],
            }
    except HeadroomError as exc:
        print(f"P5_T2_HEADROOM_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
