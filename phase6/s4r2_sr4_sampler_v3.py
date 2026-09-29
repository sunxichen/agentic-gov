"""S4-R2 SR4 Dev-only sampler-v3 and deterministic exposure preflight.

This module consumes the frozen learnability-v2 route and the authoritative
SR3 K=16 effective overlay.  It intentionally creates no CUDA packet that is
ready to run: curriculum rows remain selected/audited but are explicitly
inactive until SR5 supplies an effective curriculum surface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from phase6.art.learnability_pool_v2 import derive_f2_gradient_surface, f2_unit_key, load_v2_route
from phase6.s4r2_final_eval_contract import (
    CONCENTRATION_HARD_GATES,
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT,
    SOURCE_RANGES,
    TARGET_CELLS,
    TASK_TYPE_SHARES,
    TERMINAL_ACTION_SHARES,
    TRAINING_EXPOSURE_AMENDMENT,
    abf_finish_cell,
    training_required_cells,
    valid_source_mix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE = REPO_ROOT / "phase6/artifacts/learnability_v2/learnability_v2_route.jsonl"
DEFAULT_OVERLAY = (
    REPO_ROOT / "phase6/artifacts/s4r2_sr3_cuda_evidence/"
    "s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay"
)

HISTORICAL_T2 = "historical_t2"
HISTORICAL_T7 = "historical_t7_hard_v1"
HARD_V2 = "hard_train_v2"
CURRICULUM = "curriculum"
CANARY = "canary"
SOURCES = (HISTORICAL_T2, HISTORICAL_T7, HARD_V2, CURRICULUM)
DEFAULT_SOURCE_MIX = {
    HISTORICAL_T2: 0.25,
    HISTORICAL_T7: 0.15,
    HARD_V2: 0.50,
    CURRICULUM: 0.10,
}
DEFAULT_GROUPS_PER_STEP = 8
DEFAULT_CANARIES_PER_STEP = 1
DEFAULT_SEED = 20260720
RUNTIME_GROUP_K = 8
NONCANARY_EXPECTED_ALL_PASS_MAX = 0.08
NONCANARY_EXPECTED_ALL_FAIL_MAX = 0.02
# Recovery-only multiplier: preserves the unchanged AF gate while the
# recovery action-center term selects the named prospective preflights.
RECOVERY_GROUP_RISK_WEIGHT = 12.0
SR6_10_STEP_PREFLIGHT = "SR6_10_STEP_MECHANICAL_PREFLIGHT"
C0_C15_RECOVERY_PREFLIGHT = "C0_C15_RECOVERY_PREFLIGHT"
RECOVERY_PREFLIGHT_STEPS = {
    SR6_10_STEP_PREFLIGHT: 10,
    C0_C15_RECOVERY_PREFLIGHT: 15,
}
FROZEN_ROUTE_SHA256 = "38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3"
FROZEN_K16_HASH_LEDGER_SHA256 = "700579f81982847be8404964b7007de1e79f2886957f29f934509123e3a03edd"

Cell = tuple[str, str]


class SamplerV3Error(ValueError):
    """Raised for a frozen-contract failure that must prevent a run."""


@dataclass(frozen=True, slots=True)
class SampleRecord:
    task_id: str
    source: str
    route_bucket: str
    task_type: str
    expected_terminal_action: str
    family_id: str
    concept_template: str
    pair_id: str | None
    pair_side: str | None
    naturalization_of: str | None
    pass_rate: float
    k: int
    success_count: int
    f2_gradient_eligible: bool = True

    @property
    def cell(self) -> Cell:
        return (self.task_type, self.expected_terminal_action)

    @property
    def unit_key(self) -> str:
        if self.pair_id:
            if self.pair_id.endswith("__nat"):
                return f"naturalized:{self.naturalization_of or self.pair_id.removesuffix('__nat')}"
            return f"canonical:{self.pair_id}"
        return f"task:{self.task_id}"

    @property
    def is_canary(self) -> bool:
        return self.route_bucket == CANARY

    @property
    def requires_sr5(self) -> bool:
        return self.route_bucket == CURRICULUM

    @property
    def gradient_eligible(self) -> bool:
        return not self.is_canary and not self.requires_sr5 and self.f2_gradient_eligible

    def audit_row(self, *, step: int) -> dict[str, Any]:
        return {
            "step": step,
            "task_id": self.task_id,
            "sampling_unit_key": self.unit_key,
            "source": self.source,
            "route_bucket": self.route_bucket,
            "task_type": self.task_type,
            "expected_terminal_action": self.expected_terminal_action,
            "formal_family_id": self.family_id,
            "concept_template": self.concept_template,
            "pair_id": self.pair_id,
            "pair_side": self.pair_side,
            "naturalization_of": self.naturalization_of,
            "gradient_eligible_selected": self.gradient_eligible,
            "f2_gradient_eligible": self.f2_gradient_eligible,
            "requires_sr5": self.requires_sr5,
            "canary": self.is_canary,
            "effective_probe": {
                "k": self.k,
                "success_count": self.success_count,
                "pass_rate": self.pass_rate,
            },
        }


@dataclass(frozen=True, slots=True)
class SamplerV3Config:
    source_mix: dict[str, float]
    curriculum_claimed: bool = True
    groups_per_step: int = DEFAULT_GROUPS_PER_STEP
    canaries_per_step: int = DEFAULT_CANARIES_PER_STEP
    seed: int = DEFAULT_SEED

    def validate(self) -> None:
        if self.groups_per_step <= self.canaries_per_step:
            raise SamplerV3Error("groups_per_step must leave at least one non-canary group")
        if self.canaries_per_step != 1:
            raise SamplerV3Error("SR4 freezes exactly one selected/audited canary per step")
        if not valid_source_mix(self.source_mix, curriculum_claimed=self.curriculum_claimed):
            raise SamplerV3Error("source mix violates frozen SR2 source ranges")
        if self.curriculum_claimed and self.source_mix[CURRICULUM] <= 0:
            raise SamplerV3Error("claimed curriculum must have a nonzero selected share")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SamplerV3Error(f"required input missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SamplerV3Error(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise SamplerV3Error(f"{path}:{line_no}: row must be an object")
        rows.append(value)
    return rows


def _index_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(path)
    index = {str(row["task_id"]): row for row in rows if isinstance(row.get("task_id"), str)}
    if len(index) != len(rows):
        raise SamplerV3Error(f"{path}: duplicate or missing task_id")
    return index


def _concept(row: Mapping[str, Any]) -> str:
    value = row.get("concept_template_prefix") or row.get("decision_concept_primary")
    value = value or row.get("concept_id")
    if not isinstance(value, str) or not value:
        raise SamplerV3Error(
            f"task_id={row.get('task_id')!r}: missing concept/template audit field"
        )
    return value


def _record(
    row: Mapping[str, Any],
    *,
    source: str,
    route_bucket: str,
    f2_gradient_eligible: bool = True,
) -> SampleRecord:
    required = (
        "task_id",
        "task_type",
        "expected_terminal_action",
        "family_id",
        "pass_rate",
        "k",
        "success_count",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise SamplerV3Error(f"task_id={row.get('task_id')!r}: missing {missing}")
    if not isinstance(row["family_id"], str) or not row["family_id"]:
        raise SamplerV3Error(f"task_id={row['task_id']!r}: missing formal family id")
    return SampleRecord(
        task_id=str(row["task_id"]),
        source=source,
        route_bucket=route_bucket,
        task_type=str(row["task_type"]),
        expected_terminal_action=str(row["expected_terminal_action"]),
        family_id=str(row["family_id"]),
        concept_template=_concept(row),
        pair_id=row.get("pair_id") if isinstance(row.get("pair_id"), str) else None,
        pair_side=row.get("pair_side") if isinstance(row.get("pair_side"), str) else None,
        naturalization_of=(
            row.get("naturalization_of") if isinstance(row.get("naturalization_of"), str) else None
        ),
        pass_rate=float(row["pass_rate"]),
        k=int(row["k"]),
        success_count=int(row["success_count"]),
        f2_gradient_eligible=f2_gradient_eligible,
    )


def _route_metadata(route_path: Path) -> dict[str, Any]:
    rows = _read_jsonl(route_path)
    meta = rows[0].get("_meta") if rows else None
    if not isinstance(meta, dict):
        raise SamplerV3Error("learnability-v2 route lacks a metadata record")
    return meta


def _project_path(raw_path: Any, *, field: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise SamplerV3Error(f"route metadata missing {field}")
    path = Path(raw_path)
    if path.is_absolute():
        raise SamplerV3Error(f"route metadata {field} must be repo-relative")
    return REPO_ROOT / path


def authenticate_lineage(
    *,
    route_path: Path = DEFAULT_ROUTE,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> dict[str, str]:
    """Fail closed unless historical route and effective-overlay hashes are frozen."""

    route_sha = sha256(route_path)
    if route_sha != FROZEN_ROUTE_SHA256:
        raise SamplerV3Error(
            f"frozen route SHA mismatch: expected={FROZEN_ROUTE_SHA256}, actual={route_sha}"
        )
    meta = _route_metadata(route_path)
    stream1 = _project_path(meta.get("stream1_manifest_path"), field="stream1_manifest_path")
    t7 = _project_path(meta.get("t7_manifest_path"), field="t7_manifest_path")
    expected_manifests = {
        "stream1_manifest_sha": stream1,
        "t7_manifest_sha": t7,
    }
    lineage = {
        "learnability_v2_route.jsonl": route_sha,
        "frozen_route_sha256": FROZEN_ROUTE_SHA256,
    }
    for field, path in expected_manifests.items():
        expected = meta.get(field)
        actual = sha256(path)
        if not isinstance(expected, str) or actual != expected:
            raise SamplerV3Error(
                f"route metadata {field} mismatch: expected={expected!r}, actual={actual}"
            )
        lineage[path.name] = actual

    ledger_path = overlay_dir.parent / "hashes.json"
    ledger_sha = sha256(ledger_path)
    if ledger_sha != FROZEN_K16_HASH_LEDGER_SHA256:
        raise SamplerV3Error(
            "frozen K16 hash ledger SHA mismatch: "
            f"expected={FROZEN_K16_HASH_LEDGER_SHA256}, actual={ledger_sha}"
        )
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    outputs = ledger.get("output")
    if not isinstance(outputs, dict):
        raise SamplerV3Error(f"overlay hash ledger has no output map: {ledger_path}")
    overlay_files = (
        "direct_rl_manifest.jsonl",
        "curriculum_manifest.jsonl",
        "canary_manifest.jsonl",
        "s1_recheck_queue.jsonl",
        "overlay_provenance.json",
    )
    for name in overlay_files:
        ledger_key = f"classification_k16_overlay/{name}"
        expected = outputs.get(ledger_key)
        actual = sha256(overlay_dir / name)
        if not isinstance(expected, str) or actual != expected:
            raise SamplerV3Error(
                f"effective overlay ledger mismatch for {name}: expected={expected!r}, actual={actual}"
            )
        lineage[name] = actual
    lineage["overlay_hash_ledger.json"] = ledger_sha
    lineage["frozen_k16_hash_ledger_sha256"] = FROZEN_K16_HASH_LEDGER_SHA256
    lineage["classification_summary.json"] = sha256(overlay_dir / "classification_summary.json")
    return lineage


def load_sr4_pool(
    *,
    route_path: Path = DEFAULT_ROUTE,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> list[SampleRecord]:
    """Load only the frozen historical core and authoritative effective overlay."""

    authenticate_lineage(route_path=route_path, overlay_dir=overlay_dir)
    route_rows = _read_jsonl(route_path)
    meta = route_rows[0].get("_meta") if route_rows else None
    if not isinstance(meta, dict):
        raise SamplerV3Error("learnability-v2 route lacks a metadata record")
    stream1 = REPO_ROOT / str(meta.get("stream1_manifest_path", ""))
    t7 = REPO_ROOT / str(meta.get("t7_manifest_path", ""))
    manifests = {**_index_manifest(stream1), **_index_manifest(t7)}
    v2_route = load_v2_route(route_path)
    f2_surface = derive_f2_gradient_surface(v2_route)
    ineligible_units = cast(frozenset[str], f2_surface["ineligible_unit_keys"])

    records: list[SampleRecord] = []
    for route_row in route_rows[1:]:
        if route_row.get("v2_bucket") != "core":
            continue
        raw_source = route_row.get("source")
        source = (
            HISTORICAL_T2 if raw_source == "t2" else HISTORICAL_T7 if raw_source == "t7" else None
        )
        if source is None:
            raise SamplerV3Error(f"unexpected historical source={raw_source!r}")
        task_id = route_row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise SamplerV3Error("historical core route has missing task_id")
        manifest = manifests.get(task_id)
        if manifest is None:
            raise SamplerV3Error(f"historical core task missing manifest: {task_id!r}")
        joined = {**route_row, **manifest}
        # Route effective R3 evidence is authoritative where present.
        if route_row.get("r3_k") is not None:
            joined.update(
                {
                    "k": route_row["r3_k"],
                    "success_count": route_row["r3_success_count"],
                    "pass_rate": route_row["r3_pass_rate"],
                }
            )
        records.append(
            _record(
                joined,
                source=source,
                route_bucket="direct_rl",
                f2_gradient_eligible=f2_unit_key(v2_route.rows[task_id]) not in ineligible_units,
            )
        )

    overlay_sources = {
        "direct_rl_manifest.jsonl": (HARD_V2, "direct_rl"),
        "curriculum_manifest.jsonl": (CURRICULUM, CURRICULUM),
        "canary_manifest.jsonl": (HARD_V2, CANARY),
    }
    for filename, (source, route_bucket) in overlay_sources.items():
        for row in _read_jsonl(overlay_dir / filename):
            if row.get("route_bucket") != route_bucket:
                raise SamplerV3Error(
                    f"{filename}: route bucket mismatch for {row.get('task_id')!r}"
                )
            records.append(_record(row, source=source, route_bucket=route_bucket))

    ids = [row.task_id for row in records]
    if len(ids) != len(set(ids)):
        raise SamplerV3Error("SR4 pool has duplicate task IDs across frozen inputs")
    expected_overlay = {"direct_rl": 102, CURRICULUM: 92, CANARY: 106}
    observed_overlay = Counter(
        row.route_bucket for row in records if row.source in {HARD_V2, CURRICULUM}
    )
    if {key: observed_overlay[key] for key in expected_overlay} != expected_overlay:
        raise SamplerV3Error(f"authoritative overlay counts differ: {dict(observed_overlay)}")
    return records


def _required_cells() -> tuple[Cell, ...]:
    """All 12 frozen final-eval target cells (SR8 representation)."""

    return tuple((str(cell["task_type"]), str(cell["action"])) for cell in TARGET_CELLS)


def _training_required_cells() -> tuple[Cell, ...]:
    """The 11 training-required cells (ABF x Finish removed by amendment)."""

    return tuple(
        (str(cell["task_type"]), str(cell["action"])) for cell in training_required_cells()
    )


def validate_pool_contract(
    records: Sequence[SampleRecord], config: SamplerV3Config
) -> dict[str, Any]:
    """Report closed target-cell gates without replacing missing routes.

    The ABF x Finish cell is removed from the training-required-nonempty set by
    the owner-approved prospective SR2 amendment (canary-monitor-only). It is
    reported separately as a training-exposure exception whose gradient-eligible
    non-canary share must equal exactly 0.00. All other target/source/marginal/
    concentration/AP/AF/F2 gates remain unchanged.
    """

    config.validate()
    by_cell = defaultdict(list)
    for row in records:
        if not row.is_canary:
            by_cell[row.cell].append(row)
    training_cells = _training_required_cells()
    missing_required = sorted(cell for cell in training_cells if not by_cell[cell])
    abf_cell = abf_finish_cell()
    abf_noncanary_rows = by_cell.get(abf_cell, [])
    abf_gradient_rows = [row for row in abf_noncanary_rows if row.gradient_eligible]
    curriculum_cells = {row.cell for row in records if row.route_bucket == CURRICULUM}
    if config.curriculum_claimed and not curriculum_cells:
        raise SamplerV3Error("claimed curriculum source has no route rows")
    # These are pre-run hard failures, not an excuse to replace a missing cell
    # with an easy/core row.  Keep replaying the available immutable pool so
    # the evidence records the exact failed surface and prevents CUDA release.
    return {
        "required_target_cells": [list(cell) for cell in _required_cells()],
        "training_required_cells": [list(cell) for cell in training_cells],
        "empty_required_target_cells": [list(cell) for cell in missing_required],
        "selection_exposure_exception": {
            "cell": [abf_cell[0], abf_cell[1]],
            "amendment_id": TRAINING_EXPOSURE_AMENDMENT["amendment_id"],
            "noncanary_rows": len(abf_noncanary_rows),
            "gradient_eligible_selected_noncanary_rows": len(abf_gradient_rows),
            "required_gradient_eligible_selected_noncanary_share": 0.00,
            "retention": "canary-monitor-only",
        },
        "curriculum_cells": [list(cell) for cell in sorted(curriculum_cells)],
        "curriculum_nonzero_required": config.curriculum_claimed,
    }


def _recovery_preflight_applies(preflight_id: str | None, *, steps: int) -> bool:
    """Return whether this exact named preflight uses recovery selection rules."""

    if preflight_id is None:
        return False
    expected_steps = RECOVERY_PREFLIGHT_STEPS.get(preflight_id)
    if expected_steps is None:
        raise SamplerV3Error(f"unknown recovery preflight identity: {preflight_id!r}")
    if steps != expected_steps:
        raise SamplerV3Error(
            f"recovery preflight {preflight_id} requires exactly {expected_steps} steps"
        )
    return True


def _target_midpoints() -> dict[Cell, float]:
    return {
        (str(cell["task_type"]), str(cell["action"])): (float(cell["low"]) + float(cell["high"]))
        / 2
        for cell in TARGET_CELLS
    }


def _group_units(records: Iterable[SampleRecord]) -> dict[str, list[SampleRecord]]:
    units: dict[str, list[SampleRecord]] = defaultdict(list)
    for row in records:
        units[row.unit_key].append(row)
    return {key: sorted(value, key=lambda row: row.task_id) for key, value in units.items()}


def _best_source(counts: Counter[str], mix: Mapping[str, float], index: int) -> str:
    # Largest weighted deficit gives a deterministic low-discrepancy schedule.
    return max(SOURCES, key=lambda source: (mix[source] * (index + 1) - counts[source], source))


def _pick_unit(
    units: Mapping[str, list[SampleRecord]],
    *,
    source: str,
    selected_count: int,
    cell_counts: Counter[Cell],
    gradient_action_counts: Counter[str],
    gradient_selected_count: int,
    recovery_action_targeting: bool,
    family_counts: Counter[str],
    concept_counts: Counter[str],
    disallowed: set[str],
    gradient_budget: int,
) -> list[SampleRecord]:
    midpoints = _target_midpoints()
    family_limit = cast(int, CONCENTRATION_HARD_GATES["max_family_repeat_exposure"])
    top7_limit = math.floor(
        float(
            cast(dict[str, float], CONCENTRATION_HARD_GATES["max_top7_concept_prefix_share"])["max"]
        )
        * gradient_budget
    )

    def stays_under_concentration_cap(unit: list[SampleRecord]) -> bool:
        gradient_members = [row for row in unit if row.gradient_eligible]
        if not gradient_members:
            return True
        if any(
            family_counts[family_id] + count > family_limit
            for family_id, count in Counter(row.family_id for row in gradient_members).items()
        ):
            return False
        projected = concept_counts.copy()
        projected.update(row.concept_template for row in gradient_members)
        return sum(sorted(projected.values(), reverse=True)[:7]) <= top7_limit

    candidates = [
        unit
        for key, unit in units.items()
        if key not in disallowed
        and all(row.source == source for row in unit)
        and stays_under_concentration_cap(unit)
    ]
    if not candidates:
        raise SamplerV3Error(f"no concentration-safe sampling unit for source={source}")

    def score(unit: list[SampleRecord]) -> tuple[float, float, float, str]:
        # Target coverage is balanced with a static Bernoulli group-risk term.
        # This uses only frozen probe rates and prefers p near 0.5, reducing
        # both p**K and (1-p)**K without hard-coding any evidence outcome.
        cell_deficit = sum(
            midpoints.get(row.cell, 0.0) * (selected_count + 1) - cell_counts[row.cell]
            for row in unit
        )
        group_risk = sum(
            row.pass_rate**RUNTIME_GROUP_K + (1.0 - row.pass_rate) ** RUNTIME_GROUP_K
            for row in unit
        ) / len(unit)
        task_deficit = sum(
            max(
                0.0,
                float(TASK_TYPE_SHARES[row.task_type][0]) * (selected_count + 1)
                - sum(
                    count
                    for (task_type, _action), count in cell_counts.items()
                    if task_type == row.task_type
                ),
            )
            for row in unit
        )
        if recovery_action_targeting:
            # Recovery action shares apply only to groups that can actually train.
            # Selected canaries, inactive curriculum, and any other non-gradient
            # group must not influence either this targeting signal or its gate.
            gradient_members = [row for row in unit if row.gradient_eligible]
            projected_gradient_count = gradient_selected_count + len(gradient_members)
            projected_actions = gradient_action_counts.copy()
            projected_actions.update(row.expected_terminal_action for row in gradient_members)
            action_deficit = sum(
                max(
                    0.0,
                    float(RECOVERY_C0_C15_TRAINING_ACTION_SHARES[action][0])
                    * projected_gradient_count
                    - projected_actions[action],
                )
                for action in RECOVERY_C0_C15_TRAINING_ACTION_SHARES
            )
            action_center_distance = (
                sum(
                    abs(
                        projected_actions[action] / projected_gradient_count
                        - RECOVERY_C0_C15_TRAINING_ACTION_CENTER[action]
                    )
                    for action in RECOVERY_C0_C15_TRAINING_ACTION_CENTER
                )
                if projected_gradient_count
                else 0.0
            )
            action_score = 25.0 * action_deficit - 100.0 * action_center_distance
        else:
            # The existing 50-step diagnostic is outside C0→C15 and therefore
            # continues to use its frozen non-recovery diagnostic targeting.
            action_score = sum(
                max(
                    0.0,
                    float(TERMINAL_ACTION_SHARES[row.expected_terminal_action][0])
                    * (selected_count + 1)
                    - sum(
                        count
                        for (_task_type, action), count in cell_counts.items()
                        if action == row.expected_terminal_action
                    ),
                )
                for row in unit
            ) * 4.0
        concept_load = sum(concept_counts[row.concept_template] for row in unit)
        return (
            (2.0 if recovery_action_targeting else 1.0) * cell_deficit
            + 4.0 * task_deficit
            + action_score
            - (RECOVERY_GROUP_RISK_WEIGHT if recovery_action_targeting else 8.0) * group_risk,
            -group_risk,
            -concept_load,
            min(row.task_id for row in unit),
        )

    return max(candidates, key=score)


def replay_selection(
    records: Sequence[SampleRecord],
    *,
    steps: int,
    config: SamplerV3Config,
    preflight_id: str | None = None,
) -> list[dict[str, Any]]:
    """Replay selected units deterministically, retaining every contrast-pair member."""

    if steps <= 0:
        raise SamplerV3Error("replay steps must be positive")
    validate_pool_contract(records, config)
    recovery_action_targeting = _recovery_preflight_applies(preflight_id, steps=steps)
    units = _group_units(records)
    noncanary_units = {
        key: unit
        for key, unit in units.items()
        if not unit[0].is_canary
        and not (
            any(row.source in {HISTORICAL_T2, HISTORICAL_T7} for row in unit)
            and any(not row.f2_gradient_eligible for row in unit)
        )
    }
    canary_units = {key: unit for key, unit in units.items() if unit[0].is_canary}
    if not canary_units:
        raise SamplerV3Error("canary selection requires a nonempty canary manifest")
    audit: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    cell_counts: Counter[Cell] = Counter()
    gradient_action_counts: Counter[str] = Counter()
    gradient_selected_count = 0
    family_counts: Counter[str] = Counter()
    concept_counts: Counter[str] = Counter()
    canary_keys = sorted(canary_units)
    noncanary_index = 0
    noncanary_budget = steps * (config.groups_per_step - config.canaries_per_step)
    gradient_budget = noncanary_budget - round(noncanary_budget * config.source_mix[CURRICULUM])
    for step in range(steps):
        step_units: set[str] = set()
        step_count = 0
        # Select one canary first, preserving its pair atomically.
        canary = canary_units[canary_keys[(config.seed + step) % len(canary_keys)]]
        if len(canary) > config.groups_per_step:
            raise SamplerV3Error("canary unit exceeds total group budget")
        step_units.add(canary[0].unit_key)
        step_count += len(canary)
        for row in canary:
            audit.append(row.audit_row(step=step))
        while step_count < config.groups_per_step:
            source = _best_source(source_counts, config.source_mix, noncanary_index)
            unit = _pick_unit(
                noncanary_units,
                source=source,
                selected_count=noncanary_index,
                cell_counts=cell_counts,
                gradient_action_counts=gradient_action_counts,
                gradient_selected_count=gradient_selected_count,
                recovery_action_targeting=recovery_action_targeting,
                family_counts=family_counts,
                concept_counts=concept_counts,
                disallowed=step_units,
                gradient_budget=gradient_budget,
            )
            if step_count + len(unit) > config.groups_per_step:
                # Pair atomicity outranks filling a single trailing slot.
                other_sources = sorted(SOURCES, key=lambda item: item != source)
                fitted = [
                    _pick_unit(
                        noncanary_units,
                        source=other,
                        selected_count=noncanary_index,
                        cell_counts=cell_counts,
                        gradient_action_counts=gradient_action_counts,
                        gradient_selected_count=gradient_selected_count,
                        recovery_action_targeting=recovery_action_targeting,
                        family_counts=family_counts,
                        concept_counts=concept_counts,
                        disallowed=step_units,
                        gradient_budget=gradient_budget,
                    )
                    for other in other_sources
                ]
                fitting = next(
                    (
                        candidate
                        for candidate in fitted
                        if step_count + len(candidate) <= config.groups_per_step
                    ),
                    None,
                )
                if fitting is None:
                    raise SamplerV3Error(
                        "cannot fill group budget without splitting a contrast pair"
                    )
                unit = fitting
            step_units.add(unit[0].unit_key)
            step_count += len(unit)
            for row in unit:
                audit.append(row.audit_row(step=step))
                source_counts[row.source] += 1
                cell_counts[row.cell] += 1
                if row.gradient_eligible:
                    gradient_action_counts[row.expected_terminal_action] += 1
                    gradient_selected_count += 1
                    family_counts[row.family_id] += 1
                    concept_counts[row.concept_template] += 1
                noncanary_index += 1
        if step_count != config.groups_per_step:
            raise SamplerV3Error(f"step {step} violates total group budget: {step_count}")
    return audit


def _share_checks(
    counts: Counter[str], total: int, ranges: Mapping[str, Sequence[float]]
) -> dict[str, bool]:
    return {
        name: bool(total and float(low) <= counts[name] / total <= float(high))
        for name, (low, high) in ranges.items()
    }


def _concentration(audit: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    gradient = [row for row in audit if row["gradient_eligible_selected"]]
    family = Counter(str(row["formal_family_id"]) for row in gradient)
    concept = Counter(str(row["concept_template"]) for row in gradient)
    denominator = len(gradient)

    def top(counts: Counter[str], n: int) -> float:
        if not denominator:
            return 0.0
        return sum(sorted(counts.values(), reverse=True)[:n]) / denominator

    return {
        "gradient_eligible_selected_count": denominator,
        "max_family_repeat_exposure": max(family.values(), default=0),
        "top1_concept_template_share": top(concept, 1),
        "top7_concept_template_share": top(concept, 7),
        "effective_concept_count": 1 / sum((count / denominator) ** 2 for count in concept.values())
        if denominator
        else 0.0,
        "formal_family_counts": dict(sorted(family.items())),
        "concept_template_counts": dict(sorted(concept.items())),
        "gates": {
            "family": max(family.values(), default=0)
            <= cast(int, CONCENTRATION_HARD_GATES["max_family_repeat_exposure"]),
            "top1": top(concept, 1)
            <= float(
                cast(dict[str, float], CONCENTRATION_HARD_GATES["max_single_concept_prefix_share"])[
                    "max"
                ]
            ),
            "top7": top(concept, 7)
            <= float(
                cast(dict[str, float], CONCENTRATION_HARD_GATES["max_top7_concept_prefix_share"])[
                    "max"
                ]
            ),
        },
    }


def exposure_report(
    audit: Sequence[Mapping[str, Any]],
    *,
    steps: int,
    config: SamplerV3Config,
    inputs: Mapping[str, str],
    preflight_id: str | None = None,
) -> dict[str, Any]:
    noncanary = [row for row in audit if not row["canary"]]
    gradient = [row for row in audit if row["gradient_eligible_selected"]]
    cell_counts = Counter(
        (str(row["task_type"]), str(row["expected_terminal_action"])) for row in noncanary
    )
    task_counts = Counter(str(row["task_type"]) for row in noncanary)
    action_counts = Counter(str(row["expected_terminal_action"]) for row in noncanary)
    gradient_action_counts = Counter(
        str(row["expected_terminal_action"]) for row in gradient
    )
    source_counts = Counter(str(row["source"]) for row in noncanary)
    expected_ap = (
        sum(float(row["effective_probe"]["pass_rate"]) ** RUNTIME_GROUP_K for row in gradient)
        / len(gradient)
        if gradient
        else math.nan
    )
    expected_af = (
        sum((1 - float(row["effective_probe"]["pass_rate"])) ** RUNTIME_GROUP_K for row in gradient)
        / len(gradient)
        if gradient
        else math.nan
    )
    concentration = _concentration(audit)
    source_gates = _share_checks(source_counts, len(noncanary), SOURCE_RANGES)
    abf_cell = abf_finish_cell()
    abf_finish_noncanary = cell_counts[abf_cell]
    abf_finish_gradient = sum(
        1
        for row in audit
        if (str(row["task_type"]), str(row["expected_terminal_action"])) == abf_cell
        and bool(row["gradient_eligible_selected"])
    )
    gradient_selected_total = len(gradient)
    abf_finish_selected_exposure_share = (
        abf_finish_gradient / gradient_selected_total if gradient_selected_total else 0.0
    )
    # Target range gates apply to the 11 non-excepted cells only. The ABF x
    # Finish cell is governed by the exactly-zero training-exposure gate below.
    training_cells = _training_required_cells()
    target_gates = {
        f"{task_type}|{action}": bool(
            len(noncanary) and low <= cell_counts[(task_type, action)] / len(noncanary) <= high
        )
        for task_type, action, low, high in (
            (str(cell["task_type"]), str(cell["action"]), float(cell["low"]), float(cell["high"]))
            for cell in training_required_cells()
        )
    }
    abf_finish_exactly_zero = abf_finish_selected_exposure_share == 0.0
    task_type_gates = _share_checks(task_counts, len(noncanary), TASK_TYPE_SHARES)
    recovery_action_ranges_apply = _recovery_preflight_applies(preflight_id, steps=steps)
    action_gates = _share_checks(
        gradient_action_counts if recovery_action_ranges_apply else action_counts,
        len(gradient) if recovery_action_ranges_apply else len(noncanary),
        RECOVERY_C0_C15_TRAINING_ACTION_SHARES
        if recovery_action_ranges_apply
        else TERMINAL_ACTION_SHARES,
    )
    curriculum_selected = source_counts[CURRICULUM]
    all_gates = {
        "required_target_cells_nonempty": not bool(
            [cell for cell in training_cells if not cell_counts[cell]]
        ),
        "abf_finish_selected_exposure_exactly_zero": abf_finish_exactly_zero,
        "source_ranges": all(source_gates.values()),
        "target_cells": all(target_gates.values()),
        "task_type_ranges": all(task_type_gates.values()),
        "terminal_action_ranges": all(action_gates.values()),
        "concentration": all(concentration["gates"].values()),
        "curriculum_nonzero": curriculum_selected > 0,
        "selected_expected_ap_lt_0_08": expected_ap < NONCANARY_EXPECTED_ALL_PASS_MAX,
        "selected_expected_af_lt_0_02": expected_af < NONCANARY_EXPECTED_ALL_FAIL_MAX,
        "total_group_budget": len(audit) == steps * config.groups_per_step,
    }
    return {
        "schema_version": 1,
        "status": "DEV_ONLY_PROSPECTIVE_AMENDMENT_ABF_CANARY_ONLY",
        "steps": steps,
        "preflight_identity": preflight_id or "UNRELATED_DIAGNOSTIC",
        "groups_per_step": config.groups_per_step,
        "total_group_budget": steps * config.groups_per_step,
        "runtime_group_k": RUNTIME_GROUP_K,
        "manifest_hashes": dict(inputs),
        "source_counts_noncanary": dict(sorted(source_counts.items())),
        "source_shares_noncanary": {
            source: source_counts[source] / len(noncanary) if noncanary else 0.0
            for source in SOURCES
        },
        "target_cell_counts_noncanary": {
            f"{task_type}|{action}": cell_counts[(task_type, action)]
            for task_type, action in _required_cells()
        },
        "preflight_selection_exposure_amendment": {
            "amendment_id": TRAINING_EXPOSURE_AMENDMENT["amendment_id"],
            "cell": [abf_cell[0], abf_cell[1]],
            "abf_finish_noncanary_count": abf_finish_noncanary,
            "abf_finish_gradient_eligible_selected_count": abf_finish_gradient,
            "gradient_eligible_selected_noncanary_total": gradient_selected_total,
            "abf_finish_selected_exposure_share": abf_finish_selected_exposure_share,
            "required_selected_share": 0.00,
            "gate": abf_finish_exactly_zero,
            "final_eval_representation_unchanged": "2%-10% in TARGET_CELLS",
            "permitted_claims": TRAINING_EXPOSURE_AMENDMENT["permitted_claims"],
            "prohibited_claims": TRAINING_EXPOSURE_AMENDMENT["prohibited_claims"],
        },
        "task_type_counts_noncanary": dict(sorted(task_counts.items())),
        # Raw selected counts remain diagnostic only.  The recovery range gate
        # deliberately uses the separate prospective gradient-eligible-selected
        # denominator below.
        "terminal_action_counts_noncanary": dict(sorted(action_counts.items())),
        "terminal_action_contract": {
            "recovery_applies": recovery_action_ranges_apply,
            "ranges": (
                RECOVERY_C0_C15_TRAINING_ACTION_SHARES
                if recovery_action_ranges_apply
                else TERMINAL_ACTION_SHARES
            ),
        },
        "recovery_c0_c15_preflight_selection": {
            "amendment_id": RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT["amendment_id"],
            "gradient_eligible_selected_count": len(gradient),
            "terminal_action_counts_gradient_eligible_selected": dict(
                sorted(gradient_action_counts.items())
            ),
            "terminal_action_shares_gradient_eligible_selected": {
                action: gradient_action_counts[action] / len(gradient) if gradient else 0.0
                for action in RECOVERY_C0_C15_TRAINING_ACTION_SHARES
            },
            "ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
            "enforced_for_this_preflight": recovery_action_ranges_apply,
            "design_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
            "reference_70_gradient_groups": RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT[
                "reference_70_gradient_groups"
            ],
            "excluded_from_denominator": RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT[
                "excluded_from_denominator"
            ],
            "membership": RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT["membership"],
            "selection_only_not_training_evidence": True,
            "final_eval_representation_unchanged": True,
        },
        "canary": {
            "selected": sum(bool(row["canary"]) for row in audit),
            "gradient_eligible_selected": sum(
                bool(row["canary"] and row["gradient_eligible_selected"]) for row in audit
            ),
            "rule": "selected and audited, never gradient eligible",
        },
        "curriculum": {
            "selected": curriculum_selected,
            "effective_gradient_eligible_selected": sum(
                bool(row["requires_sr5"] and row["gradient_eligible_selected"]) for row in audit
            ),
            "sr5_required_before_sr6": True,
            "rule": "selected/audited as a required nonzero route, not activated for gradient until SR5",
        },
        "expected_gradient_eligible_selected_ap": expected_ap,
        "expected_gradient_eligible_selected_af": expected_af,
        "concentration": concentration,
        "gates": {
            **all_gates,
            "source_detail": source_gates,
            "target_detail": target_gates,
            "abf_finish_target_range_final_eval_only": {
                "low": 0.02,
                "high": 0.10,
                "applies_to": "SR8/final-eval representation only, not training exposure",
            },
            "task_type_detail": task_type_gates,
            "terminal_action_detail": action_gates,
            "terminal_action_denominator": (
                "gradient-eligible selected groups (prospective selection only)"
                if recovery_action_ranges_apply
                else "noncanary selected groups (outside C0→C15 recovery window)"
            ),
            "all_design_gates_pass": all(all_gates.values()),
        },
        "no_hard_quotas": ["synthesis_dimension", "persona", "reveal"],
        "amendment_note": (
            "Owner-approved prospective SR2 amendment (2026-07-21): "
            "account_balance_query x Finish is canary-monitor-only for training. "
            "Its gradient-eligible non-canary training share must equal exactly "
            "0.00; the 18 ABF canary rows remain non-gradient and excluded from "
            "backend.train, drop-gate, AP/AF, source-share and concentration "
            "denominators. SR8/final-eval ABF x Finish representation remains "
            "2%-10% unchanged. Contract language permits only retention-under-"
            "zero-direct-gradient-exposure claims; it must not claim zero "
            "exposure caused efficacy improvement, KL alone prevented "
            "forgetting, or 144/144 proves broad mastery."
        ),
        "remaining_blocker": (
            "The ABF x Finish non-canary training blocker is removed by the "
            "owner-approved prospective SR2 amendment. SR4 remains pending "
            "separately accepted SR5 curriculum activation before SR6; "
            "curriculum rows stay selected/audited and non-gradient until then."
        ),
    }


def build_preflight(
    *,
    route_path: Path = DEFAULT_ROUTE,
    overlay_dir: Path = DEFAULT_OVERLAY,
    config: SamplerV3Config | None = None,
) -> dict[str, Any]:
    config = config or SamplerV3Config(source_mix=DEFAULT_SOURCE_MIX)
    records = load_sr4_pool(route_path=route_path, overlay_dir=overlay_dir)
    contract = validate_pool_contract(records, config)
    inputs = authenticate_lineage(route_path=route_path, overlay_dir=overlay_dir)
    f2_ineligible_units = sorted(
        {
            row.unit_key
            for row in records
            if row.source in {HISTORICAL_T2, HISTORICAL_T7} and not row.f2_gradient_eligible
        }
    )
    reports: dict[str, Any] = {}
    # Only these two named prospective selection preflights use the recovery
    # contract. The established 50-step diagnostic remains outside that scope.
    for steps, preflight_id in (
        (10, SR6_10_STEP_PREFLIGHT),
        (15, C0_C15_RECOVERY_PREFLIGHT),
        (50, None),
    ):
        audit = replay_selection(
            records,
            steps=steps,
            config=config,
            preflight_id=preflight_id,
        )
        reports[str(steps)] = {
            "report": exposure_report(
                audit,
                steps=steps,
                config=config,
                inputs=inputs,
                preflight_id=preflight_id,
            ),
            "audit_rows": audit,
        }
    return {
        "status": "DEV_ONLY_PROSPECTIVE_AMENDMENT_ABF_CANARY_ONLY",
        "pool_contract": contract,
        "config": asdict(config),
        "inputs": inputs,
        "f2_pair_atomic_surface": {
            "ineligible_historical_unit_count": len(f2_ineligible_units),
            "ineligible_historical_unit_keys": sorted(f2_ineligible_units),
            "rule": (
                "derive_f2_gradient_surface excludes an entire historical pair/naturalized "
                "unit whenever any member is F2 gradient-ineligible."
            ),
        },
        "replays": reports,
        "sr6_interface": {
            "status": "DRAFT_BLOCKED_PENDING_SR5",
            "recovery_c0_c15_preflight_selection": {
                "amendment_id": RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT["amendment_id"],
                "ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
                "design_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
                "denominator": "gradient-eligible selected groups (prospective selection only)",
                "named_preflights": dict(RECOVERY_PREFLIGHT_STEPS),
                "actual_compliance_requirement": (
                    "recompute from hash-bound actual admission/training evidence before any claim"
                ),
                "membership": "immutable within C0→C15; reassessment only at C15",
                "final_eval_representation": "unchanged",
            },
            "required_preconditions": [
                "SR4 design gates pass under the prospective ABF canary-only amendment",
                "SR5 effective curriculum activation accepted",
            ],
            "forbidden": ["CUDA execution", "training", "final holdout generation"],
        },
    }


def write_evidence(out_dir: Path, preflight: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Write reproducible Dev evidence, never a CUDA-ready SR6 packet."""

    data = dict(preflight) if preflight is not None else build_preflight()
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for steps, replay in data["replays"].items():
        audit_path = out_dir / f"sr4_selection_replay_{steps}_steps.jsonl"
        audit_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in replay["audit_rows"]),
            encoding="utf-8",
        )
        hashes[audit_path.name] = sha256(audit_path)
    summary = {
        **{key: value for key, value in data.items() if key != "replays"},
        "replays": {steps: replay["report"] for steps, replay in data["replays"].items()},
    }
    summary_path = out_dir / "sr4_pre_run_exposure_report.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hashes[summary_path.name] = sha256(summary_path)
    interface_path = out_dir / "sr6_interface_draft.json"
    interface_path.write_text(
        json.dumps(data["sr6_interface"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hashes[interface_path.name] = sha256(interface_path)
    return hashes


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S4-R2 SR4 Dev-only sampler-v3 preflight")
    parser.add_argument("--write-evidence", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    data = build_preflight()
    if args.write_evidence:
        write_evidence(args.write_evidence, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
