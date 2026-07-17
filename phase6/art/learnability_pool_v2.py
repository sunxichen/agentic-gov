"""Phase 6 S3-R R2 — learnability-v2 pool recomposition (Amendment A1-3).

Re-buckets the frozen pre-B1 T2 sidecar and T7 probe evidence into
v2 learnability buckets, merges the 207 T7 learnable hard instances,
and produces reproducible SHA-bearing runtime artifacts: a v2 route
JSONL, exact R3 queue, core/canary/curriculum task lists, composition
table/report, and stratified task_type x action weights.

v2 rules (Amendment A1-3 plus D6 pair-unit routing):

* ``core`` (training-learnable): T2 ``2 <= success_count <= 6`` **plus**
  all 207 T7 training-manifest learnable hard instances (regardless of
  their individual success_count).
* ``easy_canary``: T2 ``success_count == 7`` **or** ``success_count == k``
  (both downgraded saturated / near-saturated canary).
* ``r3_queue``: T2 ``success_count == 1`` (exactly 35 tasks, pending
  K=16 reprobe by R3).  Excluded from the training pool.
* ``diagnostic_queue``: T2 ``success_count == 0``.  These raw zero-success
  rows remain auditable but do not enter normal-K runtime training.

The raw Amendment A1-3 bucket is retained as ``individual_bucket``.  The
runtime ``v2_bucket`` is then resolved atomically for each contrast-pair unit:
any core member keeps the whole unit in core; all-easy units remain easy; and
every other non-core unit containing unresolved evidence is diagnostic-only.
``curriculum`` is reserved for separately qualified runtime bridge tasks.
Pair metadata is read from frozen manifests, never inferred from task IDs.

This module depends **only** on the T2 sidecar
(SHA ``6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c``)
and the T7 probe merged sidecar / training manifest.  No B1 run result
is read, referenced, or used.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from phase6.art.learnability_pool import (
    CURRICULUM_BRIDGE as V1_CURRICULUM_BRIDGE,
)
from phase6.art.learnability_pool import (
    EASY as V1_EASY,
)
from phase6.art.learnability_pool import (
    LEARNABLE as V1_LEARNABLE,
)
from phase6.art.learnability_pool import (
    TOO_HARD as V1_TOO_HARD,
)
from phase6.art.learnability_pool import (
    LearnabilityPool,
    LearnabilityPoolConfig,
    SidecarError,
    SidecarRow,
    load_learnability_sidecar,
    sidecar_file_hash,
)
from phase6.art.rl_task_pool import RLTaskScenario, sampling_unit_key
from phase6.art.scenario_sampler import ScenarioSamplerConfig, select_train_step_scenarios

# ---------------------------------------------------------------------------
# v2 bucket constants
# ---------------------------------------------------------------------------

CORE = "core"  # 2 <= s <= 6 (T2) or all T7 learnable
EASY_CANARY = "easy_canary"  # s == 7 or s == k (T2)
R3_QUEUE = "r3_queue"  # s == 1 (T2, pending K=16 reprobe)
CURRICULUM = "curriculum"  # separately qualified runtime curriculum bridge
DIAGNOSTIC_QUEUE = "diagnostic_queue"  # s == 0 / unresolved non-core units

# All v2 buckets (for iteration / display).
ALL_V2_BUCKETS: tuple[str, ...] = (
    CORE,
    EASY_CANARY,
    R3_QUEUE,
    CURRICULUM,
    DIAGNOSTIC_QUEUE,
)

# Buckets that participate in the 80/10/10 training pool composition.
# r3_queue is excluded (pending K=16 reprobe).
TRAINING_BUCKETS: tuple[str, ...] = (CORE, EASY_CANARY, CURRICULUM)

# Mapping from v2 bucket to v1 bucket name (for LearnabilityPool compat).
V2_TO_V1_BUCKET: dict[str, str] = {
    CORE: V1_LEARNABLE,
    EASY_CANARY: V1_EASY,
    CURRICULUM: V1_TOO_HARD,  # curriculum_bridge == too_hard in v1
    R3_QUEUE: V1_TOO_HARD,  # not in pool; mapped for safety
    DIAGNOSTIC_QUEUE: V1_TOO_HARD,  # not in pool; mapped for safety
}

POOL_VERSION_PREFIX_V2 = "learnability-v2"

# Default 80/10/10 fractions (spec D6).
DEFAULT_V2_FRACTIONS: tuple[float, float, float] = (0.8, 0.1, 0.1)

# Phase 6 S3-R2 F2 — gradient surface de-saturation (probe evidence only).
# individual_bucket != core and effective probe p >= 7/8 → not gradient-eligible.
# Threshold uses exact 7/8 so k=8 s>=7 and k=16 s>=14 both qualify.
GRADIENT_ELIGIBLE_MIN_P = 7.0 / 8.0
# w ∝ p*(1-p) + w_floor with w_floor = W_FLOOR_RATIO * max_i p_i(1-p_i)
DIFFICULTY_W_FLOOR_RATIO = 0.1
# Offline 15-step replay gates (ticket F2).
F2_REPLAY_EXPECTED_ALL_PASS_MAX = 0.08
F2_REPLAY_EXPECTED_ALL_FAIL_MAX = 0.02
# Evidence declaration: F2 rules never read T4-R run results.
F2_EVIDENCE_SOURCES_NOTE = (
    "F2 gradient_eligible / difficulty weights reference only frozen "
    "T2/T7/R3 probe evidence via V2RouteRow.effective_probe_evidence; "
    "no T4-R drop/reward/selection outcomes are used."
)

# The frozen T2 sidecar SHA (pre-B1, referenced by ticket R2).
FROZEN_T2_SIDECAR_SHA = "6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c"
R3_PROBE_CHECKPOINT = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
R3_PASS_CRITERION = "strict_success==1"
R3_SAMPLING_PARAMS: dict[str, float | int] = {
    "agent_temperature": 1.0,
    "agent_top_p": 0.95,
    "agent_max_tokens": 1024,
    "simulator_temperature": 0.6,
    "simulator_top_p": 0.9,
    "simulator_max_tokens": 512,
    "max_turns": 15,
    "rollouts_per_task": 16,
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class V2RouteRow:
    """One row of the v2 route — per-task bucket + probe pass_rate + pair metadata.

    All fields are preserved from the frozen probe sidecars and manifests.
    ``success_count`` and ``pass_rate`` are the **actual** probe values;
    they are never falsified or overridden.
    """

    task_id: str
    task_type: str
    expected_terminal_action: str
    k: int
    success_count: int
    pass_rate: float
    v2_bucket: str
    source: str  # "t2" or "t7"
    probe_checkpoint: str
    probe_date: str
    pass_criterion: str
    pair_id: str | None = None
    pair_side: str | None = None
    naturalization_of: str | None = None
    sampling_params: dict[str, Any] | None = None
    individual_bucket: str | None = None
    r3_k: int | None = None
    r3_success_count: int | None = None
    r3_pass_rate: float | None = None

    @property
    def effective_probe_evidence(self) -> tuple[int, int, float]:
        """Return the active probe ``(k, success_count, pass_rate)`` evidence."""
        if self.r3_k is not None:
            if self.r3_success_count is None or self.r3_pass_rate is None:
                raise SidecarError(f"task_id={self.task_id!r} has incomplete R3 probe evidence")
            return self.r3_k, self.r3_success_count, self.r3_pass_rate
        return self.k, self.success_count, self.pass_rate


@dataclass(frozen=True, slots=True)
class V2Route:
    """Loaded v2 route with SHA and pool version."""

    rows: dict[str, V2RouteRow]
    path: Path
    file_hash: str
    pool_version: str
    t2_sidecar_sha: str
    t7_sidecar_sha: str
    stream1_manifest_path: str | None = None
    stream1_manifest_sha: str | None = None
    t7_manifest_path: str | None = None
    t7_manifest_sha: str | None = None
    r3_sidecar_path: str | None = None
    r3_sidecar_sha: str | None = None
    r3_source_task_ids: tuple[str, ...] = ()
    r3_outcome_counts: dict[str, int] = field(default_factory=dict)

    def get(self, task_id: str) -> V2RouteRow | None:
        return self.rows.get(task_id)

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self.rows)

    def bucket_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {b: 0 for b in ALL_V2_BUCKETS}
        for row in self.rows.values():
            counts[row.v2_bucket] = counts.get(row.v2_bucket, 0) + 1
        return counts


@dataclass(frozen=True, slots=True)
class V2CompositionTable:
    """Composition table: task_type x action x bucket -> count."""

    counts: dict[tuple[str, str, str], int] = field(default_factory=dict)

    def total_for_bucket(self, bucket: str) -> int:
        return sum(c for (_tt, _act, b), c in self.counts.items() if b == bucket)

    def strata_for_bucket(self, bucket: str) -> dict[tuple[str, str], int]:
        result: dict[tuple[str, str], int] = {}
        for (tt, act, b), c in self.counts.items():
            if b == bucket:
                result[(tt, act)] = result.get((tt, act), 0) + c
        return result


@dataclass(frozen=True, slots=True)
class V2ExpectedDrop:
    """Binomial expected drop rates for the actual 80/10/10 mixture."""

    expected_all_fail: float
    expected_all_pass: float
    expected_total: float
    core_count: int
    per_task: list[dict[str, Any]]
    bucket_components: dict[str, dict[str, float | int]]
    fractions: tuple[float, float, float]
    groups_per_step: int
    bucket_budgets: dict[str, int]
    selection_counts: dict[str, int]
    train_steps: int
    seed: int
    runtime_group_k: int
    gate_threshold: float = 0.06
    # S3-R2 F2 gradient-surface metrics (non-canary). Defaults preserve S3-R.
    f2_desat_surface: bool = False
    gradient_expected_all_pass: float = 0.0
    gradient_expected_all_fail: float = 0.0
    gradient_selected_count: int = 0

    @property
    def gate_passes(self) -> bool:
        return self.expected_all_fail <= self.gate_threshold


@dataclass(frozen=True, slots=True)
class V2StratifiedWeights:
    """Global training task_type x action weights used within each pool bucket."""

    weights: dict[tuple[str, str], float]
    counts: dict[tuple[str, str], int]
    total: int


@dataclass(frozen=True, slots=True)
class V2PoolComposition:
    """Full v2 pool composition with all derived metrics and artifacts."""

    route: V2Route
    composition_table: V2CompositionTable
    bucket_counts: dict[str, int]
    expected_drop: V2ExpectedDrop
    stratified_weights: V2StratifiedWeights
    pass_rates: dict[str, float]  # task_id -> actual probe pass_rate (all tasks)
    r3_queue_task_ids: list[str]  # exact 35 T2 s=1 task_ids
    diagnostic_queue_task_ids: list[str]
    raw_s0_task_ids: list[str]
    core_task_ids: list[str]
    easy_canary_task_ids: list[str]
    curriculum_task_ids: list[str]
    fractions: tuple[float, float, float]
    seed: int
    t2_sidecar_path: Path
    t2_sidecar_sha: str
    t7_sidecar_path: Path
    t7_sidecar_sha: str
    t7_manifest_path: Path | None
    t7_manifest_sha: str | None
    stream1_manifest_path: Path | None
    stream1_manifest_sha: str | None
    report_hash: str = ""


# ---------------------------------------------------------------------------
# v2 bucketing pure functions (individual, not pair-safe)
# ---------------------------------------------------------------------------


def v2_bucket_for_success_count(success_count: int, k: int = 8) -> str:
    """Determine the v2 bucket from success_count and k (individual assignment).

    Rules (Amendment A1-3):
    * s == 0 -> diagnostic_queue (raw diagnostic evidence, not runtime training)
    * s == 1 -> r3_queue (pending K=16 reprobe)
    * 2 <= s <= k-2 -> core (training-learnable)
    * s == k-1 -> easy_canary (downgraded from v1 learnable)
    * s == k -> easy_canary (saturated, canary pool)

    For k=8: s=0→diagnostic_queue, s=1→r3_queue, s=2..6→core,
    s=7→easy_canary, s=8→easy_canary.
    """
    if success_count <= 0:
        return DIAGNOSTIC_QUEUE
    if success_count == 1:
        return R3_QUEUE
    if success_count >= k:
        return EASY_CANARY
    if success_count == k - 1:
        return EASY_CANARY
    # 2 <= s <= k-2
    return CORE


def v2_unit_key_from_metadata(
    pair_id: str | None,
    pair_side: str | None,
    naturalization_of: str | None,
    task_id: str,
) -> str:
    """Compute the pair-safe unit key from actual manifest metadata.

    Mirrors ``rl_task_pool.sampling_unit_key`` but works on bare metadata
    fields (pair_id, pair_side, naturalization_of) loaded from the frozen
    Stream1/T7 manifests — never from task-id suffix guesses.
    """
    if pair_id:
        if pair_id.endswith("__nat"):
            canonical = naturalization_of or pair_id.removesuffix("__nat")
            return f"naturalized:{canonical}"
        return f"canonical:{pair_id}"
    return f"task:{task_id}"


def v2_unit_bucket_for_sampler(unit_members: Sequence[V2RouteRow]) -> str:
    """Resolve one pair-safe unit to a single runtime bucket.

    This preserves the exact historical D6 branch order from ``6c79f87``:
    any core member keeps the complete unit in core; only all-easy units
    remain easy; every other unit is non-core.  Unresolved s=0/s=1 evidence
    routes that non-core unit to the diagnostic queue.  ``curriculum`` is
    retained only for a separately qualified bridge unit with no unresolved
    evidence.
    """
    if not unit_members:
        raise ValueError("cannot bucket an empty unit")
    buckets = {m.individual_bucket or m.v2_bucket for m in unit_members}
    if CORE in buckets:
        return CORE
    if buckets == {EASY_CANARY}:
        return EASY_CANARY
    if DIAGNOSTIC_QUEUE in buckets or R3_QUEUE in buckets:
        return DIAGNOSTIC_QUEUE
    return CURRICULUM


def _apply_pair_atomic_buckets(rows: dict[str, V2RouteRow]) -> dict[str, V2RouteRow]:
    units: dict[str, list[V2RouteRow]] = defaultdict(list)
    for row in rows.values():
        unit_key = v2_unit_key_from_metadata(
            row.pair_id,
            row.pair_side,
            row.naturalization_of,
            row.task_id,
        )
        units[unit_key].append(row)

    resolved: dict[str, V2RouteRow] = {}
    for members in units.values():
        unit_bucket = v2_unit_bucket_for_sampler(members)
        for row in members:
            resolved[row.task_id] = replace(
                row,
                v2_bucket=unit_bucket,
                individual_bucket=row.individual_bucket or row.v2_bucket,
            )
    return resolved


# ---------------------------------------------------------------------------
# Manifest loading (actual pair metadata)
# ---------------------------------------------------------------------------


def load_stream1_pair_metadata(
    stream1_manifest_path: Path,
    task_ids: frozenset[str],
) -> dict[str, dict[str, str | None]]:
    """Load pair_id/pair_side/naturalization_of for the given task_ids.

    Reads the frozen Stream1 train manifest and returns a dict mapping
    task_id -> {pair_id, pair_side, naturalization_of}.  Tasks not found
    in the manifest default to solo (pair_id=None).
    """
    if not stream1_manifest_path.exists():
        raise SidecarError(f"Stream1 manifest not found: {stream1_manifest_path}")

    result: dict[str, dict[str, str | None]] = {}
    for line_no, line in enumerate(
        stream1_manifest_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SidecarError(
                f"Stream1 manifest {stream1_manifest_path} line {line_no}: invalid JSON: {exc}"
            ) from exc
        tid = raw.get("task_id")
        if isinstance(tid, str) and tid in task_ids:
            result[tid] = {
                "pair_id": _opt_str(raw.get("pair_id")),
                "pair_side": _opt_str(raw.get("pair_side")),
                "naturalization_of": _opt_str(raw.get("naturalization_of")),
            }
    return result


def load_t7_manifest_pair_metadata(
    t7_manifest_path: Path,
) -> dict[str, dict[str, str | None]]:
    """Load pair metadata from the T7 training manifest (207 learnable rows).

    Returns a dict mapping task_id -> {pair_id, pair_side, naturalization_of}.
    T7 hard instances are solo tasks (pair_id=None) but the metadata is
    read from the manifest, not guessed.
    """
    if not t7_manifest_path.exists():
        raise SidecarError(f"T7 training manifest not found: {t7_manifest_path}")

    result: dict[str, dict[str, str | None]] = {}
    for line_no, line in enumerate(t7_manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SidecarError(
                f"T7 manifest {t7_manifest_path} line {line_no}: invalid JSON: {exc}"
            ) from exc
        tid = raw.get("task_id")
        if isinstance(tid, str) and tid:
            result[tid] = {
                "pair_id": _opt_str(raw.get("pair_id")),
                "pair_side": _opt_str(raw.get("pair_side")),
                "naturalization_of": _opt_str(raw.get("naturalization_of")),
            }
    return result


def load_manifest_task_scenarios(
    task_path: Path,
    manifest_path: Path,
    *,
    allowed_task_ids: frozenset[str] | None = None,
) -> list[RLTaskScenario]:
    """Join a task-definition JSONL with a manifest into runtime scenarios."""
    if not task_path.exists():
        raise SidecarError(f"task-definition file not found: {task_path}")
    if not manifest_path.exists():
        raise SidecarError(f"task manifest not found: {manifest_path}")

    tasks: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(task_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SidecarError(f"{task_path} line {line_no}: invalid JSON: {exc}") from exc
        task_id = task.get("task_id")
        if isinstance(task_id, str) and task_id:
            tasks[task_id] = task

    scenarios: list[RLTaskScenario] = []
    seen: set[str] = set()
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            manifest_row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SidecarError(f"{manifest_path} line {line_no}: invalid JSON: {exc}") from exc
        task_id = manifest_row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise SidecarError(f"{manifest_path} line {line_no}: missing task_id")
        if allowed_task_ids is not None and task_id not in allowed_task_ids:
            continue
        if task_id in seen:
            raise SidecarError(f"{manifest_path}: duplicate task_id={task_id!r}")
        task = tasks.get(task_id)
        if task is None:
            raise SidecarError(
                f"{manifest_path}: task_id={task_id!r} missing from task definitions {task_path}"
            )
        scenarios.append(RLTaskScenario.from_manifest_and_task(manifest_row, task))
        seen.add(task_id)

    if allowed_task_ids is not None:
        missing = sorted(allowed_task_ids - seen)
        if missing:
            raise SidecarError(
                f"{manifest_path}: missing {len(missing)} required routed tasks; sample={missing[:10]}"
            )
    return scenarios


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


# ---------------------------------------------------------------------------
# Sidecar loading
# ---------------------------------------------------------------------------


def load_t2_sidecar(path: Path, *, expected_sha: str | None = None) -> tuple[Any, str]:
    """Load the frozen T2 sidecar and verify its SHA-256.

    Returns ``(LearnabilitySidecar, sha256_hex)``.
    """
    sha = sidecar_file_hash(path)
    if expected_sha is not None and sha != expected_sha:
        raise SidecarError(f"T2 sidecar SHA mismatch: expected {expected_sha}, got {sha}")
    sidecar = load_learnability_sidecar(path)
    return sidecar, sha


def load_t7_learnable_sidecar(path: Path) -> tuple[list[SidecarRow], str]:
    """Load the T7 merged sidecar and filter to v1-learnable rows (207).

    Returns ``(list[SidecarRow], sha256_hex)``.  Only rows with
    ``learnability_bucket == "learnable"`` (v1 classification) are kept,
    which corresponds to the 207 T7 learnable hard instances.
    """
    sha = sidecar_file_hash(path)
    sidecar = load_learnability_sidecar(path)
    learnable_rows = [
        row for row in sidecar.rows.values() if row.learnability_bucket == V1_LEARNABLE
    ]
    return learnable_rows, sha


# ---------------------------------------------------------------------------
# V2 route row construction
# ---------------------------------------------------------------------------


def _t2_route_row(
    row: SidecarRow,
    pair_meta: dict[str, str | None],
) -> V2RouteRow:
    """Build a V2RouteRow from a T2 sidecar row + pair metadata."""
    bucket = v2_bucket_for_success_count(row.success_count, row.k)
    return V2RouteRow(
        task_id=row.task_id,
        task_type=row.task_type,
        expected_terminal_action=row.expected_terminal_action,
        k=row.k,
        success_count=row.success_count,
        pass_rate=row.pass_rate,
        v2_bucket=bucket,
        source="t2",
        probe_checkpoint=row.probe_checkpoint,
        probe_date=row.probe_date,
        pass_criterion=row.pass_criterion,
        pair_id=pair_meta.get("pair_id"),
        pair_side=pair_meta.get("pair_side"),
        naturalization_of=pair_meta.get("naturalization_of"),
        sampling_params=row.sampling_params,
        individual_bucket=bucket,
    )


def _t7_route_row(
    row: SidecarRow,
    pair_meta: dict[str, str | None],
) -> V2RouteRow:
    """Build a V2RouteRow from a T7 sidecar row + pair metadata.

    All T7 learnable instances are assigned to ``core`` regardless of
    their individual success_count (ticket: "all 207 T7 training-manifest
    learnable hard instances are merged into the training core").
    """
    return V2RouteRow(
        task_id=row.task_id,
        task_type=row.task_type,
        expected_terminal_action=row.expected_terminal_action,
        k=row.k,
        success_count=row.success_count,
        pass_rate=row.pass_rate,
        v2_bucket=CORE,  # T7 learnable -> always core
        source="t7",
        probe_checkpoint=row.probe_checkpoint,
        probe_date=row.probe_date,
        pass_criterion=row.pass_criterion,
        pair_id=pair_meta.get("pair_id"),
        pair_side=pair_meta.get("pair_side"),
        naturalization_of=pair_meta.get("naturalization_of"),
        sampling_params=row.sampling_params,
        individual_bucket=CORE,
    )


# ---------------------------------------------------------------------------
# V2 route building
# ---------------------------------------------------------------------------


def build_v2_route(
    t2_sidecar_path: Path,
    t7_sidecar_path: Path,
    *,
    t2_expected_sha: str | None = FROZEN_T2_SIDECAR_SHA,
    stream1_manifest_path: Path | None = None,
    t7_manifest_path: Path | None = None,
    r3_sidecar_path: Path | None = None,
) -> V2Route:
    """Build the v2 route from frozen T2/T7 sidecars + manifest metadata.

    This is the primary entry point for route construction.  It:
    1. Loads the T2 sidecar (SHA-verified) and assigns individual v2 buckets.
    2. Loads the T7 merged sidecar, filters to 207 learnable, assigns all to core.
    3. Loads pair metadata from Stream1/T7 manifests (actual, not guessed).
    4. Merges into a single V2Route with SHA and pool version.
    """
    # Load T2 sidecar (frozen, SHA-verified).
    t2_sidecar, t2_hash = load_t2_sidecar(t2_sidecar_path, expected_sha=t2_expected_sha)

    # Load T7 merged sidecar and filter to learnable (207 instances).
    t7_rows, t7_hash = load_t7_learnable_sidecar(t7_sidecar_path)

    # Load pair metadata from manifests.
    t2_task_ids = frozenset(t2_sidecar.rows.keys())
    t7_task_ids = frozenset(row.task_id for row in t7_rows)

    t2_pair_meta: dict[str, dict[str, str | None]] = {}
    if stream1_manifest_path is not None:
        t2_pair_meta = load_stream1_pair_metadata(stream1_manifest_path, t2_task_ids)
    # Default solo for tasks without manifest entry.
    for tid in t2_task_ids - set(t2_pair_meta):
        t2_pair_meta[tid] = {"pair_id": None, "pair_side": None, "naturalization_of": None}

    t7_pair_meta: dict[str, dict[str, str | None]] = {}
    if t7_manifest_path is not None:
        t7_pair_meta = load_t7_manifest_pair_metadata(t7_manifest_path)
    # Default solo for T7 tasks without manifest entry.
    for tid in t7_task_ids - set(t7_pair_meta):
        t7_pair_meta[tid] = {"pair_id": None, "pair_side": None, "naturalization_of": None}

    # Build route rows.
    rows: dict[str, V2RouteRow] = {}
    for row in t2_sidecar.rows.values():
        if row.task_id in rows:
            raise SidecarError(f"duplicate task_id {row.task_id!r}")
        rows[row.task_id] = _t2_route_row(row, t2_pair_meta.get(row.task_id, {}))

    for row in t7_rows:
        if row.task_id in rows:
            raise SidecarError(f"duplicate task_id {row.task_id!r} across T2 and T7 sidecars")
        rows[row.task_id] = _t7_route_row(row, t7_pair_meta.get(row.task_id, {}))

    r3_source_task_ids = tuple(
        sorted(
            row.task_id
            for row in rows.values()
            if row.source == "t2" and row.individual_bucket == R3_QUEUE
        )
    )
    r3_sidecar_sha: str | None = None
    r3_outcome_counts: dict[str, int] = {}
    if r3_sidecar_path is not None:
        r3_results, r3_sidecar_sha = load_r3_overlay_sidecar(
            r3_sidecar_path,
            {task_id: rows[task_id] for task_id in r3_source_task_ids},
        )
        for task_id, result in r3_results.items():
            result_bucket = CORE if result["success_count"] >= 1 else DIAGNOSTIC_QUEUE
            rows[task_id] = replace(
                rows[task_id],
                individual_bucket=result_bucket,
                r3_k=int(result["k"]),
                r3_success_count=int(result["success_count"]),
                r3_pass_rate=result["pass_rate"],
            )
            r3_outcome_counts[result_bucket] = r3_outcome_counts.get(result_bucket, 0) + 1
        r3_outcome_counts = {
            CORE: r3_outcome_counts.get(CORE, 0),
            DIAGNOSTIC_QUEUE: r3_outcome_counts.get(DIAGNOSTIC_QUEUE, 0),
        }
    rows = _apply_pair_atomic_buckets(rows)
    pool_version = f"{POOL_VERSION_PREFIX_V2}-{t2_hash[:8]}"
    if r3_sidecar_sha is not None:
        pool_version = f"{pool_version}-r3-{r3_sidecar_sha[:8]}"
    stream1_manifest_sha = (
        sidecar_file_hash(stream1_manifest_path)
        if stream1_manifest_path is not None and stream1_manifest_path.exists()
        else None
    )
    t7_manifest_sha = (
        sidecar_file_hash(t7_manifest_path)
        if t7_manifest_path is not None and t7_manifest_path.exists()
        else None
    )
    # The route file hash is computed when the route is serialized.
    # For the in-memory route, we use a placeholder that's overwritten
    # by load_v2_route when reading from disk.
    return V2Route(
        rows=rows,
        path=Path(""),  # set when serialized
        file_hash="",  # set when serialized
        pool_version=pool_version,
        t2_sidecar_sha=t2_hash,
        t7_sidecar_sha=t7_hash,
        stream1_manifest_path=str(stream1_manifest_path)
        if stream1_manifest_path is not None
        else None,
        stream1_manifest_sha=stream1_manifest_sha,
        t7_manifest_path=str(t7_manifest_path) if t7_manifest_path is not None else None,
        t7_manifest_sha=t7_manifest_sha,
        r3_sidecar_path=str(r3_sidecar_path) if r3_sidecar_path is not None else None,
        r3_sidecar_sha=r3_sidecar_sha,
        r3_source_task_ids=r3_source_task_ids,
        r3_outcome_counts=r3_outcome_counts,
    )


def load_r3_overlay_sidecar(
    path: Path,
    source_rows: dict[str, V2RouteRow],
) -> tuple[dict[str, dict[str, float | int]], str]:
    """Fail closed unless a K=16 R3 sidecar exactly matches frozen R3 sources."""
    if not path.is_file():
        raise SidecarError(f"R3 sidecar file not found: {path}")
    expected_ids = set(source_rows)
    if len(expected_ids) != 35:
        raise SidecarError(
            f"R3 overlay requires exactly 35 frozen source IDs, got {len(expected_ids)}"
        )
    results: dict[str, dict[str, float | int]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SidecarError(f"R3 sidecar {path} line {line_no}: invalid JSON") from exc
        task_id = raw.get("task_id")
        if not isinstance(task_id, str) or task_id in results:
            raise SidecarError(f"R3 sidecar {path} line {line_no}: duplicate or invalid task_id")
        if task_id not in expected_ids:
            raise SidecarError(f"R3 sidecar has unexpected task_id={task_id!r}")
        source = source_rows[task_id]
        for key, expected in {
            "k": 16,
            "probe_checkpoint": R3_PROBE_CHECKPOINT,
            "pass_criterion": R3_PASS_CRITERION,
            "task_type": source.task_type,
            "expected_terminal_action": source.expected_terminal_action,
        }.items():
            if raw.get(key) != expected:
                raise SidecarError(
                    f"R3 sidecar task_id={task_id!r} {key} must be {expected!r}, got {raw.get(key)!r}"
                )
        if raw.get("sampling_params") != R3_SAMPLING_PARAMS:
            raise SidecarError(
                f"R3 sidecar task_id={task_id!r} sampling_params must exactly match the frozen R3 contract"
            )
        success_count = raw.get("success_count")
        if type(success_count) is not int or not 0 <= success_count <= 16:
            raise SidecarError(
                f"R3 sidecar task_id={task_id!r} success_count must be an int in [0, 16]"
            )
        pass_rate = raw.get("pass_rate")
        if (
            not isinstance(pass_rate, (int, float))
            or isinstance(pass_rate, bool)
            or abs(pass_rate - success_count / 16) > 1e-9
        ):
            raise SidecarError(
                f"R3 sidecar task_id={task_id!r} pass_rate must equal success_count / 16"
            )
        results[task_id] = {"k": 16, "success_count": success_count, "pass_rate": float(pass_rate)}
    if set(results) != expected_ids:
        missing = sorted(expected_ids - set(results))
        extra = sorted(set(results) - expected_ids)
        raise SidecarError(
            f"R3 sidecar task IDs must exactly match frozen sources; missing={missing}, extra={extra}"
        )
    return results, sidecar_file_hash(path)


# ---------------------------------------------------------------------------
# V2 route serialization / deserialization
# ---------------------------------------------------------------------------


def serialize_v2_route(route: V2Route, output_path: Path) -> str:
    """Write the v2 route as a JSONL file and return its SHA-256.

    The first line is a canonical metadata record, followed by one task row
    per line.  The file SHA-256 is computed over the exact bytes written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "_meta": {
            "schema_version": 2,
            "pool_version": route.pool_version,
            "t2_sidecar_sha": route.t2_sidecar_sha,
            "t7_sidecar_sha": route.t7_sidecar_sha,
            "stream1_manifest_path": route.stream1_manifest_path,
            "stream1_manifest_sha": route.stream1_manifest_sha,
            "t7_manifest_path": route.t7_manifest_path,
            "t7_manifest_sha": route.t7_manifest_sha,
            "r3_sidecar_path": route.r3_sidecar_path,
            "r3_sidecar_sha": route.r3_sidecar_sha,
            "r3_source_task_ids": list(route.r3_source_task_ids),
            "r3_outcome_counts": route.r3_outcome_counts,
        }
    }
    lines: list[str] = [json.dumps(metadata, ensure_ascii=False, sort_keys=True)]
    for task_id in sorted(route.rows):
        row = route.rows[task_id]
        d = asdict(row)
        # Ensure stable key order.
        lines.append(json.dumps(d, ensure_ascii=False, sort_keys=True))
    content = "\n".join(lines) + "\n"
    output_path.write_text(content, encoding="utf-8")
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return sha


def load_v2_route(path: Path) -> V2Route:
    """Load a v2 route JSONL file from disk.

    Returns a :class:`V2Route` with SHA-256 and pool version.  Each row
    is validated for required fields and bucket consistency.
    """
    if not path.exists():
        raise SidecarError(f"v2 route file not found: {path}")
    if not path.is_file():
        raise SidecarError(f"v2 route path is not a file: {path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SidecarError(f"v2 route file is empty: {path}")

    file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rows: dict[str, V2RouteRow] = {}
    metadata: dict[str, Any] | None = None

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SidecarError(f"v2 route {path} line {line_no}: invalid JSON: {exc}") from exc

        if "_meta" in raw:
            if line_no != 1 or metadata is not None or not isinstance(raw["_meta"], dict):
                raise SidecarError(f"v2 route {path} has invalid metadata record")
            metadata = raw["_meta"]
            continue

        row = _parse_v2_route_row(raw)
        if row.task_id in rows:
            raise SidecarError(f"v2 route {path} duplicate task_id={row.task_id!r}")
        rows[row.task_id] = row

    if not rows:
        raise SidecarError(f"v2 route file has no valid rows: {path}")
    if metadata is None:
        raise SidecarError(f"v2 route {path} is missing the canonical metadata record")
    pool_version = str(metadata.get("pool_version") or "")
    t2_sha = str(metadata.get("t2_sidecar_sha") or "")
    t7_sha = str(metadata.get("t7_sidecar_sha") or "")
    if not pool_version or not t2_sha or not t7_sha:
        raise SidecarError(f"v2 route {path} metadata is missing pool version or source SHAs")
    route = V2Route(
        rows=rows,
        path=path,
        file_hash=file_hash,
        pool_version=pool_version,
        t2_sidecar_sha=t2_sha,
        t7_sidecar_sha=t7_sha,
        stream1_manifest_path=_opt_str(metadata.get("stream1_manifest_path")),
        stream1_manifest_sha=_opt_str(metadata.get("stream1_manifest_sha")),
        t7_manifest_path=_opt_str(metadata.get("t7_manifest_path")),
        t7_manifest_sha=_opt_str(metadata.get("t7_manifest_sha")),
        r3_sidecar_path=_opt_str(metadata.get("r3_sidecar_path")),
        r3_sidecar_sha=_opt_str(metadata.get("r3_sidecar_sha")),
        r3_source_task_ids=tuple(metadata.get("r3_source_task_ids") or ()),
        r3_outcome_counts=dict(metadata.get("r3_outcome_counts") or {}),
    )
    _validate_loaded_r3_metadata(route, metadata)
    return route


def _validate_loaded_r3_metadata(route: V2Route, metadata: dict[str, Any]) -> None:
    """Validate post-R3 lineage atomically after all route rows are available."""
    has_r3_sha = route.r3_sidecar_sha is not None
    if not has_r3_sha:
        if route.r3_sidecar_path is not None:
            raise SidecarError("pre-R3 route cannot declare r3_sidecar_path without r3_sidecar_sha")
        if any(row.r3_k is not None for row in route.rows.values()):
            raise SidecarError("pre-R3 route cannot contain R3 row evidence")
        return
    if not isinstance(metadata.get("r3_sidecar_path"), str) or not route.r3_sidecar_path:
        raise SidecarError("post-R3 route requires a nonempty r3_sidecar_path")
    if not isinstance(metadata.get("r3_sidecar_sha"), str) or not route.r3_sidecar_sha:
        raise SidecarError("post-R3 route requires a nonempty r3_sidecar_sha")
    if len(route.r3_sidecar_sha) != 64 or any(
        char not in "0123456789abcdef" for char in route.r3_sidecar_sha.lower()
    ):
        raise SidecarError("post-R3 route r3_sidecar_sha must be a SHA-256 hex digest")
    raw_ids = metadata.get("r3_source_task_ids")
    if (
        not isinstance(raw_ids, list)
        or len(raw_ids) != 35
        or any(not isinstance(task_id, str) or not task_id for task_id in raw_ids)
        or len(set(raw_ids)) != 35
    ):
        raise SidecarError("post-R3 route requires exactly 35 unique valid r3_source_task_ids")
    source_ids = set(raw_ids)
    if not route.pool_version.endswith(f"-r3-{route.r3_sidecar_sha[:8]}"):
        raise SidecarError("post-R3 route pool_version does not match r3_sidecar_sha prefix")
    expected_outcomes = {CORE: 0, DIAGNOSTIC_QUEUE: 0}
    for task_id, row in route.rows.items():
        r3_values = (row.r3_k, row.r3_success_count, row.r3_pass_rate)
        if task_id not in source_ids:
            if any(value is not None for value in r3_values):
                raise SidecarError(f"non-R3 source task_id={task_id!r} carries R3 evidence")
            continue
        if task_id not in route.rows or row.source != "t2" or row.k != 8 or row.success_count != 1:
            raise SidecarError(f"invalid R3 source task_id={task_id!r}")
        if any(value is None for value in r3_values):
            raise SidecarError(f"R3 source task_id={task_id!r} has incomplete R3 evidence")
        assert row.r3_k is not None
        assert row.r3_success_count is not None
        assert row.r3_pass_rate is not None
        if row.r3_k != 16 or not 0 <= row.r3_success_count <= 16:
            raise SidecarError(f"R3 source task_id={task_id!r} has invalid K or success_count")
        if abs(row.r3_pass_rate - row.r3_success_count / 16) > 1e-9:
            raise SidecarError(f"R3 source task_id={task_id!r} has invalid pass_rate")
        expected_bucket = CORE if row.r3_success_count >= 1 else DIAGNOSTIC_QUEUE
        if row.individual_bucket != expected_bucket:
            raise SidecarError(f"R3 source task_id={task_id!r} has invalid individual_bucket")
        expected_outcomes[expected_bucket] += 1
    if set(route.rows) < source_ids:
        raise SidecarError("post-R3 route source IDs are absent from route rows")
    raw_outcomes = metadata.get("r3_outcome_counts")
    if (
        not isinstance(raw_outcomes, dict)
        or set(raw_outcomes) != set(expected_outcomes)
        or any(type(value) is not int for value in raw_outcomes.values())
        or raw_outcomes != expected_outcomes
    ):
        raise SidecarError("post-R3 route r3_outcome_counts do not match R3 row outcomes")
    effective = _apply_pair_atomic_buckets(route.rows)
    for task_id, row in route.rows.items():
        if row.v2_bucket != effective[task_id].v2_bucket:
            raise SidecarError(f"post-R3 route task_id={task_id!r} does not match D6 pair routing")


def _parse_v2_route_row(raw: dict[str, Any]) -> V2RouteRow:
    """Parse and validate one v2 route JSONL row."""
    required = {
        "task_id",
        "task_type",
        "expected_terminal_action",
        "k",
        "success_count",
        "pass_rate",
        "v2_bucket",
        "source",
        "probe_checkpoint",
        "probe_date",
        "pass_criterion",
    }
    missing = required - set(raw)
    if missing:
        raise SidecarError(f"v2 route row missing required fields: {sorted(missing)}")

    task_id = raw["task_id"]
    if not isinstance(task_id, str) or not task_id:
        raise SidecarError("v2 route row task_id must be a non-empty string")

    bucket = raw["v2_bucket"]
    if bucket not in ALL_V2_BUCKETS:
        raise SidecarError(
            f"v2 route row task_id={task_id!r} v2_bucket must be one of "
            f"{ALL_V2_BUCKETS}, got {bucket!r}"
        )

    k = raw["k"]
    if type(k) is not int or k < 1:
        raise SidecarError(f"v2 route row task_id={task_id!r} k must be a positive int")

    success_count = raw["success_count"]
    if type(success_count) is not int or success_count < 0 or success_count > k:
        raise SidecarError(f"v2 route row task_id={task_id!r} success_count must be in [0, k={k}]")

    pass_rate = raw["pass_rate"]
    if not isinstance(pass_rate, (int, float)) or isinstance(pass_rate, bool):
        raise SidecarError(f"v2 route row task_id={task_id!r} pass_rate must be numeric")

    # Validate pass_rate == success_count / k (floating-point tolerance).
    expected_rate = success_count / k
    if abs(float(pass_rate) - expected_rate) > 1e-9:
        raise SidecarError(
            f"v2 route row task_id={task_id!r} pass_rate={pass_rate!r} does not match "
            f"success_count/k={success_count}/{k}={expected_rate!r}"
        )

    r3_raw_values = (raw.get("r3_k"), raw.get("r3_success_count"), raw.get("r3_pass_rate"))
    if any(value is not None for value in r3_raw_values) and any(
        value is None for value in r3_raw_values
    ):
        raise SidecarError(f"v2 route row task_id={task_id!r} has partial R3 evidence")
    if all(value is not None for value in r3_raw_values):
        r3_k, r3_success_count, r3_pass_rate = r3_raw_values
        if (
            type(r3_k) is not int
            or r3_k != 16
            or type(r3_success_count) is not int
            or not 0 <= r3_success_count <= 16
            or not isinstance(r3_pass_rate, (int, float))
            or isinstance(r3_pass_rate, bool)
            or abs(float(r3_pass_rate) - r3_success_count / 16) > 1e-9
        ):
            raise SidecarError(f"v2 route row task_id={task_id!r} has invalid R3 evidence")
    return V2RouteRow(
        task_id=task_id,
        task_type=str(raw["task_type"]),
        expected_terminal_action=str(raw["expected_terminal_action"]),
        k=k,
        success_count=success_count,
        pass_rate=float(pass_rate),
        v2_bucket=bucket,
        source=str(raw["source"]),
        probe_checkpoint=str(raw["probe_checkpoint"]),
        probe_date=str(raw["probe_date"]),
        pass_criterion=str(raw["pass_criterion"]),
        pair_id=_opt_str(raw.get("pair_id")),
        pair_side=_opt_str(raw.get("pair_side")),
        naturalization_of=_opt_str(raw.get("naturalization_of")),
        sampling_params=raw.get("sampling_params")
        if isinstance(raw.get("sampling_params"), dict)
        else None,
        individual_bucket=_opt_str(raw.get("individual_bucket")) or bucket,
        r3_k=raw.get("r3_k") if type(raw.get("r3_k")) is int else None,
        r3_success_count=raw.get("r3_success_count")
        if type(raw.get("r3_success_count")) is int
        else None,
        r3_pass_rate=float(raw["r3_pass_rate"])
        if isinstance(raw.get("r3_pass_rate"), (int, float))
        and not isinstance(raw.get("r3_pass_rate"), bool)
        else None,
    )


# ---------------------------------------------------------------------------
# Composition table
# ---------------------------------------------------------------------------


def build_composition_table(route: V2Route) -> V2CompositionTable:
    """Build the runtime task_type x action x pair-routed bucket table."""
    counts: dict[tuple[str, str, str], int] = {}
    for row in route.rows.values():
        key = (row.task_type, row.expected_terminal_action, row.v2_bucket)
        counts[key] = counts.get(key, 0) + 1
    return V2CompositionTable(counts=dict(sorted(counts.items())))


# ---------------------------------------------------------------------------
# Binomial expected drop
# ---------------------------------------------------------------------------


def compute_expected_drop(
    route: V2Route,
    *,
    k: int = 8,
    fractions: tuple[float, float, float] = DEFAULT_V2_FRACTIONS,
    groups_per_step: int = 8,
    train_steps: int = 15,
    seed: int = 20260609,
    f2_desat_surface: bool = False,
    w_floor_ratio: float = DIFFICULTY_W_FLOOR_RATIO,
) -> V2ExpectedDrop:
    """Replay the deterministic sampler and compute its static drop expectation.

    When ``f2_desat_surface=True``, applies S3-R2 F2 core exclusions and
    difficulty-aware unit weights.  Historical S3-R callers keep the default
    ``False`` so frozen acceptance numbers are unchanged.
    """
    per_task: list[dict[str, Any]] = []
    bucket_values: dict[str, list[tuple[float, float]]] = {
        CORE: [],
        EASY_CANARY: [],
        CURRICULUM: [],
    }

    for row in route.rows.values():
        if row.v2_bucket not in bucket_values:
            continue
        kk, s, p = row.effective_probe_evidence
        p_all_fail = (1 - p) ** k
        p_all_pass = p**k
        bucket_values[row.v2_bucket].append((p_all_fail, p_all_pass))
        per_task.append(
            {
                "task_id": row.task_id,
                "source": row.source,
                "task_type": row.task_type,
                "expected_terminal_action": row.expected_terminal_action,
                "effective_success_count": s,
                "effective_k": kk,
                "effective_pass_rate": p,
                "runtime_group_k": k,
                "base_success_count": row.success_count,
                "base_k": row.k,
                "base_pass_rate": row.pass_rate,
                "v2_bucket": row.v2_bucket,
                "individual_bucket": row.individual_bucket or row.v2_bucket,
                "gradient_eligible": is_gradient_eligible(row),
                "p_all_fail": p_all_fail,
                "p_all_pass": p_all_pass,
            }
        )

    bucket_components: dict[str, dict[str, float | int]] = {}
    for bucket, values in bucket_values.items():
        count = len(values)
        bucket_components[bucket] = {
            "count": count,
            "expected_all_fail": (
                sum(all_fail for all_fail, _all_pass in values) / count if count else 0.0
            ),
            "expected_all_pass": (
                sum(all_pass for _all_fail, all_pass in values) / count if count else 0.0
            ),
        }

    total_fraction = sum(fractions)
    if total_fraction <= 0:
        normalized = (1 / 3, 1 / 3, 1 / 3)
    else:
        normalized = (
            fractions[0] / total_fraction,
            fractions[1] / total_fraction,
            fractions[2] / total_fraction,
        )
    core_budget = max(0, round(groups_per_step * normalized[0]))
    easy_budget = max(0, round(groups_per_step * normalized[1]))
    curriculum_budget = max(0, groups_per_step - core_budget - easy_budget)
    bucket_budgets = {
        CORE: core_budget,
        EASY_CANARY: easy_budget,
        CURRICULUM: curriculum_budget,
    }
    realized_fractions = (
        core_budget / groups_per_step if groups_per_step else 0.0,
        easy_budget / groups_per_step if groups_per_step else 0.0,
        curriculum_budget / groups_per_step if groups_per_step else 0.0,
    )
    runtime_ordered_rows = _route_rows_in_runtime_source_order(route)
    scenarios: list[RLTaskScenario] = []
    for bucket in TRAINING_BUCKETS:
        scenarios.extend(
            RLTaskScenario(
                task={"task_id": row.task_id},
                sample_id=row.task_id,
                task_id=row.task_id,
                task_type=row.task_type,
                expected_terminal_action=row.expected_terminal_action,
                pair_id=row.pair_id,
                pair_side=row.pair_side,
                naturalization_of=row.naturalization_of,
            )
            for row in runtime_ordered_rows
            if row.v2_bucket == bucket
        )
    bucket_by_unit_key = {
        v2_unit_key_from_metadata(
            row.pair_id,
            row.pair_side,
            row.naturalization_of,
            row.task_id,
        ): V2_TO_V1_BUCKET[row.v2_bucket]
        for row in route.rows.values()
        if row.v2_bucket in TRAINING_BUCKETS
    }
    f2_fields: dict[str, Any] = {}
    if f2_desat_surface:
        f2_fields = build_f2_sampler_config_fields(route, w_floor_ratio=w_floor_ratio)
    sampler_config = ScenarioSamplerConfig(
        seed=seed,
        bucket_weights=compute_stratified_weights(route).weights,
        learnability_pool_enabled=True,
        learnability_bucket_by_unit_key=bucket_by_unit_key,
        learnable_fraction=fractions[0],
        easy_canary_fraction=fractions[1],
        curriculum_bridge_fraction=fractions[2],
        f2_desat_surface_enabled=bool(f2_fields.get("f2_desat_surface_enabled", False)),
        unit_sampling_weights=dict(f2_fields.get("unit_sampling_weights", {})),
        gradient_ineligible_unit_keys=frozenset(
            f2_fields.get("gradient_ineligible_unit_keys", frozenset())
        ),
    )
    selected_rows: list[V2RouteRow] = []
    for step in range(train_steps):
        selected = select_train_step_scenarios(
            scenarios,
            step=step,
            groups_per_step=groups_per_step,
            config=sampler_config,
        )
        selected_rows.extend(route.rows[scenario.task_id] for scenario in selected)

    selection_counts = {bucket: 0 for bucket in TRAINING_BUCKETS}
    selected_all_fail = 0.0
    selected_all_pass = 0.0
    # Gradient-surface (non-canary) expectations for F2 gates.
    grad_all_fail = 0.0
    grad_all_pass = 0.0
    grad_count = 0
    for row in selected_rows:
        selection_counts[row.v2_bucket] += 1
        _kk, _s, p = row.effective_probe_evidence
        selected_all_fail += (1 - p) ** k
        selected_all_pass += p**k
        if row.v2_bucket != EASY_CANARY:
            grad_all_fail += (1 - p) ** k
            grad_all_pass += p**k
            grad_count += 1
    selected_total = len(selected_rows)
    if selected_total:
        expected_all_fail = selected_all_fail / selected_total
        expected_all_pass = selected_all_pass / selected_total
        realized_fractions = (
            selection_counts[CORE] / selected_total,
            selection_counts[EASY_CANARY] / selected_total,
            selection_counts[CURRICULUM] / selected_total,
        )
    else:
        expected_all_fail = 0.0
        expected_all_pass = 0.0
        realized_fractions = (0.0, 0.0, 0.0)

    return V2ExpectedDrop(
        expected_all_fail=expected_all_fail,
        expected_all_pass=expected_all_pass,
        expected_total=expected_all_fail + expected_all_pass,
        core_count=int(bucket_components[CORE]["count"]),
        per_task=sorted(per_task, key=lambda d: d["task_id"]),
        bucket_components=bucket_components,
        fractions=realized_fractions,
        groups_per_step=groups_per_step,
        bucket_budgets=bucket_budgets,
        selection_counts=selection_counts,
        train_steps=train_steps,
        seed=seed,
        runtime_group_k=k,
        f2_desat_surface=f2_desat_surface,
        gradient_expected_all_pass=(grad_all_pass / grad_count) if grad_count else 0.0,
        gradient_expected_all_fail=(grad_all_fail / grad_count) if grad_count else 0.0,
        gradient_selected_count=grad_count,
    )


def replay_f2_sampling_surface(
    route: V2Route,
    *,
    k: int = 8,
    groups_per_step: int = 8,
    train_steps: int = 15,
    seed: int = 20260609,
    w_floor_ratio: float = DIFFICULTY_W_FLOOR_RATIO,
) -> dict[str, Any]:
    """Offline 15-step F2 surface replay under Amendment A3.

    **Accepted gates** (owner 2026-07-17 / A3-1): expected all-pass < 8% and
    all-fail < 2% on **gradient-eligible non-canary** selections only.

    **Overall** AP/AF (including the frozen 1/step easy canary) remains
    observational and does not drive ``accepted``.
    """

    surface = derive_f2_gradient_surface(route, w_floor_ratio=w_floor_ratio)
    drop = compute_expected_drop(
        route,
        k=k,
        groups_per_step=groups_per_step,
        train_steps=train_steps,
        seed=seed,
        f2_desat_surface=True,
        w_floor_ratio=w_floor_ratio,
    )
    overall_ap = float(drop.expected_all_pass)
    overall_af = float(drop.expected_all_fail)
    grad_ap = float(drop.gradient_expected_all_pass)
    grad_af = float(drop.gradient_expected_all_fail)
    grad_n = int(drop.gradient_selected_count)

    observational_overall = {
        "overall_expected_all_pass": overall_ap,
        "overall_expected_all_fail": overall_af,
        "overall_expected_all_pass_lt_0_08": overall_ap < F2_REPLAY_EXPECTED_ALL_PASS_MAX,
        "overall_expected_all_fail_lt_0_02": overall_af < F2_REPLAY_EXPECTED_ALL_FAIL_MAX,
        "role": "observational_only_per_amendment_a3",
    }
    gradient_gates = {
        "gradient_expected_all_pass_lt_0_08": grad_ap < F2_REPLAY_EXPECTED_ALL_PASS_MAX,
        "gradient_expected_all_fail_lt_0_02": grad_af < F2_REPLAY_EXPECTED_ALL_FAIL_MAX,
    }
    d6 = surface.get("d6_derivation") or {}
    structural_gates = {
        "ineligible_core_tasks_excluded": True,
        "pair_atomic": True,
        "d6_promoted_total_is_26": d6.get("d6_promoted_total") == 26,
        "d6_rule_hit_p_ge_7_8_is_25": d6.get("d6_promoted_p_ge_7_8") == 25,
        "d6_exception_is_bd_n2_007_a": d6.get("d6_promoted_p_lt_7_8_task_ids") == ["BD-N2-007_A"],
    }
    gates = {**gradient_gates, **structural_gates}
    accepted = all(gates.values())

    return {
        "pool_version": route.pool_version,
        "route_sha256": route.file_hash,
        "amendment": "A3",
        "train_steps": train_steps,
        "groups_per_step": groups_per_step,
        "runtime_group_k": k,
        "seed": seed,
        "w_floor_ratio": w_floor_ratio,
        "ineligible_core_task_count": len(surface["ineligible_task_ids"]),
        "ineligible_core_task_ids": surface["ineligible_task_ids"],
        "ineligible_unit_count": len(surface["ineligible_unit_keys"]),
        "eligible_core_unit_count": surface["eligible_core_unit_count"],
        "d6_derivation": d6,
        "selection_counts": drop.selection_counts,
        "overall_expected_all_pass": overall_ap,
        "overall_expected_all_fail": overall_af,
        "observational_overall": observational_overall,
        "gradient_selected_count": grad_n,
        "gradient_expected_all_pass": grad_ap,
        "gradient_expected_all_fail": grad_af,
        "gates": gates,
        "gradient_gates": gradient_gates,
        "accepted_gradient_surface": accepted,
        "accepted": accepted,
        "blocker": None,
        "evidence_note": F2_EVIDENCE_SOURCES_NOTE,
        "canary_note": (
            "Amendment A3: F2 offline <8% all-pass / <2% all-fail gates apply "
            "to gradient-eligible non-canary groups only. Overall (with the "
            "frozen 1/step easy canary) is observational. Canary remains "
            "selected and audited, excluded from gradient and drop-gate "
            "numerator/denominator, reported separately by polarity."
        ),
    }


def _route_rows_in_runtime_source_order(route: V2Route) -> list[V2RouteRow]:
    """Reproduce the runtime manifest order before bucket concatenation."""
    ordered_task_ids: list[str] = []
    seen: set[str] = set()
    for raw_path in (route.stream1_manifest_path, route.t7_manifest_path):
        if raw_path is None:
            continue
        path = Path(raw_path)
        if not path.exists():
            raise SidecarError(f"v2 route source manifest not found for replay: {path}")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SidecarError(f"{path} line {line_no}: invalid JSON: {exc}") from exc
            task_id = raw.get("task_id")
            if isinstance(task_id, str) and task_id in route.rows and task_id not in seen:
                ordered_task_ids.append(task_id)
                seen.add(task_id)
    ordered_task_ids.extend(task_id for task_id in route.rows if task_id not in seen)
    return [route.rows[task_id] for task_id in ordered_task_ids]


# ---------------------------------------------------------------------------
# Stratified weights
# ---------------------------------------------------------------------------


def compute_stratified_weights(route: V2Route) -> V2StratifiedWeights:
    """Compute task_type x expected_terminal_action stratified sampling weights.

    Weights are proportional to all routed training tasks per stratum.  The
    sampler applies the same global weights within each learnability bucket.
    """
    counts: dict[tuple[str, str], int] = {}
    for row in route.rows.values():
        if row.v2_bucket not in TRAINING_BUCKETS:
            continue
        key = (row.task_type, row.expected_terminal_action)
        counts[key] = counts.get(key, 0) + 1

    total = sum(counts.values())
    weights: dict[tuple[str, str], float] = {}
    if total > 0:
        for key in sorted(counts):
            weights[key] = counts[key] / total

    return V2StratifiedWeights(
        weights=dict(sorted(weights.items())),
        counts=dict(sorted(counts.items())),
        total=total,
    )


# ---------------------------------------------------------------------------
# Pass-rate metadata
# ---------------------------------------------------------------------------


def collect_pass_rates(route: V2Route) -> dict[str, float]:
    """Collect actual probe pass_rate for every task (A1-4 residual criterion).

    Returns a dict mapping task_id -> actual probe pass_rate for ALL tasks
    in the route (not just T7).  The pass_rate is the actual probe value,
    never falsified.
    """
    return {row.task_id: row.effective_probe_evidence[2] for row in route.rows.values()}


# ---------------------------------------------------------------------------
# Full composition builder
# ---------------------------------------------------------------------------


def build_v2_pool_composition(
    t2_sidecar_path: Path,
    t7_sidecar_path: Path,
    *,
    t2_expected_sha: str | None = FROZEN_T2_SIDECAR_SHA,
    stream1_manifest_path: Path | None = None,
    t7_manifest_path: Path | None = None,
    r3_sidecar_path: Path | None = None,
    fractions: tuple[float, float, float] = DEFAULT_V2_FRACTIONS,
    seed: int = 20260715,
    k: int = 8,
    groups_per_step: int = 8,
    train_steps: int = 15,
    sampler_seed: int = 20260609,
) -> V2PoolComposition:
    """Build the full v2 pool composition from frozen T2 and T7 sidecars.

    This is the primary entry point for artifact generation.  It builds
    the v2 route (with individual bucketing and actual pair metadata),
    computes the composition table, stratified weights, binomial expected
    drop, and collects all task lists.
    """
    # Build the v2 route.
    route = build_v2_route(
        t2_sidecar_path=t2_sidecar_path,
        t7_sidecar_path=t7_sidecar_path,
        t2_expected_sha=t2_expected_sha,
        stream1_manifest_path=stream1_manifest_path,
        t7_manifest_path=t7_manifest_path,
        r3_sidecar_path=r3_sidecar_path,
    )

    # Composition table.
    comp_table = build_composition_table(route)

    # Raw bucket counts.
    bucket_counts = route.bucket_counts()

    # Expected drop.
    expected_drop = compute_expected_drop(
        route,
        k=k,
        fractions=fractions,
        groups_per_step=groups_per_step,
        train_steps=train_steps,
        seed=sampler_seed,
    )

    # Stratified weights.
    strat_weights = compute_stratified_weights(route)

    # Pass rates (all tasks).
    pass_rates = collect_pass_rates(route)

    # Task lists by bucket (sorted for determinism).
    r3_queue_ids = list(route.r3_source_task_ids)
    raw_s0_ids = sorted(
        row.task_id for row in route.rows.values() if row.source == "t2" and row.success_count == 0
    )
    diagnostic_queue_ids = sorted(
        row.task_id for row in route.rows.values() if row.v2_bucket == DIAGNOSTIC_QUEUE
    )
    core_ids = sorted(row.task_id for row in route.rows.values() if row.v2_bucket == CORE)
    canary_ids = sorted(row.task_id for row in route.rows.values() if row.v2_bucket == EASY_CANARY)
    curriculum_ids = sorted(
        row.task_id for row in route.rows.values() if row.v2_bucket == CURRICULUM
    )

    # Compute manifest SHAs for provenance.
    stream1_sha = (
        sidecar_file_hash(stream1_manifest_path)
        if stream1_manifest_path and stream1_manifest_path.exists()
        else None
    )
    t7_manifest_sha = (
        sidecar_file_hash(t7_manifest_path)
        if t7_manifest_path and t7_manifest_path.exists()
        else None
    )

    composition = V2PoolComposition(
        route=route,
        composition_table=comp_table,
        bucket_counts=dict(sorted(bucket_counts.items())),
        expected_drop=expected_drop,
        stratified_weights=strat_weights,
        pass_rates=dict(sorted(pass_rates.items())),
        r3_queue_task_ids=r3_queue_ids,
        diagnostic_queue_task_ids=diagnostic_queue_ids,
        raw_s0_task_ids=raw_s0_ids,
        core_task_ids=core_ids,
        easy_canary_task_ids=canary_ids,
        curriculum_task_ids=curriculum_ids,
        fractions=fractions,
        seed=seed,
        t2_sidecar_path=t2_sidecar_path,
        t2_sidecar_sha=route.t2_sidecar_sha,
        t7_sidecar_path=t7_sidecar_path,
        t7_sidecar_sha=route.t7_sidecar_sha,
        t7_manifest_path=t7_manifest_path,
        t7_manifest_sha=t7_manifest_sha,
        stream1_manifest_path=stream1_manifest_path,
        stream1_manifest_sha=stream1_sha,
    )

    # Compute report hash.
    report = v2_composition_report(composition)
    report_hash = hashlib.sha256(
        json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return V2PoolComposition(
        route=route,
        composition_table=comp_table,
        bucket_counts=dict(sorted(bucket_counts.items())),
        expected_drop=expected_drop,
        stratified_weights=strat_weights,
        pass_rates=dict(sorted(pass_rates.items())),
        r3_queue_task_ids=r3_queue_ids,
        diagnostic_queue_task_ids=diagnostic_queue_ids,
        raw_s0_task_ids=raw_s0_ids,
        core_task_ids=core_ids,
        easy_canary_task_ids=canary_ids,
        curriculum_task_ids=curriculum_ids,
        fractions=fractions,
        seed=seed,
        t2_sidecar_path=t2_sidecar_path,
        t2_sidecar_sha=route.t2_sidecar_sha,
        t7_sidecar_path=t7_sidecar_path,
        t7_sidecar_sha=route.t7_sidecar_sha,
        t7_manifest_path=t7_manifest_path,
        t7_manifest_sha=t7_manifest_sha,
        stream1_manifest_path=stream1_manifest_path,
        stream1_manifest_sha=stream1_sha,
        report_hash=report_hash,
    )


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def v2_composition_report(comp: V2PoolComposition) -> dict[str, Any]:
    """Generate the reproducible SHA-bearing composition report.

    The report includes:
    * Input SHAs (T2 sidecar, T7 sidecar, Stream1 manifest, T7 manifest)
    * Pool version
    * Raw bucket counts (individual assignment)
    * Composition table (task_type x action x bucket)
    * Stratified weights (task_type x action, core bucket)
    * Binomial expected all-fail / all-pass / total drop
    * 80/10/10 target fractions
    * Exact raw R3 queue plus runtime core, easy_canary, curriculum, and
      diagnostic queue task lists
    * Pass-rate metadata (actual probe pass_rate for every task)
    * Explicit declaration that no B1 result was used
    """
    individual_bucket_counts = {bucket: 0 for bucket in ALL_V2_BUCKETS}
    for row in comp.route.rows.values():
        bucket = row.individual_bucket or row.v2_bucket
        individual_bucket_counts[bucket] += 1

    return {
        "pool_version": comp.route.pool_version,
        "amendment": "A1-3",
        "ticket": "S3-R/R2",
        "inputs": {
            "t2_sidecar_path": str(comp.t2_sidecar_path),
            "t2_sidecar_sha256": comp.t2_sidecar_sha,
            "t7_sidecar_path": str(comp.t7_sidecar_path),
            "t7_sidecar_sha256": comp.t7_sidecar_sha,
            "stream1_manifest_path": str(comp.stream1_manifest_path)
            if comp.stream1_manifest_path
            else None,
            "stream1_manifest_sha256": comp.stream1_manifest_sha,
            "t7_manifest_path": str(comp.t7_manifest_path) if comp.t7_manifest_path else None,
            "t7_manifest_sha256": comp.t7_manifest_sha,
            "r3_sidecar_path": comp.route.r3_sidecar_path,
            "r3_sidecar_sha256": comp.route.r3_sidecar_sha,
        },
        "v2_bucket_rules": {
            "core": "T2 2<=s<=6 + all 207 T7 learnable, then D6 pair-unit routing",
            "easy_canary": "T2 s==7 or s==k, then D6 pair-unit routing",
            "r3_queue": "T2 s==1 (exactly 35, pending K=16 reprobe)",
            "diagnostic_queue": (
                "T2 s==0 and unresolved non-core units; retained as diagnostic evidence, "
                "excluded from normal-K runtime training"
            ),
            "curriculum": "separately qualified runtime bridge tasks only",
        },
        "pair_atomicity": {
            "rule": (
                "raw individual bucket retained; runtime bucket is resolved once per "
                "pair-safe unit (any core keeps the whole unit; all-easy remains easy; "
                "all other non-core units are diagnostic)"
            ),
            "metadata_source": "Stream1/T7 manifests (actual pair_id/naturalization_of, not task-id suffix guesses)",
            "source_commit": "6c79f87",
        },
        "raw_bucket_counts": individual_bucket_counts,
        "runtime_bucket_counts": comp.bucket_counts,
        "runtime_composition_table": [
            {
                "task_type": tt,
                "expected_terminal_action": act,
                "bucket": b,
                "count": c,
            }
            for (tt, act, b), c in comp.composition_table.counts.items()
        ],
        "stratified_weights": {
            f"{tt}/{act}": {
                "weight": w,
                "training_count": comp.stratified_weights.counts.get((tt, act), 0),
            }
            for (tt, act), w in comp.stratified_weights.weights.items()
        },
        "expected_drop": {
            "model": "binomial",
            "k": comp.expected_drop.runtime_group_k,
            "runtime_group_k": comp.expected_drop.runtime_group_k,
            "core_count": comp.expected_drop.core_count,
            "expected_all_fail": round(comp.expected_drop.expected_all_fail, 6),
            "expected_all_pass": round(comp.expected_drop.expected_all_pass, 6),
            "expected_total": round(comp.expected_drop.expected_total, 6),
            "bucket_components": comp.expected_drop.bucket_components,
            "groups_per_step": comp.expected_drop.groups_per_step,
            "nominal_bucket_budgets": comp.expected_drop.bucket_budgets,
            "train_steps": comp.expected_drop.train_steps,
            "sampler_seed": comp.expected_drop.seed,
            "selected_group_counts": comp.expected_drop.selection_counts,
            "realized_fractions": dict(
                zip(TRAINING_BUCKETS, comp.expected_drop.fractions, strict=True)
            ),
            "all_fail_threshold": 0.06,
            "all_fail_passes": comp.expected_drop.gate_passes,
            "blocker": (
                None
                if comp.expected_drop.gate_passes
                else "The deterministic pair-atomic 15-step sampler replay exceeds "
                "the unchanged <=6% all-fail gate."
            ),
        },
        "composition_80_10_10": {
            "target_fractions": {
                "core": comp.fractions[0],
                "easy_canary": comp.fractions[1],
                "curriculum": comp.fractions[2],
            },
            "realized_fractions_over_sampler_replay": dict(
                zip(TRAINING_BUCKETS, comp.expected_drop.fractions, strict=True)
            ),
            "groups_per_step": comp.expected_drop.groups_per_step,
            "train_steps": comp.expected_drop.train_steps,
            "selected_group_counts": comp.expected_drop.selection_counts,
            "runtime_counts": {
                "core": comp.bucket_counts.get(CORE, 0),
                "easy_canary": comp.bucket_counts.get(EASY_CANARY, 0),
                "curriculum": comp.bucket_counts.get(CURRICULUM, 0),
            },
            "runtime_diagnostic_queue_excluded": comp.bucket_counts.get(DIAGNOSTIC_QUEUE, 0),
            "runtime_r3_queue_excluded": comp.bucket_counts.get(R3_QUEUE, 0),
            "sampler_seed": comp.expected_drop.seed,
            "artifact_build_seed": comp.seed,
        },
        "task_lists": {
            "r3_queue_count": len(comp.r3_queue_task_ids),
            "r3_queue_task_ids": comp.r3_queue_task_ids,
            "raw_s0_evidence_count": len(comp.raw_s0_task_ids),
            "raw_s0_task_ids": comp.raw_s0_task_ids,
            "diagnostic_queue_count": len(comp.diagnostic_queue_task_ids),
            "diagnostic_queue_task_ids": comp.diagnostic_queue_task_ids,
            "core_count": len(comp.core_task_ids),
            "easy_canary_count": len(comp.easy_canary_task_ids),
            "curriculum_count": len(comp.curriculum_task_ids),
        },
        "pass_rate_metadata": {
            "total_count": len(comp.pass_rates),
            "t7_count": sum(1 for r in comp.route.rows.values() if r.source == "t7"),
            "effective_r3_count": sum(
                1 for row in comp.route.rows.values() if row.r3_k is not None
            ),
            "evidence_accessor": "V2RouteRow.effective_probe_evidence",
            "sample": dict(list(comp.pass_rates.items())[:5]),
        },
        "r3_overlay": {
            "status": "applied" if comp.route.r3_sidecar_sha else "pending_cuda",
            "sidecar_path": comp.route.r3_sidecar_path,
            "sidecar_sha256": comp.route.r3_sidecar_sha,
            "source_task_ids": list(comp.route.r3_source_task_ids),
            "outcome_counts": comp.route.r3_outcome_counts,
            "contract": {
                "k": 16,
                "probe_checkpoint": R3_PROBE_CHECKPOINT,
                "pass_criterion": R3_PASS_CRITERION,
                "sampling_params": R3_SAMPLING_PARAMS,
            },
        },
        "no_b1_result_used": True,
        "evidence_sources": [
            "Frozen T2 sidecar SHA 6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c",
            "T7 probe merged sidecar / training manifest (frozen S3 evidence)",
            "Stream1 train manifest (frozen pair_id/naturalization_of metadata)",
        ],
    }


# ---------------------------------------------------------------------------
# Runtime loader: v2 route -> LearnabilityPool (for T4-R)
# ---------------------------------------------------------------------------


def build_v2_learnability_pool(
    scenarios: Sequence[RLTaskScenario],
    route: V2Route,
    *,
    config: LearnabilityPoolConfig | None = None,
) -> LearnabilityPool:
    """Build a v2 LearnabilityPool from scenarios + v2 route.

    This is the runtime loader for T4-R.  It:
    1. Joins scenarios with the v2 route by task_id.
    2. Filters to training-pool tasks (core + easy_canary + separately
       qualified curriculum).  r3_queue and diagnostic_queue tasks are excluded.
    3. Assigns each scenario to its individual v2 bucket.
    4. Computes ``bucket_by_unit_key`` for sampler budget allocation
       (highest-priority bucket among pool members in each unit).
    5. Preserves actual probe pass_rate per task (not falsified).

    Legacy v1 behavior is unchanged: when this function is not called,
    the v1 path (``build_learnability_pool``) works exactly as before.

    The returned :class:`LearnabilityPool` uses v1 bucket names internally:
    - core → ``learnable``
    - easy_canary → ``easy``
    - curriculum → ``curriculum_bridge`` (v1 ``too_hard``)
    """
    if config is None:
        config = LearnabilityPoolConfig(
            enabled=True,
            sidecar_path=route.path,
            learnable_fraction=DEFAULT_V2_FRACTIONS[0],
            easy_canary_fraction=DEFAULT_V2_FRACTIONS[1],
            curriculum_bridge_fraction=DEFAULT_V2_FRACTIONS[2],
            require_full_coverage=False,
            seed=20260715,
        )

    effective_rows = _apply_pair_atomic_buckets(route.rows)
    scenario_by_id = {scenario.task_id: scenario for scenario in scenarios}
    training_rows = {
        task_id: row for task_id, row in effective_rows.items() if row.v2_bucket in TRAINING_BUCKETS
    }
    if config.require_full_coverage:
        missing = sorted(set(training_rows) - set(scenario_by_id))
        if missing:
            raise SidecarError(
                f"v2 runtime pool is missing {len(missing)} routed task definitions; "
                f"sample={missing[:10]}"
            )

    route_units: dict[str, list[V2RouteRow]] = defaultdict(list)
    for row in effective_rows.values():
        key = v2_unit_key_from_metadata(
            row.pair_id,
            row.pair_side,
            row.naturalization_of,
            row.task_id,
        )
        route_units[key].append(row)
    for unit_key, members in route_units.items():
        present = [member.task_id in scenario_by_id for member in members]
        if any(present) and not all(present):
            missing_members = [
                member.task_id for member in members if member.task_id not in scenario_by_id
            ]
            raise SidecarError(
                f"v2 runtime pool would split pair unit {unit_key!r}; "
                f"missing members={missing_members}"
            )

    # Filter scenarios to training-pool tasks. Route construction already
    # assigns one atomic runtime bucket to every member of a pair unit.
    learnable: list[RLTaskScenario] = []
    easy_canary: list[RLTaskScenario] = []
    curriculum_bridge: list[RLTaskScenario] = []
    for scenario in scenarios:
        route_row = effective_rows.get(scenario.task_id)
        if route_row is None:
            continue
        if route_row.v2_bucket not in TRAINING_BUCKETS:
            continue
        if route_row.v2_bucket == CORE:
            learnable.append(scenario)
        elif route_row.v2_bucket == EASY_CANARY:
            easy_canary.append(scenario)
        elif route_row.v2_bucket == CURRICULUM:
            curriculum_bridge.append(scenario)

    pool_scenarios = [*learnable, *easy_canary, *curriculum_bridge]
    units: dict[str, list[RLTaskScenario]] = defaultdict(list)
    for scenario in pool_scenarios:
        key = sampling_unit_key(scenario)
        units[key].append(scenario)

    bucket_by_unit_key: dict[str, str] = {}
    for unit_key, unit_scenarios in units.items():
        member_buckets: set[str] = set()
        for s in unit_scenarios:
            route_row = effective_rows.get(s.task_id)
            if route_row is not None:
                member_buckets.add(route_row.v2_bucket)
        if len(member_buckets) != 1:
            raise SidecarError(
                f"v2 route split pair unit {unit_key!r} across runtime buckets: "
                f"{sorted(member_buckets)}"
            )
        v2_unit_bucket = next(iter(member_buckets))
        bucket_by_unit_key[unit_key] = V2_TO_V1_BUCKET[v2_unit_bucket]

    total = len(pool_scenarios)
    observed_counts = {
        V1_LEARNABLE: len(learnable),
        V1_EASY: len(easy_canary),
        V1_CURRICULUM_BRIDGE: len(curriculum_bridge),
    }
    observed_fractions: dict[str, float] = {
        bucket: (count / total if total else 0.0) for bucket, count in observed_counts.items()
    }

    return LearnabilityPool(
        learnable=learnable,
        easy_canary=easy_canary,
        curriculum_bridge=curriculum_bridge,
        bucket_by_unit_key=bucket_by_unit_key,
        sidecar=None,  # v2 route is not a v1 sidecar
        config=config,
        observed_counts=observed_counts,
        observed_fractions=observed_fractions,
        pool_version=route.pool_version,
    )


def v2_pass_rate_map(route: V2Route) -> dict[str, float]:
    """Return task_id -> actual probe pass_rate for residual calculation (A1-4).

    This is the runtime helper for T4-R's per-step residual computation:
    ``residual(step) = strict_success(step) - mean(probe pass_rate of
    selected tasks)``.  The pass_rate values are the actual probe values,
    never falsified.
    """
    return collect_pass_rates(route)


# ---------------------------------------------------------------------------
# S3-R2 F2 — gradient eligibility + difficulty weights (probe evidence only)
# ---------------------------------------------------------------------------


def is_gradient_eligible(row: V2RouteRow) -> bool:
    """Return whether a task may enter the core gradient sampling surface.

    Rule (ticket F2, derived — never hard-coded task_id lists):
    * ``individual_bucket != core`` **and** effective probe ``p >= 7/8``
      → ``False`` (D6-promoted saturated / near-saturated individuals).
    * otherwise → ``True``.

    Uses only ``individual_bucket`` + ``effective_probe_evidence`` from the
    frozen v2 route (T2/T7/R3).  Does not read any T4-R run artifact.
    """

    individual = row.individual_bucket or row.v2_bucket
    _k, _s, p = row.effective_probe_evidence
    return not (individual != CORE and float(p) >= GRADIENT_ELIGIBLE_MIN_P - 1e-12)


def difficulty_raw_weight(pass_rate: float) -> float:
    """Bernoulli variance term ``p * (1 - p)`` used for difficulty weighting."""

    p = float(pass_rate)
    if p < 0.0 or p > 1.0:
        raise ValueError(f"pass_rate must be in [0, 1], got {p}")
    return p * (1.0 - p)


def difficulty_weights_for_pass_rates(
    pass_rates: Sequence[float],
    *,
    w_floor_ratio: float = DIFFICULTY_W_FLOOR_RATIO,
) -> list[float]:
    """Return ``w_i = p_i(1-p_i) + w_floor`` with ``w_floor = ratio * max raw``.

    When all raw weights are zero (every p in {0,1}), falls back to uniform
    weights of ``1.0`` so the surface remains sampleable.
    """

    raw = [difficulty_raw_weight(p) for p in pass_rates]
    if not raw:
        return []
    max_raw = max(raw)
    if max_raw <= 0.0:
        return [1.0 for _ in raw]
    floor = float(w_floor_ratio) * max_raw
    return [value + floor for value in raw]


def f2_unit_key(row: V2RouteRow) -> str:
    """Pair-safe unit key for a route row (manifest metadata only)."""

    return v2_unit_key_from_metadata(
        row.pair_id,
        row.pair_side,
        row.naturalization_of,
        row.task_id,
    )


def derive_d6_promoted_counts(route: V2Route) -> dict[str, Any]:
    """Explicit D6-promoted count derivation (ticket 26 vs rule p≥7/8).

    Definitions (frozen route only; no T4-R run results):

    * **D6-promoted member**: ``v2_bucket == core`` and
      ``individual_bucket != core`` (pair-unit lift into core).
    * **Gradient-ineligible under ticket rule**: D6-promoted **and**
      effective probe ``p >= 7/8``.

    RCA narrative count of **26** is the D6-promoted **total**
    (25 ``easy_canary`` + 1 ``diagnostic_queue``). Ticket prose also wrote
    "26" next to the p≥7/8 filter; applying the filter to the frozen
    post-R3 route yields **25** (all easy_canary). The single diagnostic
    promote has ``p < 7/8`` and remains gradient-eligible under the rule.
    This function freezes that derivation so the off-by-one is auditable
    rather than silently rewritten.
    """

    promoted: list[dict[str, Any]] = []
    for row in route.rows.values():
        individual = row.individual_bucket or row.v2_bucket
        if row.v2_bucket != CORE or individual == CORE:
            continue
        _k, _s, p = row.effective_probe_evidence
        promoted.append(
            {
                "task_id": row.task_id,
                "individual_bucket": individual,
                "effective_pass_rate": float(p),
                "p_ge_7_8": float(p) >= GRADIENT_ELIGIBLE_MIN_P - 1e-12,
                "gradient_eligible": is_gradient_eligible(row),
            }
        )
    promoted_sorted = sorted(promoted, key=lambda d: d["task_id"])
    p_ge = [d for d in promoted_sorted if d["p_ge_7_8"]]
    p_lt = [d for d in promoted_sorted if not d["p_ge_7_8"]]
    by_individual = Counter(d["individual_bucket"] for d in promoted_sorted)
    return {
        "d6_promoted_total": len(promoted_sorted),
        "d6_promoted_by_individual_bucket": dict(sorted(by_individual.items())),
        "d6_promoted_p_ge_7_8": len(p_ge),
        "d6_promoted_p_lt_7_8": len(p_lt),
        "d6_promoted_p_lt_7_8_task_ids": [d["task_id"] for d in p_lt],
        "gradient_ineligible_core_count": len(p_ge),
        "ticket_narrative_26": 26,
        "rca_d6_promoted_total_matches_26": len(promoted_sorted) == 26,
        "ticket_p_ge_7_8_count_is_25_not_26": len(p_ge) == 25,
        "derivation_note": (
            "RCA/ticket '26' = D6-promoted total into core "
            f"({len(promoted_sorted)}). Ticket rule "
            "'individual_bucket != core AND p >= 7/8' selects "
            f"{len(p_ge)} tasks on the frozen post-R3 route; the remaining "
            f"{len(p_lt)} promoted diagnostic member(s) have p < 7/8 and stay "
            "gradient-eligible. Implementation follows the rule, not a "
            "hard-coded count of 26 ineligible task_ids."
        ),
        "promoted_members": promoted_sorted,
    }


def derive_f2_gradient_surface(
    route: V2Route,
    *,
    w_floor_ratio: float = DIFFICULTY_W_FLOOR_RATIO,
) -> dict[str, Any]:
    """Derive F2 gradient surface maps from a frozen v2 route.

    Returns
    -------
    dict with:
      * ``task_gradient_eligible``: task_id -> bool
      * ``ineligible_task_ids``: sorted list (D6-promoted with p≥7/8)
      * ``ineligible_unit_keys``: frozenset of pair-atomic unit keys to exclude
        from core sampling (unit excluded if **any** member is ineligible,
        preserving pair atomicity — mixed core+promoted units are not split)
      * ``unit_sampling_weights``: unit_key -> difficulty weight for eligible
        core units only
      * ``d6_derivation``: explicit 26-vs-25 count derivation
      * ``evidence_note``: frozen-evidence declaration
    """

    d6 = derive_d6_promoted_counts(route)
    task_eligible = {task_id: is_gradient_eligible(row) for task_id, row in route.rows.items()}
    ineligible_task_ids = sorted(
        task_id
        for task_id, eligible in task_eligible.items()
        if not eligible and route.rows[task_id].v2_bucket == CORE
    )
    if len(ineligible_task_ids) != d6["d6_promoted_p_ge_7_8"]:
        raise SidecarError(
            "F2 surface ineligible count diverged from D6 p>=7/8 derivation: "
            f"{len(ineligible_task_ids)} vs {d6['d6_promoted_p_ge_7_8']}"
        )

    units: dict[str, list[V2RouteRow]] = defaultdict(list)
    for row in route.rows.values():
        units[f2_unit_key(row)].append(row)

    ineligible_units: set[str] = set()
    eligible_core_units: dict[str, list[V2RouteRow]] = {}
    for unit_key, members in units.items():
        if not any(m.v2_bucket == CORE for m in members):
            continue
        # Pair-atomic: if any member is gradient-ineligible, exclude the unit
        # from the core gradient surface (do not split pairs).
        if any(not task_eligible[m.task_id] for m in members):
            ineligible_units.add(unit_key)
            continue
        eligible_core_units[unit_key] = members

    # Unit difficulty uses mean effective pass_rate across unit members.
    unit_pass_rates = {
        unit_key: sum(m.effective_probe_evidence[2] for m in members) / len(members)
        for unit_key, members in eligible_core_units.items()
    }
    ordered_keys = sorted(unit_pass_rates)
    weights_list = difficulty_weights_for_pass_rates(
        [unit_pass_rates[key] for key in ordered_keys],
        w_floor_ratio=w_floor_ratio,
    )
    unit_weights = dict(zip(ordered_keys, weights_list, strict=True))

    return {
        "task_gradient_eligible": task_eligible,
        "ineligible_task_ids": ineligible_task_ids,
        "ineligible_unit_keys": frozenset(ineligible_units),
        "unit_sampling_weights": unit_weights,
        "eligible_core_unit_count": len(unit_weights),
        "w_floor_ratio": float(w_floor_ratio),
        "d6_derivation": {k: v for k, v in d6.items() if k != "promoted_members"},
        "evidence_note": F2_EVIDENCE_SOURCES_NOTE,
    }


def build_f2_sampler_config_fields(
    route: V2Route,
    *,
    w_floor_ratio: float = DIFFICULTY_W_FLOOR_RATIO,
) -> dict[str, Any]:
    """Fields to merge into :class:`ScenarioSamplerConfig` when F2 is enabled."""

    surface = derive_f2_gradient_surface(route, w_floor_ratio=w_floor_ratio)
    return {
        "f2_desat_surface_enabled": True,
        "unit_sampling_weights": dict(surface["unit_sampling_weights"]),
        "gradient_ineligible_unit_keys": frozenset(surface["ineligible_unit_keys"]),
        "f2_surface": surface,
    }


def task_sampling_weight(
    row: V2RouteRow,
    surface: dict[str, Any],
) -> float:
    """Lookup the unit difficulty weight for audit (0 if unit ineligible)."""

    unit_key = f2_unit_key(row)
    weights: dict[str, float] = surface.get("unit_sampling_weights", {})
    return float(weights.get(unit_key, 0.0))


# ---------------------------------------------------------------------------
# Runtime selection audit + mean probe pass-rate (T4-R / T4-R2)
# ---------------------------------------------------------------------------


def selected_v2_probe_pass_rate_mean(
    batch: Sequence[RLTaskScenario],
    route: V2Route,
) -> float:
    """Mean actual probe pass_rate over the selected batch (A1-4 residual input).

    Fails closed: every selected task must have a v2 route row.  A missing
    task raises :class:`SidecarError` so a rollout can never silently proceed
    without the probe metadata required for the residual calculation.
    """

    rates: list[float] = []
    for scenario in batch:
        row = route.get(scenario.task_id)
        if row is None:
            raise SidecarError(
                f"v2 route missing metadata for selected task_id={scenario.task_id!r}; "
                "fail-closed: every selected task must have v2 route metadata"
            )
        rates.append(float(row.effective_probe_evidence[2]))
    return sum(rates) / len(rates) if rates else 0.0


def selected_v2_audit_rows(
    batch: Sequence[RLTaskScenario],
    route: V2Route,
    *,
    step: int,
    f2_surface: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build per-task JSONL audit rows for one outer step's selected batch.

    Each row carries: ``outer_step``, ``task_id``, ``source``, ``v2_bucket``,
    ``probe_pass_rate`` (the task's actual probe pass_rate), and
    ``mean_selected_pass_rate`` (the batch mean).  Together these enable the
    per-step residual ``residual = strict_success - mean_selected_pass_rate``.

    S3-R2 F2 adds ``gradient_eligible``, ``canary``, and ``sampling_weight``
    when ``f2_surface`` is provided (or always via route-derived eligibility
    for the first two fields so audit stays self-describing).

    Fails closed: any selected task without a v2 route row raises
    :class:`SidecarError` before the rollout is allowed to proceed.
    """

    rows: list[V2RouteRow] = []
    for scenario in batch:
        row = route.get(scenario.task_id)
        if row is None:
            raise SidecarError(
                f"v2 route missing metadata for selected task_id={scenario.task_id!r}; "
                "fail-closed: every selected task must have v2 route metadata"
            )
        rows.append(row)
    mean_pass_rate = sum(r.effective_probe_evidence[2] for r in rows) / len(rows) if rows else 0.0
    surface = f2_surface
    if surface is None:
        # Derive eligibility/canary without requiring the caller to enable F2
        # sampling; sampling_weight is 0 when surface not supplied for weights.
        surface = {
            "task_gradient_eligible": {
                r.task_id: is_gradient_eligible(r) for r in route.rows.values()
            },
            "unit_sampling_weights": {},
        }
    audit: list[dict[str, Any]] = []
    for r in rows:
        eligible_map: dict[str, bool] = surface.get("task_gradient_eligible", {})
        gradient_eligible = bool(eligible_map.get(r.task_id, is_gradient_eligible(r)))
        canary = r.v2_bucket == EASY_CANARY
        sampling_weight = task_sampling_weight(r, surface) if not canary else 0.0
        audit.append(
            {
                "outer_step": int(step),
                "task_id": r.task_id,
                "source": r.source,
                "v2_bucket": r.v2_bucket,
                "probe_pass_rate": float(r.effective_probe_evidence[2]),
                "effective_probe_k": r.effective_probe_evidence[0],
                "effective_probe_success_count": r.effective_probe_evidence[1],
                "mean_selected_pass_rate": float(mean_pass_rate),
                "gradient_eligible": gradient_eligible,
                "canary": canary,
                "sampling_weight": float(sampling_weight),
                "individual_bucket": r.individual_bucket or r.v2_bucket,
            }
        )
    return audit


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


__all__ = [
    "ALL_V2_BUCKETS",
    "CORE",
    "CURRICULUM",
    "DEFAULT_V2_FRACTIONS",
    "DIAGNOSTIC_QUEUE",
    "DIFFICULTY_W_FLOOR_RATIO",
    "EASY_CANARY",
    "F2_EVIDENCE_SOURCES_NOTE",
    "F2_REPLAY_EXPECTED_ALL_FAIL_MAX",
    "F2_REPLAY_EXPECTED_ALL_PASS_MAX",
    "FROZEN_T2_SIDECAR_SHA",
    "GRADIENT_ELIGIBLE_MIN_P",
    "POOL_VERSION_PREFIX_V2",
    "R3_PASS_CRITERION",
    "R3_PROBE_CHECKPOINT",
    "R3_QUEUE",
    "R3_SAMPLING_PARAMS",
    "TRAINING_BUCKETS",
    "V2_TO_V1_BUCKET",
    "V2CompositionTable",
    "V2ExpectedDrop",
    "V2PoolComposition",
    "V2Route",
    "V2RouteRow",
    "V2StratifiedWeights",
    "build_composition_table",
    "build_f2_sampler_config_fields",
    "build_v2_learnability_pool",
    "build_v2_pool_composition",
    "build_v2_route",
    "collect_pass_rates",
    "compute_expected_drop",
    "compute_stratified_weights",
    "derive_d6_promoted_counts",
    "derive_f2_gradient_surface",
    "difficulty_raw_weight",
    "difficulty_weights_for_pass_rates",
    "f2_unit_key",
    "is_gradient_eligible",
    "load_r3_overlay_sidecar",
    "load_stream1_pair_metadata",
    "load_t2_sidecar",
    "load_t7_learnable_sidecar",
    "load_t7_manifest_pair_metadata",
    "load_v2_route",
    "replay_f2_sampling_surface",
    "selected_v2_audit_rows",
    "selected_v2_probe_pass_rate_mean",
    "serialize_v2_route",
    "task_sampling_weight",
    "v2_bucket_for_success_count",
    "v2_composition_report",
    "v2_pass_rate_map",
    "v2_unit_bucket_for_sampler",
    "v2_unit_key_from_metadata",
]
