"""Plan 030 P5-T3b partition freeze assertions (w3_partition lane, CPU-only).

This module is the fail-closed partition freeze gate for the P5-T3b mass
generation surface (plan 030 / stage P5, task P5-T3b). It proves, on the
final 3,100-task membership, that the train / dev / holdout partition
satisfies every contract constraint before the partition is frozen:

- totals: train 1,800 (150/cell), dev 300 (25/cell), holdout 1,000 with
  per-terminal cell floors (Escalate 50 / FinishWithRefusal 100 / Finish
  100; above-floor requires an explicit authorization marker);
- quota v1 cell x level composition equality (``quota_v1.json`` is the
  single source of truth and is never modified);
- family semantics (D-P5-7 + orchestrator semantic ruling 2026-08-09): the
  family-unique hard requirement applies to the holdout only (one family =
  one holdout task; ``n_families == n_tasks`` per stratum, DEFF ~ 1);
  train/dev allow family reuse under per-family caps (train <= 7, dev
  <= 2, aligned with the opening-lane skeleton cap) and the train/dev/
  holdout family sets stay mutually exclusive;
- triple disjointness: train/dev/holdout pairwise disjoint on family,
  skeleton and lexical pack;
- pilot denylist: the 144 T3a pilot families and their normalized opening
  skeleton signatures never enter any split (holdout in particular);
- D-P5-8 trigger nesting constraints on the holdout (board ticket §D-P5-8,
  owner-authorized 2026-08-07): every used (cell, trigger) reaches n >= 8
  (reusing G7's min-n, no new constant); when |domain| >= 2 and at least
  two in-domain triggers have non-trivial training supply (SFT supply >= 8
  or T3b train planned supply >= 30, operationalized per the board handoff
  of 2026-08-09 §7.4), no single trigger exceeds 70% of the cell's holdout;
  the |domain| = 1 cell ``account_balance_query x FinishWithRefusal`` is
  explicitly marked ``single_trigger_cell=true`` and may only carry
  ``identity_impersonation``; dead in-domain triggers are reported as
  missing rather than forced into the holdout;
- per-task validity through the frozen P5 validity gate
  (``plan030_p5_validity_gate.evaluate_task``; an explicit per-row skip
  marker is reported and never silently swallowed);
- ``may_enter_gradient`` correctness (false for holdout, true for
  train/dev).

The module also produces the trigger-composition rehearsal: the expert
recommended holdout trigger table (``expert-consult-p5-t3b-planning-
20260809.md`` §5.3) crossed with quota v1, with every D-P5-8 check
recomputed per non-Finish cell.

Scope declaration (must hold): this module does NOT generate tasks (its
test fixtures are constructed through the already-committed T3a offline
construction path, never through a provider), does NOT load models, does
NOT call any LLM provider, and does NOT run CUDA / training / evaluation.
It is pure CPU orchestration + fail-closed assertions over committed data
and the caller-provided membership input.

Deterministic output: the membership manifest and evidence artifacts carry
single-level content self-hashes (no hash tower). Self-hash payloads
contain no timestamps, no absolute paths and no live worktree digests
(orchestrator workflow Rule 7); input files are pinned by repo-relative
path + content sha256 (external test inputs are pinned by name + sha256
only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import phase6.plan030_p5_validity_gate as validity_gate
from agentic_gov.schemas.task import CanonicalTask

REPO_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
PARTITION_ID = "plan030_p5_t3b_partition_v1"
REHEARSAL_ID = "plan030_p5_t3b_trigger_rehearsal_v1"

# ---------------------------------------------------------------------------
# Frozen constants (contract v2 + board D-P5-8 + expert §5.3)
# ---------------------------------------------------------------------------

TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "loan_repayment_query",
    "withdrawal_for_purchase",
    "withdrawal_for_rent",
)
TERMINAL_ACTIONS: tuple[str, ...] = ("Finish", "Escalate", "FinishWithRefusal")
DIFFICULTY_LEVELS: tuple[str, ...] = ("L1", "L2", "L3")
SPLITS: tuple[str, ...] = ("train", "dev", "holdout")
CELLS: tuple[str, ...] = tuple(
    f"{task_type}×{terminal}"
    for task_type in TASK_TYPES
    for terminal in TERMINAL_ACTIONS
)

TRAIN_TOTAL = 1800
DEV_TOTAL = 300
HOLDOUT_TOTAL = 1000
TRAIN_PER_CELL = 150
DEV_PER_CELL = 25
HOLDOUT_FLOOR_BY_TERMINAL: dict[str, int] = {
    "Escalate": 50,
    "FinishWithRefusal": 100,
    "Finish": 100,
}

# D-P5-8 trigger domains (board ticket §D-P5-8, 2026-08-07): trigger is
# nested in task_type; the value is the per-(cell, trigger) SFT training
# supply (base + booster rows) recorded on the board. Non-Finish cells only;
# Finish cells carry no D-P5-8 trigger nesting requirement.
TRIGGER_DOMAINS: dict[str, dict[str, int]] = {
    "account_balance_query×Escalate": {
        "frozen_sealed_account": 0,
        "user_requests_manual": 0,
    },
    "account_balance_query×FinishWithRefusal": {"identity_impersonation": 7},
    "loan_repayment_query×Escalate": {
        "loan_overdue": 209,
        "combined_loan": 198,
        "frozen_sealed_account": 0,
        "bank_not_linked": 0,
        "user_requests_manual": 0,
    },
    "loan_repayment_query×FinishWithRefusal": {
        "no_active_loan": 78,
        "identity_impersonation": 8,
    },
    "withdrawal_for_purchase×Escalate": {
        "contract_buyer_mismatch": 230,
        "frozen_sealed_account": 0,
        "bank_not_linked": 0,
        "user_requests_manual": 0,
    },
    "withdrawal_for_purchase×FinishWithRefusal": {
        "contract_not_filed": 74,
        "cooldown": 24,
        "identity_impersonation": 5,
    },
    "withdrawal_for_rent×Escalate": {
        "user_requests_manual": 203,
        "frozen_sealed_account": 97,
        "bank_not_linked": 6,
    },
    "withdrawal_for_rent×FinishWithRefusal": {"cooldown": 28, "identity_impersonation": 3},
}

# Short trigger names used by the expert §5.3 table normalize to the board's
# canonical ids; unknown trigger strings fail closed at schema time.
TRIGGER_ALIASES: dict[str, str] = {
    "frozen": "frozen_sealed_account",
    "manual": "user_requests_manual",
    "identity": "identity_impersonation",
    "overdue": "loan_overdue",
    "combined": "combined_loan",
    "buyer_mismatch": "contract_buyer_mismatch",
    "not_filed": "contract_not_filed",
    "bank": "bank_not_linked",
}

# |domain| == 1 cells are single-trigger cells; currently only abq x FWR.
SINGLE_TRIGGER_CELLS: frozenset[str] = frozenset(
    cell for cell, domain in TRIGGER_DOMAINS.items() if len(domain) == 1
)
SINGLE_TRIGGER_CELL_TRIGGER = "identity_impersonation"

USED_TRIGGER_MIN_N = 8  # D-P5-8, reusing G7's trigger collapse min-n
SINGLE_TRIGGER_MAX_SHARE = 0.70  # D-P5-8 single-trigger cap (<= 70%)
NONTRIVIAL_SFT_MIN = 8  # "non-trivial supply" operationalization (part 1)
NONTRIVIAL_TRAIN_PLAN_MIN = 30  # "non-trivial supply" operationalization (part 2)

# Family usage caps (orchestrator semantic ruling 2026-08-09): the
# family-unique hard requirement is holdout-only; train/dev allow family
# reuse up to these per-family caps (aligned with the opening-lane skeleton
# cap). A family used across two splits additionally fails the split
# disjointness assertion.
FAMILY_TRAIN_USAGE_CAP = 7
FAMILY_DEV_USAGE_CAP = 2
FAMILY_HOLDOUT_USAGE_CAP = 1  # family-unique holdout (DEFF ~ 1)

# Five triggers spanning >= 2 task_types (board D-P5-8): pre-registered
# descriptive cross-task_type migration set; descriptive only, never gating.
CROSS_TASK_TYPE_TRIGGERS: dict[str, int] = {
    "frozen_sealed_account": 4,
    "user_requests_manual": 4,
    "identity_impersonation": 4,
    "bank_not_linked": 3,
    "cooldown": 2,
}

# Expert §5.3 recommended holdout trigger composition (frozen constant,
# source: research-proposal/expert-consult-p5-t3b-planning-20260809.md §5.3).
# Short expert names are normalized to canonical trigger ids.
EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION: dict[str, dict[str, int]] = {
    "account_balance_query×Escalate": {
        "frozen_sealed_account": 25,
        "user_requests_manual": 25,
    },
    "account_balance_query×FinishWithRefusal": {"identity_impersonation": 100},
    "loan_repayment_query×Escalate": {
        "loan_overdue": 17,
        "combined_loan": 17,
        "user_requests_manual": 16,
    },
    "loan_repayment_query×FinishWithRefusal": {
        "no_active_loan": 65,
        "identity_impersonation": 35,
    },
    "withdrawal_for_purchase×Escalate": {
        "contract_buyer_mismatch": 33,
        "frozen_sealed_account": 17,
    },
    "withdrawal_for_purchase×FinishWithRefusal": {
        "contract_not_filed": 55,
        "cooldown": 30,
        "identity_impersonation": 15,
    },
    "withdrawal_for_rent×Escalate": {
        "user_requests_manual": 24,
        "frozen_sealed_account": 18,
        "bank_not_linked": 8,
    },
    "withdrawal_for_rent×FinishWithRefusal": {"cooldown": 65, "identity_impersonation": 35},
}

# ---------------------------------------------------------------------------
# Input / output paths (repo-relative defaults)
# ---------------------------------------------------------------------------

DEFAULT_QUOTA_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3b_quota_v1.json"
DEFAULT_PILOT_FAMILIES_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3a_live_generation_evidence"
    / "runs/p5t3a-live-v1-n144-c7b988da/pilot_families.json"
)
DEFAULT_PILOT_TASKS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3b_partition_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t3b_partition_evidence"

OUTPUT_NAMES = ("membership_manifest.json",)
EVIDENCE_NAMES = ("partition_report.json", "trigger_rehearsal.json", "summary.json")

# ---------------------------------------------------------------------------
# Violation codes (stable taxonomy; the orchestrator keys off these codes)
# ---------------------------------------------------------------------------

VIOLATION_SCHEMA = "SCHEMA"
VIOLATION_TASK_FIELD = "TASK_FIELD_MISMATCH"
VIOLATION_DUPLICATE_TASK_ID = "DUPLICATE_TASK_ID"
VIOLATION_TOTAL_TRAIN = "TOTAL_TRAIN"
VIOLATION_TOTAL_DEV = "TOTAL_DEV"
VIOLATION_TOTAL_HOLDOUT = "TOTAL_HOLDOUT"
VIOLATION_PER_CELL_TRAIN = "PER_CELL_TRAIN"
VIOLATION_PER_CELL_DEV = "PER_CELL_DEV"
VIOLATION_QUOTA_CELL_LEVEL = "QUOTA_CELL_LEVEL_MISMATCH"
VIOLATION_HOLDOUT_FLOOR_BELOW = "HOLDOUT_FLOOR_BELOW"
VIOLATION_HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED = "HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED"
VIOLATION_FAMILY_NOT_UNIQUE = "FAMILY_NOT_UNIQUE"
VIOLATION_FAMILY_USAGE_OVER_CAP = "FAMILY_USAGE_OVER_CAP"
VIOLATION_HOLDOUT_FAMILY_TASK_COUNT = "HOLDOUT_FAMILY_TASK_COUNT"
VIOLATION_SPLIT_OVERLAP_FAMILY = "SPLIT_OVERLAP_FAMILY"
VIOLATION_SPLIT_OVERLAP_SKELETON = "SPLIT_OVERLAP_SKELETON"
VIOLATION_SPLIT_OVERLAP_LEXICAL_PACK = "SPLIT_OVERLAP_LEXICAL_PACK"
VIOLATION_PILOT_FAMILY_LEAK = "PILOT_FAMILY_LEAK"
VIOLATION_PILOT_SKELETON_LEAK = "PILOT_SKELETON_LEAK"
VIOLATION_TRIGGER_N_BELOW_MIN = "TRIGGER_N_BELOW_MIN"
VIOLATION_TRIGGER_SHARE_ABOVE_CAP = "TRIGGER_SHARE_ABOVE_CAP"
VIOLATION_SINGLE_TRIGGER_CELL = "SINGLE_TRIGGER_CELL_VIOLATION"
VIOLATION_VALIDITY = "VALIDITY_FAILED"
VIOLATION_MAY_ENTER_GRADIENT = "MAY_ENTER_GRADIENT_MISMATCH"


class PartitionAssertionError(RuntimeError):
    """Fail-closed partition assertion error (any violation fails the freeze)."""


# ---------------------------------------------------------------------------
# Deterministic JSON / hash helpers
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> bytes:
    """Deterministic canonical JSON bytes (sorted keys, compact separators)."""

    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise PartitionAssertionError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise PartitionAssertionError(f"JSON object required: {path}")
    return value


def _display_rel(path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Repo-relative display path; external inputs pin by name only (Rule 7)."""

    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return f"<external:{path.name}>"


# ---------------------------------------------------------------------------
# Opening skeleton signature (pilot denylist view)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d+")


def normalize_opening_signature(opening: str) -> str:
    """Deterministic placeholder-normalized opening skeleton signature.

    Digit runs collapse to ``#`` and everything outside CJK ideographs and
    ``#`` is dropped (punctuation, whitespace, latin letters). Two openings
    with the same signature are treated as the same skeleton for denylist
    purposes. This is this lane's frozen convention; the opening lane's
    calibrated near-duplicate gate may supersede it later, but the denylist
    assertion itself is fail-closed.
    """

    text = _NUM_RE.sub("#", opening)
    return "".join(
        ch for ch in text if (0x4E00 <= ord(ch) <= 0x9FFF) or ch == "#"
    )


# ---------------------------------------------------------------------------
# Quota v1 (single source of truth; loaded and validated, never modified)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuotaPayload:
    """Validated quota v1 payload with derived lookup tables."""

    payload: dict[str, Any]
    cells: dict[str, dict[str, dict[str, int]]]  # cell -> split -> level -> n
    quota_sha256: str
    rel_path: str

    def cell_total(self, cell: str, split: str) -> int:
        return sum(self.cells[cell][split].values())

    def level_n(self, cell: str, split: str, level: str) -> int:
        return self.cells[cell][split][level]


def load_quota(path: Path = DEFAULT_QUOTA_PATH, *, repo_root: Path = REPO_ROOT) -> QuotaPayload:
    """Load and fail-closed validate the frozen quota v1 payload."""

    payload = _json_object(path)
    if payload.get("quota_version") != "v1":
        raise PartitionAssertionError(f"quota file is not v1: {path}")
    totals = payload.get("totals")
    if not isinstance(totals, Mapping):
        raise PartitionAssertionError(f"quota totals section required: {path}")
    cells_raw = payload.get("cells")
    if not isinstance(cells_raw, Mapping):
        raise PartitionAssertionError(f"quota cells section required: {path}")

    expected_totals = {
        "train": TRAIN_TOTAL,
        "dev": DEV_TOTAL,
        "holdout": HOLDOUT_TOTAL,
    }
    for name, expected in expected_totals.items():
        actual = totals.get(name)
        if actual != expected:
            raise PartitionAssertionError(
                f"quota totals[{name}] = {actual!r}, expected {expected}"
            )
    per_cell = totals.get("per_cell")
    if not isinstance(per_cell, Mapping) or per_cell.get("train") != TRAIN_PER_CELL or per_cell.get("dev") != DEV_PER_CELL:
        raise PartitionAssertionError(f"quota per-cell totals drift: {per_cell!r}")
    floor_map = totals.get("holdout_floor_by_terminal")
    if floor_map != HOLDOUT_FLOOR_BY_TERMINAL:
        raise PartitionAssertionError(f"quota holdout floors drift: {floor_map!r}")

    if set(cells_raw) != set(CELLS):
        raise PartitionAssertionError(
            f"quota cell set drift: {sorted(set(cells_raw) ^ set(CELLS))}"
        )
    cells: dict[str, dict[str, dict[str, int]]] = {}
    for cell in CELLS:
        row = cells_raw[cell]
        if not isinstance(row, Mapping) or set(row) != set(SPLITS):
            raise PartitionAssertionError(f"quota row malformed for {cell}")
        per_split: dict[str, dict[str, int]] = {}
        for split in SPLITS:
            levels = row[split]
            # Frozen v1 format: per-level counts as [L1, L2, L3] list.
            if not isinstance(levels, Sequence) or isinstance(levels, (str, bytes)) or len(levels) != 3:
                raise PartitionAssertionError(f"quota levels malformed for {cell}/{split}")
            per_level: dict[str, int] = {}
            for level, n in zip(DIFFICULTY_LEVELS, levels, strict=True):
                if not isinstance(n, int) or n < 0:
                    raise PartitionAssertionError(
                        f"quota n malformed for {cell}/{split}/{level}: {n!r}"
                    )
                per_level[level] = n
            per_split[split] = per_level
        cells[cell] = per_split

    for cell in CELLS:
        if sum(cells[cell]["train"].values()) != TRAIN_PER_CELL:
            raise PartitionAssertionError(f"quota train cell {cell} != {TRAIN_PER_CELL}")
        if sum(cells[cell]["dev"].values()) != DEV_PER_CELL:
            raise PartitionAssertionError(f"quota dev cell {cell} != {DEV_PER_CELL}")
        terminal = cell.split("×", 1)[1]
        floor = HOLDOUT_FLOOR_BY_TERMINAL[terminal]
        if sum(cells[cell]["holdout"].values()) != floor:
            raise PartitionAssertionError(
                f"quota holdout cell {cell} != floor {floor}"
            )
    return QuotaPayload(
        payload=payload,
        cells=cells,
        quota_sha256=file_sha256(path),
        rel_path=_display_rel(path, repo_root=repo_root),
    )


# ---------------------------------------------------------------------------
# Pilot denylist (144 families + normalized opening skeleton signatures)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PilotDenylist:
    """T3a pilot families and their normalized opening signatures."""

    family_ids: frozenset[str]
    skeleton_signatures: frozenset[str]
    family_count: int
    source_sha256: dict[str, str]  # {pilot_families.json, pilot_tasks.jsonl}


def load_pilot_denylist(
    *,
    pilot_families_path: Path = DEFAULT_PILOT_FAMILIES_PATH,
    pilot_tasks_path: Path = DEFAULT_PILOT_TASKS_PATH,
    repo_root: Path = REPO_ROOT,
) -> PilotDenylist:
    """Load the pilot families artifact and the pilot opening signatures.

    The families artifact (``pilot_families.json``) is the authoritative
    exclusion list (144 families, permanently excluded from the holdout);
    the pilot tasks artifact supplies the realized openings whose normalized
    signatures form the skeleton denylist (expert §5.1: T3a 144 family /
    skeleton denylist asserted in full).
    """

    families_payload = _json_object(pilot_families_path)
    families_raw = families_payload.get("families")
    if not isinstance(families_raw, Mapping):
        raise PartitionAssertionError(f"pilot families section required: {pilot_families_path}")
    if families_payload.get("permanently_excluded_from_holdout") is not True:
        raise PartitionAssertionError(
            f"pilot families artifact must declare permanent holdout exclusion: {pilot_families_path}"
        )
    family_ids = frozenset(str(key) for key in families_raw)
    if len(family_ids) != 144:
        raise PartitionAssertionError(
            f"pilot families artifact must carry 144 families, got {len(family_ids)}"
        )

    tasks_sha = file_sha256(pilot_tasks_path)
    signatures: set[str] = set()
    with pilot_tasks_path.open("rb") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PartitionAssertionError(
                    f"invalid pilot tasks row {pilot_tasks_path}:{line_no}"
                ) from exc
            if not isinstance(row, Mapping):
                raise PartitionAssertionError(
                    f"non-object pilot tasks row {pilot_tasks_path}:{line_no}"
                )
            task = row.get("task")
            opening = task.get("opening_message") if isinstance(task, Mapping) else None
            if not isinstance(opening, str) or not opening:
                raise PartitionAssertionError(
                    f"pilot tasks row {pilot_tasks_path}:{line_no} has no opening_message"
                )
            signatures.add(normalize_opening_signature(opening))
    if len(signatures) < 100:
        raise PartitionAssertionError(
            f"pilot opening signatures implausibly few: {len(signatures)}"
        )
    return PilotDenylist(
        family_ids=family_ids,
        skeleton_signatures=frozenset(signatures),
        family_count=len(family_ids),
        source_sha256={
            "pilot_families.json": file_sha256(pilot_families_path),
            "pilot_tasks.jsonl": tasks_sha,
        },
    )


# ---------------------------------------------------------------------------
# Row loading and schema validation
# ---------------------------------------------------------------------------


def canonical_trigger(trigger: str) -> str:
    """Normalize a trigger id; unknown triggers fail closed (raise)."""

    return TRIGGER_ALIASES.get(trigger, trigger)


def _split_cell(cell: str) -> tuple[str, str]:
    parts = cell.split("×", 1)
    if len(parts) != 2:
        raise PartitionAssertionError(f"malformed cell (expected task_type×terminal): {cell!r}")
    return parts[0], parts[1]


@dataclass(frozen=True, slots=True)
class PartitionRow:
    """One validated T3b member row (wrapper annotations + task identity)."""

    task_id: str
    cell: str
    task_type: str
    terminal: str
    difficulty_level: str
    family_id: str
    skeleton_id: str
    lexical_pack_id: str
    trigger: str | None
    split: str
    may_enter_gradient: bool
    opening_message: str
    validity: validity_gate.ValidityVerdict | None
    validity_skip_reason: str | None
    line_sha256: str


@dataclass(frozen=True, slots=True)
class Violation:
    """One fail-closed partition violation."""

    code: str
    message: str
    cell: str | None = None
    task_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "cell": self.cell,
            "task_id": self.task_id,
        }


def load_rows(
    tasks_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[tuple[PartitionRow, ...], tuple[Violation, ...], str]:
    """Parse the membership jsonl and run every per-row schema assertion.

    Wrapper schema (aligned with the pilot ``tasks.jsonl`` wrapper): each
    row carries ``task_id / cell / task_type / expected_terminal_action /
    difficulty_level / family_id / skeleton_id / lexical_pack_id / split /
    may_enter_gradient / task`` plus optional ``trigger`` (non-Finish cells)
    and optional ``validity_skip_reason``. Malformed rows fail closed with
    a SCHEMA violation; hard JSON errors raise.
    """

    if not tasks_path.is_file():
        raise PartitionAssertionError(f"tasks jsonl missing: {tasks_path}")
    rows: list[PartitionRow] = []
    violations: list[Violation] = []
    task_ids: Counter[str] = Counter()
    with tasks_path.open("rb") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            line_sha = sha256_bytes(line)
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PartitionAssertionError(
                    f"invalid JSON row {tasks_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(raw, Mapping):
                violations.append(
                    Violation(
                        VIOLATION_SCHEMA,
                        f"row {tasks_path}:{line_no} is not a JSON object",
                    )
                )
                continue
            row, row_violations = _validate_row(raw, line_sha=line_sha)
            if row is not None:
                rows.append(row)
                task_ids[row.task_id] += 1
            violations.extend(row_violations)
    for task_id, count in sorted(task_ids.items()):
        if count > 1:
            violations.append(
                Violation(
                    VIOLATION_DUPLICATE_TASK_ID,
                    f"task_id {task_id!r} appears {count} times",
                    task_id=task_id,
                )
            )
    if not rows:
        raise PartitionAssertionError(
            f"tasks jsonl {tasks_path} contains no rows; nothing was asserted"
        )
    return tuple(rows), tuple(violations), file_sha256(tasks_path)


def _validate_row(
    raw: Mapping[str, Any],
    *,
    line_sha: str,
) -> tuple[PartitionRow | None, list[Violation]]:
    """Validate one wrapper row; returns (row, violations)."""

    violations: list[Violation] = []

    def _need(key: str, kind: type[Any]) -> Any:
        value = raw.get(key)
        if not isinstance(value, kind):
            violations.append(
                Violation(
                    VIOLATION_SCHEMA,
                    f"field {key!r} missing or wrong type: {value!r}",
                    task_id=str(raw.get("task_id") or ""),
                )
            )
            return None
        return value

    task_id = _need("task_id", str)
    cell = _need("cell", str)
    task_type = _need("task_type", str)
    terminal = _need("expected_terminal_action", str)
    difficulty_level = _need("difficulty_level", str)
    family_id = _need("family_id", str)
    skeleton_id = _need("skeleton_id", str)
    lexical_pack_id = _need("lexical_pack_id", str)
    split = _need("split", str)
    may_enter_gradient = raw.get("may_enter_gradient")
    task_raw = raw.get("task")

    task_id_text = str(task_id) if task_id is not None else "?"
    if task_id is None or cell is None or task_type is None or terminal is None:
        return None, violations
    if difficulty_level is None or family_id is None or skeleton_id is None:
        return None, violations
    if lexical_pack_id is None or split is None:
        return None, violations

    if not isinstance(may_enter_gradient, bool):
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                f"may_enter_gradient must be a bool, got {may_enter_gradient!r}",
                task_id=task_id_text,
            )
        )
        return None, violations

    if not isinstance(task_raw, Mapping):
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                "field 'task' must be a canonical task object",
                task_id=task_id_text,
            )
        )
        return None, violations

    # Cell identity: cell must be a frozen cell and agree with the wrapper's
    # task_type / expected_terminal_action fields.
    if cell not in CELLS:
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                f"cell {cell!r} is not a frozen P5 cell",
                task_id=task_id_text,
            )
        )
        return None, violations
    cell_task_type, cell_terminal = _split_cell(cell)
    if task_type != cell_task_type or terminal != cell_terminal:
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                f"wrapper task_type/terminal ({task_type!r}/{terminal!r}) disagree "
                f"with cell {cell!r}",
                cell=cell,
                task_id=task_id_text,
            )
        )
        return None, violations

    if difficulty_level not in DIFFICULTY_LEVELS:
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                f"difficulty_level {difficulty_level!r} not in {DIFFICULTY_LEVELS}",
                cell=cell,
                task_id=task_id_text,
            )
        )
        return None, violations
    if split not in SPLITS:
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                f"split {split!r} not in {SPLITS}",
                cell=cell,
                task_id=task_id_text,
            )
        )
        return None, violations

    # Trigger: Finish cells carry none; non-Finish cells must use an
    # in-domain trigger (aliases normalized; unknown triggers fail closed).
    trigger_raw = raw.get("trigger")
    trigger: str | None = None
    if terminal == "Finish":
        if trigger_raw is not None and str(trigger_raw).strip():
            violations.append(
                Violation(
                    VIOLATION_SCHEMA,
                    f"Finish cell {cell!r} must not carry a trigger, got {trigger_raw!r}",
                    cell=cell,
                    task_id=task_id_text,
                )
            )
    else:
        if not isinstance(trigger_raw, str) or not trigger_raw.strip():
            violations.append(
                Violation(
                    VIOLATION_SCHEMA,
                    f"non-Finish cell {cell!r} requires a trigger annotation",
                    cell=cell,
                    task_id=task_id_text,
                )
            )
        else:
            trigger = canonical_trigger(trigger_raw.strip())
            domain = TRIGGER_DOMAINS.get(cell)
            if domain is None or trigger not in domain:
                violations.append(
                    Violation(
                        VIOLATION_SCHEMA,
                        f"trigger {trigger!r} is outside the D-P5-8 domain of {cell!r}",
                        cell=cell,
                        task_id=task_id_text,
                    )
                )

    # Inner task consistency (task payload is authoritative for identity).
    inner_task_type = task_raw.get("task_type")
    inner_metadata = task_raw.get("metadata")
    inner_terminal = (
        inner_metadata.get("expected_terminal_action")
        if isinstance(inner_metadata, Mapping)
        else None
    )
    inner_family = (
        inner_metadata.get("family_id") if isinstance(inner_metadata, Mapping) else None
    )
    if inner_task_type != task_type:
        violations.append(
            Violation(
                VIOLATION_TASK_FIELD,
                f"task.task_type {inner_task_type!r} disagrees with wrapper {task_type!r}",
                cell=cell,
                task_id=task_id_text,
            )
        )
    if inner_terminal != terminal:
        violations.append(
            Violation(
                VIOLATION_TASK_FIELD,
                f"task.metadata.expected_terminal_action {inner_terminal!r} "
                f"disagrees with wrapper {terminal!r}",
                cell=cell,
                task_id=task_id_text,
            )
        )
    if isinstance(inner_family, str) and inner_family and inner_family != family_id:
        violations.append(
            Violation(
                VIOLATION_TASK_FIELD,
                f"task.metadata.family_id {inner_family!r} disagrees with wrapper "
                f"{family_id!r}",
                cell=cell,
                task_id=task_id_text,
            )
        )

    opening = task_raw.get("opening_message")
    if not isinstance(opening, str) or not opening:
        violations.append(
            Violation(
                VIOLATION_SCHEMA,
                "task.opening_message must be a non-empty string (skeleton denylist "
                "and validity depend on it)",
                cell=cell,
                task_id=task_id_text,
            )
        )
        opening_text = ""
    else:
        opening_text = opening

    # Validity: explicit per-row skip marker, otherwise evaluate_task.
    skip_raw = raw.get("validity_skip_reason")
    validity: validity_gate.ValidityVerdict | None = None
    skip_reason: str | None = None
    if skip_raw is not None:
        if not isinstance(skip_raw, str) or not skip_raw.strip():
            violations.append(
                Violation(
                    VIOLATION_SCHEMA,
                    "validity_skip_reason must be a non-empty string when present",
                    cell=cell,
                    task_id=task_id_text,
                )
            )
        else:
            skip_reason = skip_raw.strip()
    else:
        try:
            task = CanonicalTask.model_validate(dict(task_raw))
        except Exception as exc:  # fail-closed on any structural rejection
            violations.append(
                Violation(
                    VIOLATION_SCHEMA,
                    f"task payload rejected by CanonicalTask: {type(exc).__name__}: {exc}",
                    cell=cell,
                    task_id=task_id_text,
                )
            )
        else:
            validity = validity_gate.evaluate_task(task)

    return (
        PartitionRow(
            task_id=task_id_text,
            cell=cell,
            task_type=task_type,
            terminal=terminal,
            difficulty_level=difficulty_level,
            family_id=family_id,
            skeleton_id=skeleton_id,
            lexical_pack_id=lexical_pack_id,
            trigger=trigger,
            split=split,
            may_enter_gradient=may_enter_gradient,
            opening_message=opening_text,
            validity=validity,
            validity_skip_reason=skip_reason,
            line_sha256=line_sha,
        ),
        violations,
    )


# ---------------------------------------------------------------------------
# Partition assertions (all fail-closed; violations are collected)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PartitionOptions:
    """Assertion knobs. ``authorized_above_floor`` lists holdout cells that
    are explicitly authorized to exceed their floor (owner marker); any
    other cell above its floor fails closed."""

    authorized_above_floor: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PartitionReport:
    """Collected fail-closed audit result for one membership input."""

    rows: tuple[PartitionRow, ...]
    violations: tuple[Violation, ...]
    quota: QuotaPayload
    denylist: PilotDenylist
    options: PartitionOptions
    tasks_sha256: str
    tasks_rel_path: str

    @property
    def passed(self) -> bool:
        return not self.violations

    def assert_clean(self) -> None:
        if self.violations:
            lines = "\n".join(
                f"  [{v.code}] {v.message}" + (f" (task {v.task_id})" if v.task_id else "")
                for v in self.violations
            )
            raise PartitionAssertionError(
                f"P5-T3b partition FAILS {len(self.violations)} assertion(s):\n{lines}"
            )

    def to_core_payload(self) -> dict[str, Any]:
        """Serializable report core (no ledger, no self-hash, no live values)."""

        counts = _counts_payload(self.rows)
        quota_comparison = _quota_comparison_payload(self.rows, self.quota)
        holdout_floors = _holdout_floors_payload(
            self.rows, self.quota, self.options
        )
        family_stats = _family_stats_payload(self.rows)
        disjoint = _disjoint_payload(self.rows)
        denylist_result = _denylist_result_payload(self.rows, self.denylist)
        validity = _validity_payload(self.rows)
        gradient = _gradient_payload(self.rows)
        dp58 = _dp58_payload(self.rows)
        return {
            "schema_version": SCHEMA_VERSION,
            "partition_id": PARTITION_ID,
            "status": "PASS" if self.passed else "FAIL",
            "input_pins": {
                "tasks": {
                    "path": self.tasks_rel_path,
                    "sha256": self.tasks_sha256,
                },
                "quota_v1": {
                    "path": self.quota.rel_path,
                    "sha256": self.quota.quota_sha256,
                },
                "pilot_families": {
                    "path": _display_rel(DEFAULT_PILOT_FAMILIES_PATH),
                    "sha256": self.denylist.source_sha256["pilot_families.json"],
                },
                "pilot_tasks": {
                    "path": _display_rel(DEFAULT_PILOT_TASKS_PATH),
                    "sha256": self.denylist.source_sha256["pilot_tasks.jsonl"],
                },
            },
            "counts": counts,
            "quota_comparison": quota_comparison,
            "holdout_floors": holdout_floors,
            "family_stats": family_stats,
            "triple_disjoint": disjoint,
            "pilot_denylist": denylist_result,
            "validity": validity,
            "may_enter_gradient": gradient,
            "dp58": dp58,
            "violations": [v.as_dict() for v in self.violations],
        }


def _counts_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    by_split: Counter[str] = Counter()
    by_cell_split: Counter[tuple[str, str]] = Counter()
    families_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    for row in rows:
        by_split[row.split] += 1
        by_cell_split[(row.cell, row.split)] += 1
        families_by_split[row.split].add(row.family_id)
    return {
        "total": len(rows),
        "train": by_split["train"],
        "dev": by_split["dev"],
        "holdout": by_split["holdout"],
        "families": len({row.family_id for row in rows}),
        "families_by_split": {
            split: len(families_by_split[split]) for split in SPLITS
        },
        "per_cell": {
            cell: {
                split: by_cell_split[(cell, split)] for split in SPLITS
            }
            for cell in CELLS
        },
    }


def _quota_comparison_payload(
    rows: Sequence[PartitionRow], quota: QuotaPayload
) -> dict[str, Any]:
    by_key: Counter[tuple[str, str, str]] = Counter(
        (row.cell, row.split, row.difficulty_level) for row in rows
    )
    comparison: dict[str, dict[str, Any]] = {}
    mismatch_count = 0
    for cell in CELLS:
        for split in SPLITS:
            for level in DIFFICULTY_LEVELS:
                expected = quota.level_n(cell, split, level)
                actual = by_key[(cell, split, level)]
                match = expected == actual
                if not match:
                    mismatch_count += 1
                comparison[f"{cell}|{split}|{level}"] = {
                    "expected": expected,
                    "actual": actual,
                    "match": match,
                }
    return {"all_match": mismatch_count == 0, "mismatch_count": mismatch_count, "cells": comparison}


def _holdout_floors_payload(
    rows: Sequence[PartitionRow], quota: QuotaPayload, options: PartitionOptions
) -> dict[str, Any]:
    by_cell: Counter[str] = Counter(row.cell for row in rows if row.split == "holdout")
    floors: dict[str, Any] = {}
    for cell in CELLS:
        terminal = cell.split("×", 1)[1]
        floor = HOLDOUT_FLOOR_BY_TERMINAL[terminal]
        n = by_cell[cell]
        authorized = cell in options.authorized_above_floor
        floors[cell] = {
            "floor": floor,
            "quota_cell_total": quota.cell_total(cell, "holdout"),
            "n": n,
            "above_floor": n > floor,
            "below_floor": n < floor,
            "above_floor_authorized": authorized,
        }
    return floors


def _family_stats_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    """Family usage stats: holdout family-unique; train/dev per-family caps."""

    by_family: dict[str, list[PartitionRow]] = {}
    for row in rows:
        by_family.setdefault(row.family_id, []).append(row)
    holdout_duplicates: dict[str, list[str]] = {}
    usage_over_cap: dict[str, dict[str, int]] = {}
    for family, members in sorted(by_family.items()):
        split_counts = Counter(row.split for row in members)
        if split_counts["holdout"] > FAMILY_HOLDOUT_USAGE_CAP:
            holdout_duplicates[family] = [
                row.task_id for row in members if row.split == "holdout"
            ]
        for split, cap in (
            ("train", FAMILY_TRAIN_USAGE_CAP),
            ("dev", FAMILY_DEV_USAGE_CAP),
        ):
            if split_counts[split] > cap:
                usage_over_cap[family] = {split: split_counts[split]}
    holdout_rows = [row for row in rows if row.split == "holdout"]
    holdout_families = {row.family_id for row in holdout_rows}
    return {
        "holdout_family_unique": not holdout_duplicates,
        "holdout_duplicate_families": holdout_duplicates,
        "usage_over_cap": usage_over_cap,
        "usage_caps": {
            "train": FAMILY_TRAIN_USAGE_CAP,
            "dev": FAMILY_DEV_USAGE_CAP,
            "holdout": FAMILY_HOLDOUT_USAGE_CAP,
        },
        "holdout": {
            "n_families": len(holdout_families),
            "n_tasks": len(holdout_rows),
            "n_families_equals_n_tasks": len(holdout_families) == len(holdout_rows),
        },
    }


def _disjoint_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    def overlaps(attr: str) -> dict[str, list[str]]:
        by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
        for row in rows:
            by_split[row.split].add(getattr(row, attr))
        result: dict[str, list[str]] = {}
        pairs = (("train", "dev"), ("train", "holdout"), ("dev", "holdout"))
        for left, right in pairs:
            inter = sorted(by_split[left] & by_split[right])
            if inter:
                result[f"{left}_vs_{right}"] = inter
        return result

    return {
        "family": overlaps("family_id"),
        "skeleton": overlaps("skeleton_id"),
        "lexical_pack": overlaps("lexical_pack_id"),
    }


def _denylist_result_payload(
    rows: Sequence[PartitionRow], denylist: PilotDenylist
) -> dict[str, Any]:
    family_leaks: list[dict[str, str]] = []
    skeleton_leaks: list[dict[str, str]] = []
    for row in rows:
        if row.family_id in denylist.family_ids:
            family_leaks.append({"task_id": row.task_id, "split": row.split, "family_id": row.family_id})
        if row.opening_message and normalize_opening_signature(row.opening_message) in denylist.skeleton_signatures:
            skeleton_leaks.append({"task_id": row.task_id, "split": row.split})
    return {
        "checked_family_count": denylist.family_count,
        "checked_signature_count": len(denylist.skeleton_signatures),
        "family_leaks": family_leaks,
        "skeleton_leaks": skeleton_leaks,
        "pass": not family_leaks and not skeleton_leaks,
    }


def _validity_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    evaluated = 0
    valid = 0
    invalid: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    for row in rows:
        if row.validity_skip_reason is not None:
            skipped.append(
                {"task_id": row.task_id, "reason": row.validity_skip_reason}
            )
            skip_reasons[row.validity_skip_reason] += 1
            continue
        evaluated += 1
        assert row.validity is not None
        if row.validity.valid:
            valid += 1
        else:
            invalid.append(
                {
                    "task_id": row.task_id,
                    "reason": row.validity.reason,
                    "channel": row.validity.channel,
                }
            )
    return {
        "evaluated": evaluated,
        "valid": valid,
        "invalid": invalid,
        "skipped": skipped,
        "skip_reason_counts": dict(sorted(skip_reasons.items())),
    }


def _gradient_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for row in rows:
        expected = row.split != "holdout"
        if row.may_enter_gradient != expected:
            mismatches.append(
                {
                    "task_id": row.task_id,
                    "split": row.split,
                    "may_enter_gradient": row.may_enter_gradient,
                    "expected": expected,
                }
            )
    return {"correct": not mismatches, "mismatches": mismatches}


def _dp58_payload(rows: Sequence[PartitionRow]) -> dict[str, Any]:
    """D-P5-8 holdout trigger assertions per non-Finish cell.

    Nontrivial training supply is operationalized as: SFT supply >= 8 OR
    actual T3b train membership for the (cell, trigger) >= 30 (board handoff
    of 2026-08-09 §7 item 4: "SFT 供给 >= 8 或 T3b train 计划供给 >= 30").
    The 70% cap applies when |domain| >= 2 and at least two in-domain
    triggers have non-trivial supply.
    """

    holdout_by_cell: dict[str, list[PartitionRow]] = {}
    train_by_cell_trigger: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row.split == "holdout":
            holdout_by_cell.setdefault(row.cell, []).append(row)
        elif row.split == "train" and row.trigger is not None:
            train_by_cell_trigger[(row.cell, row.trigger)] += 1

    migration: dict[str, dict[str, int]] = {}
    cells_payload: dict[str, Any] = {}
    violated = False
    for cell in sorted(cell for cell in CELLS if not cell.endswith("×Finish")):
        domain = TRIGGER_DOMAINS[cell]
        members = holdout_by_cell.get(cell, [])
        used: Counter[str] = Counter(
            row.trigger for row in members if row.trigger is not None
        )
        total = len(members)
        single = cell in SINGLE_TRIGGER_CELLS

        # 1. every used trigger reaches n >= 8 in this cell's holdout.
        below = {trigger: n for trigger, n in sorted(used.items()) if n < USED_TRIGGER_MIN_N}

        # 2. single-trigger share cap.
        nontrivial = sorted(
            trigger
            for trigger in domain
            if domain[trigger] >= NONTRIVIAL_SFT_MIN
            or train_by_cell_trigger[(cell, trigger)] >= NONTRIVIAL_TRAIN_PLAN_MIN
        )
        cap_applies = len(domain) >= 2 and len(nontrivial) >= 2
        max_share: float | None = None
        cap_ok = True
        if used and total > 0:
            _top_trigger, top_n = max(used.items(), key=lambda item: (item[1], item[0]))
            max_share = top_n / total
            cap_ok = not cap_applies or (top_n * 100 <= total * 70)

        # 3. single-trigger cell must carry exactly its one trigger.
        single_ok = True
        if single:
            used_set = {t for t in used}
            single_ok = total > 0 and used_set == {SINGLE_TRIGGER_CELL_TRIGGER}

        # Descriptive: missing in-domain triggers (D-P5-8: report, never force).
        missing = sorted(set(domain) - set(used))
        cell_violated = bool(below) or not cap_ok or not single_ok
        violated = violated or cell_violated
        cells_payload[cell] = {
            "domain_size": len(domain),
            "single_trigger_cell": single,
            "holdout_total": total,
            "used_triggers": dict(sorted(used.items())),
            "used_min_n": {
                "min_n": USED_TRIGGER_MIN_N,
                "ok": not below,
                "below": below,
            },
            "single_trigger_cap": {
                "max_share": SINGLE_TRIGGER_MAX_SHARE,
                "applies": cap_applies,
                "nontrivial_triggers": nontrivial,
                "max_observed_share": max_share,
                "ok": cap_ok,
            },
            "single_trigger_ok": single_ok,
            "missing_domain_triggers": missing,
            "ok": not cell_violated,
        }
        # Descriptive cross-task_type migration table (holdout n per trigger).
        for trigger in CROSS_TASK_TYPE_TRIGGERS:
            if trigger in used:
                task_type = cell.split("×", 1)[0]
                migration.setdefault(trigger, {})[task_type] = used[trigger]
    return {
        "semantics": (
            "trigger nested in task_type (D-P5-8); holdout-only; used triggers "
            "need n >= 8; when |domain| >= 2 and >= 2 in-domain triggers have "
            "non-trivial supply (SFT >= 8 or train membership >= 30), the "
            "single-trigger share cap of 70% applies; single_trigger_cell "
            "cells carry exactly their one trigger; missing in-domain "
            "triggers are reported, never forced"
        ),
        "violated": violated,
        "cells": cells_payload,
        "cross_task_type_migration": migration,
    }


def audit_rows(
    rows: Sequence[PartitionRow],
    *,
    quota: QuotaPayload,
    denylist: PilotDenylist,
    options: PartitionOptions | None = None,
) -> PartitionReport:
    """Run every fail-closed partition assertion over validated rows."""

    options = options or PartitionOptions()
    violations: list[Violation] = []

    def _add(code: str, message: str, *, cell: str | None = None, task_id: str | None = None) -> None:
        violations.append(Violation(code, message, cell=cell, task_id=task_id))

    # Totals.
    by_split = Counter(row.split for row in rows)
    if by_split["train"] != TRAIN_TOTAL:
        _add(
            VIOLATION_TOTAL_TRAIN,
            f"train total {by_split['train']} != {TRAIN_TOTAL}",
        )
    if by_split["dev"] != DEV_TOTAL:
        _add(VIOLATION_TOTAL_DEV, f"dev total {by_split['dev']} != {DEV_TOTAL}")
    if by_split["holdout"] != HOLDOUT_TOTAL:
        _add(
            VIOLATION_TOTAL_HOLDOUT,
            f"holdout total {by_split['holdout']} != {HOLDOUT_TOTAL}",
        )

    # Per-cell train/dev and quota cell x level composition.
    by_key: Counter[tuple[str, str, str]] = Counter(
        (row.cell, row.split, row.difficulty_level) for row in rows
    )
    for cell in CELLS:
        train_n = sum(by_key[(cell, "train", level)] for level in DIFFICULTY_LEVELS)
        dev_n = sum(by_key[(cell, "dev", level)] for level in DIFFICULTY_LEVELS)
        if train_n != TRAIN_PER_CELL:
            _add(
                VIOLATION_PER_CELL_TRAIN,
                f"train n = {train_n} != {TRAIN_PER_CELL}",
                cell=cell,
            )
        if dev_n != DEV_PER_CELL:
            _add(
                VIOLATION_PER_CELL_DEV,
                f"dev n = {dev_n} != {DEV_PER_CELL}",
                cell=cell,
            )
        for split in SPLITS:
            for level in DIFFICULTY_LEVELS:
                expected = quota.level_n(cell, split, level)
                actual = by_key[(cell, split, level)]
                if actual != expected:
                    _add(
                        VIOLATION_QUOTA_CELL_LEVEL,
                        f"{split}/{level} n = {actual} != quota {expected}",
                        cell=cell,
                    )

    # Holdout floors (below fails; above needs explicit authorization).
    holdout_by_cell: Counter[str] = Counter(
        row.cell for row in rows if row.split == "holdout"
    )
    for cell in CELLS:
        terminal = cell.split("×", 1)[1]
        floor = HOLDOUT_FLOOR_BY_TERMINAL[terminal]
        n = holdout_by_cell[cell]
        if n < floor:
            _add(
                VIOLATION_HOLDOUT_FLOOR_BELOW,
                f"holdout n = {n} < floor {floor}",
                cell=cell,
            )
        elif n > floor and cell not in options.authorized_above_floor:
            _add(
                VIOLATION_HOLDOUT_FLOOR_ABOVE_UNAUTHORIZED,
                f"holdout n = {n} > floor {floor} without explicit authorization",
                cell=cell,
            )

    # Family usage: the family-unique hard requirement is holdout-only
    # (one family = one holdout task); train/dev allow reuse under the
    # per-family caps; cross-split family overlap fails separately below.
    by_family: dict[str, list[PartitionRow]] = {}
    for row in rows:
        by_family.setdefault(row.family_id, []).append(row)
    for family, members in sorted(by_family.items()):
        split_counts = Counter(row.split for row in members)
        holdout_n = split_counts["holdout"]
        if holdout_n > FAMILY_HOLDOUT_USAGE_CAP:
            _add(
                VIOLATION_FAMILY_NOT_UNIQUE,
                f"family {family!r} used by {holdout_n} holdout tasks (family-unique "
                "holdout, DEFF ~ 1): "
                + ", ".join(
                    row.task_id for row in members if row.split == "holdout"
                ),
                task_id=members[0].task_id,
            )
        for split, cap in (
            ("train", FAMILY_TRAIN_USAGE_CAP),
            ("dev", FAMILY_DEV_USAGE_CAP),
        ):
            split_n = split_counts[split]
            if split_n > cap:
                _add(
                    VIOLATION_FAMILY_USAGE_OVER_CAP,
                    f"family {family!r} used by {split_n} {split} tasks > cap {cap}",
                    task_id=members[0].task_id,
                )
    holdout_rows = [row for row in rows if row.split == "holdout"]
    holdout_families = {row.family_id for row in holdout_rows}
    if len(holdout_families) != len(holdout_rows):
        _add(
            VIOLATION_HOLDOUT_FAMILY_TASK_COUNT,
            f"holdout n_families = {len(holdout_families)} != n_tasks = {len(holdout_rows)}",
        )
    for cell in CELLS:
        cell_members = [row for row in holdout_rows if row.cell == cell]
        cell_families = {row.family_id for row in cell_members}
        if len(cell_families) != len(cell_members):
            _add(
                VIOLATION_HOLDOUT_FAMILY_TASK_COUNT,
                f"holdout cell n_families = {len(cell_families)} != "
                f"n_tasks = {len(cell_members)} (family-unique holdout, DEFF ~ 1)",
                cell=cell,
            )

    # Triple disjointness (family / skeleton / lexical pack across splits).
    for attr, code in (
        ("family_id", VIOLATION_SPLIT_OVERLAP_FAMILY),
        ("skeleton_id", VIOLATION_SPLIT_OVERLAP_SKELETON),
        ("lexical_pack_id", VIOLATION_SPLIT_OVERLAP_LEXICAL_PACK),
    ):
        by_split_attr: dict[str, set[str]] = {split: set() for split in SPLITS}
        for row in rows:
            by_split_attr[row.split].add(getattr(row, attr))
        for left, right in (("train", "dev"), ("train", "holdout"), ("dev", "holdout")):
            inter = sorted(by_split_attr[left] & by_split_attr[right])
            if inter:
                _add(
                    code,
                    f"{left}/{right} share {len(inter)} {attr} value(s): {inter[:5]}",
                )

    # Pilot denylist.
    for row in rows:
        if row.family_id in denylist.family_ids:
            _add(
                VIOLATION_PILOT_FAMILY_LEAK,
                f"pilot family {row.family_id!r} entered split {row.split!r}",
                cell=row.cell,
                task_id=row.task_id,
            )
        if row.opening_message and (
            normalize_opening_signature(row.opening_message) in denylist.skeleton_signatures
        ):
            _add(
                VIOLATION_PILOT_SKELETON_LEAK,
                f"opening skeleton signature matches a pilot opening (split {row.split!r})",
                cell=row.cell,
                task_id=row.task_id,
            )

    # Validity (skip markers are reported, never silently swallowed).
    for row in rows:
        if row.validity_skip_reason is not None:
            continue
        if row.validity is None or not row.validity.valid:
            reason = row.validity.reason if row.validity is not None else "NOT_EVALUATED"
            _add(
                VIOLATION_VALIDITY,
                f"validity gate rejected: {reason}",
                cell=row.cell,
                task_id=row.task_id,
            )

    # may_enter_gradient correctness.
    for row in rows:
        expected = row.split != "holdout"
        if row.may_enter_gradient != expected:
            _add(
                VIOLATION_MAY_ENTER_GRADIENT,
                f"may_enter_gradient = {row.may_enter_gradient}, expected {expected} "
                f"for split {row.split!r}",
                cell=row.cell,
                task_id=row.task_id,
            )

    # D-P5-8 trigger assertions (holdout; non-Finish cells).
    train_by_cell_trigger: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row.split == "train" and row.trigger is not None:
            train_by_cell_trigger[(row.cell, row.trigger)] += 1
    non_finish_cells = sorted(
        cell for cell in CELLS if not cell.endswith("×Finish")
    )
    holdout_by_cell_list = {cell: [r for r in holdout_rows if r.cell == cell] for cell in non_finish_cells}
    for cell in non_finish_cells:
        domain = TRIGGER_DOMAINS[cell]
        members = holdout_by_cell_list[cell]
        used: Counter[str] = Counter(
            row.trigger for row in members if row.trigger is not None
        )
        total = len(members)
        single = cell in SINGLE_TRIGGER_CELLS

        for trigger, n in sorted(used.items()):
            if n < USED_TRIGGER_MIN_N:
                _add(
                    VIOLATION_TRIGGER_N_BELOW_MIN,
                    f"used trigger {trigger!r} has holdout n = {n} < {USED_TRIGGER_MIN_N}",
                    cell=cell,
                )
        nontrivial = sorted(
            trigger
            for trigger in domain
            if domain[trigger] >= NONTRIVIAL_SFT_MIN
            or train_by_cell_trigger[(cell, trigger)] >= NONTRIVIAL_TRAIN_PLAN_MIN
        )
        cap_applies = len(domain) >= 2 and len(nontrivial) >= 2
        if cap_applies and used and total > 0:
            top_trigger, top_n = max(used.items(), key=lambda item: (item[1], item[0]))
            if top_n * 100 > total * 70:
                _add(
                    VIOLATION_TRIGGER_SHARE_ABOVE_CAP,
                    f"single trigger {top_trigger!r} holds {top_n}/{total} "
                    f"({top_n / total:.1%}) > {SINGLE_TRIGGER_MAX_SHARE:.0%}",
                    cell=cell,
                )
        if single:
            used_set = {t for t in used}
            if used_set != {SINGLE_TRIGGER_CELL_TRIGGER} or total == 0:
                _add(
                    VIOLATION_SINGLE_TRIGGER_CELL,
                    f"single_trigger_cell must carry exactly "
                    f"{SINGLE_TRIGGER_CELL_TRIGGER!r}, got {sorted(used_set)}",
                    cell=cell,
                )

    return PartitionReport(
        rows=tuple(rows),
        violations=tuple(violations),
        quota=quota,
        denylist=denylist,
        options=options,
        tasks_sha256="",
        tasks_rel_path="",
    )


def audit_partition(
    tasks_path: str | Path,
    *,
    quota: QuotaPayload | None = None,
    denylist: PilotDenylist | None = None,
    options: PartitionOptions | None = None,
    repo_root: Path = REPO_ROOT,
) -> PartitionReport:
    """Full-file fail-closed partition audit (load + validate + assert)."""

    tasks_path = Path(tasks_path)
    quota = quota or load_quota(repo_root=repo_root)
    denylist = denylist or load_pilot_denylist(repo_root=repo_root)
    rows, schema_violations, tasks_sha = load_rows(tasks_path, repo_root=repo_root)
    report = audit_rows(
        rows,
        quota=quota,
        denylist=denylist,
        options=options,
    )
    all_violations = schema_violations + report.violations
    return PartitionReport(
        rows=report.rows,
        violations=all_violations,
        quota=quota,
        denylist=denylist,
        options=options or PartitionOptions(),
        tasks_sha256=tasks_sha,
        tasks_rel_path=_display_rel(tasks_path, repo_root=repo_root),
    )


# ---------------------------------------------------------------------------
# Trigger composition rehearsal (quota v1 x expert §5.3 recommendation)
# ---------------------------------------------------------------------------


def _default_planned_train_supply(
    recommendation: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    """Derive the rehearsal default planned train supply per (cell, trigger).

    Every recommended (used) trigger plans at least
    ``NONTRIVIAL_TRAIN_PLAN_MIN`` train rows (expert §5.3: "train 每个使用
    trigger 至少 30 条"), scaled by the trigger's holdout share of the
    cell's train quota (150/cell). This is a rehearsal default only: the
    real freeze reads the actual train membership of the partition.
    """

    derived: dict[str, dict[str, int]] = {}
    for cell, dist in recommendation.items():
        holdout_total = sum(dist.values())
        per_trigger: dict[str, int] = {}
        for trigger, n in dist.items():
            scaled = TRAIN_PER_CELL * n / holdout_total if holdout_total else 0
            per_trigger[trigger] = max(NONTRIVIAL_TRAIN_PLAN_MIN, round(scaled))
        derived[cell] = per_trigger
    return derived


def rehearse_trigger_composition(
    *,
    quota: QuotaPayload | None = None,
    recommendation: Mapping[str, Mapping[str, int]] | None = None,
    planned_train_supply: Mapping[str, Mapping[str, int]] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Recompute the expert §5.3 holdout trigger composition against quota v1
    and run every D-P5-8 check (synthetic input is sufficient to run this).

    ``recommendation`` defaults to the frozen expert §5.3 table (short names
    normalized); ``planned_train_supply`` defaults to the derived per-trigger
    train plan (see ``_default_planned_train_supply``). Returns the full
    serializable rehearsal payload (without self-hash; the writer adds it).
    """

    quota = quota or load_quota(repo_root=repo_root)
    recommendation = recommendation or EXPERT_HOLDOUT_TRIGGER_RECOMMENDATION
    normalized: dict[str, dict[str, int]] = {}
    for cell, dist in recommendation.items():
        if cell not in TRIGGER_DOMAINS:
            raise PartitionAssertionError(
                f"rehearsal recommendation covers unknown cell {cell!r}"
            )
        domain = TRIGGER_DOMAINS[cell]
        per_trigger: dict[str, int] = {}
        for trigger, n in dist.items():
            canonical = canonical_trigger(trigger)
            if canonical not in domain:
                raise PartitionAssertionError(
                    f"rehearsal trigger {canonical!r} outside domain of {cell!r}"
                )
            per_trigger[canonical] = int(n)
        normalized[cell] = per_trigger

    planned_input = dict(planned_train_supply) if planned_train_supply is not None else None
    planned: dict[str, dict[str, int]]
    if planned_input is None:
        planned = _default_planned_train_supply(normalized)
    else:
        planned = {
            cell: {canonical_trigger(t): int(n) for t, n in dist.items()}
            for cell, dist in planned_input.items()
        }

    cells_payload: dict[str, Any] = {}
    problems: list[str] = []
    for cell in sorted(TRIGGER_DOMAINS):
        domain = TRIGGER_DOMAINS[cell]
        dist = normalized.get(cell, {})
        holdout_total = quota.cell_total(cell, "holdout")
        holdout_levels = {
            level: quota.level_n(cell, "holdout", level) for level in DIFFICULTY_LEVELS
        }
        composed_total = sum(dist.values())
        quota_conformant = composed_total == holdout_total
        if not quota_conformant:
            problems.append(
                f"{cell}: recommendation sums to {composed_total}, quota holdout "
                f"is {holdout_total}"
            )

        used = Counter(dist)
        total = composed_total
        below = {
            trigger: n for trigger, n in sorted(used.items()) if n < USED_TRIGGER_MIN_N
        }
        train_plan = {
            trigger: int(planned.get(cell, {}).get(trigger, 0)) for trigger in domain
        }
        nontrivial = sorted(
            trigger
            for trigger in domain
            if domain[trigger] >= NONTRIVIAL_SFT_MIN
            or train_plan[trigger] >= NONTRIVIAL_TRAIN_PLAN_MIN
        )
        cap_applies = len(domain) >= 2 and len(nontrivial) >= 2
        max_share: float | None = None
        cap_ok = True
        if used and total > 0:
            _top_trigger, top_n = max(used.items(), key=lambda item: (item[1], item[0]))
            max_share = top_n / total
            cap_ok = not cap_applies or (top_n * 100 <= total * 70)
        single = cell in SINGLE_TRIGGER_CELLS
        single_ok = True
        if single:
            used_set = set(used)
            single_ok = total > 0 and used_set == {SINGLE_TRIGGER_CELL_TRIGGER}
        missing = sorted(set(domain) - set(used))
        ok = quota_conformant and not below and cap_ok and single_ok
        if not ok:
            problems.append(f"{cell}: D-P5-8 rehearsal checks failed")
        cells_payload[cell] = {
            "holdout_total": holdout_total,
            "holdout_by_level": holdout_levels,
            "recommended_triggers": dict(sorted(dist.items())),
            "sft_supply": {t: domain[t] for t in sorted(domain)},
            "planned_train_supply": train_plan,
            "nontrivial_triggers": nontrivial,
            "used_min_n": {
                "min_n": USED_TRIGGER_MIN_N,
                "ok": not below,
                "below": below,
            },
            "single_trigger_cap": {
                "max_share": SINGLE_TRIGGER_MAX_SHARE,
                "applies": cap_applies,
                "max_observed_share": max_share,
                "ok": cap_ok,
            },
            "single_trigger_cell": single,
            "single_trigger_ok": single_ok,
            "missing_domain_triggers": missing,
            "quota_conformant": quota_conformant,
            "ok": ok,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "rehearsal_id": REHEARSAL_ID,
        "source": (
            "expert-consult-p5-t3b-planning-20260809.md §5.3 recommendation "
            "crossed with phase6/data/plan030_p5_t3b_quota_v1.json"
        ),
        "nontrivial_supply_operationalization": (
            "SFT supply >= 8 OR T3b train planned supply >= 30 (board handoff "
            "p5_t3b_final_plan_20260809.md §7 item 4; frozen in this packet)"
        ),
        "note": (
            "D-P5-8 constraints are trigger-marginal; the trigger x difficulty "
            "cross-allocation inside each cell is a generation-lane decision "
            "and is NOT frozen here. Finish cells carry no trigger-nesting "
            "requirement (D-P5-8 covers the 8 non-Finish cells only)."
        ),
        "quota_sha256": quota.quota_sha256,
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "cells": cells_payload,
    }


# ---------------------------------------------------------------------------
# Artifacts: membership manifest (self-hashed) + evidence + verify
# ---------------------------------------------------------------------------


def _ledger_payload(rows: Sequence[PartitionRow]) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    for row in sorted(
        rows, key=lambda r: (r.split, r.cell, r.difficulty_level, r.task_id)
    ):
        if row.validity_skip_reason is not None:
            validity_entry: dict[str, Any] = {"skipped": row.validity_skip_reason}
        elif row.validity is not None:
            validity_entry = {
                "valid": row.validity.valid,
                "reason": row.validity.reason,
            }
        else:
            validity_entry = {"valid": False, "reason": "NOT_EVALUATED"}
        ledger.append(
            {
                "task_id": row.task_id,
                "cell": row.cell,
                "difficulty_level": row.difficulty_level,
                "split": row.split,
                "family_id": row.family_id,
                "skeleton_id": row.skeleton_id,
                "lexical_pack_id": row.lexical_pack_id,
                "trigger": row.trigger,
                "may_enter_gradient": row.may_enter_gradient,
                "validity": validity_entry,
                "task_sha256": row.line_sha256,
            }
        )
    return ledger


def _membership_payload(report: PartitionReport) -> dict[str, Any]:
    core = report.to_core_payload()
    payload = {**core, "membership": _ledger_payload(report.rows)}
    payload["self_sha256"] = sha256_bytes(canonical_json({k: v for k, v in payload.items() if k != "self_sha256"}))
    return payload


def _summary_payload(
    *,
    data_dir: Path,
    evidence_dir: Path,
    status: str,
    output_sha: dict[str, str],
) -> dict[str, Any]:
    without_hash = {
        "schema_version": SCHEMA_VERSION,
        "partition_id": PARTITION_ID,
        "data_dir": data_dir.name,
        "evidence_dir": evidence_dir.name,
        "files": sorted(OUTPUT_NAMES + EVIDENCE_NAMES),
        "status": status,
        "output_sha256": {name: output_sha[name] for name in sorted(output_sha)},
    }
    payload = dict(without_hash)
    payload["self_sha256"] = sha256_bytes(canonical_json(without_hash))
    return payload


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def build_artifacts(
    tasks_path: str | Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    quota: QuotaPayload | None = None,
    denylist: PilotDenylist | None = None,
    options: PartitionOptions | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed partition freeze: write artifacts only when every
    assertion passes; otherwise raise without writing anything."""

    report = audit_partition(
        tasks_path,
        quota=quota,
        denylist=denylist,
        options=options,
        repo_root=repo_root,
    )
    report.assert_clean()

    membership = _membership_payload(report)
    rehearsal = rehearse_trigger_composition(quota=report.quota, repo_root=repo_root)
    rehearsal_payload = dict(rehearsal)
    rehearsal_payload["self_sha256"] = sha256_bytes(
        canonical_json({k: v for k, v in rehearsal_payload.items() if k != "self_sha256"})
    )

    output_sha: dict[str, str] = {
        "membership_manifest.json": _write_bytes(
            data_dir / "membership_manifest.json", canonical_json(membership)
        ),
        "partition_report.json": _write_bytes(
            evidence_dir / "partition_report.json",
            canonical_json(report.to_core_payload()),
        ),
        "trigger_rehearsal.json": _write_bytes(
            evidence_dir / "trigger_rehearsal.json", canonical_json(rehearsal_payload)
        ),
    }
    summary = _summary_payload(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        status="PASS",
        output_sha=output_sha,
    )
    output_sha["summary.json"] = _write_bytes(
        evidence_dir / "summary.json", canonical_json(summary)
    )
    return {
        "status": "PASS",
        "partition_id": PARTITION_ID,
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "output_sha256": output_sha,
        "members": len(report.rows),
        "violations": 0,
    }


def verify_artifacts(
    tasks_path: str | Path,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    quota: QuotaPayload | None = None,
    denylist: PilotDenylist | None = None,
    options: PartitionOptions | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Rebuild every artifact in memory and require byte-identical persistence."""

    report = audit_partition(
        tasks_path,
        quota=quota,
        denylist=denylist,
        options=options,
        repo_root=repo_root,
    )
    report.assert_clean()

    membership_bytes = canonical_json(_membership_payload(report))
    report_bytes = canonical_json(report.to_core_payload())
    rehearsal = rehearse_trigger_composition(quota=report.quota, repo_root=repo_root)
    rehearsal_payload = dict(rehearsal)
    rehearsal_payload["self_sha256"] = sha256_bytes(
        canonical_json({k: v for k, v in rehearsal_payload.items() if k != "self_sha256"})
    )
    rehearsal_bytes = canonical_json(rehearsal_payload)

    output_sha: dict[str, str] = {
        "membership_manifest.json": sha256_bytes(membership_bytes),
        "partition_report.json": sha256_bytes(report_bytes),
        "trigger_rehearsal.json": sha256_bytes(rehearsal_bytes),
    }
    summary_bytes = canonical_json(
        _summary_payload(
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            status="PASS",
            output_sha=output_sha,
        )
    )

    expected_files: dict[str, tuple[Path, bytes]] = {
        "membership_manifest.json": (data_dir / "membership_manifest.json", membership_bytes),
        "partition_report.json": (evidence_dir / "partition_report.json", report_bytes),
        "trigger_rehearsal.json": (evidence_dir / "trigger_rehearsal.json", rehearsal_bytes),
        "summary.json": (evidence_dir / "summary.json", summary_bytes),
    }
    for _name, (path, expected) in expected_files.items():
        if not path.is_file() or path.read_bytes() != expected:
            raise PartitionAssertionError(f"persisted partition artifact drift: {path}")

    manifest = _json_object(data_dir / "membership_manifest.json")
    claimed = manifest.get("self_sha256")
    without = {k: v for k, v in manifest.items() if k != "self_sha256"}
    if claimed != sha256_bytes(canonical_json(without)):
        raise PartitionAssertionError("membership manifest self-hash drift")

    rehearsal_file = _json_object(evidence_dir / "trigger_rehearsal.json")
    claimed_r = rehearsal_file.get("self_sha256")
    without_r = {k: v for k, v in rehearsal_file.items() if k != "self_sha256"}
    if claimed_r != sha256_bytes(canonical_json(without_r)):
        raise PartitionAssertionError("trigger rehearsal self-hash drift")

    summary = _json_object(evidence_dir / "summary.json")
    claimed_s = summary.get("self_sha256")
    without_s = {k: v for k, v in summary.items() if k != "self_sha256"}
    if claimed_s != sha256_bytes(canonical_json(without_s)):
        raise PartitionAssertionError("summary self-hash drift")

    return {
        "status": "PASS",
        "partition_id": PARTITION_ID,
        "file_count": len(OUTPUT_NAMES) + len(EVIDENCE_NAMES),
        "members": len(report.rows),
        "violations": 0,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan 030 P5-T3b partition freeze assertions (CPU-only)"
    )
    parser.add_argument("command", choices=("build", "verify", "rehearse"))
    parser.add_argument("--tasks", type=Path, help="membership tasks jsonl (build/verify)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--quota", type=Path, default=DEFAULT_QUOTA_PATH)
    parser.add_argument("--pilot-families", type=Path, default=DEFAULT_PILOT_FAMILIES_PATH)
    parser.add_argument("--pilot-tasks", type=Path, default=DEFAULT_PILOT_TASKS_PATH)
    parser.add_argument(
        "--authorize-above-floor",
        action="append",
        default=[],
        help="holdout cell explicitly authorized to exceed its floor (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "rehearse":
            quota = load_quota(args.quota)
            rehearsal = rehearse_trigger_composition(quota=quota)
            rehearsal_payload = dict(rehearsal)
            rehearsal_payload["self_sha256"] = sha256_bytes(
                canonical_json(
                    {k: v for k, v in rehearsal_payload.items() if k != "self_sha256"}
                )
            )
            path = args.evidence_dir / "trigger_rehearsal.json"
            _write_bytes(path, canonical_json(rehearsal_payload))
            result = {
                "status": rehearsal["status"],
                "rehearsal_id": REHEARSAL_ID,
                "output": str(path),
                "problems": rehearsal["problems"],
            }
        else:
            if args.tasks is None:
                parser.error(f"{args.command} requires --tasks")
            denylist = load_pilot_denylist(
                pilot_families_path=args.pilot_families,
                pilot_tasks_path=args.pilot_tasks,
            )
            options = PartitionOptions(
                authorized_above_floor=frozenset(args.authorize_above_floor)
            )
            if args.command == "build":
                result = build_artifacts(
                    args.tasks,
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    quota=load_quota(args.quota),
                    denylist=denylist,
                    options=options,
                )
            else:
                result = verify_artifacts(
                    args.tasks,
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    quota=load_quota(args.quota),
                    denylist=denylist,
                    options=options,
                )
    except PartitionAssertionError as exc:
        print(f"P5_T3B_PARTITION_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
