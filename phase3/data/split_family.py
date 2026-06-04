"""B2 — Global family-level train/val/eval_holdout split.

Per plan §4.1, the splitter operates on the union of all four Stream ①
bucket files; it never splits each bucket independently.  Families are
inviolable: every row sharing ``family_id`` must land in the same split,
and every pair (A/B contrast, canonical/naturalized) inherits this
constraint by construction (B3's family_id derivation collapses pair
sides into a single anchor).

Default ratios:

  train          ≈ 92 %
  val            ≈  5 %   (training-time logging, NOT used by Exit Gate)
  eval_holdout   ≈  3 %   (Phase 3 L2/L3 + Phase 7 candidate pool)

Hard invariants enforced post-split (``assert_family_split_invariant``):

  1. ∀ family_id : all rows in one split.
  2. ∀ pair_id non-null : both A and B in the same split.
  3. ∀ naturalized pair : the canonical pair sits in the same split.
  4. Per-bucket distribution drift across splits ≤ 3pp (when feasible
     given small bucket sizes).
  5. eval_holdout contains ≥ 30 rows per task_type and per
     persona_subgroup.
  6. eval_holdout contains ≥ 15 rows per ``expected_terminal_action``
     in {Finish, Escalate, FinishWithRefusal}.

Outputs (written next to the manifest tree produced by B1):

  ``<dataset_root>/splits/<split>/<bucket>.jsonl``   (training rows)
  ``<dataset_root>/splits/<split>/<bucket>.manifest.jsonl``  (manifest)
  ``<dataset_root>/_meta/split_report.json``          (gate report)

The trainer-visible JSONL is copied verbatim from
``<dataset_root>/llamafactory/<bucket>.jsonl`` after filtering on
``sample_id``; the manifest copy has its ``split`` field populated.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import STREAM1_FILES, _build_dataset_info

DEFAULT_RATIOS: dict[str, float] = {
    "train": 0.92,
    "val": 0.05,
    "eval_holdout": 0.03,
}
SPLIT_NAMES = tuple(DEFAULT_RATIOS.keys())

# Drift / coverage thresholds — see plan §4.1.
PER_BUCKET_DRIFT_TOLERANCE_PP: float = 3.0
MIN_BUCKET_SIZE_FOR_DRIFT_GATE: int = 200
EVAL_MIN_PER_TASK_TYPE: int = 30
EVAL_MIN_PER_PERSONA_SUBGROUP: int = 30
EVAL_MIN_PER_TERMINAL_ACTION: int = 15

TERMINAL_ACTIONS_TO_COVER: frozenset[str] = frozenset(
    {"Finish", "Escalate", "FinishWithRefusal"}
)


class SplitInvariantError(RuntimeError):
    """Raised when a hard family-split invariant is violated."""


# ---------------------------------------------------------------------------
# Split data model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FamilyMembership:
    """All sample_ids that belong to one family across all 4 buckets."""

    family_id: str
    members: list[str] = field(default_factory=list)
    by_bucket: dict[str, int] = field(default_factory=dict)
    pair_ids: set[str] = field(default_factory=set)
    naturalization_of: set[str] = field(default_factory=set)


@dataclass(slots=True)
class SplitDecision:
    """Final family -> split mapping + per-bucket sample-id sets."""

    family_to_split: dict[str, str]
    sample_to_split: dict[str, str]
    bucket_split_counts: dict[str, dict[str, int]]  # bucket -> split -> count
    bucket_total_counts: dict[str, int]
    eval_breakdown: dict[str, Any]  # task_type / persona / terminal / drift

    def to_report(self) -> dict[str, Any]:
        return {
            "family_count": len(self.family_to_split),
            "split_family_counts": dict(
                Counter(self.family_to_split.values())
            ),
            "bucket_total_counts": self.bucket_total_counts,
            "bucket_split_counts": self.bucket_split_counts,
            "eval_holdout_breakdown": self.eval_breakdown,
            "sample_total": len(self.sample_to_split),
        }


# ---------------------------------------------------------------------------
# Loading + family grouping
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _load_all_manifests(dataset_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Returns ``{bucket: manifest_rows}`` keyed by the bucket logical name."""

    manifest_root = dataset_root / "manifest"
    out: dict[str, list[dict[str, Any]]] = {}
    for bucket, file_name in STREAM1_FILES.items():
        path = manifest_root / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl"
        out[bucket] = _read_jsonl(path)
    return out


def group_by_family(
    manifests: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, FamilyMembership]:
    families: dict[str, FamilyMembership] = {}
    for bucket, rows in manifests.items():
        for row in rows:
            fam = str(row.get("family_id") or "")
            if not fam:
                raise SplitInvariantError(
                    f"manifest row {row.get('sample_id')!r} in bucket {bucket} missing family_id"
                )
            mem = families.setdefault(fam, FamilyMembership(family_id=fam))
            sample_id = str(row.get("sample_id"))
            mem.members.append(sample_id)
            mem.by_bucket[bucket] = mem.by_bucket.get(bucket, 0) + 1
            pid = row.get("pair_id")
            if isinstance(pid, str) and pid:
                mem.pair_ids.add(pid)
            nof = row.get("naturalization_of")
            if isinstance(nof, str) and nof:
                mem.naturalization_of.add(nof)
    return families


# ---------------------------------------------------------------------------
# Family hashing → deterministic split assignment
# ---------------------------------------------------------------------------


def _family_hash_bucket(family_id: str, salt: str = "") -> float:
    """Map a family_id to a uniform float in [0, 1) using SHA1."""

    digest = hashlib.sha1(f"{salt}|{family_id}".encode()).digest()
    # First 8 bytes → big-endian uint → divide by 2**64 for uniform [0, 1).
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_splits(
    families: Mapping[str, FamilyMembership],
    *,
    ratios: Mapping[str, float] | None = None,
    seed: str = "phase3-v1",
) -> dict[str, str]:
    """Deterministic per-family split assignment.

    Sort families by their hash bucket and fill the splits in the order
    ``train`` → ``val`` → ``eval_holdout`` so that the largest fraction
    ``train`` absorbs hash collisions.
    """

    ratios = dict(ratios or DEFAULT_RATIOS)
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0 (got {sum(ratios.values())})")
    family_ids = sorted(families.keys())
    ranked = sorted(family_ids, key=lambda fid: _family_hash_bucket(fid, seed))
    n = len(ranked)
    cutoffs: list[tuple[str, int]] = []
    cumulative = 0.0
    for split, frac in ratios.items():
        cumulative += frac
        cutoffs.append((split, round(cumulative * n)))
    cutoffs[-1] = (cutoffs[-1][0], n)  # absorb floating-point drift.

    assignment: dict[str, str] = {}
    prev = 0
    for split, end in cutoffs:
        for fid in ranked[prev:end]:
            assignment[fid] = split
        prev = end
    return assignment


# ---------------------------------------------------------------------------
# Invariant enforcement
# ---------------------------------------------------------------------------


def assert_family_split_invariant(
    *,
    manifests: Mapping[str, Iterable[Mapping[str, Any]]],
    sample_to_split: Mapping[str, str],
    family_to_split: Mapping[str, str],
    ratios: Mapping[str, float] | None = None,
    strict_coverage: bool = True,
    strict_distribution: bool = True,
) -> dict[str, Any]:
    """Plan §4.1 hard invariants 1-6.

    Returns the eval_holdout coverage breakdown ``{dim: {value: count}}``
    so the caller can stash it in the gate report.

    ``strict_coverage`` controls whether the coverage minimums (#5/#6)
    are treated as fatal.  ``strict_distribution`` controls the source-file
    drift gate (#4).  Set both ``False`` during dev / canary runs where
    the input is too small to satisfy the Phase 3 production minima; the
    invariant counters are still reported.
    """

    # Re-derive family membership from the manifests so we don't trust the
    # caller's grouping silently.
    families = group_by_family(manifests)

    # (1) every member of a family must share a split
    for fam_id, mem in families.items():
        target = family_to_split.get(fam_id)
        if target is None:
            raise SplitInvariantError(f"family {fam_id} missing split assignment")
        for sample_id in mem.members:
            if sample_to_split.get(sample_id) != target:
                raise SplitInvariantError(
                    f"family {fam_id} member {sample_id} assigned to "
                    f"{sample_to_split.get(sample_id)!r}, expected {target!r}"
                )

    # (2)+(3) pair / naturalized must share split.  Family-level grouping
    # already guarantees this when family_id derivation collapses pair
    # sides into a single key (see B3 ``derive_family_id``).  Re-verify
    # explicitly in case manifests carry hand-set family_ids.
    pair_to_split: dict[str, set[str]] = defaultdict(set)
    nat_to_split: dict[str, set[str]] = defaultdict(set)
    for rows in manifests.values():
        for row in rows:
            sid = str(row.get("sample_id"))
            sp = sample_to_split.get(sid)
            pid = row.get("pair_id")
            if isinstance(pid, str) and pid:
                pair_to_split[pid].add(str(sp))
            nof = row.get("naturalization_of")
            if isinstance(nof, str) and nof:
                nat_to_split[nof].add(str(sp))
    for pid, splits in pair_to_split.items():
        if len(splits) != 1:
            raise SplitInvariantError(
                f"pair {pid} spans multiple splits: {sorted(splits)}"
            )
    for canonical, splits in nat_to_split.items():
        if len(splits) != 1:
            raise SplitInvariantError(
                f"naturalized pair canonical {canonical} spans splits: {sorted(splits)}"
            )
        canonical_splits = pair_to_split.get(canonical)
        if canonical_splits is not None and canonical_splits != splits:
            raise SplitInvariantError(
                f"naturalized pair canonical {canonical} split "
                f"{sorted(splits)} != canonical split {sorted(canonical_splits)}"
            )

    # (4) per-bucket distribution drift.
    expected_ratios = dict(ratios or DEFAULT_RATIOS)
    drift_report: dict[str, dict[str, float]] = {}
    for bucket, rows in manifests.items():
        rows = list(rows)
        if not rows:
            continue
        n = len(rows)
        per_split: Counter[str] = Counter()
        for row in rows:
            sid = str(row.get("sample_id"))
            per_split[sample_to_split.get(sid, "<missing>")] += 1
        actual = {split: per_split.get(split, 0) / n for split in SPLIT_NAMES}
        drift = {
            split: abs(actual[split] - expected_ratios[split]) * 100
            for split in SPLIT_NAMES
        }
        drift_report[bucket] = drift
        # The 3pp bucket-drift gate is meaningful for main/contrast sized pools,
        # but it is not always feasible for small family-coupled supplements
        # (notably naturalized_pairs=39 and adversarial=142 after rc4 rescan).
        # Plan §4.1 says to enforce drift only "when feasible"; for small
        # buckets we still report drift but do not block the split.
        if strict_distribution and n >= MIN_BUCKET_SIZE_FOR_DRIFT_GATE:
            for split, pp in drift.items():
                if pp > PER_BUCKET_DRIFT_TOLERANCE_PP:
                    raise SplitInvariantError(
                        f"bucket {bucket} split={split} drift {pp:.1f}pp > "
                        f"{PER_BUCKET_DRIFT_TOLERANCE_PP}pp"
                    )

    # (5)+(6) eval_holdout coverage.
    all_task_types: set[Any] = set()
    all_persona_subgroups: set[Any] = set()
    eval_holdout_rows: list[Mapping[str, Any]] = []
    for rows in manifests.values():
        for row in rows:
            all_task_types.add(row.get("task_type"))
            all_persona_subgroups.add(row.get("persona_subgroup"))
            sid = str(row.get("sample_id"))
            if sample_to_split.get(sid) == "eval_holdout":
                eval_holdout_rows.append(row)
    task_type_counts = Counter(str(row.get("task_type")) for row in eval_holdout_rows)
    persona_counts = Counter(str(row.get("persona_subgroup")) for row in eval_holdout_rows)
    terminal_counts = Counter(
        str(row.get("expected_terminal_action")) for row in eval_holdout_rows
    )

    if strict_coverage:
        for value in sorted(all_task_types, key=str):
            count = task_type_counts.get(str(value), 0)
            if count < EVAL_MIN_PER_TASK_TYPE:
                raise SplitInvariantError(
                    f"eval_holdout coverage: task_type={value!r} count={count} "
                    f"< {EVAL_MIN_PER_TASK_TYPE}"
                )
        for value in sorted(all_persona_subgroups, key=str):
            count = persona_counts.get(str(value), 0)
            if count < EVAL_MIN_PER_PERSONA_SUBGROUP:
                raise SplitInvariantError(
                    f"eval_holdout coverage: persona_subgroup={value!r} count={count} "
                    f"< {EVAL_MIN_PER_PERSONA_SUBGROUP}"
                )
        for term in TERMINAL_ACTIONS_TO_COVER:
            if terminal_counts.get(term, 0) < EVAL_MIN_PER_TERMINAL_ACTION:
                raise SplitInvariantError(
                    f"eval_holdout coverage: terminal {term!r} count="
                    f"{terminal_counts.get(term, 0)} < {EVAL_MIN_PER_TERMINAL_ACTION}"
                )

    return {
        "by_task_type": dict(task_type_counts),
        "by_persona_subgroup": dict(persona_counts),
        "by_expected_terminal_action": dict(terminal_counts),
        "bucket_split_drift_pp": drift_report,
    }


def _repair_eval_holdout_coverage(
    *,
    manifests: Mapping[str, list[dict[str, Any]]],
    families: Mapping[str, FamilyMembership],
    family_to_split: dict[str, str],
    sample_to_split: dict[str, str],
) -> None:
    """Greedily move whole families into eval_holdout to satisfy coverage gates.

    The base hash split targets ~3% eval_holdout, but exact coverage constraints
    (>=30 per task_type/persona and >=15 per terminal) are categorical and may be
    impossible to hit by random hash alone.  This repair preserves the hard
    family/pair invariant by moving whole families.
    """

    sample_meta: dict[str, Mapping[str, Any]] = {}
    for rows in manifests.values():
        for row in rows:
            sample_meta[str(row.get("sample_id"))] = row

    def eval_rows() -> list[Mapping[str, Any]]:
        return [
            row
            for sid, row in sample_meta.items()
            if sample_to_split.get(sid) == "eval_holdout"
        ]

    def deficits() -> list[tuple[str, str, int]]:
        rows = eval_rows()
        out: list[tuple[str, str, int]] = []
        all_task_types = {str(r.get("task_type")) for r in sample_meta.values()}
        all_personas = {str(r.get("persona_subgroup")) for r in sample_meta.values()}
        task_counts = Counter(str(r.get("task_type")) for r in rows)
        persona_counts = Counter(str(r.get("persona_subgroup")) for r in rows)
        terminal_counts = Counter(str(r.get("expected_terminal_action")) for r in rows)
        for value in sorted(all_task_types):
            missing = EVAL_MIN_PER_TASK_TYPE - task_counts.get(value, 0)
            if missing > 0:
                out.append(("task_type", value, missing))
        for value in sorted(all_personas):
            missing = EVAL_MIN_PER_PERSONA_SUBGROUP - persona_counts.get(value, 0)
            if missing > 0:
                out.append(("persona_subgroup", value, missing))
        for value in TERMINAL_ACTIONS_TO_COVER:
            missing = EVAL_MIN_PER_TERMINAL_ACTION - terminal_counts.get(value, 0)
            if missing > 0:
                out.append(("expected_terminal_action", value, missing))
        return out

    def family_gain(fam: FamilyMembership, key: str, value: str) -> int:
        if family_to_split.get(fam.family_id) == "eval_holdout":
            return -1
        return sum(
            1
            for sid in fam.members
            if str(sample_meta.get(sid, {}).get(key)) == value
        )

    # Bound the loop so a malformed dataset cannot spin forever.
    for _ in range(len(families)):
        missing = deficits()
        if not missing:
            return
        key, value, _need = max(missing, key=lambda item: item[2])
        candidates = sorted(
            families.values(),
            key=lambda fam: (family_gain(fam, key, value), len(fam.members)),
            reverse=True,
        )
        chosen = next((fam for fam in candidates if family_gain(fam, key, value) > 0), None)
        if chosen is None:
            return
        family_to_split[chosen.family_id] = "eval_holdout"
        for sid in chosen.members:
            sample_to_split[sid] = "eval_holdout"


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def split_family_level(
    *,
    dataset_root: Path | str,
    ratios: Mapping[str, float] | None = None,
    seed: str = "phase3-v1",
    strict_coverage: bool = True,
) -> SplitDecision:
    """Run the family-level splitter on an existing B1 output tree.

    Writes ``splits/<split>/<bucket>.jsonl`` + matching manifest copies
    and a ``_meta/split_report.json`` summary.  Reads from
    ``<dataset_root>/llamafactory/`` + ``<dataset_root>/manifest/``.
    """

    root = Path(dataset_root)
    manifests = _load_all_manifests(root)
    families = group_by_family(manifests)
    effective_ratios = dict(ratios or DEFAULT_RATIOS)
    sample_to_split: dict[str, str] = {}
    eval_breakdown: dict[str, Any]
    last_error: SplitInvariantError | None = None
    # Production split has hard distribution/coverage gates.  Hash-salt retry
    # keeps the splitter deterministic for a fixed successful seed while
    # avoiding accidental halt on a bad first salt.
    max_attempts = 256 if strict_coverage else 1
    for attempt in range(max_attempts):
        attempt_seed = seed if attempt == 0 else f"{seed}:{attempt}"
        family_to_split = assign_splits(families, ratios=ratios, seed=attempt_seed)
        sample_to_split = {}
        for fam in families.values():
            target = family_to_split[fam.family_id]
            for sample_id in fam.members:
                sample_to_split[sample_id] = target
        if strict_coverage:
            _repair_eval_holdout_coverage(
                manifests=manifests,
                families=families,
                family_to_split=family_to_split,
                sample_to_split=sample_to_split,
            )
        try:
            eval_breakdown = assert_family_split_invariant(
                manifests=manifests,
                sample_to_split=sample_to_split,
                family_to_split=family_to_split,
                ratios=effective_ratios,
                strict_coverage=strict_coverage,
                strict_distribution=strict_coverage,
            )
            seed = attempt_seed
            break
        except SplitInvariantError as exc:
            last_error = exc
            if not strict_coverage:
                raise
    else:
        assert last_error is not None
        raise last_error

    bucket_split_counts: dict[str, dict[str, int]] = {}
    bucket_total_counts: dict[str, int] = {}
    aggregate_split_rows: dict[str, list[dict[str, Any]]] = {
        split: [] for split in SPLIT_NAMES
    }
    aggregate_split_manifests: dict[str, list[dict[str, Any]]] = {
        split: [] for split in SPLIT_NAMES
    }
    splits_root = root / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)

    for bucket, file_name in STREAM1_FILES.items():
        llf_rows = _read_jsonl(root / "llamafactory" / file_name)
        manifest_rows = manifests[bucket]
        bucket_total_counts[bucket] = len(manifest_rows)
        per_split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        per_split_manifests: dict[str, list[dict[str, Any]]] = defaultdict(list)

        sid_to_llf = {str(row["sample_id"]): row for row in llf_rows}
        for mrow in manifest_rows:
            sid = str(mrow.get("sample_id"))
            split = sample_to_split.get(sid)
            if split is None:
                raise SplitInvariantError(
                    f"sample {sid} in bucket {bucket} missing split assignment"
                )
            mrow_out = dict(mrow)
            mrow_out["split"] = split
            per_split_manifests[split].append(mrow_out)
            llf_row = sid_to_llf.get(sid)
            if llf_row is None:
                raise SplitInvariantError(
                    f"manifest sample {sid} in bucket {bucket} has no matching "
                    f"llamafactory row"
                )
            per_split_rows[split].append(llf_row)

        counts: dict[str, int] = {}
        for split in SPLIT_NAMES:
            split_dir = splits_root / split
            split_dir.mkdir(parents=True, exist_ok=True)
            _write_jsonl(split_dir / file_name, per_split_rows.get(split, []))
            _write_jsonl(
                split_dir / f"{file_name.removesuffix('.jsonl')}.manifest.jsonl",
                per_split_manifests.get(split, []),
            )
            aggregate_split_rows[split].extend(per_split_rows.get(split, []))
            aggregate_split_manifests[split].extend(
                per_split_manifests.get(split, [])
            )
            counts[split] = len(per_split_manifests.get(split, []))
        bucket_split_counts[bucket] = counts

    for split in SPLIT_NAMES:
        split_dir = splits_root / split
        _write_jsonl(split_dir / f"agent_sft_{split}.jsonl", aggregate_split_rows[split])
        _write_jsonl(
            split_dir / f"agent_sft_{split}.manifest.jsonl",
            aggregate_split_manifests[split],
        )

    _write_dataset_info_with_splits(root / "llamafactory" / "dataset_info.json")

    decision = SplitDecision(
        family_to_split=family_to_split,
        sample_to_split=sample_to_split,
        bucket_split_counts=bucket_split_counts,
        bucket_total_counts=bucket_total_counts,
        eval_breakdown=eval_breakdown,
    )

    report_path = root / "_meta" / "split_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "ratios": effective_ratios,
                "seed": seed,
                "strict_coverage": strict_coverage,
                **decision.to_report(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return decision


def _write_dataset_info_with_splits(path: Path) -> None:
    """Register raw buckets plus B2 materialized train/val/eval datasets.

    The root bucket keys are retained for inspection/backward compatibility,
    but training YAMLs should consume the split-specific keys so holdout rows
    never leak into the train set.
    """

    info = _build_dataset_info(STREAM1_FILES)
    for split in SPLIT_NAMES:
        aggregate_key = f"agent_sft_{split}"
        info[aggregate_key] = {
            "file_name": f"../splits/{split}/{aggregate_key}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "tools": "tools"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "observation_tag": "observation",
            },
        }
        for bucket, file_name in STREAM1_FILES.items():
            key = f"agent_sft_{bucket}_{split}"
            info[key] = {
                "file_name": f"../splits/{split}/{file_name}",
                "formatting": "sharegpt",
                "columns": {"messages": "messages", "tools": "tools"},
                "tags": {
                    "role_tag": "role",
                    "content_tag": "content",
                    "user_tag": "user",
                    "assistant_tag": "assistant",
                    "observation_tag": "observation",
                },
            }
    path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 family-level splitter (B2).")
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Phase 3 dataset root produced by convert_stream1_to_llamafactory.convert_dir.",
    )
    parser.add_argument(
        "--seed",
        default="phase3-v1",
        help="Hash salt that controls family → split assignment.",
    )
    parser.add_argument(
        "--no-strict-coverage",
        action="store_true",
        help="Allow eval_holdout below per-bucket coverage minimums (canary runs).",
    )
    args = parser.parse_args()

    decision = split_family_level(
        dataset_root=args.dataset_root,
        seed=args.seed,
        strict_coverage=not args.no_strict_coverage,
    )
    print(json.dumps(decision.to_report(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "DEFAULT_RATIOS",
    "SPLIT_NAMES",
    "FamilyMembership",
    "SplitDecision",
    "SplitInvariantError",
    "assert_family_split_invariant",
    "assign_splits",
    "group_by_family",
    "split_family_level",
]
