"""Plan 030 S0.3 isolation labeling + effective promotion panel (T4).

CPU / additive-only / zero GPU:
  - reads T3b per-task verdicts and frozen pool inputs (read-only)
  - writes NEW isolation manifests + evidence under allowed paths only
  - never mutates phase6/data/** or phase6/artifacts/** frozen trees
  - never calls models / CUDA / training / K8

Owner correction (2026-07-27): effective promotion panel size is mechanical
**37** (not document S0.3 "36") = 6 promotion generated-hard valid + 31 non-gh
valid 0–1. TARGET_CROSS valid 0–1=38 was historical; T3b cross is 37.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import _canonical, _sha
from phase6.sr6_entailment_audit import (
    GENHARD_NEVER_IN_C15_PANEL,
    GENHARD_RETENTION_SATURATION,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_T3B_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727"
)
DEFAULT_SKELETON = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
DEFAULT_C15_SKELETON = (
    REPO_ROOT / "phase6/data/sr6_c15_rek8_curriculum/c15_rek8_candidate_skeleton.jsonl"
)
DEFAULT_BRIDGE_TASKS = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/tasks"
DEFAULT_HARD_TRAIN_V2 = REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_s0_isolation_v1"
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_s0_isolation_evidence/plan030_t4_20260727"
)

STATUS_INVALID = "INVALID_LABEL_NOT_ENTAILED"
SOURCE_GENHARD = "authorized_live_supplemental_generation"
SOURCE_BRIDGE = "bridge_l1"
SOURCE_HARD_TRAIN = "hard_train_v2"

# Owner-directed mechanical panel size (T3b valid 0–1 unique = 37).
TARGET_PROMOTION_PANEL_SIZE = 37
TARGET_GENHARD_INVALID = 42
TARGET_BRIDGE_INVALID = 24
TARGET_HARD_TRAIN_INVALID = 72
TARGET_HARD_TRAIN_GHOST = 52
TARGET_HARD_TRAIN_FROZEN = 20
TARGET_HARD_TRAIN_USABLE = 228
FAMILY_MAX_SHARE = 0.30

RUN_ID = "plan030_t4_20260727"
SCHEMA_VERSION = 1
SYNTH_DIM_RE = re.compile(r"^synthesis_dimension:(.+)$")


class IsolationError(RuntimeError):
    """Fail-closed isolation error."""


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode()
    path.write_bytes(payload)
    return _sha(payload)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise IsolationError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(obj, dict):
                raise IsolationError(f"non-object JSONL row {path}:{line_no}")
            rows.append(obj)
    return rows


def _read_jsonl_with_line_hashes(path: Path) -> list[dict[str, Any]]:
    """Read JSONL preserving 1-based line numbers and raw-line sha256."""

    rows: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise IsolationError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(obj, dict):
                raise IsolationError(f"non-object JSONL row {path}:{line_no}")
            obj = dict(obj)
            obj["_source_line_no"] = line_no
            obj["_source_line_sha256"] = hashlib.sha256(raw).hexdigest()
            obj["_source_line_raw"] = raw
            rows.append(obj)
    return rows


def _tree_sha(dir_path: Path, pattern: str = "*.json") -> str:
    h = hashlib.sha256()
    for p in sorted(dir_path.glob(pattern)):
        h.update(p.name.encode())
        h.update(_sha_file(p).encode())
    return h.hexdigest()


def load_t3b_verdicts(t3b_dir: Path) -> list[dict[str, Any]]:
    path = t3b_dir / "per_task_verdicts.jsonl"
    if not path.is_file():
        raise IsolationError(f"missing T3b verdicts: {path}")
    return _read_jsonl(path)


def load_skeleton_index(skeleton_path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(skeleton_path)
    by_tid: dict[str, dict[str, Any]] = {}
    for row in rows:
        tid = str(row.get("task_id") or "")
        if tid:
            by_tid[tid] = row
    return by_tid


def load_c15_membership(c15_skeleton_path: Path) -> dict[str, str]:
    """task_id -> panel_role for C15 re-K8 skeleton."""

    if not c15_skeleton_path.is_file():
        raise IsolationError(f"missing C15 skeleton: {c15_skeleton_path}")
    roles: dict[str, str] = {}
    for row in _read_jsonl(c15_skeleton_path):
        tid = str(row.get("task_id") or "")
        role = str(row.get("panel_role") or "")
        if tid:
            roles[tid] = role
    return roles


def _caliber_for_genhard(task_id: str, c15_roles: Mapping[str, str]) -> str:
    if task_id in GENHARD_NEVER_IN_C15_PANEL or task_id not in c15_roles:
        return "pool_only"
    return "panel"


def build_generated_hard_isolation(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    skeleton_by_tid: Mapping[str, Mapping[str, Any]],
    c15_roles: Mapping[str, str],
    repo_root: Path,
) -> list[dict[str, Any]]:
    inv = [
        v for v in verdicts if v.get("source") == SOURCE_GENHARD and v.get("verdict") == "invalid"
    ]
    inv = sorted(inv, key=lambda r: str(r.get("task_id") or ""))
    if len(inv) != TARGET_GENHARD_INVALID:
        raise IsolationError(
            f"generated-hard invalid expected {TARGET_GENHARD_INVALID}, got {len(inv)}"
        )
    # No valid/check mixed in.
    if any(v.get("verdict") != "invalid" for v in inv):
        raise IsolationError("generated-hard isolation mixed non-invalid rows")

    out: list[dict[str, Any]] = []
    for v in inv:
        tid = str(v.get("task_id") or "")
        sk = skeleton_by_tid.get(tid)
        if sk is None:
            raise IsolationError(f"generated-hard task missing from 390 skeleton: {tid}")
        ref = sk.get("canonical_task_reference")
        if not isinstance(ref, dict):
            raise IsolationError(f"missing canonical_task_reference for {tid}")
        path_s = str(ref.get("path") or "")
        path = Path(path_s)
        if not path.is_absolute():
            path = repo_root / path
        if not path.is_file():
            raise IsolationError(f"task file missing for {tid}: {path}")
        file_sha = _sha_file(path)
        ref_file_sha = ref.get("file_sha256")
        if isinstance(ref_file_sha, str) and ref_file_sha and ref_file_sha != file_sha:
            raise IsolationError(f"file sha mismatch for {tid}: live={file_sha} ref={ref_file_sha}")
        role = c15_roles.get(tid)
        scope_c15 = role is not None
        scope_promo = role == "PROMOTION_QUEUE"
        caliber = _caliber_for_genhard(tid, c15_roles)
        out.append(
            {
                "caliber": caliber,
                "canonical_task_reference": {
                    "file_sha256": file_sha,
                    "line": ref.get("line"),
                    "line_sha256": ref.get("line_sha256"),
                    "path": path_s,
                },
                "prepared_candidate_id": v.get("prepared_candidate_id"),
                "reason": v.get("reason"),
                "ruleset_version": v.get("ruleset_version"),
                "scope_390_pool": True,
                "scope_c15_panel": scope_c15,
                "scope_promotion_queue": scope_promo,
                "source": SOURCE_GENHARD,
                "status": STATUS_INVALID,
                "task_id": tid,
                "task_type": v.get("task_type"),
                "terminal": v.get("terminal"),
                "trigger_family": v.get("trigger_family"),
            }
        )

    pool_only_ids = sorted(r["task_id"] for r in out if r["caliber"] == "pool_only")
    if pool_only_ids != ["sr5sup_c_016"]:
        raise IsolationError(f"pool_only must be exactly [sr5sup_c_016], got {pool_only_ids}")
    c15_inv = sum(1 for r in out if r["scope_c15_panel"])
    promo_inv = sum(1 for r in out if r["scope_promotion_queue"])
    if c15_inv != 41:
        raise IsolationError(f"C15 panel invalid expected 41, got {c15_inv}")
    if promo_inv != 41:
        raise IsolationError(f"promotion invalid expected 41, got {promo_inv}")
    return out


def build_bridge_isolation(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    bridge_tasks_dir: Path,
) -> list[dict[str, Any]]:
    inv = [
        v for v in verdicts if v.get("source") == SOURCE_BRIDGE and v.get("verdict") == "invalid"
    ]
    inv = sorted(inv, key=lambda r: str(r.get("task_id") or ""))
    if len(inv) != TARGET_BRIDGE_INVALID:
        raise IsolationError(f"bridge invalid expected {TARGET_BRIDGE_INVALID}, got {len(inv)}")
    if any(v.get("verdict") != "invalid" for v in inv):
        raise IsolationError("bridge isolation mixed non-invalid rows")

    out: list[dict[str, Any]] = []
    for v in inv:
        tid = str(v.get("task_id") or "")
        path = bridge_tasks_dir / f"{tid}.json"
        if not path.is_file():
            # tolerate any single match
            matches = sorted(bridge_tasks_dir.glob(f"{tid}*.json"))
            if len(matches) != 1:
                raise IsolationError(f"bridge task file missing: {path}")
            path = matches[0]
        file_sha = _sha_file(path)
        out.append(
            {
                "prepared_candidate_id": v.get("prepared_candidate_id"),
                "reason": v.get("reason"),
                "ruleset_version": v.get("ruleset_version"),
                "source": SOURCE_BRIDGE,
                "status": STATUS_INVALID,
                "task_file_path": str(path.relative_to(REPO_ROOT))
                if path.is_relative_to(REPO_ROOT)
                else str(path),
                "task_file_sha256": file_sha,
                "task_id": tid,
                "task_type": v.get("task_type"),
                "terminal": v.get("terminal"),
                "trigger_family": v.get("trigger_family"),
            }
        )
    return out


def build_hard_train_isolation(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    hard_train_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    inv = [
        v
        for v in verdicts
        if v.get("source") == SOURCE_HARD_TRAIN and v.get("verdict") == "invalid"
    ]
    inv_by_tid = {str(v.get("task_id") or ""): v for v in inv}
    if len(inv_by_tid) != TARGET_HARD_TRAIN_INVALID:
        raise IsolationError(
            f"hard_train_v2 invalid expected {TARGET_HARD_TRAIN_INVALID}, got {len(inv_by_tid)}"
        )

    file_rows = _read_jsonl_with_line_hashes(hard_train_path)
    if len(file_rows) != 300:
        raise IsolationError(f"hard_train_v2 expected 300 lines, got {len(file_rows)}")

    out: list[dict[str, Any]] = []
    for row in file_rows:
        tid = str(row.get("task_id") or "")
        if tid not in inv_by_tid:
            continue
        v = inv_by_tid[tid]
        out.append(
            {
                "prepared_candidate_id": v.get("prepared_candidate_id"),
                "reason": v.get("reason"),
                "ruleset_version": v.get("ruleset_version"),
                "source": SOURCE_HARD_TRAIN,
                "source_file": "phase6/data/hard_train_v2/hard_tasks_v2.jsonl",
                "source_line_no": row["_source_line_no"],
                "source_line_sha256": row["_source_line_sha256"],
                "status": STATUS_INVALID,
                "task_id": tid,
                "task_type": v.get("task_type"),
                "terminal": v.get("terminal"),
                "trigger_family": v.get("trigger_family"),
            }
        )

    out = sorted(out, key=lambda r: (int(r["source_line_no"]), str(r["task_id"])))
    if len(out) != TARGET_HARD_TRAIN_INVALID:
        raise IsolationError(
            f"hard_train isolation rows expected {TARGET_HARD_TRAIN_INVALID}, got {len(out)}"
        )

    fam = Counter(str(r["trigger_family"]) for r in out)
    ghost = int(fam.get("impersonation_ghost", 0))
    frozen = int(fam.get("frozen_unobservable", 0))
    if ghost != TARGET_HARD_TRAIN_GHOST or frozen != TARGET_HARD_TRAIN_FROZEN:
        raise IsolationError(
            f"hard_train family split expected "
            f"ghost={TARGET_HARD_TRAIN_GHOST} frozen={TARGET_HARD_TRAIN_FROZEN}, "
            f"got ghost={ghost} frozen={frozen} full={dict(fam)}"
        )
    meta = {
        "invalid_total": len(out),
        "impersonation_ghost": ghost,
        "frozen_unobservable": frozen,
        "usable_after_isolation": 300 - len(out),
    }
    return out, meta


def _synthesis_dimension(task: Mapping[str, Any]) -> str | None:
    md = task.get("metadata")
    if not isinstance(md, dict):
        return None
    hints = md.get("synthesis_hints")
    if not isinstance(hints, list):
        return None
    for h in hints:
        if not isinstance(h, str):
            continue
        m = SYNTH_DIM_RE.match(h)
        if m:
            return m.group(1)
    return None


def fine_family_for_task(
    task: Mapping[str, Any],
    *,
    audit_family: str,
) -> tuple[str, str]:
    """Map a hard_train task to a fine family.

    Rules (stable, mechanical; owner D-7):
      1. If audit trigger_family is a named rare-action / defect family
         (not ``other``), use it as-is.  Mapping rule: ``audit_trigger_family``.
      2. Else (audit catch-all ``other``): read ``metadata.synthesis_hints``
         entry ``synthesis_dimension:<dim>`` and cross with ``task_type`` →
         family ``synth:<dim>@<task_type>``.
         Mapping rule: ``synthesis_dimension_x_task_type``.
      3. Else first boundary_tags boundary_id:side → ``boundary:<id>:<side>``.
         Mapping rule: ``boundary_tags``.
      4. Else ``unknown``.  Mapping rule: ``unknown``.
    """

    if audit_family and audit_family != "other":
        return audit_family, "audit_trigger_family"
    dim = _synthesis_dimension(task)
    if dim:
        task_type = str(task.get("task_type") or "unknown_task_type")
        return f"synth:{dim}@{task_type}", "synthesis_dimension_x_task_type"
    md = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    tags = md.get("boundary_tags") if isinstance(md, dict) else None
    if isinstance(tags, list) and tags:
        parts: list[str] = []
        for b in tags:
            if isinstance(b, dict):
                bid = b.get("boundary_id")
                side = b.get("side")
                if bid is not None:
                    parts.append(f"{bid}:{side}")
        if parts:
            return "boundary:" + ",".join(sorted(parts)), "boundary_tags"
    return "unknown", "unknown"


def build_hard_train_family_distribution(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    hard_train_path: Path,
) -> dict[str, Any]:
    """Three-caliber family distribution for hard_train_v2.

    Calibers:
      - pre_isolation_300
      - after_ghost_only_248  (drop impersonation_ghost invalid)
      - final_usable_228      (drop all invalid = ghost + frozen_unobservable)
    """

    v_by_tid = {
        str(v.get("task_id") or ""): v for v in verdicts if v.get("source") == SOURCE_HARD_TRAIN
    }
    file_rows = _read_jsonl(hard_train_path)
    if len(file_rows) != 300:
        raise IsolationError(f"hard_train_v2 expected 300 lines, got {len(file_rows)}")

    ghost_ids = {
        tid
        for tid, v in v_by_tid.items()
        if v.get("verdict") == "invalid" and v.get("trigger_family") == "impersonation_ghost"
    }
    all_invalid_ids = {tid for tid, v in v_by_tid.items() if v.get("verdict") == "invalid"}
    if len(ghost_ids) != TARGET_HARD_TRAIN_GHOST:
        raise IsolationError(
            f"ghost invalid expected {TARGET_HARD_TRAIN_GHOST}, got {len(ghost_ids)}"
        )
    if len(all_invalid_ids) != TARGET_HARD_TRAIN_INVALID:
        raise IsolationError(
            f"all invalid expected {TARGET_HARD_TRAIN_INVALID}, got {len(all_invalid_ids)}"
        )

    mapping_rules = {
        "audit_trigger_family": (
            "Use T3b/ruleset-v1 trigger_family when not the catch-all 'other' "
            "(named families unchanged under owner D-7)."
        ),
        "synthesis_dimension_x_task_type": (
            "For audit family 'other' only (owner D-7): read "
            "metadata.synthesis_hints entry synthesis_dimension:<dim> and "
            "cross with task.task_type → family name synth:<dim>@<task_type>."
        ),
        "boundary_tags": (
            "If no synthesis_dimension, join sorted boundary_tags as "
            "boundary:<boundary_id>:<side>[,...]."
        ),
        "unknown": ("No named audit family, synthesis_dimension×task_type, or boundary_tags."),
    }

    def _dist(exclude: set[str], label: str, expected_n: int) -> dict[str, Any]:
        fam_counts: Counter[str] = Counter()
        rule_counts: Counter[str] = Counter()
        unknown_ids: list[str] = []
        per_task: list[dict[str, Any]] = []
        for task in file_rows:
            tid = str(task.get("task_id") or "")
            if tid in exclude:
                continue
            v = v_by_tid.get(tid)
            if v is None:
                raise IsolationError(f"hard_train task missing T3b verdict: {tid}")
            audit_fam = str(v.get("trigger_family") or "other")
            fam, rule = fine_family_for_task(task, audit_family=audit_fam)
            fam_counts[fam] += 1
            rule_counts[rule] += 1
            if fam == "unknown":
                unknown_ids.append(tid)
            per_task.append(
                {
                    "audit_trigger_family": audit_fam,
                    "fine_family": fam,
                    "mapping_rule": rule,
                    "task_id": tid,
                    "terminal": v.get("terminal"),
                }
            )
        n = sum(fam_counts.values())
        if n != expected_n:
            raise IsolationError(f"{label}: expected n={expected_n}, got {n}")
        families = {
            fam: {
                "count": int(c),
                "share": round(c / n, 6) if n else 0.0,
            }
            for fam, c in sorted(fam_counts.items())
        }
        max_fam = max(fam_counts, key=lambda f: fam_counts[f]) if fam_counts else None
        max_count = int(fam_counts[max_fam]) if max_fam else 0
        max_share = (max_count / n) if n else 0.0
        return {
            "caliber": label,
            "denominator": n,
            "families": families,
            "mapping_rule_counts": dict(sorted(rule_counts.items())),
            "max_family": max_fam,
            "max_family_count": max_count,
            "max_family_share": round(max_share, 6),
            "unknown_task_ids": sorted(unknown_ids),
            "per_task": sorted(per_task, key=lambda r: str(r["task_id"])),
        }

    pre = _dist(set(), "pre_isolation_300", 300)
    after_ghost = _dist(ghost_ids, "after_ghost_only_248", 248)
    final = _dist(all_invalid_ids, "final_usable_228", TARGET_HARD_TRAIN_USABLE)

    max_share = float(final["max_family_share"])
    gate_ok = max_share <= FAMILY_MAX_SHARE + 1e-12
    return {
        "schema_version": SCHEMA_VERSION,
        "mapping_rules": mapping_rules,
        "note": (
            "Do not treat audit catch-all other as a single real family. "
            "Owner D-7: other rows are subdivided via synthesis_dimension × "
            "task_type; named audit trigger families stay unchanged."
        ),
        "calibers": {
            "pre_isolation_300": {k: v for k, v in pre.items() if k != "per_task"},
            "after_ghost_only_248": {k: v for k, v in after_ghost.items() if k != "per_task"},
            "final_usable_228": {k: v for k, v in final.items() if k != "per_task"},
        },
        # Full per-task map only for final usable set (size 228).
        "final_usable_228_per_task": final["per_task"],
        "family_gate": {
            "max_share_limit": FAMILY_MAX_SHARE,
            "final_max_family": final["max_family"],
            "final_max_family_share": final["max_family_share"],
            "passed": gate_ok,
            "fail_closed_if_exceeded": True,
        },
    }


def build_promotion_panel(
    verdicts: Sequence[Mapping[str, Any]],
    *,
    skeleton_path: Path,
    c15_roles: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rebuild effective promotion panel skeleton (references only, no task copy).

    Mechanical rule (owner 2026-07-27):
      - 390 pool rows with k8_bucket=0-1 and verdict=valid
      - exclude RETENTION_SATURATION task ids (sr5sup_c_040; not in 0-1 anyway)
      - result = 37 unique = 6 promotion generated-hard valid + 31 non-generated
    """

    skeleton = _read_jsonl(skeleton_path)
    if len(skeleton) != 390:
        raise IsolationError(f"expected 390 skeleton rows, got {len(skeleton)}")
    sk_by_pid = {str(s["prepared_candidate_id"]): s for s in skeleton}
    sk_pids = set(sk_by_pid)

    pool = [v for v in verdicts if str(v.get("prepared_candidate_id") or "") in sk_pids]
    if len(pool) != 390:
        raise IsolationError(f"expected 390 pool verdicts, got {len(pool)}")

    v01 = [v for v in pool if v.get("verdict") == "valid" and v.get("k8_bucket") == "0-1"]
    # Exclude retention-saturation ids if present (defensive; c_040 is 2-6).
    v01 = [v for v in v01 if str(v.get("task_id") or "") not in GENHARD_RETENTION_SATURATION]
    v01 = sorted(
        v01,
        key=lambda r: (
            str(r.get("source") or ""),
            str(r.get("task_id") or ""),
            str(r.get("prepared_candidate_id") or ""),
        ),
    )

    if any(v.get("verdict") != "valid" for v in v01):
        raise IsolationError("promotion panel mixed non-valid rows")

    n = len(v01)
    unique_pids = {str(v.get("prepared_candidate_id")) for v in v01}
    if len(unique_pids) != n:
        raise IsolationError(
            f"promotion panel has duplicate prepared_candidate_id: "
            f"rows={n} unique={len(unique_pids)}"
        )
    if n != TARGET_PROMOTION_PANEL_SIZE:
        raise IsolationError(
            f"FAIL-CLOSED: mechanical promotion panel size is {n}, "
            f"owner target is {TARGET_PROMOTION_PANEL_SIZE}. Do not pad."
        )

    gen = [v for v in v01 if v.get("source") == SOURCE_GENHARD]
    non_gen = [v for v in v01 if v.get("source") != SOURCE_GENHARD]
    if len(gen) != 6 or len(non_gen) != 31:
        raise IsolationError(
            f"panel composition expected 6 gen + 31 non-gen, "
            f"got {len(gen)} gen + {len(non_gen)} non-gen"
        )

    # Promotion-queue caliber for generated-hard: 47 total, 41 invalid, 6 valid.
    genhard_all = [v for v in pool if v.get("source") == SOURCE_GENHARD]
    genhard_promo = [
        v
        for v in genhard_all
        if str(v.get("task_id") or "") not in GENHARD_NEVER_IN_C15_PANEL
        and str(v.get("task_id") or "") not in GENHARD_RETENTION_SATURATION
    ]
    genhard_promo_valid = [v for v in genhard_promo if v.get("verdict") == "valid"]
    genhard_promo_invalid = [v for v in genhard_promo if v.get("verdict") == "invalid"]
    if len(genhard_promo) != 47:
        raise IsolationError(
            f"promotion-queue generated-hard expected 47, got {len(genhard_promo)}"
        )
    if len(genhard_promo_invalid) != 41 or len(genhard_promo_valid) != 6:
        raise IsolationError(
            f"promotion-queue genhard valid/invalid expected 6/41, "
            f"got {len(genhard_promo_valid)}/{len(genhard_promo_invalid)}"
        )

    # 390 pool valid 0-1 (before retention exclude is same 37; all genhard in 0-1
    # valid are already the 6 promo ones — c_040 is 2-6, c_041 incomplete).
    pool_valid_01 = sum(
        1 for v in pool if v.get("verdict") == "valid" and v.get("k8_bucket") == "0-1"
    )

    rows: list[dict[str, Any]] = []
    for v in v01:
        tid = str(v.get("task_id") or "")
        pid = str(v.get("prepared_candidate_id") or "")
        sk = sk_by_pid[pid]
        ref = sk.get("canonical_task_reference")
        rows.append(
            {
                "canonical_task_reference": ref,
                "expected_terminal_action": v.get("terminal") or sk.get("expected_terminal_action"),
                "k8_bucket": v.get("k8_bucket"),
                "k8_score": v.get("k8_score"),
                "panel_role": "EFFECTIVE_PROMOTION_PANEL_V1",
                "prepared_candidate_id": pid,
                "source": v.get("source"),
                "source_skeleton_row_sha256": sk.get("skeleton_row_sha256"),
                "status": "VALID_ENTAILED_EFFECTIVE_PROMOTION",
                "task_id": tid,
                "task_type": v.get("task_type") or sk.get("task_type"),
                "trigger_family": v.get("trigger_family"),
                "verdict": "valid",
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "panel_size": n,
        "owner_target_panel_size": TARGET_PROMOTION_PANEL_SIZE,
        "matches_owner_target": n == TARGET_PROMOTION_PANEL_SIZE,
        "composition": {
            "generated_hard_valid": len(gen),
            "non_generated_hard_valid": len(non_gen),
            "generated_hard_task_ids": sorted(str(v.get("task_id")) for v in gen),
            "formula": "37 = 31 non-generated-hard valid 0-1 + 6 promotion generated-hard valid",
        },
        "calibers": {
            "promotion_queue_generated_hard": {
                "total": 47,
                "invalid": len(genhard_promo_invalid),
                "valid": len(genhard_promo_valid),
                "note": "47 - 41 = 6 effective generated-hard in promotion queue",
            },
            "pool_390_valid_0_1": {
                "total": pool_valid_01,
                "note": (
                    "T3b mechanical valid 0-1 = 37 (document TARGET_CROSS was 38; "
                    "no duplicate pid). Owner accepts 37."
                ),
            },
            "effective_promotion_panel": {
                "total": n,
                "generated_hard_valid": len(gen),
                "non_generated_valid": len(non_gen),
                "excluded_retention_saturation": sorted(GENHARD_RETENTION_SATURATION),
                "note": (
                    "Mechanical: valid ∧ k8_bucket=0-1, exclude retention saturation "
                    "ids. Result 37 = 31 + 6."
                ),
            },
        },
        "historical_s03_36_note": (
            "Plan 030 S0.3 text said 36 using TARGET valid 0-1=38 minus 2; "
            "T3b mechanical valid 0-1 is 37 with no duplicate. Owner directs "
            "panel size 37."
        ),
        "zero_invalid_in_panel": all(r["verdict"] == "valid" for r in rows),
        "c15_panel_roles_for_genhard_valid": {
            str(v.get("task_id")): c15_roles.get(str(v.get("task_id"))) for v in gen
        },
    }
    return rows, report


def run_isolation(
    *,
    t3b_dir: Path = DEFAULT_T3B_DIR,
    skeleton_path: Path = DEFAULT_SKELETON,
    c15_skeleton_path: Path = DEFAULT_C15_SKELETON,
    bridge_tasks_dir: Path = DEFAULT_BRIDGE_TASKS,
    hard_train_path: Path = DEFAULT_HARD_TRAIN_V2,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
    fail_on_family_gate: bool = True,
) -> dict[str, Any]:
    """Build isolation manifests + promotion panel + family report."""

    # Snapshot input hashes before any work.
    input_paths = {
        "t3b_per_task_verdicts": t3b_dir / "per_task_verdicts.jsonl",
        "t3b_cross_table": t3b_dir / "cross_table.json",
        "t3b_generated_hard_three_calibers": t3b_dir / "generated_hard_three_calibers.json",
        "t3b_audit_summary": t3b_dir / "audit_summary.json",
        "skeleton": skeleton_path,
        "c15_skeleton": c15_skeleton_path,
        "hard_train_v2": hard_train_path,
    }
    input_sha_before: dict[str, str | None] = {}
    for key, path in input_paths.items():
        input_sha_before[key] = _sha_file(path) if path.is_file() else None
    bridge_tree_before = _tree_sha(bridge_tasks_dir) if bridge_tasks_dir.is_dir() else None
    input_sha_before["bridge_tasks_tree_sha256"] = bridge_tree_before

    verdicts = load_t3b_verdicts(t3b_dir)
    skeleton_by_tid = load_skeleton_index(skeleton_path)
    c15_roles = load_c15_membership(c15_skeleton_path)

    genhard_rows = build_generated_hard_isolation(
        verdicts,
        skeleton_by_tid=skeleton_by_tid,
        c15_roles=c15_roles,
        repo_root=repo_root,
    )
    bridge_rows = build_bridge_isolation(verdicts, bridge_tasks_dir=bridge_tasks_dir)
    hard_rows, hard_meta = build_hard_train_isolation(verdicts, hard_train_path=hard_train_path)
    panel_rows, panel_report = build_promotion_panel(
        verdicts,
        skeleton_path=skeleton_path,
        c15_roles=c15_roles,
    )
    family_report = build_hard_train_family_distribution(verdicts, hard_train_path=hard_train_path)

    family_gate_passed = bool(family_report["family_gate"]["passed"])
    if fail_on_family_gate and not family_gate_passed:
        # Still write artifacts so owner can inspect; raise after write? Brief says
        # fail-closed stop and report. We write evidence then raise.
        pass

    data_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    out_files = {
        "generated_hard_isolation_manifest.jsonl": data_dir
        / "generated_hard_isolation_manifest.jsonl",
        "bridge_isolation_manifest.jsonl": data_dir / "bridge_isolation_manifest.jsonl",
        "hard_train_v2_isolation_manifest.jsonl": data_dir
        / "hard_train_v2_isolation_manifest.jsonl",
        "effective_promotion_panel_skeleton.jsonl": data_dir
        / "effective_promotion_panel_skeleton.jsonl",
        "effective_promotion_panel_report.json": data_dir / "effective_promotion_panel_report.json",
        "hard_train_v2_family_distribution.json": data_dir
        / "hard_train_v2_family_distribution.json",
        "isolation_summary.json": data_dir / "isolation_summary.json",
    }

    output_sha: dict[str, str] = {}
    output_sha["generated_hard_isolation_manifest.jsonl"] = _write_jsonl(
        out_files["generated_hard_isolation_manifest.jsonl"], genhard_rows
    )
    output_sha["bridge_isolation_manifest.jsonl"] = _write_jsonl(
        out_files["bridge_isolation_manifest.jsonl"], bridge_rows
    )
    output_sha["hard_train_v2_isolation_manifest.jsonl"] = _write_jsonl(
        out_files["hard_train_v2_isolation_manifest.jsonl"], hard_rows
    )
    output_sha["effective_promotion_panel_skeleton.jsonl"] = _write_jsonl(
        out_files["effective_promotion_panel_skeleton.jsonl"], panel_rows
    )
    output_sha["effective_promotion_panel_report.json"] = _write_json(
        out_files["effective_promotion_panel_report.json"], panel_report
    )
    output_sha["hard_train_v2_family_distribution.json"] = _write_json(
        out_files["hard_train_v2_family_distribution.json"], family_report
    )

    # Post-condition: frozen inputs unchanged.
    input_sha_after: dict[str, str | None] = {}
    for key, path in input_paths.items():
        input_sha_after[key] = _sha_file(path) if path.is_file() else None
    bridge_tree_after = _tree_sha(bridge_tasks_dir) if bridge_tasks_dir.is_dir() else None
    input_sha_after["bridge_tasks_tree_sha256"] = bridge_tree_after
    if input_sha_before != input_sha_after:
        raise IsolationError(
            "FAIL-CLOSED: input hashes changed during isolation run "
            f"before={input_sha_before} after={input_sha_after}"
        )

    hard_sha = input_sha_before["hard_train_v2"]
    assert hard_sha is not None

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "script_path": "phase6/plan030_s0_isolation.py",
        "script_sha256": _sha_file(Path(__file__).resolve()),
        "authorization_boundary": {
            "gpu": False,
            "cuda": False,
            "training": False,
            "k8": False,
            "model_or_llm_calls": False,
            "mutates_frozen_inputs": False,
            "additive_only": True,
            "zero_gpu_asserted": True,
            "docs_and_tickets_untouched": True,
        },
        "counts": {
            "generated_hard_isolation": len(genhard_rows),
            "bridge_isolation": len(bridge_rows),
            "hard_train_v2_isolation": len(hard_rows),
            "hard_train_v2_ghost": hard_meta["impersonation_ghost"],
            "hard_train_v2_frozen_unobservable": hard_meta["frozen_unobservable"],
            "hard_train_v2_usable": hard_meta["usable_after_isolation"],
            "effective_promotion_panel": len(panel_rows),
            "promotion_panel_generated_hard_valid": panel_report["composition"][
                "generated_hard_valid"
            ],
            "promotion_panel_non_generated_valid": panel_report["composition"][
                "non_generated_hard_valid"
            ],
        },
        "targets": {
            "generated_hard_invalid": TARGET_GENHARD_INVALID,
            "bridge_invalid": TARGET_BRIDGE_INVALID,
            "hard_train_invalid": TARGET_HARD_TRAIN_INVALID,
            "hard_train_usable": TARGET_HARD_TRAIN_USABLE,
            "promotion_panel": TARGET_PROMOTION_PANEL_SIZE,
            "family_max_share": FAMILY_MAX_SHARE,
        },
        "gates": {
            "promotion_panel_size_ok": len(panel_rows) == TARGET_PROMOTION_PANEL_SIZE,
            "promotion_panel_zero_invalid": panel_report["zero_invalid_in_panel"],
            "generated_hard_pool_only_is_c016": (
                [r["task_id"] for r in genhard_rows if r["caliber"] == "pool_only"]
                == ["sr5sup_c_016"]
            ),
            "hard_train_split_52_20": (
                hard_meta["impersonation_ghost"] == TARGET_HARD_TRAIN_GHOST
                and hard_meta["frozen_unobservable"] == TARGET_HARD_TRAIN_FROZEN
            ),
            "family_max_share_ok": family_gate_passed,
            "input_hashes_unchanged": True,
        },
        "family_gate": family_report["family_gate"],
        "input_sha256": input_sha_before,
        "output_sha256": output_sha,
        "output_paths": {
            k: str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else str(p)
            for k, p in out_files.items()
        },
    }
    output_sha["isolation_summary.json"] = _write_json(out_files["isolation_summary.json"], summary)
    # Refresh summary output sha map on disk (include self).
    summary["output_sha256"] = output_sha
    output_sha["isolation_summary.json"] = _write_json(out_files["isolation_summary.json"], summary)

    # Mirror key artifacts into evidence dir (same bytes via re-read sha check).
    evidence_copies = {
        "isolation_summary.json": out_files["isolation_summary.json"],
        "effective_promotion_panel_report.json": out_files["effective_promotion_panel_report.json"],
        "hard_train_v2_family_distribution.json": out_files[
            "hard_train_v2_family_distribution.json"
        ],
        "generated_hard_isolation_manifest.jsonl": out_files[
            "generated_hard_isolation_manifest.jsonl"
        ],
        "bridge_isolation_manifest.jsonl": out_files["bridge_isolation_manifest.jsonl"],
        "hard_train_v2_isolation_manifest.jsonl": out_files[
            "hard_train_v2_isolation_manifest.jsonl"
        ],
        "effective_promotion_panel_skeleton.jsonl": out_files[
            "effective_promotion_panel_skeleton.jsonl"
        ],
    }
    evidence_sha: dict[str, str] = {}
    for name, src in evidence_copies.items():
        dst = evidence_dir / name
        payload = src.read_bytes()
        dst.write_bytes(payload)
        evidence_sha[name] = hashlib.sha256(payload).hexdigest()

    packet = {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "authorization_boundary": summary["authorization_boundary"],
        "input_sha256": input_sha_before,
        "output_sha256": output_sha,
        "evidence_sha256": evidence_sha,
        "counts": summary["counts"],
        "gates": summary["gates"],
        "family_gate": summary["family_gate"],
        "promotion_panel_calibers": panel_report["calibers"],
        "promotion_panel_composition": panel_report["composition"],
        "hard_train_meta": hard_meta,
        "zero_gpu_asserted": True,
    }
    packet_sha = _write_json(evidence_dir / "t4_isolation_packet.json", packet)

    result = {
        "summary": summary,
        "panel_report": panel_report,
        "family_report": family_report,
        "packet_sha256": packet_sha,
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "family_gate_passed": family_gate_passed,
    }

    if fail_on_family_gate and not family_gate_passed:
        raise IsolationError(
            "FAIL-CLOSED family gate: final usable 228 max family share "
            f"{family_report['family_gate']['final_max_family_share']} "
            f"({family_report['family_gate']['final_max_family']}) "
            f"> {FAMILY_MAX_SHARE}. Artifacts written for owner inspection; "
            "do not self-adjust quotas."
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan 030 S0.3 isolation labeling (T4, CPU, additive-only)"
    )
    parser.add_argument("--t3b-dir", type=Path, default=DEFAULT_T3B_DIR)
    parser.add_argument("--skeleton", type=Path, default=DEFAULT_SKELETON)
    parser.add_argument("--c15-skeleton", type=Path, default=DEFAULT_C15_SKELETON)
    parser.add_argument("--bridge-tasks", type=Path, default=DEFAULT_BRIDGE_TASKS)
    parser.add_argument("--hard-train", type=Path, default=DEFAULT_HARD_TRAIN_V2)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument(
        "--allow-family-gate-fail",
        action="store_true",
        help="Write artifacts even if family max share > 30% without raising",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        result = run_isolation(
            t3b_dir=args.t3b_dir,
            skeleton_path=args.skeleton,
            c15_skeleton_path=args.c15_skeleton,
            bridge_tasks_dir=args.bridge_tasks,
            hard_train_path=args.hard_train,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            fail_on_family_gate=not args.allow_family_gate_fail,
        )
    except IsolationError as exc:
        print(f"ISOLATION_FAIL_CLOSED: {exc}")
        return 2

    counts = result["summary"]["counts"]
    gates = result["summary"]["gates"]
    print(
        json.dumps(
            {
                "status": "OK",
                "counts": counts,
                "gates": gates,
                "data_dir": result["data_dir"],
                "evidence_dir": result["evidence_dir"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
