"""P5-T4 deterministic 500-step stratified schedule builder (CPU-only).

Pure function of:
- frozen train membership (split=train, 1,800 tasks)
- B4 classification_merged bands
- plan030_p5_t4_contract design constants

No CUDA / training / provider / holdout access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import (
    BASE_STEPS,
    CLASSIFICATION_MERGED_PATH,
    CLASSIFICATION_MERGED_SHA256,
    CONCENTRATION_DESIGN,
    GROUPS_PER_STEP,
    MEMBERSHIP_TASKS_PATH,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
    ROLLING_BLOCK_STEPS,
    SEED_ROOT,
    STEP_SLOT_TEMPLATE,
    TRAIN_COUNT,
    K,
    file_sha256,
)

SCHEMA_VERSION = 1
SCHEDULE_ID = "plan030_p5_t4_schedule_v1"

TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "loan_repayment_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
)
TERMINALS: tuple[str, ...] = ("Escalate", "FinishWithRefusal", "Finish")
RARE_TERMINALS: tuple[str, ...] = ("Escalate", "FinishWithRefusal")

CORE_BANDS = frozenset({"learnable_band", "one_of_eight"})
# breadth may use these when needed
BREADTH_BANDS = frozenset(
    {"learnable_band", "one_of_eight", "saturated", "UNKNOWN"}
)

DEFAULT_OUT_DIR = REPO_ROOT / "phase6/data/plan030_p5_t4_schedule_v1"
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t4_packet_evidence"
)


class P5T4ScheduleError(RuntimeError):
    """Fail-closed schedule error."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cell_key(task_type: str, terminal: str) -> str:
    return f"{task_type}×{terminal}"


def load_train_tasks(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or (REPO_ROOT / MEMBERSHIP_TASKS_PATH)
    if file_sha256(path) != MEMBERSHIP_TASKS_SHA256:
        raise P5T4ScheduleError("membership tasks sha mismatch")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "train":
            continue
        if row.get("may_enter_gradient") is not True:
            raise P5T4ScheduleError(
                f"train row may_enter_gradient not true: {row.get('task_id')}"
            )
        rows.append(row)
    if len(rows) != TRAIN_COUNT:
        raise P5T4ScheduleError(f"expected {TRAIN_COUNT} train rows, got {len(rows)}")
    return rows


def load_bands(path: Path | None = None) -> dict[str, str]:
    path = path or (REPO_ROOT / CLASSIFICATION_MERGED_PATH)
    if file_sha256(path) != CLASSIFICATION_MERGED_SHA256:
        raise P5T4ScheduleError("classification sha mismatch")
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row["task_id"]
        band = row.get("band") or "UNKNOWN"
        out[tid] = str(band)
    if len(out) != TRAIN_COUNT:
        raise P5T4ScheduleError(
            f"classification size {len(out)} != train {TRAIN_COUNT}"
        )
    return out


def _index_tasks(
    train: Sequence[Mapping[str, Any]],
    bands: Mapping[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Index by cell with band priority lists."""
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train:
        tid = row["task_id"]
        tt = row["task_type"]
        term = row["expected_terminal_action"]
        fam = row.get("family_id") or ""
        cell = _cell_key(tt, term)
        band = bands.get(tid, "UNKNOWN")
        by_cell[cell].append(
            {
                "task_id": tid,
                "task_type": tt,
                "expected_terminal_action": term,
                "family_id": fam,
                "cell": cell,
                "band": band,
                "difficulty_level": row.get("difficulty_level"),
            }
        )
    # stable order within cell
    for _cell, items in by_cell.items():
        items.sort(key=lambda x: (x["band"], x["task_id"]))
    return by_cell


def _band_rank(band: str) -> int:
    order = {
        "learnable_band": 0,
        "one_of_eight": 1,
        "saturated": 2,
        "UNKNOWN": 3,
        "dead_pool": 4,
    }
    return order.get(band, 9)


def _pick(
    pool: Sequence[dict[str, Any]],
    *,
    rng: random.Random,
    used_tasks: set[str],
    used_families: set[str],
    allowed_bands: frozenset[str] | None,
    cursor: dict[str, int],
    key: str,
    task_appearances: Mapping[str, int],
    family_appearances: Mapping[str, int],
    max_task: int,
    max_family: int,
    enforce_global_caps: bool = True,
) -> dict[str, Any] | None:
    def eligible(t: dict[str, Any], *, check_family: bool, check_caps: bool) -> bool:
        if t["task_id"] in used_tasks:
            return False
        if check_family and t["family_id"] and t["family_id"] in used_families:
            return False
        if allowed_bands is not None and t["band"] not in allowed_bands:
            return False
        if check_caps and enforce_global_caps:
            if task_appearances.get(t["task_id"], 0) >= max_task:
                return False
            fam = t.get("family_id") or ""
            if fam and family_appearances.get(fam, 0) >= max_family:
                return False
        return True

    candidates = [t for t in pool if eligible(t, check_family=True, check_caps=True)]
    if not candidates:
        # allow same-family within step only if no other option under caps
        candidates = [t for t in pool if eligible(t, check_family=False, check_caps=True)]
    if not candidates:
        return None
    candidates = sorted(
        candidates,
        key=lambda t: (
            _band_rank(t["band"]),
            task_appearances.get(t["task_id"], 0),
            t["task_id"],
        ),
    )
    start = cursor.get(key, 0) % len(candidates)
    ordered = candidates[start:] + candidates[:start]
    best_rank = _band_rank(ordered[0]["band"])
    tier = [t for t in ordered if _band_rank(t["band"]) == best_rank]
    # prefer least-used task_id within tier
    tier = sorted(tier, key=lambda t: (task_appearances.get(t["task_id"], 0), t["task_id"]))
    choice = tier[0]
    cursor[key] = cursor.get(key, 0) + 1
    if len(tier) > 1 and rng.random() < 0.25:
        choice = tier[rng.randrange(0, min(3, len(tier)))]
    return choice


def build_step(
    step: int,
    *,
    by_cell: Mapping[str, Sequence[dict[str, Any]]],
    rng: random.Random,
    cursor: dict[str, int],
    finish_type_cursor: int,
    task_appearances: Counter[str],
    family_appearances: Counter[str],
) -> tuple[list[dict[str, Any]], int]:
    """Build 8 group rows for one step."""
    used_tasks: set[str] = set()
    used_families: set[str] = set()
    groups: list[dict[str, Any]] = []
    cell_counts: Counter[str] = Counter()
    term_counts: Counter[str] = Counter()
    max_task = int(CONCENTRATION_DESIGN["full_schedule_max_task_appearances"])
    max_family = int(CONCENTRATION_DESIGN["full_schedule_max_family_appearances"])

    def accept(task: dict[str, Any], role: str, slot: int) -> None:
        groups.append(
            {
                "step": step,
                "slot": slot,
                "role": role,
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "expected_terminal_action": task["expected_terminal_action"],
                "family_id": task["family_id"],
                "cell": task["cell"],
                "band": task["band"],
                "difficulty_level": task.get("difficulty_level"),
            }
        )
        used_tasks.add(task["task_id"])
        if task["family_id"]:
            used_families.add(task["family_id"])
        cell_counts[task["cell"]] += 1
        term_counts[task["expected_terminal_action"]] += 1
        task_appearances[task["task_id"]] += 1
        if task["family_id"]:
            family_appearances[task["family_id"]] += 1

    # --- 4 rare-action core: one task_type each; exactly 2 Esc + 2 FWR ---
    tt_order = list(TASK_TYPES)
    rng.shuffle(tt_order)
    # assign terminals 2+2, rotated by step
    term_assign = (
        ["Escalate", "Escalate", "FinishWithRefusal", "FinishWithRefusal"]
        if step % 2 == 0
        else ["FinishWithRefusal", "FinishWithRefusal", "Escalate", "Escalate"]
    )
    rng.shuffle(term_assign)

    slot = 0
    for tt, preferred_term in zip(tt_order, term_assign, strict=True):
        term_pref = [preferred_term] + [
            t for t in RARE_TERMINALS if t != preferred_term
        ]
        picked = None
        for bands in (
            CORE_BANDS,
            frozenset({"learnable_band", "one_of_eight", "saturated"}),
            frozenset(
                {
                    "learnable_band",
                    "one_of_eight",
                    "saturated",
                    "UNKNOWN",
                    "dead_pool",
                }
            ),
        ):
            for term in term_pref:
                if term_counts[term] >= 3:
                    continue
                # keep rare-core Esc/FWR balance when possible
                rare_esc = sum(
                    1
                    for g in groups
                    if g["role"] == "rare_action_core"
                    and g["expected_terminal_action"] == "Escalate"
                )
                rare_fwr = sum(
                    1
                    for g in groups
                    if g["role"] == "rare_action_core"
                    and g["expected_terminal_action"] == "FinishWithRefusal"
                )
                if term == "Escalate" and rare_esc >= 2 and rare_fwr < 2:
                    continue
                if term == "FinishWithRefusal" and rare_fwr >= 2 and rare_esc < 2:
                    continue
                cell = _cell_key(tt, term)
                if cell_counts[cell] >= 2:
                    continue
                pool = by_cell.get(cell, [])
                picked = _pick(
                    pool,
                    rng=rng,
                    used_tasks=used_tasks,
                    used_families=used_families,
                    allowed_bands=bands,
                    cursor=cursor,
                    key=f"core:{cell}:{bands}",
                    task_appearances=task_appearances,
                    family_appearances=family_appearances,
                    max_task=max_task,
                    max_family=max_family,
                )
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is None:
            raise P5T4ScheduleError(f"step {step}: cannot fill rare core for {tt}")
        accept(picked, "rare_action_core", slot)
        slot += 1

    # --- 2 Finish anchors, different task types, rotate ---
    finish_types = [TASK_TYPES[(finish_type_cursor + i) % 4] for i in range(4)]
    finish_picked = 0
    for tt in finish_types:
        if finish_picked >= 2:
            break
        cell = _cell_key(tt, "Finish")
        if cell_counts[cell] >= 2:
            continue
        if any(g["task_type"] == tt and g["role"] == "finish_anchor" for g in groups):
            continue
        # avoid same task_type if already used in rare and we need diversity — allowed
        pool = by_cell.get(cell, [])
        picked = _pick(
            pool,
            rng=rng,
            used_tasks=used_tasks,
            used_families=used_families,
            allowed_bands=BREADTH_BANDS,
            cursor=cursor,
            key=f"fin:{cell}",
            task_appearances=task_appearances,
            family_appearances=family_appearances,
            max_task=max_task,
            max_family=max_family,
        )
        if picked is None:
            continue
        # prefer unique Finish task_type among anchors already chosen
        if any(
            g["task_type"] == tt and g["expected_terminal_action"] == "Finish"
            for g in groups
        ):
            continue
        accept(picked, "finish_anchor", slot)
        slot += 1
        finish_picked += 1
    if finish_picked < 2:
        raise P5T4ScheduleError(f"step {step}: only {finish_picked} Finish anchors")

    # --- 2 breadth: prefer under-represented rare cells ---
    rare_cells = [
        _cell_key(tt, term) for tt in TASK_TYPES for term in RARE_TERMINALS
    ]
    rare_cells.sort(key=lambda c: (cell_counts[c], c))
    for cell in rare_cells:
        if slot >= GROUPS_PER_STEP:
            break
        if cell_counts[cell] >= 2:
            continue
        term = cell.split("×", 1)[1]
        if term_counts[term] >= 3:
            continue
        pool = by_cell.get(cell, [])
        picked = _pick(
            pool,
            rng=rng,
            used_tasks=used_tasks,
            used_families=used_families,
            allowed_bands=BREADTH_BANDS,
            cursor=cursor,
            key=f"br:{cell}",
            task_appearances=task_appearances,
            family_appearances=family_appearances,
            max_task=max_task,
            max_family=max_family,
        )
        if picked is None:
            continue
        accept(picked, "breadth_bridge", slot)
        slot += 1

    # fill remaining breadth from any Finish if needed
    while slot < GROUPS_PER_STEP:
        filled = False
        for tt in TASK_TYPES:
            for term in TERMINALS:
                cell = _cell_key(tt, term)
                if cell_counts[cell] >= 2:
                    continue
                if term_counts[term] >= 3:
                    continue
                pool = by_cell.get(cell, [])
                picked = _pick(
                    pool,
                    rng=rng,
                    used_tasks=used_tasks,
                    used_families=used_families,
                    allowed_bands=BREADTH_BANDS,
                    cursor=cursor,
                    key=f"fill:{cell}",
                    task_appearances=task_appearances,
                    family_appearances=family_appearances,
                    max_task=max_task,
                    max_family=max_family,
                )
                if picked is None:
                    continue
                accept(picked, "breadth_bridge", slot)
                slot += 1
                filled = True
                break
            if filled:
                break
        if not filled:
            raise P5T4ScheduleError(f"step {step}: cannot fill slot {slot}")

    # validate hard constraints
    if len(groups) != GROUPS_PER_STEP:
        raise P5T4ScheduleError(f"step {step}: expected {GROUPS_PER_STEP} groups")
    terms = {g["expected_terminal_action"] for g in groups}
    tts = {g["task_type"] for g in groups}
    if terms != set(TERMINALS):
        raise P5T4ScheduleError(f"step {step}: missing terminals {set(TERMINALS) - terms}")
    if tts != set(TASK_TYPES):
        raise P5T4ScheduleError(f"step {step}: missing task_types {set(TASK_TYPES) - tts}")
    if len({g["task_id"] for g in groups}) != GROUPS_PER_STEP:
        raise P5T4ScheduleError(f"step {step}: duplicate task_id")
    if any(c > 2 for c in cell_counts.values()):
        raise P5T4ScheduleError(f"step {step}: cell concentration >2")
    if any(c > 3 for c in term_counts.values()):
        raise P5T4ScheduleError(f"step {step}: terminal concentration >3")
    if sum(1 for g in groups if g["role"] == "finish_anchor") != 2:
        raise P5T4ScheduleError(f"step {step}: finish_anchor count != 2")
    if sum(1 for g in groups if g["role"] == "rare_action_core") != 4:
        raise P5T4ScheduleError(f"step {step}: rare_action_core count != 4")

    return groups, (finish_type_cursor + 1) % 4


def _design_int(design: Mapping[str, Any], key: str) -> int:
    value = design[key]
    if isinstance(value, bool):
        raise P5T4ScheduleError(f"concentration design {key} must be int")
    if isinstance(value, int):
        return value
    raise P5T4ScheduleError(f"concentration design {key} must be int, got {type(value)}")


def analyze_concentration(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute rolling-block and full-schedule concentration report."""
    by_step: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_step[int(r["step"])].append(r)

    blocks: list[dict[str, Any]] = []
    violations: list[str] = []
    max_task = Counter(str(r["task_id"]) for r in rows)
    max_fam = Counter(str(r["family_id"]) for r in rows if r.get("family_id"))

    design = CONCENTRATION_DESIGN
    cell_min = _design_int(design, "per_cell_min_groups_per_block")
    cell_max = _design_int(design, "per_cell_max_groups_per_block")
    task_block_max = _design_int(design, "max_task_appearances_per_block")
    fam_block_max = _design_int(design, "max_family_appearances_per_block")
    full_task_cap = _design_int(design, "full_schedule_max_task_appearances")
    full_fam_cap = _design_int(design, "full_schedule_max_family_appearances")

    for b0 in range(1, BASE_STEPS + 1, ROLLING_BLOCK_STEPS):
        b1 = min(BASE_STEPS, b0 + ROLLING_BLOCK_STEPS - 1)
        block_rows = [r for s in range(b0, b1 + 1) for r in by_step[s]]
        cell_c = Counter(str(r["cell"]) for r in block_rows)
        term_c = Counter(str(r["expected_terminal_action"]) for r in block_rows)
        tt_c = Counter(str(r["task_type"]) for r in block_rows)
        task_c = Counter(str(r["task_id"]) for r in block_rows)
        fam_c = Counter(str(r["family_id"]) for r in block_rows if r.get("family_id"))
        max_task_in_block = max(task_c.values()) if task_c else 0
        max_family_in_block = max(fam_c.values()) if fam_c else 0
        block: dict[str, Any] = {
            "steps": [b0, b1],
            "n_groups": len(block_rows),
            "per_cell": dict(sorted(cell_c.items())),
            "per_terminal": dict(sorted(term_c.items())),
            "per_task_type": dict(sorted(tt_c.items())),
            "max_task_in_block": max_task_in_block,
            "max_family_in_block": max_family_in_block,
        }
        for cell, n in cell_c.items():
            if n < cell_min:
                violations.append(f"block {b0}-{b1} cell {cell} under min ({n})")
            if n > cell_max:
                violations.append(f"block {b0}-{b1} cell {cell} over max ({n})")
        if max_task_in_block > task_block_max:
            violations.append(f"block {b0}-{b1} task appearances {max_task_in_block}")
        if max_family_in_block > fam_block_max:
            violations.append(
                f"block {b0}-{b1} family appearances {max_family_in_block}"
            )
        blocks.append(block)

    full_max_task = max(max_task.values()) if max_task else 0
    full_max_fam = max(max_fam.values()) if max_fam else 0
    full: dict[str, Any] = {
        "total_groups": len(rows),
        "max_task_appearances": full_max_task,
        "max_family_appearances": full_max_fam,
        "unique_tasks": len(max_task),
        "unique_families": len(max_fam),
        "band_counts": dict(Counter(str(r["band"]) for r in rows)),
        "role_counts": dict(Counter(str(r["role"]) for r in rows)),
        "terminal_counts": dict(
            Counter(str(r["expected_terminal_action"]) for r in rows)
        ),
        "cell_counts": dict(sorted(Counter(str(r["cell"]) for r in rows).items())),
    }
    if full_max_task > full_task_cap:
        violations.append(f"full max_task {full_max_task} > {full_task_cap}")
    if full_max_fam > full_fam_cap:
        violations.append(f"full max_family {full_max_fam} > {full_fam_cap}")

    return {
        "schema_version": SCHEMA_VERSION,
        "rolling_blocks": blocks,
        "full_schedule": full,
        "violations": violations,
        "status": "PASS" if not violations else "WARN_CONCENTRATION",
    }


def build_schedule(
    *,
    steps: int = BASE_STEPS,
    seed_root: int = SEED_ROOT,
) -> dict[str, Any]:
    train = load_train_tasks()
    bands = load_bands()
    by_cell = _index_tasks(train, bands)
    # ensure all 12 cells present
    for tt in TASK_TYPES:
        for term in TERMINALS:
            cell = _cell_key(tt, term)
            if not by_cell.get(cell):
                raise P5T4ScheduleError(f"empty cell pool: {cell}")

    cursor: dict[str, int] = {}
    finish_type_cursor = 0
    task_appearances: Counter[str] = Counter()
    family_appearances: Counter[str] = Counter()
    all_rows: list[dict[str, Any]] = []
    for step in range(1, steps + 1):
        step_rng = random.Random(seed_root * 1_000_003 + step)
        groups, finish_type_cursor = build_step(
            step,
            by_cell=by_cell,
            rng=step_rng,
            cursor=cursor,
            finish_type_cursor=finish_type_cursor,
            task_appearances=task_appearances,
            family_appearances=family_appearances,
        )
        all_rows.extend(groups)

    expected = steps * GROUPS_PER_STEP
    if len(all_rows) != expected:
        raise P5T4ScheduleError(f"row count {len(all_rows)} != {expected}")

    conc = analyze_concentration(all_rows)
    # hard fail only on full-schedule task/family caps and empty steps
    hard_violations = [
        v
        for v in conc["violations"]
        if v.startswith("full max_")
    ]
    if hard_violations:
        raise P5T4ScheduleError("hard concentration violations: " + "; ".join(hard_violations))

    meta = {
        "schema_version": SCHEMA_VERSION,
        "schedule_id": SCHEDULE_ID,
        "seed_root": seed_root,
        "steps": steps,
        "groups_per_step": GROUPS_PER_STEP,
        "k": K,
        "total_groups": len(all_rows),
        "base_rollouts_if_k8": len(all_rows) * K,
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "classification_merged_sha256": CLASSIFICATION_MERGED_SHA256,
        "step_slot_template": STEP_SLOT_TEMPLATE,
        "concentration": conc,
    }
    body = {"meta": meta, "groups": all_rows}
    schedule_sha = _sha(_canonical(body))
    meta["schedule_sha256"] = schedule_sha
    return {"meta": meta, "groups": all_rows}


def write_schedule(
    schedule: Mapping[str, Any],
    *,
    out_dir: Path | None = None,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir = out_dir or DEFAULT_OUT_DIR
    evidence_dir = evidence_dir or DEFAULT_EVIDENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    meta = schedule["meta"]
    groups = schedule["groups"]
    jsonl_path = out_dir / "schedule_groups.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in groups:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    groups_sha = file_sha256(jsonl_path)
    meta_out = dict(meta)
    meta_out["groups_jsonl_sha256"] = groups_sha
    meta_path = out_dir / "schedule_meta.json"
    # recompute schedule sha including groups_jsonl pin
    freeze_body = {
        "meta": {k: v for k, v in meta_out.items() if k != "schedule_sha256"},
        "groups_jsonl_sha256": groups_sha,
        "n_groups": len(groups),
    }
    schedule_sha = _sha(_canonical(freeze_body))
    meta_out["schedule_sha256"] = schedule_sha
    meta_path.write_text(
        json.dumps(meta_out, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (evidence_dir / "schedule_summary.json").write_text(
        json.dumps(
            {
                "status": "FROZEN",
                "schedule_sha256": schedule_sha,
                "groups_jsonl_sha256": groups_sha,
                "steps": meta_out["steps"],
                "total_groups": meta_out["total_groups"],
                "concentration_status": meta_out["concentration"]["status"],
                "violations": meta_out["concentration"]["violations"],
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return meta_out


def verify_schedule(*, out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or DEFAULT_OUT_DIR
    meta_path = out_dir / "schedule_meta.json"
    jsonl_path = out_dir / "schedule_groups.jsonl"
    if not meta_path.is_file() or not jsonl_path.is_file():
        raise P5T4ScheduleError("schedule artifacts missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    groups_sha = file_sha256(jsonl_path)
    if groups_sha != meta.get("groups_jsonl_sha256"):
        raise P5T4ScheduleError("groups jsonl sha mismatch")
    freeze_body = {
        "meta": {k: v for k, v in meta.items() if k != "schedule_sha256"},
        "groups_jsonl_sha256": groups_sha,
        "n_groups": sum(1 for _ in jsonl_path.open(encoding="utf-8")),
    }
    # recount n_groups from file
    n = 0
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    freeze_body["n_groups"] = n
    recomputed = _sha(_canonical(freeze_body))
    # meta includes schedule_sha256 computed with freeze_body that excluded schedule_sha
    # Rebuild exactly as write_schedule
    freeze_body2 = {
        "meta": {k: v for k, v in meta.items() if k != "schedule_sha256"},
        "groups_jsonl_sha256": groups_sha,
        "n_groups": n,
    }
    recomputed = _sha(_canonical(freeze_body2))
    if recomputed != meta.get("schedule_sha256"):
        raise P5T4ScheduleError(
            f"schedule sha mismatch claimed={meta.get('schedule_sha256')} got={recomputed}"
        )
    if n != int(meta["steps"]) * GROUPS_PER_STEP:
        raise P5T4ScheduleError("group count mismatch vs steps")
    return {"status": "PASS_VERIFY", "schedule_sha256": recomputed, "n_groups": n}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5-T4 schedule build/verify")
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--steps", type=int, default=BASE_STEPS)
    parser.add_argument("--seed-root", type=int, default=SEED_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "build":
        sched = build_schedule(steps=args.steps, seed_root=args.seed_root)
        meta = write_schedule(
            sched, out_dir=args.out_dir, evidence_dir=args.evidence_dir
        )
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "schedule_sha256": meta["schedule_sha256"],
                    "total_groups": meta["total_groups"],
                    "concentration_status": meta["concentration"]["status"],
                    "violation_count": len(meta["concentration"]["violations"]),
                }
            )
        )
        return 0
    print(json.dumps(verify_schedule(out_dir=args.out_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
