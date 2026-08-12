"""P5-T4 long-horizon GRPO train driver: schedule consumer + step-commit/resume (CPU-only).

Additive P5-T4 adapter that consumes the frozen 500x8 schedule
(``plan030_p5_t4_schedule_v1``) and provides the transactional per-step
commit/resume semantics required by the P5-T4 planning expert consult
(§ 3.8) and the non-R2 hard-stop registry (resume/identity rows):

- exact schedule consumption: ``schedule_groups.jsonl`` + meta sha verify,
  groups for step N only, refuse on missing step or sha drift;
- gradient isolation: the only admissible gradient rows are train members
  with ``may_enter_gradient == true``; dev/holdout membership is never
  admitted into the gradient path (metadata classification only, never
  holdout episode content);
- step commit protocol: ``begin_step`` intent marker (fsynced), append-only
  ``exposure_ledger.jsonl``, atomic ``step_commit.json`` rename, and
  ``last_fully_audited_step`` as the largest contiguous audited prefix;
  an optimizer-success-without-commit state is **ambiguous** and refuses
  auto-resume;
- resume preflight: packet/contract/schedule/identity pins, contiguous
  commit prefix, run-root binding (Rule 3), weights-only refusal;
- absolute-step cosine LR ``1e-5 -> 3e-6`` over 500 imported from the
  frozen contract constants.

Red lines honored: ``execution_authorized`` stays false, no CUDA env is ever
set, no training is launched, the adjudicator is never silently disabled
(the consumer asserts ``ADJUDICATOR_ON``), and no holdout episode content is
loaded. This module imports only the frozen contract/schedule/packet
artifacts; it does not edit ``phase6/art/train_grpo.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import (
    ADJUDICATOR_ON,
    AGENT_IDENTITY,
    AGENT_PATH,
    BASE_STEPS,
    GROUPS_PER_STEP,
    KL_PENALTY_COEF,
    LR_END,
    LR_SCHEDULE,
    LR_START,
    MEMBERSHIP_MANIFEST_SELF_SHA256,
    MEMBERSHIP_TASKS_PATH,
    MEMBERSHIP_TASKS_SHA256,
    REPO_ROOT,
    RUN_ROOT_PREFIX,
    SEED_ROOT,
    TASK_ID,
    K,
    P5T4ContractError,
    file_sha256,
    verify_contract,
)
from phase6.plan030_p5_t4_packet import (
    DEFAULT_PACKET_DIR,
    P5T4PacketError,
    verify_packet,
)
from phase6.plan030_p5_t4_schedule import DEFAULT_OUT_DIR as SCHEDULE_OUT_DIR
from phase6.plan030_p5_t4_schedule import P5T4ScheduleError, verify_schedule

SCHEMA_VERSION = 1
DRIVER_PROGRAM_ID = "plan030_p5_t4_train_driver_v1"

DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t4_train_driver_evidence"
)

# Run-root ledger layout (transactional step state).
LEDGER_DIRNAME = "ledger"
STEP_COMMIT_FILENAME = "step_commit.json"
EXPOSURE_LEDGER_FILENAME = "exposure_ledger.jsonl"
RUN_ROOT_BINDING_FILENAME = "run_root_binding.json"

GRADIENT_GATE_LABEL = "split == \"train\" AND may_enter_gradient == true"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_BEGIN_RE = re.compile(r"^step_(\d+)_begin\.json$")


class P5T4TrainDriverError(RuntimeError):
    """Fail-closed train-driver error."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_self_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body.pop("self_sha256", None)
    return _sha(_canonical(body))


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync (unavailable on some filesystems)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        return
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text to ``path`` via temp file + fsync + atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _count_lines(path: Path) -> int:
    n = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise P5T4TrainDriverError(f"non-object jsonl line in {path}")
        out.append(row)
    return out


def _require_step(step: Any) -> int:
    if isinstance(step, bool) or not isinstance(step, int):
        raise P5T4TrainDriverError(f"step must be an int, got {type(step).__name__}")
    if not (1 <= step <= BASE_STEPS):
        raise P5T4TrainDriverError(f"step {step} outside schedule range 1..{BASE_STEPS}")
    return int(step)


# ---------------------------------------------------------------------------
# 1. Schedule consumer (frozen schedule_groups.jsonl + meta sha verify)
# ---------------------------------------------------------------------------


def schedule_meta(*, schedule_dir: Path | None = None) -> dict[str, Any]:
    """Return the frozen schedule meta (schedule_sha256, groups sha, steps)."""
    out_dir = Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    meta_path = out_dir / "schedule_meta.json"
    if not meta_path.is_file():
        raise P5T4TrainDriverError(f"schedule meta missing: {meta_path}")
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta_obj, dict):
        raise P5T4TrainDriverError(f"schedule meta not an object: {meta_path}")
    return meta_obj


def _verify_schedule_closed(out_dir: Path) -> dict[str, Any]:
    try:
        return verify_schedule(out_dir=out_dir)
    except P5T4ScheduleError as exc:
        raise P5T4TrainDriverError(f"schedule verification failed closed: {exc}") from exc


def _verify_contract_closed(data_dir: Path | None) -> dict[str, Any]:
    try:
        return verify_contract(data_dir=data_dir)
    except P5T4ContractError as exc:
        raise P5T4TrainDriverError(f"contract verification failed closed: {exc}") from exc


def _verify_packet_closed(packet_dir: Path | None) -> dict[str, Any]:
    try:
        return verify_packet(packet_dir=packet_dir)
    except P5T4PacketError as exc:
        raise P5T4TrainDriverError(f"packet verification failed closed: {exc}") from exc


def load_schedule_index(*, schedule_dir: Path | None = None) -> dict[int, list[dict[str, Any]]]:
    """Verify schedule sha pins then index all rows by step.

    Refuses (raises) on any meta/groups sha drift — a schedule consumer may
    never serve rows from a drifted schedule.
    """
    out_dir = Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    _verify_schedule_closed(out_dir)
    rows = _read_jsonl_objects(out_dir / "schedule_groups.jsonl")
    index: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        index[int(row["step"])].append(row)
    return dict(index)


def groups_for_step(step: int, *, schedule_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return the 8 frozen groups for one absolute step (1..500), fail-closed."""
    n = _require_step(step)
    index = load_schedule_index(schedule_dir=schedule_dir)
    rows = index.get(n)
    if rows is None or len(rows) != GROUPS_PER_STEP:
        raise P5T4TrainDriverError(
            f"step {n} missing from schedule or wrong size "
            f"(expected {GROUPS_PER_STEP} groups, got {0 if rows is None else len(rows)})"
        )
    return rows


def iter_schedule_groups(
    step: int, *, schedule_dir: Path | None = None
) -> Iterator[dict[str, Any]]:
    """Yield the frozen groups for step N (consumer loop entry)."""
    yield from groups_for_step(step, schedule_dir=schedule_dir)


# ---------------------------------------------------------------------------
# 2. Gradient isolation — train-only admission, dev/holdout never admitted
# ---------------------------------------------------------------------------


def load_membership_splits(
    *, tasks_path: Path | None = None, expected_sha: str | None = None
) -> dict[str, dict[str, Any]]:
    """Load sha-pinned membership **metadata** (task ids + split + flag).

    Only task-id/split metadata is read from the pinned tasks.jsonl — never
    holdout episode content. T4's runtime package is train-only; this set is
    used to *prove* that dev/holdout ids cannot enter the gradient path.
    """
    path = Path(tasks_path) if tasks_path is not None else REPO_ROOT / MEMBERSHIP_TASKS_PATH
    want = expected_sha if expected_sha is not None else MEMBERSHIP_TASKS_SHA256
    got = file_sha256(path)
    if got != want:
        raise P5T4TrainDriverError(f"membership sha drift: got {got} want {want}")
    splits: dict[str, set[str]] = {"train": set(), "dev": set(), "holdout": set()}
    for row in _read_jsonl_objects(path):
        split = row.get("split")
        if split not in splits:
            raise P5T4TrainDriverError(f"unexpected membership split: {split!r}")
        tid = str(row["task_id"])
        splits[split].add(tid)
        if split == "train" and row.get("may_enter_gradient") is not True:
            raise P5T4TrainDriverError(
                f"train membership row may_enter_gradient not true: {tid}"
            )
    return {
        name: {"ids": ids, "count": len(ids)} for name, ids in splits.items()
    }


def admit_gradient_task_ids(
    task_ids: Sequence[str],
    *,
    tasks_path: Path | None = None,
    expected_sha: str | None = None,
) -> dict[str, Any]:
    """Admit task ids into the gradient path only if train members.

    Any dev, holdout, or unknown id is a hard refusal. Dev rows carry
    ``may_enter_gradient=true`` in the source file, so the driver overrides
    by split (contract mechanism row): dev is evaluation-only in T4.
    """
    splits = load_membership_splits(tasks_path=tasks_path, expected_sha=expected_sha)
    train = splits["train"]["ids"]
    dev = splits["dev"]["ids"]
    holdout = splits["holdout"]["ids"]
    seen: list[str] = []
    for tid in task_ids:
        if not isinstance(tid, str) or not tid:
            raise P5T4TrainDriverError(f"invalid task id: {tid!r}")
        seen.append(tid)
    non_train = sorted(set(seen) - train)
    if non_train:
        dev_hit = sorted(t for t in non_train if t in dev)
        holdout_hit = sorted(t for t in non_train if t in holdout)
        unknown = sorted(t for t in non_train if t not in dev and t not in holdout)
        raise P5T4TrainDriverError(
            "gradient admission refused (split gate): "
            f"dev={dev_hit} holdout={holdout_hit} unknown={unknown}; "
            f"required {GRADIENT_GATE_LABEL}"
        )
    return {
        "status": "ADMITTED_TRAIN_GRADIENT",
        "admitted_count": len(seen),
        "unique_admitted": len(set(seen)),
        "gradient_gate": GRADIENT_GATE_LABEL,
    }


def schedule_gradient_isolation_proof(
    *,
    schedule_dir: Path | None = None,
    tasks_path: Path | None = None,
    expected_sha: str | None = None,
) -> dict[str, Any]:
    """Prove the whole frozen schedule references zero dev/holdout ids."""
    index = load_schedule_index(schedule_dir=schedule_dir)
    ids = [str(r["task_id"]) for rows in index.values() for r in rows]
    admit_gradient_task_ids(ids, tasks_path=tasks_path, expected_sha=expected_sha)
    return {
        "status": "PASS_GRADIENT_ISOLATION",
        "total_groups": len(ids),
        "unique_task_ids": len(set(ids)),
        "dev_or_holdout_ids_in_schedule": 0,
        "gradient_gate": GRADIENT_GATE_LABEL,
    }


# ---------------------------------------------------------------------------
# 3. Absolute-step cosine LR (contract constants; never reset on resume)
# ---------------------------------------------------------------------------


def lr_for_step(step: int) -> float:
    """Cosine LR ``1e-5 -> 3e-6`` indexed by absolute logical step 1..500.

    ``lr(1) == LR_START`` and ``lr(BASE_STEPS) == LR_END``; monotone
    decreasing between them. A resume never re-derives from a wave boundary.
    """
    n = _require_step(step)
    progress = (n - 1) / (BASE_STEPS - 1)
    return LR_END + (LR_START - LR_END) * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 4. Step commit protocol — begin / commit / last_fully_audited_step
# ---------------------------------------------------------------------------


def _ledger_dir(run_root: Path) -> Path:
    return run_root / LEDGER_DIRNAME


def begin_step(
    run_root: Path,
    *,
    step: int,
    attempt_ids: Sequence[str],
    schedule_dir: Path | None = None,
) -> dict[str, Any]:
    """Write the fsynced step-begin intent marker for one schedule step.

    The begin record binds the frozen schedule rows for ``step`` (task ids,
    slots, roles, digest), the attempt ids, and the absolute-step LR. An
    exit after begin but before commit is an **ambiguous** state that must
    never auto-resume.
    """
    n = _require_step(step)
    rows = groups_for_step(n, schedule_dir=schedule_dir)
    meta = schedule_meta(schedule_dir=schedule_dir)
    ids = list(attempt_ids)
    if len(ids) != GROUPS_PER_STEP or any(not isinstance(a, str) or not a for a in ids):
        raise P5T4TrainDriverError(
            f"begin_step: attempt_ids must be {GROUPS_PER_STEP} non-empty strings"
        )
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "program_id": DRIVER_PROGRAM_ID,
        "event": "step_begin",
        "step": n,
        "schedule_sha256": str(meta["schedule_sha256"]),
        "groups_digest_sha256": _sha(_canonical(rows)),
        "task_ids": [str(r["task_id"]) for r in rows],
        "slots": [int(r["slot"]) for r in rows],
        "roles": [str(r["role"]) for r in rows],
        "attempt_ids": ids,
        "lr": lr_for_step(n),
        "started_at": datetime.now(UTC).isoformat(),
    }
    record["self_sha256"] = _record_self_sha256(record)
    path = _ledger_dir(run_root) / f"step_{n}_begin.json"
    if path.is_file():
        raise P5T4TrainDriverError(f"step {n} already begun: {path}")
    _atomic_write_text(
        path, json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    )
    return record


def commit_step(
    run_root: Path,
    *,
    step: int,
    begin_record: Mapping[str, Any],
    kept_group_slots: Sequence[int],
    within_group_variances: Sequence[float],
    optimizer_summary: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    step_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Commit one step: append-only exposure ledger, then atomic rename.

    The commit is written only after all ledger fields are present and the
    on-disk begin marker matches the caller record. The checkpoint must bind
    a 64-hex tree/content hash. The commit enforces contiguity: the previous
    fully audited step must be ``step - 1``, so the committed prefix can
    never contain a gap.
    """
    n = _require_step(step)
    if int(begin_record.get("step", -1)) != n or begin_record.get("event") != "step_begin":
        raise P5T4TrainDriverError("commit_step: begin_record does not match step")
    begin_path = _ledger_dir(run_root) / f"step_{n}_begin.json"
    if not begin_path.is_file():
        raise P5T4TrainDriverError(f"commit_step: no begin marker for step {n}")
    on_disk = json.loads(begin_path.read_text(encoding="utf-8"))
    if _record_self_sha256(on_disk) != on_disk.get("self_sha256"):
        raise P5T4TrainDriverError(f"step {n} begin marker tampered (self-sha mismatch)")
    if on_disk != dict(begin_record):
        raise P5T4TrainDriverError(f"step {n} begin record mismatch vs on-disk marker")

    if str(optimizer_summary.get("status")) != "success":
        raise P5T4TrainDriverError(
            f"commit_step {n}: optimizer_summary.status != success; "
            "optimizer-success-without-commit is ambiguous and must not commit"
        )
    ckpt_label = str(checkpoint.get("label") or "")
    ckpt_sha = str(checkpoint.get("tree_sha256") or "")
    if not ckpt_label or _SHA256_RE.fullmatch(ckpt_sha) is None:
        raise P5T4TrainDriverError(
            f"commit_step {n}: checkpoint hash binding required "
            "(label + 64-hex tree_sha256)"
        )
    slots = [int(s) for s in kept_group_slots]
    if any(s < 0 or s >= GROUPS_PER_STEP for s in slots) or len(set(slots)) != len(slots):
        raise P5T4TrainDriverError(f"commit_step {n}: invalid kept_group_slots {slots}")
    variances = [float(v) for v in within_group_variances]
    if len(variances) != GROUPS_PER_STEP:
        raise P5T4TrainDriverError(
            f"commit_step {n}: need {GROUPS_PER_STEP} within-group variances"
        )
    if any(math.isnan(v) or math.isinf(v) for v in variances):
        raise P5T4TrainDriverError(f"commit_step {n}: non-finite variance refused")

    prev_last = last_fully_audited_step(run_root)
    if prev_last != n - 1:
        raise P5T4TrainDriverError(
            f"commit_step {n}: non-contiguous commit (last fully audited {prev_last})"
        )

    ledger = _ledger_dir(run_root) / EXPOSURE_LEDGER_FILENAME
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "program_id": DRIVER_PROGRAM_ID,
        "event": "step_commit",
        "step": n,
        "previous_fully_audited_step": prev_last,
        "schedule_sha256": str(begin_record["schedule_sha256"]),
        "groups_digest_sha256": str(begin_record["groups_digest_sha256"]),
        "task_ids": list(begin_record["task_ids"]),
        "attempt_ids": list(begin_record["attempt_ids"]),
        "lr": float(begin_record["lr"]),
        "kept_group_slots": slots,
        "within_group_variances": variances,
        "optimizer": dict(optimizer_summary),
        "checkpoint": dict(checkpoint),
        "metrics": dict(step_metrics),
        "committed_at": datetime.now(UTC).isoformat(),
    }
    line["self_sha256"] = _record_self_sha256(line)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    # Ledger fields present and durable: now atomic rename of step_commit.json.
    commit = dict(line)
    commit["exposure_ledger_sha256"] = file_sha256(ledger)
    commit["exposure_ledger_lines"] = _count_lines(ledger)
    commit["self_sha256"] = _record_self_sha256(commit)
    _atomic_write_text(
        _ledger_dir(run_root) / STEP_COMMIT_FILENAME,
        json.dumps(commit, sort_keys=True, ensure_ascii=False) + "\n",
    )
    return commit


def last_fully_audited_step(run_root: Path) -> int:
    """Largest contiguous step with a valid commit record; 0 when fresh.

    Fails closed (raises) when the commit record or exposure ledger is
    tampered, non-contiguous, or internally inconsistent — a broken chain
    must never silently look like a valid prefix.
    """
    ledger = _ledger_dir(run_root)
    commit_path = ledger / STEP_COMMIT_FILENAME
    ledger_path = ledger / EXPOSURE_LEDGER_FILENAME
    if not commit_path.is_file():
        if ledger_path.is_file() and _count_lines(ledger_path) > 0:
            raise P5T4TrainDriverError(
                "broken commit chain: exposure ledger exists without step_commit.json"
            )
        return 0
    record = json.loads(commit_path.read_text(encoding="utf-8"))
    if _record_self_sha256(record) != record.get("self_sha256"):
        raise P5T4TrainDriverError("step_commit.json self-sha mismatch (tampered)")
    if not ledger_path.is_file():
        raise P5T4TrainDriverError(
            "broken commit chain: step_commit.json without exposure ledger"
        )
    lines = _read_jsonl_objects(ledger_path)
    if not lines:
        raise P5T4TrainDriverError(
            "broken commit chain: empty exposure ledger with commit record"
        )
    steps = [int(r["step"]) for r in lines]
    if steps != list(range(1, len(steps) + 1)):
        raise P5T4TrainDriverError(
            f"broken commit chain: non-contiguous ledger steps {steps}"
        )
    n = len(steps)
    if int(record.get("step", -1)) != n:
        raise P5T4TrainDriverError(
            f"broken commit chain: step_commit step {record.get('step')} != ledger size {n}"
        )
    tail = lines[-1]
    if _record_self_sha256(tail) != tail.get("self_sha256"):
        raise P5T4TrainDriverError("exposure ledger tail self-sha mismatch (tampered)")
    if int(tail["step"]) != n:
        raise P5T4TrainDriverError("broken commit chain: ledger tail step mismatch")
    return n


def ambiguous_uncommitted_steps(run_root: Path) -> list[int]:
    """Steps begun but never committed after the last audited prefix.

    A step with a begin marker and no commit at or after ``last +
    1`` is optimizer-success-ambiguous: it must stop for reconciliation and
    must never auto-resume.
    """
    last = last_fully_audited_step(run_root)
    ledger = _ledger_dir(run_root)
    if not ledger.is_dir():
        return []
    out: list[int] = []
    for path in ledger.iterdir():
        match = _BEGIN_RE.match(path.name)
        if match is None:
            continue
        n = int(match.group(1))
        if n > last:
            out.append(n)
    return sorted(out)


# ---------------------------------------------------------------------------
# 5. Resume preflight — pins, contiguous prefix, weights-only refusal
# ---------------------------------------------------------------------------


def _read_request_packet(packet_dir: Path | None) -> dict[str, Any]:
    directory = Path(packet_dir) if packet_dir is not None else DEFAULT_PACKET_DIR
    path = directory / "request_packet.json"
    if not path.is_file():
        raise P5T4TrainDriverError(f"request packet missing: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise P5T4TrainDriverError("request packet is not a JSON object")
    return obj


def _cross_check_packet_pins(
    packet_v: Mapping[str, Any],
    contract_v: Mapping[str, Any],
    sched_v: Mapping[str, Any],
    req: Mapping[str, Any],
) -> None:
    if str(packet_v["contract_self_sha256"]) != str(contract_v["self_sha256"]):
        raise P5T4TrainDriverError("packet contract pin mismatch vs verify_contract")
    if str(packet_v["schedule_sha256"]) != str(sched_v["schedule_sha256"]):
        raise P5T4TrainDriverError("packet schedule pin mismatch vs verify_schedule")
    identities = req.get("identities", {})
    if not isinstance(identities, Mapping):
        raise P5T4TrainDriverError("packet identities missing")
    if str(req.get("membership_tasks_sha256")) != MEMBERSHIP_TASKS_SHA256:
        raise P5T4TrainDriverError("packet membership tasks pin mismatch")
    if str(identities.get("agent_identity")) != AGENT_IDENTITY:
        raise P5T4TrainDriverError("packet agent identity pin mismatch")
    if str(identities.get("run_root_prefix")) != RUN_ROOT_PREFIX:
        raise P5T4TrainDriverError("packet run-root prefix pin mismatch")
    shape = req.get("train_shape", {})
    if not isinstance(shape, Mapping):
        raise P5T4TrainDriverError("packet train_shape missing")
    if float(shape.get("lr_start", -1.0)) != LR_START or float(shape.get("lr_end", -1.0)) != LR_END:
        raise P5T4TrainDriverError("packet LR pins mismatch vs contract")
    if str(shape.get("lr_schedule")) != LR_SCHEDULE:
        raise P5T4TrainDriverError("packet lr_schedule pin mismatch")
    if not ADJUDICATOR_ON:
        raise P5T4TrainDriverError("adjudicator must remain on (no silent adjudicator off)")
    if req.get("authorization_boundaries", {}).get("execution_authorized") is not False:
        raise P5T4TrainDriverError("execution_authorized must remain false")


def _directory_tree_sha256(root: Path) -> str:
    """Deterministic tree hash: canonical map of relpath -> file sha256."""
    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            entries[str(path.relative_to(root))] = file_sha256(path)
    return _sha(_canonical(entries))


def _load_run_root_binding(run_root: Path) -> dict[str, Any] | None:
    path = run_root / RUN_ROOT_BINDING_FILENAME
    if not path.is_file():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise P5T4TrainDriverError("run_root_binding.json is not a JSON object")
    return obj


def resume_preflight(
    *,
    run_root: Path,
    packet_dir: Path | None = None,
    schedule_dir: Path | None = None,
    contract_dir: Path | None = None,
    verify_checkpoint_tree: bool = False,
) -> dict[str, Any]:
    """Fail-closed resume preflight over an existing run root.

    Verifies packet/contract/schedule/identity pins, the contiguous commit
    prefix, the Rule-3 run-root binding, refuses weights-only resumes, and
    refuses any ambiguous (begun-but-uncommitted) optimizer state. CPU-only;
    never launches anything.
    """
    packet_v = _verify_packet_closed(packet_dir)
    contract_v = _verify_contract_closed(contract_dir)
    sched_v = _verify_schedule_closed(
        Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    )
    req = _read_request_packet(packet_dir)
    _cross_check_packet_pins(packet_v, contract_v, sched_v, req)

    root = Path(run_root)
    if not root.is_dir():
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: run root does not exist (empty run root)"
        )
    ledger = _ledger_dir(root)
    has_commit = (ledger / STEP_COMMIT_FILENAME).is_file()
    has_ledger = (ledger / EXPOSURE_LEDGER_FILENAME).is_file()
    checkpoint_dir = root / "checkpoint"
    weights_only = checkpoint_dir.is_dir() and any(checkpoint_dir.iterdir()) and not has_commit
    if weights_only:
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: weights-only resume "
            "(checkpoint present but no step-commit ledger)"
        )
    if not has_commit and not has_ledger:
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: empty run root (no committed steps)"
        )
    try:
        last = last_fully_audited_step(root)
    except P5T4TrainDriverError as exc:
        raise P5T4TrainDriverError(f"RESUME_PREFLIGHT_REFUSED: {exc}") from exc
    ambiguous = ambiguous_uncommitted_steps(root)
    if ambiguous:
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: ambiguous optimizer state "
            f"(begun but uncommitted steps {ambiguous}); refuse auto-resume; "
            "reconcile before any continuation"
        )

    binding = _load_run_root_binding(root)
    if binding is None:
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: run_root_binding.json missing (Rule 3 pin)"
        )
    if str(binding.get("receipt_sha256")) != str(packet_v["self_sha256"]):
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: run-root binding receipt_sha256 mismatch"
        )
    if str(binding.get("run_root")) != str(root.resolve()):
        raise P5T4TrainDriverError(
            "RESUME_PREFLIGHT_REFUSED: run-root binding path mismatch"
        )

    checkpoint_tree_verified = False
    if verify_checkpoint_tree:
        commit_record = json.loads(
            (ledger / STEP_COMMIT_FILENAME).read_text(encoding="utf-8")
        )
        ckpt = commit_record["checkpoint"]
        ckpt_path = Path(str(ckpt["path"]))
        if ckpt_path.is_dir():
            tree = _directory_tree_sha256(ckpt_path)
            if tree != str(ckpt["tree_sha256"]):
                raise P5T4TrainDriverError(
                    "RESUME_PREFLIGHT_REFUSED: checkpoint tree hash mismatch"
                )
            checkpoint_tree_verified = True

    next_step = last + 1
    return {
        "status": "RESUME_PREFLIGHT_PASS",
        "last_fully_audited_step": last,
        "next_step": next_step,
        "lr_next_step": lr_for_step(next_step) if next_step <= BASE_STEPS else None,
        "packet_self_sha256": str(packet_v["self_sha256"]),
        "contract_self_sha256": str(contract_v["self_sha256"]),
        "schedule_sha256": str(sched_v["schedule_sha256"]),
        "checkpoint_tree_verified": checkpoint_tree_verified,
        "execution_authorized": False,
        "cuda": False,
        "training_executed": False,
    }


# ---------------------------------------------------------------------------
# 6. Consumer / dry-plan reports
# ---------------------------------------------------------------------------


def verify_schedule_consumer(
    *,
    packet_dir: Path | None = None,
    schedule_dir: Path | None = None,
    contract_dir: Path | None = None,
) -> dict[str, Any]:
    """Full CPU verification of the frozen packet/contract/schedule + isolation."""
    packet_v = _verify_packet_closed(packet_dir)
    contract_v = _verify_contract_closed(contract_dir)
    sched_v = _verify_schedule_closed(
        Path(schedule_dir) if schedule_dir is not None else SCHEDULE_OUT_DIR
    )
    req = _read_request_packet(packet_dir)
    _cross_check_packet_pins(packet_v, contract_v, sched_v, req)
    iso = schedule_gradient_isolation_proof(schedule_dir=schedule_dir)
    meta = schedule_meta(schedule_dir=schedule_dir)
    return {
        "schema_version": SCHEMA_VERSION,
        "program_id": DRIVER_PROGRAM_ID,
        "status": "PASS_VERIFY_SCHEDULE",
        "packet_id": str(req.get("packet_id")),
        "contract_id": str(req.get("contract_id")),
        "schedule_id": str(req.get("schedule_id")),
        "task_id": TASK_ID,
        "packet_self_sha256": str(packet_v["self_sha256"]),
        "contract_self_sha256": str(contract_v["self_sha256"]),
        "schedule_sha256": str(sched_v["schedule_sha256"]),
        "groups_jsonl_sha256": str(meta["groups_jsonl_sha256"]),
        "steps": int(meta["steps"]),
        "total_groups": int(sched_v["n_groups"]),
        "membership_tasks_sha256": MEMBERSHIP_TASKS_SHA256,
        "membership_manifest_self_sha256": MEMBERSHIP_MANIFEST_SELF_SHA256,
        "agent_identity": AGENT_IDENTITY,
        "agent_path": AGENT_PATH,
        "run_root_prefix": RUN_ROOT_PREFIX,
        "train_shape": {
            "k": K,
            "groups_per_step": GROUPS_PER_STEP,
            "base_steps": BASE_STEPS,
            "seed_root": SEED_ROOT,
            "kl_penalty_coef": KL_PENALTY_COEF,
            "lr_schedule": LR_SCHEDULE,
            "lr_start": LR_START,
            "lr_end": LR_END,
        },
        "adjudicator_on": ADJUDICATOR_ON,
        "gradient_isolation": iso,
        "execution_authorized": False,
        "cuda": False,
        "training_executed": False,
        "provider_calls": 0,
    }


def dry_plan_step(
    step: int,
    *,
    schedule_dir: Path | None = None,
    tasks_path: Path | None = None,
    expected_sha: str | None = None,
) -> dict[str, Any]:
    """CPU dry-plan of one step: frozen rows, role counts, admission, LR."""
    n = _require_step(step)
    rows = groups_for_step(n, schedule_dir=schedule_dir)
    admit_gradient_task_ids(
        [str(r["task_id"]) for r in rows],
        tasks_path=tasks_path,
        expected_sha=expected_sha,
    )
    roles = Counter(str(r["role"]) for r in rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "program_id": DRIVER_PROGRAM_ID,
        "status": "DRY_PLAN_STEP_OK",
        "step": n,
        "groups": rows,
        "role_counts": dict(sorted(roles.items())),
        "task_ids": [str(r["task_id"]) for r in rows],
        "lr": lr_for_step(n),
        "gradient_gate": GRADIENT_GATE_LABEL,
        "execution_authorized": False,
        "cuda": False,
        "training_executed": False,
    }


# ---------------------------------------------------------------------------
# 7. CLI (CPU-only diagnostics)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T4 train driver (CPU-only diagnostics; never launches training)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify-schedule", help="verify packet+contract+schedule pins and isolation")
    p_verify.add_argument("--packet-dir", type=Path, default=None)
    p_verify.add_argument("--schedule-dir", type=Path, default=None)
    p_verify.add_argument("--contract-dir", type=Path, default=None)
    p_verify.add_argument("--out", type=Path, default=None, help="write report JSON to path")

    p_dry = sub.add_parser("dry-plan-step", help="CPU dry-plan one absolute step (rows, roles, LR)")
    p_dry.add_argument("step", type=int)
    p_dry.add_argument("--schedule-dir", type=Path, default=None)
    p_dry.add_argument("--out", type=Path, default=None)

    p_resume = sub.add_parser("resume-preflight", help="fail-closed resume preflight on a run root")
    p_resume.add_argument("--run-root", type=Path, required=True)
    p_resume.add_argument("--packet-dir", type=Path, default=None)
    p_resume.add_argument("--schedule-dir", type=Path, default=None)
    p_resume.add_argument("--contract-dir", type=Path, default=None)
    p_resume.add_argument(
        "--verify-checkpoint-tree",
        action="store_true",
        help="re-hash the local checkpoint tree when its path exists",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "verify-schedule":
            report = verify_schedule_consumer(
                packet_dir=args.packet_dir,
                schedule_dir=args.schedule_dir,
                contract_dir=args.contract_dir,
            )
        elif args.command == "dry-plan-step":
            report = dry_plan_step(args.step, schedule_dir=args.schedule_dir)
        else:
            report = resume_preflight(
                run_root=args.run_root,
                packet_dir=args.packet_dir,
                schedule_dir=args.schedule_dir,
                contract_dir=args.contract_dir,
                verify_checkpoint_tree=args.verify_checkpoint_tree,
            )
    except P5T4TrainDriverError as exc:
        print(
            json.dumps(
                {"status": "FAIL_CLOSED", "error": str(exc)}, sort_keys=True
            )
            + "\n"
        )
        return 2
    text = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
