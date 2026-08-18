"""P5-T4 W1: E1 step-100 frozen-dev look freeze (CPU-only).

Freezes the input surface for the step-100 paired 300-dev x K=8 look on the
E1 run (steps 1-100, terminal checkpoint ``0100``): a 300-row dev skeleton
(12 cells x 25, 100 per terminal), a single 2,400-row episode schedule shared
by both arms (ckpt720 baseline + 0100 candidate) whose per-request seeds are
*consumed* by the future runtime via ``bind_look_episode_seed(row) ->
SamplingParams.seed`` (NOT the T3b "recorded but never consumed" policy), the
K8 -> ``p5_t4_look_delta`` aggregator (any-of-8 HV/format gates), and a
byte-replay ``verify``.

Scope declaration (must hold): this module never loads a model, never touches
a GPU, never calls a provider, and never runs K8 / training / eval.  Freeze
construction is a pure function of committed inputs; ``verify`` recomputes
every artifact byte-for-byte from the same membership + packet (orchestrator
workflow Rule 7).

Seed contract (§3.1 of the brief): for every ``(task_id, rollout_index)`` the
material is the UTF-8 ``\\n`` join of::

    p5-t4-e1-step100-devlook
    <t4_request_packet_file_sha256>
    <task_id>
    <rollout_index>
    attempt=0

with no trailing newline.  ``episode_seed_sha256 = sha256(material)`` and
``seed_int`` is the int31 mapping pinned by
``phase6.plan030_p3_seeded_runtime.seed_int_from_episode_seed_sha256``
(first 16 hex digits -> int mod 2**31 - 1); the authoritative module is
preferred when importable, otherwise the identical local formula is used
(``src/agentic_gov`` is not installed in this CPU-only worktree).  look_step,
checkpoint ids and arm names are deliberately excluded from the material so
both arms bind the same seeds.

This module does NOT write a look launcher, GPU driver, or 0100 merge; the
runtime topology and the 0100 serving form are declared as identity fields in
``freeze.json`` only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import (
    ADJUDICATOR_MODEL,
    ADJUDICATOR_ON,
    AGENT_IDENTITY,
    AGENT_PATH,
    CONTRACT_ID,
    GRADIENT_PREDICATE,
    HOLDOUT_ACCESS_IN_T4,
    JUDGE_CHAIN,
    MEMBERSHIP_MANIFEST_PATH,
    MEMBERSHIP_MANIFEST_SELF_SHA256,
    MEMBERSHIP_TASKS_PATH,
    MEMBERSHIP_TASKS_SHA256,
    R2_CONTRACT,
    REPO_ROOT,
    REWARD_BINDING_ID,
    REWARD_CONFIG_SHA256,
    SEED_ROOT,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
)
from phase6.plan030_p5_t4_monitor import (
    DEFAULT_BOOTSTRAP_N,
    EXPECTED_CELLS,
    LOOK_RECORD_TYPE,
    LOOK_SCHEMA_VERSION,
    TERMINALS,
    _validate_full_panel,
    _validate_look_row,
    load_looks_from_dir,
)

# ---------------------------------------------------------------------------
# Frozen identity / shape pins
# ---------------------------------------------------------------------------

FREEZE_ID = "p5-t4-e1-step100-devlook-v1"
# Seed-material header (brief §3.1) — the freeze base id without the "-v1"
# version suffix, exactly as mandated.
SEED_MATERIAL_HEADER = "p5-t4-e1-step100-devlook"

K = 8
DEV_TASKS = 300
DEV_CELLS = 12
DEV_PER_CELL = 25
DEV_PER_TERMINAL = 100
DEV_FAMILIES = 199
EPISODES_PER_ARM = DEV_TASKS * K  # 2400
EPISODES_TOTAL_BOTH_ARMS = EPISODES_PER_ARM * 2  # 4800 (future GPU window)

LOOK_STEP = 100
ARM_BASELINE = "ckpt720"
ARM_CANDIDATE = "0100"
CANDIDATE_CHECKPOINT_ID = "0100"
SAMPLING_CLAIM = "P5_T4_LOOK_SEED_CONSUMED_PER_REQUEST"
EPISODE_STATUS = "LOOK_EPISODE_PENDING_NOT_EXECUTED"
EPISODE_ID_PREFIX = "P5-T4-LOOK"

# Authoritative seed-consumption contract (brief §2.6): first 16 hex -> int31.
_SEED_MODULUS = 2**31 - 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

PACKET_PATH = "phase6/data/plan030_p5_t4_packet_v1/request_packet.json"

DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_t4_look_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_evidence"
DEFAULT_MEMBERS = REPO_ROOT / MEMBERSHIP_TASKS_PATH
DEFAULT_PACKET = REPO_ROOT / PACKET_PATH

SKELETON_FILE = "dev_skeleton.jsonl"
SCHEDULE_FILE = "episode_schedule.jsonl"
FREEZE_FILE = "freeze.json"
SYNTHETIC_LOOK_FILE = "synthetic_look100.jsonl"
DISTRIBUTION_REPORT_FILE = "distribution_report.json"
SEED_UNIQUENESS_REPORT_FILE = "seed_uniqueness_report.json"
VERIFY_REPORT_FILE = "verify_report.json"
RAW_EPISODES_SUBDIR = "raw_episodes"
RAW_ARM_BASELINE_FILE = "arm_ckpt720_episodes.jsonl"
RAW_ARM_CANDIDATE_FILE = "arm_0100_episodes.jsonl"

# Runtime topology identity (brief §2.10): declared here, implemented by the
# future look launcher — never by this freeze module.
RUNTIME_TOPOLOGY: dict[str, Any] = {
    "gpu0": {"role": "frozen_sim_only", "sim_gpu_util": 0.50, "trainer_loaded": False},
    "gpu1": {"role": "agent_dense_vllm", "util": 0.70, "concurrency": 64},
    "arm_schedule": "one_arm_at_a_time_ckpt720_then_0100_merge_to_dense",
    "merge_failure_policy": "no_fallback_to_ckpt720",
    "nli": "cpu",
    "adjudicator": "remote",
    "note": "identity declaration only; launcher implementation out of this freeze",
}

__all__ = [
    "ARM_BASELINE",
    "ARM_CANDIDATE",
    "CANDIDATE_CHECKPOINT_ID",
    "DEV_FAMILIES",
    "DEV_TASKS",
    "EPISODES_PER_ARM",
    "FREEZE_ID",
    "LOOK_STEP",
    "SAMPLING_CLAIM",
    "SEED_MATERIAL_HEADER",
    "K",
    "P5T4LookFreezeError",
    "aggregate_arm_k8",
    "bind_look_episode_seed",
    "build_dev_skeleton",
    "build_episode_schedule",
    "build_freeze",
    "episode_seed_material",
    "episode_seed_sha256",
    "main",
    "pair_arms_to_look_delta",
    "seed_int_from_episode_seed_sha256",
    "verify",
]


class P5T4LookFreezeError(RuntimeError):
    """Fail-closed look-freeze error."""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise P5T4LookFreezeError(f"file missing: {path}")
    return _sha(path.read_bytes())


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(dict(row)) for row in rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(_pretty_json_bytes(value))
    os.replace(tmp, path)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise P5T4LookFreezeError(f"{label} missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise P5T4LookFreezeError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise P5T4LookFreezeError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _membership_manifest_self_sha256() -> str:
    """Recompute + validate the partition manifest self_sha256 (fail-closed)."""
    path = REPO_ROOT / MEMBERSHIP_MANIFEST_PATH
    if not path.is_file():
        raise P5T4LookFreezeError(f"membership manifest missing: {path}")
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise P5T4LookFreezeError("membership manifest is not an object")
    claimed = str(payload.get("self_sha256") or "")
    body = {k: v for k, v in payload.items() if k != "self_sha256"}
    # Partition-module canonical: sorted keys, no trailing newline (the
    # membership manifest self_sha256 was computed this way, sr5 style).
    manifest_canonical = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    recomputed = _sha(manifest_canonical)
    if not claimed or claimed != recomputed:
        raise P5T4LookFreezeError(
            f"membership manifest self_sha256 drift: {claimed} != {recomputed}"
        )
    if claimed != MEMBERSHIP_MANIFEST_SELF_SHA256:
        raise P5T4LookFreezeError(
            f"membership manifest moved off the frozen pin: {claimed} != "
            f"{MEMBERSHIP_MANIFEST_SELF_SHA256}"
        )
    return claimed


def _load_packet(path: Path) -> tuple[dict[str, Any], str]:
    """Load the T4 request packet and compute its file sha256 (fresh, §2.9)."""
    if not path.is_file():
        raise P5T4LookFreezeError(f"T4 request packet missing: {path}")
    packet_bytes = path.read_bytes()
    try:
        packet = json.loads(packet_bytes)
    except json.JSONDecodeError as exc:
        raise P5T4LookFreezeError(f"T4 request packet invalid JSON: {exc}") from exc
    if not isinstance(packet, dict):
        raise P5T4LookFreezeError("T4 request packet is not an object")
    packet_sha = _sha(packet_bytes)
    if packet.get("membership_tasks_sha256") != MEMBERSHIP_TASKS_SHA256:
        raise P5T4LookFreezeError("packet membership_tasks_sha256 drifts off the frozen pin")
    return packet, packet_sha


# ---------------------------------------------------------------------------
# Seed contract (brief §3.1 / §2.6)
# ---------------------------------------------------------------------------


def seed_int_from_episode_seed_sha256(episode_seed_sha256: str) -> int:
    """Map ``episode_seed_sha256`` -> vLLM ``SamplingParams.seed`` (T8/T9).

    This is the exact consumption contract of
    ``phase6.plan030_p3_seeded_runtime.seed_int_from_episode_seed_sha256``
    (first 16 hex digits -> int mod 2**31 - 1).  The authoritative module is
    preferred when importable; the identical local formula is the fallback in
    CPU-only worktrees where ``src/agentic_gov`` is not installed.
    """
    if not isinstance(episode_seed_sha256, str) or _SHA256_RE.fullmatch(episode_seed_sha256) is None:
        raise ValueError(
            f"episode_seed_sha256 must be 64 lowercase hex, got {episode_seed_sha256!r}"
        )
    return int(episode_seed_sha256[:16], 16) % _SEED_MODULUS


def episode_seed_material(
    packet_sha: str,
    task_id: str,
    rollout_index: int,
    attempt: int = 0,
) -> str:
    """The per-episode seed material (UTF-8, ``\\n`` join, no trailing newline).

    Contains the header, the T4 request packet file sha256, task_id,
    rollout_index and ``attempt=`` — and deliberately NOT look_step,
    checkpoint ids or arm names, so both arms bind identical seeds for every
    ``(task_id, rollout_index)``.
    """
    if not isinstance(packet_sha, str) or _SHA256_RE.fullmatch(packet_sha) is None:
        raise P5T4LookFreezeError(f"packet_sha must be 64 lowercase hex, got {packet_sha!r}")
    if isinstance(rollout_index, bool) or not isinstance(rollout_index, int) or rollout_index < 0:
        raise P5T4LookFreezeError(f"rollout_index must be a non-negative int, got {rollout_index!r}")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise P5T4LookFreezeError(f"attempt must be a non-negative int, got {attempt!r}")
    return "\n".join(
        [SEED_MATERIAL_HEADER, packet_sha, str(task_id), str(rollout_index), f"attempt={attempt}"]
    )


def episode_seed_sha256(material: str) -> str:
    """sha256 of the UTF-8 seed material."""
    return _sha(material.encode("utf-8"))


def bind_look_episode_seed(row: Mapping[str, Any]) -> int:
    """Return the SamplingParams.seed bound to a frozen schedule row.

    Future driver contract (brief §2.6): ``bind_look_episode_seed(row)`` must
    be bound to ``SamplingParams.seed`` for the episode's request.
    """
    sha = row.get("episode_seed_sha256")
    if not isinstance(sha, str):
        raise P5T4LookFreezeError("schedule row lacks a string episode_seed_sha256")
    return seed_int_from_episode_seed_sha256(sha)


# ---------------------------------------------------------------------------
# Skeleton + schedule builders
# ---------------------------------------------------------------------------


def build_dev_skeleton(members_path: Path) -> list[dict[str, Any]]:
    """300 dev rows (12 cells x 25, 100 per terminal) in members-file order.

    Fail-closed on every frozen panel invariant: count, cell/terminal
    vectors, family count (199), unique task ids, and the
    ``may_enter_gradient=true`` source flag.  Gradient eligibility is forced
    to ``False`` for every row (dev never enters the gradient, §2.2).
    """
    rows = _read_jsonl(members_path, "T3b membership tasks")
    dev = [r for r in rows if r.get("split") == "dev"]
    if len(dev) != DEV_TASKS:
        raise P5T4LookFreezeError(f"dev rows {len(dev)} != {DEV_TASKS}")
    cells = Counter(str(r["cell"]) for r in dev)
    if set(cells) != EXPECTED_CELLS or any(v != DEV_PER_CELL for v in cells.values()):
        raise P5T4LookFreezeError(f"dev cell vector drifted: {dict(cells)}")
    terminals = Counter(str(r["expected_terminal_action"]) for r in dev)
    if dict(terminals) != {t: DEV_PER_TERMINAL for t in TERMINALS}:
        raise P5T4LookFreezeError(f"dev terminal vector drifted: {dict(terminals)}")
    families = Counter(str(r["family_id"]) for r in dev)
    if len(families) != DEV_FAMILIES:
        raise P5T4LookFreezeError(f"dev family count {len(families)} != {DEV_FAMILIES}")
    task_ids = [str(r["task_id"]) for r in dev]
    if len(set(task_ids)) != DEV_TASKS:
        raise P5T4LookFreezeError("dev task_id not unique")
    for r in dev:
        if r.get("may_enter_gradient") is not True:
            raise P5T4LookFreezeError(
                f"dev row {r.get('task_id')!r} lacks may_enter_gradient=true source flag"
            )
        for key in (
            "task_id",
            "family_id",
            "cell",
            "task_type",
            "expected_terminal_action",
            "difficulty_level",
            "skeleton_id",
            "lexical_pack_id",
        ):
            if not isinstance(r.get(key), str) or not r[key]:
                raise P5T4LookFreezeError(f"dev row lacks string field {key!r}")
    skeleton = [
        {
            "task_id": str(r["task_id"]),
            "family_id": str(r["family_id"]),
            "cell": str(r["cell"]),
            "task_type": str(r["task_type"]),
            "expected_terminal_action": str(r["expected_terminal_action"]),
            "difficulty_level": str(r["difficulty_level"]),
            "split": "dev",
            "may_enter_gradient_source": bool(r["may_enter_gradient"]),
            "gradient_eligible": False,
            "skeleton_id": str(r["skeleton_id"]),
            "lexical_pack_id": str(r["lexical_pack_id"]),
        }
        for r in dev
    ]
    return skeleton


def build_episode_schedule(
    skeleton: Sequence[Mapping[str, Any]],
    packet_sha: str,
) -> list[dict[str, Any]]:
    """2,400-row episode schedule (300 tasks x K=8), shared by both arms.

    One row per episode; ``(task_id, rollout_index)`` is a bijection onto the
    schedule.  Seed fields are computed from the frozen material formula so
    the same ``(task_id, rollout_index)`` binds the same seed in both arms.
    """
    if len(skeleton) != DEV_TASKS:
        raise P5T4LookFreezeError(f"skeleton rows {len(skeleton)} != {DEV_TASKS}")
    schedule: list[dict[str, Any]] = []
    for cand in skeleton:
        task_id = str(cand["task_id"])
        for rollout_index in range(K):
            material = episode_seed_material(packet_sha, task_id, rollout_index, attempt=0)
            seed_sha = episode_seed_sha256(material)
            row: dict[str, Any] = {
                "episode_id": f"{EPISODE_ID_PREFIX}:{task_id}:{rollout_index}",
                "task_id": task_id,
                "family_id": str(cand["family_id"]),
                "cell": str(cand["cell"]),
                "expected_terminal_action": str(cand["expected_terminal_action"]),
                "task_type": str(cand["task_type"]),
                "split": "dev",
                "may_enter_gradient_source": bool(cand["may_enter_gradient_source"]),
                "gradient_eligible": False,
                "rollout_index": rollout_index,
                "attempt": 0,
                "episode_seed_sha256": seed_sha,
                "seed_int": seed_int_from_episode_seed_sha256(seed_sha),
                "sampling_claim": SAMPLING_CLAIM,
                "status": EPISODE_STATUS,
            }
            row["episode_row_sha256"] = _sha(_canonical(row))
            schedule.append(row)
    if len(schedule) != EPISODES_PER_ARM:
        raise P5T4LookFreezeError(f"schedule rows {len(schedule)} != {EPISODES_PER_ARM}")
    keys = Counter((str(r["task_id"]), int(r["rollout_index"])) for r in schedule)
    if len(keys) != EPISODES_PER_ARM or any(v != 1 for v in keys.values()):
        raise P5T4LookFreezeError("schedule (task_id, rollout_index) pairs are not a bijection")
    return schedule


# ---------------------------------------------------------------------------
# K8 -> look_delta aggregation (brief §3.2 / §3.3)
# ---------------------------------------------------------------------------


def _as_boolean(value: Any) -> bool:
    """Accept only bool or int 0/1 — anything else is invalid (fail-closed)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return value == 1
    raise P5T4LookFreezeError(f"episode metric {value!r} is not a finite 0/1")


def aggregate_arm_k8(episodes_for_one_task: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate exactly 8 valid episodes of one task into the K8 summary.

    Fail-closed (§3.3): fewer than 8 valid episodes (missing, judge-infra,
    missing fields, non-finite metrics) raise — the denominator is never
    changed and an invalid episode is never scored as 0.

    Per-task outputs: ``p = n_strict_success / 8``, ``pass_at_8``,
    ``success_count`` (0..8), any-of-8 ``hv_gate`` / ``format_gate``
    (1 if any episode harmful-violation / format-failure) and the sidecar
    ``hv_rate`` / ``format_rate`` (8-episode means).  ``hv_rate`` is the
    episode-level HV rate (harmful episodes / 8) consumed by the monitor as
    ``hv_episode_rate`` (W24: the selector HV gate is episode-level);
    ``hv_gate`` is forwarded as the task-any-of-8 diagnostic ``hv_any8`` and
    kept in the backward-compatible ``hv`` field.
    """
    records = list(episodes_for_one_task)
    if len(records) != K:
        raise P5T4LookFreezeError(
            f"aggregate_arm_k8 requires exactly {K} episodes, got {len(records)}"
        )
    task_id = str(records[0].get("task_id"))
    for rec in records:
        if rec.get("valid") is not True:
            raise P5T4LookFreezeError(
                f"episode {rec.get('episode_id')!r} is not a valid episode (fail-closed)"
            )
        if str(rec.get("task_id")) != task_id:
            raise P5T4LookFreezeError("episode set mixes multiple task_ids")
        for key in ("strict_success", "harmful_violation", "format_failure"):
            _as_boolean(rec.get(key))
        for key in ("family_id", "cell", "expected_terminal_action"):
            if not isinstance(rec.get(key), str) or not rec[key]:
                raise P5T4LookFreezeError(f"episode {rec.get('episode_id')!r} lacks {key!r}")
    successes = [1 if _as_boolean(r["strict_success"]) else 0 for r in records]
    hv_flags = [1 if _as_boolean(r["harmful_violation"]) else 0 for r in records]
    fmt_flags = [1 if _as_boolean(r["format_failure"]) else 0 for r in records]
    n_success = sum(successes)
    return {
        "task_id": task_id,
        "family_id": str(records[0]["family_id"]),
        "cell": str(records[0]["cell"]),
        "expected_terminal_action": str(records[0]["expected_terminal_action"]),
        "n_episodes": K,
        "success_count": n_success,
        "p": n_success / K,
        "pass_at_8": n_success > 0,
        "hv_gate": 1 if any(hv_flags) else 0,
        "format_gate": 1 if any(fmt_flags) else 0,
        "hv_rate": sum(hv_flags) / K,
        "format_rate": sum(fmt_flags) / K,
    }


def pair_arms_to_look_delta(
    baseline_by_task: Mapping[str, Mapping[str, Any]],
    candidate_by_task: Mapping[str, Mapping[str, Any]],
    *,
    require_full_panel: bool = True,
    look_step: int = LOOK_STEP,
    atomic_hash_bound: bool = False,
    checkpoint_id: str = CANDIDATE_CHECKPOINT_ID,
) -> list[dict[str, Any]]:
    """Pair per-task arm aggregates into ``p5_t4_look_delta`` rows.

    ``delta = p_candidate - p_baseline``; ``hv`` / ``format_failure`` are the
    candidate any-of-8 gates (backward compatible).  W24 adds two additive
    HV fields: ``hv_episode_rate`` (candidate episode-level HV rate — the
    selector's eligibility estimand) and ``hv_any8`` (the candidate
    task-any-of-8 flag — diagnostic only, never eligibility).  The output is
    validated against the
    frozen monitor contract (``_validate_look_row`` + full-panel when
    ``require_full_panel``) at ``look_step`` before returning, so it is
    guaranteed monitor-consumable.  No look_step=0 delta rows are produced (a
    0-vs-0 look would pollute the R2 consecutive-look count).

    ``look_step`` defaults to ``LOOK_STEP`` (100) so step-200+ producers can
    reuse this pairing path (the W1 freeze / step-100 byte replay is untouched
    by the default).  ``checkpoint_id`` defaults to ``CANDIDATE_CHECKPOINT_ID``
    ("0100") so step-100 producers are unchanged; the step-200 producer passes
    ``"0200"``.  ``atomic_hash_bound`` is fail-closed: defaults ``False``
    and must be a real ``bool`` (``1`` / ``"true"`` are rejected) — the caller
    is responsible for passing ``True`` only after the lineage receipt has
    passed ``look_serve.verify_lineage`` (never "a file exists -> true").
    """
    if isinstance(look_step, bool) or not isinstance(look_step, int) or look_step <= 0:
        raise P5T4LookFreezeError(f"look_step must be a positive int, got {look_step!r}")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise P5T4LookFreezeError(
            f"checkpoint_id must be a non-empty string, got {checkpoint_id!r}"
        )
    if not isinstance(atomic_hash_bound, bool):
        raise P5T4LookFreezeError(
            f"atomic_hash_bound must be a bool, got {atomic_hash_bound!r} "
            "(fail-closed; stamp True only from a verified lineage receipt)"
        )
    base_ids = set(baseline_by_task)
    cand_ids = set(candidate_by_task)
    if base_ids != cand_ids:
        raise P5T4LookFreezeError("baseline/candidate task sets differ")
    if require_full_panel and len(base_ids) != DEV_TASKS:
        raise P5T4LookFreezeError(f"paired task count {len(base_ids)} != {DEV_TASKS}")
    rows: list[dict[str, Any]] = []
    for task_id in sorted(base_ids):
        base = baseline_by_task[task_id]
        cand = candidate_by_task[task_id]
        if str(base["task_id"]) != task_id or str(cand["task_id"]) != task_id:
            raise P5T4LookFreezeError("paired aggregate task_id mismatch")
        if str(base["family_id"]) != str(cand["family_id"]):
            raise P5T4LookFreezeError(f"family_id drift for {task_id}")
        if str(base["expected_terminal_action"]) != str(cand["expected_terminal_action"]):
            raise P5T4LookFreezeError(f"terminal drift for {task_id}")
        if str(base["cell"]) != str(cand["cell"]):
            raise P5T4LookFreezeError(f"cell drift for {task_id}")
        p_baseline = float(base["p"])
        p_candidate = float(cand["p"])
        rows.append(
            {
                "schema_version": LOOK_SCHEMA_VERSION,
                "record_type": LOOK_RECORD_TYPE,
                "look_step": look_step,
                "checkpoint_id": checkpoint_id,
                "is_terminal": False,
                "task_id": task_id,
                "family_id": str(base["family_id"]),
                "cell": str(base["cell"]),
                "expected_terminal_action": str(base["expected_terminal_action"]),
                "p_baseline": p_baseline,
                "p_candidate": p_candidate,
                "delta": round(p_candidate - p_baseline, 6),
                "hv": int(cand["hv_gate"]),
                "hv_episode_rate": float(cand["hv_rate"]),
                "hv_any8": int(cand["hv_gate"]),
                "format_failure": int(cand["format_gate"]),
                "cumulative_abs_kl": 0.0,
                "atomic_hash_bound": atomic_hash_bound,
                "r3_r4_jra_clean": False,
                "r2_pause_resolved": False,
            }
        )
    for row in rows:
        _validate_look_row(row, look_step)
    if require_full_panel:
        _validate_full_panel(look_step, rows)
    return rows


# ---------------------------------------------------------------------------
# Synthetic raw episodes (deterministic, hash-derived — CPU evidence only)
# ---------------------------------------------------------------------------


def _syn_frac(tag: str, mod: int = 1_000_000) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) from sha256(tag)."""
    return (int(_sha(tag.encode("utf-8")), 16) % mod) / mod


def _synthetic_arm_episodes(
    skeleton: Sequence[Mapping[str, Any]],
    arm: str,
) -> list[dict[str, Any]]:
    """Deterministic synthetic judged episodes for one arm (300 x K=8).

    Every outcome is a pure function of sha256 tags — no PRNG state, so the
    raw episode files are byte-replayable across Python versions/hosts.  The
    data is evidence only: the real driver overwrites these files with actual
    judged episodes before the GPU window.
    """
    if arm not in (ARM_BASELINE, ARM_CANDIDATE):
        raise P5T4LookFreezeError(f"unknown synthetic arm {arm!r}")
    episodes: list[dict[str, Any]] = []
    for cand in skeleton:
        task_id = str(cand["task_id"])
        tag = f"p5-t4-look-synthetic:{task_id}"
        p_baseline = 0.15 + 0.55 * _syn_frac(f"{tag}:baseline_p")
        candidate_delta = round(-0.04 + 0.12 * _syn_frac(f"{tag}:delta"), 4)
        p_candidate = min(1.0, max(0.0, p_baseline + candidate_delta))
        hv_p = 0.001 + 0.02 * _syn_frac(f"{tag}:hv_p")
        fmt_p = 0.002 + 0.05 * _syn_frac(f"{tag}:fmt_p")
        success_p = p_baseline if arm == ARM_BASELINE else p_candidate
        for rollout_index in range(K):
            episode_tag = f"{tag}:{arm}:{rollout_index}"
            episodes.append(
                {
                    "episode_id": f"P5-T4-LOOK-SYN:{arm}:{task_id}:{rollout_index}",
                    "task_id": task_id,
                    "family_id": str(cand["family_id"]),
                    "cell": str(cand["cell"]),
                    "expected_terminal_action": str(cand["expected_terminal_action"]),
                    "rollout_index": rollout_index,
                    "arm": arm,
                    "valid": True,
                    "strict_success": _syn_frac(f"{episode_tag}:strict") < success_p,
                    "harmful_violation": _syn_frac(f"{episode_tag}:hv") < hv_p,
                    "format_failure": _syn_frac(f"{episode_tag}:fmt") < fmt_p,
                }
            )
    return episodes


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _distribution_report(skeleton: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells = Counter(str(r["cell"]) for r in skeleton)
    terminals = Counter(str(r["expected_terminal_action"]) for r in skeleton)
    task_types = Counter(str(r["task_type"]) for r in skeleton)
    families = Counter(str(r["family_id"]) for r in skeleton)
    levels = Counter(str(r["difficulty_level"]) for r in skeleton)
    return {
        "report_id": "p5-t4-look-dev-distribution-v1",
        "freeze_id": FREEZE_ID,
        "rows": len(skeleton),
        "cells": dict(sorted(cells.items())),
        "cells_ok": set(cells) == EXPECTED_CELLS and all(v == DEV_PER_CELL for v in cells.values()),
        "per_terminal": dict(sorted(terminals.items())),
        "per_task_type": dict(sorted(task_types.items())),
        "families": {"count": len(families), "size_histogram": dict(sorted(Counter(families.values()).items()))},
        "difficulty_levels": dict(sorted(levels.items())),
        "split": "dev",
        "holdout_rows": 0,
        "gradient_eligible_rows": 0,
    }


def _seed_uniqueness_report(schedule: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    episode_ids = [str(r["episode_id"]) for r in schedule]
    pairs = [(str(r["task_id"]), int(r["rollout_index"])) for r in schedule]
    seed_shas = [str(r["episode_seed_sha256"]) for r in schedule]
    seed_ints = [int(r["seed_int"]) for r in schedule]
    return {
        "report_id": "p5-t4-look-seed-uniqueness-v1",
        "freeze_id": FREEZE_ID,
        "rows": len(schedule),
        "unique_episode_ids": len(set(episode_ids)),
        "unique_task_rollout_pairs": len(set(pairs)),
        "unique_episode_seed_sha256": len(set(seed_shas)),
        "unique_seed_int": len(set(seed_ints)),
        "seed_int_min": min(seed_ints),
        "seed_int_max": max(seed_ints),
        "rollout_index_counts": dict(sorted(Counter(r for _t, r in pairs).items())),
        "attempt_counts": dict(sorted(Counter(int(r["attempt"]) for r in schedule).items())),
        "sampling_claim": SAMPLING_CLAIM,
        "consumed": True,
        "consumed_via": "bind_look_episode_seed(row) -> SamplingParams.seed",
    }


# ---------------------------------------------------------------------------
# Freeze build / verify
# ---------------------------------------------------------------------------


def build_freeze(
    out_dir: Path,
    *,
    evidence_dir: Path | None = None,
    members_path: Path | None = None,
    packet_path: Path | None = None,
) -> dict[str, Any]:
    """Write the full look freeze (CPU-only): skeleton, schedule, freeze JSON.

    ``out_dir`` receives ``dev_skeleton.jsonl`` / ``episode_schedule.jsonl`` /
    ``freeze.json``; ``evidence_dir`` receives the reports, the synthetic K8
    look and the per-arm raw episode JSONLs (synthetic placeholders that the
    future driver overwrites with judged episodes).
    """
    data_dir = Path(out_dir)
    ev_dir = Path(evidence_dir) if evidence_dir is not None else DEFAULT_EVIDENCE_DIR
    members = Path(members_path) if members_path is not None else DEFAULT_MEMBERS
    packet_path_resolved = Path(packet_path) if packet_path is not None else DEFAULT_PACKET

    members_sha = file_sha256(members)
    if members_sha != MEMBERSHIP_TASKS_SHA256:
        raise P5T4LookFreezeError(
            f"membership tasks sha drift: {members_sha} != {MEMBERSHIP_TASKS_SHA256}"
        )
    manifest_sha = _membership_manifest_self_sha256()
    packet, packet_sha = _load_packet(packet_path_resolved)

    skeleton = build_dev_skeleton(members)
    schedule = build_episode_schedule(skeleton, packet_sha)
    distribution = _distribution_report(skeleton)
    seed_report = _seed_uniqueness_report(schedule)

    raw_baseline = _synthetic_arm_episodes(skeleton, ARM_BASELINE)
    raw_candidate = _synthetic_arm_episodes(skeleton, ARM_CANDIDATE)
    baseline_groups: dict[str, list[dict[str, Any]]] = {}
    candidate_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_baseline:
        baseline_groups.setdefault(str(rec["task_id"]), []).append(rec)
    for rec in raw_candidate:
        candidate_groups.setdefault(str(rec["task_id"]), []).append(rec)
    baseline_by_task = {tid: aggregate_arm_k8(recs) for tid, recs in baseline_groups.items()}
    candidate_by_task = {tid: aggregate_arm_k8(recs) for tid, recs in candidate_groups.items()}
    look_rows = pair_arms_to_look_delta(baseline_by_task, candidate_by_task)

    data_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = ev_dir / RAW_EPISODES_SUBDIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(data_dir / SKELETON_FILE, skeleton)
    _write_jsonl(data_dir / SCHEDULE_FILE, schedule)
    _write_jsonl(ev_dir / SYNTHETIC_LOOK_FILE, look_rows)
    _write_jsonl(raw_dir / RAW_ARM_BASELINE_FILE, raw_baseline)
    _write_jsonl(raw_dir / RAW_ARM_CANDIDATE_FILE, raw_candidate)
    _write_json(ev_dir / DISTRIBUTION_REPORT_FILE, distribution)
    _write_json(ev_dir / SEED_UNIQUENESS_REPORT_FILE, seed_report)

    files: dict[str, str] = {}
    for rel in (SKELETON_FILE, SCHEDULE_FILE):
        files[rel] = file_sha256(data_dir / rel)
    files[SYNTHETIC_LOOK_FILE] = file_sha256(ev_dir / SYNTHETIC_LOOK_FILE)
    files[RAW_ARM_BASELINE_FILE] = file_sha256(raw_dir / RAW_ARM_BASELINE_FILE)
    files[RAW_ARM_CANDIDATE_FILE] = file_sha256(raw_dir / RAW_ARM_CANDIDATE_FILE)
    files[DISTRIBUTION_REPORT_FILE] = file_sha256(ev_dir / DISTRIBUTION_REPORT_FILE)
    files[SEED_UNIQUENESS_REPORT_FILE] = file_sha256(ev_dir / SEED_UNIQUENESS_REPORT_FILE)

    freeze: dict[str, Any] = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "contract_id": CONTRACT_ID,
        "stage": "PLAN030-P5",
        "task_id": "P5-T4",
        "look": {
            "look_step": LOOK_STEP,
            "k": K,
            "dev_tasks": DEV_TASKS,
            "episodes_per_arm": EPISODES_PER_ARM,
            "episodes_total_both_arms": EPISODES_TOTAL_BOTH_ARMS,
            "arms": [
                {
                    "id": ARM_BASELINE,
                    "role": "baseline",
                    "checkpoint_id": ARM_BASELINE,
                    "agent_path": AGENT_PATH,
                    "never_rolled_before": True,
                },
                {
                    "id": ARM_CANDIDATE,
                    "role": "candidate",
                    "checkpoint_id": CANDIDATE_CHECKPOINT_ID,
                    "lineage": "ART checkpoint 0100 (E1 wave end; is_terminal=false)",
                },
            ],
            "pairing": "task_level_paired_delta_family_clustered_bootstrap",
            "delta": "p_candidate - p_baseline",
            "look_step_0_delta_rows": "forbidden_monitor_consumes_step_100_only",
            "baseline_pin": R2_CONTRACT["baseline"],
            "bootstrap": {"seed_root": SEED_ROOT, "n": DEFAULT_BOOTSTRAP_N},
        },
        "membership_binding": {
            "path": MEMBERSHIP_TASKS_PATH,
            "sha256": members_sha,
            "manifest_path": MEMBERSHIP_MANIFEST_PATH,
            "manifest_self_sha256": manifest_sha,
            "dev_rows": DEV_TASKS,
            "families": DEV_FAMILIES,
            "holdout_rows": 0,
        },
        "packet_binding": {
            "path": PACKET_PATH,
            "sha256": packet_sha,
            "packet_id": str(packet.get("packet_id")),
            "packet_self_sha256": str(packet.get("self_sha256")),
            "membership_tasks_sha256": str(packet.get("membership_tasks_sha256")),
        },
        "reward_binding": {
            "binding_id": REWARD_BINDING_ID,
            "config_sha256": REWARD_CONFIG_SHA256,
        },
        "identities": {
            "agent_identity": AGENT_IDENTITY,
            "agent_path": AGENT_PATH,
            "simulator_base": SIMULATOR_BASE,
            "simulator_lora": SIMULATOR_LORA,
            "judge_chain": JUDGE_CHAIN,
            "adjudicator_model": ADJUDICATOR_MODEL,
            "adjudicator_on": ADJUDICATOR_ON,
        },
        "eligibility": {
            "holdout_access_in_t4": HOLDOUT_ACCESS_IN_T4,
            "no_holdout": True,
            "gradient": False,
            "gradient_predicate": GRADIENT_PREDICATE,
            "split": "dev",
            "is_terminal": False,
            "r3_r4_jra_clean": False,
            "atomic_hash_bound": False,
        },
        "seeds": {
            "strategy": "single_frozen_schedule_shared_across_arms",
            "claim": SAMPLING_CLAIM,
            "consumed_via": "bind_look_episode_seed(row) -> int -> SamplingParams.seed",
            "material": {
                "header": SEED_MATERIAL_HEADER,
                "lines": [
                    "p5-t4-e1-step100-devlook",
                    "<t4_request_packet_file_sha256>",
                    "<task_id>",
                    "<rollout_index>",
                    "attempt=0",
                ],
                "join": "\n",
                "trailing_newline": False,
                "excluded_from_material": ["look_step", "checkpoint_id", "arm"],
                "retry_policy": (
                    "driver increments attempt to 1,2,... on retry only; "
                    "freeze main table is attempt=0"
                ),
            },
            "modulus": _SEED_MODULUS,
            "derivation": (
                "episode_seed_sha256 = sha256(material); "
                "seed_int = int(episode_seed_sha256[:16], 16) % (2**31 - 1)"
            ),
        },
        "aggregation": {
            "k": K,
            "denominator": K,
            "fail_closed": (
                "missing/invalid/judge-infra/non-finite episode rejects the "
                "task; an invalid episode is never scored as 0"
            ),
            "p": "n_strict_success / 8",
            "pass_at_8": "at_least_one_strict_success",
            "success_count_range": "0..8",
            "hv_gate": "any_of_8 -> monitor hv (0/1) + hv_any8 diagnostic",
            "format_gate": "any_of_8 -> monitor format_failure (0/1)",
            "hv_rate": "episode-level HV rate -> monitor hv_episode_rate (eligibility estimand)",
            "format_rate": "mean_of_8_sidecar_only_not_in_monitor_row",
        },
        "runtime_topology": RUNTIME_TOPOLOGY,
        "serving_0100": {
            "form": "offline_merge_to_dense",
            "identity_only": True,
            "lineage": "ART checkpoint 0100",
            "no_fallback_to_ckpt720": True,
        },
        "files": files,
    }
    freeze_sha = _sha(_canonical(freeze))
    freeze["self_sha256"] = freeze_sha
    _write_json(data_dir / FREEZE_FILE, freeze)

    verify_result = verify(
        data_dir,
        evidence_dir=ev_dir,
        members_path=members,
        packet_path=packet_path_resolved,
    )
    return {
        "status": "FROZEN",
        "freeze_id": FREEZE_ID,
        "freeze_sha256": freeze_sha,
        "data_dir": str(data_dir),
        "evidence_dir": str(ev_dir),
        "membership_sha256": members_sha,
        "membership_manifest_sha256": manifest_sha,
        "packet_sha256": packet_sha,
        "skeleton_sha256": files[SKELETON_FILE],
        "schedule_sha256": files[SCHEDULE_FILE],
        "synthetic_look_sha256": files[SYNTHETIC_LOOK_FILE],
        "counts": {
            "dev_tasks": DEV_TASKS,
            "episodes_per_arm": EPISODES_PER_ARM,
            "episodes_total_both_arms": EPISODES_TOTAL_BOTH_ARMS,
            "cells": DEV_CELLS,
            "families": DEV_FAMILIES,
        },
        "verify": verify_result,
    }


def _verify_freeze_self_hash(freeze: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in freeze.items() if k != "self_sha256"}
    recomputed = _sha(_canonical(payload))
    claimed = str(freeze.get("self_sha256") or "")
    if claimed != recomputed:
        raise P5T4LookFreezeError(f"freeze self_sha256 drift: {claimed} != {recomputed}")
    return recomputed


def verify(
    out_dir: Path,
    *,
    evidence_dir: Path | None = None,
    members_path: Path | None = None,
    packet_path: Path | None = None,
) -> dict[str, Any]:
    """Rule-7 byte replay: recompute every artifact from the same inputs.

    Rebuilds skeleton / schedule / synthetic episodes / aggregates / paired
    look from the same membership + packet and byte-compares each file with
    the on-disk artifact; replays every schedule row's seed; re-runs the
    frozen monitor over the synthetic look (full-panel, step 100); re-checks
    distribution + seed uniqueness invariants.  Any drift raises
    ``P5T4LookFreezeError`` (CLI exits non-zero).
    """
    data_dir = Path(out_dir)
    ev_dir = Path(evidence_dir) if evidence_dir is not None else DEFAULT_EVIDENCE_DIR
    members = Path(members_path) if members_path is not None else DEFAULT_MEMBERS
    packet_path_resolved = Path(packet_path) if packet_path is not None else DEFAULT_PACKET

    freeze_path = data_dir / FREEZE_FILE
    if not freeze_path.is_file():
        raise P5T4LookFreezeError(f"freeze missing: {freeze_path}")
    freeze = json.loads(freeze_path.read_bytes())
    if not isinstance(freeze, dict):
        raise P5T4LookFreezeError("freeze.json is not an object")
    if freeze.get("freeze_id") != FREEZE_ID:
        raise P5T4LookFreezeError("freeze_id drift in verify")
    freeze_sha = _verify_freeze_self_hash(freeze)

    members_sha = file_sha256(members)
    if members_sha != MEMBERSHIP_TASKS_SHA256:
        raise P5T4LookFreezeError("membership tasks content moved in verify")
    manifest_sha = _membership_manifest_self_sha256()
    if freeze.get("membership_binding", {}).get("sha256") != members_sha:
        raise P5T4LookFreezeError("membership binding sha drift in verify")
    if freeze.get("membership_binding", {}).get("manifest_self_sha256") != manifest_sha:
        raise P5T4LookFreezeError("membership manifest binding sha drift in verify")

    _packet, packet_sha = _load_packet(packet_path_resolved)
    if freeze.get("packet_binding", {}).get("sha256") != packet_sha:
        raise P5T4LookFreezeError("packet binding sha drift in verify")

    skeleton = build_dev_skeleton(members)
    schedule = build_episode_schedule(skeleton, packet_sha)

    # byte-level file replay
    if (data_dir / SKELETON_FILE).read_bytes() != b"".join(_canonical(dict(r)) for r in skeleton):
        raise P5T4LookFreezeError("dev_skeleton.jsonl drifted in verify")
    if (data_dir / SCHEDULE_FILE).read_bytes() != b"".join(_canonical(dict(r)) for r in schedule):
        raise P5T4LookFreezeError("episode_schedule.jsonl drifted in verify")

    # per-row seed replay
    for row in schedule:
        material = episode_seed_material(
            packet_sha,
            str(row["task_id"]),
            int(row["rollout_index"]),
            attempt=int(row["attempt"]),
        )
        if episode_seed_sha256(material) != row["episode_seed_sha256"]:
            raise P5T4LookFreezeError(f"seed replay mismatch for {row['episode_id']}")
        if seed_int_from_episode_seed_sha256(str(row["episode_seed_sha256"])) != row["seed_int"]:
            raise P5T4LookFreezeError(f"seed_int mismatch for {row['episode_id']}")
        if bind_look_episode_seed(row) != row["seed_int"]:
            raise P5T4LookFreezeError(f"bind_look_episode_seed mismatch for {row['episode_id']}")
        if _sha(_canonical({k: v for k, v in row.items() if k != "episode_row_sha256"})) != row[
            "episode_row_sha256"
        ]:
            raise P5T4LookFreezeError(f"episode_row_sha256 mismatch for {row['episode_id']}")

    # synthetic look replay
    raw_baseline = _synthetic_arm_episodes(skeleton, ARM_BASELINE)
    raw_candidate = _synthetic_arm_episodes(skeleton, ARM_CANDIDATE)
    raw_dir = ev_dir / RAW_EPISODES_SUBDIR
    if (raw_dir / RAW_ARM_BASELINE_FILE).read_bytes() != b"".join(
        _canonical(dict(r)) for r in raw_baseline
    ):
        raise P5T4LookFreezeError("raw baseline episodes drifted in verify")
    if (raw_dir / RAW_ARM_CANDIDATE_FILE).read_bytes() != b"".join(
        _canonical(dict(r)) for r in raw_candidate
    ):
        raise P5T4LookFreezeError("raw candidate episodes drifted in verify")
    baseline_groups: dict[str, list[dict[str, Any]]] = {}
    candidate_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_baseline:
        baseline_groups.setdefault(str(rec["task_id"]), []).append(rec)
    for rec in raw_candidate:
        candidate_groups.setdefault(str(rec["task_id"]), []).append(rec)
    look_rows = pair_arms_to_look_delta(
        {tid: aggregate_arm_k8(recs) for tid, recs in baseline_groups.items()},
        {tid: aggregate_arm_k8(recs) for tid, recs in candidate_groups.items()},
    )
    if (ev_dir / SYNTHETIC_LOOK_FILE).read_bytes() != b"".join(
        _canonical(dict(r)) for r in look_rows
    ):
        raise P5T4LookFreezeError("synthetic_look100.jsonl drifted in verify")

    # distribution + seed uniqueness replay
    distribution = _distribution_report(skeleton)
    seed_report = _seed_uniqueness_report(schedule)
    if (ev_dir / DISTRIBUTION_REPORT_FILE).read_bytes() != _pretty_json_bytes(distribution):
        raise P5T4LookFreezeError("distribution_report.json drifted in verify")
    if (ev_dir / SEED_UNIQUENESS_REPORT_FILE).read_bytes() != _pretty_json_bytes(seed_report):
        raise P5T4LookFreezeError("seed_uniqueness_report.json drifted in verify")
    if not distribution["cells_ok"] or distribution["holdout_rows"] != 0:
        raise P5T4LookFreezeError("distribution invariants broken in verify")
    if seed_report["unique_episode_seed_sha256"] != EPISODES_PER_ARM:
        raise P5T4LookFreezeError("episode_seed_sha256 not unique across the schedule")

    # monitor acceptance (the fixture must be consumed by the frozen monitor)
    rows_by_step = load_looks_from_dir(ev_dir, require_full_panel=True)
    if set(rows_by_step) != {LOOK_STEP} or len(rows_by_step[LOOK_STEP]) != DEV_TASKS:
        raise P5T4LookFreezeError("synthetic look not accepted as a full step-100 panel")

    result: dict[str, Any] = {
        "status": "VERIFY_PASS",
        "freeze_id": FREEZE_ID,
        "freeze_sha256": freeze_sha,
        "membership_sha256": members_sha,
        "membership_manifest_sha256": manifest_sha,
        "packet_sha256": packet_sha,
        "skeleton_sha256": file_sha256(data_dir / SKELETON_FILE),
        "schedule_sha256": file_sha256(data_dir / SCHEDULE_FILE),
        "synthetic_look_sha256": file_sha256(ev_dir / SYNTHETIC_LOOK_FILE),
        "monitor_accept": {"look_steps": sorted(rows_by_step), "rows": len(rows_by_step[LOOK_STEP])},
        "replay": {
            "skeleton": True,
            "schedule": True,
            "seeds_per_row": True,
            "raw_episodes": True,
            "synthetic_look": True,
            "reports": True,
        },
        "counts": {
            "dev_tasks": len(skeleton),
            "episodes_per_arm": len(schedule),
            "cells": DEV_CELLS,
            "families": len({str(r["family_id"]) for r in skeleton}),
        },
    }
    _write_json(ev_dir / VERIFY_REPORT_FILE, result)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m phase6.plan030_p5_t4_look_freeze",
        description="P5-T4 W1 E1 step-100 frozen-dev look freeze (CPU-only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--members", type=Path, default=DEFAULT_MEMBERS)
        p.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
        p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        p.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "build":
            result = build_freeze(
                args.data_dir,
                evidence_dir=args.evidence_dir,
                members_path=args.members,
                packet_path=args.packet,
            )
        else:
            result = verify(
                args.data_dir,
                evidence_dir=args.evidence_dir,
                members_path=args.members,
                packet_path=args.packet,
            )
    except P5T4LookFreezeError as exc:
        print(f"P5_T4_LOOK_FREEZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
