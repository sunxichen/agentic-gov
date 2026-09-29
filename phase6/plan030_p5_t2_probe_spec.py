"""P5-T2 GPU-probe request packet + CPU-only preflight + owner-receipt seam (w3_probe).

This module is the CPU-side, fully offline half of the P5-T2 probe: it builds a
frozen probe-request packet (task manifest + per-field sampling/judge pins +
budget projection + coverage assertions + owner-receipt binding), runs a
zero-call preflight (static checks only), and verifies the evidence
byte-for-byte (orchestrator workflow Rule 7).

Scope declaration (must hold): this module does NOT start a GPU, does NOT load
any model or checkpoint, does NOT call any LLM provider, does NOT run K8 / SFT /
GRPO / training / eval, and does NOT inspect GPU state. All checks are static
and CPU-only. The packet is a REQUEST; execution requires a separate
orchestrator-recorded owner receipt (never forged here).

Upstream facts (single source of truth, read-only imports):

- ``phase6/plan030_p5_contract.py`` (plan030_p5_contract_v2): terminal labels,
  task types, cell lattice (4x3=12), K_EPISODES=8, T5 episodes, start checkpoint
  "pre-RL SFT ckpt720" (D-P5-OWNER-3). Numbers are read, never copied.
- ``phase6/plan030_p5_validity_gate.py``: every pilot task must pass
  ``evaluate_pool`` + ``assert_pool_valid`` before the packet may be emitted.
- Arm identity: contract ``start_termination.grpo_start_checkpoint`` and the
  frozen S4-R2 era packet identity ``pre-rl-sft:qwen3-4b:checkpoint-720:
  merged_4b_ckpt720`` (the exact arm A identity of the sr5/sr6 K8
  classification reports that the precision evidence reads). The remote
  checkpoint PATH is a launcher concern and is deliberately not pinned here
  (Rule 3: pin constraints, not live values).
- Sampling pins: the sr6 c15rek8 K8 executor's frozen backend config
  (``phase6/sr6_c15_rek8_executor.py``: agent temperature 1.0 / top_p 0.95 /
  max_tokens 1024; simulator 0.6 / 0.9 / 512; max_turns 15;
  episode_concurrency 8; seeds recorded but never consumed by backends).
- Judge pins: the frozen v3 reward binding consumed by the same historical
  run (classification_report.json ``config_sha256`` =
  5482babb…, binding id ``sr5-final-prepared-pool-k8-v3-r1``) plus the
  RewardConfig v3 adjudicator field defaults
  (``agentic_gov.reward.schemas.RewardConfig``). ``adjudicator_on`` is pinned
  TRUE as an explicit accident guard: the historical
  ``no_adjudicator_configured`` state zeroed R_disclosure and biased training;
  the probe must not repeat it, and parity assertions require the training side
  to match.

Fail-closed semantics: missing cell coverage, an invalid task, incomplete
config pins, a missing owner receipt on any launchable path, or a non-empty
run root all REFUSE the packet/preflight - never a warning-and-continue.

Self-hash convention follows ``phase6/plan030_p5_validity_gate.py`` (single
level, canonical JSON, self-hash field blanked before computing; no hash
tower). The packet payload contains no timestamps, no absolute paths, and no
live worktree digests; the only pinned digests are content pins of frozen
inputs (the task manifest file and the frozen judge config binding).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import phase6.plan030_p5_contract as contract
from agentic_gov.schemas.task import CanonicalTask
from phase6.plan030_p5_validity_gate import (
    ValidityGateError,
    assert_pool_valid,
    canonical_json,
    evaluate_pool,
    sha256_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t2_probe_spec_evidence"
)

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T2-PROBE-SPEC-EVIDENCE"
PROGRAM = "plan030_p5_t2_probe_spec_v1"
PACKET_DOCUMENT_TYPE = "PLAN030_P5_T2_PROBE_REQUEST_PACKET"
PREFLIGHT_DOCUMENT_TYPE = "PLAN030_P5_T2_ZERO_CALL_PREFLIGHT"
RECEIPT_DOCUMENT_TYPE = (
    "ORCHESTRATOR_RECORDED_OWNER_P5_T2_PROBE_AUTHORIZATION_RECEIPT"
)
TEMPLATE_DOCUMENT_TYPE = "PLAN030_P5_T2_PROBE_OWNER_RECEIPT_TEMPLATE"
OWNER_SIGNATURE_NOT_PRESENT = "NOT_PRESENT_NOT_FORGED"

# Re-exported helpers (mypy strict: explicit export of imported names).
__all__ = [
    "ARM_LABEL",
    "CKPT720_IDENTITY",
    "DEFAULT_EVIDENCE_DIR",
    "DIFFICULTY_LEVELS",
    "EVIDENCE_ID",
    "JUDGE_CONFIG_PINS",
    "MIN_TASKS_PER_CELL_DEFAULT",
    "OWNER_SIGNATURE_NOT_PRESENT",
    "PACKET_DOCUMENT_TYPE",
    "PARITY_ASSERTIONS",
    "PREFLIGHT_DOCUMENT_TYPE",
    "PROGRAM",
    "RECEIPT_DOCUMENT_TYPE",
    "RUN_ROOT_PREFIX",
    "SAMPLING_CONFIG_PINS",
    "SCHEMA_VERSION",
    "SESSION_CAPACITY_EPISODES",
    "SUMMARY_AUDIT_TYPE",
    "TEMPLATE_DOCUMENT_TYPE",
    "K",
    "ManifestRow",
    "ProbeSpecError",
    "all_cells",
    "assert_coverage",
    "budget_projection",
    "build_probe_packet",
    "build_receipt_template",
    "canonical",
    "canonical_json",
    "cell_key",
    "evaluate_manifest",
    "file_sha256",
    "load_pilot_manifest",
    "sha256_bytes",
    "validate_owner_receipt",
    "verify_evidence",
    "write_evidence",
    "write_summary",
    "zero_call_preflight",
]

# ---------------------------------------------------------------------------
# Arm identity (hard constraint of the probe: pre-RL SFT checkpoint-720).
# ---------------------------------------------------------------------------

ARM_LABEL = "pre-RL-SFT-checkpoint-720"
CKPT720_IDENTITY = "pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720"
CKPT720_IDENTITY_SOURCES: tuple[str, ...] = (
    "phase6/plan030_p5_contract.py start_termination.grpo_start_checkpoint "
    "== 'pre-RL SFT ckpt720' (D-P5-OWNER-3: GRPO start = pre-RL SFT ckpt720, "
    "never C15-FWRP2)",
    "frozen S4-R2 era packet identity used as arm A of the sr5/sr6 K8 "
    "classification reports: phase6/cuda-packets/S4-R2-SR3-K16-S1-RECHECK and "
    "S4-R2-SR5-COMBINED-K8-PROBE pin 'pre-rl-sft:qwen3-4b:checkpoint-720:"
    "merged_4b_ckpt720'",
)
CKPT720_REMOTE_PATH_PINNED = False  # launcher binds the exact remote path at launch

K = int(contract.K_EPISODES)  # 8 (contract read-only)
MIN_TASKS_PER_CELL_DEFAULT = 15  # board B1: 12 cells x 15 ~= 150-180 pilot tasks

# ---------------------------------------------------------------------------
# Sampling pins (frozen from the sr6 c15rek8 K8 executor backend config).
# ---------------------------------------------------------------------------

SAMPLING_CONFIG_PINS: dict[str, Any] = {
    "agent_temperature": 1.0,
    "agent_top_p": 0.95,
    "agent_max_tokens": 1024,
    "simulator_temperature": 0.6,
    "simulator_top_p": 0.9,
    "simulator_max_tokens": 512,
    "max_turns": 15,
    "episode_concurrency": 8,
    "pass_criterion": "strict_success",
    "rollouts_per_task": K,
    "seed_strategy": "seeds_recorded_in_pair_never_consumed_by_backends",
    "sampling_claim": (
        "INDEPENDENT_K8_SAMPLE_ARM_A_CKPT720_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT"
    ),
    "sampling_pins_source": (
        "phase6/sr6_c15_rek8_executor.py frozen backend config (same K8 family "
        "as the precision evidence arm A); free_rollout_eval CLI defaults are "
        "NOT authoritative for the probe"
    ),
}

# ---------------------------------------------------------------------------
# Judge pins (frozen v3 reward binding + RewardConfig v3 adjudicator defaults).
# The historical no_adjudicator_configured accident zeroed R_disclosure; the
# probe pins adjudicator_on=True as a hard invariant and demands parity with
# the training side.
# ---------------------------------------------------------------------------

JUDGE_CONFIG_PINS: dict[str, Any] = {
    "reward_formula_version": "phase6_reward_v3_terminal_gated_outcome",
    "weights": {
        "R_complete": 0.65,
        "R_disclosure": 0.35,
        "R_escalate": 0.0,
        "P_turns": -0.10,
        "P_failed_calls": -0.10,
    },
    "terminal_matching": "exact_case_sensitive",
    "strict_success": (
        "state_and_terminal_and_complete_and_disclosure_no_hard_or_format_failure"
    ),
    "adjudicator_on": True,
    "adjudicator_model": "deepseek-v4-flash",
    "adjudicator_temperature": 0.0,
    "adjudicator_enable_thinking": False,
    "adjudicator_response_format": "json_object",
    "adjudicator_prompt_version": "adjudicator_prompt_v1",
    "premise_strategy": "per_assistant_message_max",
    "nli_stage": "frozen",
    "nli_threshold_version": "frozen_v2",
    "judge_config_sha256": (
        "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
    ),
    "judge_config_pins_source": (
        "v3 reward binding consumed by the historical arm-A K8 runs: "
        "phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence/c15rek8_0724_102800/"
        "classification_report.json config_sha256 (binding id "
        "sr5-final-prepared-pool-k8-v3-r1); adjudicator field defaults from "
        "agentic_gov.reward.schemas.RewardConfig (v3). The sha must be "
        "re-verified against the training-side binding before launch (parity "
        "assertion, fail-closed on mismatch)"
    ),
}

# Parity assertions: which fields must be identical between training side and
# eval side, and between arms (single-arm probe today; structure reserved for
# the T5 two-arm surface).
PARITY_ASSERTIONS: tuple[dict[str, str], ...] = (
    {
        "field": "sampling_config.agent_temperature",
        "must_match": "training_side_and_all_arms",
        "note": "eval-side rollout temperature must equal training-side rollout temperature",
    },
    {
        "field": "sampling_config.agent_top_p",
        "must_match": "training_side_and_all_arms",
        "note": "top_p must be pinned identically train/eval and across arms",
    },
    {
        "field": "sampling_config.agent_max_tokens",
        "must_match": "training_side_and_all_arms",
        "note": "max_tokens affects truncation and must not differ between sides",
    },
    {
        "field": "sampling_config.simulator_temperature",
        "must_match": "training_side_and_all_arms",
        "note": "simulator sampling must be identical train/eval and across arms",
    },
    {
        "field": "sampling_config.simulator_top_p",
        "must_match": "training_side_and_all_arms",
        "note": "simulator top_p must be pinned identically",
    },
    {
        "field": "sampling_config.simulator_max_tokens",
        "must_match": "training_side_and_all_arms",
        "note": "simulator max_tokens must be pinned identically",
    },
    {
        "field": "sampling_config.max_turns",
        "must_match": "training_side_and_all_arms",
        "note": "horizon cap must be identical train/eval and across arms",
    },
    {
        "field": "sampling_config.pass_criterion",
        "must_match": "training_side_and_all_arms",
        "note": "strict_success must be the same on both sides and both arms",
    },
    {
        "field": "sampling_config.rollouts_per_task",
        "must_match": "training_side_and_all_arms",
        "note": "K must be identical train/eval and across arms",
    },
    {
        "field": "sampling_config.seed_strategy",
        "must_match": "all_arms",
        "note": "seeds recorded but not consumed must be identical across arms (T5)",
    },
    {
        "field": "judge_config.reward_formula_version",
        "must_match": "training_side_and_all_arms",
        "note": "reward formula must be identical train/eval and across arms",
    },
    {
        "field": "judge_config.weights",
        "must_match": "training_side_and_all_arms",
        "note": "reward weights must be identical train/eval and across arms",
    },
    {
        "field": "judge_config.adjudicator_on",
        "must_match": "training_side_and_all_arms",
        "note": "ACCIDENT GUARD: historical no_adjudicator_configured zeroed "
        "R_disclosure; adjudicator_on must be true on both sides and both arms",
    },
    {
        "field": "judge_config.adjudicator_model",
        "must_match": "training_side_and_all_arms",
        "note": "adjudicator model must be identical train/eval and across arms",
    },
    {
        "field": "judge_config.adjudicator_temperature",
        "must_match": "training_side_and_all_arms",
        "note": "adjudicator temperature must be pinned identically",
    },
    {
        "field": "judge_config.adjudicator_prompt_version",
        "must_match": "training_side_and_all_arms",
        "note": "adjudicator prompt version must be pinned identically",
    },
    {
        "field": "judge_config.judge_config_sha256",
        "must_match": "training_side_and_all_arms",
        "note": "the frozen v3 binding sha must equal the training-side binding "
        "sha; mismatch fails closed at launch",
    },
)

# ---------------------------------------------------------------------------
# Budget projection (formula + declared caps; the preflight asserts the
# projection stays within the caps - fail-closed otherwise).
# ---------------------------------------------------------------------------

SESSION_CAPACITY_EPISODES = 6000  # matches board: T5 16,000 -> 2-3 sessions
DEFAULT_MAX_PROBE_EPISODES = 2000  # board pilot: ~1,200-1,500 episodes
DEFAULT_MAX_PROBE_SESSIONS = 1  # probe is a single session at this scale

RUN_ROOT_PREFIX = "PLAN030-P5-T2-PROBE-"

# ---------------------------------------------------------------------------
# Small helpers (same conventions as the P4/T5 preflight seam).
# ---------------------------------------------------------------------------


class ProbeSpecError(RuntimeError):
    """A frozen probe packet / receipt / preflight invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Repository-style canonical JSON bytes with one trailing newline."""

    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def file_sha256(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise ProbeSpecError(f"regular file required: {path}")
    return sha256_bytes(path.read_bytes())


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProbeSpecError(message)


def _json_object(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ProbeSpecError(f"{label} is not valid JSON: {path}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    assert isinstance(value, dict)
    return value


def _source_label(path: Path) -> str:
    """Repo-relative posix label; outside-repo inputs degrade to basename only.

    Absolute paths are live values and must never enter a hashed payload
    (Rule 7); a plain basename carries provenance without leaking the path.
    """

    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Pilot manifest loading (the other lane's task list; format contract below).
#
# JSONL, one row per line:
#   {"task": {<full CanonicalTask payload>}, "difficulty_level": "L1|L2|L3"}
#
# family_id is read from task.metadata.family_id and MUST be a non-empty
# string: the probe needs family clusters for the DEFF re-estimate and the
# pilot-family exclusion list (pilot families never enter the final holdout).
# ---------------------------------------------------------------------------

DIFFICULTY_LEVELS = ("L1", "L2", "L3")


@dataclass(frozen=True, slots=True)
class ManifestRow:
    """One pilot task row plus the packet-level fields it carries."""

    task_id: str
    task_type: str
    terminal: str
    cell: str
    difficulty_level: str
    family_id: str
    line_no: int
    row_sha256: str
    task: CanonicalTask

    def as_manifest_entry(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "terminal": self.terminal,
            "cell": self.cell,
            "difficulty_level": self.difficulty_level,
            "family_id": self.family_id,
        }


def cell_key(task_type: str, terminal: str) -> str:
    return f"{task_type}×{terminal}"


def all_cells() -> list[str]:
    return [
        cell_key(task_type, terminal)
        for task_type in contract.TASK_TYPES
        for terminal in contract.TERMINAL_ACTIONS
    ]


def load_pilot_manifest(path: Path) -> tuple[list[ManifestRow], dict[str, Any]]:
    """Load, structurally validate and pin a pilot manifest (fail-closed)."""

    _require(path.is_file() and not path.is_symlink(), f"pilot manifest missing: {path}")
    raw = path.read_bytes()
    source_sha256 = sha256_bytes(raw)
    rows: list[ManifestRow] = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise ProbeSpecError(f"blank pilot manifest row: line {line_no}")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProbeSpecError(f"invalid pilot manifest row: line {line_no}") from exc
        _require(isinstance(payload, dict), f"pilot manifest row must be an object: {line_no}")
        assert isinstance(payload, dict)
        task_payload = payload.get("task")
        _require(
            isinstance(task_payload, Mapping)
            and {"task_type", "db_init_state", "metadata"} <= set(task_payload),
            f"pilot manifest row {line_no}: 'task' must be a canonical task payload",
        )
        assert isinstance(task_payload, Mapping)
        task = CanonicalTask.model_validate(dict(task_payload))
        difficulty = payload.get("difficulty_level")
        _require(
            difficulty in DIFFICULTY_LEVELS,
            f"pilot manifest row {line_no}: difficulty_level must be L1/L2/L3",
        )
        family_id = task.metadata.family_id
        _require(
            isinstance(family_id, str) and bool(family_id),
            f"pilot manifest row {line_no}: metadata.family_id must be a non-empty "
            "string (family clustering + pilot-family exclusion depend on it)",
        )
        terminal = task.metadata.expected_terminal_action
        _require(
            isinstance(terminal, str) and terminal in contract.TERMINAL_ACTIONS,
            f"pilot manifest row {line_no}: invalid expected_terminal_action {terminal!r}",
        )
        assert isinstance(terminal, str)
        _require(
            task.task_type in contract.TASK_TYPES,
            f"pilot manifest row {line_no}: invalid task_type {task.task_type!r}",
        )
        rows.append(
            ManifestRow(
                task_id=task.task_id,
                task_type=str(task.task_type),
                terminal=terminal,
                cell=cell_key(str(task.task_type), terminal),
                difficulty_level=str(difficulty),
                family_id=str(family_id),
                line_no=line_no,
                row_sha256=sha256_bytes(line),
                task=task,
            )
        )

    ids = [row.task_id for row in rows]
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    _require(not duplicates, f"duplicate task_ids in pilot manifest: {duplicates}")

    entry_bytes = canonical([row.as_manifest_entry() for row in rows])
    return rows, {
        "source_label": _source_label(path),
        "source_sha256": source_sha256,
        "row_count": len(rows),
        "manifest_sha256": sha256_bytes(entry_bytes),
    }


def evaluate_manifest(rows: Sequence[ManifestRow]) -> dict[str, Any]:
    """Run the validity hard gate over every pilot task (fail-closed)."""

    # The pilot source is a lane-owned JSONL, not a committed file we can pin;
    # rows are evaluated as plain canonical tasks. The retirement-by-task_id
    # check still runs inside evaluate_task, so a task reusing a retired row's
    # identity is rejected (fresh pilot task_ids are required).
    report = evaluate_pool([row.task for row in rows])
    assert_pool_valid(report)
    summary = report.summary()
    return {
        "all_valid": True,
        "verdict_counts": summary["verdict_counts"],
        "by_reason": summary["by_reason"],
        "gate_id": "plan030_p5_validity_gate_v1",
    }


def _coverage(rows: Sequence[ManifestRow]) -> dict[str, int]:
    return dict(Counter(row.cell for row in rows))


def assert_coverage(rows: Sequence[ManifestRow], min_per_cell: int) -> dict[str, Any]:
    """Require every one of the 12 cells to hold >= min_per_cell tasks."""

    _require(min_per_cell >= 1, "min_per_cell must be >= 1")
    counts = _coverage(rows)
    missing = [
        cell
        for cell in all_cells()
        if counts.get(cell, 0) < min_per_cell
    ]
    if missing:
        raise ProbeSpecError(
            f"pilot manifest cell coverage FAIL-CLOSED: cells below min_per_cell="
            f"{min_per_cell}: {missing} (probe would blind-run these cells)"
        )
    return {"min_per_cell": min_per_cell, "cell_counts": counts, "all_12_covered": True}


def budget_projection(n_tasks: int, cell_counts: Mapping[str, int]) -> dict[str, Any]:
    """Episode / session projection formula (single-arm probe)."""

    episodes = n_tasks * K
    sessions = math.ceil(episodes / SESSION_CAPACITY_EPISODES)
    return {
        "episodes": episodes,
        "k": K,
        "arms": 1,
        "episodes_formula": "episodes = n_tasks x K (single-arm probe)",
        "n_tasks": n_tasks,
        "per_cell_episodes": {
            cell: count * K for cell, count in sorted(cell_counts.items())
        },
        "sessions_formula": "sessions = ceil(episodes / session_capacity_episodes)",
        "session_capacity_episodes": SESSION_CAPACITY_EPISODES,
        "sessions_estimated": sessions,
        "caps": {
            "max_episodes": DEFAULT_MAX_PROBE_EPISODES,
            "max_sessions": DEFAULT_MAX_PROBE_SESSIONS,
        },
        "within_caps": (
            episodes <= DEFAULT_MAX_PROBE_EPISODES and sessions <= DEFAULT_MAX_PROBE_SESSIONS
        ),
        "t5_episodes_reference": int(contract.T5_EPISODES),
        "t5_episodes_reference_note": (
            "T5 two-arm episode budget is contract-pinned (holdout x K x 2); the "
            "probe is a single arm and does not contribute to T5 episodes"
        ),
    }


# ---------------------------------------------------------------------------
# Packet construction
# ---------------------------------------------------------------------------

def build_probe_packet(
    tasks_path: Path,
    *,
    min_per_cell: int = MIN_TASKS_PER_CELL_DEFAULT,
    max_episodes: int = DEFAULT_MAX_PROBE_EPISODES,
    max_sessions: int = DEFAULT_MAX_PROBE_SESSIONS,
) -> dict[str, Any]:
    """Build the frozen probe-request packet, or raise ProbeSpecError."""

    rows, meta = load_pilot_manifest(tasks_path)
    validity = evaluate_manifest(rows)
    coverage = assert_coverage(rows, min_per_cell)
    budget = budget_projection(len(rows), coverage["cell_counts"])
    if not budget["within_caps"]:
        raise ProbeSpecError(
            f"budget projection outside declared caps: episodes={budget['episodes']} "
            f"> {max_episodes} or sessions={budget['sessions_estimated']} > {max_sessions}"
        )
    # Config pin completeness (fail-closed): every sampling/judge field must be
    # present with a non-null value, and the judge binding sha must be a sha256.
    _require(all(v is not None for v in SAMPLING_CONFIG_PINS.values()), "sampling pins incomplete")
    _require(all(v is not None for v in JUDGE_CONFIG_PINS.values()), "judge pins incomplete")
    _require(
        JUDGE_CONFIG_PINS["adjudicator_on"] is True,
        "adjudicator_on must be pinned True (historical R_disclosure=0 accident guard)",
    )
    _require(
        _is_sha256(JUDGE_CONFIG_PINS["judge_config_sha256"]),
        "judge_config_sha256 must be a sha256 hex digest",
    )

    pilot_family_ids = sorted({row.family_id for row in rows})

    packet_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "document_type": PACKET_DOCUMENT_TYPE,
        "program": PROGRAM,
        "status": "FROZEN_CPU_ONLY_NOT_RUN_OWNER_AUTHORIZATION_REQUIRED",
        "executed": False,
        "arm": {
            "label": ARM_LABEL,
            "checkpoint_identity": CKPT720_IDENTITY,
            "identity_sources": list(CKPT720_IDENTITY_SOURCES),
            "remote_path_pinned": CKPT720_REMOTE_PATH_PINNED,
            "remote_path_pin_note": (
                "the exact remote checkpoint path is a launcher-time binding, not a "
                "packet value (Rule 3: pin constraints, not live values)"
            ),
        },
        "k": K,
        "episodes": budget["episodes"],
        "budget_projection": budget,
        "sampling_config": dict(SAMPLING_CONFIG_PINS),
        "judge_config": dict(JUDGE_CONFIG_PINS),
        "parity_assertions": [dict(row) for row in PARITY_ASSERTIONS],
        "task_manifest": {
            "source": meta["source_label"],
            "source_sha256": meta["source_sha256"],
            "row_count": meta["row_count"],
            "manifest_sha256": meta["manifest_sha256"],
            "rows": [row.as_manifest_entry() for row in rows],
        },
        "validity": validity,
        "cell_coverage": coverage,
        "pilot_family": {
            "count": len(pilot_family_ids),
            "family_ids": pilot_family_ids,
            "never_enters_holdout": True,
            "note": (
                "pilot shapes difficulty and thereby the holdout; pilot families are "
                "excluded from the final holdout forever (family reuse = pollution)"
            ),
        },
        "run_root_constraint": {
            "prefix": RUN_ROOT_PREFIX,
            "directory_must_be_empty": True,
            "note": (
                "Rule 3: pin the CONSTRAINT (run-root prefix + empty directory), "
                "never the concrete run root / timestamp"
            ),
        },
        "owner_receipt": {
            "required": True,
            "sha256": None,
            "note": (
                "the receipt is a separate orchestrator-recorded owner authorization "
                "artifact bound to this packet; the packet never embeds or forges it"
            ),
        },
        "not_authorized": [
            "grpo",
            "training",
            "sft",
            "merge",
            "formal_eval",
            "checkpoint_promotion",
            "commit",
            "push",
            "provider_calls",
            "model_load",
            "k8_execution",
            "cuda",
        ],
        "authorization_boundary": {
            "execution_authorized": False,
            "cpu_only": True,
            "cuda": False,
            "k8_execution": False,
            "model_load": False,
            "provider_calls": False,
            "training": False,
            "sft": False,
            "grpo": False,
            "formal_eval": False,
            "task_generation": False,
        },
        "judge_parity_guard_note": (
            "historical accident: no_adjudicator_configured zeroed R_disclosure. "
            "This packet pins adjudicator_on=True and requires the training-side "
            "binding sha to match judge_config_sha256 before launch."
        ),
    }
    packet_core["packet_self_sha256"] = sha256_bytes(canonical(packet_core))
    return packet_core


# ---------------------------------------------------------------------------
# Owner receipt (template + validation; never forged).
# ---------------------------------------------------------------------------

def build_receipt_template(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Unsigned template documenting what an owner receipt must bind."""

    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": TEMPLATE_DOCUMENT_TYPE,
        "program": PROGRAM,
        "status": "TEMPLATE_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED",
        "execution_authorized": False,
        "probe_k8_authorized": False,
        "cuda_authorized": False,
        "authorizes": [],
        "packet_self_sha256": packet["packet_self_sha256"],
        "packet_document_type": PACKET_DOCUMENT_TYPE,
        "owner_signature": OWNER_SIGNATURE_NOT_PRESENT,
        "note": (
            "unsigned template: an orchestrator-recorded owner receipt must be a "
            "separate artifact with status OWNER_APPROVED_PROBE_K8_ONLY; this "
            "template is never usable as a receipt"
        ),
    }


def validate_owner_receipt(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    packet: Mapping[str, Any],
    template_path: Path,
) -> dict[str, Any]:
    """Validate a separate owner receipt bound to the frozen packet."""

    _require(
        receipt_path.resolve() != template_path.resolve(),
        "unsigned template cannot be used as owner receipt",
    )
    _require(file_sha256(receipt_path) == receipt_sha256, "owner receipt SHA mismatch")
    receipt = _json_object(receipt_path, "owner receipt")

    _require(
        receipt.get("document_type") == RECEIPT_DOCUMENT_TYPE,
        "owner receipt document type mismatch",
    )
    _require(
        receipt.get("status") == "OWNER_APPROVED_PROBE_K8_ONLY",
        "owner receipt is not owner-approved probe K8",
    )
    _require(receipt.get("execution_authorized") is True, "receipt execution not authorized")
    _require(receipt.get("probe_k8_authorized") is True, "probe K8 not authorized")
    _require(receipt.get("cuda_authorized") is True, "CUDA not authorized")
    _require(receipt.get("authorizes") == ["probe_k8_only"], "receipt scope drift")
    _require(
        receipt.get("packet_self_sha256") == packet["packet_self_sha256"],
        "receipt packet self-hash drift",
    )
    expected_packet_bytes = canonical(dict(packet))
    _require(
        receipt.get("packet_file_sha256") == sha256_bytes(expected_packet_bytes),
        "receipt packet file hash drift",
    )
    _require(
        isinstance(receipt.get("owner_decision_id"), str) and bool(receipt["owner_decision_id"]),
        "owner decision ID missing",
    )
    _require(
        receipt.get("decision_recorded_by") == "orchestrator",
        "receipt must be orchestrator-recorded",
    )
    _require(
        receipt.get("owner_signature") == OWNER_SIGNATURE_NOT_PRESENT,
        "owner signature must be explicitly absent, not forged",
    )
    _require("owner_signature_sha256" not in receipt, "owner signature hash must not be claimed")
    _require("timestamp" not in receipt, "owner-supplied timestamp must not be claimed")

    allowed_true = {"execution_authorized", "probe_k8_authorized", "cuda_authorized"}
    for key, value in receipt.items():
        if key.endswith("_authorized") and key not in allowed_true:
            _require(value is False, f"receipt forbidden authorization drift: {key}")
    for key in (
        "grpo_authorized",
        "training_authorized",
        "sft_authorized",
        "merge_authorized",
        "formal_eval_authorized",
        "checkpoint_promotion_authorized",
        "model_load_authorized",
        "provider_calls_authorized",
        "commit_authorized",
        "push_authorized",
    ):
        _require(receipt.get(key) is False, f"receipt forbidden authorization missing: {key}")

    binding = receipt.get("binding")
    _require(isinstance(binding, Mapping), "owner receipt binding missing")
    assert isinstance(binding, Mapping)
    manifest = packet["task_manifest"]
    expected_binding: dict[str, Any] = {
        "arm_checkpoint_identity": CKPT720_IDENTITY,
        "k": K,
        "episodes": packet["episodes"],
        "task_manifest_sha256": manifest["manifest_sha256"],
        "task_manifest_source_sha256": manifest["source_sha256"],
        "task_count": manifest["row_count"],
        "judge_config_sha256": JUDGE_CONFIG_PINS["judge_config_sha256"],
        "adjudicator_on": True,
        "pilot_family_count": packet["pilot_family"]["count"],
        "pilot_families_never_enter_holdout": True,
        "run_root_prefix": RUN_ROOT_PREFIX,
        "run_root_must_be_empty": True,
        "external_provider_call_budget": 0,
        "max_cuda_sessions": 1,
        "training": False,
        "formal_eval": False,
    }
    for key, value in expected_binding.items():
        _require(binding.get(key) == value, f"owner receipt binding drift: {key}")
    _require(
        isinstance(binding.get("probe_id"), str) and bool(binding["probe_id"]),
        "receipt probe_id missing",
    )
    _require(
        isinstance(binding.get("treatment_checkpoint_path"), str)
        and bool(binding["treatment_checkpoint_path"]),
        "receipt must bind the exact checkpoint path",
    )
    return {
        "status": "OWNER_RECEIPT_VALID_PROBE_K8_ONLY",
        "receipt_path": str(receipt_path),
        "receipt_sha256": receipt_sha256,
        "probe_k8_authorized": True,
        "cuda_authorized": True,
        "grpo_authorized": False,
        "training_authorized": False,
        "formal_eval_authorized": False,
        "model_load_authorized": False,
        "provider_calls_authorized": False,
        "decision_recorded_by": "orchestrator",
        "owner_signature": OWNER_SIGNATURE_NOT_PRESENT,
        "binding": dict(binding),
    }


# ---------------------------------------------------------------------------
# Zero-call preflight (CPU-only static checks; no GPU/model/provider touch).
# ---------------------------------------------------------------------------

def zero_call_preflight(
    *,
    tasks_path: Path,
    min_per_cell: int = MIN_TASKS_PER_CELL_DEFAULT,
    receipt_path: Path | None = None,
    receipt_sha256: str | None = None,
    run_root: Path | None = None,
    template_path: Path | None = None,
) -> dict[str, Any]:
    """All statically-decidable checks; any failure -> BLOCKED_FAIL_CLOSED."""

    blocker_codes: list[str] = []
    try:
        packet = build_probe_packet(tasks_path, min_per_cell=min_per_cell)
        packet_result: dict[str, Any] = {
            "status": "PACKET_BINDING_PASS",
            "packet_self_sha256": packet["packet_self_sha256"],
            "packet_file_sha256": sha256_bytes(canonical(packet)),
            "episodes": packet["episodes"],
            "sessions_estimated": packet["budget_projection"]["sessions_estimated"],
            "row_count": packet["task_manifest"]["row_count"],
        }
    except ProbeSpecError as exc:
        blocker_codes.append("PACKET_BUILD_BLOCKED")
        packet_result = {"status": "PACKET_BUILD_BLOCKED", "reason": str(exc)}

    if "PACKET_BUILD_BLOCKED" not in blocker_codes:
        assert packet_result.get("status") == "PACKET_BINDING_PASS"
        if not packet["cell_coverage"]["all_12_covered"]:
            blocker_codes.append("CELL_COVERAGE_INCOMPLETE")
        if not packet["budget_projection"]["within_caps"]:
            blocker_codes.append("BUDGET_OUTSIDE_DECLARED_CAPS")
        if not packet["validity"]["all_valid"]:
            blocker_codes.append("VALIDITY_GATE_FAILED")
        _require_pins_complete = all(
            v is not None for v in SAMPLING_CONFIG_PINS.values()
        ) and all(v is not None for v in JUDGE_CONFIG_PINS.values())
        if not _require_pins_complete:
            blocker_codes.append("CONFIG_PINS_INCOMPLETE")

    run_root_result: dict[str, Any] = {
        "constraint": {"prefix": RUN_ROOT_PREFIX, "directory_must_be_empty": True},
        "path_checked": None,
        "empty": None,
    }
    if run_root is not None:
        run_root = Path(run_root)
        if run_root.exists():
            entries = [p for p in run_root.iterdir() if p.name != "__pycache__"]
            run_root_result["path_checked"] = str(run_root)
            run_root_result["empty"] = not entries
            if entries:
                blocker_codes.append("RUN_ROOT_NOT_EMPTY")
        else:
            run_root_result["path_checked"] = str(run_root)
            run_root_result["empty"] = True  # absent directory is trivially empty

    receipt_result: dict[str, Any]
    if receipt_path is None or receipt_sha256 is None:
        receipt_result = {
            "status": "OWNER_RECEIPT_MISSING",
            "path": str(receipt_path) if receipt_path is not None else None,
            "note": (
                "probe is not authorized; any launchable path refuses until an "
                "orchestrator-recorded owner receipt binds this packet"
            ),
        }
        blocker_codes.append("OWNER_RECEIPT_NOT_MATERIALIZED")
    else:
        try:
            template = template_path or (DEFAULT_EVIDENCE_DIR / "probe_owner_receipt.template.json")
            receipt_result = validate_owner_receipt(
                receipt_path=Path(receipt_path),
                receipt_sha256=receipt_sha256,
                packet=packet,
                template_path=Path(template),
            )
        except ProbeSpecError as exc:
            receipt_result = {"status": "OWNER_RECEIPT_BLOCKED", "reason": str(exc)}
            blocker_codes.append("OWNER_RECEIPT_INVALID_OR_UNBOUND")

    blocker_codes = list(dict.fromkeys(blocker_codes))
    all_ready = not blocker_codes
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "document_type": PREFLIGHT_DOCUMENT_TYPE,
        "program": PROGRAM,
        "status": "READY_FOR_PROBE_LAUNCH" if all_ready else "BLOCKED_FAIL_CLOSED",
        "packet": packet_result,
        "coverage": (
            packet["cell_coverage"]
            if packet_result.get("status") == "PACKET_BINDING_PASS"
            else None
        ),
        "validity": (
            packet["validity"]
            if packet_result.get("status") == "PACKET_BINDING_PASS"
            else None
        ),
        "budget": (
            packet["budget_projection"]
            if packet_result.get("status") == "PACKET_BINDING_PASS"
            else None
        ),
        "config_pins": {
            "complete": (
                packet_result.get("status") == "PACKET_BINDING_PASS"
                and all(v is not None for v in SAMPLING_CONFIG_PINS.values())
                and all(v is not None for v in JUDGE_CONFIG_PINS.values())
            ),
            "adjudicator_on": JUDGE_CONFIG_PINS["adjudicator_on"],
            "judge_config_sha256": JUDGE_CONFIG_PINS["judge_config_sha256"],
        },
        "run_root": run_root_result,
        "pilot_family": (
            {
                "present": True,
                "count": len(packet["pilot_family"]["family_ids"]),
                "family_ids": packet["pilot_family"]["family_ids"],
                "never_enters_holdout": True,
            }
            if packet_result.get("status") == "PACKET_BINDING_PASS"
            else {"present": False}
        ),
        "receipt": receipt_result,
        "blocker_codes": blocker_codes,
        "cpu_only": True,
        "execution": {
            "started": False,
            "actual": False,
            "k8_executed": False,
            "model_loaded": False,
            "provider_calls": 0,
            "training": False,
            "formal_eval": False,
        },
        "launcher": {
            "status": "LAUNCHER_SPEC_READY_NO_EXECUTION" if all_ready else "LAUNCHER_BLOCKED",
            "command": None,
            "execution_started": False,
            "cuda_authorized": receipt_result.get("cuda_authorized", False) is True,
            "next_step": (
                "a separately reviewed probe launcher is required; this CPU seam "
                "never executes it"
            ),
        },
    }
    return report


# ---------------------------------------------------------------------------
# Evidence write / verify (Rule 7: byte-for-byte recompute; no live values).
# ---------------------------------------------------------------------------

EVIDENCE_FILES = (
    "probe_request_packet.json",
    "budget_projection.json",
    "zero_call_preflight.json",
    "probe_owner_receipt.template.json",
    "summary.json",
)

SUMMARY_AUDIT_TYPE = "P5_T2_PROBE_EVIDENCE"


def _summary_payload(evidence_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Deterministic summary over the CURRENT evidence-dir file set.

    The summary is written by both the probe-spec and the headroom module, so
    it must be a pure function of the files present; the self-hash payload
    contains no timestamps, no absolute paths, and no live worktree digests.
    """

    evidence_dir = Path(evidence_dir)
    files = sorted(
        path.name
        for path in evidence_dir.iterdir()
        if path.is_file() and path.name != "summary.json"
    )
    output_sha = {
        name: sha256_bytes((evidence_dir / name).read_bytes()) for name in files
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "audit_type": SUMMARY_AUDIT_TYPE,
        "files": files,
        "output_sha256": output_sha,
        "execution_authorized": False,
        "provider_calls": 0,
        "cuda": False,
        "model_load": False,
        "k8": False,
        "training": False,
        "note": (
            "single-level self-hash; payload contains no timestamps, no absolute "
            "paths, and no live worktree digests"
        ),
    }
    return payload, output_sha


def write_summary(evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    """(Re)write summary.json over the current evidence-dir file set."""

    evidence_dir = Path(evidence_dir)
    summary_without, _ = _summary_payload(evidence_dir)
    summary_payload = dict(summary_without)
    summary_payload["self_sha256"] = sha256_bytes(canonical_json(summary_without))
    path = evidence_dir / "summary.json"
    _write_bytes(path, canonical_json(summary_payload))
    return {
        "status": "PASS",
        "self_sha256": summary_payload["self_sha256"],
        "file_count": len(summary_without["files"]),
    }


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def write_evidence(
    *,
    tasks_path: Path,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    min_per_cell: int = MIN_TASKS_PER_CELL_DEFAULT,
) -> dict[str, Any]:
    """Deterministically write the probe-spec evidence (packet + preflight)."""

    packet = build_probe_packet(tasks_path, min_per_cell=min_per_cell)
    preflight = zero_call_preflight(tasks_path=Path(tasks_path), min_per_cell=min_per_cell)
    template = build_receipt_template(packet)
    budget = packet["budget_projection"]

    evidence_dir = Path(evidence_dir)
    for name, payload in (
        ("probe_request_packet.json", canonical(packet)),
        ("budget_projection.json", canonical(budget)),
        ("zero_call_preflight.json", canonical(preflight)),
        ("probe_owner_receipt.template.json", canonical(template)),
    ):
        _write_bytes(evidence_dir / name, payload)
    summary_without, _ = _summary_payload(evidence_dir)
    summary_payload = dict(summary_without)
    summary_payload["self_sha256"] = sha256_bytes(canonical_json(summary_without))
    summary_sha = _write_bytes(
        evidence_dir / "summary.json", canonical_json(summary_payload)
    )
    output_sha = {**summary_without["output_sha256"], "summary.json": summary_sha}
    return {
        "status": "PASS",
        "evidence_dir": str(evidence_dir),
        "packet_self_sha256": packet["packet_self_sha256"],
        "output_sha256": output_sha,
        "execution_authorized": False,
    }


def verify_evidence(
    *,
    tasks_path: Path,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    min_per_cell: int = MIN_TASKS_PER_CELL_DEFAULT,
) -> dict[str, Any]:
    """Rebuild every evidence artifact in memory and require byte identity."""

    packet = build_probe_packet(tasks_path, min_per_cell=min_per_cell)
    preflight = zero_call_preflight(tasks_path=Path(tasks_path), min_per_cell=min_per_cell)
    template = build_receipt_template(packet)
    budget = packet["budget_projection"]

    expected: dict[str, bytes] = {
        "probe_request_packet.json": canonical(packet),
        "budget_projection.json": canonical(budget),
        "zero_call_preflight.json": canonical(preflight),
        "probe_owner_receipt.template.json": canonical(template),
    }
    evidence_dir = Path(evidence_dir)
    for name, payload in expected.items():
        path = evidence_dir / name
        if not path.is_file() or path.read_bytes() != payload:
            raise ProbeSpecError(f"persisted probe-spec evidence drift: {path}")

    summary_without, _ = _summary_payload(evidence_dir)
    summary_payload = dict(summary_without)
    summary_payload["self_sha256"] = sha256_bytes(canonical_json(summary_without))
    expected_summary = canonical_json(summary_payload)
    summary_path = evidence_dir / "summary.json"
    if not summary_path.is_file() or summary_path.read_bytes() != expected_summary:
        raise ProbeSpecError(f"persisted probe-spec summary drift: {summary_path}")

    loaded = json.loads(expected_summary)
    claimed = loaded.get("self_sha256")
    without = dict(loaded)
    without.pop("self_sha256", None)
    if claimed != sha256_bytes(canonical_json(without)):
        raise ProbeSpecError("probe-spec summary self-hash drift")
    if loaded.get("execution_authorized") is not False:
        raise ProbeSpecError("probe-spec summary must declare execution_authorized=false")

    return {
        "status": "PASS",
        "evidence_dir": str(evidence_dir),
        "packet_self_sha256": packet["packet_self_sha256"],
        "file_count": len(expected),
        "execution_authorized": False,
    }


def _verify_self_hash(payload: Mapping[str, Any], field: str) -> None:
    claimed = payload.get(field)
    _require(isinstance(claimed, str) and bool(claimed), f"{field} missing")
    without = dict(payload)
    without.pop(field, None)
    _require(sha256_bytes(canonical(without)) == claimed, f"{field} drift")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5-T2 GPU-probe request packet + CPU-only preflight"
    )
    parser.add_argument(
        "command",
        choices=("build-packet", "preflight", "verify", "template", "write-evidence"),
    )
    parser.add_argument("--tasks", type=Path, required=True, help="pilot manifest JSONL")
    parser.add_argument("--min-per-cell", type=int, default=MIN_TASKS_PER_CELL_DEFAULT)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--owner-receipt", type=Path)
    parser.add_argument("--owner-receipt-sha256")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--out", type=Path, help="write the artifact to this path")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "build-packet":
            packet = build_probe_packet(args.tasks, min_per_cell=args.min_per_cell)
            _verify_self_hash(packet, "packet_self_sha256")
            out = args.out or (args.evidence_dir / "probe_request_packet.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(packet))
            result = {"status": "PASS", "path": str(out), "packet_self_sha256": packet["packet_self_sha256"]}
        elif args.command == "preflight":
            report = zero_call_preflight(
                tasks_path=args.tasks,
                min_per_cell=args.min_per_cell,
                receipt_path=args.owner_receipt,
                receipt_sha256=args.owner_receipt_sha256,
                run_root=args.run_root,
            )
            out = args.out or (args.evidence_dir / "zero_call_preflight.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(report))
            result = {
                "status": report["status"],
                "path": str(out),
                "blocker_codes": report["blocker_codes"],
            }
        if args.command == "write-evidence":
            result = write_evidence(
                tasks_path=args.tasks,
                evidence_dir=args.evidence_dir,
                min_per_cell=args.min_per_cell,
            )
            result = {**result, "status": "PASS"}
        elif args.command == "verify":
            result = verify_evidence(tasks_path=args.tasks, evidence_dir=args.evidence_dir)
        else:  # template
            packet = build_probe_packet(args.tasks, min_per_cell=args.min_per_cell)
            template = build_receipt_template(packet)
            out = args.out or (args.evidence_dir / "probe_owner_receipt.template.json")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(canonical(template))
            result = {"status": "PASS", "path": str(out)}
    except (ProbeSpecError, ValidityGateError) as exc:
        print(f"P5_T2_PROBE_SPEC_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
