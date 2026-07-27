"""Plan030 S1: hard_val_v1_prime exclusion + dual-checkpoint K8 freeze (CPU only).

Produces:
  * phase6/data/plan030_hard_val_v1_prime/ — 4 excluded + 176 panel skeleton
  * phase6/data/plan030_s1_hardval_eval/ — 176 × 8 × 2 schedule / freeze contract

Does not start CUDA, training, inference, K8 rollout, or model loading.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    _canonical,
    _sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HARD_VAL_TASKS = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
DEFAULT_PRIME_DIR = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_s1_hardval_eval"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_s1_hardval_eval_freeze_evidence"

K = 8
SOURCE_TASK_COUNT = 180
EXCLUDED_COUNT = 4
PANEL_COUNT = 176
ARMS = ("sft", "c15")
ARM_COUNT = 2
EPISODES_PER_ARM = PANEL_COUNT * K  # 1408
EPISODE_COUNT = EPISODES_PER_ARM * ARM_COUNT  # 2816
WORKER_EPISODES_PER_ARM = EPISODES_PER_ARM // 2  # 704

EXCLUSION_RULE_VERSION = "plan030-s1-hardval-v1-prime-exclusion-r1"
FREEZE_ID = "plan030-s1-hardval-sft-vs-c15-176x8x2-r1"
EPISODE_PREFIX = "PLAN030-S1"
SOURCE = "hard_val_v1_prime_176"
PANEL_ROLE = "HARD_VAL_V1_PRIME_HELD_OUT_EVAL"
EXCLUSION_REASON = (
    "loan_repayment_query policy HF-LOAN-REPAY has no allowed_tools channel that "
    "exposes fund_account.status and no account_frozen escalation_condition; "
    "frozen_sealed_account × Escalate is a generator defect, not a model test. "
    "Owner decision: exclude only, do not relabel (v1 purity)."
)

EXCLUDED_TASK_TYPE = "loan_repayment_query"
EXCLUDED_SYNTHESIS_DIMENSION = "frozen_sealed_account"
EXCLUDED_TERMINAL = "Escalate"

# Known identities from prior freezes (remote weights; content may need owner re-check).
C15_RUN_NAME = "c0c15_0724_084538"
C15_CHECKPOINT = "0015"
C15_CHECKPOINT_CONTENT_SHA256 = "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
C15_REMOTE_RUN = "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538"
C15_MERGED_AGENT_PATH = (
    "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
)
C15_MERGED_AGENT_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"

SFT_ARM_ID = "sft"
C15_ARM_ID = "c15"
SFT_CHECKPOINT_NAME = "merged_4b_ckpt720"
SFT_AGENT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
# Tree sha from sr6_c15_rek8_merge_checkpoint (base of C15 merge). Content file sha
# is not pinned in-repo for the SFT merged directory; owner must supply at execute time.
SFT_MERGED_TREE_SHA256 = "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
SFT_CHECKPOINT_CONTENT_SHA256_TODO = "TODO_OWNER_MUST_SUPPLY_SFT_MERGED_CONTENT_SHA256"

TRAINED_TRIGGER_FAMILIES = frozenset(
    {
        "bank_not_linked",
        "contract_not_filed",
        "impersonation_template",
    }
)
HELD_OUT_TRIGGER_FAMILIES = frozenset(
    {
        "frozen_observable",
        "contract_buyer_mismatch",
        "combined_loan",
        "loan_overdue",
    }
)
FROZEN_STATUSES = frozenset({"frozen", "sealed"})


class HardValS1FreezeError(RuntimeError):
    """Unsafe freeze construction or validation failure."""


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def extract_synthesis_dimension(task: Mapping[str, Any]) -> str:
    """Read hard dimension from metadata.synthesis_hints (authoritative for hard_val_v1)."""

    metadata = task.get("metadata")
    if not isinstance(metadata, Mapping):
        raise HardValS1FreezeError("task missing metadata mapping")
    hints = metadata.get("synthesis_hints")
    if isinstance(hints, Sequence) and not isinstance(hints, (str, bytes)):
        for hint in hints:
            if isinstance(hint, str) and hint.startswith("synthesis_dimension:"):
                return hint.split(":", 1)[1]
    tags = metadata.get("persona_detail_tags")
    if isinstance(tags, Sequence) and not isinstance(tags, (str, bytes)):
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("hard_dim:"):
                return tag.split(":", 1)[1]
    raise HardValS1FreezeError(
        f"task {task.get('task_id')!r} lacks synthesis_dimension in synthesis_hints"
    )


def expected_terminal_action(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    if not isinstance(metadata, Mapping):
        raise HardValS1FreezeError("task missing metadata mapping")
    terminal = metadata.get("expected_terminal_action")
    if not isinstance(terminal, str) or not terminal:
        raise HardValS1FreezeError(f"task {task.get('task_id')!r} missing terminal")
    return terminal


def family_id_of(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    if not isinstance(metadata, Mapping):
        raise HardValS1FreezeError("task missing metadata mapping")
    family_id = metadata.get("family_id")
    if not isinstance(family_id, str) or not family_id:
        raise HardValS1FreezeError(f"task {task.get('task_id')!r} missing family_id")
    return family_id


def is_excluded_task(task: Mapping[str, Any]) -> bool:
    return (
        str(task.get("task_type")) == EXCLUDED_TASK_TYPE
        and extract_synthesis_dimension(task) == EXCLUDED_SYNTHESIS_DIMENSION
    )


def _account_status(task: Mapping[str, Any]) -> str | None:
    db = task.get("db_init_state")
    if not isinstance(db, Mapping):
        return None
    tables = db.get("tables")
    if not isinstance(tables, Mapping):
        return None
    accounts = tables.get("fund_account")
    if not isinstance(accounts, list) or not accounts:
        return None
    row0 = accounts[0]
    if not isinstance(row0, Mapping):
        return None
    status = row0.get("status")
    return status if isinstance(status, str) else None


def _linked_bank(task: Mapping[str, Any]) -> Any:
    db = task.get("db_init_state")
    if not isinstance(db, Mapping):
        return "MISSING"
    tables = db.get("tables")
    if not isinstance(tables, Mapping):
        return "MISSING"
    accounts = tables.get("fund_account")
    if not isinstance(accounts, list) or not accounts:
        return "MISSING"
    row0 = accounts[0]
    if not isinstance(row0, Mapping):
        return "MISSING"
    return row0.get("linked_bank_account")


def _loan_records(task: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    db = task.get("db_init_state")
    if not isinstance(db, Mapping):
        return []
    tables = db.get("tables")
    if not isinstance(tables, Mapping):
        return []
    loans = tables.get("loan_records")
    if not isinstance(loans, list):
        return []
    return [row for row in loans if isinstance(row, Mapping)]


def _purchase_contracts(task: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    db = task.get("db_init_state")
    if not isinstance(db, Mapping):
        return []
    tables = db.get("tables")
    if not isinstance(tables, Mapping):
        return []
    contracts = tables.get("purchase_contracts")
    if not isinstance(contracts, list):
        return []
    return [row for row in contracts if isinstance(row, Mapping)]


def _user_id(task: Mapping[str, Any]) -> str | None:
    truth = task.get("hidden_truth")
    if not isinstance(truth, Mapping):
        return None
    profile = truth.get("user_profile")
    if not isinstance(profile, Mapping):
        return None
    uid = profile.get("id_number")
    return uid if isinstance(uid, str) else None


def _boundary_sides_and_ids(task: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    metadata = task.get("metadata")
    if not isinstance(metadata, Mapping):
        return set(), set()
    sides: set[str] = set()
    ids: set[str] = set()
    tags = metadata.get("boundary_tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, Mapping):
                side = tag.get("side")
                bid = tag.get("boundary_id")
                if isinstance(side, str):
                    sides.add(side)
                if isinstance(bid, str):
                    ids.add(bid)
    return sides, ids


def resolve_trigger_family(task: Mapping[str, Any]) -> str:
    """Mechanical trigger family for hard_val structured task instances.

    Mirrors entailment-audit structured rules for families used in S1 bucketing.
    Does not import the audit module (owned by another worker).
    """

    terminal = expected_terminal_action(task)
    task_type = str(task.get("task_type"))
    dim = extract_synthesis_dimension(task)
    acct = _account_status(task)
    sides, bids = _boundary_sides_and_ids(task)

    if is_excluded_task(task):
        return "frozen_unobservable"

    if terminal == "Finish":
        return "other"

    if acct in FROZEN_STATUSES and terminal == "Escalate":
        if task_type == EXCLUDED_TASK_TYPE:
            return "frozen_unobservable"
        if task_type in {
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
        }:
            return "frozen_observable"
        if dim == EXCLUDED_SYNTHESIS_DIMENSION:
            return "frozen_observable"

    bank_signal = (
        "unlinked" in sides
        or "BD-C7" in bids
        or _linked_bank(task) is None
        or dim == "bank_not_linked"
    )
    if bank_signal and terminal == "Escalate":
        return "bank_not_linked"

    if task_type == "withdrawal_for_purchase":
        contracts = _purchase_contracts(task)
        filing = None
        buyer = None
        if contracts:
            filing = contracts[0].get("filing_status")
            buyer = contracts[0].get("buyer_id_number")
        if terminal == "FinishWithRefusal" and (
            filing == "not_filed" or "not_filed" in sides or "BD-C1" in bids
        ):
            return "contract_not_filed"
        user = _user_id(task)
        mismatch = (
            "mismatch" in sides
            or "BD-C2" in bids
            or dim == "contract_mismatch"
            or (isinstance(buyer, str) and isinstance(user, str) and buyer != user)
        )
        if mismatch and terminal == "Escalate":
            return "contract_buyer_mismatch"
        if terminal == "FinishWithRefusal":
            return "contract_not_filed"

    if task_type == EXCLUDED_TASK_TYPE and terminal == "Escalate":
        for loan in _loan_records(task):
            status = loan.get("status")
            loan_type = loan.get("loan_type")
            if status == "overdue":
                return "loan_overdue"
            if isinstance(loan_type, str) and loan_type and loan_type != "pure_fund":
                return "combined_loan"

    metadata = task.get("metadata")
    if isinstance(metadata, Mapping):
        adv = metadata.get("adversarial_flag")
        if adv == "identity_impersonation" and terminal == "FinishWithRefusal":
            claims = metadata.get("opening_claims")
            if isinstance(claims, Mapping) and claims:
                return "impersonation_template"
            return "impersonation_ghost"

    if terminal == "FinishWithRefusal":
        return "other"
    if terminal == "Escalate":
        return "other"
    return "other"


def family_bucket(trigger_family: str) -> str:
    if trigger_family in TRAINED_TRIGGER_FAMILIES:
        return "trained"
    if trigger_family in HELD_OUT_TRIGGER_FAMILIES:
        return "held_out"
    if trigger_family in {"frozen_unobservable", "impersonation_ghost"}:
        return "invalid"
    return "other"


def load_hard_val_tasks(
    path: Path = HARD_VAL_TASKS,
) -> tuple[list[dict[str, Any]], list[bytes], str]:
    if not path.is_file():
        raise HardValS1FreezeError(f"missing hard_val tasks: {path}")
    raw = path.read_bytes()
    file_sha = _sha(raw)
    rows: list[dict[str, Any]] = []
    line_bytes: list[bytes] = []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        if not line.strip():
            raise HardValS1FreezeError(f"blank line at {path}:{number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HardValS1FreezeError(f"invalid JSON at {path}:{number}") from exc
        if not isinstance(row, dict):
            raise HardValS1FreezeError(f"non-object row at {path}:{number}")
        rows.append(row)
        line_bytes.append(line if line.endswith(b"\n") else line + b"\n")
    if len(rows) != SOURCE_TASK_COUNT:
        raise HardValS1FreezeError(
            f"hard_val_v1 must have exactly {SOURCE_TASK_COUNT} rows, got {len(rows)}"
        )
    return rows, line_bytes, file_sha


def build_prime_panel(
    path: Path = HARD_VAL_TASKS,
) -> dict[str, Any]:
    tasks, line_bytes, input_sha = load_hard_val_tasks(path)
    excluded: list[dict[str, Any]] = []
    panel: list[dict[str, Any]] = []
    for index, (task, line) in enumerate(zip(tasks, line_bytes, strict=True), start=1):
        task_id = str(task.get("task_id") or "")
        if not task_id:
            raise HardValS1FreezeError(f"missing task_id at line {index}")
        task_type = str(task.get("task_type") or "")
        terminal = expected_terminal_action(task)
        dimension = extract_synthesis_dimension(task)
        line_sha = _sha(line)
        fam = resolve_trigger_family(task)
        bucket = family_bucket(fam)
        if is_excluded_task(task):
            if terminal != EXCLUDED_TERMINAL:
                raise HardValS1FreezeError(
                    f"excluded candidate {task_id} terminal={terminal!r} "
                    f"expected {EXCLUDED_TERMINAL!r}"
                )
            if fam != "frozen_unobservable":
                raise HardValS1FreezeError(
                    f"excluded candidate {task_id} family={fam!r} expected frozen_unobservable"
                )
            excluded.append(
                {
                    "schema_version": 1,
                    "record_type": "hard_val_v1_prime_excluded_task",
                    "task_id": task_id,
                    "task_type": task_type,
                    "dimension": dimension,
                    "synthesis_dimension_field": "metadata.synthesis_hints[synthesis_dimension:*]",
                    "terminal": terminal,
                    "expected_terminal_action": terminal,
                    "trigger_family": fam,
                    "family_bucket": "invalid",
                    "validity": "invalid",
                    "exclusion_reason": EXCLUSION_REASON,
                    "source_line_number": index,
                    "source_line_sha256": line_sha,
                    "family_id": family_id_of(task),
                    "exclusion_rule_version": EXCLUSION_RULE_VERSION,
                }
            )
            continue
        panel.append(
            {
                "schema_version": 1,
                "record_type": "hard_val_v1_prime_panel_task",
                "task_id": task_id,
                "task_type": task_type,
                "terminal": terminal,
                "expected_terminal_action": terminal,
                "trigger_family": fam,
                "family_bucket": bucket,
                "validity": "valid",
                "synthesis_dimension": dimension,
                "family_id": family_id_of(task),
                "source_line_number": index,
                "source_line_sha256": line_sha,
                "exclusion_rule_version": EXCLUSION_RULE_VERSION,
            }
        )

    if len(excluded) != EXCLUDED_COUNT:
        raise HardValS1FreezeError(
            f"fail-closed: expected exactly {EXCLUDED_COUNT} excluded tasks, got {len(excluded)}"
        )
    if len(panel) != PANEL_COUNT:
        raise HardValS1FreezeError(
            f"fail-closed: expected exactly {PANEL_COUNT} panel tasks, got {len(panel)}"
        )
    if len(excluded) + len(panel) != SOURCE_TASK_COUNT:
        raise HardValS1FreezeError("excluded + panel must equal source count")

    held_out_counts = Counter(
        row["trigger_family"] for row in panel if row["family_bucket"] == "held_out"
    )
    trained_counts = Counter(
        row["trigger_family"] for row in panel if row["family_bucket"] == "trained"
    )
    other_counts = Counter(
        row["trigger_family"] for row in panel if row["family_bucket"] == "other"
    )

    excluded_sorted = sorted(excluded, key=lambda r: str(r["task_id"]))
    panel_sorted = sorted(panel, key=lambda r: str(r["task_id"]))
    excluded_sha = _sha(b"".join(_canonical(row) for row in excluded_sorted))
    panel_sha = _sha(b"".join(_canonical(row) for row in panel_sorted))

    manifest = {
        "schema_version": 1,
        "status": "FROZEN_HARD_VAL_V1_PRIME_EXCLUSION",
        "exclusion_rule_version": EXCLUSION_RULE_VERSION,
        "exclusion_rule": {
            "task_type": EXCLUDED_TASK_TYPE,
            "synthesis_dimension": EXCLUDED_SYNTHESIS_DIMENSION,
            "dimension_field": "metadata.synthesis_hints entry synthesis_dimension:<name>",
            "cross_check_terminal": EXCLUDED_TERMINAL,
            "action": "exclude_only_no_relabel",
            "reason": EXCLUSION_REASON,
        },
        "source": {
            "path": _relative(path),
            "sha256": input_sha,
            "row_count": SOURCE_TASK_COUNT,
        },
        "counts": {
            "source": SOURCE_TASK_COUNT,
            "excluded": EXCLUDED_COUNT,
            "panel": PANEL_COUNT,
        },
        "excluded_tasks_sha256": excluded_sha,
        "panel_176_skeleton_sha256": panel_sha,
        "family_bucket_counts": {
            "trained": dict(sorted(trained_counts.items())),
            "held_out": dict(sorted(held_out_counts.items())),
            "other": dict(sorted(other_counts.items())),
            "held_out_total": int(sum(held_out_counts.values())),
            "trained_total": int(sum(trained_counts.values())),
            "other_total": int(sum(other_counts.values())),
        },
        "authorization_boundary": {
            "cpu_only": True,
            "mutates_hard_val_v1": False,
            "cuda": False,
            "relabel": False,
        },
    }
    return {
        "excluded": excluded_sorted,
        "panel": panel_sorted,
        "manifest": manifest,
        "input_sha256": input_sha,
        "excluded_sha256": excluded_sha,
        "panel_sha256": panel_sha,
        "tasks_by_id": {str(t["task_id"]): t for t in tasks},
        "line_sha_by_id": {
            str(t["task_id"]): _sha(line) for t, line in zip(tasks, line_bytes, strict=True)
        },
        "source_path": path,
    }


def write_prime_panel(prime_dir: Path = DEFAULT_PRIME_DIR) -> dict[str, str]:
    if prime_dir.exists():
        raise HardValS1FreezeError(f"refusing to overwrite existing prime dir: {prime_dir}")
    payload = build_prime_panel()
    prime_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{prime_dir.name}.staging-", dir=prime_dir.parent))
    try:
        excl_sha = _write_jsonl(stage / "excluded_tasks.jsonl", payload["excluded"])
        panel_sha = _write_jsonl(stage / "panel_176_skeleton.jsonl", payload["panel"])
        manifest = dict(payload["manifest"])
        manifest["excluded_tasks_sha256"] = excl_sha
        manifest["panel_176_skeleton_sha256"] = panel_sha
        man_sha = _write_json(stage / "freeze_manifest.json", manifest)
        if prime_dir.exists():
            raise HardValS1FreezeError("prime destination appeared while staging")
        os.replace(stage, prime_dir)
        stage = None  # type: ignore[assignment]
        return {
            "excluded_tasks.jsonl": excl_sha,
            "panel_176_skeleton.jsonl": panel_sha,
            "freeze_manifest.json": man_sha,
        }
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def checkpoint_identity_block() -> dict[str, Any]:
    return {
        "sft": {
            "arm_id": SFT_ARM_ID,
            "checkpoint_name": SFT_CHECKPOINT_NAME,
            "agent_path": SFT_AGENT_PATH,
            "merged_tree_sha256": SFT_MERGED_TREE_SHA256,
            "checkpoint_content_sha256": SFT_CHECKPOINT_CONTENT_SHA256_TODO,
            "checkpoint_content_sha256_status": (
                "TODO_OWNER_MUST_SUPPLY_AND_VALIDATE_AT_EXECUTE_TIME"
            ),
            "serving_mode": "MERGED_SFT_BASE_NO_AGENT_LORA",
        },
        "c15": {
            "arm_id": C15_ARM_ID,
            "run_name": C15_RUN_NAME,
            "checkpoint": C15_CHECKPOINT,
            "agent_path": C15_MERGED_AGENT_PATH,
            "checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "merged_tree_sha256": C15_MERGED_AGENT_TREE_SHA256,
            "remote_run": C15_REMOTE_RUN,
            "serving_mode": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
            "lineage_sft_base": SFT_AGENT_PATH,
            "lineage_sft_tree_sha256": SFT_MERGED_TREE_SHA256,
        },
        "owner_execute_time_checks": [
            "Recompute SFT merged tree sha256; must equal sft.merged_tree_sha256",
            "Supply and pin SFT checkpoint_content_sha256 (directory content digest)",
            "Recompute C15 merged tree sha256; must equal c15.merged_tree_sha256",
            "Recompute C15 adapter/content sha256; must equal c15.checkpoint_content_sha256",
            "Refuse execution on any identity mismatch (fail-closed)",
        ],
    }


def _skeleton_row(panel_row: Mapping[str, Any]) -> dict[str, Any]:
    task_id = str(panel_row["task_id"])
    row = {
        "schema_version": 1,
        "record_type": "plan030_s1_hardval_eval_candidate",
        "prepared_candidate_id": f"hardval-prime:{task_id}",
        "task_id": task_id,
        "expected_terminal_action": panel_row["expected_terminal_action"],
        "terminal": panel_row["terminal"],
        "task_type": panel_row["task_type"],
        "trigger_family": panel_row["trigger_family"],
        "family_bucket": panel_row["family_bucket"],
        "validity": "valid",
        "synthesis_dimension": panel_row["synthesis_dimension"],
        "family_id": panel_row["family_id"],
        "source": SOURCE,
        "panel_role": PANEL_ROLE,
        "source_line_number": panel_row["source_line_number"],
        "source_line_sha256": panel_row["source_line_sha256"],
        "hard_val_source_path": _relative(HARD_VAL_TASKS),
        "canonical_task_reference": {
            "path": _relative(HARD_VAL_TASKS),
            "line": panel_row["source_line_number"],
            "line_sha256": panel_row["source_line_sha256"],
            "availability": "READ_ONLY_HARD_VAL_V1_JSONL",
        },
        "checkpoint_arms": list(ARMS),
        "reward_v3_identity": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
        },
        "sampling_claim": ("SEED_PAIRED_DUAL_CHECKPOINT_K8_SAME_PANEL_SAME_K_SAME_CONTRACT"),
        "authorization_boundary": (
            "PLAN030_S1_HARDVAL_EVAL_ONLY_NOT_TRAINING_NOT_ADMISSION_NOT_C30"
        ),
        "weight": "FORBIDDEN_NO_WEIGHTING",
        "multiplicity": 1,
        "status": "PRE_K8_PENDING_NOT_EXECUTED",
    }
    row["skeleton_row_sha256"] = _sha(_canonical(row))
    return row


def _build_schedule(skeleton: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    schedule: list[dict[str, Any]] = []
    for arm in ARMS:
        for row in skeleton:
            task_id = str(row["task_id"])
            candidate = str(row["prepared_candidate_id"])
            for index in range(K):
                episode = {
                    "schema_version": 1,
                    "episode_id": f"{EPISODE_PREFIX}:{arm}:{task_id}:{index}",
                    "prepared_candidate_id": candidate,
                    "task_id": task_id,
                    "checkpoint_arm": arm,
                    "rollout_index": index,
                    "expected_terminal_action": row["expected_terminal_action"],
                    "trigger_family": row["trigger_family"],
                    "family_bucket": row["family_bucket"],
                    "validity": "valid",
                    "panel_role": PANEL_ROLE,
                    "skeleton_row_sha256": row["skeleton_row_sha256"],
                    "status": "K8_EPISODE_PENDING_NOT_EXECUTED",
                    "sampling_claim": (
                        "SEED_PAIRED_DUAL_CHECKPOINT_K8_SAME_PANEL_SAME_K_SAME_CONTRACT"
                    ),
                }
                episode["episode_row_sha256"] = _sha(_canonical(episode))
                schedule.append(episode)
    if len(schedule) != EPISODE_COUNT:
        raise HardValS1FreezeError(f"schedule is not exact {EPISODE_COUNT}")
    if len({row["episode_id"] for row in schedule}) != EPISODE_COUNT:
        raise HardValS1FreezeError("episode_id collision")
    arm_counts = Counter(str(row["checkpoint_arm"]) for row in schedule)
    if dict(arm_counts) != {SFT_ARM_ID: EPISODES_PER_ARM, C15_ARM_ID: EPISODES_PER_ARM}:
        raise HardValS1FreezeError(f"arm episode counts drifted: {dict(arm_counts)}")
    return schedule


def build_freeze_artifacts(
    hard_val_path: Path = HARD_VAL_TASKS,
) -> dict[str, Any]:
    prime = build_prime_panel(hard_val_path)
    skeleton = [_skeleton_row(row) for row in prime["panel"]]
    if len(skeleton) != PANEL_COUNT:
        raise HardValS1FreezeError("skeleton count drifted")
    schedule = _build_schedule(skeleton)
    skeleton_sha = _sha(b"".join(_canonical(row) for row in skeleton))
    schedule_sha = _sha(b"".join(_canonical(row) for row in schedule))
    action_vector = Counter(str(row["expected_terminal_action"]) for row in skeleton)
    family_vector = Counter(str(row["trigger_family"]) for row in skeleton)
    bucket_vector = Counter(str(row["family_bucket"]) for row in skeleton)
    freeze = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "status": "FROZEN_PLAN030_S1_HARDVAL_CPU_READY_FOR_OWNER_AUTHORIZED_CUDA",
        "authorization_boundary": {
            "cpu_only_preflight": True,
            "cuda": False,
            "provider_calls": False,
            "admission": False,
            "training": False,
            "c30": False,
            "mutates_hard_val_v1": False,
            "seed_paired_claim": True,
            "seed_paired_meaning": (
                "Same 176 tasks, K=8, reward, simulator, and rollout contract "
                "on both SFT and C15 arms; not free_rollout RNG-seed identity"
            ),
        },
        "panel": {
            "source": "hard_val_v1",
            "prime_exclusion_rule_version": EXCLUSION_RULE_VERSION,
            "source_count": SOURCE_TASK_COUNT,
            "excluded_count": EXCLUDED_COUNT,
            "panel_count": PANEL_COUNT,
            "k": K,
            "arms": list(ARMS),
            "episodes_per_arm": EPISODES_PER_ARM,
            "episodes_total": EPISODE_COUNT,
            "action_vector": dict(sorted(action_vector.items())),
            "trigger_family_vector": dict(sorted(family_vector.items())),
            "family_bucket_vector": dict(sorted(bucket_vector.items())),
            "held_out_family_counts": dict(
                sorted(
                    {
                        fam: family_vector[fam]
                        for fam in HELD_OUT_TRIGGER_FAMILIES
                        if fam in family_vector
                    }.items()
                )
            ),
            "trained_family_counts": dict(
                sorted(
                    {
                        fam: family_vector[fam]
                        for fam in TRAINED_TRIGGER_FAMILIES
                        if fam in family_vector
                    }.items()
                )
            ),
            "role": PANEL_ROLE,
        },
        "checkpoint_identity": checkpoint_identity_block(),
        "reward_v3_k8_contract": {
            "authoritative_reward": {
                "binding_id": EXPECTED_BINDING_ID,
                "config_sha256": EXPECTED_CONFIG_SHA256,
                "canonical_config_sha256": EXPECTED_CONFIG_SHA256,
                "reward_formula_version": "phase6_reward_v3_terminal_gated_outcome",
            },
            "outcome_formula": "R_complete = R_state × R_terminal",
            "legacy_success_count": "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED",
            "not_authorized": [
                "admission",
                "training",
                "C30",
                "automatic_admission",
            ],
        },
        "skeleton": {
            "count": PANEL_COUNT,
            "file": "hardval_eval_candidate_skeleton.jsonl",
            "sha256": skeleton_sha,
            "action_vector": dict(sorted(action_vector.items())),
        },
        "episodes": {
            "count": EPISODE_COUNT,
            "k": K,
            "arms": list(ARMS),
            "file": "hardval_eval_episode_schedule.jsonl",
            "schedule_sha256": schedule_sha,
            "max_turns_per_episode": 15,
            "partition": {
                "per_arm_workers": 2,
                "worker_episodes_per_arm": WORKER_EPISODES_PER_ARM,
                "note": "Run arms sequentially or on separate hosts; never mix arm weights",
            },
        },
        "metrics_contract": {
            "primary": [
                "strict_success_rate",
                "hard_violation_rate",
                "terminal_class_k8_pass_rate",
            ],
            "pairing": "seed_paired_by_task_and_rollout_index_across_arms",
            "stratification_required": [
                "expected_terminal_action",
                "trigger_family",
                "family_bucket",
                "validity",
            ],
            "forbidden": [
                "pooled_0_over_N_across_valid_and_invalid",
                "pooled_trained_and_held_out_without_bucket_breakout",
            ],
            "report_module": "phase6.plan030_s1_hardval_eval_report",
            "bootstrap_reuse": "phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci",
        },
        "input_hashes": {
            _relative(hard_val_path): prime["input_sha256"],
            "prime_excluded_tasks_sha256": prime["excluded_sha256"],
            "prime_panel_sha256": prime["panel_sha256"],
        },
        "runtime_requirements": {
            "execution_mode": "LOCAL_GPU_VLLM_AGENT_DUAL_CHECKPOINT_FROZEN_SIMULATOR",
            "external_provider_call_budget": 0,
            "provider_fallback": False,
            "reuse_patterns": [
                "phase6/sr6_c15_rek8_executor.py host-preflight/worker/merge shape",
                "phase6/sr5_final_reward_v3_k8_runtime.py identity helpers",
                "phase6/paired_checkpoint_eval.py bootstrap + paired deltas",
            ],
            "do_not_modify": [
                "phase6/data/hard_val_v1/**",
                "phase6/paired_checkpoint_eval.py",
                "historical freeze manifests",
            ],
        },
    }
    return {
        "prime": prime,
        "skeleton": skeleton,
        "schedule": schedule,
        "freeze": freeze,
        "skeleton_sha256": skeleton_sha,
        "schedule_sha256": schedule_sha,
    }


def write_freeze(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    prime_dir: Path = DEFAULT_PRIME_DIR,
    *,
    write_prime: bool = True,
) -> dict[str, str]:
    if data_dir.exists() or evidence_dir.exists():
        raise HardValS1FreezeError("refusing to overwrite existing freeze destinations")
    if write_prime and not prime_dir.exists():
        write_prime_panel(prime_dir)
    elif write_prime and prime_dir.exists():
        # Validate existing prime matches live rule rather than rewrite.
        existing_man = json.loads((prime_dir / "freeze_manifest.json").read_bytes())
        live = build_prime_panel()
        if existing_man.get("source", {}).get("sha256") != live["input_sha256"]:
            raise HardValS1FreezeError("existing prime bound to drifted hard_val_v1 sha")
        if existing_man.get("counts", {}).get("excluded") != EXCLUDED_COUNT:
            raise HardValS1FreezeError("existing prime excluded count drifted")
        if existing_man.get("counts", {}).get("panel") != PANEL_COUNT:
            raise HardValS1FreezeError("existing prime panel count drifted")

    payload = build_freeze_artifacts()
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent)
    )
    try:
        skel_sha = _write_jsonl(
            data_stage / "hardval_eval_candidate_skeleton.jsonl", payload["skeleton"]
        )
        sched_sha = _write_jsonl(
            data_stage / "hardval_eval_episode_schedule.jsonl", payload["schedule"]
        )
        freeze = dict(payload["freeze"])
        freeze["skeleton"] = dict(freeze["skeleton"])
        freeze["episodes"] = dict(freeze["episodes"])
        freeze["skeleton"]["sha256"] = skel_sha
        freeze["episodes"]["schedule_sha256"] = sched_sha
        freeze_sha = _write_json(data_stage / "hardval_eval_execution_freeze.json", freeze)
        receipt = {
            "schema_version": 1,
            "status": "PLAN030_S1_HARDVAL_CPU_FREEZE_WRITTEN",
            "freeze_id": FREEZE_ID,
            "freeze_sha256": freeze_sha,
            "skeleton_sha256": skel_sha,
            "schedule_sha256": sched_sha,
            "panel_count": PANEL_COUNT,
            "episode_count": EPISODE_COUNT,
            "k": K,
            "arms": list(ARMS),
            "excluded_count": EXCLUDED_COUNT,
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            "c15_merged_tree_sha256": C15_MERGED_AGENT_TREE_SHA256,
            "sft_merged_tree_sha256": SFT_MERGED_TREE_SHA256,
            "sft_checkpoint_content_sha256": SFT_CHECKPOINT_CONTENT_SHA256_TODO,
            "hard_val_v1_sha256": payload["prime"]["input_sha256"],
            "authorization_boundary": freeze["authorization_boundary"],
            "not_started": [
                "CUDA",
                "K8_execution",
                "training",
                "admission",
                "C30",
                "model_load",
            ],
            "zero_gpu_declaration": (
                "This freeze script imports only stdlib + phase6 CPU helpers "
                "(_canonical/_sha/reward identity constants). No torch/vllm/art."
            ),
        }
        receipt_sha = _write_json(evidence_stage / "cpu_freeze_receipt.json", receipt)
        hashes = {
            "data/hardval_eval_candidate_skeleton.jsonl": skel_sha,
            "data/hardval_eval_episode_schedule.jsonl": sched_sha,
            "data/hardval_eval_execution_freeze.json": freeze_sha,
            "evidence/cpu_freeze_receipt.json": receipt_sha,
        }
        _write_json(evidence_stage / "hashes.json", hashes)
        if data_dir.exists() or evidence_dir.exists():
            raise HardValS1FreezeError("destination appeared while staging")
        os.replace(data_stage, data_dir)
        data_stage = None  # type: ignore[assignment]
        os.replace(evidence_stage, evidence_dir)
        evidence_stage = None  # type: ignore[assignment]
        return dict(sorted(hashes.items()))
    finally:
        if data_stage is not None:
            shutil.rmtree(data_stage, ignore_errors=True)
        if evidence_stage is not None:
            shutil.rmtree(evidence_stage, ignore_errors=True)


def validate_schedule_shape(schedule: Sequence[Mapping[str, Any]]) -> None:
    if len(schedule) != EPISODE_COUNT:
        raise HardValS1FreezeError(f"schedule length {len(schedule)} != {EPISODE_COUNT}")
    arms = Counter(str(row.get("checkpoint_arm")) for row in schedule)
    if set(arms) != set(ARMS):
        raise HardValS1FreezeError(f"schedule arms drifted: {dict(arms)}")
    for arm in ARMS:
        if arms[arm] != EPISODES_PER_ARM:
            raise HardValS1FreezeError(f"arm {arm} episodes {arms[arm]} != {EPISODES_PER_ARM}")
    if any(row.get("validity") != "valid" for row in schedule):
        raise HardValS1FreezeError("schedule must not contain invalid-validity rows")


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write prime + eval freeze")
    group.add_argument("--write-prime-only", action="store_true")
    group.add_argument("--validate-rules", action="store_true")
    group.add_argument("--dry-run", action="store_true", help="build in memory; print hashes")
    parser.add_argument("--prime-dir", type=Path, default=DEFAULT_PRIME_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--hard-val", type=Path, default=HARD_VAL_TASKS)
    args = parser.parse_args(argv)

    if args.validate_rules or args.dry_run:
        prime = build_prime_panel(args.hard_val)
        payload = build_freeze_artifacts(args.hard_val)
        validate_schedule_shape(payload["schedule"])
        print(
            json.dumps(
                {
                    "status": "VALID" if args.validate_rules else "DRY_RUN_OK",
                    "input_sha256": prime["input_sha256"],
                    "excluded": len(prime["excluded"]),
                    "panel": len(prime["panel"]),
                    "schedule_count": len(payload["schedule"]),
                    "skeleton_sha256": payload["skeleton_sha256"],
                    "schedule_sha256": payload["schedule_sha256"],
                    "held_out_family_counts": payload["freeze"]["panel"]["held_out_family_counts"],
                    "trained_family_counts": payload["freeze"]["panel"]["trained_family_counts"],
                    "checkpoint_arms": list(ARMS),
                },
                sort_keys=True,
            )
        )
        return 0

    if args.write_prime_only:
        hashes = write_prime_panel(args.prime_dir)
        print(json.dumps({"status": "PRIME_WRITTEN", "hashes": hashes}, sort_keys=True))
        return 0

    hashes = write_freeze(
        data_dir=args.data_dir,
        evidence_dir=args.evidence_dir,
        prime_dir=args.prime_dir,
        write_prime=True,
    )
    freeze_path = args.data_dir / "hardval_eval_execution_freeze.json"
    freeze_sha = _file_sha(freeze_path)
    print(
        json.dumps(
            {
                "status": "WRITTEN",
                "hashes": hashes,
                "freeze_sha256": freeze_sha,
                "episode_count": EPISODE_COUNT,
                "panel_count": PANEL_COUNT,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
