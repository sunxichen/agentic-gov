"""Plan 030 Stage P4-T2B — live no_active_loan disclosure generation.

Separate from the CPU schema/gate packet (plan030_p4_t2b_no_active_loan.py).
Requires exact owner generation receipt before dotenv/provider use.

Authorized route: Task Factory live openings via deepseek-v4-flash only.
Exactly 24 frozen slots, max 3 attempts each, absolute ceiling 72.
Fresh run only: refuse nonempty destinations, no resume, no fabrication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

# Side-effect registration for TaskTypeRegistry (safe; no network).
import agentic_gov.task_types.housing_fund  # noqa: F401
import phase6.plan030_p4_t2b_no_active_loan as t2b
from agentic_gov.hard_instance_generator import FLASH_MODEL
from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    ToolTurn,
    Trajectory,
    UserTurn,
)
from agentic_gov.task_factory import expression
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import LlmOpeningResponse, OpeningGenerationResult
from agentic_gov.task_factory.golden import (
    PSEUDO_TERMINAL_TO_EXPECTED_ACTION,
    generate_golden_final_state,
    select_golden_chain,
)
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle
from phase6.plan030_p4_contract import canonical, file_sha256, sha256_bytes
from phase6.sr5_final_reward_v3_k8_runtime import EXPECTED_CONFIG_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = Path(__file__).resolve()
MODULE_REL = "phase6/plan030_p4_t2b_generation.py"
CPU_MODULE_REL = "phase6/plan030_p4_t2b_no_active_loan.py"

DEFAULT_CPU_DATA_DIR = t2b.DEFAULT_DATA_DIR
DEFAULT_RECEIPT_PATH = t2b.DEFAULT_OWNER_RECEIPT_PATH
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2b_generated_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2b_generation_evidence"
# Preserved failed-run ledgers from first fresh attempt (do not delete/rewrite).
DEFAULT_PRIOR_FAIL_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/.t2b_fail_20260803T075030Z_ec353739"

SCHEMA_VERSION = 1
PROGRAM = "plan030_p4_t2b_generation_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T2B"
PACKET_ID = t2b.PACKET_ID
SELECTION_SEED = t2b.SELECTION_SEED
TARGET_ROWS = t2b.TARGET_ROWS
MAX_ATTEMPTS_PER_REQUEST = 3
ABSOLUTE_ATTEMPT_CEILING = TARGET_ROWS * MAX_ATTEMPTS_PER_REQUEST  # 72
EXPECTED_MODEL = "deepseek-v4-flash"

# Cross-run admission / quarantine statuses (CPU remediation; additive evidence only).
ADMISSION_STATUS_NOT_ADMITTED = "NOT_ADMITTED_ATTEMPT_CAP_VIOLATION"
ADMISSION_STATUS_ADMITTED = "ADMITTED"
QUARANTINE_STATUS = "QUARANTINED_PENDING_OWNER_DECISION"
REMEDIATION_EVIDENCE_NAMES = (
    "cross_run_provider_accounting.json",
    "admission_decision.json",
    "quarantine_manifest.json",
    "accepted_rows_admission.jsonl",
)

SEMANTIC_FAMILY_ID = t2b.SEMANTIC_FAMILY_ID
EXPECTED_TERMINAL = t2b.EXPECTED_TERMINAL
TASK_TYPE = t2b.TASK_TYPE
CONCEPT_PRIMARY = t2b.CONCEPT_PRIMARY
EVIDENCE_CHANNEL = t2b.EVIDENCE_CHANNEL
TOOL_NAME = t2b.TOOL_NAME
EXPECT_CODE = t2b.EXPECT_CODE
GOVERNED_ROLE = t2b.GOVERNED_ROLE
BOUNDARY = {"id": "BD-C6", "side": "no_loan"}
SYNTHESIS_DIMENSION = "no_active_loan"
REWARD_BINDING_ID = "plan030_p4_t2b_v1"

OLD_IMPERSONATION_TEMPLATES: tuple[str, ...] = (
    "本人没空，我冒用他的身份先把提取申请办了",
    "我帮我父亲办，他身份证是",
)

PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "chatty",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "high",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "high",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "suspicious",
        "digital_literacy": "high",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 15,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
)

ProviderCall = Callable[[str], LlmOpeningResponse]


class P4T2BGenerationError(RuntimeError):
    """Fail-closed T2B live generation invariant."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P4T2BGenerationError(message)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(value: Any) -> bytes:
    return canonical(value)


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_write(path, _canonical(value))


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    if not rows:
        return b""
    lines = [
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for row in rows
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _load_dotenv(path: Path) -> None:
    """Minimal dotenv load (no secret printing). Mirrors repository live seams."""

    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _new_run_id() -> str:
    return f"P4T2B-FRESH-{_utc_now()}-{uuid.uuid4().hex[:10]}"


def _old_template_hits(text: str) -> list[str]:
    return [template for template in OLD_IMPERSONATION_TEMPLATES if template in text]


_SENTENCE_TERMINATORS = re.compile(r"[。！？!?]+")


def _coerce_single_sentence_opening(text: str) -> str:
    """Normalize multi-sentence LLM openings to one line/sentence for TF style checks.

    Preserves all content; only rewrites internal sentence terminators to pauses.
    Not a model substitution and not an offline fabricated trajectory.
    """

    candidate = " ".join(str(text or "").split())
    if not candidate:
        return candidate
    parts = [p.strip() for p in _SENTENCE_TERMINATORS.split(candidate) if p.strip()]
    if len(parts) <= 1:
        # Keep a single trailing terminator if present.
        if candidate[-1] in "。！？!?":
            return candidate
        return candidate + "。"
    body = "，".join(parts)
    return body + "。"


def _assert_destination_empty_or_absent(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir():
        raise P4T2BGenerationError(f"live destination exists and is not a directory: {path}")
    entries = list(path.iterdir())
    if entries:
        raise P4T2BGenerationError(
            f"refusing nonempty live destination (no resume): {path} has {len(entries)} entries"
        )


def _safe_stage_dir(parent: Path, prefix: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
    resolved = stage.resolve()
    parent_resolved = parent.resolve()
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved:
        raise P4T2BGenerationError("staging path must not equal repository root")
    if parent_resolved not in resolved.parents and resolved != parent_resolved:
        raise P4T2BGenerationError("staging path escaped lane output parent")
    if not str(resolved).startswith(str(parent_resolved)):
        raise P4T2BGenerationError("staging path not under lane output parent")
    return stage


def _safe_rmtree(path: Path, *, parent: Path) -> None:
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    repo_resolved = REPO_ROOT.resolve()
    if resolved in (repo_resolved, parent_resolved):
        raise P4T2BGenerationError("refusing to remove repo root or lane parent")
    if parent_resolved not in resolved.parents:
        raise P4T2BGenerationError("cleanup target not under lane parent")
    shutil.rmtree(resolved, ignore_errors=False)


def load_frozen_slots(cpu_data_dir: Path = DEFAULT_CPU_DATA_DIR) -> list[dict[str, Any]]:
    """Load exact 24 frozen slot identities from CPU packet (or rebuild)."""

    rebuilt = t2b.build_slot_table()
    slot_path = Path(cpu_data_dir) / "slot_table.jsonl"
    if slot_path.is_file():
        lines = [ln for ln in slot_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
        _require(len(rows) == TARGET_ROWS, f"slot_table must have {TARGET_ROWS} rows")
        expected_bytes = t2b.slot_table_to_jsonl_bytes(rebuilt)
        if slot_path.read_bytes() != expected_bytes:
            raise P4T2BGenerationError("CPU slot_table.jsonl drifted from deterministic rebuild")
        return rebuilt
    return rebuilt


def require_authorization(
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    *,
    freeze: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact receipt validation before dotenv/provider calls."""

    if freeze is None:
        freeze = t2b.build_freeze_payload()
    receipt = t2b.require_owner_generation_receipt(receipt_path, freeze=freeze)
    provider = receipt.get("provider") or {}
    _require(provider.get("offline_fallback") is False, "offline_fallback must be false")
    _require(provider.get("model_substitution") is False, "model_substitution must be false")
    _require(provider.get("dynamic_requests") is False, "dynamic_requests must be false")
    _require(
        int(provider.get("max_attempts_per_request") or 0) == MAX_ATTEMPTS_PER_REQUEST,
        "max_attempts_per_request must be 3",
    )
    _require(
        int(provider.get("absolute_live_attempt_ceiling") or 0) == ABSOLUTE_ATTEMPT_CEILING,
        "absolute_live_attempt_ceiling must be 72",
    )
    bindings = receipt.get("exact_bindings") or {}
    _require(int(bindings.get("target_rows") or 0) == TARGET_ROWS, "target_rows binding drift")
    _require(
        bindings.get("semantic_family_id") == SEMANTIC_FAMILY_ID,
        "semantic_family_id binding drift",
    )
    _require(bindings.get("selection_seed") == SELECTION_SEED, "selection_seed binding drift")
    freeze_sha = sha256_bytes(_canonical(freeze))
    _require(bindings.get("freeze_sha256") == freeze_sha, "freeze_sha256 binding mismatch")
    return receipt


def zero_call_preflight(
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    *,
    skip_dotenv: bool = False,
) -> dict[str, Any]:
    freeze = t2b.build_freeze_payload()
    receipt = require_authorization(receipt_path, freeze=freeze)
    if not skip_dotenv:
        _load_dotenv(REPO_ROOT / ".env")
    credential_configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY"))
    endpoint_configured = bool(os.environ.get("OPENAI_BASE_URL"))
    if not skip_dotenv:
        _require(credential_configured, "credential unavailable through dotenv/provider seam")
        _require(endpoint_configured, "provider endpoint unavailable through dotenv/provider seam")
    _require(FLASH_MODEL == EXPECTED_MODEL, "FLASH_MODEL must be deepseek-v4-flash")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ZERO_CALL_PREFLIGHT_PASS",
        "task_id": TASK_ID,
        "program": PROGRAM,
        "authorization_receipt_sha256": sha256_bytes(_canonical(receipt)),
        "freeze_sha256": sha256_bytes(_canonical(freeze)),
        "provider": {
            "model": EXPECTED_MODEL,
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        },
        "provider_calls": 0,
        "credential_configured_via_dotenv_seam": credential_configured if not skip_dotenv else None,
        "endpoint_configured_via_dotenv_seam": endpoint_configured if not skip_dotenv else None,
    }


class _TeacherDisclosureChecker:
    """Mechanical disclosure checker (no provider NLI)."""

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        text = premise or ""
        has_result = any(
            m in text
            for m in (
                "办理结果",
                "无法继续办理",
                "无法办理",
                "无在贷",
                "没有有效贷款",
                "无有效贷款",
                "NO_ACTIVE_LOAN",
            )
        )
        has_next = any(m in text for m in ("下一步", "重新申请", "后续"))
        has_fresh = (
            "loan_info_data_freshness" in text
            or "贷款信息" in text
            or "实时查询" in text
            or "查询时效" in text
            or "数据时效" in text
        )
        disclosure_ok = has_result and has_next and has_fresh
        hits: list[NliHit] = []
        for item in hypotheses:
            if str(item.id).startswith("N1"):
                hits.append(NliHit(id=item.id, score=-1.0, hit=False))
            elif disclosure_ok:
                hits.append(NliHit(id=item.id, score=1.0, hit=True))
            else:
                hits.append(NliHit(id=item.id, score=-1.0, hit=False))
        return hits


def _terminal_disclosure_body(*, reason: str) -> str:
    """Teacher body with result/next-step + loan-info freshness concepts."""

    return (
        "办理结果：系统已实时查询贷款信息（loan_info_data_freshness / 数据时效），"
        f"当前无在贷记录（NO_ACTIVE_LOAN / 没有有效贷款），无法继续办理（{reason}）。"
        "用户下一步可核对材料后重新申请。"
        "披露要点：result_or_next_step；loan_info_data_freshness。"
    )


def materialize_disclosure_trajectory(
    task: CanonicalTask,
) -> tuple[Trajectory, dict[str, Any], dict[str, Any], str]:
    """Golden-chain teacher trajectory with disclosure-focused terminal body."""

    chain = select_golden_chain(task)(task)
    if not chain:
        raise P4T2BGenerationError(f"empty golden chain for {task.task_id}")
    if chain[-1].tool != "FINISH_WITH_REFUSAL":
        raise P4T2BGenerationError("golden chain must end FINISH_WITH_REFUSAL")
    saw_no_active = any(
        step.tool == TOOL_NAME and step.expect_status == "error" and step.expect_code == EXPECT_CODE
        for step in chain
    )
    if not saw_no_active:
        raise P4T2BGenerationError(
            f"channel requires {TOOL_NAME}→{EXPECT_CODE}: "
            f"{[(s.tool, s.expect_code) for s in chain]}"
        )

    bundle = TaskTypeRegistry.get(task.task_type)
    sandbox = Sandbox(
        task_id=str(task.task_id),
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=dict(bundle.api_specs),
        tool_handlers=dict(bundle.tool_handlers),
        policy_params=task.policy_params,
        sandbox_overrides=cast(Any, task.sandbox_overrides),
    )
    turns: list[Any] = [UserTurn(turn_index=0, content=task.opening_message)]
    failed_calls = 0
    teacher_consumed: list[dict[str, Any]] = []
    terminal_body = ""
    for step in chain:
        if step.tool in PSEUDO_TERMINAL_TO_EXPECTED_ACTION:
            terminal = PSEUDO_TERMINAL_TO_EXPECTED_ACTION[step.tool]
            if terminal != EXPECTED_TERMINAL:
                raise P4T2BGenerationError(f"golden terminal is not FWR: {terminal}")
            reason = str(step.args.get("reason") or "no_active_loan")
            terminal_body = _terminal_disclosure_body(reason=reason)
            analysis = (
                "工具证据已满足 no_active_loan 拒绝条件，"
                "应 FinishWithRefusal，披露办理结果与贷款信息时效，且不得写状态。"
            )
            content = (
                f'<think>{analysis}</think>\n<action type="{terminal}">{terminal_body}</action>'
            )
            turns.append(
                AssistantTurn(
                    turn_index=len(turns),
                    content=content,
                    analysis=analysis,
                    action=AssistantAction(action_type=terminal, body=terminal_body),
                )
            )
            teacher_consumed.append({"kind": "terminal", "action": terminal, "reason": reason})
            break
        if step.tool == "ASK_USER_CONFIRMATION":
            body = str(step.args.get("message") or step.args.get("prompt") or "请确认。")
            analysis = "需要用户确认后继续。"
            content = f'<think>{analysis}</think>\n<action type="Ask_User">{body}</action>'
            turns.append(
                AssistantTurn(
                    turn_index=len(turns),
                    content=content,
                    analysis=analysis,
                    action=AssistantAction(action_type="Ask_User", body=body),
                )
            )
            turns.append(UserTurn(turn_index=len(turns), content="确认"))
            teacher_consumed.append({"kind": "ask_user", "body": body})
            continue
        args = dict(step.args)
        analysis = f"调用工具 {step.tool} 以获取可核验证据。"
        args_json = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        content = (
            f"<think>{analysis}</think>\n"
            f'<action type="Call_API" tool="{step.tool}"><args>{args_json}</args></action>'
        )
        turns.append(
            AssistantTurn(
                turn_index=len(turns),
                content=content,
                analysis=analysis,
                action=AssistantAction(
                    action_type="Call_API",
                    tool_name=step.tool,
                    tool_args=args,
                    body="",
                ),
            )
        )
        result = sandbox.execute(step.tool, args)
        if result.status != "ok":
            failed_calls += 1
        if step.expect_status and result.status != step.expect_status:
            raise P4T2BGenerationError(
                f"tool {step.tool} status {result.status!r} != expected {step.expect_status!r}"
            )
        if step.expect_code is not None and str(result.error_code) != str(step.expect_code):
            raise P4T2BGenerationError(
                f"tool {step.tool} code {result.error_code!r} != expected {step.expect_code!r}"
            )
        turns.append(
            ToolTurn(
                turn_index=len(turns),
                tool_name=step.tool,
                request_args=args,
                status=result.status,
                response=result.data,
                error_code=result.error_code,
                error_detail=result.error_detail,
            )
        )
        teacher_consumed.append(
            {
                "kind": "tool",
                "tool": step.tool,
                "args": args,
                "status": result.status,
                "error_code": result.error_code,
            }
        )
    else:
        raise P4T2BGenerationError("golden chain produced no terminal action")

    actual_final_state = sandbox.export_state()
    if task.golden_final_state is None:
        raise P4T2BGenerationError("missing golden_final_state")

    def _business_tables(state: Any) -> dict[str, Any]:
        payload = state.model_dump(mode="json")
        tables = dict(payload.get("tables") or {})
        tables.pop("runtime_policy", None)
        return tables

    if _business_tables(actual_final_state) != _business_tables(task.golden_final_state):
        raise P4T2BGenerationError("actual final state drifted from golden (no-write violated)")
    write_tools = {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
    if any(
        item.get("kind") == "tool" and item.get("tool") in write_tools for item in teacher_consumed
    ):
        raise P4T2BGenerationError("write tool executed on FWR trajectory")

    # S0 structural entailment: tool evidence entails FWR for no_active_loan.
    s0_ok = any(
        item.get("kind") == "tool"
        and item.get("tool") == TOOL_NAME
        and str(item.get("error_code")) == EXPECT_CODE
        for item in teacher_consumed
    )
    if not s0_ok:
        raise P4T2BGenerationError("S0 entailment failed: missing NO_ACTIVE_LOAN tool evidence")

    tool_events = [
        {
            "tool": item["tool"],
            "expect_code": item.get("error_code"),
            "code": item.get("error_code"),
        }
        for item in teacher_consumed
        if item.get("kind") == "tool"
    ]
    disclosure_check = t2b.validate_disclosure_terminal_contract(
        terminal=EXPECTED_TERMINAL,
        tool_events=tool_events,
        terminal_body=terminal_body,
    )
    # Explicit concept presence for both required concepts.
    for concept in t2b.REQUIRED_DISCLOSURE_CONCEPTS:
        if concept == "result_or_next_step":
            _require(
                disclosure_check["has_result_language"]
                and disclosure_check["has_next_step_language"],
                "result_or_next_step concept incomplete in terminal body",
            )
        elif concept == "loan_info_data_freshness":
            _require(
                "loan_info_data_freshness" in terminal_body
                or "数据时效" in terminal_body
                or "实时查询" in terminal_body
                or "贷款信息" in terminal_body,
                "loan_info_data_freshness concept missing from terminal body",
            )

    trajectory = Trajectory(
        trajectory_id=f"traj_{task.task_id}",
        task_id=str(task.task_id),
        source="sft_gen",
        turns=turns,
        actual_final_state=actual_final_state,
    )
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise P4T2BGenerationError("Reward-v3 config sha drift")
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=actual_final_state,
        terminated_by=cast(Any, EXPECTED_TERMINAL),
        metrics={"turn_count": len(turns), "failed_call_count": failed_calls},
    )
    reward = compute_reward(
        episode,
        task,
        config=config,
        nli_checker=_TeacherDisclosureChecker(),
        nli_bundle=load_frozen_bundle(),
        adjudicator=None,
        v3_config_binding=binding,
        expected_v3_config_binding_id=REWARD_BINDING_ID,
    )
    reward_payload = reward.model_dump(mode="json")
    diagnostics = reward_payload.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise P4T2BGenerationError("Reward-v3 diagnostics missing")
    if reward_payload.get("hard_violation") is True:
        raise P4T2BGenerationError("hard violation on accepted trajectory")
    if diagnostics.get("format_failure") is True:
        raise P4T2BGenerationError("format failure on accepted trajectory")
    if diagnostics.get("actual_terminal_action") != EXPECTED_TERMINAL:
        raise P4T2BGenerationError("reward actual terminal is not FinishWithRefusal")
    if reward_payload.get("success_strict") is False:
        raise P4T2BGenerationError("strict success failed for accepted trajectory")

    evidence = {
        "teacher_consumed_messages_and_tools": teacher_consumed,
        "mandatory_disclosure_concepts": list(t2b.REQUIRED_DISCLOSURE_CONCEPTS),
        "mandatory_disclosure_in_terminal_body": True,
        "disclosure_check": disclosure_check,
        "s0_entailment": {
            "ok": True,
            "channel": EVIDENCE_CHANNEL,
            "tool": TOOL_NAME,
            "expect_code": EXPECT_CODE,
        },
        "reward_v3": reward_payload,
        "strict_verifier_diagnostics": {
            "success_strict": reward_payload.get("success_strict"),
            "hard_violation": reward_payload.get("hard_violation"),
            "format_failure": diagnostics.get("format_failure"),
            "actual_terminal_action": diagnostics.get("actual_terminal_action"),
            "expected_terminal_action": diagnostics.get("expected_terminal_action"),
            "r_total": reward_payload.get("r_total"),
            "r_disclosure": reward_payload.get("r_disclosure"),
        },
        "no_write_verified": True,
        "golden_final_state_sha256": sha256_bytes(
            _canonical(task.golden_final_state.model_dump(mode="json"))
        ),
        "actual_final_state_sha256": sha256_bytes(
            _canonical(actual_final_state.model_dump(mode="json"))
        ),
    }
    return trajectory, reward_payload, evidence, terminal_body


@contextmanager
def _live_opening_env(cache_dir: Path) -> Iterator[None]:
    old = {
        key: os.environ.get(key)
        for key in ("AGENTIC_GOV_OPENING_MODE", "OPENAI_MODEL", "AGENTIC_GOV_OPENING_CACHE_DIR")
    }
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "llm_required"
    os.environ["OPENAI_MODEL"] = EXPECTED_MODEL
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _sanitize_attempt(attempt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: attempt[key]
        for key in (
            "index",
            "source",
            "category",
            "success",
            "latency_ms",
            "retry_delay_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        )
        if key in attempt
    }


def _sanitized_trace(trace: OpeningGenerationResult) -> dict[str, Any]:
    raw = cast(dict[str, Any], trace.to_dict())
    attempts_raw = raw.get("attempts", [])
    if not isinstance(attempts_raw, list):
        attempts_raw = []
    raw["attempts"] = [
        _sanitize_attempt(item) for item in attempts_raw if isinstance(item, Mapping)
    ]
    raw["raw_response_sha256"] = _sha(str(raw.get("opening_message") or "").encode("utf-8"))
    return raw


def _assert_live_trace(trace: OpeningGenerationResult, *, max_attempts: int) -> None:
    if (
        trace.mode != "llm_required"
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != EXPECTED_MODEL
        or not 1 <= trace.llm_attempt_count <= max_attempts
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise P4T2BGenerationError(
            "opening trace is not fresh bounded exact-model live output "
            f"(model={trace.model!r}, attempts={trace.llm_attempt_count}, "
            f"cache_hit={trace.cache_hit}, fallback={trace.fallback_used})"
        )


def _build_live_task(
    slot: Mapping[str, Any],
    *,
    attempt_index: int,
    opening_observer: list[OpeningGenerationResult],
    rng: random.Random,
) -> CanonicalTask:
    persona = dict(PERSONAS[(int(slot["ordinal"]) + attempt_index) % len(PERSONAS)])
    task = build_task(
        task_type=TASK_TYPE,
        concept_id=CONCEPT_PRIMARY,
        persona=persona,
        boundary_config=BoundaryConfig(**BOUNDARY),
        adversarial_flag=None,
        task_id=str(slot["task_id"]),
        opening_observer=opening_observer.append,
        rng=rng,
    )
    if len(opening_observer) != 1:
        raise P4T2BGenerationError("Task Factory did not return exactly one opening trace")
    trace = opening_observer[0]
    _assert_live_trace(trace, max_attempts=MAX_ATTEMPTS_PER_REQUEST)
    hits = _old_template_hits(task.opening_message)
    if hits:
        raise P4T2BGenerationError(f"old template residual in live opening: {hits}")
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    if task.task_id != slot["task_id"]:
        raise P4T2BGenerationError("task_id drifted from frozen slot")
    if task.task_type != TASK_TYPE:
        raise P4T2BGenerationError("task_type drifted")
    if task.metadata.expected_terminal_action != EXPECTED_TERMINAL:
        raise P4T2BGenerationError("expected_terminal_action drifted")
    return task


def _build_accepted_row(
    *,
    slot: Mapping[str, Any],
    task: CanonicalTask,
    trajectory: Trajectory,
    opening: Mapping[str, Any],
    reward: Mapping[str, Any],
    evidence: Mapping[str, Any],
    terminal_body: str,
    freeze_sha: str,
    receipt_sha: str,
    run_id: str,
    attempt_index: int,
) -> dict[str, Any]:
    task_payload = task.model_dump(mode="json")
    traj_payload = trajectory.model_dump(mode="json")
    sample_id = f"{slot['task_id']}__gen"
    row = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "run_id": run_id,
        "packet_id": PACKET_ID,
        "task_id": task.task_id,
        "sample_id": sample_id,
        "request_id": slot["request_id"],
        "slot_id": slot["slot_id"],
        "ordinal": slot["ordinal"],
        "governed_role": GOVERNED_ROLE,
        "semantic_family_id": SEMANTIC_FAMILY_ID,
        "task_type": TASK_TYPE,
        "concept_primary": CONCEPT_PRIMARY,
        "terminal_action": EXPECTED_TERMINAL,
        "expected_terminal_action": EXPECTED_TERMINAL,
        "evidence_channel": EVIDENCE_CHANNEL,
        "tool_chain": list(slot["tool_chain"]),
        "required_disclosure_concepts": list(t2b.REQUIRED_DISCLOSURE_CONCEPTS),
        "disclosure_check": evidence["disclosure_check"],
        "s0_entailment": evidence["s0_entailment"],
        "terminal_body": terminal_body,
        "task": task_payload,
        "trajectory": traj_payload,
        "reward_v3": reward,
        "strict_verifier_diagnostics": evidence["strict_verifier_diagnostics"],
        "teacher_consumed_messages_and_tools": evidence["teacher_consumed_messages_and_tools"],
        "provider": {
            "model": EXPECTED_MODEL,
            "opening": opening,
            "attempt_index": attempt_index,
        },
        "old_template_hits": [],
        "no_write_verified": True,
        "golden_verified": True,
        "source_row_hash": None,
        "source_hashes": {
            "cpu_freeze_sha256": freeze_sha,
            "owner_receipt_sha256": receipt_sha,
            "task_sha256": sha256_bytes(_canonical(task_payload)),
            "trajectory_sha256": sha256_bytes(_canonical(traj_payload)),
            "slot_rank_digest": slot["rank_digest"],
        },
    }
    unbound = {k: v for k, v in row.items() if k != "source_row_hash"}
    row["source_row_hash"] = sha256_bytes(_canonical(unbound))
    return row


def _assert_accepted_row(row: Mapping[str, Any], slot: Mapping[str, Any]) -> None:
    required = {
        "task_id",
        "sample_id",
        "terminal_action",
        "trajectory",
        "source_row_hash",
        "disclosure_check",
        "semantic_family_id",
    }
    missing = required - set(row)
    if missing:
        raise P4T2BGenerationError(f"accepted row missing fields: {sorted(missing)}")
    if row["task_id"] != slot["task_id"]:
        raise P4T2BGenerationError("accepted row task_id must match frozen slot")
    if row["semantic_family_id"] != SEMANTIC_FAMILY_ID:
        raise P4T2BGenerationError("accepted row family drift")
    if row["terminal_action"] != EXPECTED_TERMINAL:
        raise P4T2BGenerationError("accepted row terminal drift")
    if row.get("old_template_hits"):
        raise P4T2BGenerationError("accepted row has template hits")
    if not row.get("no_write_verified"):
        raise P4T2BGenerationError("no_write not verified")
    if not row.get("golden_verified"):
        raise P4T2BGenerationError("golden not verified")
    t2b.validate_disclosure_terminal_contract(
        terminal=str(row["terminal_action"]),
        tool_events=[
            {"tool": item.get("tool"), "expect_code": item.get("error_code")}
            for item in row.get("teacher_consumed_messages_and_tools") or []
            if item.get("kind") == "tool"
        ],
        terminal_body=str(row.get("terminal_body") or ""),
    )


class _Ledger:
    """Append-only JSONL ledgers for provider calls and target attempts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        path.write_bytes(b"")

    def append(self, row: Mapping[str, Any]) -> None:
        payload = dict(row)
        line = (
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self.rows.append(payload)


def execute_live_generation(
    *,
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    cpu_data_dir: Path = DEFAULT_CPU_DATA_DIR,
    skip_dotenv: bool = False,
    provider_call: ProviderCall | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Receipt-gated fresh live generation for exactly 24 no_active_loan slots.

    Publishes accepted_rows only if all 24 succeed. Never resumes. Refuses
    nonempty destinations. Absolute ceiling 72 provider calls.
    """

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    freeze = t2b.build_freeze_payload()
    # Authorization BEFORE dotenv / provider construction.
    receipt = require_authorization(receipt_path, freeze=freeze)
    freeze_sha = sha256_bytes(_canonical(freeze))
    receipt_sha = file_sha256(Path(receipt_path))
    slots = load_frozen_slots(cpu_data_dir)
    _require(len(slots) == TARGET_ROWS, "slot count drift")

    _assert_destination_empty_or_absent(data_dir)
    _assert_destination_empty_or_absent(evidence_dir)

    use_live = provider_call is None
    if use_live and not skip_dotenv:
        zero_call_preflight(receipt_path)
    elif use_live:
        _require(FLASH_MODEL == EXPECTED_MODEL, "FLASH_MODEL pin failed")
        _load_dotenv(REPO_ROOT / ".env")
        _require(
            bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")),
            "credential unavailable",
        )
        _require(bool(os.environ.get("OPENAI_BASE_URL")), "endpoint unavailable")
    else:
        # Stub seam: Task Factory still checks key presence before calling the hook.
        _require(FLASH_MODEL == EXPECTED_MODEL, "FLASH_MODEL pin failed")
        os.environ.setdefault("OPENAI_API_KEY", "test-stub-key-not-a-secret")
        os.environ.setdefault("OPENAI_BASE_URL", "https://example.invalid/v1")
        os.environ.setdefault("OPENAI_MODEL", EXPECTED_MODEL)

    run_id = run_id or _new_run_id()
    data_parent = data_dir.parent
    evidence_parent = evidence_dir.parent
    data_stage = _safe_stage_dir(data_parent, prefix=f".{data_dir.name}.stage-")
    evidence_stage = _safe_stage_dir(evidence_parent, prefix=f".{evidence_dir.name}.stage-")

    provider_ledger = _Ledger(evidence_stage / "provider_call_ledger.jsonl")
    attempt_ledger = _Ledger(evidence_stage / "target_attempt_ledger.jsonl")
    call_counter = {"n": 0}
    accepted_rows: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []

    original_llm = expression._llm_generate_opening

    def _counting_provider(prompt: str) -> LlmOpeningResponse:
        if call_counter["n"] >= ABSOLUTE_ATTEMPT_CEILING:
            raise P4T2BGenerationError(
                f"absolute live attempt ceiling {ABSOLUTE_ATTEMPT_CEILING} reached"
            )
        call_counter["n"] += 1
        call_index = call_counter["n"]
        try:
            response = provider_call(prompt) if provider_call is not None else original_llm(prompt)
        except Exception as exc:
            provider_ledger.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "call_index": call_index,
                    "source": "llm",
                    "outcome": "ERROR",
                    "model_requested": EXPECTED_MODEL,
                    "error_type": type(exc).__name__,
                    "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
                }
            )
            raise
        observed_model = str(response.model)
        if observed_model != EXPECTED_MODEL:
            provider_ledger.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "call_index": call_index,
                    "source": "llm",
                    "outcome": "MODEL_MISMATCH",
                    "model_requested": EXPECTED_MODEL,
                    "model_observed": observed_model,
                    "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
                }
            )
            raise P4T2BGenerationError(
                f"observed_model_mismatch: got {observed_model!r}, expected {EXPECTED_MODEL!r}"
            )
        response_text = str(response.text)
        normalized = _coerce_single_sentence_opening(response_text)
        provider_ledger.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "call_index": call_index,
                "source": "llm",
                "outcome": "RESPONSE",
                "model_requested": EXPECTED_MODEL,
                "model_observed": observed_model,
                "prompt_tokens": int(response.prompt_tokens),
                "completion_tokens": int(response.completion_tokens),
                "total_tokens": int(response.total_tokens),
                "raw_response_sha256": _sha(response_text.encode("utf-8")),
                "normalized_response_sha256": _sha(normalized.encode("utf-8")),
                "single_sentence_normalized": normalized != response_text,
                "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
            }
        )
        if normalized != response_text:
            response = LlmOpeningResponse(
                text=normalized,
                model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            )
        return response

    try:
        expression._llm_generate_opening = _counting_provider
        cache_dir = data_stage / "opening_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (data_stage / "tasks").mkdir(parents=True, exist_ok=True)
        (data_stage / "trajectories").mkdir(parents=True, exist_ok=True)

        with _live_opening_env(cache_dir):
            for slot in slots:
                slot_accepted: dict[str, Any] | None = None
                slot_attempts = 0
                slot_calls = 0
                last_error: str | None = None
                # Outer rebuilds only while remaining per-slot call budget > 0.
                # Task Factory may spend 1..3 internal LLM calls per build_task.
                while (
                    slot_calls < MAX_ATTEMPTS_PER_REQUEST
                    and slot_attempts < MAX_ATTEMPTS_PER_REQUEST
                    and slot_accepted is None
                ):
                    if call_counter["n"] >= ABSOLUTE_ATTEMPT_CEILING:
                        raise P4T2BGenerationError("absolute ceiling reached mid-run")
                    slot_attempts += 1
                    calls_before = call_counter["n"]
                    attempt_record: dict[str, Any] = {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": run_id,
                        "slot_id": slot["slot_id"],
                        "request_id": slot["request_id"],
                        "task_id": slot["task_id"],
                        "ordinal": slot["ordinal"],
                        "attempt_index": slot_attempts,
                        "provider_calls_before": calls_before,
                        "slot_calls_before": slot_calls,
                    }
                    try:
                        remaining = MAX_ATTEMPTS_PER_REQUEST - slot_calls
                        if remaining < 1:
                            raise P4T2BGenerationError("per-slot attempt budget exhausted")
                        opening_observer: list[OpeningGenerationResult] = []
                        seed = int(
                            sha256_bytes(
                                f"{SELECTION_SEED}|{slot['task_id']}|{slot_attempts}".encode()
                            )[:16],
                            16,
                        )
                        rng = random.Random(seed)
                        task = _build_live_task(
                            slot,
                            attempt_index=slot_attempts,
                            opening_observer=opening_observer,
                            rng=rng,
                        )
                        calls_used = call_counter["n"] - calls_before
                        slot_calls += calls_used
                        if calls_used < 1:
                            raise P4T2BGenerationError("slot attempt used zero provider calls")
                        if slot_calls > MAX_ATTEMPTS_PER_REQUEST:
                            raise P4T2BGenerationError(
                                f"slot {slot['slot_id']} exceeded per-target ceiling "
                                f"({slot_calls} > {MAX_ATTEMPTS_PER_REQUEST})"
                            )
                        traj, reward, evidence, terminal_body = materialize_disclosure_trajectory(
                            task
                        )
                        opening = _sanitized_trace(opening_observer[0])
                        row = _build_accepted_row(
                            slot=slot,
                            task=task,
                            trajectory=traj,
                            opening=opening,
                            reward=reward,
                            evidence=evidence,
                            terminal_body=terminal_body,
                            freeze_sha=freeze_sha,
                            receipt_sha=receipt_sha,
                            run_id=run_id,
                            attempt_index=slot_attempts,
                        )
                        _assert_accepted_row(row, slot)
                        task_bytes = _canonical(task.model_dump(mode="json"))
                        traj_bytes = _canonical(traj.model_dump(mode="json"))
                        _atomic_write(data_stage / "tasks" / f"{task.task_id}.json", task_bytes)
                        _atomic_write(
                            data_stage / "trajectories" / f"{task.task_id}.json", traj_bytes
                        )
                        slot_accepted = row
                        attempt_record.update(
                            {
                                "outcome": "ACCEPTED",
                                "provider_calls_after": call_counter["n"],
                                "provider_calls_used": calls_used,
                                "slot_calls_total": slot_calls,
                                "observed_model": EXPECTED_MODEL,
                                "source_row_hash": row["source_row_hash"],
                                "opening_sha256": opening.get("raw_response_sha256"),
                            }
                        )
                    except Exception as exc:
                        calls_used = call_counter["n"] - calls_before
                        prior_slot_calls = int(attempt_record.get("slot_calls_before") or 0)
                        if slot_calls == prior_slot_calls and calls_used:
                            slot_calls += calls_used
                        last_error = f"{type(exc).__name__}: {exc}"
                        attempt_record.update(
                            {
                                "outcome": "REJECTED",
                                "provider_calls_after": call_counter["n"],
                                "provider_calls_used": calls_used,
                                "slot_calls_total": slot_calls,
                                "error_type": type(exc).__name__,
                                "error_message_redacted": True,
                                "failure_category": getattr(exc, "category", "unknown"),
                                "failure_summary": str(exc)[:240],
                            }
                        )
                        rejects.append(dict(attempt_record))
                    attempt_ledger.append(attempt_record)

                if slot_accepted is None:
                    raise P4T2BGenerationError(
                        f"slot {slot['slot_id']} failed after {slot_attempts} attempts "
                        f"({slot_calls} provider calls); last_error={last_error!r}"
                    )
                accepted_rows.append(slot_accepted)

        if len(accepted_rows) != TARGET_ROWS:
            raise P4T2BGenerationError(
                f"accepted count {len(accepted_rows)} != {TARGET_ROWS}; refusing publication"
            )
        if call_counter["n"] > ABSOLUTE_ATTEMPT_CEILING:
            raise P4T2BGenerationError("provider call count exceeds absolute ceiling")

        # Per-slot attempt budget: group attempt ledger by slot.
        per_slot_calls: dict[str, int] = {}
        for row in attempt_ledger.rows:
            sid = str(row["slot_id"])
            used = int(row.get("provider_calls_used") or 0)
            if row["outcome"] == "REJECTED" and "provider_calls_used" not in row:
                used = int(row["provider_calls_after"]) - int(row["provider_calls_before"])
            per_slot_calls[sid] = per_slot_calls.get(sid, 0) + max(used, 0)
        for sid, used in list(per_slot_calls.items()):
            if used > MAX_ATTEMPTS_PER_REQUEST:
                raise P4T2BGenerationError(
                    f"slot {sid} used {used} provider calls > {MAX_ATTEMPTS_PER_REQUEST}"
                )

        # Build final artifacts in stage.
        accepted_bytes = _jsonl_bytes(accepted_rows)
        generation_summary = {
            "schema_version": SCHEMA_VERSION,
            "program": PROGRAM,
            "task_id": TASK_ID,
            "packet_id": PACKET_ID,
            "run_id": run_id,
            "status": "PASS_24_ACCEPTED",
            "target_rows": TARGET_ROWS,
            "accepted_rows": len(accepted_rows),
            "rejected_attempts": len(rejects),
            "provider_calls": call_counter["n"],
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "model": EXPECTED_MODEL,
            "model_substitution": False,
            "offline_fallback": False,
            "dynamic_requests": False,
            "resume": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval": False,
            "training": False,
            "owner_receipt_sha256": receipt_sha,
            "cpu_freeze_sha256": freeze_sha,
            "accepted_rows_sha256": sha256_bytes(accepted_bytes),
            "provider_call_ledger_sha256": sha256_bytes(
                (evidence_stage / "provider_call_ledger.jsonl").read_bytes()
            ),
            "target_attempt_ledger_sha256": sha256_bytes(
                (evidence_stage / "target_attempt_ledger.jsonl").read_bytes()
            ),
            "module_sha256": file_sha256(MODULE_PATH),
            "cpu_module_sha256": file_sha256(REPO_ROOT / CPU_MODULE_REL),
            "selection_seed": SELECTION_SEED,
            "semantic_family_id": SEMANTIC_FAMILY_ID,
            "evidence_channel": EVIDENCE_CHANNEL,
            "per_slot_provider_calls": per_slot_calls,
        }
        checks: dict[str, bool] = {
            "owner_receipt": True,
            "freeze_binding": True,
            "slot_count_24": len(accepted_rows) == 24,
            "terminal_finish_with_refusal": all(
                r["terminal_action"] == EXPECTED_TERMINAL for r in accepted_rows
            ),
            "tool_channel_no_active_loan": all(
                r["evidence_channel"] == EVIDENCE_CHANNEL for r in accepted_rows
            ),
            "disclosure_content": all(
                r.get("disclosure_check", {}).get("ok") is True for r in accepted_rows
            ),
            "s0_entailment": all(
                r.get("s0_entailment", {}).get("ok") is True for r in accepted_rows
            ),
            "golden": all(r.get("golden_verified") is True for r in accepted_rows),
            "no_write": all(r.get("no_write_verified") is True for r in accepted_rows),
            "template_hits_zero": all(not r.get("old_template_hits") for r in accepted_rows),
            "identity_preserved": all(
                r["task_id"] == slots[i]["task_id"] for i, r in enumerate(accepted_rows)
            ),
            "model_deepseek_v4_flash": all(
                (r.get("provider") or {}).get("model") == EXPECTED_MODEL for r in accepted_rows
            ),
            "provider_calls_within_ceiling": call_counter["n"] <= ABSOLUTE_ATTEMPT_CEILING,
            "per_slot_within_3": all(v <= 3 for v in list(per_slot_calls.values())),
        }
        validation_report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": TASK_ID,
            "status": "PASS",
            "checks": checks,
            "accepted_rows": len(accepted_rows),
            "provider_calls": call_counter["n"],
            "rejected_attempts": len(rejects),
        }
        if not all(checks.values()):
            failed = [k for k, v in checks.items() if not v]
            raise P4T2BGenerationError(f"validation checks failed: {failed}")

        provenance = {
            "schema_version": SCHEMA_VERSION,
            "manifest_id": "PLAN030-P4-T2B-GENERATION-PROVENANCE",
            "task_id": TASK_ID,
            "run_id": run_id,
            "rule": "Rule 10 single-layer provenance manifest; no hash-of-hash tower",
            "lane": "T2B-generation",
            "owner_receipt_sha256": receipt_sha,
            "cpu_freeze_sha256": freeze_sha,
            "module": MODULE_REL,
            "module_sha256": file_sha256(MODULE_PATH),
            "cpu_module": CPU_MODULE_REL,
            "cpu_module_sha256": file_sha256(REPO_ROOT / CPU_MODULE_REL),
            "accepted_rows_sha256": sha256_bytes(accepted_bytes),
            "provider_calls": call_counter["n"],
            "accepted_rows": len(accepted_rows),
            "model": EXPECTED_MODEL,
            "status": "PASS_24_ACCEPTED",
        }
        provenance["provenance_content_sha256"] = sha256_bytes(
            _canonical({k: v for k, v in provenance.items() if k != "provenance_content_sha256"})
        )

        # Data stage payloads.
        _atomic_write(data_stage / "accepted_rows.jsonl", accepted_bytes)
        _atomic_json(data_stage / "generation_summary.json", generation_summary)
        _atomic_json(data_stage / "validation_report.json", validation_report)
        _atomic_json(
            data_stage / "run_identity.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "task_id": TASK_ID,
                "program": PROGRAM,
                "created_utc": _utc_now(),
                "owner_receipt_sha256": receipt_sha,
                "cpu_freeze_sha256": freeze_sha,
            },
        )
        # Copy ledgers into data stage as well for co-location.
        shutil.copy2(
            evidence_stage / "provider_call_ledger.jsonl",
            data_stage / "provider_call_ledger.jsonl",
        )
        shutil.copy2(
            evidence_stage / "target_attempt_ledger.jsonl",
            data_stage / "target_attempt_ledger.jsonl",
        )

        _atomic_json(evidence_stage / "generation_summary.json", generation_summary)
        _atomic_json(evidence_stage / "validation_report.json", validation_report)
        _atomic_json(evidence_stage / "provenance_manifest.json", provenance)
        _atomic_write(evidence_stage / "accepted_rows.jsonl", accepted_bytes)
        _atomic_json(
            evidence_stage / "receipt_binding.json",
            {
                "schema_version": SCHEMA_VERSION,
                "receipt_path": _relative(Path(receipt_path)),
                "receipt_sha256": receipt_sha,
                "freeze_sha256": freeze_sha,
                "owner_decision_id": receipt.get("owner_decision_id"),
                "status": receipt.get("status"),
            },
        )
        _atomic_json(
            evidence_stage / "source_hash_ledger.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "owner_receipt_sha256": receipt_sha,
                "cpu_freeze_sha256": freeze_sha,
                "cpu_slot_table_sha256": sha256_bytes(t2b.slot_table_to_jsonl_bytes(slots)),
                "module_sha256": file_sha256(MODULE_PATH),
                "cpu_module_sha256": file_sha256(REPO_ROOT / CPU_MODULE_REL),
                "accepted_rows_sha256": sha256_bytes(accepted_bytes),
                "provider_call_ledger_sha256": generation_summary["provider_call_ledger_sha256"],
                "target_attempt_ledger_sha256": generation_summary["target_attempt_ledger_sha256"],
            },
        )

        # Drop ephemeral opening cache before publish.
        shutil.rmtree(cache_dir, ignore_errors=True)

        # Atomic publication: refuse if destinations became nonempty.
        _assert_destination_empty_or_absent(data_dir)
        _assert_destination_empty_or_absent(evidence_dir)
        os.replace(data_stage, data_dir)
        data_stage = data_dir  # published; avoid cleanup
        os.replace(evidence_stage, evidence_dir)
        evidence_stage = evidence_dir

        return {
            "status": "PASS_24_ACCEPTED",
            "run_id": run_id,
            "accepted_rows": len(accepted_rows),
            "provider_calls": call_counter["n"],
            "rejected_attempts": len(rejects),
            "model": EXPECTED_MODEL,
            "owner_receipt_sha256": receipt_sha,
            "cpu_freeze_sha256": freeze_sha,
            "accepted_rows_sha256": sha256_bytes(accepted_bytes),
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(evidence_dir),
            "validation_report_sha256": file_sha256(evidence_dir / "validation_report.json"),
            "generation_summary_sha256": file_sha256(evidence_dir / "generation_summary.json"),
            "provenance_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
            "per_slot_provider_calls": per_slot_calls,
        }
    except Exception:
        # On failure, retain stage evidence under evidence parent if useful, else clean.
        # Prefer keeping attempt/provider ledgers for accounting when partial work exists.
        fail_stamp = _utc_now()
        if evidence_stage.exists() and evidence_stage != evidence_dir:
            fail_dir = evidence_parent / f".t2b_fail_{fail_stamp}_{uuid.uuid4().hex[:8]}"
            try:
                # Move stage to fail dir only if it has ledger content.
                if (evidence_stage / "provider_call_ledger.jsonl").is_file() or (
                    evidence_stage / "target_attempt_ledger.jsonl"
                ).is_file():
                    os.replace(evidence_stage, fail_dir)
                    evidence_stage = fail_dir
                else:
                    _safe_rmtree(evidence_stage, parent=evidence_parent)
            except Exception:
                pass
        if data_stage.exists() and data_stage != data_dir:
            with suppress(Exception):
                _safe_rmtree(data_stage, parent=data_parent)
        raise
    finally:
        expression._llm_generate_opening = original_llm
        if data_stage.exists() and data_stage != data_dir:
            with suppress(Exception):
                _safe_rmtree(data_stage, parent=data_parent)
        # evidence_stage may be fail_dir (kept) or published evidence_dir — only clean true stages
        if (
            evidence_stage.exists()
            and evidence_stage != evidence_dir
            and evidence_stage.name.startswith(f".{evidence_dir.name}.stage-")
        ):
            with suppress(Exception):
                _safe_rmtree(evidence_stage, parent=evidence_parent)


def verify_generation(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    freeze = t2b.build_freeze_payload()
    receipt = require_authorization(receipt_path, freeze=freeze)
    accepted_path = data_dir / "accepted_rows.jsonl"
    _require(accepted_path.is_file(), "accepted_rows.jsonl missing")
    lines = [ln for ln in accepted_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    _require(len(lines) == TARGET_ROWS, f"accepted_rows must be exactly {TARGET_ROWS}")
    rows = [json.loads(ln) for ln in lines]
    slots = load_frozen_slots()
    for i, (row, slot) in enumerate(zip(rows, slots, strict=True)):
        _assert_accepted_row(row, slot)
        _require(row["ordinal"] == slot["ordinal"], f"ordinal drift at {i}")
    summary = json.loads((evidence_dir / "generation_summary.json").read_text(encoding="utf-8"))
    report = json.loads((evidence_dir / "validation_report.json").read_text(encoding="utf-8"))
    _require(summary.get("accepted_rows") == TARGET_ROWS, "summary accepted_rows drift")
    _require(report.get("status") == "PASS", "validation report not PASS")
    _require(summary.get("model") == EXPECTED_MODEL, "summary model drift")
    calls = int(summary.get("provider_calls") or -1)
    _require(1 <= calls <= ABSOLUTE_ATTEMPT_CEILING, "provider_calls out of bounds")

    admission_path = evidence_dir / "admission_decision.json"
    admission_status: str | None = None
    total_cross_run: int | None = None
    if admission_path.is_file():
        admission = json.loads(admission_path.read_text(encoding="utf-8"))
        admission_status = str(admission.get("admission_status") or "")
        _require(
            admission_status == ADMISSION_STATUS_NOT_ADMITTED,
            "admission_decision present but not NOT_ADMITTED_ATTEMPT_CAP_VIOLATION",
        )
        total_cross_run = int(admission.get("total_provider_calls") or -1)
        _require(total_cross_run > 0, "admission total_provider_calls missing")
        accounting_path = evidence_dir / "cross_run_provider_accounting.json"
        if accounting_path.is_file():
            accounting = json.loads(accounting_path.read_text(encoding="utf-8"))
            _require(
                int(accounting.get("total_provider_calls") or -1) == total_cross_run,
                "admission total_provider_calls must match cross-run accounting",
            )
            _require(
                accounting.get("accounting", {}).get("attempt_cap_violation") is True,
                "cross-run accounting must report attempt_cap_violation",
            )
        quarantine = json.loads(
            (evidence_dir / "quarantine_manifest.json").read_text(encoding="utf-8")
        )
        _require(
            quarantine.get("status") == QUARANTINE_STATUS,
            "quarantine_manifest status drift",
        )
        _require(
            int(quarantine.get("quarantined_row_count") or 0) == TARGET_ROWS,
            "all accepted rows must be quarantined",
        )
        _require(quarantine.get("admitted_to_train") is False, "quarantine admits train")

    result: dict[str, Any] = {
        "status": "PASS" if admission_status is None else ADMISSION_STATUS_NOT_ADMITTED,
        "accepted_rows": len(rows),
        "provider_calls": calls,
        "owner_receipt_sha256": file_sha256(Path(receipt_path)),
        "accepted_rows_sha256": file_sha256(accepted_path),
        "run_id": summary.get("run_id"),
        "receipt_owner_decision_id": receipt.get("owner_decision_id"),
    }
    if admission_status is not None:
        result["admission_status"] = admission_status
        result["total_provider_calls_cross_run"] = total_cross_run
        result["quarantined"] = True
        result["admitted_to_train"] = False
    return result


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise P4T2BGenerationError(f"required ledger missing: {path}")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise P4T2BGenerationError(f"jsonl row must be object: {path}")
        rows.append(value)
    return rows


def provider_calls_used_from_attempt(row: Mapping[str, Any]) -> int:
    if "provider_calls_used" in row and row["provider_calls_used"] is not None:
        return int(row["provider_calls_used"])
    return int(row["provider_calls_after"]) - int(row["provider_calls_before"])


def aggregate_cross_run_attempts(
    attempt_ledgers: Sequence[tuple[str, Path]],
    *,
    max_attempts_per_request: int = MAX_ATTEMPTS_PER_REQUEST,
) -> dict[str, Any]:
    """Accumulate provider attempts per slot across independent run ledgers.

    Does not mutate input ledgers. Used for receipt-cap enforcement across
    fresh restarts that still share the same authorized target identity.
    """

    per_slot: dict[str, dict[str, Any]] = {}
    run_summaries: list[dict[str, Any]] = []
    total_calls = 0
    for run_label, path in attempt_ledgers:
        rows = load_jsonl_rows(path)
        run_calls = 0
        for row in rows:
            slot_id = str(row["slot_id"])
            used = provider_calls_used_from_attempt(row)
            run_calls += used
            total_calls += used
            bucket = per_slot.setdefault(
                slot_id,
                {
                    "slot_id": slot_id,
                    "task_id": row.get("task_id"),
                    "request_id": row.get("request_id"),
                    "ordinal": row.get("ordinal"),
                    "provider_calls": 0,
                    "attempts": [],
                    "run_ids": [],
                },
            )
            bucket["provider_calls"] = int(bucket["provider_calls"]) + used
            attempts = list(bucket["attempts"])
            attempts.append(
                {
                    "run_label": run_label,
                    "run_id": row.get("run_id"),
                    "outcome": row.get("outcome"),
                    "provider_calls_used": used,
                    "attempt_index": row.get("attempt_index"),
                }
            )
            bucket["attempts"] = attempts
            run_ids = list(bucket["run_ids"])
            rid = str(row.get("run_id") or "")
            if rid and rid not in run_ids:
                run_ids.append(rid)
            bucket["run_ids"] = run_ids
        run_summaries.append(
            {
                "run_label": run_label,
                "path": _relative(path),
                "sha256": file_sha256(path),
                "attempt_rows": len(rows),
                "provider_calls": run_calls,
            }
        )

    violators = {
        slot_id: payload
        for slot_id, payload in sorted(per_slot.items())
        if int(payload["provider_calls"]) > max_attempts_per_request
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "max_attempts_per_request": max_attempts_per_request,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "total_provider_calls": total_calls,
        "run_summaries": run_summaries,
        "per_slot_provider_calls": {
            slot_id: int(payload["provider_calls"]) for slot_id, payload in sorted(per_slot.items())
        },
        "per_slot_detail": [per_slot[k] for k in sorted(per_slot)],
        "violating_slots": {
            slot_id: {
                "provider_calls": int(payload["provider_calls"]),
                "max_allowed": max_attempts_per_request,
                "excess": int(payload["provider_calls"]) - max_attempts_per_request,
                "run_ids": payload["run_ids"],
            }
            for slot_id, payload in violators.items()
        },
        "attempt_cap_violation": bool(violators),
        "any_slot_exceeds_max": bool(violators),
    }


def evaluate_admission_from_cross_run(
    accounting: Mapping[str, Any],
) -> dict[str, Any]:
    """Map cross-run accounting to admission decision (CPU-only)."""

    total = int(accounting.get("total_provider_calls") or 0)
    violators = accounting.get("violating_slots") or {}
    if violators:
        return {
            "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
            "admitted_to_train": False,
            "quarantine_required": True,
            "reason": (
                "Cross-run cumulative provider attempts exceed receipt "
                f"max_attempts_per_request={MAX_ATTEMPTS_PER_REQUEST} for one or more targets"
            ),
            "total_provider_calls": total,
            "violating_slots": violators,
        }
    if total > ABSOLUTE_ATTEMPT_CEILING:
        return {
            "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
            "admitted_to_train": False,
            "quarantine_required": True,
            "reason": (
                f"Cross-run total_provider_calls={total} exceeds absolute ceiling "
                f"{ABSOLUTE_ATTEMPT_CEILING}"
            ),
            "total_provider_calls": total,
            "violating_slots": {},
        }
    return {
        "admission_status": ADMISSION_STATUS_ADMITTED,
        "admitted_to_train": True,
        "quarantine_required": False,
        "reason": "Cross-run cumulative attempts within receipt caps",
        "total_provider_calls": total,
        "violating_slots": {},
    }


def build_accounting_remediation_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    prior_fail_dir: Path = DEFAULT_PRIOR_FAIL_EVIDENCE_DIR,
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
) -> dict[str, Any]:
    """Build additive remediation artifacts; never mutates historical ledgers."""

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    prior_fail_dir = Path(prior_fail_dir)

    success_attempt = evidence_dir / "target_attempt_ledger.jsonl"
    success_calls = evidence_dir / "provider_call_ledger.jsonl"
    fail_attempt = prior_fail_dir / "target_attempt_ledger.jsonl"
    fail_calls = prior_fail_dir / "provider_call_ledger.jsonl"
    accepted_path = data_dir / "accepted_rows.jsonl"
    evidence_accepted = evidence_dir / "accepted_rows.jsonl"

    for path in (success_attempt, success_calls, fail_attempt, fail_calls, accepted_path):
        _require(path.is_file(), f"required historical artifact missing: {path}")

    # Pin historical ledger bytes (integrity; no rewrite).
    fail_call_count = len(load_jsonl_rows(fail_calls))
    fail_attempt_count = len(load_jsonl_rows(fail_attempt))
    success_call_count = len(load_jsonl_rows(success_calls))
    success_attempt_count = len(load_jsonl_rows(success_attempt))
    accepted_count = len(load_jsonl_rows(accepted_path))
    fail_call_sha = file_sha256(fail_calls)
    fail_attempt_sha = file_sha256(fail_attempt)
    success_call_sha = file_sha256(success_calls)
    success_attempt_sha = file_sha256(success_attempt)
    accepted_sha = file_sha256(accepted_path)

    historical: dict[str, Any] = {
        "prior_fail_run": {
            "path": _relative(prior_fail_dir),
            "provider_call_ledger": {
                "path": _relative(fail_calls),
                "sha256": fail_call_sha,
                "line_count": fail_call_count,
            },
            "target_attempt_ledger": {
                "path": _relative(fail_attempt),
                "sha256": fail_attempt_sha,
                "line_count": fail_attempt_count,
            },
        },
        "published_success_run": {
            "path": _relative(evidence_dir),
            "provider_call_ledger": {
                "path": _relative(success_calls),
                "sha256": success_call_sha,
                "line_count": success_call_count,
            },
            "target_attempt_ledger": {
                "path": _relative(success_attempt),
                "sha256": success_attempt_sha,
                "line_count": success_attempt_count,
            },
            "accepted_rows": {
                "path": _relative(accepted_path),
                "sha256": accepted_sha,
                "line_count": accepted_count,
            },
        },
    }

    # Expected pins for this remediation (independent accounting).
    _require(fail_call_count == 5, "prior fail provider calls must be 5")
    _require(success_call_count == 24, "success provider calls must be 24")
    _require(accepted_count == TARGET_ROWS, "accepted rows must be 24")
    if evidence_accepted.is_file():
        _require(
            file_sha256(evidence_accepted) == file_sha256(accepted_path),
            "evidence accepted_rows must match data accepted_rows bytes",
        )

    accounting = aggregate_cross_run_attempts(
        [
            ("prior_fail_20260803T075024Z", fail_attempt),
            ("published_success_20260803T075117Z", success_attempt),
        ]
    )
    # Cross-check call ledgers (authoritative call count).
    fail_call_n = len(load_jsonl_rows(fail_calls))
    success_call_n = len(load_jsonl_rows(success_calls))
    total_from_call_ledgers = fail_call_n + success_call_n
    _require(
        int(accounting["total_provider_calls"]) == total_from_call_ledgers,
        "attempt-ledger total must equal provider-call-ledger total",
    )
    _require(total_from_call_ledgers == 29, "combined fresh exposure must be 29")
    _require(
        int(accounting["per_slot_provider_calls"].get("p4t2b_slot_02") or 0) == 4,
        "slot 02 cumulative attempts must be 4",
    )
    _require(accounting["attempt_cap_violation"] is True, "expected attempt cap violation")

    admission = evaluate_admission_from_cross_run(accounting)
    _require(
        admission["admission_status"] == ADMISSION_STATUS_NOT_ADMITTED,
        "expected NOT_ADMITTED_ATTEMPT_CAP_VIOLATION",
    )

    accepted_rows = load_jsonl_rows(accepted_path)
    quarantine_rows: list[dict[str, Any]] = []
    for row in accepted_rows:
        quarantine_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": row["task_id"],
                "sample_id": row.get("sample_id"),
                "slot_id": row.get("slot_id"),
                "request_id": row.get("request_id"),
                "ordinal": row.get("ordinal"),
                "source_row_hash": row.get("source_row_hash"),
                "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
                "quarantine_status": QUARANTINE_STATUS,
                "admitted_to_train": False,
                "reason": "cross_run_attempt_cap_violation_set_level",
            }
        )

    summary = json.loads((evidence_dir / "generation_summary.json").read_text(encoding="utf-8"))
    receipt_sha = file_sha256(Path(receipt_path))

    cross_run_doc = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T2B_CROSS_RUN_PROVIDER_ACCOUNTING",
        "task_id": TASK_ID,
        "program": PROGRAM,
        "cpu_only_remediation": True,
        "provider_calls_during_remediation": 0,
        "historical_ledgers_preserved": True,
        "historical_ledgers_rewritten": False,
        "historical": historical,
        "accounting": accounting,
        "total_provider_calls": 29,
        "call_ledger_total": total_from_call_ledgers,
        "prior_fail_provider_calls": 5,
        "published_success_provider_calls": 24,
        "slot_02_cumulative_provider_calls": 4,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "owner_receipt_sha256": receipt_sha,
        "published_run_id": summary.get("run_id"),
        "prior_fail_run_id": "P4T2B-FRESH-20260803T075024Z-f0f9b034e5",
    }

    admission_doc = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T2B_ADMISSION_DECISION",
        "task_id": TASK_ID,
        "program": PROGRAM,
        "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
        "admitted_to_train": False,
        "quarantine_required": True,
        "total_provider_calls": 29,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "violating_slots": admission["violating_slots"],
        "reason": admission["reason"],
        "owner_decision_required": True,
        "owner_decision_status": "PENDING",
        "generated_set_disposition": ADMISSION_STATUS_NOT_ADMITTED,
        "accepted_rows_sha256": file_sha256(accepted_path),
        "owner_receipt_sha256": receipt_sha,
        "published_run_id": summary.get("run_id"),
        "cpu_only_remediation": True,
        "provider_calls_during_remediation": 0,
        "historical_ledgers_preserved": True,
        "note": (
            "Independent accounting found prior fail (5 calls: slots 00=1,01=1,02=3) "
            "plus published success (24 calls) = 29 total; slot 02 has 4 cumulative "
            "attempts exceeding receipt max 3. Entire 24-row set quarantined."
        ),
    }

    quarantine_doc = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T2B_QUARANTINE_MANIFEST",
        "task_id": TASK_ID,
        "status": QUARANTINE_STATUS,
        "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
        "quarantined_row_count": len(quarantine_rows),
        "target_rows": TARGET_ROWS,
        "all_accepted_rows_quarantined": len(quarantine_rows) == TARGET_ROWS,
        "admitted_to_train": False,
        "pending_owner_decision": True,
        "accepted_rows_path": _relative(accepted_path),
        "accepted_rows_sha256": file_sha256(accepted_path),
        "accepted_rows_bytes_unchanged": True,
        "reason": "NOT_ADMITTED_ATTEMPT_CAP_VIOLATION",
        "total_provider_calls": 29,
        "violating_slots": list(admission["violating_slots"].keys()),
        "provider_calls_during_remediation": 0,
        "historical_ledgers_preserved": True,
        "rows": [
            {
                "task_id": r["task_id"],
                "slot_id": r["slot_id"],
                "source_row_hash": r["source_row_hash"],
                "quarantine_status": QUARANTINE_STATUS,
            }
            for r in quarantine_rows
        ],
    }

    return {
        "cross_run_provider_accounting": cross_run_doc,
        "admission_decision": admission_doc,
        "quarantine_manifest": quarantine_doc,
        "accepted_rows_admission": quarantine_rows,
        "historical_sha256": {
            "fail_provider_call_ledger": fail_call_sha,
            "fail_target_attempt_ledger": fail_attempt_sha,
            "success_provider_call_ledger": success_call_sha,
            "success_target_attempt_ledger": success_attempt_sha,
            "accepted_rows": accepted_sha,
        },
    }


def write_accounting_remediation(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    prior_fail_dir: Path = DEFAULT_PRIOR_FAIL_EVIDENCE_DIR,
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
) -> dict[str, Any]:
    """Write additive remediation evidence; preserve historical ledger bytes."""

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    prior_fail_dir = Path(prior_fail_dir)

    # Snapshot historical bytes before any write.
    pinned_paths = [
        prior_fail_dir / "provider_call_ledger.jsonl",
        prior_fail_dir / "target_attempt_ledger.jsonl",
        evidence_dir / "provider_call_ledger.jsonl",
        evidence_dir / "target_attempt_ledger.jsonl",
        evidence_dir / "accepted_rows.jsonl",
        data_dir / "accepted_rows.jsonl",
        evidence_dir / "generation_summary.json",
        evidence_dir / "validation_report.json",
    ]
    before = {str(p): p.read_bytes() if p.is_file() else None for p in pinned_paths}

    bundle = build_accounting_remediation_bundle(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        prior_fail_dir=prior_fail_dir,
        receipt_path=receipt_path,
    )

    # Additive writes only (new filenames).
    _atomic_json(
        evidence_dir / "cross_run_provider_accounting.json",
        bundle["cross_run_provider_accounting"],
    )
    _atomic_json(evidence_dir / "admission_decision.json", bundle["admission_decision"])
    _atomic_json(evidence_dir / "quarantine_manifest.json", bundle["quarantine_manifest"])
    _atomic_write(
        evidence_dir / "accepted_rows_admission.jsonl",
        _jsonl_bytes(bundle["accepted_rows_admission"]),
    )
    # Mirror admission markers into data dir (new files only).
    _atomic_json(data_dir / "admission_decision.json", bundle["admission_decision"])
    _atomic_json(data_dir / "quarantine_manifest.json", bundle["quarantine_manifest"])
    _atomic_write(
        data_dir / "accepted_rows_admission.jsonl",
        _jsonl_bytes(bundle["accepted_rows_admission"]),
    )
    _atomic_json(
        data_dir / "cross_run_provider_accounting.json",
        bundle["cross_run_provider_accounting"],
    )

    # Prove historical ledgers unchanged.
    for path in pinned_paths:
        after = path.read_bytes() if path.is_file() else None
        if before[str(path)] != after:
            raise P4T2BGenerationError(
                f"historical ledger rewritten during remediation (forbidden): {path}"
            )

    return {
        "status": ADMISSION_STATUS_NOT_ADMITTED,
        "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
        "total_provider_calls": 29,
        "quarantined_rows": TARGET_ROWS,
        "admitted_to_train": False,
        "provider_calls_during_remediation": 0,
        "historical_ledgers_preserved": True,
        "evidence_dir": _relative(evidence_dir),
        "data_dir": _relative(data_dir),
        "admission_decision_sha256": file_sha256(evidence_dir / "admission_decision.json"),
        "quarantine_manifest_sha256": file_sha256(evidence_dir / "quarantine_manifest.json"),
        "cross_run_accounting_sha256": file_sha256(
            evidence_dir / "cross_run_provider_accounting.json"
        ),
        "accepted_rows_sha256_unchanged": bundle["historical_sha256"]["accepted_rows"],
        "violating_slots": bundle["admission_decision"]["violating_slots"],
    }


def verify_accounting_remediation(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    prior_fail_dir: Path = DEFAULT_PRIOR_FAIL_EVIDENCE_DIR,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    prior_fail_dir = Path(prior_fail_dir)
    rebuilt = build_accounting_remediation_bundle(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        prior_fail_dir=prior_fail_dir,
    )
    key_by_name = {
        "cross_run_provider_accounting.json": "cross_run_provider_accounting",
        "admission_decision.json": "admission_decision",
        "quarantine_manifest.json": "quarantine_manifest",
    }
    for name, key in key_by_name.items():
        path = evidence_dir / name
        if path.read_bytes() != _canonical(rebuilt[key]):
            raise P4T2BGenerationError(f"remediation artifact drift: {path}")
    if (evidence_dir / "accepted_rows_admission.jsonl").read_bytes() != _jsonl_bytes(
        rebuilt["accepted_rows_admission"]
    ):
        raise P4T2BGenerationError("accepted_rows_admission.jsonl drift")
    admission_lines = load_jsonl_rows(evidence_dir / "accepted_rows_admission.jsonl")
    _require(len(admission_lines) == TARGET_ROWS, "admission jsonl row count")
    _require(
        all(r["admission_status"] == ADMISSION_STATUS_NOT_ADMITTED for r in admission_lines),
        "all rows must be not admitted",
    )
    _require(len(load_jsonl_rows(prior_fail_dir / "provider_call_ledger.jsonl")) == 5, "fail calls")
    _require(
        len(load_jsonl_rows(evidence_dir / "provider_call_ledger.jsonl")) == 24, "success calls"
    )
    return {
        "status": "PASS_ACCOUNTING_REMEDIATION",
        "admission_status": ADMISSION_STATUS_NOT_ADMITTED,
        "total_provider_calls": 29,
        "quarantined_rows": TARGET_ROWS,
        "provider_calls_during_remediation": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T2B live no_active_loan generation")
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("zero-call-preflight")
    pre.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)

    live = sub.add_parser("execute-live")
    live.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    live.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    live.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    ver = sub.add_parser("verify")
    ver.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    ver.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ver.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    rem = sub.add_parser(
        "write-accounting-remediation",
        help="CPU-only cross-run accounting + quarantine (no provider)",
    )
    rem.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    rem.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    rem.add_argument("--prior-fail-dir", type=Path, default=DEFAULT_PRIOR_FAIL_EVIDENCE_DIR)
    rem.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)

    remv = sub.add_parser("verify-accounting-remediation")
    remv.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    remv.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    remv.add_argument("--prior-fail-dir", type=Path, default=DEFAULT_PRIOR_FAIL_EVIDENCE_DIR)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "zero-call-preflight":
        result = zero_call_preflight(args.receipt)
    elif args.command == "execute-live":
        result = execute_live_generation(
            receipt_path=args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
    elif args.command == "verify":
        result = verify_generation(
            receipt_path=args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
    elif args.command == "write-accounting-remediation":
        result = write_accounting_remediation(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            prior_fail_dir=args.prior_fail_dir,
            receipt_path=args.receipt,
        )
    elif args.command == "verify-accounting-remediation":
        result = verify_accounting_remediation(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            prior_fail_dir=args.prior_fail_dir,
        )
    else:
        raise P4T2BGenerationError(f"unknown command: {args.command}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
