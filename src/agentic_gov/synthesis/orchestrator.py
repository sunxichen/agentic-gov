"""U13 trajectory synthesis: per-task loop + batch orchestrator.

Implements phase2-pipeline-architecture.md §5.1 (synthesize_trajectory),
§5.4 (concurrency / asyncio + semaphore), §5.5 (failure handling +
checkpoint + diagnose + report), and Step 5.1 (B1-B6 robustness hardening).

Frozen contracts:
  - C1   — User prompt loads same triggers as RPCR (renderer side).
  - C4   — Agent prompt renders ``policy_params`` (renderer side).
  - M-1  — Adversarial branch reads ``task.metadata.adversarial_flag``
           (renderer side).
  - sandbox policy match — ``policy_id`` / ``policy_version`` checked
           against the bundle BEFORE any teacher call (this file).
  - L0 parser — assistant emission must parse to <analysis>/<action>; on
           failure the whole task is re-tried up to ``parse_max_retries``
           times, then dropped (this file, ``synthesize_trajectory``).
  - B1   — SynthesisMode controls offline/stub/fallback guards.
  - B2   — Compound checkpoint key (task + models + templates + config +
           sampling plan hash).
  - B3   — --resume / --retry-failed semantics for batch runs.
  - B4   — Diagnose pool for failed outcomes.
  - B5   — LLM call audit + structured batch report.
  - B6   — policy_mismatch outcome-ized (never kills whole batch).
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as _dt
import hashlib
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_gov.l3_tagger import tag_trajectory as _tag_trajectory
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    SynthesisMetadata,
    ToolTurn,
    Trajectory,
    Turn,
    UserTurn,
)
from agentic_gov.synthesis.errors import (
    ParseError,
    PolicyMismatchError,
    SynthesisMode,
    TeacherClientError,
)
from agentic_gov.synthesis.llm_client import (
    AbstractTeacher,
    StubTeacher,
    TeacherCall,
    call_with_retry,
)
from agentic_gov.synthesis.parser import is_action_only, parse_analysis_action
from agentic_gov.synthesis.prompt_renderer import (
    AGENT_TEMPLATE_VERSION,
    USER_TEMPLATE_VERSION,
    render_agent_prompt,
    render_user_prompt,
)

DEFAULT_MAX_TURNS = 30
DEFAULT_PARSE_RETRIES = 3
DEFAULT_TURN_PARSE_RETRIES = 2
DEFAULT_SEMANTIC_RETRIES = 2
DEFAULT_CHECKPOINT_EVERY = 500
DEFAULT_AGENT_MAX_TOKENS = 1600
DEFAULT_USER_MAX_TOKENS = 300

# PR-6.2.5: write-class tools whose duplicate execution is blocked by the
# semantic guard.  Only tools that persist state in the sandbox (submit_*)
# are included — read-only tools like ``get_balance`` are safe to repeat.
_WRITE_TOOLS = frozenset(
    {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
)

# Identity-related keywords in Ask_User body text that trigger the
# post-submit semantic guard (PR-6.2.5 §7.5).
_IDENTITY_KEYWORDS = frozenset({"身份证", "证件号", "身份", "id_number", "证件号码", "身份号"})

RETRYABLE_TRANSIENT_CATEGORIES = frozenset(
    {
        "network",
        "timeout",
        "rate_limit",
        "empty_response",
        "insufficient_system_resource",
        "transient",
    }
)


def _resolve_default_mode() -> SynthesisMode:
    raw = os.environ.get("AGENTIC_GOV_SYNTHESIS_MODE", "").strip().lower()
    if raw == "offline_test":
        return SynthesisMode.OFFLINE_TEST
    if raw == "llm_then_offline_metered":
        return SynthesisMode.LLM_THEN_OFFLINE_METERED
    return SynthesisMode.LLM_REQUIRED


@dataclass(frozen=True)
class SynthesisConfig:
    max_turns: int = DEFAULT_MAX_TURNS
    parse_max_retries: int = DEFAULT_PARSE_RETRIES
    turn_parse_max_retries: int = DEFAULT_TURN_PARSE_RETRIES
    semantic_max_retries: int = DEFAULT_SEMANTIC_RETRIES
    api_max_retries: int = 3
    agent_max_tokens: int = DEFAULT_AGENT_MAX_TOKENS
    user_max_tokens: int = DEFAULT_USER_MAX_TOKENS
    agent_thinking_enabled: bool = False
    user_thinking_enabled: bool = False
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY
    concurrency: int = 8
    agent_template_version: str = AGENT_TEMPLATE_VERSION
    user_template_version: str = USER_TEMPLATE_VERSION
    agent_system_prompt: str = (
        "你是一位政务办事助手。严格按照 prompt 中的 <analysis>/<action> 格式输出。"
    )
    user_system_prompt: str = "你在扮演真实办事群众。直接输出一句话，不要解释、不要标记。"
    sandbox_version: str | None = None
    mode: SynthesisMode = field(default_factory=_resolve_default_mode)

    def config_hash(self) -> str:
        """Deterministic hash of synthesis configuration."""
        payload = json.dumps(
            {
                "max_turns": self.max_turns,
                "parse_max_retries": self.parse_max_retries,
                "turn_parse_max_retries": self.turn_parse_max_retries,
                "semantic_max_retries": self.semantic_max_retries,
                "api_max_retries": self.api_max_retries,
                "agent_max_tokens": self.agent_max_tokens,
                "user_max_tokens": self.user_max_tokens,
                "agent_thinking_enabled": self.agent_thinking_enabled,
                "user_thinking_enabled": self.user_thinking_enabled,
                "agent_template_version": self.agent_template_version,
                "user_template_version": self.user_template_version,
                "agent_system_prompt": self.agent_system_prompt,
                "user_system_prompt": self.user_system_prompt,
                "sandbox_version": self.sandbox_version,
                "mode": self.mode.value,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class SandboxBuildResult:
    sandbox: Sandbox
    api_specs: dict[str, ApiSpec]
    policy_card: PolicyCard


@dataclass
class SynthesisOutcome:
    """Result envelope for one task synthesis attempt."""

    task_id: str
    # Status values: "ok" | "overlong" | "parse_failed" | "api_failed"
    #                | "policy_mismatch" | "semantic_failed"
    status: str
    trajectory: Trajectory | None = None
    error: str | None = None
    parse_retry_count: int = 0
    api_retry_count: int = 0
    error_category: str | None = None
    retryable: bool = False
    task_type: str | None = None


# ---------------------------------------------------------------- diagnose


@dataclass
class DiagnoseRecord:
    """Step 5.1 B4: per-task failure diagnostic record."""

    task_id: str
    checkpoint_key: str
    status: str
    failure_stage: str | None = None
    error_category: str | None = None
    error_message: str | None = None
    retryable: bool = False
    teacher_role: str | None = None
    model: str | None = None
    prompt_template_version: str | None = None
    prompt_hash: str | None = None
    raw_response_path: str | None = None
    parse_retry_count: int = 0
    api_retry_count: int = 0
    latency_ms: float | None = None
    timestamp: str = field(default_factory=lambda: _dt.datetime.now(tz=_dt.UTC).isoformat())


# ---------------------------------------------------------------- call audit


@dataclass
class CallAuditRecord:
    """Step 5.1 B5: per-teacher-call audit record."""

    role: str
    model: str
    prompt_hash: str
    template_version: str
    attempt_count: int
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error_category: str | None = None
    raw_prompt_path: str | None = None
    raw_response_path: str | None = None


# ---------------------------------------------------------------- batch report


@dataclass
class BatchReport:
    """Step 5.1 B5: aggregated batch synthesis report."""

    total_tasks: int
    completed: int = 0
    skipped: int = 0
    retried: int = 0
    failed: int = 0
    attempts_distribution: dict[int, int] = field(default_factory=dict)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    parse_fail_count: int = 0
    semantic_fail_count: int = 0
    network_fail_count: int = 0
    fatal_fail_count: int = 0
    empty_response_count: int = 0
    offline_fallback_count: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    total_tokens_total: int = 0
    cost_estimate: float = 0.0
    by_task_type: dict[str, dict[str, int]] = field(default_factory=dict)
    by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    by_teacher_role: dict[str, dict[str, int]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "completed": self.completed,
            "skipped": self.skipped,
            "retried": self.retried,
            "failed": self.failed,
            "attempts_distribution": self.attempts_distribution,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "parse_fail_count": self.parse_fail_count,
            "semantic_fail_count": self.semantic_fail_count,
            "network_fail_count": self.network_fail_count,
            "fatal_fail_count": self.fatal_fail_count,
            "empty_response_count": self.empty_response_count,
            "offline_fallback_count": self.offline_fallback_count,
            "prompt_tokens_total": self.prompt_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "total_tokens_total": self.total_tokens_total,
            "cost_estimate": self.cost_estimate,
            "by_task_type": self.by_task_type,
            "by_model": self.by_model,
            "by_teacher_role": self.by_teacher_role,
            "errors": self.errors,
        }


# ---------------------------------------------------------------- helpers


def _validate_policy_match(
    task: CanonicalTask,
    policy_card: PolicyCard,
) -> None:
    if task.policy_id != policy_card.policy_id or task.policy_version != policy_card.policy_version:
        raise PolicyMismatchError(
            f"task {task.task_id}: policy mismatch — "
            f"task=({task.policy_id!r},{task.policy_version!r}) "
            f"vs sandbox bundle=({policy_card.policy_id!r},{policy_card.policy_version!r})"
        )


def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.UTC).isoformat()


def _opening_user_turn(task: CanonicalTask) -> UserTurn:
    return UserTurn(turn_index=0, content=task.opening_message)


def _make_trajectory_id(task_id: str) -> str:
    return f"traj_{task_id}"


def _tool_turn_from_result(
    *,
    turn_index: int,
    tool_name: str,
    args: dict[str, Any],
    result: SandboxResult,
) -> ToolTurn:
    return ToolTurn(
        turn_index=turn_index,
        tool_name=tool_name,
        request_args=args,
        status=result.status,
        response=result.data,
        error_code=result.error_code,
        error_detail=result.error_detail,
    )


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _write_audit_text(
    audit_dir: Path | None,
    *,
    role: str,
    prompt_hash_val: str,
    suffix: str,
    text: str,
) -> str | None:
    if audit_dir is None:
        return None
    role_dir = audit_dir / role
    role_dir.mkdir(parents=True, exist_ok=True)
    path = (role_dir / f"{prompt_hash_val}.{suffix}.txt").resolve()
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- checkpoint key (B2)


def _build_checkpoint_key(
    *,
    task_id: str,
    agent_model_id: str,
    user_model_id: str,
    agent_template_version: str,
    user_template_version: str,
    config_hash: str,
    sampling_plan_hash: str = "",
) -> str:
    """Step 5.1 B2: compound checkpoint key.

    Key changes when model / template version / config / sampling plan
    change — old checkpoints under a different key are ignored.
    """

    payload = json.dumps(
        {
            "task_id": task_id,
            "agent_model_id": agent_model_id,
            "user_model_id": user_model_id,
            "agent_template_version": agent_template_version,
            "user_template_version": user_template_version,
            "config_hash": config_hash,
            "sampling_plan_hash": sampling_plan_hash,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _load_checkpoint(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    """Return {checkpoint_key: record} for all previously written outcomes."""
    if not checkpoint_path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ck = rec.get("checkpoint_key")
            if isinstance(ck, str):
                records[ck] = rec
    return records


def _append_checkpoint(
    checkpoint_path: Path,
    outcome: SynthesisOutcome,
    *,
    checkpoint_key: str,
    trajectory_path: Path | None = None,
    trajectory_hash: str | None = None,
    error_category: str | None = None,
    retryable: bool = False,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "task_id": outcome.task_id,
        "checkpoint_key": checkpoint_key,
        "status": outcome.status,
        "retryable": retryable,
        "error_category": error_category,
        "ts": _now_iso(),
    }
    if outcome.error is not None:
        rec["error"] = outcome.error
    if trajectory_path is not None:
        rec["trajectory_path"] = str(trajectory_path)
    if trajectory_hash is not None:
        rec["trajectory_sha256"] = trajectory_hash
    if outcome.parse_retry_count:
        rec["parse_retry_count"] = outcome.parse_retry_count
    if outcome.api_retry_count:
        rec["api_retry_count"] = outcome.api_retry_count
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _trajectory_payload_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode()).hexdigest()


def _write_trajectory_artifact(
    trajectory_dir: Path,
    trajectory: Trajectory,
) -> tuple[Path, str]:
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    path = (trajectory_dir / f"{trajectory.trajectory_id}.json").resolve()
    payload = trajectory.model_dump_json(exclude_none=True)
    path.write_text(payload + "\n", encoding="utf-8")
    return path, _trajectory_payload_hash(payload)


def _checkpoint_has_usable_trajectory(
    rec: dict[str, Any],
    *,
    expected_task_id: str,
    expected_checkpoint_key: str,
) -> bool:
    path_raw = rec.get("trajectory_path")
    hash_raw = rec.get("trajectory_sha256")
    if not isinstance(path_raw, str) or not isinstance(hash_raw, str):
        return False
    try:
        payload = Path(path_raw).read_text(encoding="utf-8").strip()
        parsed = json.loads(payload)
    except (OSError, json.JSONDecodeError):
        return False
    if _trajectory_payload_hash(payload) != hash_raw:
        return False
    if parsed.get("task_id") != expected_task_id:
        return False
    metadata = parsed.get("synthesis_metadata")
    if not isinstance(metadata, dict):
        return False
    return metadata.get("checkpoint_key") == expected_checkpoint_key


# ---------------------------------------------------------------- core


def _freeze_args(args: dict[str, Any] | None) -> frozenset[tuple[str, Any]]:
    """Make tool args hashable for duplicate-write detection."""
    if args is None:
        return frozenset()
    return frozenset(sorted(args.items()))


def _is_identity_request(body: str) -> bool:
    """Heuristic: does the Ask_User body ask for identity information?

    PR-6.2.5 §7.5: post-submit state regression guard.  Detects
    identity-solicitation language in the agent's Ask_User body.
    """
    lower = body.lower()
    return any(kw in lower for kw in _IDENTITY_KEYWORDS)


@dataclass
class _AttemptMeta:
    """Mutable counters tracked inside ``_run_one_attempt`` (PR-6.2.5)."""

    turn_repair_attempt_count: int = 0
    turn_repair_success_count: int = 0
    turn_retry_count: int = 0
    semantic_retry_count: int = 0


def _check_mode_guard(
    mode: SynthesisMode,
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
) -> None:
    """Step 5.1 B1: enforce SynthesisMode against teacher types."""
    if mode != SynthesisMode.LLM_REQUIRED:
        return
    if isinstance(agent_teacher, StubTeacher):
        raise TeacherClientError(
            "agent_teacher is StubTeacher but mode=llm_required; "
            "use mode=offline_test for stub teachers.",
            retryable=False,
            category="fatal",
        )
    if isinstance(user_teacher, StubTeacher):
        raise TeacherClientError(
            "user_teacher is StubTeacher but mode=llm_required; "
            "use mode=offline_test for stub teachers.",
            retryable=False,
            category="fatal",
        )


def _run_one_attempt(
    *,
    task: CanonicalTask,
    sandbox: Sandbox,
    api_specs: dict[str, ApiSpec],
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig,
    synthesis_config_hash: str | None = None,
    sampling_plan_hash: str | None = None,
    checkpoint_key: str | None = None,
    audit_dir: Path | None = None,
    audit_log: list[CallAuditRecord] | None = None,
    parse_feedback: str | None = None,
    attempt_meta: _AttemptMeta | None = None,
) -> tuple[Trajectory | None, str, int]:
    """One synthesis attempt. Returns (trajectory, status, api_retry_count_total).

    Status: ``"ok"`` | ``"overlong"`` | ``"semantic_failed"``.
    Raises ``ParseError`` or ``TeacherClientError`` on fatal in-attempt
    failures (the outer loop decides retry).

    PR-6.2.5: current-turn repair / retry / semantic guard.
    """

    meta = attempt_meta or _AttemptMeta()
    turns: list[Turn] = [_opening_user_turn(task)]
    api_retries_total = 0
    status = "ok"
    parse_fb = parse_feedback

    # PR-6.2.5 §7.4: track successful writes for duplicate-write guard.
    successful_writes: set[tuple[str, frozenset[tuple[str, Any]]]] = set()
    # PR-6.2.5 §7.5: post-submit state regression guard.
    has_successful_submit = False
    identity_verified = False

    for _ in range(config.max_turns):
        # -- Current-turn parse / repair / retry loop (PR-6.2.5) ----------
        analysis_text: str | None = None
        action: AssistantAction | None = None
        raw_response: str = ""
        turn_succeeded = False

        for turn_parse_idx in range(config.turn_parse_max_retries + 1):
            t0 = _dt.datetime.now(tz=_dt.UTC)
            # Agent turn
            agent_prompt = render_agent_prompt(
                task=task,
                api_specs=api_specs,
                turns=turns,
                template_version=config.agent_template_version,
                parse_feedback=parse_fb,
            )
            agent_prompt_hash = _prompt_hash(agent_prompt)
            agent_prompt_path = _write_audit_text(
                audit_dir,
                role="agent",
                prompt_hash_val=agent_prompt_hash,
                suffix="prompt",
                text=agent_prompt,
            )
            try:
                response, api_retries = call_with_retry(
                    agent_teacher,
                    TeacherCall(
                        role="agent",
                        prompt=agent_prompt,
                        system_prompt=config.agent_system_prompt,
                        max_tokens=config.agent_max_tokens,
                        thinking_enabled=config.agent_thinking_enabled,
                    ),
                    max_retries=config.api_max_retries,
                )
            except TeacherClientError as exc:
                if audit_log is not None:
                    audit_log.append(
                        CallAuditRecord(
                            role="agent",
                            model=agent_teacher.model_id,
                            prompt_hash=agent_prompt_hash,
                            template_version=config.agent_template_version,
                            attempt_count=1,
                            latency_ms=(_dt.datetime.now(tz=_dt.UTC) - t0).total_seconds() * 1000,
                            error_category=exc.category,
                            raw_prompt_path=agent_prompt_path,
                        )
                    )
                raise
            api_retries_total += api_retries
            latency_ms = (_dt.datetime.now(tz=_dt.UTC) - t0).total_seconds() * 1000
            if audit_log is not None:
                agent_response_path = _write_audit_text(
                    audit_dir,
                    role="agent",
                    prompt_hash_val=agent_prompt_hash,
                    suffix="response",
                    text=response.text,
                )
                audit_log.append(
                    CallAuditRecord(
                        role="agent",
                        model=agent_teacher.model_id,
                        prompt_hash=agent_prompt_hash,
                        template_version=config.agent_template_version,
                        attempt_count=api_retries + 1,
                        latency_ms=latency_ms,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        total_tokens=response.total_tokens,
                        raw_prompt_path=agent_prompt_path,
                        raw_response_path=agent_response_path,
                    )
                )
            raw_response = response.text

            try:
                analysis_text, action = parse_analysis_action(raw_response)
                parse_fb = None
                turn_succeeded = True
                break
            except ParseError as exc:
                # --- Repair type A: action-only envelope (PR-6.2.5 §7.1) ---
                ao_ok, ao_action = is_action_only(raw_response)
                if ao_ok and ao_action is not None:
                    meta.turn_repair_attempt_count += 1
                    # Call repair LLM — re-use agent teacher with a
                    # repair-specific prompt asking for <analysis> only.
                    repair_prompt = (
                        "你的上一次输出缺少 <analysis> 块。"
                        "请重新输出完整的 <analysis>/<action> 格式，"
                        "保持 <action> 完全不变，只需补充 <analysis>：\n\n"
                        f"{raw_response}"
                    )
                    try:
                        repair_resp, repair_api_retries = call_with_retry(
                            agent_teacher,
                            TeacherCall(
                                role="agent",
                                prompt=repair_prompt,
                                system_prompt=config.agent_system_prompt,
                                max_tokens=config.agent_max_tokens,
                                thinking_enabled=config.agent_thinking_enabled,
                            ),
                            max_retries=config.api_max_retries,
                        )
                        api_retries_total += repair_api_retries
                    except TeacherClientError:
                        # Repair LLM failed — fall through to current-turn retry.
                        pass
                    else:
                        try:
                            repaired_analysis, repaired_action = parse_analysis_action(
                                repair_resp.text
                            )
                        except ParseError:
                            pass  # fall through
                        else:
                            # Verify repaired action matches original.
                            if (
                                repaired_action.action_type == ao_action.action_type
                                and repaired_action.tool_name == ao_action.tool_name
                                and repaired_action.tool_args == ao_action.tool_args
                                and repaired_action.body == ao_action.body
                            ):
                                meta.turn_repair_success_count += 1
                                analysis_text = repaired_analysis
                                action = repaired_action
                                raw_response = repair_resp.text
                                parse_fb = None
                                turn_succeeded = True
                                break

                # --- Repair type B: current-turn retry (PR-6.2.5 §7.2) ---
                if turn_parse_idx < config.turn_parse_max_retries:
                    meta.turn_retry_count += 1
                    # If the failure mode is "opened <action ...> but never
                    # closed with </action>" (the dominant P1 parse failure
                    # mode — teacher stops mid-Ask_User body), give the
                    # teacher a targeted closing-tag hint instead of the
                    # raw ParseError string, which it tends to misread as
                    # "I forgot the action block entirely".
                    if (
                        "missing <action" in str(exc)
                        and "<action" in raw_response
                        and "</action>" not in raw_response
                    ):
                        parse_fb = (
                            "parse_error: 你的上一轮输出包含 <action ...> 开标签，"
                            "但缺少匹配的 </action> 闭合标签——你在写完面向用户的"
                            "中文句子（例如\"…您看行吗？\"）之后直接停止了，没有"
                            "再输出一行 </action>。本轮请重新生成完整 envelope，"
                            "并确保 <action ...> 之后的 body 后面紧跟 </action> 闭合。"
                        )
                    else:
                        parse_fb = f"parse_error: {exc}"
                    continue

                # All turn-level retries exhausted → raise to outer loop.
                raise

        if not turn_succeeded or analysis_text is None or action is None:
            # Should not happen: ParseError should have been raised above.
            raise ParseError("unexpected: no parsed result after turn-level retries")

        # -- Semantic guard: duplicate write (PR-6.2.5 §7.4) ---------------
        if action.action_type == "Call_API" and action.tool_name in _WRITE_TOOLS:
            write_key = (action.tool_name, _freeze_args(action.tool_args))
            if write_key in successful_writes:
                meta.semantic_retry_count += 1
                if meta.semantic_retry_count <= config.semantic_max_retries:
                    # Semantic retry: don't add the turn, retry with feedback.
                    parse_fb = (
                        f"该写入操作({action.tool_name})已成功执行，"
                        "禁止重复提交，请 Finish 或解释结果。"
                    )
                    continue
                # Semantic retry budget exhausted → semantic_failed.
                return None, "semantic_failed", api_retries_total

        # -- Semantic guard: post-submit regression (PR-6.2.5 §7.5) --------
        if (
            action.action_type == "Ask_User"
            and has_successful_submit
            and identity_verified
            and _is_identity_request(action.body)
        ):
            meta.semantic_retry_count += 1
            if meta.semantic_retry_count <= config.semantic_max_retries:
                parse_fb = "已成功提交申请后不得重新索取身份信息，请 Finish 或解释结果。"
                continue
            return None, "semantic_failed", api_retries_total

        # -- Build and append the assistant turn ----------------------------
        assistant_turn = AssistantTurn(
            turn_index=len(turns),
            content=raw_response,
            analysis=analysis_text,
            action=action,
        )
        turns.append(assistant_turn)
        parse_fb = None  # clear parse feedback after successful turn

        if action.action_type in {"Finish", "Escalate", "FinishWithRefusal"}:
            break

        if action.action_type == "Call_API":
            tool_name = action.tool_name or ""
            tool_args = action.tool_args or {}
            sandbox_result = sandbox.execute(tool_name, tool_args)
            tool_turn = _tool_turn_from_result(
                turn_index=len(turns),
                tool_name=tool_name,
                args=tool_args,
                result=sandbox_result,
            )
            turns.append(tool_turn)

            # Track successful writes and identity verification.
            if sandbox_result.status == "ok":
                if tool_name in _WRITE_TOOLS:
                    write_key = (tool_name, _freeze_args(tool_args))
                    successful_writes.add(write_key)
                if tool_name.startswith("submit_"):
                    has_successful_submit = True
                if tool_name == "verify_identity":
                    identity_verified = True
            continue

        if action.action_type == "Ask_User":
            t1 = _dt.datetime.now(tz=_dt.UTC)
            user_prompt = render_user_prompt(
                task=task,
                turns=turns,
                template_version=config.user_template_version,
            )
            user_prompt_hash = _prompt_hash(user_prompt)
            user_prompt_path = _write_audit_text(
                audit_dir,
                role="user",
                prompt_hash_val=user_prompt_hash,
                suffix="prompt",
                text=user_prompt,
            )
            try:
                user_resp, user_api_retries = call_with_retry(
                    user_teacher,
                    TeacherCall(
                        role="user",
                        prompt=user_prompt,
                        system_prompt=config.user_system_prompt,
                        max_tokens=config.user_max_tokens,
                        thinking_enabled=config.user_thinking_enabled,
                    ),
                    max_retries=config.api_max_retries,
                )
            except TeacherClientError as exc:
                if audit_log is not None:
                    audit_log.append(
                        CallAuditRecord(
                            role="user",
                            model=user_teacher.model_id,
                            prompt_hash=user_prompt_hash,
                            template_version=config.user_template_version,
                            attempt_count=1,
                            latency_ms=(_dt.datetime.now(tz=_dt.UTC) - t1).total_seconds() * 1000,
                            error_category=exc.category,
                            raw_prompt_path=user_prompt_path,
                        )
                    )
                raise
            api_retries_total += user_api_retries
            if audit_log is not None:
                user_response_path = _write_audit_text(
                    audit_dir,
                    role="user",
                    prompt_hash_val=user_prompt_hash,
                    suffix="response",
                    text=user_resp.text,
                )
                audit_log.append(
                    CallAuditRecord(
                        role="user",
                        model=user_teacher.model_id,
                        prompt_hash=user_prompt_hash,
                        template_version=config.user_template_version,
                        attempt_count=user_api_retries + 1,
                        latency_ms=(_dt.datetime.now(tz=_dt.UTC) - t1).total_seconds() * 1000,
                        prompt_tokens=user_resp.prompt_tokens,
                        completion_tokens=user_resp.completion_tokens,
                        total_tokens=user_resp.total_tokens,
                        raw_prompt_path=user_prompt_path,
                        raw_response_path=user_response_path,
                    )
                )
            turns.append(UserTurn(turn_index=len(turns), content=user_resp.text.strip()))
            continue

        # Unreachable: parse_analysis_action enforces the action_type enum.
        raise ParseError(f"unhandled action_type: {action.action_type!r}")
    else:
        # Loop exited via max_turns without hitting a terminal action.
        status = "overlong"

    actual_final_state = sandbox.export_state()
    trajectory = Trajectory(
        trajectory_id=_make_trajectory_id(task.task_id),
        task_id=task.task_id,
        source="sft_gen",
        turns=turns,
        actual_final_state=actual_final_state,
        synthesis_metadata=SynthesisMetadata(
            teacher_agent_model=agent_teacher.model_id,
            teacher_user_model=user_teacher.model_id,
            teacher_agent_prompt_version=config.agent_template_version,
            teacher_user_prompt_version=config.user_template_version,
            synthesis_timestamp=_now_iso(),
            synthesis_config_hash=synthesis_config_hash,
            sampling_plan_hash=sampling_plan_hash,
            checkpoint_key=checkpoint_key,
            sandbox_version=config.sandbox_version,
            status=status,
            parse_retry_count=0,
            api_retry_count=api_retries_total,
            turn_count=len(turns),
            turn_repair_attempt_count=meta.turn_repair_attempt_count,
            turn_repair_success_count=meta.turn_repair_success_count,
            turn_retry_count=meta.turn_retry_count,
            semantic_retry_count=meta.semantic_retry_count,
        ),
    )
    return trajectory, status, api_retries_total


def synthesize_trajectory(
    *,
    task: CanonicalTask,
    sandbox_builder: Callable[[], SandboxBuildResult],
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig | None = None,
    synthesis_config_hash: str | None = None,
    sampling_plan_hash: str | None = None,
    checkpoint_key: str | None = None,
    audit_dir: Path | None = None,
    audit_log: list[CallAuditRecord] | None = None,
) -> SynthesisOutcome:
    """Single-task synthesis with parse-retry budget (E §5.1 / §5.5).

    ``sandbox_builder`` is invoked once per attempt — parse-retry MUST
    rebuild the sandbox because tool calls between turn 0 and the failed
    parse will have mutated state.
    """

    cfg = config or SynthesisConfig()

    # Step 5.1 B1: enforce mode guard.
    _check_mode_guard(cfg.mode, agent_teacher, user_teacher)

    parse_retries = 0
    last_error: str | None = None
    api_retries_total = 0
    full_task_retry_count = 0
    attempt_meta = _AttemptMeta()

    try:
        for attempt in range(cfg.parse_max_retries + 1):
            build = sandbox_builder()
            # Sandbox policy match — programming bug if it fails (E §5.5).
            try:
                _validate_policy_match(task, build.policy_card)
            except PolicyMismatchError as exc:
                # Step 5.1 B6: policy_mismatch is outcome-ized, not a fatal raise.
                return SynthesisOutcome(
                    task_id=task.task_id,
                    status="policy_mismatch",
                    trajectory=None,
                    error=f"policy_mismatch: {exc}",
                    parse_retry_count=parse_retries,
                    api_retry_count=api_retries_total,
                    error_category="policy_mismatch",
                    retryable=False,
                    task_type=task.task_type,
                )
            if (
                build.sandbox.policy_card.policy_id != build.policy_card.policy_id
                or build.sandbox.policy_card.policy_version != build.policy_card.policy_version
            ):
                return SynthesisOutcome(
                    task_id=task.task_id,
                    status="policy_mismatch",
                    trajectory=None,
                    error="sandbox policy_card differs from bundle",
                    parse_retry_count=parse_retries,
                    api_retry_count=api_retries_total,
                    error_category="policy_mismatch",
                    retryable=False,
                    task_type=task.task_type,
                )

            if attempt > 0:
                full_task_retry_count += 1

            try:
                trajectory, status, api_retries = _run_one_attempt(
                    task=task,
                    sandbox=build.sandbox,
                    api_specs=build.api_specs,
                    agent_teacher=agent_teacher,
                    user_teacher=user_teacher,
                    config=cfg,
                    synthesis_config_hash=synthesis_config_hash,
                    sampling_plan_hash=sampling_plan_hash,
                    checkpoint_key=checkpoint_key,
                    audit_dir=audit_dir,
                    audit_log=audit_log,
                    parse_feedback=last_error,
                    attempt_meta=attempt_meta,
                )
                api_retries_total += api_retries

                # PR-6.2.5: semantic_failed is returned (not raised).
                if status == "semantic_failed":
                    return SynthesisOutcome(
                        task_id=task.task_id,
                        status="semantic_failed",
                        trajectory=None,
                        error="semantic guard: retry budget exhausted",
                        parse_retry_count=parse_retries,
                        api_retry_count=api_retries_total,
                        error_category="semantic_failed",
                        retryable=False,
                        task_type=task.task_type,
                    )

                # trajectory is not None for ok / overlong statuses.
                assert trajectory is not None
                if trajectory.synthesis_metadata is not None:
                    trajectory.synthesis_metadata.parse_retry_count = parse_retries
                    trajectory.synthesis_metadata.api_retry_count = api_retries_total
                    trajectory.synthesis_metadata.full_task_retry_count = full_task_retry_count
                # U9 post-hoc L3 tagging: every synthesized trajectory must have
                # l3_tags written (engineering plan §U9, phase2-data-streams §3.1).
                # Runs after synthesis so all turns are available.  Backend is
                # env-controlled (AGENTIC_GOV_U9_BACKEND); rules_v1 is used in
                # tests and CI, model_v1 in production.
                # tagging is post-hoc; a failure must never kill synthesis
                with contextlib.suppress(Exception):
                    trajectory.l3_tags = _tag_trajectory(trajectory)
                return SynthesisOutcome(
                    task_id=task.task_id,
                    status=status,
                    trajectory=trajectory,
                    parse_retry_count=parse_retries,
                    api_retry_count=api_retries_total,
                    task_type=task.task_type,
                )
            except ParseError as exc:
                parse_retries = attempt + 1
                last_error = f"parse_error: {exc}"
                if attempt >= cfg.parse_max_retries:
                    break
                continue
            except TeacherClientError as exc:
                api_retries_total += exc.retry_count
                return SynthesisOutcome(
                    task_id=task.task_id,
                    status="api_failed",
                    trajectory=None,
                    error=f"teacher_client_error[{exc.category}]: {exc}",
                    parse_retry_count=parse_retries,
                    api_retry_count=api_retries_total,
                    error_category=exc.category,
                    retryable=exc.retryable,
                    task_type=task.task_type,
                )
    except TeacherClientError as exc:
        # Config-level fatal (e.g., missing API key in llm_required mode).
        api_retries_total += exc.retry_count
        return SynthesisOutcome(
            task_id=task.task_id,
            status="api_failed",
            trajectory=None,
            error=f"teacher_client_error[{exc.category}]: {exc}",
            parse_retry_count=0,
            api_retry_count=api_retries_total,
            error_category=exc.category,
            retryable=False,
            task_type=task.task_type,
        )

    return SynthesisOutcome(
        task_id=task.task_id,
        status="parse_failed",
        trajectory=None,
        error=last_error,
        parse_retry_count=parse_retries,
        api_retry_count=api_retries_total,
        error_category="parse_failed",
        retryable=False,
        task_type=task.task_type,
    )


# ---------------------------------------------------------------- diagnose pool (B4)


def _write_diagnose_record(
    diagnose_path: Path,
    outcome: SynthesisOutcome,
    *,
    checkpoint_key: str,
    teacher_role: str | None = None,
    model: str | None = None,
    prompt_template_version: str | None = None,
    prompt_hash_val: str | None = None,
    raw_response_path: str | None = None,
    latency_ms: float | None = None,
) -> None:
    """Step 5.1 B4: write a per-task diagnostic record."""
    diagnose_path.parent.mkdir(parents=True, exist_ok=True)
    record = DiagnoseRecord(
        task_id=outcome.task_id,
        checkpoint_key=checkpoint_key,
        status=outcome.status,
        failure_stage=(
            "parse"
            if outcome.status == "parse_failed"
            else "semantic"
            if outcome.status == "semantic_failed"
            else "api"
            if outcome.status == "api_failed"
            else "policy"
            if outcome.status == "policy_mismatch"
            else "overlong"
            if outcome.status == "overlong"
            else None
        ),
        error_category=outcome.error_category,
        error_message=outcome.error,
        retryable=outcome.retryable,
        teacher_role=teacher_role,
        model=model,
        prompt_template_version=prompt_template_version,
        prompt_hash=prompt_hash_val,
        raw_response_path=raw_response_path,
        parse_retry_count=outcome.parse_retry_count,
        api_retry_count=outcome.api_retry_count,
        latency_ms=latency_ms,
    )
    with diagnose_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {k: v for k, v in record.__dict__.items() if v is not None},
                ensure_ascii=False,
            )
            + "\n"
        )


# ---------------------------------------------------------------- batch (B3)

SandboxBuilder = Callable[[CanonicalTask], SandboxBuildResult]


def _build_batch_report(
    outcomes: list[SynthesisOutcome],
    audit_log: list[CallAuditRecord],
    *,
    total_tasks: int,
    skipped_count: int,
    retried_count: int,
) -> BatchReport:
    """Step 5.1 B5: aggregate batch report from outcomes and audit log."""

    from math import ceil

    completed = sum(1 for o in outcomes if o.status == "ok")
    failed_list = [o for o in outcomes if o.status not in ("ok", "overlong")]

    # Attempt counts distribution.
    attempt_dist: dict[int, int] = {}
    for o in outcomes:
        total_attempts = o.parse_retry_count + o.api_retry_count
        attempt_dist[total_attempts] = attempt_dist.get(total_attempts, 0) + 1

    # Latency from audit log.
    latencies = [r.latency_ms for r in audit_log]
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[ceil(len(latencies) * 0.95) - 1] if latencies else 0.0

    # Failure counts.
    parse_fails = sum(1 for o in outcomes if o.status == "parse_failed")
    semantic_fails = sum(1 for o in outcomes if o.status == "semantic_failed")
    network_fails = sum(
        1
        for o in outcomes
        if o.status == "api_failed"
        and o.error_category
        in ("network", "timeout", "rate_limit", "empty_response", "insufficient_system_resource")
    )
    fatal_fails = sum(
        1 for o in outcomes if o.status == "api_failed" and o.error_category == "fatal"
    )
    empty_resp = sum(
        1 for o in outcomes if o.status == "api_failed" and o.error_category == "empty_response"
    )
    offline_fallback = sum(1 for o in outcomes if getattr(o, "offline_fallback", False))

    # Token totals.
    prompt_total = sum(r.prompt_tokens for r in audit_log)
    completion_total = sum(r.completion_tokens for r in audit_log)
    total_tokens = sum(r.total_tokens for r in audit_log)

    # Simple cost estimate: $0.15/M prompt, $0.60/M completion for gpt-4o-mini.
    cost = (prompt_total / 1e6 * 0.15) + (completion_total / 1e6 * 0.60)

    by_task_type: dict[str, dict[str, int]] = {}
    for outcome in outcomes:
        key = outcome.task_type or "unknown"
        bucket = by_task_type.setdefault(key, {})
        bucket[outcome.status] = bucket.get(outcome.status, 0) + 1

    by_model: dict[str, dict[str, int]] = {}
    by_teacher_role: dict[str, dict[str, int]] = {}
    for record in audit_log:
        model_bucket = by_model.setdefault(record.model, {})
        model_bucket[record.role] = model_bucket.get(record.role, 0) + 1
        role_bucket = by_teacher_role.setdefault(record.role, {})
        role_bucket[record.model] = role_bucket.get(record.model, 0) + 1

    return BatchReport(
        total_tasks=total_tasks,
        completed=completed,
        skipped=skipped_count,
        retried=retried_count,
        failed=len(failed_list),
        attempts_distribution=attempt_dist,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        parse_fail_count=parse_fails,
        semantic_fail_count=semantic_fails,
        network_fail_count=network_fails,
        fatal_fail_count=fatal_fails,
        empty_response_count=empty_resp,
        offline_fallback_count=offline_fallback,
        prompt_tokens_total=prompt_total,
        completion_tokens_total=completion_total,
        total_tokens_total=total_tokens,
        cost_estimate=round(cost, 4),
        by_task_type=by_task_type,
        by_model=by_model,
        by_teacher_role=by_teacher_role,
    )


async def synthesize_batch(
    *,
    tasks: Iterable[CanonicalTask],
    sandbox_builder: SandboxBuilder,
    agent_teacher: AbstractTeacher,
    user_teacher: AbstractTeacher,
    config: SynthesisConfig | None = None,
    checkpoint_path: str | os.PathLike[str] | None = None,
    diagnose_path: str | os.PathLike[str] | None = None,
    audit_dir: str | os.PathLike[str] | None = None,
    report_path: str | os.PathLike[str] | None = None,
    trajectory_dir: str | os.PathLike[str] | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    retry_categories: set[str] | None = None,
    sampling_plan_hash: str = "",
) -> tuple[list[SynthesisOutcome], BatchReport]:
    """Step 5.1 B3: async batch orchestrator with resume/retry semantics.

    ``sandbox_builder(task)`` must return :class:`SandboxBuildResult`
    (one fresh Sandbox per task — sandboxes are not reusable across runs
    because they accumulate state).

    Args:
        tasks: Tasks to synthesize.
        sandbox_builder: Per-task sandbox factory.
        agent_teacher: Agent-side LLM teacher.
        user_teacher: User-side LLM teacher.
        config: Synthesis configuration (mode, retries, etc.).
        checkpoint_path: Path to checkpoint file (JSONL).
        diagnose_path: Path to diagnose records (JSONL).
        audit_dir: Directory for raw prompt/response audit files.
        report_path: Path to write batch report JSON.
        trajectory_dir: Directory for successful trajectory artifacts.
        resume: If True, skip tasks already completed (ok/overlong only).
        retry_failed: If True, retry retryable api_failed tasks.
        retry_categories: Subset of transient categories to retry.
        sampling_plan_hash: Hash of the sampling plan for checkpoint key.

    Returns:
        Tuple of (outcomes, batch_report).
    """

    cfg = config or SynthesisConfig()

    # Step 5.1 B1: enforce mode guard at batch level.
    _check_mode_guard(cfg.mode, agent_teacher, user_teacher)

    cp_path = Path(checkpoint_path) if checkpoint_path is not None else None
    dg_path = Path(diagnose_path) if diagnose_path is not None else None
    rp_path = Path(report_path) if report_path is not None else None
    traj_dir = (
        Path(trajectory_dir)
        if trajectory_dir is not None
        else (cp_path.parent / "trajectories" if cp_path is not None else None)
    )
    audit_path = Path(audit_dir) if audit_dir is not None else None
    if audit_path is not None:
        audit_path.mkdir(parents=True, exist_ok=True)

    # Load existing checkpoint records.
    existing = _load_checkpoint(cp_path) if cp_path else {}
    config_hash = cfg.config_hash()

    def _checkpoint_key_for(task: CanonicalTask) -> str:
        return _build_checkpoint_key(
            task_id=task.task_id,
            agent_model_id=agent_teacher.model_id,
            user_model_id=user_teacher.model_id,
            agent_template_version=cfg.agent_template_version,
            user_template_version=cfg.user_template_version,
            config_hash=config_hash,
            sampling_plan_hash=sampling_plan_hash,
        )

    # Collect pending tasks.
    task_list = list(tasks)
    pending: list[CanonicalTask] = []
    skipped_count = 0
    retried_count = 0
    for t in task_list:
        ck = _checkpoint_key_for(t)
        rec = existing.get(ck)
        skip_on_resume = (
            resume
            and rec is not None
            and rec.get("status") in ("ok", "overlong")
            and _checkpoint_has_usable_trajectory(
                rec,
                expected_task_id=t.task_id,
                expected_checkpoint_key=ck,
            )
        )
        retry_on_failure = (
            retry_failed
            and rec is not None
            and bool(rec.get("retryable"))
            and rec.get("error_category") in (retry_categories or RETRYABLE_TRANSIENT_CATEGORIES)
        )
        if skip_on_resume and not retry_on_failure:
            skipped_count += 1
        elif retry_on_failure:
            retried_count += 1
            pending.append(t)
        else:
            pending.append(t)

    sem = asyncio.Semaphore(cfg.concurrency)
    outcomes: list[SynthesisOutcome] = []
    audit_log: list[CallAuditRecord] = []

    async def _run_one(task: CanonicalTask) -> SynthesisOutcome:
        async with sem:
            local_audit: list[CallAuditRecord] = []

            def _do() -> SynthesisOutcome:
                result = synthesize_trajectory(
                    task=task,
                    sandbox_builder=lambda: sandbox_builder(task),
                    agent_teacher=agent_teacher,
                    user_teacher=user_teacher,
                    config=cfg,
                    synthesis_config_hash=config_hash,
                    sampling_plan_hash=sampling_plan_hash,
                    checkpoint_key=_checkpoint_key_for(task),
                    audit_dir=audit_path,
                    audit_log=local_audit,
                )
                return result

            outcome = await asyncio.to_thread(_do)
            audit_log.extend(local_audit)

            # Build checkpoint key.
            ck = _checkpoint_key_for(task)

            trajectory_path: Path | None = None
            trajectory_hash: str | None = None
            if (
                traj_dir is not None
                and outcome.status in ("ok", "overlong")
                and outcome.trajectory is not None
            ):
                trajectory_path, trajectory_hash = _write_trajectory_artifact(
                    traj_dir,
                    outcome.trajectory,
                )

            # Write checkpoint.
            if cp_path is not None:
                _append_checkpoint(
                    cp_path,
                    outcome,
                    checkpoint_key=ck,
                    trajectory_path=trajectory_path,
                    trajectory_hash=trajectory_hash,
                    error_category=outcome.error_category,
                    retryable=outcome.retryable,
                )

            # Write diagnose record for failed outcomes (B4).
            if dg_path is not None and outcome.status not in ("ok", "overlong"):
                _write_diagnose_record(
                    dg_path,
                    outcome,
                    checkpoint_key=ck,
                    teacher_role=(
                        "agent"
                        if outcome.status == "parse_failed"
                        else "agent"
                        if outcome.status == "api_failed"
                        else None
                    ),
                    model=agent_teacher.model_id,
                    prompt_template_version=cfg.agent_template_version,
                    prompt_hash_val=local_audit[-1].prompt_hash if local_audit else None,
                    raw_response_path=(local_audit[-1].raw_response_path if local_audit else None),
                    latency_ms=(
                        (local_audit[-1].latency_ms if local_audit[-1].error_category else None)
                        if local_audit
                        else None
                    ),
                )

            return outcome

    coros = [_run_one(t) for t in pending]
    for fut in asyncio.as_completed(coros):
        outcome = await fut
        outcomes.append(outcome)

    # Build and write batch report (B5).
    report = _build_batch_report(
        outcomes,
        audit_log,
        total_tasks=len(task_list),
        skipped_count=skipped_count,
        retried_count=retried_count,
    )
    if rp_path is not None:
        rp_path.parent.mkdir(parents=True, exist_ok=True)
        rp_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return outcomes, report


__all__ = [
    "DEFAULT_MAX_TURNS",
    "RETRYABLE_TRANSIENT_CATEGORIES",
    "BatchReport",
    "CallAuditRecord",
    "DiagnoseRecord",
    "SandboxBuildResult",
    "SynthesisConfig",
    "SynthesisOutcome",
    "_build_checkpoint_key",
    "synthesize_batch",
    "synthesize_trajectory",
]
