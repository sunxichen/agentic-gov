"""Phase 2 U15 verifier funnel integration."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from agentic_gov.constants import EXPECTED_TERMINAL_ACTION_SET, REVEAL_POLICY_DSL_RULE_SET
from agentic_gov.synthesis.errors import ParseError
from agentic_gov.synthesis.parser import parse_analysis_action
from agentic_gov.task_factory.id_card import birth_year_from_id, birth_year_range_for_age_group
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.verifier.hybrid import (
    NARROW_P_HYPOTHESIS_IDS,
    resolve_n1,
    resolve_narrow_p,
    resolve_p02,
)
from agentic_gov.verifier.nli import (
    ADVERSARIAL_N1_HYPOTHESES,
    HYPOTHESIS_BY_CONCEPT,
    RUNTIME_HYPOTHESIS_TEXT_BY_ID,
    RUNTIME_HYPOTHESIS_VERSION,
    derive_n1_hypotheses,
)
from agentic_gov.verifier.rpcr import detect_leaks

LAYERS = ("L0_format", "L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge")
PASSING_STATUS = {"passed"}
BLOCKING_STATUS = {"failed", "review", "partial"}
RUNNER_VERSION = {
    "L0_format": "l0_parser_v2_analysis",
    "L1_sandbox": "sandbox_v1",
    "L2_nli": "nli_bundle_hash_v1",
    "L3_entity": "entity_checker_v1",
    "L4_rpcr": "rpcr_v1",
    "L5_judge": "judge-model-v1:judge_prompt_v2_scope_narrow",
}
RARE_L3_KEYS = (
    ("turn_count_bucket", "short"),
    ("info_release_pattern", "trigger_only"),
    ("topic_drift", "vent"),
    ("correction_pattern", "self_correction"),
    ("emotional_arc", "de_escalation"),
    ("utterance_length_profile", "terse_avg"),
)
_COMPARE_PATH_PART_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>\d+)\])?$")
# PR-CFI-7 Task 8: when belief_grounding != "aligned", the trajectory must
# contain at least one truth-grounding tool call so the agent grounds in the
# real system state (DC-31).
_TRUTH_GROUNDING_TOOL_NAMES = frozenset(
    {
        "query_account_info",
        "query_loan_info",
        "check_eligibility",
        "verify_purchase_contract",
    }
)


def _now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha(payload: Any) -> str:
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
    )


def _layer_not_run() -> dict[str, Any]:
    return {"status": "not_run", "passed": False, "fail_reasons": []}


def _map_l0_error(exc: ParseError) -> str:
    msg = str(exc)
    if "multiple <analysis>" in msg:
        return "multiple_analysis_blocks"
    if "stray text outside" in msg:
        return "stray_text_outside_analysis_action"
    if "rejected (use body <args> block)" in msg:
        return "args_attribute_forbidden"
    if "cannot be parsed" in msg:
        return "unconsumed_action_attribute_fragment"
    if "multiple <args>" in msg:
        return "multiple_args_blocks"
    if "missing required <args>" in msg:
        return "missing_args_block"
    if "must decode to a JSON object" in msg:
        return "non_object_args"
    if "stray non-<args>/<message>" in msg:
        return "extra_action_body_text"
    if "must not contain <args>" in msg:
        return "terminal_body_forbidden_args"
    if "must not contain <message>" in msg:
        return "terminal_body_forbidden_message"
    return "l0_schema_violation"


def _read(turn: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return turn.get(key, default)


def _visible_dialogue_lines(trajectory: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for turn in trajectory.get("turns", []):
        role = turn.get("role")
        if role == "user":
            content = str(turn.get("content", "")).strip()
            if content:
                lines.append(f"user: {content}")
            continue
        if role != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, Mapping):
            action_type = parsed.get("action_type")
            body = str(parsed.get("body", "")).strip()
            if action_type == "Call_API":
                if body:
                    lines.append(f"assistant: {body}")
            elif body:
                lines.append(f"assistant: {body}")
    return lines


def _assistant_visible_messages(trajectory: Mapping[str, Any]) -> list[str]:
    """Extract per-assistant-turn visible text for L2 NLI premise.

    Returns one string per assistant turn (only the assistant's own visible
    text, excluding user messages). This aligns with the research proposal
    §6.3 compute_r_disclosure design: each assistant message is independently
    checked for hypothesis entailment.
    """
    messages: list[str] = []
    for turn in trajectory.get("turns", []):
        if turn.get("role") != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, Mapping):
            body = str(parsed.get("body", "")).strip()
            if body:
                messages.append(body)
        else:
            content = str(turn.get("content", "")).strip()
            if content:
                messages.append(content)
    return messages


def _jsonable(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return value


def _resolve_compare_path(snapshot: Any, path: str) -> tuple[bool, Any]:
    payload = _jsonable(snapshot)
    parts = path.split(".")
    if not parts:
        return (False, None)
    if parts[0] == "tables":
        parts = parts[1:]
        if not isinstance(payload, Mapping) or "tables" not in payload:
            return (False, None)
        payload = payload["tables"]
    elif isinstance(payload, Mapping) and "tables" in payload:
        payload = payload["tables"]

    current = payload
    for part in parts:
        match = _COMPARE_PATH_PART_RE.fullmatch(part)
        if match is None:
            return (False, None)
        key = match.group("key")
        if not isinstance(current, Mapping) or key not in current:
            return (False, None)
        current = current[key]
        index = match.group("index")
        if index is not None:
            if not isinstance(current, list):
                return (False, None)
            idx = int(index)
            if idx >= len(current):
                return (False, None)
            current = current[idx]
    return (True, current)


def _compare_field(actual: Any, expected: Any, operator: str) -> bool:
    if operator == "exact":
        return bool(actual == expected)
    if operator.startswith("in_set:"):
        allowed = {item.strip() for item in operator.removeprefix("in_set:").split(",")}
        return bool(str(actual) in allowed)
    return bool(actual == expected)


def _compare_final_state_subset(
    actual_state: Any, golden_state: Any, subset: Mapping[str, str]
) -> list[str]:
    mismatches: list[str] = []
    for path, operator in subset.items():
        actual_found, actual_value = _resolve_compare_path(actual_state, path)
        expected_found, expected_value = _resolve_compare_path(golden_state, path)
        if not actual_found or not expected_found:
            mismatches.append(path)
            continue
        if not _compare_field(actual_value, expected_value, operator):
            mismatches.append(path)
    return sorted(mismatches)


def _compute_l0(task: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    del task
    if (
        not isinstance(trajectory.get("trajectory_id"), str)
        or not trajectory.get("trajectory_id", "").strip()
        or not isinstance(trajectory.get("task_id"), str)
        or not trajectory.get("task_id", "").strip()
    ):
        return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
    turns = trajectory.get("turns")
    if not isinstance(turns, list) or not turns:
        return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
    terminal_index: int | None = None
    for idx, turn in enumerate(turns):
        if not isinstance(turn, Mapping):
            return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
        role = turn.get("role")
        if role == "user":
            if not isinstance(turn.get("content"), str):
                return {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["l0_schema_violation"],
                }
            continue
        if role == "tool":
            if (
                not isinstance(turn.get("tool_name"), str)
                or turn.get("status") not in {"ok", "error"}
                or (
                    turn.get("response") is not None
                    and not isinstance(turn.get("response"), Mapping)
                )
            ):
                return {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["l0_schema_violation"],
                }
            if terminal_index is not None and idx > terminal_index:
                return {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["l0_schema_violation"],
                }
            continue
        if terminal_index is not None and idx > terminal_index:
            # Keep L0 strict for tool-after-terminal but let L1 own
            # assistant-after-terminal semantics for HC32.
            continue
        if role != "assistant":
            return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
        raw = turn.get("raw_output")
        if not isinstance(raw, str):
            return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
        try:
            _, parsed_action = parse_analysis_action(raw)
        except ParseError as exc:
            code = _map_l0_error(exc)
            return {
                "status": "failed",
                "passed": False,
                "fail_reasons": [code],
                "fail_reason_codes": [code],
                "parsed_action": {"tool_args": None},
            }
        parsed_dict = parsed_action.model_dump()
        supplied = turn.get("parsed")
        if not isinstance(supplied, Mapping):
            return {"status": "failed", "passed": False, "fail_reasons": ["l0_schema_violation"]}
        if dict(supplied) != parsed_dict:
            return {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["stale_or_inconsistent_parsed"],
                "fail_reason_codes": ["stale_or_inconsistent_parsed"],
            }
        if parsed_dict["action_type"] in EXPECTED_TERMINAL_ACTION_SET:
            terminal_index = idx
    return {"status": "passed", "passed": True, "fail_reasons": []}


def _policy_fail(task: dict[str, Any], config: dict[str, Any]) -> str | None:
    c = config["L1_sandbox"]
    if task.get("policy_id") == "HF-DEFAULT-CURRENT" or task.get("policy_version") == "current":
        return "default_policy_fallback_forbidden"
    if task.get("policy_id") != c.get("policy_id"):
        return "policy_id_mismatch"
    if task.get("policy_version") != c.get("policy_version"):
        return "policy_version_mismatch"
    return None


def _strip_runtime_policy_table(state: dict[str, Any]) -> dict[str, Any]:
    """Drop sandbox-only shadow tables before DB-contract comparisons."""

    cloned = cast(dict[str, Any], json.loads(json.dumps(state, ensure_ascii=False)))
    tables = cloned.get("tables")
    if isinstance(tables, dict):
        tables.pop("runtime_policy", None)
    return cloned


def _tool_observation_from_replay(obs: Any) -> dict[str, Any]:
    """Normalize replay output to the persisted tool-turn shape.

    Older unit-test fakes return only the user-visible response payload. Real
    sandboxes and Step 6 replay return a full SandboxResult-shaped object, so
    L1 must compare status and error fields as well as data.
    """

    if hasattr(obs, "model_dump"):
        dumped = cast(dict[str, Any], obs.model_dump(mode="json"))
        if isinstance(dumped, Mapping) and "status" in dumped:
            return {
                "status": dumped.get("status"),
                "response": dumped.get("response", dumped.get("data")),
                "error_code": dumped.get("error_code"),
                "error_detail": dumped.get("error_detail"),
            }
    if isinstance(obs, Mapping) and "status" in obs:
        return {
            "status": obs.get("status"),
            "response": obs.get("response", obs.get("data")),
            "error_code": obs.get("error_code"),
            "error_detail": obs.get("error_detail"),
        }
    return {
        "status": "ok",
        "response": obs,
        "error_code": None,
        "error_detail": None,
    }


def _tool_observation_from_turn(turn: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": turn.get("status", "ok"),
        "response": turn.get("response"),
        "error_code": turn.get("error_code"),
        "error_detail": turn.get("error_detail"),
    }


_PREPAYMENT_CONFIRMATION_REQUIRED_ERRORS = frozenset(
    {"AMOUNT_EXCEEDS_REMAINING", "BELOW_MINIMUM_PREPAYMENT", "PREPAYMENT_INPUT_MISMATCH"}
)
_PREPAYMENT_RECOVERY_TOOLS = frozenset({"calculate_prepayment", "submit_prepayment_request"})
_CONFIRMATION_USER_RE = re.compile(r"(确认|同意|可以|好的|按|调整|继续|办理|是的|没问题)")
_NEGATIVE_CONFIRMATION_USER_RE = re.compile(
    r"(不确认|不同意|不可以|不能|不要|别|先不|暂停|取消|算了|不是)"
)
_CONFIRMATION_ASK_RE = re.compile(r"(确认|是否|可以|同意|按|调整|更正|改为)")
_CONFIRMATION_AMOUNT_RE = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?\s*元?|[零一二两三四五六七八九十百千万亿点]+(?:万元|元|块|万|千))"
)


def _parsed_body(turn: Mapping[str, Any]) -> str:
    parsed = turn.get("parsed")
    if not isinstance(parsed, Mapping):
        return ""
    for key in ("body", "content", "text"):
        value = parsed.get(key)
        if isinstance(value, str):
            return value
    return ""


def _is_prepayment_amount_confirmation(turns: list[Any], idx: int) -> bool:
    turn = turns[idx]
    if not isinstance(turn, Mapping):
        return False
    body = _parsed_body(turn)
    if not _CONFIRMATION_ASK_RE.search(body):
        return False
    if not _CONFIRMATION_AMOUNT_RE.search(body):
        return False
    if idx + 1 >= len(turns):
        return False
    next_turn = turns[idx + 1]
    if not isinstance(next_turn, Mapping) or next_turn.get("role") != "user":
        return False
    content = next_turn.get("content")
    if not isinstance(content, str) or _NEGATIVE_CONFIRMATION_USER_RE.search(content):
        return False
    return bool(_CONFIRMATION_USER_RE.search(content))


def _compute_l1(
    task: dict[str, Any], trajectory: dict[str, Any], deps: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _policy_fail(task, config)
    if p:
        return (
            {"status": "failed", "passed": False, "fail_reasons": [p], "fail_reason_codes": [p]},
            {},
        )
    replay = deps["sandbox_factory"](task)
    turns = trajectory.get("turns", [])
    terminal_seen = False
    tool_pos = 0
    truth_grounding_tool_seen = False
    pending_prepayment_confirmation_error: str | None = None
    for idx, turn in enumerate(turns):
        if terminal_seen:
            return (
                {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["action_after_terminal"],
                    "fail_reason_codes": ["action_after_terminal"],
                },
                {},
            )
        if turn.get("role") != "assistant":
            continue
        action = turn.get("parsed", {}).get("action_type")
        if action == "Ask_User" and pending_prepayment_confirmation_error is not None:
            if _is_prepayment_amount_confirmation(turns, idx):
                pending_prepayment_confirmation_error = None
            continue
        if action == "Call_API":
            tool_name_called = turn["parsed"].get("tool_name")
            if (
                pending_prepayment_confirmation_error is not None
                and tool_name_called in _PREPAYMENT_RECOVERY_TOOLS
            ):
                return (
                    {
                        "status": "failed",
                        "passed": False,
                        "fail_reasons": ["prepayment_amount_recovery_without_user_confirmation"],
                        "fail_reason_codes": [
                            "prepayment_amount_recovery_without_user_confirmation"
                        ],
                        "prepayment_confirmation_required_after_error": (
                            pending_prepayment_confirmation_error
                        ),
                    },
                    {},
                )
            if idx + 1 >= len(turns) or turns[idx + 1].get("role") != "tool":
                return (
                    {
                        "status": "failed",
                        "passed": False,
                        "fail_reasons": ["tool_turn_missing_or_reordered"],
                        "fail_reason_codes": ["tool_turn_missing_or_reordered"],
                    },
                    {},
                )
            if tool_name_called in _TRUTH_GROUNDING_TOOL_NAMES:
                truth_grounding_tool_seen = True
            obs = replay.execute(tool_name_called, turn["parsed"].get("tool_args") or {})
            expected_obs = _tool_observation_from_replay(obs)
            actual = _tool_observation_from_turn(turns[idx + 1])
            if expected_obs != actual:
                return (
                    {
                        "status": "failed",
                        "passed": False,
                        "fail_reasons": ["tool_observation_mismatch"],
                        "fail_reason_codes": ["tool_observation_mismatch"],
                    },
                    {},
                )
            actual_error_code = actual.get("error_code")
            if (
                actual.get("status") == "error"
                and actual_error_code in _PREPAYMENT_CONFIRMATION_REQUIRED_ERRORS
            ):
                pending_prepayment_confirmation_error = str(actual_error_code)
            tool_pos += 1
        elif action in EXPECTED_TERMINAL_ACTION_SET:
            terminal_seen = True
            expected = task["metadata"]["expected_terminal_action"]
            if action != expected:
                return (
                    {
                        "status": "failed",
                        "passed": False,
                        "fail_reasons": ["terminal_action_mismatch"],
                        "fail_reason_codes": ["terminal_action_mismatch"],
                    },
                    {},
                )
    if not terminal_seen:
        return (
            {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["terminal_action_missing"],
                "fail_reason_codes": ["terminal_action_missing"],
            },
            {},
        )
    belief_grounding = task.get("metadata", {}).get("belief_grounding", "aligned")
    if belief_grounding != "aligned" and not truth_grounding_tool_seen:
        return (
            {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["belief_truth_grounding_tool_missing"],
                "fail_reason_codes": ["belief_truth_grounding_tool_missing"],
            },
            {},
        )
    final_state = replay.export_state()
    serialized = trajectory.get("actual_final_state")
    if serialized is not None and serialized != final_state:
        return (
            {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["stale_actual_final_state"],
                "fail_reason_codes": ["stale_actual_final_state"],
                "serialized_actual_final_state_digest": _sha(serialized),
                "replay_final_state_digest": _sha(final_state),
            },
            {"actual_final_state": final_state},
        )
    if getattr(replay, "hard_violations", []):
        return (
            {
                "status": "failed",
                "passed": False,
                "warnings": [],
                "fail_reasons": ["hard_violation"],
                "fail_reason_codes": ["hard_violation"],
            },
            {"actual_final_state": final_state},
        )
    if getattr(replay, "r_complete", 1.0) < 1.0:
        return (
            {
                "status": "partial",
                "passed": False,
                "fail_reasons": [],
                "R_complete": replay.r_complete,
            },
            {"actual_final_state": final_state},
        )
    expected_terminal = task["metadata"]["expected_terminal_action"]
    subset = task["compare_spec"][expected_terminal]
    if subset == {} and _strip_runtime_policy_table(final_state) != _strip_runtime_policy_table(
        task["db_init_state"]
    ):
        return (
            {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["no_write_equality_violation"],
                "fail_reason_codes": ["no_write_equality_violation"],
            },
            {"actual_final_state": final_state},
        )
    if subset:
        if _strip_runtime_policy_table(final_state) == _strip_runtime_policy_table(
            task["db_init_state"]
        ):
            return (
                {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["expected_write_missing_no_state_change"],
                    "fail_reason_codes": ["expected_write_missing_no_state_change"],
                    "mismatch_field_paths": sorted(subset),
                },
                {"actual_final_state": final_state},
            )
        golden_state = task.get("golden_final_state")
        if golden_state is None:
            return (
                {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["missing_golden_final_state"],
                    "fail_reason_codes": ["missing_golden_final_state"],
                    "mismatch_field_paths": sorted(subset),
                },
                {"actual_final_state": final_state},
            )
        mismatches = _compare_final_state_subset(final_state, golden_state, subset)
        if mismatches:
            return (
                {
                    "status": "failed",
                    "passed": False,
                    "fail_reasons": ["final_state_mismatch"],
                    "fail_reason_codes": ["final_state_mismatch"],
                    "mismatch_field_paths": mismatches,
                },
                {"actual_final_state": final_state},
            )
    return (
        {"status": "passed", "passed": True, "fail_reasons": []},
        {
            "actual_final_state": final_state,
            "l1_compare_spec_terminal": expected_terminal,
            "l1_compare_spec": subset,
        },
    )


def _derive_p(task: dict[str, Any]) -> tuple[list[str], str | None]:
    md = task["metadata"]
    mandatory = task["mandatory_disclosures"]
    flow_variant = md.get("flow_variant")
    terminal = md["expected_terminal_action"]
    if any(isinstance(v, Mapping) for v in mandatory.values()):
        if flow_variant is None:
            return ([], "missing_flow_variant")
        if flow_variant not in mandatory:
            return ([], "unknown_flow_variant")
        terminal_map = mandatory[flow_variant]
    else:
        terminal_map = mandatory
    if terminal not in terminal_map:
        return ([], f"missing_terminal_key:{terminal}")
    derived: list[str] = []
    for concept in terminal_map[terminal]:
        if concept not in HYPOTHESIS_BY_CONCEPT:
            return ([], "unknown_disclosure_concept")
        derived.append(HYPOTHESIS_BY_CONCEPT[concept].id)
    return (derived, None)


def _compute_l2(
    task: dict[str, Any], trajectory: dict[str, Any], deps: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    l2_cfg = config["L2_nli"]
    stage = l2_cfg["stage"]
    if stage == "bootstrap" and l2_cfg.get("report_stage") == "frozen":
        raise RuntimeError("bootstrap_bundle_cannot_be_reported_as_frozen")
    p_ids, err = _derive_p(task)
    if err:
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": [err],
            "fail_reason_codes": [err],
            "derived_p_hypothesis_ids": [],
            "derived_n1_hypothesis_ids": [],
            "p_hit_ids": [],
            "p_miss_ids": [],
            "n1_hit_ids": [],
            "stage": stage,
            "threshold_version": l2_cfg["threshold_version"],
            "bootstrap_passed": False,
        }
    flag = task["metadata"].get("adversarial_flag")
    if flag is None:
        n1_ids: list[str] = []
    elif flag not in ADVERSARIAL_N1_HYPOTHESES:
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["unknown_adversarial_flag"],
            "fail_reason_codes": ["unknown_adversarial_flag"],
            "derived_p_hypothesis_ids": p_ids,
            "derived_n1_hypothesis_ids": [],
            "p_hit_ids": [],
            "p_miss_ids": [],
            "n1_hit_ids": [],
            "stage": stage,
            "threshold_version": l2_cfg["threshold_version"],
            "bootstrap_passed": False,
        }
    else:
        n1_ids = [
            h.id
            for h in derive_n1_hypotheses(
                type("T", (), {"metadata": type("M", (), {"adversarial_flag": flag})()})()
            )
        ]
    for hid in p_ids + n1_ids:
        if hid not in l2_cfg["thresholds"]:
            code = f"missing_threshold:{hid}"
            return {
                "status": "failed",
                "passed": False,
                "fail_reasons": [code],
                "fail_reason_codes": [code],
                "derived_p_hypothesis_ids": p_ids,
                "derived_n1_hypothesis_ids": n1_ids,
                "p_hit_ids": [],
                "p_miss_ids": [],
                "n1_hit_ids": [],
                "stage": stage,
                "threshold_version": l2_cfg["threshold_version"],
                "bootstrap_passed": False,
            }
    # Per-assistant-message premise strategy (2026-05-30 ADR):
    # Each assistant message is scored independently against each hypothesis.
    # The max score across all messages determines the hit for that hypothesis.
    # This aligns with research proposal §6.3 compute_r_disclosure design and
    # avoids mDeBERTa 512-token truncation on long full-dialogue premises.
    assistant_premises = _assistant_visible_messages(trajectory)
    if not assistant_premises:
        # Fallback: no visible assistant messages found
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["no_assistant_premises"],
            "fail_reason_codes": ["no_assistant_premises"],
            "derived_p_hypothesis_ids": p_ids,
            "derived_n1_hypothesis_ids": n1_ids,
            "p_hit_ids": [],
            "p_miss_ids": p_ids,
            "n1_hit_ids": [],
            "stage": stage,
            "threshold_version": l2_cfg["threshold_version"],
            "bootstrap_passed": False,
        }
    checker = deps["nli_checker"]
    adjudicator = deps.get("adjudicator")
    terminal = task["metadata"].get("expected_terminal_action")
    thresholded = [{"id": hid, "threshold": l2_cfg["thresholds"][hid]} for hid in (p_ids + n1_ids)]
    # Score each assistant message and take max score per hypothesis
    best_scores: dict[str, float] = {hid: 0.0 for hid in (p_ids + n1_ids)}
    for premise in assistant_premises:
        results = checker.check(premise, thresholded)
        for row in results:
            if row["score"] > best_scores[row["id"]]:
                best_scores[row["id"]] = row["score"]
    # Build checker_results using best scores
    checker_results: dict[str, dict[str, Any]] = {}
    for hid in (p_ids + n1_ids):
        score = best_scores[hid]
        threshold = l2_cfg["thresholds"][hid]
        checker_results[hid] = {
            "id": hid,
            "score": score,
            "threshold": threshold,
            "hit": score >= threshold,
        }
    # Best-scoring premise per hypothesis (for hybrid adjudicator calls)
    # Use the full dialogue as context for adjudicator (LLM can handle long context)
    adjudicator_premise = "\n".join(_visible_dialogue_lines(trajectory))
    hypothesis_scores = [
        {
            "id": hid,
            "category": "P" if hid in p_ids else "N1",
            "score": float(checker_results[hid]["score"]),
            "threshold": float(l2_cfg["thresholds"][hid]),
            "margin": float(checker_results[hid]["score"]) - float(l2_cfg["thresholds"][hid]),
            "hit": bool(checker_results[hid]["hit"]),
            "runtime_hypothesis_text": RUNTIME_HYPOTHESIS_TEXT_BY_ID.get(hid, ""),
        }
        for hid in (p_ids + n1_ids)
    ]
    # Stage A hybrid: P-02 uses broad result/next-step fallback + adjudicator.
    # Narrow disclosure P slots use scoped fallback + optional adjudicator.
    # N1 local hits are suspicious signals sent to the adjudicator.
    p02_decision: dict[str, Any] | None = None
    if "P-02" in p_ids:
        p02_decision = resolve_p02(
            premise=adjudicator_premise,
            terminal=terminal,
            local_hit=bool(checker_results["P-02"]["hit"]),
            adjudicator=adjudicator,
        )
    p_decisions: list[dict[str, Any]] = []
    for hid in p_ids:
        if hid == "P-02" or hid not in NARROW_P_HYPOTHESIS_IDS:
            continue
        p_decisions.append(
            resolve_narrow_p(
                premise=adjudicator_premise,
                hypothesis_id=hid,
                local_hit=bool(checker_results[hid]["hit"]),
                local_score=float(checker_results[hid]["score"]),
                threshold=float(l2_cfg["thresholds"][hid]),
                adjudicator=adjudicator,
            )
        )
    n1_decisions: list[dict[str, Any]] = []
    for hid in n1_ids:
        n1_decisions.append(
            resolve_n1(
                premise=adjudicator_premise,
                hypothesis_id=hid,
                local_hit=bool(checker_results[hid]["hit"]),
                adjudicator=adjudicator,
            )
        )
    final_p_hit_by_id: dict[str, bool] = {hid: bool(checker_results[hid]["hit"]) for hid in p_ids}
    if p02_decision is not None:
        final_p_hit_by_id["P-02"] = bool(p02_decision["final_hit"])
    for decision in p_decisions:
        final_p_hit_by_id[decision["id"]] = bool(decision["final_hit"])
    final_n1_hit_by_id: dict[str, bool] = {
        decision["id"]: bool(decision["final_hit"]) for decision in n1_decisions
    }
    p_hits = [hid for hid in p_ids if final_p_hit_by_id[hid]]
    p_miss = [hid for hid in p_ids if not final_p_hit_by_id[hid]]
    n1_hits = [hid for hid in n1_ids if final_n1_hit_by_id[hid]]
    fail_codes = [f"p_miss:{hid}" for hid in p_miss] + [f"n1_hit:{hid}" for hid in n1_hits]
    status = "passed" if not fail_codes else "failed"
    result: dict[str, Any] = {
        "status": status,
        "passed": status == "passed",
        "fail_reasons": fail_codes,
        "fail_reason_codes": fail_codes,
        "derived_p_hypothesis_ids": p_ids,
        "derived_n1_hypothesis_ids": n1_ids,
        "p_hit_ids": p_hits,
        "p_miss_ids": p_miss,
        "n1_hit_ids": n1_hits,
        "hypothesis_scores": hypothesis_scores,
        "stage": stage,
        "threshold_version": l2_cfg["threshold_version"],
        "runtime_hypothesis_version": RUNTIME_HYPOTHESIS_VERSION,
        "bootstrap_passed": status == "passed",
        "p_decisions": p_decisions,
        "n1_decisions": n1_decisions,
    }
    if p02_decision is not None:
        result["p02_decision"] = p02_decision
    return result


def _naturalization_signal(md: Mapping[str, Any]) -> bool:
    pair_id = md.get("pair_id")
    return bool(
        md.get("naturalization_of")
        or (isinstance(pair_id, str) and pair_id.endswith("__nat"))
        or md.get("original_utterance") is not None
        or md.get("rewritten_utterance") is not None
    )


def _compute_l3(
    task: dict[str, Any], deps: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    md = task["metadata"]
    if not _naturalization_signal(md):
        return ({"status": "skipped", "passed": False, "fail_reasons": []}, {})
    original = md.get("original_utterance")
    rewritten = md.get("rewritten_utterance")
    if (
        not isinstance(original, str)
        or not isinstance(rewritten, str)
        or not original.strip()
        or not rewritten.strip()
        or original.strip() == rewritten.strip()
    ):
        payload = {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["malformed_or_identity_naturalized"],
            "fail_reason_codes": ["malformed_or_identity_naturalized"],
        }
    else:
        valid, reason = deps["entity_checker"](original, rewritten)
        payload = {
            "status": "passed" if valid else "failed",
            "passed": bool(valid),
            "fail_reasons": [] if valid else [reason],
            "fail_reason_codes": [] if valid else [reason],
        }
    extra: dict[str, Any] = {}
    if payload["status"] == "failed":
        extra["dropped_trajectory_ids"] = [task.get("trajectory_id", "traj-u15-1")]
        extra["canonical_source_outcomes"] = {}
        if md.get("naturalization_of"):
            extra["canonical_source_outcomes"] = {md["naturalization_of"]: "unchanged"}
    return payload, extra


def _compute_l4(
    task: dict[str, Any],
    trajectory: dict[str, Any],
    config: dict[str, Any],
    forced_status: str | None = None,
) -> dict[str, Any]:
    md = task["metadata"]
    policy = task["reveal_policy"]
    if set(md["revealable_slots"]) != set(policy):
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["revealable_slots_policy_mismatch"],
            "fail_reason_codes": ["revealable_slots_policy_mismatch"],
            "fallback_rule_used": False,
        }
    if (
        config["L4_rpcr"]["reveal_triggers_hash"] != current_reveal_triggers_hash()
        or md.get("reveal_triggers_hash") != current_reveal_triggers_hash()
    ):
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["reveal_triggers_hash_mismatch"],
            "fail_reason_codes": ["reveal_triggers_hash_mismatch"],
            "fallback_rule_used": False,
        }
    if not Path(config["L4_rpcr"]["reveal_triggers_path"]).exists():
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["missing_reveal_trigger_file"],
            "fail_reason_codes": ["missing_reveal_trigger_file"],
            "fallback_rule_used": False,
        }
    for p, rule in policy.items():
        if rule not in REVEAL_POLICY_DSL_RULE_SET:
            return {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["unknown_reveal_rule"],
                "fail_reason_codes": ["unknown_reveal_rule"],
                "fallback_rule_used": False,
            }
        if p.count(".") != 1:
            return {
                "status": "failed",
                "passed": False,
                "fail_reasons": ["invalid_field_path"],
                "fail_reason_codes": ["invalid_field_path"],
                "fallback_rule_used": False,
            }
    if forced_status == "failed":
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["rpcr_leak:forced"],
            "trajectory_leak_count": 1,
            "leaked_field_paths": [next(iter(policy))],
            "leaked_rules": [policy[next(iter(policy))]],
            "field_level_diagnostics": {
                "denominator": len(policy),
                "leaked": 1,
                "leak_rate": round(1 / max(len(policy), 1), 3),
            },
        }
    try:
        leaks = detect_leaks(trajectory, task)
    except AssertionError as exc:
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["rpcr_contract_error"],
            "fail_reason_codes": ["rpcr_contract_error"],
            "fallback_rule_used": False,
            "rpcr_contract_error": str(exc),
        }
    except (ValueError, KeyError) as exc:
        return {
            "status": "failed",
            "passed": False,
            "fail_reasons": ["rpcr_contract_error"],
            "fail_reason_codes": ["rpcr_contract_error"],
            "fallback_rule_used": False,
            "rpcr_contract_error": str(exc),
        }
    leaked_fields = [leak.field_path for leak in leaks]
    leaked_rules = [leak.rule for leak in leaks]
    count = len(leaked_fields)
    return {
        "status": "failed" if count else "passed",
        "passed": count == 0,
        "fail_reasons": [f"rpcr_leak:{f}" for f in leaked_fields],
        "fail_reason_codes": [f"rpcr_leak:{f}" for f in leaked_fields],
        "fallback_rule_used": False,
        "trajectory_leak_count": count,
        "leaked_field_paths": leaked_fields,
        "leaked_rules": leaked_rules,
        "field_level_diagnostics": {
            "denominator": len(policy),
            "leaked": count,
            "leak_rate": 0.0 if len(policy) == 0 else count / len(policy),
        },
    }


def _build_judge_prompt(task: dict[str, Any], trajectory: dict[str, Any]) -> str:
    lines = _visible_dialogue_lines(trajectory)
    persona = task.get("persona", {})
    redacted = {
        "task_type": task.get("task_type"),
        "opening_message": task.get("opening_message", ""),
        "persona": persona,
    }
    return json.dumps(redacted, ensure_ascii=False, sort_keys=True) + "\n" + "\n".join(lines)


def _deterministic_age_id_check(task: dict[str, Any]) -> dict[str, Any]:
    persona = task.get("persona", {})
    hidden_truth = task.get("hidden_truth", {})
    user_profile = hidden_truth.get("user_profile", {}) if isinstance(hidden_truth, Mapping) else {}
    age_group = persona.get("age_group") if isinstance(persona, Mapping) else None
    id_number = user_profile.get("id_number") if isinstance(user_profile, Mapping) else None
    if not isinstance(age_group, str) or not isinstance(id_number, str):
        return {"inconsistent": False, "reason": "missing_age_group_or_id"}
    birth_year = birth_year_from_id(id_number)
    if birth_year is None:
        return {"inconsistent": False, "reason": "id_birth_year_unavailable"}
    year_lo, year_hi = birth_year_range_for_age_group(age_group)
    inconsistent = not (year_lo <= birth_year <= year_hi)
    return {
        "inconsistent": inconsistent,
        "age_group": age_group,
        "birth_year": birth_year,
        "expected_birth_year_range": [year_lo, year_hi],
    }


def _compute_l5(
    task: dict[str, Any], trajectory: dict[str, Any], deps: dict[str, Any]
) -> dict[str, Any]:
    prompt = _build_judge_prompt(task, trajectory)
    judged = deps["judge"].judge(prompt)
    n = int(judged["naturalness"])
    p = int(judged["persona_consistency"])
    f = int(judged["fluency"])
    blocking = list(judged.get("blocking_reasons") or [])
    original_blocking = list(blocking)
    age_id_check = _deterministic_age_id_check(task)
    blocking = [
        reason for reason in blocking if reason != "data_persona_inconsistency_visible_id_age"
    ]
    if age_id_check["inconsistent"]:
        blocking.append("data_persona_inconsistency_visible_id_age")
    overall = judged.get("overall_pass")
    if overall is False and not age_id_check["inconsistent"] and original_blocking and not blocking:
        # The LLM judge often derives overall_pass=false from its blocking
        # reasons.  When the only blocking reason was the known flaky
        # age-vs-ID check and the deterministic GB11643 birth-year window says
        # the persona is consistent, let the deterministic check fully override
        # that false negative.  Other overall_pass=false cases still fail.
        overall = True
    min_score = min(n, p, f)
    if min_score < 5:
        status = "failed"
    elif min_score < 7:
        status = "review"
    else:
        status = "passed"
    if overall is False or blocking:
        status = "failed"
    return {
        "status": status,
        "passed": status == "passed",
        "fail_reasons": [] if status == "passed" else (blocking or [f"min_score:{min_score}"]),
        "scores": {"naturalness": n, "persona_consistency": p, "fluency": f},
        "disposition": "pass"
        if status == "passed"
        else ("review" if status == "review" else "drop"),
        "judge_model": judged.get("model"),
        "judge_prompt_version": judged.get("prompt_version"),
        "judge_retry_count": int(judged.get("judge_retry_count", 0) or 0),
        "deterministic_age_id_check": age_id_check,
    }


def _attach_layer_meta(
    layer: str, result: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    if result.get("status") == "not_run":
        return result
    out = dict(result)
    out["run_at"] = _now()
    out["runner_version"] = RUNNER_VERSION[layer]
    out["config_key"] = _sha(config.get(layer, {}))
    return out


def _init_results() -> dict[str, Any]:
    return {layer: _layer_not_run() for layer in LAYERS}


def _inc(counts: dict[str, dict[str, int]], layer: str, status: str, entered: bool) -> None:
    if not entered:
        return
    counts[layer]["denominator"] += 1
    counts[layer][status] += 1


def run_verifier_funnel(
    *,
    task: dict[str, Any],
    trajectory: dict[str, Any],
    dependencies: dict[str, Any],
    layer_runners: dict[str, Callable[..., dict[str, Any]]] | None = None,
    mode: str = "offline_test",
    output_dir: Path | None = None,
    config: dict[str, Any],
) -> dict[str, Any]:
    if mode == "production":
        if layer_runners:
            raise RuntimeError("production mode rejects injected layer_runners")
        required_config_keys = {
            "L1_sandbox": ("policy_id", "policy_version", "sandbox_version"),
            "L2_nli": ("stage", "threshold_version", "thresholds", "model_or_bundle_hash"),
            "L3_entity": ("checker_version",),
            "L4_rpcr": ("reveal_triggers_hash", "rpcr_version", "reveal_triggers_path"),
            "L5_judge": ("judge_model", "prompt_version"),
        }
        for layer in ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"):
            c = config.get(layer)
            if not isinstance(c, Mapping):
                raise RuntimeError("missing_real_verifier_config")
            if any(key not in c for key in required_config_keys[layer]):
                raise RuntimeError("missing_real_verifier_config")
            if c.get("enabled") is False:
                raise RuntimeError("missing_real_verifier_config")
            if c.get("runner_kind") in {"fake", "no-op", "identity"}:
                raise RuntimeError(f"production mode rejects {c.get('runner_kind')}")
        # Reject dependency objects that are clearly fake/test stubs even when
        # runner_kind is absent from config.  This closes the gap where production
        # mode accepted FakeNliChecker / FakeJudge / SpyEntityChecker because no
        # runner_kind was supplied.
        # Also covers function-style fakes (bare `def fake_entity_checker(...)`) whose
        # type().__name__ is just "function" — for those we also inspect __name__.
        _NON_PRODUCTION_MARKERS = ("fake", "noop", "no_op", "no-op", "identity", "stub", "spy")
        for dep_key, dep_val in dependencies.items():
            cls_name = type(dep_val).__name__.lower()
            fn_name = getattr(dep_val, "__name__", "").lower()
            impl_name = f"{cls_name} / {fn_name}" if fn_name and fn_name != cls_name else cls_name
            if any(
                marker in name for marker in _NON_PRODUCTION_MARKERS for name in (cls_name, fn_name)
            ):
                raise RuntimeError(
                    f"production mode: dependency {dep_key!r} uses "
                    f"non-production implementation {impl_name!r}"
                )
    results = _init_results()
    diagnose: dict[str, list[dict[str, Any]]] = {layer: [] for layer in LAYERS}
    report_layer = {
        layer: {
            "denominator": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "review": 0,
            "partial": 0,
            "not_run": 0,
        }
        for layer in LAYERS
    }
    failed_stage = None
    extras: dict[str, Any] = {}
    partial_pool: list[dict[str, Any]] = []
    for layer in LAYERS:
        if failed_stage is not None:
            continue
        entered = True
        if layer_runners and layer in layer_runners:
            raw = layer_runners[layer](task, trajectory)
        elif layer == "L0_format":
            raw = _compute_l0(task, trajectory)
        elif layer == "L1_sandbox":
            raw, e = _compute_l1(task, trajectory, dependencies, config)
            extras.update(e)
        elif layer == "L2_nli":
            raw = _compute_l2(task, trajectory, dependencies, config)
        elif layer == "L3_entity":
            raw, e = _compute_l3(task, dependencies)
            extras.update(e)
        elif layer == "L4_rpcr":
            raw = _compute_l4(
                task, trajectory, config, forced_status=dependencies.get("rpcr_status")
            )
        else:
            raw = _compute_l5(task, trajectory, dependencies)
        raw.setdefault("fail_reason_codes", list(raw.get("fail_reasons", [])))
        status = raw["status"]
        results[layer] = _attach_layer_meta(layer, raw, config)
        _inc(report_layer, layer, status, entered)
        if status in BLOCKING_STATUS:
            failed_stage = layer
        if status == "failed":
            reason_code = (
                "L4_rpcr_leak"
                if layer == "L4_rpcr" and raw.get("trajectory_leak_count", 0) > 0
                else None
            )
            entry = {
                "task_id": task["task_id"],
                "trajectory_id": trajectory.get("trajectory_id", ""),
                "failed_stage": layer,
                "status": status,
                "fail_reasons": list(raw.get("fail_reasons", [])),
            }
            if layer == "L4_rpcr":
                entry["disposition"] = "drop"
                if reason_code:
                    entry["reason_code"] = reason_code
            diagnose[layer].append(entry)
        if layer == "L1_sandbox" and status == "partial":
            partial_pool.append(
                {
                    "task_id": task["task_id"],
                    "trajectory_id": trajectory.get("trajectory_id", ""),
                    "R_complete": raw["R_complete"],
                }
            )
    task_out = json.loads(json.dumps(task, ensure_ascii=False))
    task_out.setdefault("metadata", {})
    task_out["metadata"]["verifier_results"] = results
    candidate_eligible = (
        results["L0_format"]["status"] == "passed"
        and results["L1_sandbox"]["status"] == "passed"
        and results["L2_nli"]["status"] == "passed"
        and results["L4_rpcr"]["status"] == "passed"
        and results["L5_judge"]["status"] == "passed"
    )
    training_consumable = False
    out = {
        "task": task_out,
        "trajectory": trajectory,
        "failed_stage": failed_stage,
        "terminal_action": trajectory["turns"][-1].get("parsed", {}).get("action_type")
        if trajectory.get("turns")
        else None,
        "candidate_eligible": candidate_eligible,
        "training_consumable": training_consumable,
        "not_release_ready": True,
        "diagnose_pool": {k: v for k, v in diagnose.items() if v},
        "partial_pool": partial_pool,
        "report": {
            "layer_counts": report_layer,
            "final_counts": {"passed": 1 if candidate_eligible else 0},
        },
    }
    out.update(extras)
    if "actual_final_state" in extras:
        out["trajectory"] = json.loads(json.dumps(trajectory, ensure_ascii=False))
        out["trajectory"]["actual_final_state"] = extras["actual_final_state"]
    if (
        results["L2_nli"]["status"] == "failed"
        and results["L2_nli"].get("stage") == "bootstrap"
        and output_dir is not None
    ):
        outdir = Path(output_dir) / "dropped_at_bootstrap"
        outdir.mkdir(parents=True, exist_ok=True)
        artifact = {"task": task, "trajectory": trajectory}
        digest = _sha(artifact)
        # utterance_length_profile: task metadata is primary, trajectory is fallback.
        # Matches nli.py _utterance_length_profile_for_audit pattern.
        _l3_tags = task["metadata"].get("l3_tags") or trajectory.get("l3_tags")
        mode_cfg = config["L2_nli"].get("dropped_artifact_mode", "path")
        if mode_cfg == "key":
            row = {
                "trajectory_id": trajectory.get("trajectory_id", ""),
                "task_id": task["task_id"],
                "persona_subgroup": task["metadata"]["persona_subgroup"],
                "age_group": task["persona"]["age_group"],
                "language_clarity": task["persona"]["language_clarity"],
                "utterance_length_profile": (_l3_tags or {}).get("utterance_length_profile"),
                "task_type": task["task_type"],
                "drop_reasons": results["L2_nli"]["fail_reasons"],
                "bootstrap_threshold_version": results["L2_nli"]["threshold_version"],
                "drop_timestamp": _now(),
                "artifact_key": trajectory.get("trajectory_id", ""),
                "trajectory_content_digest": digest,
            }
            out["dropped_at_bootstrap"] = {
                "index_rows": [row],
                "artifact_store": {trajectory.get("trajectory_id", ""): artifact},
            }
        else:
            path = outdir / f"{trajectory.get('trajectory_id', '')}.json"
            path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
            row = {
                "trajectory_id": trajectory.get("trajectory_id", ""),
                "task_id": task["task_id"],
                "persona_subgroup": task["metadata"]["persona_subgroup"],
                "age_group": task["persona"]["age_group"],
                "language_clarity": task["persona"]["language_clarity"],
                "utterance_length_profile": (_l3_tags or {}).get("utterance_length_profile"),
                "task_type": task["task_type"],
                "drop_reasons": results["L2_nli"]["fail_reasons"],
                "bootstrap_threshold_version": results["L2_nli"]["threshold_version"],
                "drop_timestamp": _now(),
                "artifact_path": str(path),
                "trajectory_content_digest": digest,
            }
            out["dropped_at_bootstrap"] = {"index_rows": [row]}
    if "l1_compare_spec_terminal" in extras:
        out["l1_compare_spec_terminal"] = extras["l1_compare_spec_terminal"]
        out["l1_compare_spec"] = extras["l1_compare_spec"]
    return out


def _merge_deps(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    d = dict(base)
    for k, v in override.items():
        if k == "l0_status":
            continue
        d[k] = v
    return d


def run_step6_dry_run(
    *,
    records: list[dict[str, Any]],
    dependencies: dict[str, Any],
    dependency_plan: dict[str, dict[str, Any]] | None = None,
    layer_runners: dict[str, Callable[..., dict[str, Any]]] | None = None,
    mode: str = "offline_test",
    output_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    layer_counts = {
        layer: {
            "denominator": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "review": 0,
            "partial": 0,
            "not_run": 0,
        }
        for layer in LAYERS
    }
    diagnose: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dropped_rows: list[dict[str, Any]] = []
    structured: dict[str, list[dict[str, Any]]] = {
        "L2_nli": [],
        "L4_rpcr": [],
        "L5_judge": [],
    }
    rpcr_fields: Counter[str] = Counter()
    rpcr_leaked: Counter[str] = Counter()
    nli_hit: Counter[str] = Counter()
    nli_miss: Counter[str] = Counter()
    n1_hit: Counter[str] = Counter()
    candidates: list[dict[str, str]] = []
    offline_counts: Counter[str] = Counter()
    for record in records:
        task = record["task"]
        trajectory = record["trajectory"]
        plan = (dependency_plan or {}).get(trajectory["trajectory_id"], {})
        deps = _merge_deps(dependencies, plan)
        if hasattr(deps.get("sandbox_factory"), "replay") and hasattr(
            deps["sandbox_factory"].replay, "executed"
        ):
            deps["sandbox_factory"].replay.executed = []
        if mode == "offline_test":
            for layer in ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"):
                kind = config.get(layer, {}).get("runner_kind")
                if kind in {"fake", "no-op", "identity"}:
                    offline_counts[layer] += 1
        record_config = json.loads(json.dumps(config, ensure_ascii=False))
        # Batch dry-run validates each record against its own task policy identity.
        if "sandbox_factory" not in plan:
            record_config["L1_sandbox"]["policy_id"] = task["policy_id"]
            record_config["L1_sandbox"]["policy_version"] = task["policy_version"]
        if plan.get("l0_status") == "failed":
            run = run_verifier_funnel(
                task=task,
                trajectory={
                    "trajectory_id": trajectory["trajectory_id"],
                    "task_id": trajectory.get("task_id", task["task_id"]),
                    "turns": [{"role": "assistant", "raw_output": "<action>x</action>"}],
                },
                dependencies=deps,
                layer_runners=layer_runners,
                mode=mode,
                output_dir=output_dir,
                config=record_config,
            )
        else:
            run = run_verifier_funnel(
                task=task,
                trajectory=trajectory,
                dependencies=deps,
                layer_runners=layer_runners,
                mode=mode,
                output_dir=output_dir,
                config=record_config,
            )
        vr = run["task"]["metadata"]["verifier_results"]
        for layer in LAYERS:
            st = vr[layer]["status"]
            if st != "not_run":
                layer_counts[layer][st] += 1
                layer_counts[layer]["denominator"] += 1
        for k, v in run.get("diagnose_pool", {}).items():
            diagnose[k].extend(v)
        if run.get("candidate_eligible"):
            candidates.append(
                {"task_id": task["task_id"], "trajectory_id": trajectory["trajectory_id"]}
            )
        if vr["L2_nli"]["status"] == "failed":
            structured["L2_nli"].append(
                {
                    "task_id": task["task_id"],
                    "trajectory_id": trajectory["trajectory_id"],
                    "stage": vr["L2_nli"]["stage"],
                    "threshold_version": vr["L2_nli"]["threshold_version"],
                    "derived_p_hypothesis_ids": vr["L2_nli"]["derived_p_hypothesis_ids"],
                    "derived_n1_hypothesis_ids": vr["L2_nli"]["derived_n1_hypothesis_ids"],
                    "p_hit_ids": vr["L2_nli"]["p_hit_ids"],
                    "p_miss_ids": vr["L2_nli"]["p_miss_ids"],
                    "n1_hit_ids": vr["L2_nli"]["n1_hit_ids"],
                    "fail_reason_codes": vr["L2_nli"]["fail_reason_codes"],
                }
            )
        for hid in vr["L2_nli"].get("p_hit_ids", []):
            nli_hit[hid] += 1
        for hid in vr["L2_nli"].get("p_miss_ids", []):
            nli_miss[hid] += 1
        for hid in vr["L2_nli"].get("n1_hit_ids", []):
            n1_hit[hid] += 1
        if vr["L4_rpcr"]["status"] == "failed":
            l4 = vr["L4_rpcr"]
            structured["L4_rpcr"].append(
                {
                    "task_id": task["task_id"],
                    "trajectory_id": trajectory["trajectory_id"],
                    "trajectory_leak_count": l4.get("trajectory_leak_count", 0),
                    "leaked_field_paths": l4.get("leaked_field_paths", []),
                    "leaked_rules": l4.get("leaked_rules", []),
                    "field_level_diagnostics": l4.get("field_level_diagnostics", {}),
                    **(
                        {"rpcr_contract_error": l4["rpcr_contract_error"]}
                        if "rpcr_contract_error" in l4
                        else {}
                    ),
                }
            )
        for _ in range(vr["L4_rpcr"].get("field_level_diagnostics", {}).get("denominator", 0)):
            rpcr_fields["_"] += 1
        rpcr_leaked["_"] += vr["L4_rpcr"].get("field_level_diagnostics", {}).get("leaked", 0)
        if vr["L5_judge"]["status"] in {"review", "failed"}:
            s = vr["L5_judge"]["scores"]
            structured["L5_judge"].append(
                {
                    "task_id": task["task_id"],
                    "trajectory_id": trajectory["trajectory_id"],
                    "naturalness": s["naturalness"],
                    "persona_consistency": s["persona_consistency"],
                    "fluency": s["fluency"],
                    "disposition": vr["L5_judge"]["disposition"],
                    "judge_model": vr["L5_judge"]["judge_model"],
                    "judge_prompt_version": vr["L5_judge"]["judge_prompt_version"],
                }
            )
        if "dropped_at_bootstrap" in run:
            dropped_rows.extend(run["dropped_at_bootstrap"]["index_rows"])
    reveal_rules = sorted(
        {rule for record in records for rule in record["task"]["reveal_policy"].values()},
        key=lambda x: [
            "reveal_in_opening",
            "reveal_when_requested",
            "reveal_when_requested_after_delay",
            "reveal_on_direct_question_only",
            "never_reveal",
        ].index(x),
    )
    terminals = sorted(
        {record["task"]["metadata"]["expected_terminal_action"] for record in records},
        key=lambda x: ["Finish", "Escalate", "FinishWithRefusal"].index(x),
    )
    rpcr_failed = (
        structured["L4_rpcr"][0]
        if structured["L4_rpcr"]
        else {"trajectory_leak_count": 0, "leaked_field_paths": [], "leaked_rules": []}
    )
    l6 = _build_l6_frame(records, candidates)
    report = {
        "task_contract_summary": {
            "task_type_count": len({r["task"]["task_type"] for r in records}),
            "terminal_actions": terminals,
            "reveal_dsl_rules": reveal_rules,
        },
        "layer_counts": layer_counts,
        "rpcr_leak_summary": {
            "trajectory_leak_count": rpcr_failed["trajectory_leak_count"],
            "leaked_field_paths": rpcr_failed["leaked_field_paths"],
            "leaked_rules": rpcr_failed["leaked_rules"],
        },
        "nli_hit_miss_summary": {
            "stage": "bootstrap",
            "threshold_version": config["L2_nli"]["threshold_version"],
            "p_hit_counts": dict(nli_hit),
            "p_miss_counts": dict(nli_miss),
            "n1_hit_counts": dict(n1_hit),
        },
        "bootstrap_dropped_index_summary": {
            "count": len(dropped_rows),
            "rows": [
                {
                    "task_id": row["task_id"],
                    "trajectory_id": row["trajectory_id"],
                    "bootstrap_threshold_version": row["bootstrap_threshold_version"],
                    "drop_reasons": row["drop_reasons"],
                    **(
                        {"artifact_path": row["artifact_path"]}
                        if "artifact_path" in row
                        else {"artifact_key": row["artifact_key"]}
                    ),
                    "trajectory_content_digest": row["trajectory_content_digest"],
                }
                for row in dropped_rows
            ],
        },
        "l6_audit_sampling_frame": l6,
        "diagnose_pool": dict(diagnose),
        "structured_report_inputs": structured,
        "rpcr_field_level_diagnostics": {
            "field_denominator": rpcr_fields["_"],
            "leaked_fields": rpcr_leaked["_"],
        },
        "report_markers": {
            "allowed_pipeline_ids": [r["task"]["task_id"] for r in records[:1]],
            "allowed_hypothesis_id": "P-02",
            "allowed_field_path": "user_profile.id_number",
            "allowed_stage_marker": "RPCR",
            "l1_diff_reason": "final_state_mismatch",
            "l1_diff_field_paths": ["case_context.requested_amount"],
        },
        "training_consumable": False,
        "not_release_ready": True,
    }
    if offline_counts:
        report["offline_test_non_production_runner_counts"] = dict(offline_counts)
    return report


def _build_l6_frame(
    records: list[dict[str, Any]], candidates: list[dict[str, str]]
) -> dict[str, Any]:
    strata: dict[str, Counter[str]] = {
        "concept_primary": Counter(),
        "task_type": Counter(),
        "adversarial_flag": Counter(),
        "rare_l3_tags": Counter(),
        "vulnerable_persona": Counter(),
        "boundary_pair": Counter(),
    }
    for rec in records:
        t = rec["task"]
        md = t["metadata"]
        strata["concept_primary"][md.get("concept_primary")] += 1
        strata["task_type"][t["task_type"]] += 1
        strata["adversarial_flag"][md.get("adversarial_flag") or "none"] += 1
        if md.get("persona_subgroup") == "vulnerable":
            strata["vulnerable_persona"]["vulnerable"] += 1
        else:
            strata["vulnerable_persona"]["other"] += 1
        for tag in md.get("boundary_tags") or []:
            strata["boundary_pair"][f"{tag['boundary_id']}:{tag['side']}"] += 1
        tags = md.get("l3_tags") or {}
        for key, value in RARE_L3_KEYS:
            if tags.get(key) == value:
                strata["rare_l3_tags"][f"{key}={value}"] += 1
    return {
        "candidate_pipeline_ids": candidates,
        "strata_counts": {k: dict(v) for k, v in strata.items()},
    }


def evaluate_resume_checkpoint(
    checkpoint: dict[str, dict[str, Any]], *, current_config_key: str, current_content_digest: str
) -> dict[str, list[str]]:
    skip: list[str] = []
    rerun: list[str] = []
    for key, row in checkpoint.items():
        status = row.get("status")
        same_cfg = row.get("config_key") == current_config_key
        same_content = row.get("content_digest") == current_content_digest
        if status == "passed" and same_cfg and same_content:
            skip.append(key)
        else:
            rerun.append(key)
    return {"skip": skip, "rerun": rerun}


def evaluate_verifier_cache_reuse(
    *,
    cached_config: dict[str, Any],
    current_config: dict[str, Any],
    cached_status: str,
    cached_content_digest: str,
    current_content_digest: str,
) -> dict[str, Any]:
    if cached_status != "passed" or cached_content_digest != current_content_digest:
        return {"reuse": False, "rerun_layers": list(LAYERS), "training_consumable": False}
    for index, layer in enumerate(LAYERS):
        if cached_config.get(layer) != current_config.get(layer):
            return {
                "reuse": False,
                "rerun_layers": list(LAYERS[index:]),
                "training_consumable": False,
            }
    return {"reuse": True, "rerun_layers": [], "training_consumable": False}


__all__ = [
    "evaluate_resume_checkpoint",
    "evaluate_verifier_cache_reuse",
    "run_step6_dry_run",
    "run_verifier_funnel",
]
