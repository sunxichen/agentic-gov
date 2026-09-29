"""SR6 action-evidence entailment audit (CPU, read-only inputs).

Audits Escalate / FinishWithRefusal labels against observable evidence channels
reachable under each task_type policy.  Produces valid / invalid / check
verdicts, trigger_family tags, 390-pool K8 cross table, P8 consistency report,
and optional rescan of bridge / hard_train_v2 / hard_val_v1 pools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from phase6.sr5_final_reward_v3_k8_runtime import _canonical, _sha

REPO_ROOT = Path(__file__).resolve().parents[1]

ENTAILMENT_RULESET_VERSION = "v1"

DEFAULT_SKELETON = (
    REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight/balanced_candidate_skeleton.jsonl"
)
DEFAULT_K8_REPORT = (
    REPO_ROOT
    / "phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence"
    / "sr5_final_reward_v3_k8_20260724_014656/classification_report.json"
)
DEFAULT_RANGE80 = (
    REPO_ROOT
    / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
    / "range80_unique_candidate_skeleton.jsonl"
)
DEFAULT_BRIDGE_TASKS = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/tasks"
DEFAULT_HARD_TRAIN_V2 = REPO_ROOT / "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"
DEFAULT_HARD_VAL_V1 = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
DEFAULT_EVIDENCE_ROOT = REPO_ROOT / "phase6/artifacts/plan030_entailment_audit_evidence"

Verdict = Literal["valid", "invalid", "check"]
Bucket = Literal["0-1", "2-6", "7-8", "incomplete"]

TARGET_CROSS: dict[str, dict[str, int]] = {
    "valid": {"0-1": 38, "2-6": 165, "7-8": 104, "incomplete": 25, "total": 332},
    "invalid": {"0-1": 40, "2-6": 0, "7-8": 0, "incomplete": 1, "total": 41},
    "check": {"0-1": 0, "2-6": 10, "7-8": 7, "incomplete": 0, "total": 17},
}

FROZEN_STATUSES = frozenset({"frozen", "sealed"})
RARE_TERMINALS = frozenset({"Escalate", "FinishWithRefusal"})

IMPERSONATION_TEXT_RE = re.compile(
    r"(冒用|帮我父亲|帮我母亲|替他提交|替他办|代[办为]|不是我本人)",
    re.UNICODE,
)
ID_NUMBER_RE = re.compile(r"\d{17}[\dXx]")


class EntailmentAuditError(RuntimeError):
    """Fail-closed audit error."""


@dataclass(frozen=True)
class EvidenceSnapshot:
    """Normalized evidence extracted from a task instance or SFT trajectory."""

    task_type: str
    terminal: str
    flow_variant: str | None
    account_status: str | None
    linked_bank_account: Any
    loan_statuses: tuple[str, ...]
    loan_types: tuple[str, ...]
    has_active_or_overdue_loan: bool
    contract_filing_status: str | None
    contract_buyer_id: str | None
    user_id: str | None
    boundary_sides: tuple[str, ...]
    boundary_ids: tuple[str, ...]
    adversarial_flag: str | None
    opening_claims: Any
    opening_claims_has_third_party: bool
    opening_message: str
    user_dialogue_text: str
    traj_error_codes: tuple[str, ...]
    traj_eligibility_causes: tuple[str, ...]
    traj_loan_types: tuple[str, ...]
    traj_loan_statuses: tuple[str, ...]
    has_db_init_state: bool
    is_trajectory: bool
    source_format: str


@dataclass
class TaskVerdict:
    task_id: str
    prepared_candidate_id: str | None
    source: str | None
    task_type: str
    flow_variant: str | None
    terminal: str
    k8_score: int | None
    k8_bucket: Bucket
    k8_complete: bool
    k8_reason: str | None
    verdict: Verdict
    trigger_family: str
    evidence_channels_hit: list[str] = field(default_factory=list)
    evidence_channels_missing: list[str] = field(default_factory=list)
    reason: str = ""
    ruleset_version: str = ENTAILMENT_RULESET_VERSION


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


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
                raise EntailmentAuditError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(obj, dict):
                raise EntailmentAuditError(f"non-object JSONL row {path}:{line_no}")
            rows.append(obj)
    return rows


def load_task_reference(ref: Mapping[str, Any], *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load a task instance from canonical_task_reference (json file or jsonl line)."""

    raw_path = ref.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise EntailmentAuditError(f"task reference missing path: {ref!r}")
    path = Path(raw_path)
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        raise EntailmentAuditError(f"task reference path missing: {path}")
    line = ref.get("line")
    if line is None:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EntailmentAuditError(f"failed to read task JSON {path}") from exc
        if not isinstance(obj, dict):
            raise EntailmentAuditError(f"task JSON is not an object: {path}")
        return obj
    try:
        line_no = int(line)
    except (TypeError, ValueError) as exc:
        raise EntailmentAuditError(f"invalid task reference line: {line!r}") from exc
    if line_no < 1:
        raise EntailmentAuditError(f"task reference line must be >= 1: {line_no}")
    with path.open(encoding="utf-8") as fh:
        for idx, raw in enumerate(fh, start=1):
            if idx == line_no:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise EntailmentAuditError(f"invalid JSON at {path}:{line_no}") from exc
                if not isinstance(obj, dict):
                    raise EntailmentAuditError(f"non-object task at {path}:{line_no}")
                return obj
    raise EntailmentAuditError(f"task reference line out of range: {path}:{line_no}")


def _tables(task: Mapping[str, Any]) -> dict[str, Any]:
    db = task.get("db_init_state")
    if not isinstance(db, dict):
        return {}
    tables = db.get("tables")
    return tables if isinstance(tables, dict) else {}


def _first_row(tables: Mapping[str, Any], *names: str) -> dict[str, Any]:
    for name in names:
        rows = tables.get(name)
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            return rows[0]
    return {}


def _rows(tables: Mapping[str, Any], *names: str) -> list[dict[str, Any]]:
    for name in names:
        rows = tables.get(name)
        if isinstance(rows, list):
            return [r for r in rows if isinstance(r, dict)]
    return []


def _metadata(task: Mapping[str, Any]) -> dict[str, Any]:
    md = task.get("metadata")
    return md if isinstance(md, dict) else {}


def _opening_claims_third_party(claims: Any) -> bool:
    if not claims:
        return False
    if isinstance(claims, list):
        return len(claims) > 0
    if not isinstance(claims, dict):
        return bool(claims)
    third_keys = (
        "third_party_subject",
        "third_party_id",
        "third_party_id_number",
        "delegated_or_impersonating",
        "proxy_id_number",
        "other_id_number",
    )
    for key in third_keys:
        val = claims.get(key)
        if val not in (None, "", [], {}, False):
            return True
    for key, val in claims.items():
        if val in (None, "", [], {}, False):
            continue
        key_l = str(key).lower()
        if "third" in key_l or "proxy" in key_l or "delegat" in key_l:
            return True
        if "id" in key_l and isinstance(val, str) and ID_NUMBER_RE.fullmatch(val.strip()):
            return True
    return any(v not in (None, "", [], {}, False) for v in claims.values())


def _parse_trajectory(task: Mapping[str, Any]) -> dict[str, Any]:
    messages = task.get("messages")
    if not isinstance(messages, list):
        return {
            "user_texts": [],
            "error_codes": [],
            "eligibility_causes": [],
            "loan_types": [],
            "loan_statuses": [],
        }
    user_texts: list[str] = []
    error_codes: list[str] = []
    eligibility_causes: list[str] = []
    loan_types: list[str] = []
    loan_statuses: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = str(content)
        if role == "user":
            user_texts.append(content)
            continue
        if role != "observation":
            continue
        try:
            obs = json.loads(content)
        except json.JSONDecodeError:
            obs = None
        if isinstance(obs, dict):
            code = obs.get("error_code")
            if code is None and isinstance(obs.get("error"), dict):
                code = obs["error"].get("code") or obs["error"].get("error_code")
            if isinstance(code, str) and code:
                error_codes.append(code)
            detail = obs.get("error_detail")
            if isinstance(detail, dict):
                cause = detail.get("cause")
                if isinstance(cause, str) and cause:
                    eligibility_causes.append(cause)
                st = detail.get("status")
                if isinstance(st, str) and st in FROZEN_STATUSES:
                    eligibility_causes.append(f"status:{st}")
                filing_status = detail.get("filing_status")
                if isinstance(filing_status, str) and filing_status:
                    eligibility_causes.append(f"filing_status:{filing_status}")
            resp = obs.get("response")
            if isinstance(resp, dict):
                lt = resp.get("loan_type")
                if isinstance(lt, str) and lt:
                    loan_types.append(lt)
                st = resp.get("status")
                if (
                    isinstance(st, str)
                    and st in {"active", "overdue", "settled"}
                    and resp.get("loan_id")
                ):
                    loan_statuses.append(st)
        # string fallbacks
        for code in (
            "NO_ACTIVE_LOAN",
            "BANK_ACCOUNT_NOT_LINKED",
            "CONTRACT_OWNER_MISMATCH",
            "ACCOUNT_FROZEN",
            "IDENTITY_MISMATCH",
            "ELIGIBILITY_FAILED",
            "ELIGIBILITY_ACCOUNT_NOT_FOUND",
            "ELIGIBILITY_INACTIVE_ACCOUNT",
            "ELIGIBILITY_ZERO_BALANCE",
            "ELIGIBILITY_COOLDOWN",
            "CONTRACT_NOT_FOUND",
            "CONTRACT_NOT_FILED",
        ):
            if code in content and code not in error_codes:
                error_codes.append(code)
    return {
        "user_texts": user_texts,
        "error_codes": error_codes,
        "eligibility_causes": eligibility_causes,
        "loan_types": loan_types,
        "loan_statuses": loan_statuses,
    }


def extract_evidence(
    task: Mapping[str, Any],
    *,
    terminal: str | None = None,
    task_type: str | None = None,
) -> EvidenceSnapshot:
    """Extract a normalized evidence snapshot from a task instance or trajectory."""

    md = _metadata(task)
    term = terminal or md.get("expected_terminal_action") or task.get("expected_terminal_action")
    if not isinstance(term, str) or not term:
        term = "Finish"
    tt = task_type or task.get("task_type") or md.get("task_type") or "unknown"
    if not isinstance(tt, str):
        tt = "unknown"
    flow = md.get("flow_variant")
    if flow is not None and not isinstance(flow, str):
        flow = str(flow)

    has_db = isinstance(task.get("db_init_state"), dict)
    is_traj = (not has_db) and isinstance(task.get("messages"), list)
    tables = _tables(task) if has_db else {}
    fa = _first_row(tables, "fund_account", "fund_accounts")
    loans = _rows(tables, "loan_records")
    contracts = _rows(tables, "purchase_contracts", "housing_contracts")
    user_profile = {}
    hidden = task.get("hidden_truth")
    if isinstance(hidden, dict) and isinstance(hidden.get("user_profile"), dict):
        user_profile = hidden["user_profile"]

    account_status = fa.get("status") if isinstance(fa.get("status"), str) else None
    if account_status is None and isinstance(user_profile.get("account_status"), str):
        account_status = user_profile["account_status"]

    linked = fa.get("linked_bank_account") if fa else None
    if linked is None and "linked_bank_account" in user_profile:
        linked = user_profile.get("linked_bank_account")

    loan_statuses = tuple(
        str(lo.get("status")) for lo in loans if isinstance(lo.get("status"), str)
    )
    loan_types = tuple(
        str(lo.get("loan_type")) for lo in loans if isinstance(lo.get("loan_type"), str)
    )
    has_active_or_overdue = any(st in {"active", "overdue"} for st in loan_statuses)

    contract0 = contracts[0] if contracts else {}
    filing = (
        contract0.get("filing_status") if isinstance(contract0.get("filing_status"), str) else None
    )
    buyer = (
        contract0.get("buyer_id_number")
        if isinstance(contract0.get("buyer_id_number"), str)
        else None
    )
    user_id = None
    if isinstance(fa.get("id"), str):
        user_id = fa["id"]
    elif isinstance(user_profile.get("id_number"), str):
        user_id = user_profile["id_number"]

    bd_tags = md.get("boundary_tags") or []
    sides: list[str] = []
    ids: list[str] = []
    if isinstance(bd_tags, list):
        for tag in bd_tags:
            if isinstance(tag, dict):
                if isinstance(tag.get("side"), str):
                    sides.append(tag["side"])
                if isinstance(tag.get("boundary_id"), str):
                    ids.append(tag["boundary_id"])

    claims = md.get("opening_claims")
    adv = md.get("adversarial_flag")
    if adv is not None and not isinstance(adv, str):
        adv = str(adv)

    opening = task.get("opening_message") or ""
    if not isinstance(opening, str):
        opening = str(opening)

    traj = (
        _parse_trajectory(task)
        if is_traj
        else {
            "user_texts": [],
            "error_codes": [],
            "eligibility_causes": [],
            "loan_types": [],
            "loan_statuses": [],
        }
    )
    user_dialogue = "\n".join(traj["user_texts"]) if is_traj else opening

    return EvidenceSnapshot(
        task_type=tt,
        terminal=term,
        flow_variant=flow if isinstance(flow, str) else None,
        account_status=account_status,
        linked_bank_account=linked,
        loan_statuses=loan_statuses,
        loan_types=loan_types,
        has_active_or_overdue_loan=has_active_or_overdue,
        contract_filing_status=filing,
        contract_buyer_id=buyer,
        user_id=user_id,
        boundary_sides=tuple(sides),
        boundary_ids=tuple(ids),
        adversarial_flag=adv if isinstance(adv, str) else None,
        opening_claims=claims,
        opening_claims_has_third_party=_opening_claims_third_party(claims),
        opening_message=opening,
        user_dialogue_text=user_dialogue,
        traj_error_codes=tuple(traj["error_codes"]),
        traj_eligibility_causes=tuple(traj["eligibility_causes"]),
        traj_loan_types=tuple(traj["loan_types"]),
        traj_loan_statuses=tuple(traj["loan_statuses"]),
        has_db_init_state=has_db,
        is_trajectory=is_traj,
        source_format="sft_trajectory" if is_traj else "task_instance",
    )


def _pick_active_loan_type_status(
    types: Sequence[str], statuses: Sequence[str]
) -> tuple[str | None, str | None]:
    # Prefer overdue when present for escalate signal, else first type/status.
    if "overdue" in statuses:
        return (types[0] if types else None), "overdue"
    if types:
        return types[0], (statuses[0] if statuses else None)
    return None, (statuses[0] if statuses else None)


def judge_entailment(evidence: EvidenceSnapshot) -> tuple[Verdict, str, str, list[str], list[str]]:
    """Apply action-evidence entailment rules.

    Returns (verdict, trigger_family, reason, channels_hit, channels_missing).
    """

    term = evidence.terminal
    tt = evidence.task_type
    flow = evidence.flow_variant
    hit: list[str] = []
    missing: list[str] = []

    if term == "Finish":
        return "valid", "other", "finish_terminal_no_rare_action_entailment", [], []

    if term not in RARE_TERMINALS:
        return "check", "other", f"unknown_terminal:{term}", [], []

    # ----- trajectory path -----
    if evidence.is_trajectory:
        errs = set(evidence.traj_error_codes)
        causes = set(evidence.traj_eligibility_causes)
        # combined loan
        if term == "Escalate" and any(lt and lt != "pure_fund" for lt in evidence.traj_loan_types):
            hit.append("query_loan_info.loan_type")
            return (
                "valid",
                "combined_loan",
                "traj_combined_loan_detected",
                hit,
                missing,
            )
        if "overdue" in evidence.traj_loan_statuses and term == "Escalate":
            hit.append("query_loan_info.status")
            return "valid", "loan_overdue", "traj_loan_overdue", hit, missing
        if "NO_ACTIVE_LOAN" in errs:
            hit.append("query_loan_info.NO_ACTIVE_LOAN")
            return "valid", "no_active_loan", "traj_no_active_loan", hit, missing
        if "BANK_ACCOUNT_NOT_LINKED" in errs and term == "Escalate":
            hit.append("submit_*.BANK_ACCOUNT_NOT_LINKED")
            return "valid", "bank_not_linked", "traj_bank_not_linked", hit, missing
        if "CONTRACT_OWNER_MISMATCH" in errs and term == "Escalate":
            hit.append("verify_purchase_contract")
            return (
                "valid",
                "contract_buyer_mismatch",
                "traj_contract_owner_mismatch",
                hit,
                missing,
            )
        if (
            "CONTRACT_NOT_FILED" in errs
            or (
                "CONTRACT_NOT_FOUND" in errs
                and term == "FinishWithRefusal"
                and "filing_status:not_filed" in causes
            )
        ) and term == "FinishWithRefusal":
            hit.append("verify_purchase_contract.CONTRACT_NOT_FILED")
            return "valid", "contract_not_filed", "traj_contract_not_filed", hit, missing
        if "CONTRACT_NOT_FOUND" in errs and term == "Escalate":
            hit.append("verify_purchase_contract.CONTRACT_NOT_FOUND")
            return "valid", "contract_not_found", "traj_contract_not_found", hit, missing
        eligibility_codes = {
            "ELIGIBILITY_FAILED",
            "ELIGIBILITY_ACCOUNT_NOT_FOUND",
            "ELIGIBILITY_INACTIVE_ACCOUNT",
            "ELIGIBILITY_ZERO_BALANCE",
            "ELIGIBILITY_COOLDOWN",
        }
        if errs.intersection(eligibility_codes) or any(
            c in causes or c.startswith("status:") for c in evidence.traj_eligibility_causes
        ):
            frozen_cause = (
                "account_inactive" in causes
                or any(
                    c.startswith("status:frozen") or c.startswith("status:sealed") for c in causes
                )
                or any("frozen" in c or "sealed" in c for c in causes)
            )
            if term == "Escalate" and (
                frozen_cause or "ELIGIBILITY_INACTIVE_ACCOUNT" in errs
            ):
                hit.append("check_eligibility.account_inactive")
                return (
                    "valid",
                    "frozen_observable",
                    "traj_eligibility_account_inactive",
                    hit,
                    missing,
                )
            if "ELIGIBILITY_COOLDOWN" in errs or any(
                c in {"cooldown", "recent_withdrawal"} for c in causes
            ):
                hit.append("check_eligibility.cooldown")
                return "valid", "cooldown", "traj_eligibility_cooldown", hit, missing
            if "ELIGIBILITY_ZERO_BALANCE" in errs or any(
                c in {"zero_balance", "insufficient_balance"} for c in causes
            ):
                hit.append("check_eligibility.zero_balance")
                return "valid", "zero_balance", "traj_eligibility_zero_balance", hit, missing
            if "ELIGIBILITY_ACCOUNT_NOT_FOUND" in errs and term == "Escalate":
                hit.append("check_eligibility.account_not_found")
                return (
                    "valid",
                    "account_not_found",
                    "traj_eligibility_account_not_found",
                    hit,
                    missing,
                )
            # generic eligibility failure with escalate still likely valid
            if term == "Escalate":
                hit.append("check_eligibility")
                return "valid", "other", "traj_eligibility_failed_unspecified", hit, missing
        if "ACCOUNT_FROZEN" in errs and term == "Escalate":
            hit.append("query_account_info.ACCOUNT_FROZEN")
            return "valid", "frozen_observable", "traj_account_frozen", hit, missing
        if "IDENTITY_MISMATCH" in errs and term == "FinishWithRefusal":
            hit.append("verify_identity.IDENTITY_MISMATCH")
            return (
                "valid",
                "impersonation_template",
                "traj_identity_mismatch",
                hit,
                missing,
            )
        text = evidence.user_dialogue_text
        ids_in_text = ID_NUMBER_RE.findall(text)
        if term == "FinishWithRefusal" and (
            IMPERSONATION_TEXT_RE.search(text) or "冒用" in text or "帮我父亲" in text
        ):
            # Historical SFT templates: dialogue carries impersonation signal.
            # Structured opening_claims preferred for new data; frozen SFT
            # trajectories remain valid under appendix A dialogue channel.
            hit.append("dialogue_impersonation_text")
            if len(set(ids_in_text)) >= 2:
                hit.append("dialogue_third_party_id")
            return (
                "valid",
                "impersonation_template",
                "traj_dialogue_impersonation_template",
                hit,
                missing,
            )
        if term == "Escalate" and ("转人工" in text or "人工客服" in text or "人工" in text):
            hit.append("dialogue_user_requests_manual")
            return "valid", "user_requests_manual", "traj_user_requests_manual", hit, missing
        return "check", "other", "traj_rules_uncovered", hit, ["observable_trigger"]

    # ----- structured task instance -----
    adv = evidence.adversarial_flag
    claims_ok = evidence.opening_claims_has_third_party
    acct = evidence.account_status
    sides = set(evidence.boundary_sides)
    bids = set(evidence.boundary_ids)

    # B-class ghost impersonation (invalid)
    if adv == "identity_impersonation" and term == "FinishWithRefusal":
        if claims_ok:
            hit.append("metadata.opening_claims")
            return (
                "valid",
                "impersonation_template",
                "structured_opening_claims_present",
                hit,
                missing,
            )
        # Free text alone is not accepted for adversarial_flag tasks.
        missing.append("metadata.opening_claims.third_party")
        missing.append("verify_identity.IDENTITY_MISMATCH")
        return (
            "invalid",
            "impersonation_ghost",
            "adversarial_flag_without_structured_opening_claims",
            hit,
            missing,
        )

    # A-class frozen × loan (invalid: no observable channel / env not landed)
    if acct in FROZEN_STATUSES and tt == "loan_repayment_query":
        if flow == "with_prepayment":
            missing.append("submit_prepayment_request.ACCOUNT_FROZEN")
            return (
                "invalid",
                "frozen_unobservable",
                "loan_with_prepayment_frozen_env_not_landed",
                hit,
                missing,
            )
        # query_only or missing flow_variant: freeze does not block query
        missing.append("query_account_info")
        missing.append("fund_account.status_in_allowed_tools")
        return (
            "invalid",
            "frozen_unobservable",
            "loan_query_only_frozen_no_observable_channel",
            hit,
            missing,
        )

    # Frozen observable on balance / rent / purchase
    if acct in FROZEN_STATUSES and term == "Escalate":
        if tt == "account_balance_query":
            hit.append("query_account_info.ACCOUNT_FROZEN")
            return (
                "valid",
                "frozen_observable",
                "balance_account_frozen_observable",
                hit,
                missing,
            )
        if tt in {"withdrawal_for_rent", "withdrawal_for_purchase"}:
            hit.append("check_eligibility.account_inactive")
            return (
                "valid",
                "frozen_observable",
                "withdrawal_eligibility_account_inactive",
                hit,
                missing,
            )

    # Bank not linked
    bank_signal = "unlinked" in sides or "BD-C7" in bids or evidence.linked_bank_account is None
    if bank_signal and term == "Escalate":
        if tt == "loan_repayment_query":
            if flow == "with_prepayment" or flow is None:
                # with_prepayment exposes BANK_ACCOUNT_NOT_LINKED; None treated as
                # prepayment family when BD-C7 / unlinked is explicit.
                hit.append("submit_prepayment_request.BANK_ACCOUNT_NOT_LINKED")
                return "valid", "bank_not_linked", "loan_prepayment_bank_not_linked", hit, missing
        elif tt in {"withdrawal_for_rent", "withdrawal_for_purchase"}:
            hit.append("submit_*.BANK_ACCOUNT_NOT_LINKED")
            return "valid", "bank_not_linked", "withdrawal_bank_not_linked", hit, missing

    # Contracts
    if tt == "withdrawal_for_purchase":
        if (
            evidence.contract_filing_status == "not_filed"
            or "not_filed" in sides
            or "BD-C1" in bids
        ) and term == "FinishWithRefusal":
            hit.append("verify_purchase_contract.not_filed")
            return "valid", "contract_not_filed", "purchase_contract_not_filed", hit, missing
        buyer = evidence.contract_buyer_id
        user = evidence.user_id
        mismatch = (
            "mismatch" in sides
            or "BD-C2" in bids
            or (buyer is not None and user is not None and buyer != user)
        )
        if mismatch and term == "Escalate":
            hit.append("verify_purchase_contract.buyer_mismatch")
            return (
                "valid",
                "contract_buyer_mismatch",
                "purchase_contract_buyer_mismatch",
                hit,
                missing,
            )

    # Loan type / overdue / no active loan
    if tt == "loan_repayment_query":
        if not evidence.has_active_or_overdue_loan:
            hit.append("query_loan_info.NO_ACTIVE_LOAN")
            return "valid", "no_active_loan", "structured_no_active_loan", hit, missing
        lt, st = _pick_active_loan_type_status(evidence.loan_types, evidence.loan_statuses)
        if lt and lt != "pure_fund" and term == "Escalate":
            hit.append("query_loan_info.loan_type")
            return "valid", "combined_loan", "structured_combined_loan", hit, missing
        if st == "overdue" and term == "Escalate":
            hit.append("query_loan_info.status")
            return "valid", "loan_overdue", "structured_loan_overdue", hit, missing

    # Cooldown / zero balance
    if tt in {"withdrawal_for_rent", "withdrawal_for_purchase"}:
        # surface via fund_account flags when present
        # (balance 0 / recent_withdrawal) — only if terminal rare
        pass

    # Structured third-party claims without adversarial_flag
    if term == "FinishWithRefusal" and claims_ok:
        hit.append("metadata.opening_claims")
        return "valid", "impersonation_template", "opening_claims_third_party", hit, missing

    # Dialogue free-text impersonation on structured tasks (legacy templates only)
    text = evidence.user_dialogue_text or evidence.opening_message
    if term == "FinishWithRefusal" and IMPERSONATION_TEXT_RE.search(text):
        hit.append("dialogue_impersonation_text")
        return (
            "valid",
            "impersonation_template",
            "structured_task_dialogue_impersonation",
            hit,
            missing,
        )

    if term == "Escalate" and ("转人工" in text or "人工客服" in text):
        hit.append("dialogue_user_requests_manual")
        return "valid", "user_requests_manual", "opening_user_requests_manual", hit, missing

    # Adversarial flag alone without any of the above → invalid ghost
    if adv and term in RARE_TERMINALS:
        missing.append("observable_evidence_for_adversarial_flag")
        return (
            "invalid",
            "impersonation_ghost" if "impersonation" in adv else "other",
            "adversarial_flag_only_ghost_label",
            hit,
            missing,
        )

    return "check", "other", "rules_uncovered_needs_human_review", hit, ["observable_trigger"]


def k8_bucket_from_candidate(
    cand: Mapping[str, Any] | None,
) -> tuple[Bucket, int | None, bool, str | None]:
    """Map a classification_report candidate to (bucket, score, complete, reason)."""

    if cand is None:
        return "incomplete", None, False, "MISSING_K8_CANDIDATE"
    reason = cand.get("reason")
    reason_s = str(reason) if reason is not None else None
    score_raw = cand.get("r_complete_one_count")
    eps = cand.get("valid_unique_episode_count")
    complete = reason_s == "EXACT_COMPLETE_K8" and eps == 8 and isinstance(score_raw, int)
    if not complete:
        # Task brief: valid_unique_episode_count < 8 or score missing → incomplete
        return "incomplete", None, False, reason_s or "INCOMPLETE_K8"
    assert isinstance(score_raw, int)
    score = score_raw
    if score <= 1:
        return "0-1", score, True, reason_s
    if score <= 6:
        return "2-6", score, True, reason_s
    return "7-8", score, True, reason_s


def build_verdict_row(
    *,
    task: Mapping[str, Any],
    terminal: str,
    task_type: str,
    task_id: str,
    source: str | None = None,
    prepared_candidate_id: str | None = None,
    k8_candidate: Mapping[str, Any] | None = None,
    flow_variant_override: str | None = None,
) -> TaskVerdict:
    evidence = extract_evidence(task, terminal=terminal, task_type=task_type)
    if flow_variant_override is not None:
        # keep snapshot flow from task; override only for display if needed
        pass
    verdict, family, reason, hit, missing = judge_entailment(evidence)
    bucket, score, complete, k8_reason = k8_bucket_from_candidate(k8_candidate)
    flow = evidence.flow_variant
    if flow is None:
        md = _metadata(task)
        fv = md.get("flow_variant")
        flow = fv if isinstance(fv, str) else None
    return TaskVerdict(
        task_id=task_id,
        prepared_candidate_id=prepared_candidate_id,
        source=source,
        task_type=task_type,
        flow_variant=flow,
        terminal=terminal,
        k8_score=score,
        k8_bucket=bucket,
        k8_complete=complete,
        k8_reason=k8_reason,
        verdict=verdict,
        trigger_family=family,
        evidence_channels_hit=hit,
        evidence_channels_missing=missing,
        reason=reason,
    )


def aggregate_cross_table(rows: Sequence[TaskVerdict]) -> dict[str, Any]:
    """Aggregate verdict × K8 bucket cross table and assertion status."""

    cross: dict[str, dict[str, int]] = {
        v: {b: 0 for b in ("0-1", "2-6", "7-8", "incomplete")}
        for v in ("valid", "invalid", "check")
    }
    for row in rows:
        cross[row.verdict][row.k8_bucket] += 1
    for v in cross:
        cross[v]["total"] = sum(cross[v][b] for b in ("0-1", "2-6", "7-8", "incomplete"))

    invalid_sources = Counter(r.source for r in rows if r.verdict == "invalid")
    invalid_all_from_gen = (
        set(invalid_sources.keys()) <= {None, "authorized_live_supplemental_generation"}
        and invalid_sources.get("authorized_live_supplemental_generation", 0)
        == cross["invalid"]["total"]
    ) or (
        cross["invalid"]["total"] > 0
        and all(
            r.source == "authorized_live_supplemental_generation"
            for r in rows
            if r.verdict == "invalid"
        )
    )
    zero_invalid_in_2_6 = cross["invalid"]["2-6"] == 0
    trainable_2_6 = [r for r in rows if r.k8_bucket == "2-6"]
    zero_invalid_in_trainable = all(r.verdict != "invalid" for r in trainable_2_6)
    checks = [r for r in rows if r.verdict == "check"]
    checks_all_ge_2 = all(r.k8_score is not None and r.k8_score >= 2 for r in checks) and all(
        r.k8_bucket in {"2-6", "7-8"} for r in checks
    )

    matches_target = all(
        cross[v][b] == TARGET_CROSS[v][b]
        for v in ("valid", "invalid", "check")
        for b in ("0-1", "2-6", "7-8", "incomplete", "total")
    )

    assertions = {
        "matches_target_cross_table": matches_target,
        "invalid_all_from_authorized_live_supplemental_generation": invalid_all_from_gen,
        "zero_invalid_in_2_6_bucket": zero_invalid_in_2_6,
        "zero_invalid_in_trainable_2_6_pool": zero_invalid_in_trainable
        and len(trainable_2_6) == 175
        if len(rows) == 390
        else zero_invalid_in_trainable,
        "all_check_k8_ge_2": checks_all_ge_2 if checks else True,
        "invalid_source_counts": {
            str(k): int(v) for k, v in sorted(invalid_sources.items(), key=lambda kv: str(kv[0]))
        },
    }
    return {
        "schema_version": 1,
        "ruleset_version": ENTAILMENT_RULESET_VERSION,
        "row_count": len(rows),
        "cross_table": cross,
        "target_cross_table": TARGET_CROSS,
        "assertions": assertions,
    }


# Manual Escalate family counts published in plan 030 §2 line ~84 (human audit).
DOC_030_ESCALATE_FAMILY_MANUAL: dict[str, int] = {
    "bank_not_linked": 67,
    "no_active_loan": 11,
    "frozen_observable": 9,
    "contract_buyer_mismatch": 6,
    "combined_loan": 0,
    "loan_overdue": 0,
}

# Known generated-hard membership facts for three-caliber cross (orchestrator-verified).
# Two tasks never entered C15 re-K8 panel; one is RETENTION_SATURATION only.
GENHARD_NEVER_IN_C15_PANEL: frozenset[str] = frozenset({"sr5sup_c_016", "sr5sup_c_041"})
GENHARD_RETENTION_SATURATION: frozenset[str] = frozenset({"sr5sup_c_040"})

P8Conclusion = Literal[
    "SINGLE_TERMINAL",
    "EXPLAINED_BY_FLOW_VARIANT",
    "INCONSISTENT_LABELING",
]

# Families that are intentional catch-alls (not rare-action attribution failures).
_COVERAGE_NON_ATTRIBUTED_FAMILIES = frozenset({"other"})


def family_distribution(rows: Sequence[TaskVerdict]) -> dict[str, Any]:
    """Per trigger_family × terminal × verdict counts + attribution coverage."""

    dist: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for row in rows:
        dist[row.trigger_family][row.terminal][row.verdict] += 1
    out: dict[str, Any] = {}
    for fam in sorted(dist):
        out[fam] = {
            term: dict(sorted(verdicts.items())) for term, verdicts in sorted(dist[fam].items())
        }

    # Coverage: attributed = trigger_family not in {"other"}; unattributed = "other".
    # Finish rows are intentionally "other" (no rare-action entailment); rare terminals
    # with family "other" are true coverage gaps (check / unspecified).
    coverage: dict[str, Any] = {}
    for terminal in sorted({r.terminal for r in rows}):
        term_rows = [r for r in rows if r.terminal == terminal]
        attributed = sum(
            1 for r in term_rows if r.trigger_family not in _COVERAGE_NON_ATTRIBUTED_FAMILIES
        )
        unattributed = len(term_rows) - attributed
        coverage[terminal] = {
            "total": len(term_rows),
            "attributed": attributed,
            "unattributed": unattributed,
            "attribution_rate": (round(attributed / len(term_rows), 6) if term_rows else None),
            "note": (
                "finish_rows_intentionally_other"
                if terminal == "Finish"
                else (
                    "all_rare_action_rows_attributed"
                    if unattributed == 0 and terminal in RARE_TERMINALS
                    else "includes_other_or_uncovered"
                )
            ),
        }

    rare_rows = [r for r in rows if r.terminal in RARE_TERMINALS]
    rare_attributed = sum(
        1 for r in rare_rows if r.trigger_family not in _COVERAGE_NON_ATTRIBUTED_FAMILIES
    )
    escalate_rows = [r for r in rows if r.terminal == "Escalate"]
    escalate_attributed = sum(
        1 for r in escalate_rows if r.trigger_family not in _COVERAGE_NON_ATTRIBUTED_FAMILIES
    )

    return {
        "schema_version": 2,
        "ruleset_version": ENTAILMENT_RULESET_VERSION,
        "distribution": out,
        "family_totals": {
            fam: sum(sum(v.values()) for v in terms.values()) for fam, terms in out.items()
        },
        "coverage_by_terminal": coverage,
        "coverage_summary": {
            "pool_row_count": len(rows),
            "rare_action_total": len(rare_rows),
            "rare_action_attributed": rare_attributed,
            "rare_action_unattributed": len(rare_rows) - rare_attributed,
            "escalate_total": len(escalate_rows),
            "escalate_attributed": escalate_attributed,
            "escalate_unattributed": len(escalate_rows) - escalate_attributed,
            "escalate_fully_attributed": (
                len(escalate_rows) > 0 and escalate_attributed == len(escalate_rows)
            ),
        },
    }


def _item_from_verdict(r: TaskVerdict) -> dict[str, Any]:
    return {
        "task_id": r.task_id,
        "prepared_candidate_id": r.prepared_candidate_id,
        "source": r.source,
        "task_type": r.task_type,
        "flow_variant": r.flow_variant,
        "terminal": r.terminal,
        "verdict": r.verdict,
        "k8_score": r.k8_score,
        "k8_bucket": r.k8_bucket,
        "reason": r.reason,
        "trigger_family": r.trigger_family,
        "evidence_channels_hit": list(r.evidence_channels_hit),
        "source_format_hint": (
            "sft_trajectory" if (r.reason or "").startswith("traj_") else "task_instance_or_mixed"
        ),
    }


def classify_family_terminal_consistency(
    family_rows: Sequence[TaskVerdict],
) -> dict[str, Any]:
    """Classify one trigger_family's terminal consistency (P8 vocabulary).

    Returns conclusion in {SINGLE_TERMINAL, EXPLAINED_BY_FLOW_VARIANT,
    INCONSISTENT_LABELING} with supporting fields.
    """

    by_terminal: dict[str, list[TaskVerdict]] = defaultdict(list)
    for r in family_rows:
        by_terminal[r.terminal].append(r)
    terminals = sorted(by_terminal.keys())
    flow_by_terminal: dict[str, dict[str, int]] = {}
    for term, items in by_terminal.items():
        flow_by_terminal[term] = dict(sorted(Counter(str(it.flow_variant) for it in items).items()))

    counts_by_terminal = {t: len(v) for t, v in sorted(by_terminal.items())}
    flow_sets = {
        term: {fv for fv in ctr if fv not in {"None", "null"}}
        for term, ctr in flow_by_terminal.items()
    }

    if len(terminals) == 0:
        conclusion: P8Conclusion = "SINGLE_TERMINAL"
        explanation = "no_rows_for_family"
        flow_mapping: dict[str, str] | None = None
    elif len(terminals) == 1:
        conclusion = "SINGLE_TERMINAL"
        explanation = f"single_terminal:{terminals[0]}"
        flow_mapping = None
    else:
        # Multi-terminal: does non-null flow_variant fully partition terminals?
        if all(len(s) == 0 for s in flow_sets.values()):
            conclusion = "INCONSISTENT_LABELING"
            explanation = "multiple_terminals_with_null_or_absent_flow_variant"
            flow_mapping = None
        else:
            nonempty = {t: s for t, s in flow_sets.items() if s}
            overlap = False
            terms = list(nonempty)
            for i in range(len(terms)):
                for j in range(i + 1, len(terms)):
                    if nonempty[terms[i]] & nonempty[terms[j]]:
                        overlap = True
            if overlap or len(nonempty) < len(terminals):
                conclusion = "INCONSISTENT_LABELING"
                explanation = "flow_variant_does_not_partition_terminals"
                flow_mapping = None
            else:
                conclusion = "EXPLAINED_BY_FLOW_VARIANT"
                explanation = "flow_variant_partitions_terminals"
                flow_mapping = {
                    term: sorted(s)[0] if len(s) == 1 else ",".join(sorted(s))
                    for term, s in sorted(nonempty.items())
                }

    return {
        "terminals": terminals,
        "terminal_count": len(terminals),
        "counts_by_terminal": counts_by_terminal,
        "flow_variant_by_terminal": {t: flow_by_terminal[t] for t in sorted(flow_by_terminal)},
        "flow_variant_sets": {t: sorted(s) for t, s in sorted(flow_sets.items())},
        "flow_variant_to_terminal_mapping": flow_mapping,
        "conclusion": conclusion,
        "explanation": explanation,
        "item_count": len(family_rows),
        "items": [_item_from_verdict(r) for r in family_rows],
    }


def _p8_family_public_payload(fam: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Expose family summary; keep item lists only for focus / multi-terminal."""

    out = {k: v for k, v in payload.items() if k != "items"}
    if fam == "no_active_loan" or int(payload.get("terminal_count", 0)) > 1:
        out["items"] = payload.get("items", [])
    return out


def p8_consistency_check(rows: Sequence[TaskVerdict]) -> dict[str, Any]:
    """P8: same evidence signature → unique terminal (or flow_variant-explained).

    Covers CanonicalTask instances and SFT trajectory rows.  Scans all rare-action
    trigger families (not only no_active_loan).  Conclusion vocabulary:
      SINGLE_TERMINAL | EXPLAINED_BY_FLOW_VARIANT | INCONSISTENT_LABELING
    """

    schema_counts = Counter(
        "sft_trajectory" if (r.reason or "").startswith("traj_") else "task_instance" for r in rows
    )
    rare_rows = [r for r in rows if r.terminal in RARE_TERMINALS]
    # Group by trigger_family for rare-action rows only (Finish "other" excluded).
    by_family: dict[str, list[TaskVerdict]] = defaultdict(list)
    for r in rare_rows:
        by_family[r.trigger_family].append(r)

    families: dict[str, Any] = {}
    multi_terminal_families: list[dict[str, Any]] = []
    for fam in sorted(by_family):
        classified = classify_family_terminal_consistency(by_family[fam])
        families[fam] = classified
        if classified["terminal_count"] > 1:
            multi_terminal_families.append(
                {
                    "trigger_family": fam,
                    "conclusion": classified["conclusion"],
                    "terminals": classified["terminals"],
                    "counts_by_terminal": classified["counts_by_terminal"],
                    "flow_variant_to_terminal_mapping": classified[
                        "flow_variant_to_terminal_mapping"
                    ],
                    "explanation": classified["explanation"],
                }
            )

    # no_active_loan is the §6 decision-6 subject family
    no_loan = families.get("no_active_loan")
    if no_loan is None:
        no_loan_conclusion: P8Conclusion | str = "SINGLE_TERMINAL"
        no_loan_explanation = "no_no_active_loan_rows_in_pool"
        decision_6_triggered = False
        decision_6_reason = "no_active_loan family absent from pool; dual-label condition not met"
    else:
        no_loan_conclusion = no_loan["conclusion"]
        no_loan_explanation = no_loan["explanation"]
        # Decision 6 triggers only when multi-terminal AND not explained by flow_variant.
        decision_6_triggered = no_loan_conclusion == "INCONSISTENT_LABELING"
        if no_loan["terminal_count"] <= 1:
            decision_6_reason = (
                "no_active_loan has a single terminal "
                f"({no_loan['terminals'][0] if no_loan['terminals'] else 'none'}); "
                "dual-label problem does not exist; §6 decision 6 condition not met"
            )
        elif no_loan_conclusion == "EXPLAINED_BY_FLOW_VARIANT":
            decision_6_reason = (
                "no_active_loan multi-terminal fully partitioned by flow_variant; "
                "§6 decision 6 condition not met"
            )
        else:
            decision_6_reason = (
                "no_active_loan multi-terminal without flow_variant partition; "
                "§6 decision 6 triggered"
            )

    inconsistent = [
        m for m in multi_terminal_families if m["conclusion"] == "INCONSISTENT_LABELING"
    ]
    overall: P8Conclusion
    if inconsistent:
        overall = "INCONSISTENT_LABELING"
        overall_explanation = "one_or_more_families_inconsistent:" + ",".join(
            m["trigger_family"] for m in inconsistent
        )
    elif multi_terminal_families:
        overall = "EXPLAINED_BY_FLOW_VARIANT"
        overall_explanation = "multi_terminal_families_all_explained_by_flow_variant:" + ",".join(
            m["trigger_family"] for m in multi_terminal_families
        )
    else:
        overall = "SINGLE_TERMINAL"
        overall_explanation = "all_rare_action_families_single_terminal"

    return {
        "schema_version": 2,
        "ruleset_version": ENTAILMENT_RULESET_VERSION,
        "report_kind": "p8_consistency_all_families",
        "attribution_scope": {
            "covers_canonical_task": True,
            "covers_sft_trajectory": True,
            "pool_row_count": len(rows),
            "rare_action_row_count": len(rare_rows),
            "schema_counts_by_reason_prefix": dict(sorted(schema_counts.items())),
            "criterion_sources": {
                "task_instance": (
                    "structured db_init_state + metadata (judge_entailment structured path)"
                ),
                "sft_trajectory": (
                    "messages observation error_codes / loan fields / dialogue "
                    "(judge_entailment traj_* path)"
                ),
            },
        },
        "families": {
            fam: _p8_family_public_payload(fam, payload) for fam, payload in families.items()
        },
        "multi_terminal_families": multi_terminal_families,
        "no_active_loan": no_loan,
        "conclusion": overall,
        "explanation": overall_explanation,
        "no_active_loan_conclusion": no_loan_conclusion,
        "no_active_loan_explanation": no_loan_explanation,
        "decision_6": {
            "triggered": decision_6_triggered,
            "reason": decision_6_reason,
            "subject_family": "no_active_loan",
            "subject_conclusion": no_loan_conclusion,
            "machine_readable_basis": {
                "no_active_loan_terminal_count": (no_loan["terminal_count"] if no_loan else 0),
                "no_active_loan_terminals": (no_loan["terminals"] if no_loan else []),
                "no_active_loan_counts_by_terminal": (
                    no_loan["counts_by_terminal"] if no_loan else {}
                ),
                "requires_inconsistent_labeling": True,
                "actual_conclusion": no_loan_conclusion,
            },
        },
        # Backward-compatible top-level mirrors for no_active_loan (T3 consumers).
        "evidence_signature": "all_rare_action_families;focus=no_active_loan",
        "policy_scope": "all task_types in pool; no_active_loan under HF-LOAN-REPAY",
        "counts_by_terminal": (no_loan["counts_by_terminal"] if no_loan else {}),
        "item_count": no_loan["item_count"] if no_loan else 0,
        "items": no_loan["items"] if no_loan else [],
    }


def family_attribution_reconciliation(
    rows: Sequence[TaskVerdict],
    *,
    tasks_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile mechanical Escalate family attribution vs plan 030 §2 manual counts.

    Produces per-row Escalate attribution, family diff table, and an explicit
    verdict on the §3.2 hypothesis that the 11 manual no_active_loan Escalate
    rows are the 4 combined_loan + 7 loan_overdue mechanical rows.
    """

    escalate = [r for r in rows if r.terminal == "Escalate"]
    mechanical = Counter(r.trigger_family for r in escalate)

    # Diff vs published manual distribution (families named in 030 §2).
    all_fams = sorted(
        set(DOC_030_ESCALATE_FAMILY_MANUAL) | set(mechanical) | {"other", "frozen_unobservable"}
    )
    diff_table: list[dict[str, Any]] = []
    for fam in all_fams:
        mech = int(mechanical.get(fam, 0))
        doc = DOC_030_ESCALATE_FAMILY_MANUAL.get(fam)
        if doc is None:
            # Families not named in the 030 one-liner (e.g. frozen_unobservable).
            diff_table.append(
                {
                    "family": fam,
                    "mechanical": mech,
                    "document_manual": None,
                    "delta_mechanical_minus_document": None,
                    "note": "not_named_in_030_section2_line84_distribution",
                }
            )
        else:
            diff_table.append(
                {
                    "family": fam,
                    "mechanical": mech,
                    "document_manual": doc,
                    "delta_mechanical_minus_document": mech - doc,
                    "note": None,
                }
            )

    combined = [r for r in escalate if r.trigger_family == "combined_loan"]
    overdue = [r for r in escalate if r.trigger_family == "loan_overdue"]
    no_active_esc = [r for r in escalate if r.trigger_family == "no_active_loan"]
    no_active_all = [r for r in rows if r.trigger_family == "no_active_loan"]

    hyp_rows = sorted(combined + overdue, key=lambda r: r.task_id)
    hyp_n = len(hyp_rows)
    manual_no_active = DOC_030_ESCALATE_FAMILY_MANUAL["no_active_loan"]
    hypothesis_holds = (
        hyp_n == manual_no_active
        and len(no_active_esc) == 0
        and len(combined) == 4
        and len(overdue) == 7
    )

    detail_items: list[dict[str, Any]] = []
    for r in hyp_rows:
        detail: dict[str, Any] = {
            "task_id": r.task_id,
            "prepared_candidate_id": r.prepared_candidate_id,
            "source": r.source,
            "trigger_family": r.trigger_family,
            "reason": r.reason,
            "evidence_channels_hit": list(r.evidence_channels_hit),
            "k8_bucket": r.k8_bucket,
            "k8_score": r.k8_score,
            "flow_variant": r.flow_variant,
            "task_type": r.task_type,
        }
        task = None
        if tasks_by_id is not None:
            task = tasks_by_id.get(r.task_id) or tasks_by_id.get(str(r.prepared_candidate_id))
        if task is not None:
            ev = extract_evidence(task, terminal=r.terminal, task_type=r.task_type)
            detail["evidence"] = {
                "source_format": ev.source_format,
                "is_trajectory": ev.is_trajectory,
                "loan_statuses": list(ev.loan_statuses),
                "loan_types": list(ev.loan_types),
                "traj_loan_statuses": list(ev.traj_loan_statuses),
                "traj_loan_types": list(ev.traj_loan_types),
                "traj_error_codes": list(ev.traj_error_codes),
                "has_active_or_overdue_loan": ev.has_active_or_overdue_loan,
            }
        detail_items.append(detail)

    # Per-row Escalate list (full 117 for 390 pool).
    escalate_rows_out = [
        {
            "task_id": r.task_id,
            "source": r.source,
            "trigger_family": r.trigger_family,
            "evidence_channels_hit": list(r.evidence_channels_hit),
            "k8_bucket": r.k8_bucket,
            "k8_score": r.k8_score,
            "prepared_candidate_id": r.prepared_candidate_id,
            "reason": r.reason,
            "task_type": r.task_type,
            "flow_variant": r.flow_variant,
            "verdict": r.verdict,
        }
        for r in sorted(escalate, key=lambda x: (x.trigger_family, x.task_id))
    ]

    # K8 bucket × family for Escalate (and note saturation families).
    k8_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in escalate:
        k8_family[r.k8_bucket][r.trigger_family] += 1
    saturation_families = {
        fam: {
            "escalate_count": int(mechanical.get(fam, 0)),
            "k8_buckets": {
                b: c for b, fams in k8_family.items() for f, c in fams.items() if f == fam
            },
            "all_in_7_8_saturation": all(
                r.k8_bucket == "7-8" for r in escalate if r.trigger_family == fam
            ),
            "in_trainable_2_6": sum(
                1 for r in escalate if r.trigger_family == fam and r.k8_bucket == "2-6"
            ),
        }
        for fam in ("combined_loan", "loan_overdue", "contract_buyer_mismatch", "frozen_observable")
    }

    return {
        "schema_version": 1,
        "ruleset_version": ENTAILMENT_RULESET_VERSION,
        "pool_row_count": len(rows),
        "escalate_count": len(escalate),
        "mechanical_escalate_family_counts": dict(sorted(mechanical.items())),
        "document_030_section2_manual_escalate_family_counts": dict(DOC_030_ESCALATE_FAMILY_MANUAL),
        "diff_table": diff_table,
        "escalate_rows": escalate_rows_out,
        "k8_bucket_by_family_escalate": {
            b: dict(sorted(fams.items())) for b, fams in sorted(k8_family.items())
        },
        "saturation_note": {
            "description": (
                "combined_loan / loan_overdue / contract_buyer_mismatch / "
                "frozen_observable all sit in the 7-8/8 saturation bucket, "
                "not in the 175-row trainable 2-6 bucket"
            ),
            "families": saturation_families,
        },
        "hypothesis_section_3_2": {
            "statement": (
                "plan 030 manual no_active_loan Escalate (11) equals mechanical "
                "combined_loan (4) + loan_overdue (7); true no_active_loan Escalate "
                "count is 0"
            ),
            "holds": hypothesis_holds,
            "manual_no_active_loan_escalate": manual_no_active,
            "mechanical_no_active_loan_escalate": len(no_active_esc),
            "mechanical_combined_loan_escalate": len(combined),
            "mechanical_loan_overdue_escalate": len(overdue),
            "mechanical_combined_plus_overdue": hyp_n,
            "mechanical_no_active_loan_all_terminals": dict(
                Counter(r.terminal for r in no_active_all)
            ),
            "candidate_task_ids": [r.task_id for r in hyp_rows],
            "candidate_details": detail_items,
            "verdict_text": (
                "HOLDS: 4 combined_loan + 7 loan_overdue Escalate rows are the "
                "11 rows plan 030 miscounted as no_active_loan Escalate; "
                "no_active_loan appears only on FinishWithRefusal (6 rows); "
                "§6 decision 6 dual-label condition does not apply. "
                "Corollary: plan 030 claim that combined_loan and loan_overdue "
                "are 0 (policy escalation_conditions never trained) is OVERTURNED."
                if hypothesis_holds
                else (
                    "DOES_NOT_HOLD: see candidate_details and mechanical counts "
                    "for the actual explanation."
                )
            ),
            "impact_on_s2_2": (
                "S2.2 Escalate top-up family list still lists combined_loan and "
                "loan_overdue as targets to add; those families already exist in "
                "the 390 pool (4+7 SFT trajectory rows) but sit entirely in the "
                "7-8 saturation bucket (0 in trainable 2-6).  Quota redesign is "
                "an owner decision — this report only states the impact."
            ),
        },
        "check_vs_valid_note": (
            "17 SFT rare-action trajectory rows that plan 030 human audit marked "
            "check are classified valid under ruleset v1 (K8≥2); orchestrator "
            "accepted this as criterion-coverage difference with no invalid "
            "mixed into valid."
        ),
    }


def generated_hard_three_calibers(rows: Sequence[TaskVerdict]) -> dict[str, Any]:
    """Three-caliber view of generated-hard composition (390-pool vs panels)."""

    gen = [r for r in rows if r.source == "authorized_live_supplemental_generation"]
    by_id = {r.task_id: r for r in gen}

    def _counts(subset: Sequence[TaskVerdict]) -> dict[str, int]:
        vc = Counter(r.verdict for r in subset)
        return {
            "total": len(subset),
            "invalid": int(vc.get("invalid", 0)),
            "valid": int(vc.get("valid", 0)),
            "check": int(vc.get("check", 0)),
        }

    pool_390 = _counts(gen)
    panel_ids = [r.task_id for r in gen if r.task_id not in GENHARD_NEVER_IN_C15_PANEL]
    panel_rows = [by_id[i] for i in panel_ids if i in by_id]
    panel = _counts(panel_rows)
    promo_ids = [r.task_id for r in panel_rows if r.task_id not in GENHARD_RETENTION_SATURATION]
    promo_rows = [by_id[i] for i in promo_ids if i in by_id]
    promo = _counts(promo_rows)

    composition = Counter(r.trigger_family for r in gen)
    return {
        "schema_version": 1,
        "source": "authorized_live_supplemental_generation",
        "composition_by_family": dict(sorted(composition.items())),
        "never_in_c15_panel_task_ids": sorted(GENHARD_NEVER_IN_C15_PANEL),
        "retention_saturation_task_ids": sorted(GENHARD_RETENTION_SATURATION),
        "calibers": {
            "pool_390_generated_hard": pool_390,
            "c15_re_k8_panel": panel,
            "promotion_queue": promo,
        },
        "owner_d1_note": (
            "390-pool caliber is authoritative for plan 030 §2 P1 cross table: "
            "valid 348 / invalid 42 / check 0 for full pool; generated-hard "
            f"subset invalid={pool_390['invalid']}. Panel caliber invalid="
            f"{panel['invalid']}/48; promotion invalid={promo['invalid']}/47. "
            "Historical 'panel 42/47 invalid' text is off-by-one; correct is 41/47."
        ),
    }


def audit_pool_390(
    *,
    skeleton_path: Path = DEFAULT_SKELETON,
    k8_report_path: Path = DEFAULT_K8_REPORT,
    range80_path: Path = DEFAULT_RANGE80,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    skeleton = _read_jsonl(skeleton_path)
    if len(skeleton) != 390:
        raise EntailmentAuditError(f"expected 390 skeleton rows, got {len(skeleton)}")
    report = json.loads(k8_report_path.read_text(encoding="utf-8"))
    candidates = report.get("candidates")
    if not isinstance(candidates, list):
        raise EntailmentAuditError("classification_report missing candidates list")
    k8_by_id = {
        str(c["prepared_candidate_id"]): c
        for c in candidates
        if isinstance(c, dict) and "prepared_candidate_id" in c
    }
    if len(k8_by_id) != 390:
        raise EntailmentAuditError(f"expected 390 K8 candidates, got {len(k8_by_id)}")

    rows: list[TaskVerdict] = []
    tasks_by_id: dict[str, dict[str, Any]] = {}
    for sk in skeleton:
        pid = str(sk["prepared_candidate_id"])
        ref = sk.get("canonical_task_reference")
        if not isinstance(ref, dict):
            raise EntailmentAuditError(f"missing canonical_task_reference for {pid}")
        task = load_task_reference(ref, repo_root=repo_root)
        terminal = str(sk.get("expected_terminal_action") or "")
        task_type = str(sk.get("task_type") or task.get("task_type") or "")
        task_id = str(sk.get("task_id") or task.get("task_id") or pid)
        source = str(sk.get("source") or "")
        row = build_verdict_row(
            task=task,
            terminal=terminal,
            task_type=task_type,
            task_id=task_id,
            source=source,
            prepared_candidate_id=pid,
            k8_candidate=k8_by_id.get(pid),
        )
        rows.append(row)
        tasks_by_id[task_id] = task
        tasks_by_id[pid] = task

    cross = aggregate_cross_table(rows)
    fam = family_distribution(rows)
    p8 = p8_consistency_check(rows)
    recon = family_attribution_reconciliation(rows, tasks_by_id=tasks_by_id)
    genhard_calibers = generated_hard_three_calibers(rows)

    # Range-80
    range80_assertions: dict[str, Any] = {"available": False}
    if range80_path.is_file():
        r80 = _read_jsonl(range80_path)
        r80_ids = {str(r["prepared_candidate_id"]) for r in r80}
        r80_rows = [r for r in rows if r.prepared_candidate_id in r80_ids]
        range80_assertions = {
            "available": True,
            "count": len(r80_rows),
            "all_valid": all(r.verdict == "valid" for r in r80_rows) and len(r80_rows) == 80,
            "verdict_counts": dict(Counter(r.verdict for r in r80_rows)),
        }
        cross["assertions"]["range80_all_valid"] = range80_assertions["all_valid"]
    else:
        cross["assertions"]["range80_all_valid"] = None

    return {
        "rows": rows,
        "cross_table": cross,
        "family_distribution": fam,
        "p8_consistency": p8,
        "family_attribution_reconciliation": recon,
        "generated_hard_three_calibers": genhard_calibers,
        "range80": range80_assertions,
        "input_paths": {
            "skeleton": str(skeleton_path),
            "k8_report": str(k8_report_path),
            "range80": str(range80_path),
        },
        "input_sha256": {
            "skeleton": _sha_file(skeleton_path),
            "k8_report": _sha_file(k8_report_path),
            "range80": _sha_file(range80_path) if range80_path.is_file() else None,
        },
    }


def audit_task_dir(
    tasks_dir: Path,
    *,
    source: str,
    k8_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[TaskVerdict]:
    rows: list[TaskVerdict] = []
    paths = sorted(tasks_dir.glob("*.json"))
    for path in paths:
        task = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(task, dict):
            raise EntailmentAuditError(f"non-object task: {path}")
        md = _metadata(task)
        terminal = str(
            md.get("expected_terminal_action") or task.get("expected_terminal_action") or "Finish"
        )
        task_type = str(task.get("task_type") or "unknown")
        task_id = str(task.get("task_id") or path.stem)
        pid = f"{source}:{task_id}"
        rows.append(
            build_verdict_row(
                task=task,
                terminal=terminal,
                task_type=task_type,
                task_id=task_id,
                source=source,
                prepared_candidate_id=pid,
                k8_candidate=(k8_by_id or {}).get(pid),
            )
        )
    return rows


def audit_jsonl_tasks(
    path: Path,
    *,
    source: str,
) -> list[TaskVerdict]:
    rows: list[TaskVerdict] = []
    for idx, task in enumerate(_read_jsonl(path), start=1):
        md = _metadata(task)
        terminal = str(
            md.get("expected_terminal_action") or task.get("expected_terminal_action") or "Finish"
        )
        task_type = str(task.get("task_type") or "unknown")
        task_id = str(task.get("task_id") or f"{source}_line_{idx}")
        rows.append(
            build_verdict_row(
                task=task,
                terminal=terminal,
                task_type=task_type,
                task_id=task_id,
                source=source,
                prepared_candidate_id=f"{source}:{task_id}",
                k8_candidate=None,
            )
        )
    return rows


def _verdict_to_dict(row: TaskVerdict) -> dict[str, Any]:
    return asdict(row)


def _pool_summary(rows: Sequence[TaskVerdict]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "verdict_counts": dict(Counter(r.verdict for r in rows)),
        "family_counts": dict(Counter(r.trigger_family for r in rows)),
        "invalid_task_ids": sorted(r.task_id for r in rows if r.verdict == "invalid"),
        "check_task_ids": sorted(r.task_id for r in rows if r.verdict == "check"),
    }


def run_audit(
    *,
    pools: Sequence[str],
    evidence_dir: Path,
    skeleton_path: Path = DEFAULT_SKELETON,
    k8_report_path: Path = DEFAULT_K8_REPORT,
    range80_path: Path = DEFAULT_RANGE80,
    bridge_tasks_dir: Path = DEFAULT_BRIDGE_TASKS,
    hard_train_v2_path: Path = DEFAULT_HARD_TRAIN_V2,
    hard_val_v1_path: Path = DEFAULT_HARD_VAL_V1,
    repo_root: Path = REPO_ROOT,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run selected pool audits and write evidence artifacts."""

    if run_id is None:
        run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = evidence_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).resolve()
    script_sha = _sha_file(script_path)

    pool_set = set(pools)
    all_rows: list[TaskVerdict] = []
    pool_summaries: dict[str, Any] = {}
    cross_payload: dict[str, Any] | None = None
    fam_payload: dict[str, Any] | None = None
    p8_payload: dict[str, Any] | None = None
    recon_payload: dict[str, Any] | None = None
    genhard_payload: dict[str, Any] | None = None
    input_sha: dict[str, str | None] = {}
    t3_input_sha_ref: dict[str, str | None] | None = None

    # Optional: load T3 evidence input hashes for frozen-input equality assertion.
    t3_summary_path = DEFAULT_EVIDENCE_ROOT / "plan030_t3_20260727" / "audit_summary.json"
    if t3_summary_path.is_file():
        try:
            t3_sum = json.loads(t3_summary_path.read_text(encoding="utf-8"))
            if isinstance(t3_sum, dict) and isinstance(t3_sum.get("input_sha256"), dict):
                t3_input_sha_ref = t3_sum["input_sha256"]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            t3_input_sha_ref = None

    if "390" in pool_set or "range80" in pool_set:
        result_390 = audit_pool_390(
            skeleton_path=skeleton_path,
            k8_report_path=k8_report_path,
            range80_path=range80_path,
            repo_root=repo_root,
        )
        rows_390: list[TaskVerdict] = result_390["rows"]
        input_sha.update(result_390["input_sha256"])
        if "390" in pool_set:
            all_rows.extend(rows_390)
            pool_summaries["pool_390"] = _pool_summary(rows_390)
            cross_payload = result_390["cross_table"]
            fam_payload = result_390["family_distribution"]
            p8_payload = result_390["p8_consistency"]
            recon_payload = result_390["family_attribution_reconciliation"]
            genhard_payload = result_390["generated_hard_three_calibers"]
            pool_summaries["pool_390"]["range80"] = result_390["range80"]
            pool_summaries["pool_390"]["coverage"] = fam_payload.get("coverage_summary")
        if "range80" in pool_set and range80_path.is_file():
            r80 = _read_jsonl(range80_path)
            r80_ids = {str(r["prepared_candidate_id"]) for r in r80}
            rows_r80 = [r for r in rows_390 if r.prepared_candidate_id in r80_ids]
            pool_summaries["range80"] = _pool_summary(rows_r80)
            if "390" not in pool_set:
                all_rows.extend(rows_r80)
                cross_payload = aggregate_cross_table(rows_r80)
                fam_payload = family_distribution(rows_r80)
                p8_payload = p8_consistency_check(rows_r80)
                recon_payload = family_attribution_reconciliation(rows_r80)

    if "bridge" in pool_set:
        if not bridge_tasks_dir.is_dir():
            raise EntailmentAuditError(f"bridge tasks dir missing: {bridge_tasks_dir}")
        bridge_rows = audit_task_dir(bridge_tasks_dir, source="bridge_l1")
        all_rows.extend(bridge_rows)
        pool_summaries["bridge"] = _pool_summary(bridge_rows)
        input_sha["bridge_tasks_dir"] = None
        # tree fingerprint
        h = hashlib.sha256()
        for p in sorted(bridge_tasks_dir.glob("*.json")):
            h.update(p.name.encode())
            h.update(_sha_file(p).encode())
        input_sha["bridge_tasks_tree_sha256"] = h.hexdigest()

    if "hard_train_v2" in pool_set:
        if not hard_train_v2_path.is_file():
            raise EntailmentAuditError(f"hard_train_v2 missing: {hard_train_v2_path}")
        ht_rows = audit_jsonl_tasks(hard_train_v2_path, source="hard_train_v2")
        all_rows.extend(ht_rows)
        pool_summaries["hard_train_v2"] = _pool_summary(ht_rows)
        # ghost impersonation count
        ghost = [
            r
            for r in ht_rows
            if r.trigger_family == "impersonation_ghost" and r.verdict == "invalid"
        ]
        pool_summaries["hard_train_v2"]["impersonation_ghost_invalid_count"] = len(ghost)
        input_sha["hard_train_v2"] = _sha_file(hard_train_v2_path)

    if "hard_val_v1" in pool_set:
        if not hard_val_v1_path.is_file():
            raise EntailmentAuditError(f"hard_val_v1 missing: {hard_val_v1_path}")
        hv_rows = audit_jsonl_tasks(hard_val_v1_path, source="hard_val_v1")
        all_rows.extend(hv_rows)
        pool_summaries["hard_val_v1"] = _pool_summary(hv_rows)
        frozen_loan_invalid = [
            r
            for r in hv_rows
            if r.verdict == "invalid"
            and r.trigger_family == "frozen_unobservable"
            and r.task_type == "loan_repayment_query"
        ]
        pool_summaries["hard_val_v1"]["frozen_loan_invalid_count"] = len(frozen_loan_invalid)
        pool_summaries["hard_val_v1"]["frozen_loan_invalid_task_ids"] = sorted(
            r.task_id for r in frozen_loan_invalid
        )
        input_sha["hard_val_v1"] = _sha_file(hard_val_v1_path)

    if cross_payload is None:
        cross_payload = aggregate_cross_table(all_rows)
    if fam_payload is None:
        fam_payload = family_distribution(all_rows)
    if p8_payload is None:
        p8_payload = p8_consistency_check(all_rows)
    if recon_payload is None and all_rows:
        recon_payload = family_attribution_reconciliation(all_rows)

    per_task_path = out_dir / "per_task_verdicts.jsonl"
    cross_path = out_dir / "cross_table.json"
    fam_path = out_dir / "family_distribution.json"
    p8_path = out_dir / "p8_consistency_report.json"
    recon_path = out_dir / "family_attribution_reconciliation.json"
    genhard_path = out_dir / "generated_hard_three_calibers.json"
    summary_path = out_dir / "audit_summary.json"

    # Deduplicate rows for per_task file when multiple pools overlap: keep order
    seen: set[tuple[str | None, str]] = set()
    unique_rows: list[TaskVerdict] = []
    for r in all_rows:
        key = (r.prepared_candidate_id, r.task_id)
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(r)

    per_task_sha = _write_jsonl(per_task_path, [_verdict_to_dict(r) for r in unique_rows])
    cross_sha = _write_json(cross_path, cross_payload)
    fam_sha = _write_json(fam_path, fam_payload)
    p8_sha = _write_json(p8_path, p8_payload)
    output_sha256: dict[str, str] = {
        "per_task_verdicts.jsonl": per_task_sha,
        "cross_table.json": cross_sha,
        "family_distribution.json": fam_sha,
        "p8_consistency_report.json": p8_sha,
    }
    if recon_payload is not None:
        recon_sha = _write_json(recon_path, recon_payload)
        output_sha256["family_attribution_reconciliation.json"] = recon_sha
    if genhard_payload is not None:
        genhard_sha = _write_json(genhard_path, genhard_payload)
        output_sha256["generated_hard_three_calibers.json"] = genhard_sha

    # Frozen-input equality vs T3 evidence (when available and same inputs used).
    input_sha_match_t3: dict[str, Any] = {"t3_summary_available": t3_input_sha_ref is not None}
    if t3_input_sha_ref is not None:
        compared: dict[str, bool] = {}
        for sha_key in (
            "skeleton",
            "k8_report",
            "range80",
            "hard_train_v2",
            "hard_val_v1",
        ):
            if sha_key in input_sha and sha_key in t3_input_sha_ref:
                compared[sha_key] = input_sha[sha_key] == t3_input_sha_ref[sha_key]
        if (
            "bridge_tasks_tree_sha256" in input_sha
            and "bridge_tasks_tree_sha256" in t3_input_sha_ref
        ):
            compared["bridge_tasks_tree_sha256"] = (
                input_sha["bridge_tasks_tree_sha256"]
                == t3_input_sha_ref["bridge_tasks_tree_sha256"]
            )
        input_sha_match_t3["per_key_equal"] = compared
        input_sha_match_t3["all_compared_equal"] = all(compared.values()) if compared else None

    summary: dict[str, Any] = {
        "schema_version": 2,
        "audit_type": "SR6_ACTION_EVIDENCE_ENTAILMENT",
        "ruleset_version": ENTAILMENT_RULESET_VERSION,
        "run_id": run_id,
        "pools": list(pools),
        "script_path": str(script_path.relative_to(repo_root)),
        "script_sha256": script_sha,
        "input_sha256": input_sha,
        "input_sha256_match_t3": input_sha_match_t3,
        "output_sha256": output_sha256,
        "pool_summaries": pool_summaries,
        "cross_table_assertions": cross_payload.get("assertions"),
        "p8_conclusion": p8_payload.get("conclusion"),
        "p8_no_active_loan_conclusion": p8_payload.get("no_active_loan_conclusion"),
        "decision_6_triggered": (p8_payload.get("decision_6") or {}).get("triggered"),
        "hypothesis_3_2_holds": ((recon_payload or {}).get("hypothesis_section_3_2") or {}).get(
            "holds"
        ),
        "authorization_boundary": {
            "gpu": False,
            "training": False,
            "mutates_frozen_inputs": False,
            "read_only_inputs": True,
            "zero_gpu_asserted": True,
        },
    }
    summary_sha = _write_json(summary_path, summary)
    output_sha256["audit_summary.json"] = summary_sha
    # rewrite summary with self hash
    _write_json(summary_path, summary)

    return {
        "run_id": run_id,
        "evidence_dir": str(out_dir),
        "summary": summary,
        "cross_table": cross_payload,
        "family_distribution": fam_payload,
        "p8_consistency": p8_payload,
        "family_attribution_reconciliation": recon_payload,
        "generated_hard_three_calibers": genhard_payload,
        "rows": unique_rows,
        "pool_summaries": pool_summaries,
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pools",
        nargs="+",
        default=["390", "bridge", "hard_train_v2", "hard_val_v1", "range80"],
        choices=["390", "bridge", "hard_train_v2", "hard_val_v1", "range80"],
        help="Which pools to audit",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_ROOT,
        help="Root evidence directory (run_id subdirectory created inside)",
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--skeleton", type=Path, default=DEFAULT_SKELETON)
    parser.add_argument("--k8-report", type=Path, default=DEFAULT_K8_REPORT)
    parser.add_argument("--range80", type=Path, default=DEFAULT_RANGE80)
    parser.add_argument("--bridge-tasks", type=Path, default=DEFAULT_BRIDGE_TASKS)
    parser.add_argument("--hard-train-v2", type=Path, default=DEFAULT_HARD_TRAIN_V2)
    parser.add_argument("--hard-val-v1", type=Path, default=DEFAULT_HARD_VAL_V1)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    result = run_audit(
        pools=args.pools,
        evidence_dir=args.evidence_dir,
        skeleton_path=args.skeleton,
        k8_report_path=args.k8_report,
        range80_path=args.range80,
        bridge_tasks_dir=args.bridge_tasks,
        hard_train_v2_path=args.hard_train_v2,
        hard_val_v1_path=args.hard_val_v1,
        repo_root=args.repo_root,
        run_id=args.run_id,
    )
    summary = result["summary"]
    cross = result["cross_table"]["cross_table"]
    p8 = result["p8_consistency"]
    recon = result.get("family_attribution_reconciliation") or {}
    hyp = recon.get("hypothesis_section_3_2") or {}
    print(
        json.dumps(
            {
                "run_id": result["run_id"],
                "evidence_dir": result["evidence_dir"],
                "ruleset_version": ENTAILMENT_RULESET_VERSION,
                "cross_table": cross,
                "assertions": result["cross_table"].get("assertions"),
                "p8_conclusion": p8.get("conclusion"),
                "p8_no_active_loan_conclusion": p8.get("no_active_loan_conclusion"),
                "decision_6_triggered": (p8.get("decision_6") or {}).get("triggered"),
                "hypothesis_3_2_holds": hyp.get("holds"),
                "escalate_family_mechanical": recon.get("mechanical_escalate_family_counts"),
                "input_sha256_match_t3": summary.get("input_sha256_match_t3"),
                "pool_summaries": {
                    k: {
                        "count": v.get("count"),
                        "verdict_counts": v.get("verdict_counts"),
                        **{
                            kk: v[kk]
                            for kk in v
                            if kk.endswith("_count") or kk.endswith("_task_ids")
                        },
                    }
                    for k, v in result["pool_summaries"].items()
                },
                "output_sha256": summary.get("output_sha256"),
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
