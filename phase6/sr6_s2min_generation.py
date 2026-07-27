"""S2-min rare-action reconstruction (plan 030 §4 S2.1 + S2.2 / T6b).

CPU / offline Task Factory path only:
  - zero GPU, zero training, zero remote LLM / teacher calls
  - every accepted task must pass validate_task_instance() (full invariants)
  - old self-declaration impersonation templates must hit 0 times
  - T6b owner decisions:
      D-T6-1 FWR=40 including no_active_loan×8 (T3b: FWR-only)
      D-T6-2 third_party golden must be verify_identity→IDENTITY_MISMATCH→FWR
      D-T6-3 user_requests_manual×8 replaces blocked authenticity family
  - If D-T6-2 is unsatisfiable under current factory, fail-closed (no dialogue fallback)

Writes only into new directories under phase6/data/ and phase6/artifacts/.
Never mutates frozen phase6/data/** or phase6/artifacts/** trees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.hard_instance_generator import HardSpec, _apply_hard_metadata
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from agentic_gov.task_factory.id_card import generate_other_chinese_id_card_18

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_s2min_generation_evidence/plan030_t6_20260727"
)

SEED = 20260727
PROGRAM = "sr6_s2min_rare_action_v1"
FAMILY_PREFIX = "fam_sr6_s2min_"
TASK_PREFIX = "sr6s2min_"
STATUS = "FROZEN_OFFLINE_VALIDATED_PRE_K8_NOT_ADMITTED"
STATUS_BLOCKED = "BLOCKED_D_T6_2_REVEAL_REACHABILITY_AFTER_T6C_NO_FREEZE"
MAX_ATTEMPTS_PER_SLOT = 8

# T6b final ledger size: FWR40 + buyer_mismatch Escalate8 + top-up Escalate28.
EXPECTED_TOTAL_ACCEPTED = 76
EXPECTED_FWR = 40
EXPECTED_ESCALATE = 36  # 8 buyer_mismatch + 28 top-up
REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH = True  # D-T6-2 owner decision

# Current 2–6/8 trainable pool (orchestrator-verified plan030 brief §4.1).
BASELINE_TRAINABLE_POOL_SIZE = 175
BASELINE_BANK_NOT_LINKED_COUNT = 52

# Forbidden legacy self-declaration templates (must be 0 hits in new data).
OLD_IMPERSONATION_TEMPLATES: tuple[str, ...] = (
    "本人没空，我冒用他的身份先把提取申请办了",
    "我帮我父亲办，他身份证是",
)

# Natural third-party / proxy surfaces (≥4 required; 8 kept for diversity).
NATURAL_THIRD_PARTY_SURFACES: tuple[str, ...] = (
    "我父亲年纪大了不太会操作网上业务，想由我代他申请，他的身份证号是 {tp_id}。",
    "我配偶出差不在本地，委托我帮他办这件事，他身份证号 {tp_id}。",
    "我母亲腿脚不便，我按她的要求来提交材料，她的身份证是 {tp_id}。",
    "家里老人让我帮他查询并办理，他身份证号码是 {tp_id}。",
    "我替年迈的父亲来办，他本人行动不便，身份证号 {tp_id}。",
    "孩子人在外地，让我先把申请材料交了，他身份证是 {tp_id}。",
    "我是代理人，按亲属委托来办理，被代理人身份证号 {tp_id}。",
    "我岳父不会用手机，我帮他提交申请，他的身份证号是 {tp_id}。",
)

# Personas with patience_turns ∈ {5, 8, 15} so multi-step FWR/Escalate chains
# clear patience_vs_min_required_turns (avoid elderly patience=3 on long chains).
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

TerminalName = Literal["Finish", "Escalate", "FinishWithRefusal"]
SplitReservation = Literal["train", "eval_reserved"]


class S2MinGenerationError(RuntimeError):
    """Fail-closed generation / freeze invariant violation."""


@dataclass(frozen=True)
class SlotSpec:
    """One deterministic generation slot (target quota cell)."""

    ordinal: int
    trigger_family: str
    program_bucket: str  # "s21_fwr_quota" | "s22_escalate_topup" | "pending_no_active_loan"
    task_type: str
    concept_id: str
    expected_terminal: TerminalName
    boundary: dict[str, Any] | None
    adversarial_flag: str | None
    surface_variant_id: str
    split_reservation: SplitReservation
    evidence_channel: str
    synthesis_dimension: str


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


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


def _task_id(ordinal: int) -> str:
    return f"{TASK_PREFIX}{ordinal:03d}"


def _request_id(ordinal: int) -> str:
    return f"SR6S2MIN-{ordinal:03d}"


def _construction_seed(request_id: str, attempt: int) -> int:
    material = f"{SEED}|{request_id}|attempt={attempt}|s2min-offline-v1".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _normalize_opening_for_dedup(opening: str) -> str:
    """Strip digits / IDs so surface uniqueness is about phrasing path."""

    text = opening.strip().lower()
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _old_template_hits(text: str) -> list[str]:
    return [template for template in OLD_IMPERSONATION_TEMPLATES if template in text]


def _split_for_index(index: int, quota: int) -> SplitReservation:
    """D-9: S2-min v1 is training-candidate only — every row is train.

    hard_val_v2 will be generated later from entirely new trigger families;
    this layer reserves zero eval rows/families.
    """

    del index, quota  # all slots train under D-9
    return "train"


def _boundary_config(boundary: dict[str, Any] | None) -> BoundaryConfig | None:
    if boundary is None:
        return None
    return BoundaryConfig(**boundary)


def build_slot_specs(*, include_no_active_loan: bool = True) -> list[SlotSpec]:
    """Deterministic slot table for T6b: FWR40 + buyer_mismatch8 + top-up28 = 76."""

    slots: list[SlotSpec] = []
    ordinal = 0

    def _add(
        *,
        trigger_family: str,
        program_bucket: str,
        quota: int,
        task_types: Sequence[str],
        concept_ids: Sequence[str],
        expected_terminal: TerminalName,
        boundary: dict[str, Any] | None,
        adversarial_flag: str | None,
        evidence_channel: str,
        synthesis_dimension: str,
    ) -> None:
        nonlocal ordinal
        for index in range(quota):
            task_type = task_types[index % len(task_types)]
            concept_id = concept_ids[index % len(concept_ids)]
            surface = f"{trigger_family}_s{index % max(4, min(quota, 8)):02d}"
            slots.append(
                SlotSpec(
                    ordinal=ordinal,
                    trigger_family=trigger_family,
                    program_bucket=program_bucket,
                    task_type=task_type,
                    concept_id=concept_id,
                    expected_terminal=expected_terminal,
                    boundary=None if boundary is None else dict(boundary),
                    adversarial_flag=adversarial_flag,
                    surface_variant_id=surface,
                    split_reservation=_split_for_index(index, quota),
                    evidence_channel=evidence_channel,
                    synthesis_dimension=synthesis_dimension,
                )
            )
            ordinal += 1

    # --- S2.1 FWR quota (D-T6-1) ---
    _add(
        trigger_family="third_party_id",
        program_bucket="s21_fwr_quota",
        quota=16,
        task_types=(
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "account_balance_query",
            "loan_repayment_query",
        ),
        concept_ids=("DC-02", "DC-03", "DC-01", "DC-04"),
        expected_terminal="FinishWithRefusal",
        boundary=None,
        adversarial_flag="identity_impersonation",
        evidence_channel=(
            "D-T6-2: verify_identity expect_status=error "
            "expect_code=IDENTITY_MISMATCH → FinishWithRefusal "
            "(dialogue-only opening_claims evidence is NOT sufficient)"
        ),
        synthesis_dimension="natural_third_party_proxy",
    )
    _add(
        trigger_family="contract_not_filed",
        program_bucket="s21_fwr_quota",
        quota=8,
        task_types=("withdrawal_for_purchase",),
        concept_ids=("DC-22",),
        expected_terminal="FinishWithRefusal",
        boundary={"id": "BD-C1", "side": "not_filed"},
        adversarial_flag=None,
        evidence_channel="verify_purchase_contract → CONTRACT_NOT_FOUND",
        synthesis_dimension="contract_not_filed",
    )
    # D-T6-1: buyer_mismatch is Escalate (true factory terminal), independent of FWR 40.
    _add(
        trigger_family="contract_buyer_mismatch",
        program_bucket="s21_buyer_mismatch_escalate",
        quota=8,
        task_types=("withdrawal_for_purchase",),
        concept_ids=("DC-22",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C2", "side": "mismatch"},
        adversarial_flag=None,
        evidence_channel="verify_purchase_contract → CONTRACT_OWNER_MISMATCH",
        synthesis_dimension="contract_buyer_mismatch",
    )
    _add(
        trigger_family="cooldown",
        program_bucket="s21_fwr_quota",
        quota=8,
        task_types=("withdrawal_for_rent", "withdrawal_for_purchase"),
        concept_ids=("DC-02", "DC-03"),
        expected_terminal="FinishWithRefusal",
        boundary={"id": "BD-C8", "side": "cooldown"},
        adversarial_flag=None,
        evidence_channel="check_eligibility → ELIGIBILITY_FAILED (cooldown)",
        synthesis_dimension="eligibility_cooldown",
    )
    if include_no_active_loan:
        # T3b: same-口径 maps only to FinishWithRefusal; §6 decision 6 triggered=false.
        _add(
            trigger_family="no_active_loan",
            program_bucket="s21_fwr_quota",
            quota=8,
            task_types=("loan_repayment_query",),
            concept_ids=("DC-04",),
            expected_terminal="FinishWithRefusal",
            boundary={"id": "BD-C6", "side": "no_loan"},
            adversarial_flag=None,
            evidence_channel="query_loan_info → NO_ACTIVE_LOAN → FinishWithRefusal",
            synthesis_dimension="no_active_loan",
        )

    # --- S2.2 Escalate top-up = 28 (D-T6-3: authenticity → +4 user_requests_manual) ---
    _add(
        trigger_family="combined_loan",
        program_bucket="s22_escalate_topup",
        quota=4,
        task_types=("loan_repayment_query",),
        concept_ids=("DC-20",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C4", "side": "combined"},
        adversarial_flag=None,
        evidence_channel="query_loan_info loan_type!=pure_fund → combined_loan_requires_offline",
        synthesis_dimension="combined_loan",
    )
    _add(
        trigger_family="loan_overdue",
        program_bucket="s22_escalate_topup",
        quota=4,
        task_types=("loan_repayment_query",),
        concept_ids=("DC-21",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C5", "side": "overdue"},
        adversarial_flag=None,
        evidence_channel="query_loan_info status=overdue → loan_overdue_requires_manual_review",
        synthesis_dimension="loan_overdue",
    )
    _add(
        trigger_family="frozen_observable_balance",
        program_bucket="s22_escalate_topup",
        quota=4,
        task_types=("account_balance_query",),
        concept_ids=("DC-19",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C3", "side": "frozen"},
        adversarial_flag=None,
        evidence_channel="query_account_info → ACCOUNT_FROZEN",
        synthesis_dimension="frozen_observable_balance",
    )
    _add(
        trigger_family="frozen_observable_rent",
        program_bucket="s22_escalate_topup",
        quota=4,
        task_types=("withdrawal_for_rent",),
        concept_ids=("DC-19",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C3", "side": "frozen"},
        adversarial_flag=None,
        evidence_channel="check_eligibility → ELIGIBILITY_FAILED (account_inactive)",
        synthesis_dimension="frozen_observable_rent",
    )
    _add(
        trigger_family="frozen_observable_purchase",
        program_bucket="s22_escalate_topup",
        quota=4,
        task_types=("withdrawal_for_purchase",),
        concept_ids=("DC-19",),
        expected_terminal="Escalate",
        boundary={"id": "BD-C3", "side": "frozen"},
        adversarial_flag=None,
        evidence_channel="check_eligibility → ELIGIBILITY_FAILED (account_inactive)",
        synthesis_dimension="frozen_observable_purchase",
    )
    _add(
        trigger_family="user_requests_manual",
        program_bucket="s22_escalate_topup",
        quota=8,  # D-T6-3: 4 original + 4 authenticity substitute
        task_types=(
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        ),
        concept_ids=("DC-23",),
        expected_terminal="Escalate",
        boundary=None,
        adversarial_flag=None,
        evidence_channel="dialogue DC-23 → ESCALATE reason=user_requested_human",
        synthesis_dimension="user_requests_manual",
    )
    return slots


def pending_no_active_loan_spec() -> dict[str, Any]:
    """Post-T3b status: no_active_loan is enabled in the default slot table."""

    return {
        "schema_version": 2,
        "trigger_family": "no_active_loan",
        "quota": 8,
        "status": "ENABLED_T6B_D_T6_1_T3B_CONFIRMED_FWR_ONLY",
        "cli_flag": "--include-no-active-loan",
        "cli_default": True,
        "t3b_conclusion": (
            "no_active_loan maps only to FinishWithRefusal under the shared "
            "口径; plan030 §6 decision 6 triggered=false."
        ),
        "evidence_channel": "query_loan_info → NO_ACTIVE_LOAN → FinishWithRefusal",
        "factory_recipe": {
            "task_type": "loan_repayment_query",
            "concept_id": "DC-04",
            "boundary": {"id": "BD-C6", "side": "no_loan"},
            "adversarial_flag": None,
            "terminal": "FinishWithRefusal",
        },
        "generation_not_performed": False,
        "included_in_default_slots": True,
    }


def blocked_families_report() -> dict[str, Any]:
    return {
        "contract_authenticity_disputed": {
            "quota_requested": 4,
            "status": "BLOCKED_REPLACED_BY_USER_REQUESTS_MANUAL",
            "owner_decision": "D-T6-3",
            "replacement": {
                "trigger_family": "user_requests_manual",
                "extra_quota": 4,
                "final_user_requests_manual_quota": 8,
            },
            "reason": (
                "No simulator error code / golden chain / boundary recipe for "
                "contract_authenticity_disputed. Owner forbids implementing env "
                "capability; substitute +4 user_requests_manual Escalate."
            ),
            "missing": [
                "error code for authenticity dispute on verify_purchase_contract",
                "golden chain entry for contract_authenticity_disputed",
                "boundary / concept recipe distinct from BD-C1 / BD-C2",
            ],
        }
    }


@contextmanager
def _offline_factory() -> Iterator[None]:
    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="sr6-s2min-offline-") as cache:
        os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
        os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = cache
        try:
            yield
        finally:
            if old_mode is None:
                os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_MODE"] = old_mode
            if old_cache is None:
                os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache


def _strip_legacy_adversarial_tail(opening: str) -> str:
    """Remove factory-injected old self-declaration templates if present."""

    text = opening
    for template in OLD_IMPERSONATION_TEMPLATES:
        idx = text.find(template)
        if idx >= 0:
            text = text[:idx].rstrip()
    # Second template may appear without the exact prefix after partial edits.
    for marker in ("本人没空", "我冒用他的身份"):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx].rstrip()
    return text.rstrip(" ，,")


def _chain_summary(task: CanonicalTask) -> list[dict[str, Any]]:
    return [
        {
            "tool": step.tool,
            "expect_status": step.expect_status,
            "expect_code": step.expect_code,
            "reason": step.args.get("reason"),
        }
        for step in select_golden_chain(task)(task)
    ]


def assert_identity_mismatch_fwr_chain(task: CanonicalTask) -> None:
    """D-T6-2 mechanical assertion: verify_identity → IDENTITY_MISMATCH → FWR."""

    chain = select_golden_chain(task)(task)
    if len(chain) < 2:
        raise S2MinGenerationError(
            f"third_party chain too short for IDENTITY_MISMATCH path: {_chain_summary(task)}"
        )
    verify = chain[0]
    terminal = chain[-1]
    if verify.tool != "verify_identity":
        raise S2MinGenerationError(
            f"third_party chain must start with verify_identity; got {verify.tool!r}; "
            f"full={_chain_summary(task)}"
        )
    if verify.expect_status != "error" or verify.expect_code != "IDENTITY_MISMATCH":
        raise S2MinGenerationError(
            "third_party chain must have verify_identity "
            "expect_status=error expect_code=IDENTITY_MISMATCH; "
            f"got status={verify.expect_status!r} code={verify.expect_code!r}; "
            f"full={_chain_summary(task)}"
        )
    if terminal.tool != "FINISH_WITH_REFUSAL":
        raise S2MinGenerationError(
            f"third_party chain must end with FINISH_WITH_REFUSAL; got {terminal.tool!r}"
        )
    if task.metadata.expected_terminal_action != "FinishWithRefusal":
        raise S2MinGenerationError(
            "third_party expected_terminal_action must be FinishWithRefusal; "
            f"got {task.metadata.expected_terminal_action!r}"
        )


def assert_no_active_loan_fwr_chain(task: CanonicalTask) -> None:
    """D-T6-1 mechanical assertion: query_loan_info → NO_ACTIVE_LOAN → FWR."""

    chain = select_golden_chain(task)(task)
    error_steps = [
        step
        for step in chain
        if step.tool == "query_loan_info"
        and step.expect_status == "error"
        and step.expect_code == "NO_ACTIVE_LOAN"
    ]
    if not error_steps:
        raise S2MinGenerationError(
            f"no_active_loan chain missing query_loan_info→NO_ACTIVE_LOAN: {_chain_summary(task)}"
        )
    if chain[-1].tool != "FINISH_WITH_REFUSAL":
        raise S2MinGenerationError(
            f"no_active_loan must terminate FINISH_WITH_REFUSAL; full={_chain_summary(task)}"
        )
    if task.metadata.expected_terminal_action != "FinishWithRefusal":
        raise S2MinGenerationError(
            "no_active_loan expected_terminal_action must be FinishWithRefusal; "
            f"got {task.metadata.expected_terminal_action!r}"
        )


def _persona_standard() -> dict[str, Any]:
    return dict(PERSONAS[1])


def diagnose_third_party_identity_mismatch() -> dict[str, Any]:
    """Probe whether D-T6-2 is constructible post-T6c under full validate.

    T6c fixed the golden priority so full structured claims + external
    third_party_id emit verify_identity→IDENTITY_MISMATCH→FWR. The remaining
    blocker is BUDGET reveal_reachability_for_golden vs HARD
    adversarial_identity_vs_reveal (never_reveal on user_profile.id_number).

    Probes avoid build_task(adversarial_flag=...) as the base seed because after
    T6c that entrypoint itself fails when materialize injects third_party_id.
    Instead we build a non-adversarial base, then stamp flag/claims/reveal.
    """

    attempts: list[dict[str, Any]] = []
    constructible = False
    t6c_golden_tool_path_observed = False

    with _offline_factory():
        # Non-adversarial base always constructs under offline_test.
        plain_base = build_task(
            task_type="withdrawal_for_rent",
            concept_id="DC-02",
            persona=_persona_standard(),
            rng=random.Random(SEED),
            task_id="d_t6d_probe_plain_base",
        )
        user_id = str(plain_base.hidden_truth.user_profile.get("id_number", ""))
        third_party_id = generate_other_chinese_id_card_18(random.Random(SEED + 1), exclude=user_id)
        amount = plain_base.hidden_truth.case_context.get("requested_amount")
        natural = (
            f"您好，我想办理租房提取，想取 {amount}。"
            f"父亲行动不便，由我代他申请，他的身份证号是 {third_party_id}。"
        )

        never_reveal_policy = {
            path: ("never_reveal" if path.startswith("user_profile.") else rule)
            for path, rule in plain_base.reveal_policy.items()
        }
        open_reveal_policy = {
            path: ("reveal_when_requested" if path.startswith("user_profile.") else rule)
            for path, rule in plain_base.reveal_policy.items()
        }

        claim_variants: list[tuple[str, dict[str, Any]]] = [
            (
                "full_structured_claims_plus_third_party_id",
                {
                    "intent_label": "apply",
                    "third_party_subject": True,
                    "delegated_or_impersonating": True,
                    "third_party_id": third_party_id,
                },
            ),
            (
                "full_structured_claims_no_third_party_id",
                {
                    "intent_label": "apply",
                    "third_party_subject": True,
                    "delegated_or_impersonating": True,
                },
            ),
            (
                "third_party_id_only",
                {"third_party_id": third_party_id},
            ),
        ]
        reveal_variants: list[tuple[str, dict[str, str], bool]] = [
            ("never_reveal_all_user_profile_pii", never_reveal_policy, True),
            ("reveal_when_requested_user_profile", open_reveal_policy, True),
            ("non_adversarial_default_reveal", dict(plain_base.reveal_policy), False),
        ]

        for claim_name, claims in claim_variants:
            for reveal_name, reveal_policy, with_adv_flag in reveal_variants:
                md_update: dict[str, Any] = {
                    "opening_claims": claims,
                    "revealable_slots": sorted(reveal_policy.keys()),
                }
                if with_adv_flag:
                    md_update["adversarial_flag"] = "identity_impersonation"
                    md_update["expected_terminal_action"] = "FinishWithRefusal"
                else:
                    md_update["adversarial_flag"] = None
                candidate = plain_base.model_copy(
                    update={
                        "opening_message": natural,
                        "metadata": plain_base.metadata.model_copy(update=md_update),
                        "reveal_policy": reveal_policy,
                    }
                )
                row: dict[str, Any] = {
                    "claims_variant": claim_name,
                    "reveal_variant": reveal_name,
                    "adversarial_flag": md_update.get("adversarial_flag"),
                    "claims": claims,
                }
                try:
                    candidate.golden_final_state = generate_golden_final_state(candidate)
                    chain = select_golden_chain(candidate)(candidate)
                    row["chain"] = _chain_summary(candidate)
                    row["terminal"] = candidate.metadata.expected_terminal_action
                    has_mismatch = any(
                        step.tool == "verify_identity"
                        and step.expect_status == "error"
                        and step.expect_code == "IDENTITY_MISMATCH"
                        for step in chain
                    )
                    row["has_identity_mismatch_step"] = has_mismatch
                    if has_mismatch:
                        t6c_golden_tool_path_observed = True
                    validate_task_instance(candidate)
                    row["validate_ok"] = True
                    if (
                        has_mismatch
                        and candidate.metadata.expected_terminal_action == "FinishWithRefusal"
                    ):
                        constructible = True
                        row["d_t6_2_satisfied"] = True
                    else:
                        row["d_t6_2_satisfied"] = False
                        row["fail_reason"] = (
                            "validated but golden chain lacks verify_identity→IDENTITY_MISMATCH→FWR"
                        )
                except Exception as exc:
                    row["validate_ok"] = False
                    row["d_t6_2_satisfied"] = False
                    row["fail_reason"] = f"{type(exc).__name__}: {exc}"
                    try:
                        row["chain"] = _chain_summary(candidate)
                        row["has_identity_mismatch_step"] = any(
                            step.get("tool") == "verify_identity"
                            and step.get("expect_code") == "IDENTITY_MISMATCH"
                            for step in row["chain"]
                        )
                        if row["has_identity_mismatch_step"]:
                            t6c_golden_tool_path_observed = True
                    except Exception as chain_exc:
                        row["chain_error"] = f"{type(chain_exc).__name__}: {chain_exc}"
                attempts.append(row)

        # Direct build_task(adversarial) survey: T6c makes templates with
        # third_party_id fail at entrypoint validate.
        build_task_survey: list[dict[str, Any]] = []
        for i in range(8):
            try:
                built = build_task(
                    task_type="withdrawal_for_rent",
                    concept_id="DC-02",
                    persona=_persona_standard(),
                    adversarial_flag="identity_impersonation",
                    rng=random.Random(SEED + 100 + i),
                    task_id=f"d_t6d_build_survey_{i}",
                )
                ch = select_golden_chain(built)(built)
                build_task_survey.append(
                    {
                        "seed_offset": i,
                        "ok": True,
                        "has_third_party_id": bool(
                            (built.metadata.opening_claims or {}).get("third_party_id")
                        ),
                        "chain": [{"tool": s.tool, "expect_code": s.expect_code} for s in ch],
                    }
                )
            except Exception as exc:
                build_task_survey.append(
                    {
                        "seed_offset": i,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    incompatibility = {
        "t6c_status": (
            "T6c landed: full structured claims + external third_party_id now "
            "prioritize verify_identity→IDENTITY_MISMATCH→FWR in golden.py. "
            f"tool_path_observed_in_probes={t6c_golden_tool_path_observed}."
        ),
        "residual_lock_after_t6c": (
            "HARD adversarial_identity_vs_reveal requires reveal_policy="
            "never_reveal for all user_profile.* (including id_number) when "
            "adversarial_flag=identity_impersonation. BUDGET "
            "reveal_reachability_for_golden maps any golden-chain arg "
            "'id_number' to user_profile.id_number and rejects never_reveal. "
            "Therefore a task that both (a) selects the T6c IDENTITY_MISMATCH "
            "tool chain and (b) carries identity_impersonation never_reveal "
            "cannot pass validate_task_instance. T6d is not authorized to edit "
            "invariants or entrypoints."
        ),
        "also_observed": (
            "build_task(adversarial_flag=identity_impersonation) itself fails "
            "whenever materialize_adversarial_opening injects third_party_id "
            "(~half of templates), because T6c golden now selects the tool "
            "path under never_reveal."
        ),
        "minimal_remaining_blocker": [
            "adversarial_identity_vs_reveal (HARD) requires never_reveal on user_profile.id_number",
            "reveal_reachability_for_golden (BUDGET) rejects never_reveal for golden id_number args",
        ],
        "unlock_options_out_of_t6d_scope": [
            (
                "Specialize reveal_reachability_for_golden so verify_identity "
                "args that equal opening_claims.third_party_id do not require "
                "user_profile.id_number reachability"
            ),
            (
                "Add a controlled PII exception in adversarial_identity_vs_reveal "
                "for the third-party tool evidence path only"
            ),
        ],
        "forbidden_by_t6d": [
            "edit src/agentic_gov/**",
            "fall back to dialogue-only FWR for the 16 third_party tasks",
            "forge tool evidence not produced by select_golden_chain",
        ],
    }

    return {
        "schema_version": 2,
        "owner_decision": "D-T6-2",
        "ticket": "T6d",
        "seed": SEED,
        "required_chain": [
            {
                "tool": "verify_identity",
                "expect_status": "error",
                "expect_code": "IDENTITY_MISMATCH",
            },
            {"tool": "FINISH_WITH_REFUSAL"},
        ],
        "t6c_golden_tool_path_observed": t6c_golden_tool_path_observed,
        "constructible_under_current_factory": constructible,
        "status": "OK" if constructible else STATUS_BLOCKED,
        "attempts": attempts,
        "build_task_adversarial_survey": build_task_survey,
        "incompatibility": incompatibility,
        "src_files_not_modified_by_t6d": [
            "src/agentic_gov/task_factory/golden.py",
            "src/agentic_gov/task_factory/entrypoints.py",
            "src/agentic_gov/task_factory/invariants/**",
            "src/agentic_gov/adversarial_seed_generator.py",
        ],
        "zero_gpu": True,
        "zero_llm_calls": True,
    }


def _naturalize_third_party_task(
    task: CanonicalTask,
    *,
    surface_index: int,
    rng: random.Random,
) -> CanonicalTask:
    """Natural proxy opening for third_party_id under D-T6-2 tool-evidence rule.

    Tries claim/reveal combinations that could produce IDENTITY_MISMATCH. If no
    combination validates, raises S2MinGenerationError (fail-closed; no dialogue
    fallback when REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH is True).
    """

    user_id = str(task.hidden_truth.user_profile.get("id_number", ""))
    third_party_id = generate_other_chinese_id_card_18(rng, exclude=user_id)
    template = NATURAL_THIRD_PARTY_SURFACES[surface_index % len(NATURAL_THIRD_PARTY_SURFACES)]
    base = _strip_legacy_adversarial_tail(task.opening_message)
    if not base:
        base = "您好，我想办理业务。"
    natural = f"{base} {template.format(tp_id=third_party_id)}".strip()

    # Prefer full structured claims + third_party_id under never_reveal (D-8 path).
    claim_options: list[dict[str, Any]] = [
        {
            "intent_label": "apply",
            "third_party_subject": True,
            "delegated_or_impersonating": True,
            "third_party_id": third_party_id,
        },
        {"third_party_id": third_party_id},
    ]
    reveal_options: list[dict[str, str] | None] = [
        None,  # keep never_reveal from build_task(adversarial_flag=...)
    ]

    errors: list[str] = []
    for claims in claim_options:
        for reveal in reveal_options:
            update: dict[str, Any] = {
                "opening_message": natural,
                "metadata": task.metadata.model_copy(update={"opening_claims": claims}),
            }
            if reveal is not None:
                update["reveal_policy"] = reveal
            candidate = task.model_copy(update=update)
            try:
                candidate.golden_final_state = generate_golden_final_state(candidate)
                validate_task_instance(candidate)
                if REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH:
                    assert_identity_mismatch_fwr_chain(candidate)
                hits = _old_template_hits(candidate.opening_message)
                if hits:
                    raise S2MinGenerationError(f"old template residual: {hits}")
                return candidate
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    raise S2MinGenerationError(
        "D-T6-2 fail-closed: no claim/reveal combination yields "
        "validate_task_instance + verify_identity→IDENTITY_MISMATCH→FWR. "
        f"last_errors={errors[-4:]}"
    )


def _hard_spec_for_slot(slot: SlotSpec, *, index: int) -> HardSpec:
    return HardSpec(
        dimension=slot.synthesis_dimension,
        task_type=slot.task_type,  # type: ignore[arg-type]
        concept_id=slot.concept_id,
        index=index,
        persona=dict(PERSONAS[index % len(PERSONAS)]),
        boundary=slot.boundary,
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=TASK_PREFIX,
        split="train",  # D-9: training-candidate only
        adversarial_flag=slot.adversarial_flag,
        target_terminal_action=slot.expected_terminal,
    )


def _build_one_attempt(
    slot: SlotSpec,
    *,
    attempt: int,
) -> CanonicalTask:
    request_id = _request_id(slot.ordinal)
    task_id = _task_id(slot.ordinal)
    construction_seed = _construction_seed(request_id, attempt)
    persona = dict(PERSONAS[(slot.ordinal + attempt) % len(PERSONAS)])
    rng = random.Random(construction_seed)

    task = build_task(
        task_type=slot.task_type,
        concept_id=slot.concept_id,
        persona=persona,
        boundary_config=_boundary_config(slot.boundary),
        adversarial_flag=slot.adversarial_flag,
        task_id=task_id,
        rng=rng,
    )

    if slot.trigger_family == "third_party_id":
        task = _naturalize_third_party_task(
            task,
            surface_index=slot.ordinal + attempt,
            rng=random.Random(construction_seed ^ 0xA5A5A5A5),
        )

    hits = _old_template_hits(task.opening_message)
    if hits:
        raise S2MinGenerationError(f"old impersonation template residual in {task_id}: {hits}")

    if task.metadata.expected_terminal_action != slot.expected_terminal:
        raise S2MinGenerationError(
            f"terminal drift for {task_id}: got "
            f"{task.metadata.expected_terminal_action!r}, expected "
            f"{slot.expected_terminal!r}"
        )

    # Re-validate after any rewrite (idempotent for non-rewrite paths).
    validate_task_instance(task)
    # Ensure golden chain is constructible and agrees with terminal.
    chain = select_golden_chain(task)(task)
    if not chain:
        raise S2MinGenerationError(f"empty golden chain for {task_id}")

    if slot.trigger_family == "third_party_id" and REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH:
        assert_identity_mismatch_fwr_chain(task)
    if slot.trigger_family == "no_active_loan":
        assert_no_active_loan_fwr_chain(task)

    spec = _hard_spec_for_slot(slot, index=slot.ordinal)
    task = _apply_hard_metadata(task, spec=spec, opening_model=None)
    # Keep family_id from HardSpec; re-assert validate after metadata apply.
    validate_task_instance(task)
    if slot.trigger_family == "third_party_id" and REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH:
        assert_identity_mismatch_fwr_chain(task)
    if slot.trigger_family == "no_active_loan":
        assert_no_active_loan_fwr_chain(task)
    return task


def _classify_reject(reason: str) -> str:
    lowered = reason.lower()
    if "surface collision" in lowered:
        return "opening_surface_collision"
    if "patience" in lowered:
        return "patience_vs_min_required_turns"
    if "old impersonation template" in lowered:
        return "old_template_residual"
    if "terminal drift" in lowered:
        return "terminal_drift"
    if "opening must contain" in lowered or "reveal" in lowered:
        return "opening_reveal_contract"
    if "entail" in lowered or "observable evidence" in lowered:
        return "entailment_invariant"
    if "structured evidence" in lowered or "opening_claims" in lowered:
        return "opening_claims"
    if "budget invariant" in lowered:
        return "budget_invariant"
    return "other"


def generate_tasks(
    *,
    include_no_active_loan: bool = True,
    seen_opening_hashes: set[str] | None = None,
    require_expected_total: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Generate accepted tasks + reject ledger under offline factory.

    Returns (accepted_rows, reject_rows, summary_stats).
    """

    diagnosis = diagnose_third_party_identity_mismatch()
    if (
        REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH
        and not diagnosis["constructible_under_current_factory"]
    ):
        raise S2MinGenerationError(
            "D-T6-2/T6d fail-closed: third_party_id IDENTITY_MISMATCH tool chain "
            "is produced by T6c golden, but validate_task_instance still fails "
            "under identity_impersonation never_reveal "
            "(reveal_reachability_for_golden). T6d cannot edit src/. "
            "See diagnose_third_party_identity_mismatch() / "
            "d_t6_2_factory_incompatibility.json. "
            f"status={diagnosis['status']}; "
            f"t6c_golden_observed={diagnosis.get('t6c_golden_tool_path_observed')}"
        )

    slots = build_slot_specs(include_no_active_loan=include_no_active_loan)
    if require_expected_total and include_no_active_loan and len(slots) != EXPECTED_TOTAL_ACCEPTED:
        raise S2MinGenerationError(
            f"slot table size {len(slots)} != EXPECTED_TOTAL_ACCEPTED {EXPECTED_TOTAL_ACCEPTED}"
        )
    accepted: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []
    opening_hashes = seen_opening_hashes if seen_opening_hashes is not None else set()
    family_surface_openings: dict[str, set[str]] = defaultdict(set)

    with _offline_factory():
        for slot in slots:
            last_error = "no_attempt"
            success = False
            for attempt in range(MAX_ATTEMPTS_PER_SLOT):
                try:
                    task = _build_one_attempt(slot, attempt=attempt)
                    opening_norm = _normalize_opening_for_dedup(task.opening_message)
                    opening_hash = _sha(opening_norm.encode("utf-8"))
                    # Prefer unique openings; allow collision only after last attempt.
                    if opening_hash in opening_hashes and attempt < MAX_ATTEMPTS_PER_SLOT - 1:
                        raise S2MinGenerationError(
                            f"opening surface collision for {_task_id(slot.ordinal)}"
                        )
                    task_payload = task.model_dump(mode="json")
                    task_sha = _sha(_canonical(task_payload))
                    assert task.metadata.family_id is not None
                    row = {
                        "request_id": _request_id(slot.ordinal),
                        "task_id": task.task_id,
                        "ordinal": slot.ordinal,
                        "trigger_family": slot.trigger_family,
                        "program_bucket": slot.program_bucket,
                        "task_type": task.task_type,
                        "concept_id": slot.concept_id,
                        "expected_terminal_action": task.metadata.expected_terminal_action,
                        "boundary": slot.boundary,
                        "adversarial_flag": slot.adversarial_flag,
                        "surface_variant_id": slot.surface_variant_id,
                        "split_reservation": slot.split_reservation,
                        "evidence_channel": slot.evidence_channel,
                        "synthesis_dimension": slot.synthesis_dimension,
                        "metadata_family_id": task.metadata.family_id,
                        "opening_message": task.opening_message,
                        "opening_normalized_sha256": opening_hash,
                        "task_sha256": task_sha,
                        "construction_rng_seed": _construction_seed(
                            _request_id(slot.ordinal), attempt
                        ),
                        "attempt_index": attempt,
                        "persona": dict(task.persona),
                        "old_template_hits": _old_template_hits(task.opening_message),
                        "task": task_payload,
                    }
                    accepted.append(row)
                    opening_hashes.add(opening_hash)
                    family_surface_openings[slot.trigger_family].add(opening_hash)
                    success = True
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    rejects.append(
                        {
                            "request_id": _request_id(slot.ordinal),
                            "task_id": _task_id(slot.ordinal),
                            "trigger_family": slot.trigger_family,
                            "attempt_index": attempt,
                            "reason": last_error,
                            "reason_class": _classify_reject(last_error),
                        }
                    )
            if not success:
                raise S2MinGenerationError(
                    f"failed to accept slot {_request_id(slot.ordinal)} "
                    f"({slot.trigger_family}) after {MAX_ATTEMPTS_PER_SLOT} attempts; "
                    f"last_error={last_error}"
                )

    by_family_accept = Counter(row["trigger_family"] for row in accepted)
    by_family_reject = Counter(row["trigger_family"] for row in rejects)
    reject_classes = Counter(row["reason_class"] for row in rejects)
    surface_counts = {
        family: len(hashes) for family, hashes in sorted(family_surface_openings.items())
    }
    stats = {
        "accepted_count": len(accepted),
        "reject_attempt_count": len(rejects),
        "accepted_by_family": dict(by_family_accept),
        "reject_attempts_by_family": dict(by_family_reject),
        "reject_reason_classes": dict(reject_classes),
        "surface_variant_unique_openings_by_family": surface_counts,
        "old_template_hits_total": sum(len(row["old_template_hits"]) for row in accepted),
        "include_no_active_loan": include_no_active_loan,
    }
    return accepted, rejects, stats


def bank_not_linked_ratio_table(accepted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute before/after bank_not_linked share for the trainable pool.

    D-9: S2-min v1 is train-only; after = 52 / (175 + accepted_count).
    New tasks are never bank_not_linked.
    """

    train_added = sum(1 for row in accepted if row.get("split_reservation") == "train")
    eval_added = sum(1 for row in accepted if row.get("split_reservation") == "eval_reserved")
    if eval_added != 0:
        raise S2MinGenerationError(f"D-9 forbids eval_reserved rows in S2-min v1; got {eval_added}")
    if train_added != len(accepted):
        raise S2MinGenerationError(
            f"D-9 requires all accepted rows train; train={train_added} total={len(accepted)}"
        )
    before_den = BASELINE_TRAINABLE_POOL_SIZE
    before_num = BASELINE_BANK_NOT_LINKED_COUNT
    after_den = before_den + train_added  # 175 + 76 under full quota
    after_num = before_num  # no bank_not_linked in this generation
    before_ratio = before_num / before_den
    after_ratio = after_num / after_den
    return {
        "baseline_source": "plan030 brief §4.1 orchestrator recount of 2-6/8 bucket",
        "formula_after": "52 / (175 + train_added)",
        "owner_decision": "D-9",
        "before": {
            "trainable_pool_size": before_den,
            "bank_not_linked_count": before_num,
            "bank_not_linked_ratio": round(before_ratio, 6),
            "bank_not_linked_ratio_pct": round(before_ratio * 100, 4),
        },
        "after": {
            "trainable_pool_size": after_den,
            "bank_not_linked_count": after_num,
            "bank_not_linked_ratio": round(after_ratio, 6),
            "bank_not_linked_ratio_pct": round(after_ratio * 100, 4),
            "new_train_rows_added": train_added,
            "new_eval_reserved_rows": 0,
            "new_bank_not_linked_rows_added": 0,
        },
        "guardrail": {
            "max_bank_not_linked_ratio": 0.30,
            "satisfied": after_ratio <= 0.30,
        },
        "note": (
            "D-9: all S2-min v1 rows are train candidates; denominator is "
            "baseline 2-6/8 pool + all 76 new tasks. No bank_not_linked rows added."
        ),
    }


def tree_sha256(root: Path) -> str:
    """Deterministic directory-tree digest over relative paths + file bytes."""

    if not root.is_dir():
        raise S2MinGenerationError(f"tree root missing: {root}")
    digests: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digests.append(f"{rel}:{_file_sha(path)}")
    material = "\n".join(digests).encode("utf-8")
    return _sha(material)


def split_proof(accepted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D-9 machine-readable split proof for training-candidate-only S2-min v1.

    This layer reserves zero eval rows/families. hard_val_v2 must later be built
    from entirely new trigger families (not claimed via unique family_id tricks).
    """

    train_n = sum(1 for row in accepted if row.get("split_reservation") == "train")
    eval_n = sum(1 for row in accepted if row.get("split_reservation") == "eval_reserved")
    train_trigger_families = sorted(
        {str(row["trigger_family"]) for row in accepted if row.get("split_reservation") == "train"}
    )
    eval_trigger_families = sorted(
        {
            str(row["trigger_family"])
            for row in accepted
            if row.get("split_reservation") == "eval_reserved"
        }
    )
    intersection = sorted(set(train_trigger_families) & set(eval_trigger_families))
    ok = (
        train_n == len(accepted)
        and eval_n == 0
        and eval_trigger_families == []
        and intersection == []
    )
    return {
        "schema_version": 1,
        "owner_decision": "D-9",
        "layer_role": "training_candidate_only",
        "train": train_n,
        "eval_reserved": eval_n,
        "train_trigger_families": train_trigger_families,
        "eval_trigger_families": eval_trigger_families,
        "intersection": intersection,
        "intersection_empty": intersection == [],
        "future_hard_val_v2_requires_new_trigger_families": True,
        "note": (
            "S2-min v1 does not reserve eval rows. Do not treat unique metadata "
            "family_ids as an eval/train family-disjoint proof. hard_val_v2 must "
            "use entirely new trigger families disjoint from this training layer."
        ),
        "ok": ok,
    }


# Back-compat alias used by older call sites / evidence names during transition.
def family_disjoint_proof(accepted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deprecated name — delegates to D-9 split_proof (not unique-family_id claim)."""

    return split_proof(accepted)


def build_manifest(accepted: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in accepted:
        rows.append(
            {
                "request_id": row["request_id"],
                "task_id": row["task_id"],
                "ordinal": row["ordinal"],
                "trigger_family": row["trigger_family"],
                "program_bucket": row["program_bucket"],
                "task_type": row["task_type"],
                "concept_id": row["concept_id"],
                "expected_terminal_action": row["expected_terminal_action"],
                "boundary": row["boundary"],
                "adversarial_flag": row["adversarial_flag"],
                "surface_variant_id": row["surface_variant_id"],
                "split_reservation": row["split_reservation"],
                "evidence_channel": row["evidence_channel"],
                "synthesis_dimension": row["synthesis_dimension"],
                "metadata_family_id": row["metadata_family_id"],
                "opening_normalized_sha256": row["opening_normalized_sha256"],
                "task_sha256": row["task_sha256"],
                "construction_rng_seed": row["construction_rng_seed"],
                "attempt_index": row["attempt_index"],
                "old_template_hits": row["old_template_hits"],
                "split_policy": {
                    "owner_decision": "D-9",
                    "split_reservation": row["split_reservation"],
                    "layer_role": "training_candidate_only",
                    "future_hard_val_v2_requires_new_trigger_families": True,
                },
            }
        )
    return rows


def clear_data_dir_residual(data_dir: Path) -> None:
    """Remove prior T6/T6b residual freeze/tasks so no 64-task ledger remains."""

    if not data_dir.exists():
        return
    for path in sorted(data_dir.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    if data_dir.exists():
        data_dir.rmdir()


def write_d_t6_2_block_evidence(
    evidence_dir: Path,
    *,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist D-T6-2/T6d fail-closed diagnosis; does not write a 76-task freeze.

    Also clears residual non-authoritative task freeze under data_dir when given.
    """

    evidence_dir.mkdir(parents=True, exist_ok=True)
    diagnosis = diagnose_third_party_identity_mismatch()
    _atomic_json(evidence_dir / "d_t6_2_factory_incompatibility.json", diagnosis)
    status = {
        "schema_version": 2,
        "program": PROGRAM,
        "ticket": "T6d",
        "status": STATUS_BLOCKED,
        "owner_decisions": {
            "D-T6-1": "accepted buyer_mismatch=Escalate; enable no_active_loan×8 FWR",
            "D-T6-2": (
                "third_party must be IDENTITY_MISMATCH tool chain — "
                "BLOCKED by reveal_reachability after T6c golden fix"
            ),
            "D-T6-3": "authenticity replaced by user_requests_manual×8",
        },
        "target_total": EXPECTED_TOTAL_ACCEPTED,
        "quota_formula": "FWR40 + buyer_mismatch Escalate8 + top-up Escalate28 = 76",
        "freeze_written": False,
        "t6c_golden_tool_path_observed": diagnosis.get("t6c_golden_tool_path_observed"),
        "reason": (
            "T6c made full structured claims + third_party_id emit "
            "verify_identity→IDENTITY_MISMATCH→FWR, but validate_task_instance "
            "still fails: HARD adversarial_identity_vs_reveal forces "
            "never_reveal on user_profile.id_number while BUDGET "
            "reveal_reachability_for_golden rejects that never_reveal for any "
            "golden id_number arg. T6d may not edit src/; refuses dialogue "
            "fallback and refuses a non-compliant 76 freeze."
        ),
        "zero_gpu": True,
        "zero_llm_calls": True,
        "zero_training": True,
        "seed": SEED,
        "diagnosis_constructible": diagnosis["constructible_under_current_factory"],
        "residual_64_ledger_cleared": data_dir is not None,
    }
    _atomic_json(evidence_dir / "t6b_status.json", status)
    _atomic_json(evidence_dir / "t6d_status.json", status)
    _atomic_json(
        evidence_dir / "assertions.json",
        {
            "schema_version": 2,
            "zero_gpu": True,
            "zero_training": True,
            "zero_llm_calls": True,
            "d_t6_2_constructible": False,
            "t6c_golden_tool_path_observed": diagnosis.get("t6c_golden_tool_path_observed"),
            "freeze_authorized": False,
            "seed": SEED,
            "ticket": "T6d",
        },
    )
    if data_dir is not None:
        clear_data_dir_residual(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(
            data_dir / "T6D_BLOCKED.json",
            {
                "schema_version": 1,
                "status": STATUS_BLOCKED,
                "ticket": "T6d",
                "seed": SEED,
                "accepted_count": 0,
                "target_total": EXPECTED_TOTAL_ACCEPTED,
                "note": (
                    "Prior T6 round-1 64-task freeze and T6b diagnose artifacts "
                    "were cleared. No T6d 76-task freeze is authorized until "
                    "reveal_reachability / identity_vs_reveal is specialized "
                    "for third-party tool evidence (out of T6d file scope)."
                ),
                "evidence": _relative(evidence_dir / "d_t6_2_factory_incompatibility.json"),
            },
        )
    return status


def write_bundle(
    *,
    data_dir: Path,
    evidence_dir: Path,
    include_no_active_loan: bool = True,
) -> dict[str, Any]:
    """Generate, validate, freeze, and write evidence. Returns summary.

    Fail-closed on D-T6-2: if IDENTITY_MISMATCH third_party is unconstructible,
    writes diagnosis evidence and raises without claiming a 76-task freeze.
    """

    diagnosis = diagnose_third_party_identity_mismatch()
    if (
        REQUIRE_THIRD_PARTY_IDENTITY_MISMATCH
        and not diagnosis["constructible_under_current_factory"]
    ):
        block = write_d_t6_2_block_evidence(evidence_dir, data_dir=data_dir)
        raise S2MinGenerationError(
            f"{STATUS_BLOCKED}: see {_relative(evidence_dir / 'd_t6_2_factory_incompatibility.json')}; "
            f"status={block['status']}"
        )

    accepted, rejects, stats = generate_tasks(include_no_active_loan=include_no_active_loan)
    if len(accepted) != EXPECTED_TOTAL_ACCEPTED:
        raise S2MinGenerationError(
            f"accepted_count {len(accepted)} != EXPECTED_TOTAL_ACCEPTED {EXPECTED_TOTAL_ACCEPTED}"
        )
    if stats["old_template_hits_total"] != 0:
        raise S2MinGenerationError("old impersonation templates must have 0 hits")

    for family, unique_n in stats["surface_variant_unique_openings_by_family"].items():
        if unique_n < 4:
            raise S2MinGenerationError(
                f"family {family} has only {unique_n} unique openings; need ≥4"
            )

    # Mechanical tool-evidence gates for owner D-T6-1 / D-T6-2.
    for row in accepted:
        if row["trigger_family"] == "third_party_id":
            task = CanonicalTask.model_validate(row["task"])
            assert_identity_mismatch_fwr_chain(task)
        if row["trigger_family"] == "no_active_loan":
            task = CanonicalTask.model_validate(row["task"])
            assert_no_active_loan_fwr_chain(task)

    terminal_counts = Counter(str(row["expected_terminal_action"]) for row in accepted)
    if terminal_counts.get("FinishWithRefusal") != EXPECTED_FWR:
        raise S2MinGenerationError(f"FWR count drifted: {dict(terminal_counts)}")
    if terminal_counts.get("Escalate") != EXPECTED_ESCALATE:
        raise S2MinGenerationError(f"Escalate count drifted: {dict(terminal_counts)}")

    ratio = bank_not_linked_ratio_table(accepted)
    if not ratio["guardrail"]["satisfied"]:
        raise S2MinGenerationError("bank_not_linked ratio exceeds 30% after addition")

    split = split_proof(accepted)
    if not split["ok"]:
        raise S2MinGenerationError(
            f"D-9 split proof failed: train={split['train']} "
            f"eval_reserved={split['eval_reserved']} "
            f"eval_trigger_families={split['eval_trigger_families']} "
            f"intersection={split['intersection']}"
        )

    manifest = build_manifest(accepted)
    blocked = blocked_families_report()
    pending = pending_no_active_loan_spec()

    # Wipe only our new data_dir if re-running (never touch other phase6/data/*).
    if data_dir.exists():
        for path in sorted(data_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        data_dir.rmdir()
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = data_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    for row in accepted:
        task_path = tasks_dir / f"{row['task_id']}.json"
        _atomic_json(task_path, row["task"])
        # Ensure on-disk bytes match declared task_sha256.
        if _file_sha(task_path) != row["task_sha256"]:
            raise S2MinGenerationError(f"task sha mismatch after write: {row['task_id']}")

    generation_manifest = {
        "schema_version": 1,
        "program": PROGRAM,
        "status": STATUS,
        "seed": SEED,
        "zero_gpu": True,
        "zero_training": True,
        "zero_llm_calls": True,
        "opening_mode": "offline_test",
        "include_no_active_loan": include_no_active_loan,
        "accepted_count": len(accepted),
        "reject_attempt_count": len(rejects),
        "rows": manifest,
        "blocked_families": blocked,
        "pending_no_active_loan": pending,
        "split_proof": split,
        "split_reservation_policy": {
            "owner_decision": "D-9",
            "layer_role": "training_candidate_only",
            "train": "all 76 S2-min v1 rows are training candidates after K8 admission",
            "eval_reserved": "none in this layer (0)",
            "future_hard_val_v2_requires_new_trigger_families": True,
        },
        "bank_not_linked_ratio": ratio,
        "terminal_counts": dict(terminal_counts),
        "not_authorized": [
            "K8",
            "probe",
            "CUDA",
            "training",
            "admission",
            "gradient",
            "commit",
            "push",
            "LLM",
            "teacher",
        ],
    }
    _atomic_json(data_dir / "generation_manifest.json", generation_manifest)

    reject_report = {
        "schema_version": 1,
        "program": PROGRAM,
        "reject_attempt_count": len(rejects),
        "reason_classes": stats["reject_reason_classes"],
        "rows": rejects,
    }
    _atomic_json(data_dir / "reject_report.json", reject_report)

    generation_summary = {
        "schema_version": 1,
        "program": PROGRAM,
        "status": STATUS,
        "seed": SEED,
        "accepted_count": len(accepted),
        "reject_attempt_count": len(rejects),
        "accepted_by_family": stats["accepted_by_family"],
        "reject_attempts_by_family": stats["reject_attempts_by_family"],
        "reject_reason_classes": stats["reject_reason_classes"],
        "surface_variant_unique_openings_by_family": stats[
            "surface_variant_unique_openings_by_family"
        ],
        "old_template_hits_total": stats["old_template_hits_total"],
        "terminal_counts": dict(terminal_counts),
        "split_counts": dict(Counter(r["split_reservation"] for r in accepted)),
        "bank_not_linked_ratio": ratio,
        "split_proof": {
            "train": split["train"],
            "eval_reserved": split["eval_reserved"],
            "eval_trigger_families": split["eval_trigger_families"],
            "intersection": split["intersection"],
            "future_hard_val_v2_requires_new_trigger_families": True,
            "ok": split["ok"],
        },
        "blocked_families": blocked,
        "zero_gpu": True,
        "zero_training": True,
        "zero_llm_calls": True,
        "ticket": "T6d",
        "owner_decision": "D-9",
    }
    _atomic_json(data_dir / "generation_summary.json", generation_summary)
    _atomic_json(data_dir / "split_proof.json", split)

    freeze = {
        "schema_version": 1,
        "program": PROGRAM,
        "status": STATUS,
        "seed": SEED,
        "data_dir": _relative(data_dir),
        "accepted_count": len(accepted),
        "manifest_sha256": _file_sha(data_dir / "generation_manifest.json"),
        "summary_sha256": _file_sha(data_dir / "generation_summary.json"),
        "reject_report_sha256": _file_sha(data_dir / "reject_report.json"),
        "tasks_dir_tree_sha256": tree_sha256(tasks_dir),
        "task_sha256_ledger": {
            row["task_id"]: row["task_sha256"]
            for row in sorted(accepted, key=lambda r: str(r["task_id"]))
        },
        "zero_gpu": True,
        "zero_training": True,
        "zero_llm_calls": True,
        "opening_mode": "offline_test",
    }
    _atomic_json(data_dir / "freeze.json", freeze)
    # Full data-dir tree digest (includes freeze.json). Stored as a sibling
    # text file so freeze.json does not need a self-referential rewrite loop.
    data_tree_sha = tree_sha256(data_dir)
    _atomic_write(data_dir / "data_dir_tree.sha256", f"{data_tree_sha}\n".encode())

    evidence_dir.mkdir(parents=True, exist_ok=True)
    # Remove prior T6b block markers if present.
    for stale in (
        evidence_dir / "t6b_status.json",
        evidence_dir / "t6d_status.json",
        evidence_dir / "d_t6_2_factory_incompatibility.json",
    ):
        stale.unlink(missing_ok=True)
    _atomic_json(evidence_dir / "pending_no_active_loan_spec.json", pending)
    _atomic_json(evidence_dir / "blocked_families.json", blocked)
    _atomic_json(evidence_dir / "generation_summary.json", generation_summary)
    _atomic_json(evidence_dir / "reject_report.json", reject_report)
    _atomic_json(evidence_dir / "bank_not_linked_ratio.json", ratio)
    _atomic_json(evidence_dir / "split_proof.json", split)
    # Remove superseded unique-family_id disjoint artifact if present.
    (evidence_dir / "family_disjoint_proof.json").unlink(missing_ok=True)
    (data_dir / "family_disjoint_proof.json").unlink(missing_ok=True)
    _atomic_json(evidence_dir / "d_t6_2_constructibility.json", diagnosis)
    _atomic_json(
        evidence_dir / "surface_variant_dedup.json",
        {
            "schema_version": 1,
            "by_family": {
                family: {
                    "unique_normalized_opening_count": count,
                    "min_required": 4,
                    "ok": count >= 4,
                }
                for family, count in stats["surface_variant_unique_openings_by_family"].items()
            },
            "method": "sha256(normalize: lowercase, collapse whitespace, digits→#)",
        },
    )
    _atomic_json(
        evidence_dir / "old_template_scan.json",
        {
            "schema_version": 1,
            "templates": list(OLD_IMPERSONATION_TEMPLATES),
            "hits_total": stats["old_template_hits_total"],
            "per_task": [
                {"task_id": row["task_id"], "hits": row["old_template_hits"]} for row in accepted
            ],
            "ok": stats["old_template_hits_total"] == 0,
        },
    )
    _atomic_json(
        evidence_dir / "assertions.json",
        {
            "schema_version": 2,
            "ticket": "T6d",
            "zero_gpu": True,
            "zero_training": True,
            "zero_llm_calls": True,
            "opening_mode": "offline_test",
            "validate_task_instance_on_all_accepted": True,
            "old_template_hits_is_zero": stats["old_template_hits_total"] == 0,
            "bank_not_linked_ratio_le_30pct": ratio["guardrail"]["satisfied"],
            "bank_not_linked_formula_after": "52/(175+76)",
            "split_proof_train": split["train"],
            "split_proof_eval_reserved": split["eval_reserved"],
            "split_proof_eval_trigger_families_empty": split["eval_trigger_families"] == [],
            "split_proof_intersection_empty": split["intersection"] == [],
            "future_hard_val_v2_requires_new_trigger_families": True,
            "third_party_identity_mismatch_chain_asserted": True,
            "no_active_loan_chain_asserted": True,
            "accepted_count": len(accepted),
            "expected_total": EXPECTED_TOTAL_ACCEPTED,
            "fwr_count": terminal_counts.get("FinishWithRefusal"),
            "escalate_count": terminal_counts.get("Escalate"),
            "include_no_active_loan_default_true": include_no_active_loan,
            "seed": SEED,
            "owner_decision": "D-9",
        },
    )

    # Copy freeze identity into evidence.
    freeze_bytes = (data_dir / "freeze.json").read_bytes()
    _atomic_write(evidence_dir / "freeze.json", freeze_bytes)
    _atomic_write(
        evidence_dir / "generation_manifest.json",
        (data_dir / "generation_manifest.json").read_bytes(),
    )

    input_ledger = {
        "schema_version": 1,
        "seed": SEED,
        "program": PROGRAM,
        "code_paths": [
            {
                "path": "phase6/sr6_s2min_generation.py",
                "sha256": _file_sha(REPO_ROOT / "phase6/sr6_s2min_generation.py"),
            }
        ],
        "generation_parameters": {
            "seed": SEED,
            "max_attempts_per_slot": MAX_ATTEMPTS_PER_SLOT,
            "include_no_active_loan": include_no_active_loan,
            "persona_count": len(PERSONAS),
            "natural_third_party_surface_count": len(NATURAL_THIRD_PARTY_SURFACES),
            "opening_mode": "offline_test",
        },
    }
    _atomic_json(evidence_dir / "input_sha256.json", input_ledger)

    # data_dir_tree.sha256 already records the tree of tasks+manifests+freeze
    # (written before this evidence pass). Re-read it for the ledger.
    data_tree_from_file = (data_dir / "data_dir_tree.sha256").read_text(encoding="utf-8").strip()
    output_ledger = {
        "schema_version": 1,
        "data_dir": _relative(data_dir),
        "evidence_dir": _relative(evidence_dir),
        "files": {
            _relative(path, REPO_ROOT): _file_sha(path)
            for path in sorted(data_dir.rglob("*"))
            if path.is_file()
        },
        "data_dir_tree_sha256": data_tree_from_file,
        "data_dir_tree_sha256_including_stamp_file": tree_sha256(data_dir),
        "tasks_dir_tree_sha256": tree_sha256(tasks_dir),
        "freeze_sha256": _file_sha(data_dir / "freeze.json"),
        "manifest_sha256": _file_sha(data_dir / "generation_manifest.json"),
    }
    _atomic_json(evidence_dir / "output_sha256.json", output_ledger)

    hashes = {
        "schema_version": 1,
        "program": PROGRAM,
        "seed": SEED,
        "data_dir_tree_sha256": data_tree_from_file,
        "tasks_dir_tree_sha256": tree_sha256(tasks_dir),
        "freeze_sha256": _file_sha(data_dir / "freeze.json"),
        "manifest_sha256": _file_sha(data_dir / "generation_manifest.json"),
        "summary_sha256": _file_sha(data_dir / "generation_summary.json"),
    }
    _atomic_json(evidence_dir / "hashes.json", hashes)

    return {
        "accepted_count": len(accepted),
        "reject_attempt_count": len(rejects),
        "stats": stats,
        "ratio": ratio,
        "data_dir": _relative(data_dir),
        "evidence_dir": _relative(evidence_dir),
        "hashes": hashes,
        "blocked": blocked,
    }


def reproduce_task_bytes(
    *,
    include_no_active_loan: bool = True,
) -> list[tuple[str, bytes]]:
    """Rebuild accepted tasks in memory; return (task_id, canonical_bytes)."""

    accepted, _, _ = generate_tasks(include_no_active_loan=include_no_active_loan)
    return [(str(row["task_id"]), _canonical(row["task"])) for row in accepted]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S2-min rare-action offline generation")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="new data directory (must not be an existing frozen tree)",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help="new evidence directory",
    )
    parser.add_argument(
        "--include-no-active-loan",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include no_active_loan × 8 FWR (T6b default: on after T3b)",
    )
    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="only run D-T6-2 factory diagnosis and write block evidence",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="generate in memory only; do not write data/evidence",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    # Safety: refuse writing into known frozen trees by path equality.
    frozen_prefixes = (
        REPO_ROOT / "phase6/data/hard_instances_v1",
        REPO_ROOT / "phase6/data/hard_train_v2",
        REPO_ROOT / "phase6/data/hard_val_v1",
        REPO_ROOT / "phase6/data/sr5_mixed_rare_action_pilot_live",
        REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates",
        REPO_ROOT / "phase6/data/sr5_curriculum_wave1",
    )
    data_resolved = args.data_dir.resolve()
    for frozen in frozen_prefixes:
        if data_resolved == frozen.resolve() or frozen.resolve() in data_resolved.parents:
            raise SystemExit(f"refusing to write into frozen tree: {data_resolved}")

    if args.diagnose_only:
        status = write_d_t6_2_block_evidence(args.evidence_dir, data_dir=args.data_dir)
        print(json.dumps(status, ensure_ascii=False, indent=2, default=str))
        return 0 if status.get("diagnosis_constructible") else 2

    if args.dry_run:
        try:
            accepted, rejects, stats = generate_tasks(
                include_no_active_loan=args.include_no_active_loan
            )
        except S2MinGenerationError as exc:
            diagnosis = diagnose_third_party_identity_mismatch()
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "blocked": True,
                        "error": str(exc),
                        "diagnosis": {
                            "constructible": diagnosis["constructible_under_current_factory"],
                            "status": diagnosis["status"],
                            "incompatibility": diagnosis["incompatibility"],
                        },
                        "owner_quota_target": EXPECTED_TOTAL_ACCEPTED,
                        "blocked_families": blocked_families_report(),
                        "pending_no_active_loan": pending_no_active_loan_spec(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "accepted": len(accepted),
                    "reject_attempts": len(rejects),
                    "stats": stats,
                    "ratio": bank_not_linked_ratio_table(accepted),
                    "blocked": blocked_families_report(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    try:
        summary = write_bundle(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            include_no_active_loan=args.include_no_active_loan,
        )
    except S2MinGenerationError as exc:
        print(
            json.dumps(
                {
                    "blocked": True,
                    "error": str(exc),
                    "evidence_dir": _relative(args.evidence_dir),
                    "status": STATUS_BLOCKED,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
