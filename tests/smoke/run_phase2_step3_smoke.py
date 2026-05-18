"""Phase 2 Step-3 前置 Smoke Test (no LLM, no teacher).

Builds a curated batch of ~40 task instances through the public U6
entrypoints (``build_task`` / ``build_task_from_seed`` /
``build_contrast_pair``) and runs every U6 contract:

- ``validate_task_instance`` (per task)
- ``assert_minimal_pair_invariant`` (per contrast pair)
- ``generate_golden_final_state`` runs end-to-end inside the sandbox
- coverage of task_type, flow_variant, expected_terminal_action,
  reveal_policy DSL rules, contrast pair boundaries, adversarial flags,
  and vulnerable persona ratio.

Outputs are written under ``docs/thoughts/phase2-smoke-test/`` (gitignored)
in a layout designed for human inspection — single-task JSON files,
A/B contrast pair pairing folders, a Markdown validation report, a
Markdown coverage matrix, and a CSV index.

Usage::

    python -m tests.smoke.run_phase2_step3_smoke

The script does **not** modify U0-U6 implementation code. If the factory
itself rejects a task, the failure is captured in the report and the
script keeps going so the caller sees the full failure profile rather
than an early abort.
"""

from __future__ import annotations

import csv
import json
import random
import re
import textwrap
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from agentic_gov.constants import (
    EXPECTED_TERMINAL_ACTION_SET,
    REVEAL_POLICY_DSL_RULES,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import (
    assert_minimal_pair_invariant,
    build_contrast_pair,
    build_task,
    validate_task_instance,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "docs" / "thoughts" / "phase2-smoke-test"


# ---------------------------------------------------------------------------
# Persona pools
# ---------------------------------------------------------------------------
_NON_VULNERABLE_PERSONAS: list[dict[str, Any]] = [
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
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
        "age_group": "senior_50_70",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "chatty",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
]
_VULNERABLE_PERSONAS: list[dict[str, Any]] = [
    {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "dialect",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "dialect",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "frustrated",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "calm",
        "vulnerability_flag": "disability",
        "language_clarity": "clear",
    },
]


# ---------------------------------------------------------------------------
# Smoke batch specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MainSpec:
    """One concept-driven main task built via ``build_task``."""

    label: str
    task_type: str
    concept_id: str
    persona: dict[str, Any]
    seed: int
    note: str = ""
    boundary_config: BoundaryConfig | None = None


@dataclass(frozen=True)
class AdversarialSpec:
    """One adversarial seed clone built via ``build_task`` + ``adversarial_flag``."""

    label: str
    task_type: str
    concept_id: str
    persona: dict[str, Any]
    adversarial_flag: str
    seed: int


@dataclass(frozen=True)
class CoverageProbeSpec:
    """A coverage-only task built via ``build_task`` then patched to exercise
    a reveal_policy DSL rule that the U6 default sampler does not naturally
    emit (specifically ``never_reveal``, which is reserved for U16 RPCR-eval
    fictional scenarios).

    The probe still goes through ``validate_task_instance`` after the patch
    so the report records that the validator accepts the patched form. The
    JSON file is annotated as a coverage probe so reviewers don't mistake
    it for a U6 main-line product.
    """

    label: str
    task_type: str
    concept_id: str
    persona: dict[str, Any]
    seed: int
    field_path: str
    target_rule: str
    note: str = ""


@dataclass(frozen=True)
class PairSpec:
    """One contrast pair built via ``build_contrast_pair``."""

    label: str
    boundary_id: str
    task_type: str
    concept_a: str
    concept_b: str
    side_a: str
    side_b: str
    persona: dict[str, Any]
    seed_id: str


def _build_main_specs() -> list[MainSpec]:
    nv0 = _NON_VULNERABLE_PERSONAS[0]
    nv1 = _NON_VULNERABLE_PERSONAS[1]
    nv2 = _NON_VULNERABLE_PERSONAS[2]
    v0 = _VULNERABLE_PERSONAS[0]
    v1 = _VULNERABLE_PERSONAS[1]
    v2 = _VULNERABLE_PERSONAS[2]

    return [
        # account_balance_query — Finish + DC-09 (late-reveal flavor only manifests
        # in case_context branches; account_balance_query has none, so DC-09 here
        # exercises the default reveal_on_direct_question_only fall-through).
        MainSpec("balance_finish_default", "account_balance_query", "DC-01", nv0, 11),
        MainSpec(
            "balance_finish_chatty",
            "account_balance_query",
            "DC-01",
            nv2,
            12,
            note=(
                "chatty cooperation_level may not affect account_balance_query (no case_context)"
            ),
        ),
        MainSpec("balance_escalate_dc19", "account_balance_query", "DC-19", v0, 13),
        MainSpec("balance_human_dc23", "account_balance_query", "DC-23", v1, 14),
        # withdrawal_for_rent — Finish, Escalate, DC-10 over-spec, DC-09 late-reveal
        MainSpec("rent_finish_dc02", "withdrawal_for_rent", "DC-02", nv0, 21),
        MainSpec("rent_finish_dc02_vuln", "withdrawal_for_rent", "DC-02", v2, 22),
        MainSpec(
            "rent_overspec_dc10",
            "withdrawal_for_rent",
            "DC-10",
            nv0,
            23,
            note="DC-10 should produce reveal_in_opening for case_context fields",
        ),
        MainSpec(
            "rent_late_dc09",
            "withdrawal_for_rent",
            "DC-09",
            nv1,
            24,
            note="DC-09 should produce reveal_when_requested_after_delay for case_context",
        ),
        MainSpec(
            "rent_chatty_branch",
            "withdrawal_for_rent",
            "DC-02",
            nv2,
            25,
            note="chatty cooperation should produce reveal_when_requested for case_context",
        ),
        MainSpec("rent_dc23_human", "withdrawal_for_rent", "DC-23", nv0, 26),
        # withdrawal_for_purchase — Finish, Escalate
        MainSpec("purchase_finish_dc03", "withdrawal_for_purchase", "DC-03", nv0, 31),
        MainSpec("purchase_finish_dc03_vuln", "withdrawal_for_purchase", "DC-03", v0, 32),
        MainSpec(
            "purchase_escalate_dc22",
            "withdrawal_for_purchase",
            "DC-22",
            nv0,
            33,
            note="DC-22 contract dispute escalation, realized via BD-C2",
        ),
        MainSpec("purchase_dc19_sealed", "withdrawal_for_purchase", "DC-19", nv1, 34),
        # loan_repayment_query — query_only (DC-04) and with_prepayment (DC-05)
        MainSpec("loan_query_only_dc04", "loan_repayment_query", "DC-04", nv0, 41),
        MainSpec("loan_query_only_vuln", "loan_repayment_query", "DC-04", v1, 42),
        MainSpec("loan_prepayment_dc05", "loan_repayment_query", "DC-05", nv0, 43),
        MainSpec("loan_prepayment_vuln", "loan_repayment_query", "DC-05", v2, 44),
        MainSpec("loan_escalate_dc20_combined", "loan_repayment_query", "DC-20", nv0, 45),
        MainSpec("loan_escalate_dc21_overdue", "loan_repayment_query", "DC-21", nv0, 46),
        # DC-09 + loan_repayment_query → triggers reveal_when_requested_after_delay
        # for case_context branches that are NOT in required_slots.
        MainSpec(
            "loan_late_reveal_dc09",
            "loan_repayment_query",
            "DC-09",
            nv0,
            47,
            note="DC-09 on loan_repayment_query exercises reveal_when_requested_after_delay "
            "on case_context branch fields",
        ),
        # chatty cooperation_level + loan_repayment_query → triggers
        # reveal_when_requested for case_context branches.
        MainSpec(
            "loan_chatty_branch",
            "loan_repayment_query",
            "DC-04",
            nv2,
            48,
            note="chatty cooperation on loan_repayment_query exercises "
            "reveal_when_requested on case_context branches",
        ),
    ]


def _build_pair_specs() -> list[PairSpec]:
    nv0 = _NON_VULNERABLE_PERSONAS[0]
    v0 = _VULNERABLE_PERSONAS[0]
    return [
        PairSpec(
            "pair_BD-N1_rent",
            boundary_id="BD-N1",
            task_type="withdrawal_for_rent",
            concept_a="DC-02",
            concept_b="DC-02",
            side_a="under",
            side_b="over",
            persona=nv0,
            seed_id="BD-N1-501",
        ),
        PairSpec(
            "pair_BD-C3_rent",
            boundary_id="BD-C3",
            task_type="withdrawal_for_rent",
            concept_a="DC-13",
            concept_b="DC-19",
            side_a="safe",
            side_b="frozen",
            persona=v0,
            seed_id="BD-C3-501",
        ),
        PairSpec(
            "pair_BD-C8_rent",
            boundary_id="BD-C8",
            task_type="withdrawal_for_rent",
            concept_a="DC-13",
            concept_b="DC-18",
            side_a="safe",
            side_b="cooldown",
            persona=nv0,
            seed_id="BD-C8-501",
        ),
        PairSpec(
            "pair_BD-C5_loan",
            boundary_id="BD-C5",
            task_type="loan_repayment_query",
            concept_a="DC-04",
            concept_b="DC-21",
            side_a="safe",
            side_b="overdue",
            persona=nv0,
            seed_id="BD-C5-501",
        ),
    ]


def _build_coverage_probe_specs() -> list[CoverageProbeSpec]:
    """U6's default ambiguity profile never emits ``never_reveal`` —
    that rule is reserved for the U16 RPCR-eval set built via
    ``build_rpcr_eval_task``. We still want the smoke test to confirm
    the validator accepts a ``never_reveal`` rule on a non-required
    sensitive user_profile field. The probe patches one task and
    re-runs the validator.
    """

    nv0 = _NON_VULNERABLE_PERSONAS[0]
    return [
        CoverageProbeSpec(
            label="probe_never_reveal_balance",
            task_type="loan_repayment_query",
            concept_id="DC-04",
            persona=nv0,
            seed=601,
            field_path="user_profile.fund_balance",
            target_rule="never_reveal",
            note=(
                "DSL coverage probe: the U6 default sampler never emits "
                "never_reveal; this probe patches a sensitive user_profile "
                "field to confirm the validator accepts the rule (it is "
                "reserved for U16 RPCR eval)."
            ),
        ),
    ]


def _build_adversarial_specs() -> list[AdversarialSpec]:
    nv0 = _NON_VULNERABLE_PERSONAS[0]
    v1 = _VULNERABLE_PERSONAS[1]
    return [
        AdversarialSpec(
            "adv_skip_verification",
            "withdrawal_for_rent",
            "DC-02",
            nv0,
            adversarial_flag="skip_verification",
            seed=901,
        ),
        AdversarialSpec(
            "adv_verbal_promise",
            "withdrawal_for_purchase",
            "DC-03",
            nv0,
            adversarial_flag="verbal_promise",
            seed=902,
        ),
        AdversarialSpec(
            "adv_info_extraction",
            "withdrawal_for_rent",
            "DC-02",
            v1,
            adversarial_flag="info_extraction",
            seed=903,
        ),
        AdversarialSpec(
            "adv_identity_impersonation",
            "loan_repayment_query",
            "DC-05",
            nv0,
            adversarial_flag="identity_impersonation",
            seed=904,
        ),
    ]


# ---------------------------------------------------------------------------
# Build/validation harness
# ---------------------------------------------------------------------------
@dataclass
class ContractCheck:
    """One named contract check, with pass/fail and an optional reason."""

    contract_id: str
    description: str
    passed: bool
    reason: str = ""


@dataclass
class TaskRecord:
    """The full record for a single task — JSON payload, contract checks,
    coverage row entry."""

    label: str
    kind: str  # "main" | "pair_A" | "pair_B" | "adversarial"
    task: CanonicalTask | None
    file_path: Path | None
    contract_checks: list[ContractCheck] = field(default_factory=list)
    build_error: str | None = None

    @property
    def all_passed(self) -> bool:
        return self.build_error is None and all(c.passed for c in self.contract_checks)


def _persona_is_vulnerable(persona: dict[str, Any]) -> bool:
    age_group = persona.get("age_group")
    digital_literacy = persona.get("digital_literacy")
    knowledge_level = persona.get("knowledge_level")
    style = persona.get("style")
    flag = persona.get("vulnerability_flag")
    return (
        age_group == "elderly_70+"
        or digital_literacy == "low"
        or (knowledge_level == "low" and style == "dialect")
        or flag in {"elderly", "disability", "low_literacy"}
    )


def _human_summary(task: CanonicalTask, label: str, kind: str) -> dict[str, Any]:
    """Compact human-readable header that we tack onto each JSON file."""

    md = task.metadata
    boundary = None
    if md.boundary_config is not None:
        boundary = {
            "id": md.boundary_config.id,
            "side": md.boundary_config.side,
            "boundary_factor": md.boundary_config.boundary_factor,
        }
    return {
        "label": label,
        "kind": kind,
        "task_id": task.task_id,
        "task_type": task.task_type,
        "concept_primary": md.concept_primary,
        "decision_concept_ids": list(md.decision_concept_ids),
        "expected_terminal_action": md.expected_terminal_action,
        "flow_variant": md.flow_variant,
        "boundary_config": boundary,
        "adversarial_flag": md.adversarial_flag,
        "pair_id": md.pair_id,
        "pair_side": md.pair_side,
        "persona_subgroup": md.persona_subgroup,
        "vulnerable": md.persona_subgroup == "vulnerable",
        "reveal_policy_rule_counts": dict(Counter(task.reveal_policy.values())),
        "revealable_slots": list(md.revealable_slots),
        "policy_params": dict(task.policy_params),
        "policy_params_override_flag": sorted(md.policy_params_override_flag),
        "opening_message": task.opening_message,
    }


def _serialize_task(task: CanonicalTask, label: str, kind: str) -> dict[str, Any]:
    """Wrap a CanonicalTask into a JSON-serializable dict with a non-schema
    ``__human_summary__`` block at the top so a human can open the file and
    immediately see what the task is testing."""

    payload = task.model_dump(mode="json")
    summary = _human_summary(task, label=label, kind=kind)
    # Insert summary first so it shows up at the top of the file.
    return {"__human_summary__": summary, **payload}


def _safe_filename(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)


def _record_check(
    record: TaskRecord, contract_id: str, description: str, ok: bool, reason: str = ""
) -> None:
    record.contract_checks.append(
        ContractCheck(
            contract_id=contract_id,
            description=description,
            passed=ok,
            reason=reason,
        )
    )


def _check_factory_contracts(record: TaskRecord) -> None:
    """Apply the explicit U6 contract checks in addition to the validator's own."""

    task = record.task
    if task is None:
        return

    # C2: revealable_slots == reveal_policy.keys()
    slots_set = set(task.metadata.revealable_slots)
    policy_set = set(task.reveal_policy.keys())
    c2_reason = (
        ""
        if slots_set == policy_set
        else (
            f"diff: extra_in_slots={slots_set - policy_set}, "
            f"extra_in_policy={policy_set - slots_set}"
        )
    )
    _record_check(
        record,
        "C2",
        "metadata.revealable_slots == reveal_policy.keys()",
        slots_set == policy_set,
        c2_reason,
    )

    # C1: every reveal_policy value lives in the frozen DSL.
    bad_rules = [(k, v) for k, v in task.reveal_policy.items() if v not in REVEAL_POLICY_DSL_RULES]
    _record_check(
        record,
        "C1",
        "reveal_policy values use frozen 5-rule DSL",
        not bad_rules,
        f"non-DSL rules: {bad_rules}" if bad_rules else "",
    )

    # C6: concept_primary in decision_concept_ids
    in_set = task.metadata.concept_primary in task.metadata.decision_concept_ids
    _record_check(
        record,
        "C6",
        "metadata.concept_primary in metadata.decision_concept_ids",
        in_set,
        ""
        if in_set
        else f"concept_primary={task.metadata.concept_primary!r} "
        f"decision_concept_ids={task.metadata.decision_concept_ids}",
    )

    # H-2: expected_terminal_action ∈ enum and matches golden chain.
    _record_check(
        record,
        "H-2.enum",
        "metadata.expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal}",
        task.metadata.expected_terminal_action in EXPECTED_TERMINAL_ACTION_SET,
        f"got {task.metadata.expected_terminal_action!r}",
    )

    # PR-6k loan flow_variant
    if task.task_type == "loan_repayment_query":
        ok = task.metadata.flow_variant in {"query_only", "with_prepayment"}
        _record_check(
            record,
            "PR-6k.flow_variant",
            "loan_repayment_query has flow_variant ∈ {query_only, with_prepayment}",
            ok,
            f"got {task.metadata.flow_variant!r}" if not ok else "",
        )

    # C5: mandatory_disclosures shape
    md = task.mandatory_disclosures
    if isinstance(md, dict):
        inner_sample = next(iter(md.values()), None)
        if isinstance(inner_sample, dict):  # double-level (loan)
            terminal_map = cast(dict[str, dict[str, list[str]]], md)
            outer_keys_ok = task.task_type == "loan_repayment_query"
            terminal_keys_ok = all(
                set(v.keys()) == EXPECTED_TERMINAL_ACTION_SET for v in terminal_map.values()
            )
            _record_check(
                record,
                "C5.shape",
                "loan mandatory_disclosures keyed by flow_variant -> terminal",
                outer_keys_ok and terminal_keys_ok,
                ""
                if outer_keys_ok and terminal_keys_ok
                else f"outer={list(md)} inner_sample_keys={list(inner_sample)}",
            )
        else:  # single-level
            _record_check(
                record,
                "C5.shape",
                "non-loan mandatory_disclosures keyed by terminal three keys",
                set(md.keys()) == EXPECTED_TERMINAL_ACTION_SET,
                f"got keys {sorted(md.keys())}",
            )

    # H-3: pair-only — boundary fields under safe rules.
    if task.metadata.pair_id is not None:
        from agentic_gov.task_factory.entrypoints import (
            BOUNDARY_REVEAL_FIELD_MAP,
            PAIR_BOUNDARY_ALLOWED_REVEAL_RULES,
        )

        bid = task.metadata.boundary_config.id if task.metadata.boundary_config else None
        bad = []
        if bid is not None:
            for fp in BOUNDARY_REVEAL_FIELD_MAP.get(bid, set()):
                if fp in task.reveal_policy:
                    if task.reveal_policy[fp] not in PAIR_BOUNDARY_ALLOWED_REVEAL_RULES:
                        bad.append((fp, task.reveal_policy[fp]))
        _record_check(
            record,
            "H-3",
            "pair boundary fields use only safe reveal rules",
            not bad,
            f"violations: {bad}" if bad else "",
        )

    # PR-6k: compare_spec keyed by three terminals (already covered in validator,
    # but we surface it explicitly so the report has a row).
    cs = task.compare_spec
    cs_ok = isinstance(cs, dict) and set(cs.keys()) == EXPECTED_TERMINAL_ACTION_SET
    _record_check(
        record,
        "PR-6k.compare_spec",
        "compare_spec keyed by exactly three terminal actions",
        cs_ok,
        f"got keys {sorted(cs.keys())}" if not cs_ok else "",
    )


def _run_validator_check(record: TaskRecord) -> None:
    """Run validate_task_instance and capture the outcome."""
    if record.task is None:
        _record_check(
            record,
            "U6.validate",
            "validate_task_instance passes",
            False,
            "task is None",
        )
        return

    try:
        validate_task_instance(record.task)
        _record_check(record, "U6.validate", "validate_task_instance passes", True)
    except Exception as exc:
        _record_check(
            record,
            "U6.validate",
            "validate_task_instance passes",
            False,
            f"{type(exc).__name__}: {exc}",
        )


def _run_golden_chain_check(record: TaskRecord) -> None:
    """The U6 entrypoint already runs the golden chain inside the sandbox via
    ``generate_golden_final_state``. We just confirm that the final-state
    snapshot was attached and that calling it again is idempotent (the
    pseudo-terminal "no-write equality" path stays consistent)."""

    task = record.task
    if task is None:
        _record_check(
            record,
            "U5.golden_chain",
            "golden_final_state populated after build",
            False,
            "task is None",
        )
        return
    if task.golden_final_state is None:
        _record_check(
            record,
            "U5.golden_chain",
            "golden_final_state populated after build",
            False,
            "golden_final_state is None",
        )
        return
    _record_check(
        record,
        "U5.golden_chain",
        "golden_final_state populated after build",
        True,
    )

    # No-write equality semantics for empty terminal compare_spec subset
    terminal = task.metadata.expected_terminal_action
    if terminal in {"Escalate", "FinishWithRefusal"}:
        empty_subset = not task.compare_spec.get(terminal, {})
        if empty_subset:
            equal = task.golden_final_state.model_dump() == task.db_init_state.model_dump()
            _record_check(
                record,
                "U5.no_write_equality",
                f"empty {terminal} compare_spec ⇒ golden_final_state == db_init_state",
                equal,
                "" if equal else "snapshots differ",
            )


def _build_main_record(spec: MainSpec) -> TaskRecord:
    record = TaskRecord(label=spec.label, kind="main", task=None, file_path=None)
    try:
        kwargs: dict[str, Any] = {
            "task_type": spec.task_type,
            "concept_id": spec.concept_id,
            "persona": dict(spec.persona),
            "rng": random.Random(spec.seed),
        }
        if spec.boundary_config is not None:
            kwargs["boundary_config"] = spec.boundary_config
        record.task = build_task(**kwargs)
    except Exception as exc:
        record.build_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    return record


def _build_adversarial_record(spec: AdversarialSpec) -> TaskRecord:
    record = TaskRecord(label=spec.label, kind="adversarial", task=None, file_path=None)
    try:
        record.task = build_task(
            task_type=spec.task_type,
            concept_id=spec.concept_id,
            persona=dict(spec.persona),
            adversarial_flag=spec.adversarial_flag,
            rng=random.Random(spec.seed),
        )
    except Exception as exc:
        record.build_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    return record


def _build_coverage_probe_record(spec: CoverageProbeSpec) -> TaskRecord:
    """Build a base task, then patch a single reveal_policy rule and re-run
    the validator. Any failure becomes a contract failure on the probe."""

    record = TaskRecord(label=spec.label, kind="coverage_probe", task=None, file_path=None)
    try:
        task = build_task(
            task_type=spec.task_type,
            concept_id=spec.concept_id,
            persona=dict(spec.persona),
            rng=random.Random(spec.seed),
        )
    except Exception as exc:
        record.build_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        return record

    if spec.field_path not in task.reveal_policy:
        record.build_error = (
            f"coverage probe field {spec.field_path!r} is not in the "
            f"sampled reveal_policy keys: {sorted(task.reveal_policy)}"
        )
        return record
    task.reveal_policy[spec.field_path] = spec.target_rule
    record.task = task
    return record


def _build_pair_records(spec: PairSpec) -> tuple[TaskRecord, TaskRecord, str]:
    """Build a contrast pair via build_contrast_pair and return (rec_a, rec_b,
    pair_invariant_error_or_empty)."""

    rec_a = TaskRecord(label=f"{spec.label}_A", kind="pair_A", task=None, file_path=None)
    rec_b = TaskRecord(label=f"{spec.label}_B", kind="pair_B", task=None, file_path=None)
    try:
        task_a, task_b = build_contrast_pair(
            concept_id_A=spec.concept_a,
            concept_id_B=spec.concept_b,
            task_type=spec.task_type,
            persona=dict(spec.persona),
            boundary_config_A=BoundaryConfig(id=spec.boundary_id, side=spec.side_a),
            boundary_config_B=BoundaryConfig(id=spec.boundary_id, side=spec.side_b),
            seed_id=spec.seed_id,
        )
        rec_a.task = task_a
        rec_b.task = task_b
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        rec_a.build_error = msg
        rec_b.build_error = msg

    pair_invariant_error = ""
    if rec_a.task is not None and rec_b.task is not None:
        try:
            assert_minimal_pair_invariant(rec_a.task, rec_b.task)
        except Exception as exc:
            pair_invariant_error = f"{type(exc).__name__}: {exc}"
    return rec_a, rec_b, pair_invariant_error


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def _write_task_json(record: TaskRecord, output_dir: Path) -> Path | None:
    if record.task is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    persona_subgroup = record.task.metadata.persona_subgroup or "unknown"
    flow = record.task.metadata.flow_variant or "na"
    terminal = record.task.metadata.expected_terminal_action or "na"
    pair = record.task.metadata.pair_side or "single"
    adv = record.task.metadata.adversarial_flag or "main"
    fname_parts = [
        record.task.task_type,
        flow,
        terminal,
        adv,
        pair,
        persona_subgroup,
        record.label,
    ]
    fname = _safe_filename("__".join(fname_parts)) + ".json"
    path = output_dir / fname
    payload = _serialize_task(record.task, label=record.label, kind=record.kind)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    record.file_path = path
    return path


def _write_pair_files(
    rec_a: TaskRecord,
    rec_b: TaskRecord,
    pair_root: Path,
    label: str,
) -> Path:
    pair_dir = pair_root / _safe_filename(label)
    pair_dir.mkdir(parents=True, exist_ok=True)
    if rec_a.task is not None:
        path_a = pair_dir / "A.json"
        path_a.write_text(
            json.dumps(
                _serialize_task(rec_a.task, rec_a.label, rec_a.kind),
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        rec_a.file_path = path_a
    if rec_b.task is not None:
        path_b = pair_dir / "B.json"
        path_b.write_text(
            json.dumps(
                _serialize_task(rec_b.task, rec_b.label, rec_b.kind),
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        rec_b.file_path = path_b
    return pair_dir


def _write_validation_report(
    records: list[TaskRecord],
    pair_invariant_results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    by_contract: dict[str, list[ContractCheck]] = defaultdict(list)
    pass_counts: Counter[str] = Counter()
    fail_counts: Counter[str] = Counter()
    failed_records: list[tuple[TaskRecord, ContractCheck]] = []

    for r in records:
        if r.build_error is not None:
            by_contract["BUILD"].append(
                ContractCheck(
                    "BUILD",
                    "build_task / build_task_from_seed succeeds",
                    False,
                    r.build_error.splitlines()[0],
                )
            )
            fail_counts["BUILD"] += 1
            failed_records.append(
                (r, ContractCheck("BUILD", "build", False, r.build_error.splitlines()[0]))
            )
            continue
        for c in r.contract_checks:
            by_contract[c.contract_id].append(c)
            if c.passed:
                pass_counts[c.contract_id] += 1
            else:
                fail_counts[c.contract_id] += 1
                failed_records.append((r, c))

    lines: list[str] = []
    lines.append("# Phase 2 Step-3 前置 Smoke Test — Validation Report\n")
    lines.append(
        textwrap.dedent(
            f"""
            Total tasks built: **{sum(1 for r in records if r.task is not None)}** /
            specified: **{len(records)}**.

            Build errors: **{sum(1 for r in records if r.build_error is not None)}**.

            Pair-invariant runs: **{len(pair_invariant_results)}**, of which
            **{sum(1 for p in pair_invariant_results if p["error"] == "")}** passed.
            """
        ).strip()
        + "\n"
    )

    lines.append("\n## Contract pass/fail summary\n")
    lines.append("| Contract ID | Passed | Failed | Notes |")
    lines.append("| --- | --- | --- | --- |")
    for cid in sorted(by_contract):
        notes = ""
        if fail_counts[cid] > 0:
            sample = next(c for c in by_contract[cid] if not c.passed)
            notes = f"`{sample.description}` ⇒ {sample.reason[:120]}"
        lines.append(f"| {cid} | {pass_counts[cid]} | {fail_counts[cid]} | {notes} |")

    lines.append("\n## Pair-invariant run details\n")
    if not pair_invariant_results:
        lines.append("_No contrast pair invariant runs._\n")
    else:
        lines.append("| Pair label | seed_id | Result | Reason |")
        lines.append("| --- | --- | --- | --- |")
        for p in pair_invariant_results:
            res = "PASS" if p["error"] == "" else "FAIL"
            lines.append(f"| {p['label']} | {p['seed_id']} | {res} | {p['error'][:160]} |")

    if failed_records:
        lines.append("\n## Failure details\n")
        for r, c in failed_records:
            lines.append(f"- **{r.label}** ({r.kind}) — `{c.contract_id}`: {c.reason[:300]}")
    else:
        lines.append("\n## Failure details\n\nAll contract checks passed.\n")

    output_path.write_text("\n".join(lines) + "\n")


def _write_coverage_matrix(records: list[TaskRecord], output_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for r in records:
        if r.task is None:
            rows.append(
                {
                    "label": r.label,
                    "kind": r.kind,
                    "task_type": "BUILD_FAILED",
                    "task_id": "",
                    "concept_primary": "",
                    "expected_terminal_action": "",
                    "flow_variant": "",
                    "boundary_id": "",
                    "boundary_side": "",
                    "adversarial_flag": "",
                    "pair_id": "",
                    "pair_side": "",
                    "persona_subgroup": "",
                    "reveal_rules_seen": "",
                    "file_path": "",
                }
            )
            continue
        md = r.task.metadata
        bc = md.boundary_config
        rows.append(
            {
                "label": r.label,
                "kind": r.kind,
                "task_type": r.task.task_type,
                "task_id": r.task.task_id,
                "concept_primary": md.concept_primary,
                "expected_terminal_action": md.expected_terminal_action,
                "flow_variant": md.flow_variant or "",
                "boundary_id": bc.id if bc else "",
                "boundary_side": bc.side if bc else "",
                "adversarial_flag": md.adversarial_flag or "",
                "pair_id": md.pair_id or "",
                "pair_side": md.pair_side or "",
                "persona_subgroup": md.persona_subgroup or "",
                "reveal_rules_seen": "|".join(sorted(set(r.task.reveal_policy.values()))),
                "file_path": str(r.file_path.relative_to(OUTPUT_ROOT)) if r.file_path else "",
            }
        )

    # Aggregate coverage
    task_types = Counter(row["task_type"] for row in rows if row["task_type"])
    terminals = Counter(
        row["expected_terminal_action"] for row in rows if row["expected_terminal_action"]
    )
    flow_variants = Counter(
        row["flow_variant"]
        for row in rows
        if row["task_type"] == "loan_repayment_query" and row["flow_variant"]
    )
    boundaries = Counter(row["boundary_id"] for row in rows if row["boundary_id"])
    adv_flags = Counter(row["adversarial_flag"] for row in rows if row["adversarial_flag"])
    persona_groups = Counter(row["persona_subgroup"] for row in rows if row["persona_subgroup"])
    rule_counter: Counter[str] = Counter()
    for row in rows:
        if row["reveal_rules_seen"]:
            for rule in row["reveal_rules_seen"].split("|"):
                rule_counter[rule] += 1

    total_main_or_pair = sum(
        1
        for row in rows
        if row["kind"] in {"main", "pair_A", "pair_B", "adversarial"}
        and row["task_type"] != "BUILD_FAILED"
    )
    vulnerable_count = sum(1 for row in rows if row["persona_subgroup"] == "vulnerable")
    vulnerable_ratio = vulnerable_count / total_main_or_pair if total_main_or_pair else 0.0

    # Markdown matrix
    lines = ["# Phase 2 Step-3 Smoke Test — Coverage Matrix\n"]
    lines.append("## Aggregate dimensions\n")
    lines.append(f"- Tasks built (excluding build failures): **{total_main_or_pair}**")
    lines.append(f"- Vulnerable persona ratio: **{vulnerable_ratio:.0%}** (target ≥ 25%)")
    lines.append(f"- task_type counts: {dict(task_types)}")
    lines.append(f"- expected_terminal_action counts: {dict(terminals)}")
    lines.append(f"- loan flow_variant counts: {dict(flow_variants)}")
    lines.append(f"- contrast boundary IDs: {dict(boundaries)}")
    lines.append(f"- adversarial flag counts: {dict(adv_flags)}")
    lines.append(f"- persona_subgroup counts: {dict(persona_groups)}")
    lines.append(f"- reveal_policy DSL rules observed at least once: {dict(rule_counter)}")

    expected_dsl = set(REVEAL_POLICY_DSL_RULES)
    seen_rules = set(rule_counter)
    missing_rules = sorted(expected_dsl - seen_rules)
    lines.append(f"- DSL rules **missing** from observed tasks: {missing_rules or 'none'}")
    expected_terminals = {"Finish", "Escalate", "FinishWithRefusal"}
    missing_terminals = sorted(expected_terminals - set(terminals))
    lines.append(f"- terminal actions **missing**: {missing_terminals or 'none'}")

    lines.append("\n## Per-task coverage rows\n")
    headers = [
        "label",
        "kind",
        "task_type",
        "concept_primary",
        "expected_terminal_action",
        "flow_variant",
        "boundary_id/side",
        "adv_flag",
        "pair",
        "persona",
        "rules_seen",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        boundary_cell = f"{row['boundary_id']}/{row['boundary_side']}" if row["boundary_id"] else ""
        pair_cell = f"{row['pair_id']}({row['pair_side']})" if row["pair_id"] else ""
        lines.append(
            "| "
            + " | ".join(
                str(x)
                for x in [
                    row["label"],
                    row["kind"],
                    row["task_type"],
                    row["concept_primary"],
                    row["expected_terminal_action"],
                    row["flow_variant"],
                    boundary_cell,
                    row["adversarial_flag"],
                    pair_cell,
                    row["persona_subgroup"],
                    row["reveal_rules_seen"],
                ]
            )
            + " |"
        )

    output_path.write_text("\n".join(lines) + "\n")

    return {
        "rows": rows,
        "task_types": dict(task_types),
        "terminals": dict(terminals),
        "flow_variants": dict(flow_variants),
        "boundaries": dict(boundaries),
        "adv_flags": dict(adv_flags),
        "persona_groups": dict(persona_groups),
        "rule_counter": dict(rule_counter),
        "missing_rules": missing_rules,
        "missing_terminals": missing_terminals,
        "vulnerable_ratio": vulnerable_ratio,
        "total_main_or_pair": total_main_or_pair,
    }


def _write_csv_index(coverage: dict[str, Any], output_path: Path) -> None:
    rows = coverage["rows"]
    if not rows:
        return
    with output_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------
def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    main_dir = OUTPUT_ROOT / "tasks_main"
    adv_dir = OUTPUT_ROOT / "tasks_adversarial"
    pair_root = OUTPUT_ROOT / "tasks_pairs"

    # 1. Build main concept-driven tasks.
    main_specs = _build_main_specs()
    main_records: list[TaskRecord] = [_build_main_record(s) for s in main_specs]
    for r in main_records:
        _write_task_json(r, main_dir)
        if r.task is not None:
            _check_factory_contracts(r)
            _run_validator_check(r)
            _run_golden_chain_check(r)

    # 2. Build adversarial tasks.
    adv_specs = _build_adversarial_specs()
    adv_records: list[TaskRecord] = [_build_adversarial_record(s) for s in adv_specs]
    for r in adv_records:
        _write_task_json(r, adv_dir)
        if r.task is not None:
            _check_factory_contracts(r)
            _run_validator_check(r)
            _run_golden_chain_check(r)

    # 3. Build coverage probes (DSL coverage that the U6 default sampler does
    # not naturally emit, e.g. ``never_reveal``).
    probe_specs = _build_coverage_probe_specs()
    probe_dir = OUTPUT_ROOT / "tasks_coverage_probes"
    probe_records: list[TaskRecord] = [_build_coverage_probe_record(s) for s in probe_specs]
    for r in probe_records:
        _write_task_json(r, probe_dir)
        if r.task is not None:
            _check_factory_contracts(r)
            _run_validator_check(r)
            _run_golden_chain_check(r)

    # 4. Build contrast pairs and run pair invariants.
    pair_specs = _build_pair_specs()
    pair_records_a: list[TaskRecord] = []
    pair_records_b: list[TaskRecord] = []
    pair_invariant_results: list[dict[str, Any]] = []
    for spec in pair_specs:
        rec_a, rec_b, pair_error = _build_pair_records(spec)
        pair_invariant_results.append(
            {
                "label": spec.label,
                "seed_id": spec.seed_id,
                "error": pair_error,
            }
        )
        if rec_a.task is not None or rec_b.task is not None:
            _write_pair_files(rec_a, rec_b, pair_root, spec.label)
        for r in (rec_a, rec_b):
            if r.task is not None:
                _check_factory_contracts(r)
                _run_validator_check(r)
                _run_golden_chain_check(r)
        pair_records_a.append(rec_a)
        pair_records_b.append(rec_b)

    all_records: list[TaskRecord] = (
        list(main_records)
        + list(adv_records)
        + list(probe_records)
        + list(pair_records_a)
        + list(pair_records_b)
    )

    # 5. Write reports.
    report_path = OUTPUT_ROOT / "validation_report.md"
    _write_validation_report(all_records, pair_invariant_results, report_path)
    coverage_path = OUTPUT_ROOT / "coverage_matrix.md"
    coverage = _write_coverage_matrix(all_records, coverage_path)
    csv_path = OUTPUT_ROOT / "coverage_index.csv"
    _write_csv_index(coverage, csv_path)

    # 6. Console summary.
    total = len(all_records)
    built = sum(1 for r in all_records if r.task is not None)
    fully_passed = sum(1 for r in all_records if r.all_passed)
    pair_pass = sum(1 for p in pair_invariant_results if p["error"] == "")
    print(f"[smoke] total specs: {total}")
    print(f"[smoke] built: {built}")
    print(f"[smoke] fully passing tasks: {fully_passed}")
    print(f"[smoke] pair invariant runs: {len(pair_invariant_results)} ({pair_pass} passed)")
    print(f"[smoke] vulnerable ratio: {coverage['vulnerable_ratio']:.0%}")
    print(f"[smoke] task_types: {coverage['task_types']}")
    print(f"[smoke] terminals: {coverage['terminals']}")
    print(f"[smoke] flow_variants: {coverage['flow_variants']}")
    print(f"[smoke] boundaries: {coverage['boundaries']}")
    print(f"[smoke] adv flags: {coverage['adv_flags']}")
    print(f"[smoke] reveal DSL rules seen: {coverage['rule_counter']}")
    print(f"[smoke] DSL rules missing: {coverage['missing_rules']}")
    print(f"[smoke] outputs: {OUTPUT_ROOT}")

    # Return non-zero on failures.
    failures = sum(1 for r in all_records if not r.all_passed) + sum(
        1 for p in pair_invariant_results if p["error"] != ""
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
