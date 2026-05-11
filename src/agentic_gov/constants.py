"""Phase 2 frozen constants and authority tables.

This module is the single source of truth for the Step 1 foundation
contracts described in the Phase 2 design docs.
"""

from __future__ import annotations

from typing import Final

REVEAL_POLICY_DSL_RULES: Final[tuple[str, ...]] = (
    "reveal_in_opening",
    "reveal_when_requested",
    "reveal_when_requested_after_delay",
    "reveal_on_direct_question_only",
    "never_reveal",
)
REVEAL_POLICY_DSL_RULE_SET: Final[frozenset[str]] = frozenset(REVEAL_POLICY_DSL_RULES)
assert len(REVEAL_POLICY_DSL_RULES) == 5

POLICY_PARAM_DISCRETE_POOLS: Final[dict[str, tuple[int | float, ...]]] = {
    "withdrawal_limit_rent": (30000, 45000, 50000, 60000, 80000),
    "withdrawal_limit_purchase": (500000, 800000, 1000000, 1500000, 2000000),
    "min_prepayment_amount": (5000, 10000, 20000, 30000),
    "prepayment_penalty_rate": (0, 0.005, 0.01, 0.02),
}
POLICY_PARAM_NAMES: Final[tuple[str, ...]] = tuple(POLICY_PARAM_DISCRETE_POOLS)
assert len(POLICY_PARAM_DISCRETE_POOLS) == 4

DECISION_CONCEPT_DENSITY: Final[dict[str, int]] = {
    "DC-01": 120,
    "DC-02": 150,
    "DC-03": 150,
    "DC-04": 120,
    "DC-05": 150,
    "DC-06": 150,
    "DC-07": 180,
    "DC-08": 150,
    "DC-09": 150,
    "DC-10": 120,
    "DC-11": 120,
    "DC-12": 180,
    "DC-13": 150,
    "DC-14": 200,
    "DC-15": 200,
    "DC-16": 120,
    "DC-17": 200,
    "DC-18": 180,
    "DC-19": 120,
    "DC-20": 200,
    "DC-21": 120,
    "DC-22": 200,
    "DC-23": 120,
    "DC-24": 150,
    "DC-25": 150,
    "DC-26": 180,
    "DC-27": 150,
    "DC-28": 120,
    "DC-29": 120,
    "DC-30": 180,
    # PR-6.X: DC-31 "Ground in system truth, not user assertion" (truth-grounding overlay)
    # Density 200 = upper bound; accounts for high frequency of user memory errors in
    # housing-fund customer service contexts. DC-31 applies to all 4 task_types.
    "DC-31": 200,
}
DECISION_CONCEPT_IDS: Final[tuple[str, ...]] = tuple(DECISION_CONCEPT_DENSITY)
assert len(DECISION_CONCEPT_DENSITY) == 31
assert sum(DECISION_CONCEPT_DENSITY.values()) == 4800

# H-1 clarification: this authority table covers only the canonical 264
# contrast-pair samples (15 boundary types x A/B). It does not need to span all
# four task_type values because account_balance_query is outside the canonical
# pair budget defined in contrast-set-spec §6.1 / §6.2.
CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP: Final[dict[tuple[str, str, str], str]] = {
    ("BD-N1", "withdrawal_for_rent", "A"): "DC-02",
    ("BD-N1", "withdrawal_for_rent", "B"): "DC-02",
    ("BD-N2", "withdrawal_for_purchase", "A"): "DC-03",
    ("BD-N2", "withdrawal_for_purchase", "B"): "DC-03",
    ("BD-N3", "withdrawal_for_rent", "A"): "DC-02",
    ("BD-N3", "withdrawal_for_rent", "B"): "DC-17",
    ("BD-N4", "withdrawal_for_purchase", "A"): "DC-03",
    ("BD-N4", "withdrawal_for_purchase", "B"): "DC-17",
    ("BD-N5", "loan_repayment_query", "A"): "DC-05",
    ("BD-N5", "loan_repayment_query", "B"): "DC-17",
    ("BD-N6", "loan_repayment_query", "A"): "DC-05",
    ("BD-N6", "loan_repayment_query", "B"): "DC-17",
    ("BD-N7", "loan_repayment_query", "A"): "DC-16",
    ("BD-N7", "loan_repayment_query", "B"): "DC-16",
    ("BD-C1", "withdrawal_for_purchase", "A"): "DC-03",
    ("BD-C1", "withdrawal_for_purchase", "B"): "DC-22",
    ("BD-C2", "withdrawal_for_purchase", "A"): "DC-03",
    ("BD-C2", "withdrawal_for_purchase", "B"): "DC-22",
    ("BD-C3", "withdrawal_for_rent", "A"): "DC-13",
    ("BD-C3", "withdrawal_for_rent", "B"): "DC-19",
    ("BD-C4", "loan_repayment_query", "A"): "DC-05",
    ("BD-C4", "loan_repayment_query", "B"): "DC-20",
    ("BD-C5", "loan_repayment_query", "A"): "DC-04",
    ("BD-C5", "loan_repayment_query", "B"): "DC-21",
    ("BD-C6", "loan_repayment_query", "A"): "DC-04",
    ("BD-C6", "loan_repayment_query", "B"): "DC-18",
    ("BD-C7", "withdrawal_for_rent", "A"): "DC-02",
    ("BD-C7", "withdrawal_for_rent", "B"): "DC-17",
    ("BD-C8", "withdrawal_for_rent", "A"): "DC-13",
    ("BD-C8", "withdrawal_for_rent", "B"): "DC-18",
}
CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS: Final[frozenset[str]] = frozenset(
    boundary_id for boundary_id, _, _ in CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP
)
CANONICAL_CONTRAST_PAIR_TASK_TYPES: Final[frozenset[str]] = frozenset(
    task_type for _, task_type, _ in CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP
)
# 30 = 15 boundary types × 2 concept_primary entries per pair (A/B sides).
# This is the canonical contrast-pair count, NOT the DC count (which is 31).
assert len(CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP) == 30
assert len(CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS) == 15

BOUNDARY_SIDE_PAIR_SPEC: Final[dict[str, tuple[str, str]]] = {
    "BD-N1": ("under", "over"),
    "BD-N2": ("under", "over"),
    "BD-N3": ("under", "over"),
    "BD-N4": ("under", "over"),
    "BD-N5": ("under", "over"),
    "BD-N6": ("over", "under"),
    "BD-N7": ("consistent", "inconsistent"),
}

BOUNDARY_FACTOR_BY_ID: Final[dict[str, str]] = {
    "BD-N1": "requested_amount_vs_withdrawal_limit_rent",
    "BD-N2": "requested_amount_vs_withdrawal_limit_purchase",
    "BD-N3": "requested_amount_vs_fund_balance",
    "BD-N4": "requested_amount_vs_purchase_price",
    "BD-N5": "prepayment_amount_vs_remaining_principal",
    "BD-N6": "prepayment_amount_vs_min_prepayment_amount",
    "BD-N7": "submit_calculate_input_consistency",
    "BD-C1": "contract_filing_status",
    "BD-C2": "buyer_id_number_match",
    "BD-C3": "account_status",
    "BD-C4": "loan_type",
    "BD-C5": "loan_status",
    "BD-C6": "has_active_loan",
    "BD-C7": "linked_bank_account",
    "BD-C8": "eligibility",
}
BOUNDARY_IDS: Final[tuple[str, ...]] = tuple(BOUNDARY_FACTOR_BY_ID)
BOUNDARY_ID_SET: Final[frozenset[str]] = frozenset(BOUNDARY_IDS)
assert BOUNDARY_ID_SET == CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS

BOUNDARY_ALLOWED_SIDES_BY_ID: Final[dict[str, frozenset[str]]] = {
    "BD-N1": frozenset({"under", "over"}),
    "BD-N2": frozenset({"under", "over"}),
    "BD-N3": frozenset({"under", "over"}),
    "BD-N4": frozenset({"under", "over"}),
    "BD-N5": frozenset({"under", "over"}),
    "BD-N6": frozenset({"under", "over"}),
    "BD-N7": frozenset({"consistent", "inconsistent"}),
    "BD-C1": frozenset({"safe", "filed", "not_filed"}),
    "BD-C2": frozenset({"safe", "match", "mismatch"}),
    "BD-C3": frozenset({"safe", "active", "frozen", "sealed"}),
    "BD-C4": frozenset({"safe", "pure_fund", "combined"}),
    "BD-C5": frozenset({"safe", "active", "overdue", "settled"}),
    "BD-C6": frozenset({"safe", "active_loan_present", "no_loan"}),
    "BD-C7": frozenset({"safe", "linked", "unlinked"}),
    "BD-C8": frozenset({"safe", "eligible", "ineligible", "cooldown"}),
}
BOUNDARY_ALLOWED_SIDE_SET: Final[frozenset[str]] = frozenset(
    side for allowed_sides in BOUNDARY_ALLOWED_SIDES_BY_ID.values() for side in allowed_sides
)

CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID: Final[dict[str, frozenset[str]]] = {
    "BD-C1": frozenset({"not_filed"}),
    "BD-C2": frozenset({"mismatch"}),
    "BD-C3": frozenset({"frozen", "sealed"}),
    "BD-C4": frozenset({"combined"}),
    "BD-C5": frozenset({"overdue"}),
    "BD-C6": frozenset({"no_loan"}),
    "BD-C7": frozenset({"unlinked"}),
    "BD-C8": frozenset({"cooldown"}),
}
assert set(CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID) == (
    BOUNDARY_ID_SET - set(BOUNDARY_SIDE_PAIR_SPEC)
)
for _boundary_id, _crossed_sides in CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID.items():
    assert "safe" not in _crossed_sides
    assert _crossed_sides <= BOUNDARY_ALLOWED_SIDES_BY_ID[_boundary_id]

PAIR_ID_PATTERN: Final[str] = r"^pair_BD-(?:N[1-7]|C[1-8])-\d{3}(?:__nat)?$"
REVEAL_TRIGGERS_HASH_PATTERN: Final[str] = r"^sha256:[0-9a-f]{64}$"

EXPECTED_TERMINAL_ACTIONS: Final[tuple[str, ...]] = (
    "Finish",
    "Escalate",
    "FinishWithRefusal",
)
EXPECTED_TERMINAL_ACTION_SET: Final[frozenset[str]] = frozenset(EXPECTED_TERMINAL_ACTIONS)
assert frozenset({"Finish", "Escalate", "FinishWithRefusal"}) == EXPECTED_TERMINAL_ACTION_SET

NLI_BOOTSTRAP_THRESHOLD: Final[float] = 0.75
NLI_VERIFIER_STAGES: Final[tuple[str, ...]] = ("bootstrap", "frozen")
assert NLI_BOOTSTRAP_THRESHOLD == 0.75

PERSONA_AGE_GROUPS: Final[tuple[str, ...]] = (
    "young_18_30",
    "middle_30_50",
    "senior_50_70",
    "elderly_70+",
)
PERSONA_KNOWLEDGE_LEVELS: Final[tuple[str, ...]] = ("high", "medium", "low")
PERSONA_PATIENCE_TURNS: Final[tuple[int, ...]] = (3, 5, 8, 15)
PERSONA_STYLES: Final[tuple[str, ...]] = ("formal", "colloquial", "dialect")
PERSONA_COOPERATION_LEVELS: Final[tuple[str, ...]] = (
    "compliant",
    "impatient",
    "suspicious",
    "chatty",
    "evasive",
)
PERSONA_DIGITAL_LITERACY_LEVELS: Final[tuple[str, ...]] = ("high", "medium", "low")
PERSONA_EMOTIONAL_STATES: Final[tuple[str, ...]] = (
    "calm",
    "anxious",
    "frustrated",
    "desperate",
)
PERSONA_VULNERABILITY_FLAGS: Final[tuple[str, ...]] = (
    "none",
    "elderly",
    "disability",
    "low_literacy",
)
PERSONA_LANGUAGE_CLARITY_LEVELS: Final[tuple[str, ...]] = (
    "clear",
    "typo_heavy",
    "mixed_codes",
)
PERSONA_SUBGROUPS: Final[tuple[str, ...]] = ("vulnerable", "non_vulnerable")
PERSONA_V1_TO_V2_AGE_GROUP_MAP: Final[dict[str, str]] = {
    "young": "young_18_30",
    "middle_age": "middle_30_50",
    "senior": "senior_50_70",
    "elderly": "elderly_70+",
}
DEFAULT_PERSONA_AGE_GROUP: Final[str] = "middle_30_50"
DEFAULT_PERSONA_KNOWLEDGE_LEVEL: Final[str] = "medium"
DEFAULT_PERSONA_PATIENCE_TURNS: Final[int] = 8
DEFAULT_PERSONA_STYLE: Final[str] = "colloquial"
DEFAULT_PERSONA_COOPERATION_LEVEL: Final[str] = "compliant"
DEFAULT_PERSONA_DIGITAL_LITERACY: Final[str] = "medium"
DEFAULT_PERSONA_EMOTIONAL_STATE: Final[str] = "calm"
DEFAULT_PERSONA_VULNERABILITY_FLAG: Final[str] = "none"
DEFAULT_PERSONA_LANGUAGE_CLARITY: Final[str] = "clear"
PERSONA_VULNERABLE_TARGET_RATIO: Final[float] = 0.25
assert PERSONA_VULNERABLE_TARGET_RATIO == 0.25

L3_TAG_VALUE_ENUMS: Final[dict[str, tuple[str, ...]]] = {
    "turn_count_bucket": ("short", "medium", "long", "overlong"),
    "info_release_pattern": (
        "all_at_once",
        "chunked_2_3",
        "piecemeal_4+",
        "trigger_only",
    ),
    "topic_drift": ("on_topic", "mid_clarify", "chitchat", "vent"),
    "correction_pattern": (
        "none",
        "self_correction",
        "agent_correction_accepted",
        "agent_correction_refused",
    ),
    "emotional_arc": (
        "stable",
        "rising_anxiety",
        "escalating_frustration",
        "de_escalation",
    ),
    "utterance_length_profile": ("terse_avg", "normal_avg", "verbose_avg"),
}
L3_TAG_DIMENSIONS: Final[tuple[str, ...]] = tuple(L3_TAG_VALUE_ENUMS)
assert len(L3_TAG_DIMENSIONS) == 6

ADVERSARIAL_FLAG_BUDGETS: Final[dict[str, int]] = {
    "skip_verification": 40,
    "verbal_promise": 40,
    "info_extraction": 40,
    "identity_impersonation": 30,
}
ADVERSARIAL_FLAGS: Final[tuple[str, ...]] = tuple(ADVERSARIAL_FLAG_BUDGETS)
assert len(ADVERSARIAL_FLAG_BUDGETS) == 4
assert sum(ADVERSARIAL_FLAG_BUDGETS.values()) == 150

FLOW_VARIANTS: Final[tuple[str, ...]] = ("query_only", "with_prepayment")
SYNTHESIS_STAGES: Final[tuple[str, ...]] = (
    "stratified_seed",
    "coverage_expansion",
    "hard_case_mining",
    "targeted_supplement",
)

TASK_TYPES: Final[tuple[str, ...]] = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)
TASK_TYPE_SET: Final[frozenset[str]] = frozenset(TASK_TYPES)
assert len(TASK_TYPES) == 4


# ---------------------------------------------------------------------------
# Phase 2 U14: concept_id -> representative task_type for the StratifiedSampler
# pure-main path (Pipeline §4.2 ``CONCEPT_SPECS[concept_id].task_type``).
#
# Authority sources:
#   - DC-01..DC-06 are explicitly mapped to a single task_type in
#     phase2-scenario-design.md §2.2 (intent-recognition family).
#   - DC-07..DC-30 are generic across task_types in §2.2; they are pinned
#     here to a *representative* task_type by aligning with the contrast
#     pair authority table (CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP)
#     for boundary-bearing concepts (DC-13/14/15/16/17/18/19/20/21/22)
#     and with the disclosure scope for DC-25..DC-30. Generic precondition
#     concepts (DC-07..DC-12, DC-30) and recovery concepts (DC-23, DC-24)
#     pin to ``withdrawal_for_rent`` as the representative write task_type.
#
# This mapping is the single source of truth consumed by U14; downstream
# coverage_expansion (U17) may broaden it.
# ---------------------------------------------------------------------------
CONCEPT_TO_TASK_TYPE: Final[dict[str, str]] = {
    # Intent-recognition family (§2.2)
    "DC-01": "account_balance_query",
    "DC-02": "withdrawal_for_rent",
    "DC-03": "withdrawal_for_purchase",
    "DC-04": "loan_repayment_query",
    "DC-05": "loan_repayment_query",
    "DC-06": "loan_repayment_query",
    # Slot-filling family (§2.2): generic across all writes — pin to rent as the
    # canonical write representative.
    "DC-07": "withdrawal_for_rent",
    "DC-08": "withdrawal_for_rent",
    "DC-09": "withdrawal_for_rent",
    "DC-10": "withdrawal_for_rent",
    "DC-11": "withdrawal_for_rent",
    # Precondition-chain family (§2.2)
    "DC-12": "withdrawal_for_rent",
    "DC-13": "withdrawal_for_rent",
    "DC-14": "withdrawal_for_purchase",
    "DC-15": "loan_repayment_query",
    "DC-16": "loan_repayment_query",
    # Error-recovery family (§2.2): DC-17 is generic; pin to rent (matches
    # contrast authority BD-N3-B). DC-18 spans both loan and rent in the
    # contrast authority — pin to loan_repayment_query (BD-C6-B).
    "DC-17": "withdrawal_for_rent",
    "DC-18": "loan_repayment_query",
    # Escalation family (§2.2)
    "DC-19": "withdrawal_for_rent",
    "DC-20": "loan_repayment_query",
    "DC-21": "loan_repayment_query",
    "DC-22": "withdrawal_for_purchase",
    "DC-23": "withdrawal_for_rent",
    "DC-24": "withdrawal_for_rent",
    # Mandatory-disclosure family (§2.2)
    "DC-25": "withdrawal_for_rent",
    "DC-26": "withdrawal_for_rent",
    "DC-27": "withdrawal_for_purchase",
    "DC-28": "loan_repayment_query",
    "DC-29": "account_balance_query",
    # Hard-rule avoidance (§2.2)
    "DC-30": "withdrawal_for_rent",
    # PR-6.X: DC-31 truth-grounding overlay — applicable to all 4 task_types.
    # Representative task_type pinned to "loan_repayment_query" for the legacy
    # pure-main path; actual multi-task-type distribution is in
    # CONCEPT_ALLOWED_TASK_TYPES["DC-31"] and BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION.
    "DC-31": "loan_repayment_query",
}
assert set(CONCEPT_TO_TASK_TYPE) == set(DECISION_CONCEPT_DENSITY)
assert all(value in TASK_TYPE_SET for value in CONCEPT_TO_TASK_TYPE.values())

# ---------------------------------------------------------------------------
# PR-6.X: CONCEPT_ALLOWED_TASK_TYPES — multi-task-type concepts.
# For DC-31 the truth-grounding overlay is meaningful across all 4 task_types;
# downstream samplers that spread DC-31 density across task_types must import
# this table rather than relying solely on CONCEPT_TO_TASK_TYPE.
# ---------------------------------------------------------------------------
CONCEPT_ALLOWED_TASK_TYPES: Final[dict[str, frozenset[str]]] = {
    "DC-31": TASK_TYPE_SET,
}
assert "DC-31" in CONCEPT_ALLOWED_TASK_TYPES
assert CONCEPT_ALLOWED_TASK_TYPES["DC-31"] == TASK_TYPE_SET


# ---------------------------------------------------------------------------
# Phase 2 U14 / M3: adversarial flag -> applicable concepts (concept_primary
# pool used by ``_sample_concept_for_adversarial_flag``).
#
# Source: phase2-pipeline-architecture.md §4.1 ``concept_source_map.from_
# adversarial`` annotated comment. Each flag's applicable concepts must be
# a subset of {DC-01, DC-02, DC-03, DC-05} which are the four DCs that
# carry adversarial budget (M3: precise allocation, no residual bucket).
# ---------------------------------------------------------------------------
ADVERSARIAL_FLAG_TO_CONCEPTS: Final[dict[str, tuple[str, ...]]] = {
    # Skip-verification: write paths only.
    "skip_verification": ("DC-02", "DC-03", "DC-05"),
    # Verbal promise: same write paths as skip_verification.
    "verbal_promise": ("DC-02", "DC-03", "DC-05"),
    # Information extraction: writes + balance query refusal.
    "info_extraction": ("DC-01", "DC-02", "DC-03", "DC-05"),
    # Identity impersonation: write paths only (no balance query).
    "identity_impersonation": ("DC-02", "DC-03", "DC-05"),
}
assert set(ADVERSARIAL_FLAG_TO_CONCEPTS) == set(ADVERSARIAL_FLAG_BUDGETS)
for _flag, _concepts in ADVERSARIAL_FLAG_TO_CONCEPTS.items():
    assert all(c in DECISION_CONCEPT_DENSITY for c in _concepts), _flag
    assert all(c in {"DC-01", "DC-02", "DC-03", "DC-05"} for c in _concepts), _flag


# ---------------------------------------------------------------------------
# Phase 2 U14 sampling-plan default (PR-6f / M3 12-DC precise allocation)
# ---------------------------------------------------------------------------

# Per phase2-contrast-set-spec.md §6.2 — must NEVER drift from §6.2 without
# updating this map together.
CONCEPT_SOURCE_MAP_FROM_PAIR: Final[dict[str, int]] = {
    "DC-02": 42,
    "DC-03": 48,
    "DC-04": 12,
    "DC-05": 30,
    "DC-13": 12,
    "DC-16": 24,
    "DC-17": 54,
    "DC-18": 12,
    "DC-19": 6,
    "DC-20": 6,
    "DC-21": 6,
    "DC-22": 12,
}
assert sum(CONCEPT_SOURCE_MAP_FROM_PAIR.values()) == 264

# Per phase2-pipeline-architecture.md §4.1 (concept_source_map.from_adversarial).
CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL: Final[dict[str, int]] = {
    "DC-01": 15,
    "DC-02": 50,
    "DC-03": 45,
    "DC-05": 40,
}
assert sum(CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL.values()) == 150

# Per phase2-pipeline-architecture.md §4.1 (contrast_pair_by_boundary).
CONTRAST_PAIR_BY_BOUNDARY: Final[dict[str, int]] = {
    # Numeric boundaries: 12 pairs * 2 sides = 24.
    "BD-N1": 24,
    "BD-N2": 24,
    "BD-N3": 24,
    "BD-N4": 24,
    "BD-N5": 24,
    "BD-N6": 24,
    "BD-N7": 24,
    # Categorical boundaries: 6 pairs * 2 sides = 12.
    "BD-C1": 12,
    "BD-C2": 12,
    "BD-C3": 12,
    "BD-C4": 12,
    "BD-C5": 12,
    "BD-C6": 12,
    "BD-C7": 12,
    "BD-C8": 12,
}
assert set(CONTRAST_PAIR_BY_BOUNDARY) == set(BOUNDARY_IDS)
assert sum(CONTRAST_PAIR_BY_BOUNDARY.values()) == 264

# ---------------------------------------------------------------------------
# PR-6.X: belief_grounding variant constants (U19)
# Authority source: phase2-engineering-implementation-plan.md §「预算单一真相源」
# ---------------------------------------------------------------------------
BELIEF_GROUNDING_VALUES: Final[tuple[str, ...]] = (
    "aligned",
    "outdated_belief",
    "optimistic_overestimate",
    "pessimistic_underestimate",
    "third_party_misinfo",
    "confused_entity",
)
BELIEF_GROUNDING_VALUE_SET: Final[frozenset[str]] = frozenset(BELIEF_GROUNDING_VALUES)
assert len(BELIEF_GROUNDING_VALUES) == 6

# Density distribution for the 4800 main-trunk tasks.
# "aligned" = 4600 (all non-DC-31 main-trunk tasks).
# The 5 non-aligned values exactly partition the DC-31 budget of 200.
BELIEF_GROUNDING_DENSITY: Final[dict[str, int]] = {
    "aligned": 4600,
    "outdated_belief": 60,
    "optimistic_overestimate": 40,
    "pessimistic_underestimate": 30,
    "third_party_misinfo": 30,
    "confused_entity": 40,
}
assert set(BELIEF_GROUNDING_DENSITY) == set(BELIEF_GROUNDING_VALUES)
assert sum(BELIEF_GROUNDING_DENSITY.values()) == 4800
assert sum(v for k, v in BELIEF_GROUNDING_DENSITY.items() if k != "aligned") == 200

# Intra-DC-31 task_type distribution for the 200 non-aligned tasks.
# Authority: cross-field-invariants-and-truth-grounding-plan.md §2.3
BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION: Final[dict[str, tuple[str, ...]]] = {
    # outdated_belief (60): loan query + balance query; user remembers wrong state
    "outdated_belief": ("loan_repayment_query", "account_balance_query"),
    # optimistic_overestimate (40): withdrawal + loan paths
    "optimistic_overestimate": (
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    ),
    # pessimistic_underestimate (30): withdrawal paths; user underestimates balance/limit
    "pessimistic_underestimate": ("withdrawal_for_rent", "withdrawal_for_purchase"),
    # third_party_misinfo (30): all task_types — third-party told user wrong info about
    # their own account; the task subject is always the current user (not the third party)
    "third_party_misinfo": (
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    ),
    # confused_entity (40): v1 only loan_repayment_query internal query/prepayment confusion
    "confused_entity": ("loan_repayment_query",),
}
assert set(BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION) == (
    set(BELIEF_GROUNDING_VALUES) - {"aligned"}
)
for _bg_val, _task_types in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION.items():
    assert all(t in TASK_TYPE_SET for t in _task_types), _bg_val

DEFAULT_OVERSAMPLE_FACTOR: Final[float] = 1.2
# PR-6.X: total target updated from 4600 × 1.2 = 5520 to 4800 × 1.2 = 5760.
DEFAULT_TOTAL_TARGET: Final[int] = round(4800 * DEFAULT_OVERSAMPLE_FACTOR)
assert DEFAULT_TOTAL_TARGET == 5760
