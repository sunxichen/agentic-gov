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
}
DECISION_CONCEPT_IDS: Final[tuple[str, ...]] = tuple(DECISION_CONCEPT_DENSITY)
assert len(DECISION_CONCEPT_DENSITY) == 30
assert sum(DECISION_CONCEPT_DENSITY.values()) == 4600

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
    side
    for allowed_sides in BOUNDARY_ALLOWED_SIDES_BY_ID.values()
    for side in allowed_sides
)

CANONICAL_CATEGORICAL_BOUNDARY_CROSSED_SIDES_BY_ID: Final[
    dict[str, frozenset[str]]
] = {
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
