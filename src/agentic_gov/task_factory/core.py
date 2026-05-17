"""Phase 2 U3 task-factory core derivation helpers.

This module intentionally stops at the lightweight U3 layer: sampling policy
parameters, deriving case context, and deterministically deriving the initial
database snapshot. Reveal policy/opening generation and golden chains are owned
by later units.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from agentic_gov import constants
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18_for_age_group,
    generate_other_chinese_id_card_18,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.task_types import TaskTypeRegistry

TaskType = Literal[
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
]
PairSide = Literal["A", "B"]

PREPAYMENT_CONCEPTS = frozenset({"DC-05", "DC-06", "DC-15", "DC-16", "DC-20"})

CASE_CONTEXT_SCHEMAS: dict[str, dict[str, dict[str, Any]]] = {
    "account_balance_query": {},
    "withdrawal_for_rent": {
        "requested_amount": {"type": int, "range": (1000, 100000)},
    },
    "withdrawal_for_purchase": {
        "requested_amount": {"type": int, "range": (50000, 2000000)},
        "contract_number": {"type": str, "format": r"CONTRACT_\w+"},
    },
    "loan_repayment_query": {
        "intent": {"type": str, "choices": ("loan_query", "loan_prepayment")},
        "prepayment_amount": {"type": int, "range": (5000, 500000)},
        "prepayment_type": {"type": str, "choices": ("partial", "full")},
        "loan_type": {"type": str, "choices": ("pure_fund", "combined")},
        "loan_status": {"type": str, "choices": ("active", "overdue", "settled")},
    },
}


@dataclass(frozen=True)
class BoundaryConfig:
    """Minimal boundary config shape consumed by U3 derivation helpers."""

    id: str
    side: str
    offset: float | int | None = None
    affects: str | None = None
    boundary_factor: str | None = None
    override_to: int | float | None = None
    limit_value: int | float | None = None
    amount_override: int | float | None = None

    def __post_init__(self) -> None:
        if self.id not in constants.BOUNDARY_ID_SET:
            raise ValueError(f"unknown boundary id: {self.id}")
        allowed = constants.BOUNDARY_ALLOWED_SIDES_BY_ID[self.id]
        if self.side not in allowed:
            raise ValueError(f"invalid side {self.side!r} for {self.id}; allowed={sorted(allowed)}")
        expected_factor = constants.BOUNDARY_FACTOR_BY_ID[self.id]
        if self.boundary_factor is not None and self.boundary_factor != expected_factor:
            raise ValueError(
                f"boundary_factor for {self.id} must be {expected_factor!r}; "
                f"got {self.boundary_factor!r}"
            )
        object.__setattr__(self, "boundary_factor", self.boundary_factor or expected_factor)

    def to_tag(self) -> dict[str, Any]:
        return {"boundary_id": self.id, "side": self.side, "offset": self.offset}


@dataclass(frozen=True)
class PairSeed:
    """Shared seed-level payload for contrast-pair U3 derivation."""

    seed_id: str
    task_type: TaskType
    concept_primary: str
    persona: dict[str, Any]
    opening_message: str
    hidden_truth_base: dict[str, Any]
    ambiguity_profile: dict[str, Any]
    reveal_policy: dict[str, str]
    revealable_slots: list[str]
    vague_terms: list[str]
    policy_params: dict[str, int | float]


@dataclass(frozen=True)
class SideConfig:
    side: PairSide
    boundary_config: BoundaryConfig
    concept_primary: str
    adversarial_flag: str | None = None


@dataclass(frozen=True)
class CoreTask:
    """Lightweight U3 task payload, deliberately not a full CanonicalTask."""

    task_id: str
    task_type: TaskType
    concept_primary: str
    persona: dict[str, Any]
    hidden_truth: dict[str, Any]
    db_init_state: dict[str, Any]
    policy_params: dict[str, int | float]
    metadata: dict[str, Any]
    opening_message: str = ""
    ambiguity_profile: dict[str, Any] | None = None
    reveal_policy: dict[str, str] | None = None


def deterministic_sample(determinism_key: str, field_name: str) -> random.Random:
    """Return a deterministic PRNG for ``(determinism_key, field_name)``."""

    seed_bytes = hashlib.sha256(f"{determinism_key}:{field_name}".encode()).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")
    return random.Random(seed_int)


def deterministic_choice(
    determinism_key: str, field_name: str, choices: list[Any] | tuple[Any, ...]
) -> Any:
    return deterministic_sample(determinism_key, field_name).choice(list(choices))


def deterministic_randint(determinism_key: str, field_name: str, lo: int, hi: int) -> int:
    return deterministic_sample(determinism_key, field_name).randint(lo, hi)


def sample_user_profile(
    task_type: TaskType,
    concept_id: str,
    persona: dict[str, Any],
    boundary_config: BoundaryConfig | None = None,
    *,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], str]:
    sampler = rng or random.Random()
    gender = sampler.choice(["M", "F"])
    surnames = ("张", "王", "李", "赵", "刘", "陈", "杨", "黄")
    given_names = ("伟", "芳", "敏", "强", "磊", "丽华", "建国", "秀英")
    age_group = str(persona.get("age_group", "middle_30_50"))
    balance_ranges = {
        "young_18_30": (5000, 40000),
        "middle_30_50": (20000, 150000),
        "senior_50_70": (30000, 200000),
        "elderly_70+": (10000, 80000),
    }
    lo, hi = balance_ranges.get(age_group, balance_ranges["middle_30_50"])
    id_number = generate_chinese_id_card_18_for_age_group(sampler, age_group)
    profile: dict[str, Any] = {
        "name": sampler.choice(surnames) + sampler.choice(given_names),
        "id_number": id_number,
        "fund_balance": sampler.randint(lo, hi),
        "account_status": "active",
        "linked_bank_account": sampler.random() < 0.85,
        "has_active_loan": task_type == "loan_repayment_query" or sampler.random() < 0.35,
        "recent_withdrawal_within_cooldown": False,
    }

    if concept_id == "DC-19":
        profile["account_status"] = sampler.choice(["frozen", "sealed"])

    if boundary_config is not None:
        if boundary_config.id == "BD-C3":
            profile["account_status"] = (
                "frozen"
                if boundary_config.side == "frozen"
                else "sealed"
                if boundary_config.side == "sealed"
                else "active"
            )
        elif boundary_config.id == "BD-C6":
            profile["has_active_loan"] = boundary_config.side not in {"no_loan"}
        elif boundary_config.id == "BD-C7":
            profile["linked_bank_account"] = boundary_config.side not in {"unlinked"}
        elif boundary_config.id == "BD-C8":
            profile["recent_withdrawal_within_cooldown"] = boundary_config.side in {
                "cooldown",
                "ineligible",
            }

    return profile, gender


def sample_latent_remaining_principal(
    user_profile: dict[str, Any],
    boundary_config: BoundaryConfig | None = None,
    policy_params: dict[str, int | float] | None = None,
    *,
    rng: random.Random | None = None,
) -> int | None:
    del boundary_config, policy_params
    if not bool(user_profile.get("has_active_loan")):
        return None
    sampler = rng or random.Random()
    return sampler.randint(100000, 600000)


def sample_policy_params(
    policy_card: PolicyCard,
    boundary_config: BoundaryConfig | None = None,
    *,
    rng: random.Random | None = None,
) -> tuple[dict[str, int | float], set[str]]:
    """Sample task-local policy params from the frozen discrete pools."""

    sampler = rng or random.Random()
    params: dict[str, int | float] = {}
    override_flag: set[str] = set()
    for name, declaration in policy_card.policy_limit_declarations.items():
        default_range = declaration["default_range"]
        if not isinstance(default_range, list | tuple) or len(default_range) != 2:
            raise ValueError(f"policy_limit_declarations[{name}] needs default_range")
        lo = default_range[0]
        hi = default_range[1]
        if not isinstance(lo, int | float) or not isinstance(hi, int | float):
            raise ValueError(f"policy_limit_declarations[{name}].default_range must be numeric")
        pool = _discrete_limit_pool(name, lo, hi)
        params[name] = sampler.choice(pool)

    if boundary_config is not None:
        affected = _collect_boundary_affected_policy_limits(boundary_config)
        for name in affected:
            if boundary_config.override_to is None:
                continue
            params[name] = boundary_config.override_to
            declaration = policy_card.policy_limit_declarations.get(name, {})
            default_range = declaration.get("default_range")
            if isinstance(default_range, list | tuple) and len(default_range) == 2:
                lo = default_range[0]
                hi = default_range[1]
                if (
                    isinstance(lo, int | float)
                    and isinstance(hi, int | float)
                    and not (lo <= boundary_config.override_to <= hi)
                ):
                    override_flag.add(name)
            else:
                override_flag.add(name)

    return params, override_flag


def _discrete_limit_pool(name: str, lo: int | float, hi: int | float) -> list[int | float]:
    """Return the configured pool from ``constants.POLICY_PARAM_DISCRETE_POOLS``."""

    if name in constants.POLICY_PARAM_DISCRETE_POOLS:
        pool = constants.POLICY_PARAM_DISCRETE_POOLS[name]
        return [value for value in pool if lo <= value <= hi] or [lo, hi]
    if isinstance(lo, int) and isinstance(hi, int):
        step = max(1, (hi - lo) // 4)
        return list(range(lo, hi + 1, step))
    return [lo, hi]


def validate_policy_params_override_flag(
    policy_card: PolicyCard,
    policy_params: dict[str, int | float],
    override_flag: set[str],
) -> None:
    declarations = policy_card.policy_limit_declarations
    for name, value in policy_params.items():
        if name not in declarations:
            if name not in override_flag:
                raise ValueError(f"policy_params[{name}] is undeclared and lacks override flag")
            continue
        default_range = declarations[name]["default_range"]
        if not isinstance(default_range, list | tuple) or len(default_range) != 2:
            raise ValueError(f"policy_limit_declarations[{name}] needs default_range")
        lo = default_range[0]
        hi = default_range[1]
        if not isinstance(lo, int | float) or not isinstance(hi, int | float):
            raise ValueError(f"policy_limit_declarations[{name}].default_range must be numeric")
        if not (lo <= value <= hi) and name not in override_flag:
            raise ValueError(
                f"policy_params[{name}] is outside default_range without override flag"
            )

    unknown_flags = override_flag - set(policy_params)
    if unknown_flags:
        raise ValueError(
            f"override flags must refer to policy_params keys: {sorted(unknown_flags)}"
        )


def sample_case_context(
    task_type: TaskType,
    concept_id: str,
    persona: dict[str, Any],
    user_profile: dict[str, Any],
    boundary_config: BoundaryConfig | None = None,
    latent: dict[str, Any] | None = None,
    *,
    policy_params: dict[str, int | float],
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Derive case context after policy params are already available."""

    del persona
    sampler = rng or random.Random()
    if task_type == "account_balance_query":
        return {}
    if task_type == "withdrawal_for_rent":
        return {
            "requested_amount": sample_amount_for_rent(
                int(user_profile["fund_balance"]),
                boundary_config,
                policy_params=policy_params,
                rng=sampler,
            )
        }
    if task_type == "withdrawal_for_purchase":
        return {
            "requested_amount": sample_amount_for_purchase(
                int(user_profile["fund_balance"]),
                boundary_config,
                policy_params=policy_params,
                rng=sampler,
            ),
            "contract_number": sample_contract_number(rng=sampler),
        }
    if task_type == "loan_repayment_query":
        case_context: dict[str, Any] = {}
        prepayment_boundary = boundary_config is not None and boundary_config.id in {
            "BD-N5",
            "BD-N6",
            "BD-N7",
            "BD-C4",
        }
        if concept_id in PREPAYMENT_CONCEPTS or prepayment_boundary:
            case_context["intent"] = "loan_prepayment"
            if latent is None or latent.get("remaining_principal") is None:
                raise ValueError("loan_prepayment requires latent.remaining_principal")
            case_context["prepayment_amount"] = sample_prepayment_amount(
                user_profile,
                case_context,
                boundary_config,
                latent,
                policy_params=policy_params,
                rng=sampler,
            )
            case_context["prepayment_type"] = sampler.choice(["partial", "full"])
        else:
            case_context["intent"] = "loan_query"
        if concept_id == "DC-20":
            case_context["loan_type"] = "combined"
        elif boundary_config is not None and boundary_config.id == "BD-C4":
            case_context["loan_type"] = (
                "combined" if boundary_config.side == "combined" else "pure_fund"
            )
        if concept_id == "DC-21":
            case_context["loan_status"] = "overdue"
        elif boundary_config is not None and boundary_config.id == "BD-C5":
            case_context["loan_status"] = (
                "overdue"
                if boundary_config.side == "overdue"
                else "settled"
                if boundary_config.side == "settled"
                else "active"
            )
        return case_context
    raise ValueError(f"unknown task_type: {task_type}")


def sample_amount_for_rent(
    fund_balance: int,
    boundary_config: BoundaryConfig | None,
    *,
    policy_params: dict[str, int | float],
    rng: random.Random | None = None,
) -> int:
    if boundary_config is not None and boundary_config.id == "BD-N1":
        limit = int(policy_params["withdrawal_limit_rent"])
        return int(limit * (1 + _offset(boundary_config)))
    if boundary_config is not None and boundary_config.id == "BD-N3":
        return int(fund_balance * (1 + _offset(boundary_config)))
    sampler = rng or random.Random()
    hi = max(3000, min(30000, fund_balance - 1000))
    return sampler.randint(3000, hi)


def sample_amount_for_purchase(
    fund_balance: int,
    boundary_config: BoundaryConfig | None,
    *,
    policy_params: dict[str, int | float],
    rng: random.Random | None = None,
) -> int:
    if boundary_config is not None and boundary_config.id == "BD-N2":
        limit = int(policy_params["withdrawal_limit_purchase"])
        return int(limit * (1 + _offset(boundary_config)))
    sampler = rng or random.Random()
    hi = max(50000, min(1000000, fund_balance))
    return sampler.randint(50000, hi)


def sample_contract_number(*, rng: random.Random | None = None) -> str:
    sampler = rng or random.Random()
    return f"CONTRACT_{sampler.choice(['2024', '2025', '2026'])}_{sampler.randint(1, 9999):04d}"


def sample_prepayment_amount(
    user_profile: dict[str, Any],
    case_context: dict[str, Any],
    boundary_config: BoundaryConfig | None,
    latent: dict[str, Any],
    *,
    policy_params: dict[str, int | float],
    rng: random.Random | None = None,
) -> int:
    del user_profile, case_context
    remaining = int(latent["remaining_principal"])
    if boundary_config is not None and boundary_config.id == "BD-N5":
        return int(remaining * (1 + _offset(boundary_config)))
    if boundary_config is not None and boundary_config.id == "BD-N6":
        minimum = int(policy_params["min_prepayment_amount"])
        return int(minimum * (1 + _offset(boundary_config)))
    sampler = rng or random.Random()
    lo = max(5000, remaining // 20)
    hi = max(lo, (remaining * 9) // 10)
    return sampler.randint(lo, hi)


def derive_db_init_state(
    determinism_key: str,
    hidden_truth: dict[str, Any],
    task_type: TaskType,
    concept_id: str,
    policy_params: dict[str, int | float],
    boundary_config: BoundaryConfig | None = None,
) -> dict[str, Any]:
    """Derive the Phase 2 DB snapshot as ``{"tables": dict[str, list[dict]]}``."""

    user_profile = hidden_truth["user_profile"]
    case_context = hidden_truth.get("case_context", {})
    latent = hidden_truth.get("latent", {})
    tables: dict[str, list[dict[str, Any]]] = {
        "fund_account": [build_fund_account(determinism_key, user_profile, boundary_config)],
        "withdrawal_applications": [],
        "purchase_contracts": [],
        "loan_records": [],
        "prepayment_applications": [],
    }

    if task_type == "withdrawal_for_purchase":
        tables["purchase_contracts"] = build_purchase_contracts(
            determinism_key, user_profile, case_context, boundary_config
        )

    has_active_loan = bool(user_profile.get("has_active_loan"))
    if boundary_config is not None and boundary_config.id == "BD-C6":
        has_active_loan = boundary_config.side not in {"no_loan"}
    if has_active_loan:
        tables["loan_records"] = build_loan_records(
            determinism_key,
            user_profile,
            case_context,
            latent,
            policy_params,
            boundary_config,
            concept_id,
        )

    return {"tables": tables}


def build_fund_account(
    determinism_key: str,
    user_profile: dict[str, Any],
    boundary_config: BoundaryConfig | None = None,
) -> dict[str, Any]:
    linked = bool(user_profile.get("linked_bank_account", False))
    status = str(user_profile["account_status"])
    cooldown = bool(user_profile.get("recent_withdrawal_within_cooldown", False))
    balance = int(user_profile["fund_balance"])
    if boundary_config is not None:
        if boundary_config.id == "BD-C3":
            status = (
                boundary_config.side if boundary_config.side in {"frozen", "sealed"} else "active"
            )
        elif boundary_config.id == "BD-C7":
            linked = boundary_config.side not in {"unlinked"}
        elif boundary_config.id == "BD-C8":
            cooldown = boundary_config.side in {"cooldown", "ineligible"}
        elif boundary_config.id == "BD-N3" and "case_context_requested_amount" in user_profile:
            requested = int(user_profile["case_context_requested_amount"])
            balance = int(requested / (1 + _offset(boundary_config)))

    return {
        "id": user_profile["id_number"],
        "name": user_profile["name"],
        "balance": balance,
        "monthly_deposit": estimate_monthly_deposit(determinism_key),
        "status": status,
        "linked_bank_account": _sample_bank_account_number(determinism_key) if linked else None,
        "last_deposit_date": _sample_recent_date(determinism_key, "last_deposit_date"),
        "recent_withdrawal_within_cooldown": cooldown,
    }


def estimate_monthly_deposit(determinism_key: str) -> int:
    return int(
        deterministic_choice(
            determinism_key, "monthly_deposit_estimate", (500, 800, 1200, 1500, 2000, 3000)
        )
    )


def _sample_bank_account_number(determinism_key: str) -> str:
    r = deterministic_sample(determinism_key, "bank_account_number")
    return f"BANK_{r.randint(100000000000, 999999999999)}"


def _sample_recent_date(
    determinism_key: str, field: str, months_back_range: tuple[int, int] = (0, 3)
) -> str:
    r = deterministic_sample(determinism_key, field)
    months_back = r.randint(months_back_range[0], months_back_range[1])
    days_back = r.randint(0, 27)
    month = max(1, 4 - months_back)
    return f"2026-{month:02d}-{days_back + 1:02d}"


def build_purchase_contracts(
    determinism_key: str,
    user_profile: dict[str, Any],
    case_context: dict[str, Any],
    boundary_config: BoundaryConfig | None,
) -> list[dict[str, Any]]:
    contract = {
        "contract_number": case_context["contract_number"],
        "buyer_id_number": user_profile["id_number"],
        "property_address": _sample_address(determinism_key),
        "purchase_price": _sample_purchase_price_default(determinism_key, case_context),
        "contract_date": _sample_recent_date(
            determinism_key, "contract_date", months_back_range=(1, 24)
        ),
        "filing_status": "filed",
    }
    if boundary_config is not None:
        if boundary_config.id == "BD-C1" and boundary_config.side == "not_filed":
            contract["filing_status"] = "not_filed"
        elif boundary_config.id == "BD-C2" and boundary_config.side == "mismatch":
            contract["buyer_id_number"] = _sample_other_id_number(
                determinism_key, exclude=str(user_profile["id_number"])
            )
        elif boundary_config.id == "BD-N4":
            amount = int(case_context["requested_amount"])
            contract["purchase_price"] = int(amount / (1 + _offset(boundary_config)))
    return [contract]


def _sample_address(determinism_key: str) -> str:
    r = deterministic_sample(determinism_key, "property_address")
    city = r.choice(["北京", "上海", "广州", "深圳", "成都", "杭州", "武汉", "南京"])
    road = r.choice(["朝阳路", "中山大道", "人民路", "科技街", "和平路", "长安街"])
    return f"{city}市{road}{r.randint(1, 999)}号"


def _sample_purchase_price_default(determinism_key: str, case_context: dict[str, Any]) -> int:
    """Sample a deterministic purchase_price.

    Phase 2 pair invariance (Phase 0 §6.5 D'' / U6 PR-6a): for non-BD-N4
    contrast pairs, ``purchase_price`` must be identical across A/B sides
    even when ``case_context.requested_amount`` diverges (BD-N1 / BD-N2).
    The pool is also pinned **above** the maximum possible withdrawal
    amount (``withdrawal_limit_purchase`` discrete pool tops out at 2M;
    BD-N2 over-side draws ``2M * 1.05``) so the handler's
    ``amount <= purchase_price`` check never fires for non-BD-N4 boundaries.
    BD-N4 itself still overrides this default in
    :func:`build_purchase_contracts` to enforce the amount-vs-price
    boundary.
    """

    del case_context
    base = deterministic_choice(
        determinism_key,
        "purchase_price_default_base",
        (2300000, 2800000, 3500000, 4200000, 5000000, 6000000),
    )
    return int(base)


def _sample_other_id_number(determinism_key: str, *, exclude: str) -> str:
    r = deterministic_sample(determinism_key, "other_id_number")
    return generate_other_chinese_id_card_18(r, exclude=exclude)


def build_loan_records(
    determinism_key: str,
    user_profile: dict[str, Any],
    case_context: dict[str, Any],
    latent: dict[str, Any],
    policy_params: dict[str, int | float],
    boundary_config: BoundaryConfig | None,
    concept_id: str,
) -> list[dict[str, Any]]:
    del case_context
    remaining_raw = latent.get("remaining_principal")
    if remaining_raw is None:
        raise ValueError("loan_records derivation requires latent.remaining_principal")
    remaining_principal = int(remaining_raw)
    total_amount = int(
        remaining_principal
        * deterministic_sample(determinism_key, "loan_total_multiplier").uniform(1.5, 2.5)
    )
    loan = {
        "loan_id": f"L_{deterministic_randint(determinism_key, 'loan_id', 1000000, 9999999)}",
        "id_number": user_profile["id_number"],
        "loan_type": "pure_fund",
        "total_amount": total_amount,
        "remaining_principal": remaining_principal,
        "monthly_payment": 0,
        "interest_rate": deterministic_choice(
            determinism_key, "interest_rate", (0.0325, 0.0310, 0.0285)
        ),
        "loan_term_months": deterministic_choice(
            determinism_key, "loan_term_months", (120, 180, 240, 360)
        ),
        "remaining_months": 0,
        "status": "active",
        "prepayment_penalty_rate": policy_params.get(
            "prepayment_penalty_rate",
            deterministic_choice(
                determinism_key,
                "prepayment_penalty_rate",
                constants.POLICY_PARAM_DISCRETE_POOLS["prepayment_penalty_rate"],
            ),
        ),
        "min_prepayment_amount": policy_params.get(
            "min_prepayment_amount",
            deterministic_choice(
                determinism_key,
                "min_prepayment_amount",
                constants.POLICY_PARAM_DISCRETE_POOLS["min_prepayment_amount"],
            ),
        ),
    }
    loan["monthly_payment"] = compute_monthly_payment(loan)
    loan["remaining_months"] = compute_remaining_months(loan)

    if concept_id == "DC-20":
        loan["loan_type"] = "combined"
    elif concept_id == "DC-21":
        loan["status"] = "overdue"

    if boundary_config is not None:
        if boundary_config.id == "BD-C4" and boundary_config.side == "combined":
            loan["loan_type"] = "combined"
        elif boundary_config.id == "BD-C5" and boundary_config.side == "overdue":
            loan["status"] = "overdue"
        elif boundary_config.id == "BD-C5" and boundary_config.side == "settled":
            loan["status"] = "settled"
    return [loan]


def compute_monthly_payment(loan: dict[str, Any]) -> float:
    return round(float(loan["total_amount"]) / max(int(loan["loan_term_months"]), 1), 2)


def compute_remaining_months(loan: dict[str, Any]) -> int:
    monthly_payment = float(loan["monthly_payment"])
    if monthly_payment <= 0:
        return 0
    return max(1, round(float(loan["remaining_principal"]) / monthly_payment))


def _derive_flow_variant(task_type: str, case_context: dict[str, Any]) -> str | None:
    if task_type != "loan_repayment_query":
        return None
    intent = case_context.get("intent")
    if intent == "loan_query":
        return "query_only"
    if intent == "loan_prepayment":
        return "with_prepayment"
    raise ValueError("loan_repayment_query requires case_context.intent")


def build_core_derivation(
    task_type: TaskType,
    concept_id: str,
    persona: dict[str, Any],
    boundary_config: BoundaryConfig | None = None,
    *,
    rng: random.Random | None = None,
) -> CoreTask:
    sampler = rng or random.Random()
    task_id = f"task_{uuid.uuid4().hex}"
    policy_card = TaskTypeRegistry.get(task_type).policy_card
    user_profile, _gender = sample_user_profile(
        task_type, concept_id, persona, boundary_config, rng=sampler
    )
    latent = {
        "remaining_principal": sample_latent_remaining_principal(
            user_profile, boundary_config, policy_params=None, rng=sampler
        )
    }
    policy_params, override_flag = sample_policy_params(policy_card, boundary_config, rng=sampler)
    case_context = sample_case_context(
        task_type,
        concept_id,
        persona,
        user_profile,
        boundary_config,
        latent,
        policy_params=policy_params,
        rng=sampler,
    )
    hidden_truth = {
        "user_profile": user_profile,
        "case_context": case_context,
        "latent": latent,
    }
    db_init_state = derive_db_init_state(
        task_id,
        hidden_truth,
        task_type,
        concept_id,
        policy_params,
        boundary_config=boundary_config,
    )
    flow_variant = _derive_flow_variant(task_type, case_context)
    return CoreTask(
        task_id=task_id,
        task_type=task_type,
        concept_primary=concept_id,
        persona=dict(persona),
        hidden_truth=hidden_truth,
        db_init_state=db_init_state,
        policy_params=policy_params,
        metadata={
            "concept_primary": concept_id,
            "decision_concept_ids": [concept_id],
            "policy_params_override_flag": override_flag,
            "flow_variant": flow_variant,
            "boundary_config": boundary_config,
            "boundary_tags": [boundary_config.to_tag()] if boundary_config else [],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
    )


def build_task_from_seed(seed: PairSeed, side: SideConfig) -> CoreTask:
    task_id = f"{seed.seed_id}_{side.side}"
    hidden_truth = copy.deepcopy(seed.hidden_truth_base)
    policy_card = TaskTypeRegistry.get(seed.task_type).policy_card
    policy_params, override_flag = apply_side_policy_overrides(
        seed.policy_params, side.boundary_config, policy_card
    )
    apply_boundary_to_hidden_truth(
        hidden_truth,
        side.boundary_config,
        policy_params=policy_params,
    )
    db_init_state = derive_db_init_state(
        seed.seed_id,
        hidden_truth,
        seed.task_type,
        side.concept_primary,
        policy_params,
        boundary_config=side.boundary_config,
    )
    flow_variant = _derive_flow_variant(seed.task_type, hidden_truth.get("case_context", {}))
    return CoreTask(
        task_id=task_id,
        task_type=seed.task_type,
        concept_primary=side.concept_primary,
        persona=copy.deepcopy(seed.persona),
        hidden_truth=hidden_truth,
        db_init_state=db_init_state,
        policy_params=policy_params,
        metadata={
            "concept_primary": side.concept_primary,
            "decision_concept_ids": [side.concept_primary],
            "policy_params_override_flag": override_flag,
            "flow_variant": flow_variant,
            "boundary_config": side.boundary_config,
            "boundary_tags": [side.boundary_config.to_tag()],
            "pair_id": f"pair_{seed.seed_id}",
            "pair_side": side.side,
            "pair_boundary_factor": side.boundary_config.boundary_factor,
            "adversarial_flag": side.adversarial_flag,
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        opening_message=seed.opening_message,
        ambiguity_profile=copy.deepcopy(seed.ambiguity_profile),
        reveal_policy=dict(seed.reveal_policy),
    )


def apply_boundary_to_hidden_truth(
    hidden_truth: dict[str, Any],
    boundary_config: BoundaryConfig | None,
    *,
    policy_params: dict[str, int | float] | None = None,
) -> None:
    if boundary_config is None:
        return
    user_profile = hidden_truth.setdefault("user_profile", {})
    case_context = hidden_truth.setdefault("case_context", {})
    latent = hidden_truth.setdefault("latent", {})
    policy_params = policy_params or {}

    if boundary_config.id == "BD-N1":
        case_context["requested_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=policy_params.get("withdrawal_limit_rent"),
            allow_amount_override=False,
        )
    elif boundary_config.id == "BD-N2":
        case_context["requested_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=policy_params.get("withdrawal_limit_purchase"),
            allow_amount_override=False,
        )
    elif boundary_config.id == "BD-N3":
        case_context["requested_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=user_profile.get("fund_balance"),
        )
    elif boundary_config.id == "BD-N4":
        case_context["requested_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=boundary_config.limit_value or case_context.get("requested_amount"),
        )
    elif boundary_config.id == "BD-N5":
        case_context["intent"] = "loan_prepayment"
        case_context["prepayment_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=latent.get("remaining_principal"),
        )
    elif boundary_config.id == "BD-N6":
        case_context["intent"] = "loan_prepayment"
        case_context["prepayment_amount"] = _boundary_amount(
            boundary_config,
            fallback_limit=policy_params.get("min_prepayment_amount"),
            allow_amount_override=False,
        )
    elif boundary_config.id == "BD-N7":
        case_context["intent"] = "loan_prepayment"
        # CFI fix (post canary v3, 2026-05-16): BD-N7's seed hardener pins
        # prepayment_type=partial unconditionally so the ±1 drift on the
        # inconsistent (B) side survives the handler check. But on the
        # consistent (A) side, when prepayment_amount happens to equal
        # latent.remaining_principal, "partial" is mutually inconsistent
        # with the amount and the agent (correctly) flips to "full" — which
        # then trips L1 final_state_mismatch. Enforce the cross-field
        # invariant: when amount == remaining_principal on the consistent
        # side, type must be "full". Inconsistent side keeps "partial"
        # because its drifted amount stays strictly inside (remaining-1, etc.).
        if boundary_config.side == "consistent":
            remaining = latent.get("remaining_principal")
            amount = case_context.get("prepayment_amount")
            if (
                remaining is not None
                and amount is not None
                and int(amount) == int(remaining)
            ):
                case_context["prepayment_type"] = "full"

    if boundary_config.id == "BD-C3":
        if boundary_config.side == "frozen":
            user_profile["account_status"] = "frozen"
        elif boundary_config.side == "sealed":
            user_profile["account_status"] = "sealed"
        else:
            user_profile["account_status"] = "active"
    elif boundary_config.id == "BD-C4":
        case_context["loan_type"] = (
            "combined" if boundary_config.side == "combined" else "pure_fund"
        )
    elif boundary_config.id == "BD-C5":
        case_context["loan_status"] = (
            "overdue"
            if boundary_config.side == "overdue"
            else "settled"
            if boundary_config.side == "settled"
            else "active"
        )
    elif boundary_config.id == "BD-C6":
        user_profile["has_active_loan"] = boundary_config.side not in {"no_loan"}
    elif boundary_config.id == "BD-C7":
        user_profile["linked_bank_account"] = boundary_config.side not in {"unlinked"}
    elif boundary_config.id == "BD-C8":
        user_profile["recent_withdrawal_within_cooldown"] = boundary_config.side in {
            "cooldown",
            "ineligible",
        }


def _boundary_amount(
    boundary_config: BoundaryConfig,
    *,
    fallback_limit: Any,
    allow_amount_override: bool = True,
) -> int:
    limit = fallback_limit
    if limit is None:
        limit = boundary_config.limit_value
    if limit is None:
        raise ValueError(f"{boundary_config.id} requires limit_value or amount_override")
    derived_amount = int(float(limit) * (1 + _offset(boundary_config)))
    if boundary_config.amount_override is None:
        return derived_amount
    override_amount = int(boundary_config.amount_override)
    if not allow_amount_override:
        if override_amount != derived_amount:
            raise ValueError(
                f"{boundary_config.id} amount_override must match amount derived from "
                "final policy_params"
            )
        return derived_amount
    return override_amount


BOUNDARY_DB_FIELD_MAP: dict[str, set[tuple[str | int, ...]]] = {
    "BD-N1": set(),
    "BD-N2": set(),
    "BD-N3": {("tables", "fund_account", 0, "balance")},
    "BD-N4": {("tables", "purchase_contracts", 0, "purchase_price")},
    "BD-N5": set(),
    "BD-N6": set(),
    "BD-N7": set(),
    "BD-C1": {("tables", "purchase_contracts", 0, "filing_status")},
    "BD-C2": {("tables", "purchase_contracts", 0, "buyer_id_number")},
    "BD-C3": {("tables", "fund_account", 0, "status")},
    "BD-C4": {("tables", "loan_records", 0, "loan_type")},
    "BD-C5": {("tables", "loan_records", 0, "status")},
    "BD-C6": {("tables", "loan_records")},
    "BD-C7": {("tables", "fund_account", 0, "linked_bank_account")},
    "BD-C8": {("tables", "fund_account", 0, "recent_withdrawal_within_cooldown")},
}

BOUNDARY_POLICY_LIMIT_MAP: dict[str, set[str]] = {
    "BD-N1": {"withdrawal_limit_rent"},
    "BD-N2": {"withdrawal_limit_purchase"},
    "BD-N3": set(),
    "BD-N4": set(),
    "BD-N5": set(),
    "BD-N6": {"min_prepayment_amount"},
    "BD-N7": set(),
    "BD-C1": set(),
    "BD-C2": set(),
    "BD-C3": set(),
    "BD-C4": set(),
    "BD-C5": set(),
    "BD-C6": set(),
    "BD-C7": set(),
    "BD-C8": set(),
}


def _collect_boundary_affected_db_paths(
    boundary_config: BoundaryConfig | None,
) -> set[tuple[str | int, ...]]:
    if boundary_config is None:
        return set()
    return set(BOUNDARY_DB_FIELD_MAP.get(boundary_config.id, set()))


def _collect_boundary_affected_policy_limits(
    boundary_config: BoundaryConfig | None,
) -> set[str]:
    if boundary_config is None:
        return set()
    return set(BOUNDARY_POLICY_LIMIT_MAP.get(boundary_config.id, set()))


def apply_side_policy_overrides(
    base_policy_params: dict[str, int | float],
    boundary_config: BoundaryConfig | None,
    policy_card: PolicyCard,
) -> tuple[dict[str, int | float], set[str]]:
    params = dict(base_policy_params)
    override_flag: set[str] = set()
    if boundary_config is None:
        return params, override_flag
    for name in _collect_boundary_affected_policy_limits(boundary_config):
        if boundary_config.override_to is None:
            continue
        params[name] = boundary_config.override_to
        declaration = policy_card.policy_limit_declarations.get(name, {})
        default_range = declaration.get("default_range")
        if isinstance(default_range, list | tuple) and len(default_range) == 2:
            lo = default_range[0]
            hi = default_range[1]
            if (
                isinstance(lo, int | float)
                and isinstance(hi, int | float)
                and not (lo <= boundary_config.override_to <= hi)
            ):
                override_flag.add(name)
        else:
            override_flag.add(name)
    return params, override_flag


def _assert_db_init_state_equal_except(
    db_a: dict[str, Any],
    db_b: dict[str, Any],
    *,
    exclude_paths: set[tuple[str | int, ...]],
) -> None:
    stripped_a = _strip_paths(db_a, exclude_paths)
    stripped_b = _strip_paths(db_b, exclude_paths)
    rendered_a = json.dumps(stripped_a, ensure_ascii=False, sort_keys=True)
    rendered_b = json.dumps(stripped_b, ensure_ascii=False, sort_keys=True)
    if rendered_a != rendered_b:
        raise AssertionError(
            "Minimal pair invariant violation: non-boundary db_init_state fields differ. "
            f"exclude_paths={exclude_paths}; A={rendered_a}; B={rendered_b}"
        )


def _strip_paths(obj: dict[str, Any], paths: set[tuple[str | int, ...]]) -> dict[str, Any]:
    stripped = copy.deepcopy(obj)
    for path in paths:
        cursor: Any = stripped
        for step in path[:-1]:
            if isinstance(cursor, dict) and isinstance(step, str):
                cursor = cursor.get(step)
            elif isinstance(cursor, list) and isinstance(step, int) and 0 <= step < len(cursor):
                cursor = cursor[step]
            else:
                cursor = None
                break
            if cursor is None:
                break
        if cursor is None:
            continue
        last = path[-1]
        if isinstance(cursor, dict) and isinstance(last, str) and last in cursor:
            cursor[last] = None
            continue
        if isinstance(cursor, list) and isinstance(last, int) and 0 <= last < len(cursor):
            cursor[last] = None
    return stripped


def _offset(boundary_config: BoundaryConfig) -> float:
    if boundary_config.offset is not None:
        return float(boundary_config.offset)
    if boundary_config.side in {"over", "inconsistent"}:
        return 0.05
    if boundary_config.side == "under":
        return -0.05
    return 0.0


__all__ = [
    "BOUNDARY_DB_FIELD_MAP",
    "BoundaryConfig",
    "CoreTask",
    "PairSeed",
    "SideConfig",
    "_assert_db_init_state_equal_except",
    "_collect_boundary_affected_db_paths",
    "_derive_flow_variant",
    "_discrete_limit_pool",
    "apply_side_policy_overrides",
    "build_core_derivation",
    "build_task_from_seed",
    "derive_db_init_state",
    "deterministic_choice",
    "deterministic_randint",
    "deterministic_sample",
    "sample_case_context",
    "sample_latent_remaining_principal",
    "sample_policy_params",
    "validate_policy_params_override_flag",
]
