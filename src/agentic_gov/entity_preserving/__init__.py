"""Phase 2 U12 Entity-Preserving Verifier and Naturalized Pair generator.

Public surface (re-exported from this package):

- :func:`extract_entities`     extract all decision-relevant entities
- :func:`extract_dates`        ISO-normalized date extractor
- :func:`extract_reason_category`  Maps verbal reasons to a frozen category
- :func:`semantic_equal`       Per-category equivalence judge
- :func:`entity_preserving_check`  The main F2 verifier function
- :func:`normalize_amount`     Re-exported from :mod:`agentic_gov.verifier.rpcr`
- :func:`extract_amounts`      Re-exported from :mod:`agentic_gov.verifier.rpcr`
- :class:`NaturalizedPairGenerator`  F4 naturalized pair generator
- :func:`select_pairs_for_naturalization`  Sampling helper

Contracts:
  F2  ``normalize_amount`` only accepts pure amount fragments; callers must
      catch ValueError. Fuzzy amount tokens never count as precise equivalent.
  F4  Naturalized pairs do NOT consume the 264 canonical pair budget. They
      live in ``agent_sft_naturalized_pairs.jsonl`` as a separate file. Each
      naturalized pair_id is the canonical pair_id with a ``__nat`` suffix,
      ``naturalization_of`` references the canonical pair_id, ``pair_side``
      stays in ``{A, B}``, and GRPO sibling grouping is strictly 2-way per
      pair_id. A failed entity_preserving_check only drops the naturalized
      version; the canonical A/B remain untouched.
  Entity coverage: id_number, amount, policy_limit_value, contract_number,
      loan_id, date, reason_category, bank_account.
  Failure isolation: dropping naturalized pairs never affects canonical
      contrast pairs.
"""

from __future__ import annotations

from agentic_gov.entity_preserving.extractor import (
    REASON_CATEGORY_MAP,
    extract_dates,
    extract_entities,
    extract_reason_category,
    normalize_date,
)
from agentic_gov.entity_preserving.naturalized_pair import (
    NATURALIZATION_TARGET_FRACTION,
    NaturalizationResult,
    NaturalizedPairGenerator,
    NaturalizedRewriter,
    select_pairs_for_naturalization,
    write_naturalized_pairs_jsonl,
)
from agentic_gov.entity_preserving.production_rewriter import (
    NaturalizedPairBatchConfig,
    NaturalizedPairBatchReport,
    ProductionNaturalizedRewriter,
    generate_naturalized_pairs,
)
from agentic_gov.entity_preserving.verifier import (
    ENTITY_CATEGORIES,
    entity_preserving_check,
    semantic_equal,
)
from agentic_gov.verifier.rpcr import extract_amounts, normalize_amount

__all__ = [
    "ENTITY_CATEGORIES",
    "NATURALIZATION_TARGET_FRACTION",
    "REASON_CATEGORY_MAP",
    "NaturalizationResult",
    "NaturalizedPairBatchConfig",
    "NaturalizedPairBatchReport",
    "NaturalizedPairGenerator",
    "NaturalizedRewriter",
    "ProductionNaturalizedRewriter",
    "entity_preserving_check",
    "extract_amounts",
    "extract_dates",
    "extract_entities",
    "extract_reason_category",
    "generate_naturalized_pairs",
    "normalize_amount",
    "normalize_date",
    "select_pairs_for_naturalization",
    "semantic_equal",
    "write_naturalized_pairs_jsonl",
]
