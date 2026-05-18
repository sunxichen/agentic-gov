"""Phase 2 U14: StratifiedSampler and quota pre-check.

Public surface:

- :class:`SamplingPlan`         — plan dataclass with the 4 frozen inputs
- :func:`default_sampling_plan` — return the canonical PR-6f / M3 plan
- :class:`StratifiedSampler`    — three-path seed generator + coverage check
- :class:`PersonaPool`          — vulnerable / non-vulnerable sampler
- :class:`BoundarySampler`      — boundary-load sampler for pure-main path
- :class:`SeedCoverageReport`   — coverage pre-check report

Hard contracts (see phase2-engineering-implementation-plan.md U14):

  C-1  three-path budgets must not double-count; pure_main_target ≥ 0.
  C6   31 DC density buckets sum to 4800; coverage measured by concept_primary.
  H-1  pair contribution follows §6.2 exact 12-DC table (no residual bucket).
  M3   no non-DC keys in concept_source_map; adversarial flag → applicable
       concept allocation precise to 4 DCs (DC-01:15, DC-02:50, DC-03:45,
       DC-05:40).
  C3   contrast pair path goes through build_contrast_pair →
       build_task_from_seed → assert_minimal_pair_invariant (already
       implemented in the contrast pair generator).
  C7   boundary-loaded samples carry boundary_tags.
  C8   persona 9-dim sampling + vulnerable 25% target.
"""

from __future__ import annotations

from agentic_gov.sampler.plan import (
    SamplingPlan,
    default_sampling_plan,
    load_sampling_plan_yaml,
)
from agentic_gov.sampler.stratified import (
    BoundarySampler,
    PersonaPool,
    SeedCoverageError,
    SeedCoverageReport,
    StratifiedSampler,
    coverage_pre_check,
)

__all__ = [
    "BoundarySampler",
    "PersonaPool",
    "SamplingPlan",
    "SeedCoverageError",
    "SeedCoverageReport",
    "StratifiedSampler",
    "coverage_pre_check",
    "default_sampling_plan",
    "load_sampling_plan_yaml",
]
