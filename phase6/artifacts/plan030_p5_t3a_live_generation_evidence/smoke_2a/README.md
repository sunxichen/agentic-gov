# 2a bounded smoke (archived evidence)

**THIS IS NOT THE PILOT POOL.** Bounded smoke test of the live provider path,
approved by the owner for stage 2a before full 2b generation.

- run_id: `p5t3a-live-v1-n2-f9559efb`
- scope: 2 targets only — `abq×Finish L1` + `abq×FWR L1` (target_specs)
- provider calls: 4 (<= 6 cap), 2,579 tokens, all RESPONSE, zero errors
- template-share gate RELAXED for this 2-target pool (see diversity_report.json:
  `template_share_threshold=1.0`); the full 180 pool (2b) enforces <=25% again
- discarded_hand_build_calls: 0 (no hand_build target selected in 2a)
- `data/` = task/membership/summary; `evidence/` = ledger, per-attempt files,
  live report, preflight, opening sources, diversity, families, recipes digest
- authoritative pilot artifacts for 2b live in the parent directory (this
  subdirectory must never be mistaken for them)
