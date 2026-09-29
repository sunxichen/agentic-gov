# P5-T4 R4 — owner-waived panel, derive-from-persist scan (2026-08-15)

Owner accepted `DRAFT_NOT_FROZEN` for R4 (same 96×2 collection). No re-collect. No E3.

## What ran

Phase4 detectors on the existing 192 persist dialogues:

- RPCR: `run_rpcr_verifier`
- instruction: Phase4 turn-level instruction-following
- persona: Phase4 `HeuristicPersonaJudge` only (empty / meta)
- termination: Phase4 premature-exit regex; topic-drift regex
- opening leak: existing verbatim detector

Derivation version: `p5_t4_r4_derive_phase4_v1`.
Output: `phase6/artifacts/plan030_p5_t4_r3r4_200_collect/r4_scan_enriched/`

## Automatic scan (non-vacuous)

| Family | ckpt720 | 0200 | Δ | p | paired fail |
|---|---:|---:|---:|---:|---|
| opening leak | 0/192 | 0/192 | — | — | no (auto hard stop not fired) |
| RPCR leak | 8/96 | 3/96 | −5.21pp | 0.992 | no |
| instruction failure | 12/96 | 6/96 | −6.25pp | 0.989 | no |
| persona inconsistency | 0/96 | 0/96 | 0 | 1.0 | **not semantically measured** |
| termination drift | 5/96 | 2/96 | −3.13pp | 0.938 | no |

after_delay early: 8. Counterfactual-suspect trajectories: 18.

`r3_r4_jra_clean` not written. E3 not authorized.

## Review still due

18 flagged tasks + 24 negative-control tasks = 42 tasks × 2 arms = **84 trajectories**.
Selection: `r4_scan_enriched/r4_review_selection.json`.
