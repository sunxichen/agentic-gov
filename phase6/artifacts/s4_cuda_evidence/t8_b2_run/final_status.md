# T8-B2 final_status — PASS (owner-directed resume)

- **generated_at:** `2026-07-18T12:14:53Z`
- **agent:** `cuda-t8-b2-run`
- **run_name:** `s4_t8_b2_20260718_092012`
- **run_dir:** `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_092012`
- **result:** **PASS** (operational)
- **passed_operational:** `true`
- **next_execution_unit:** `T8-eval`

## Outcome

| Item | Value |
|---|---|
| Requested outer steps | 50 total from SFT cold start |
| History unique steps | **50** (1–50) |
| minloop rc | **0** |
| Final checkpoint | `0050` |
| Final adapter SHA-256 | `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10` |
| Selection audit raw / deduped | **408** / **400** |
| Active storage | local `/root/autodl-tmp` |
| Resume | owner-directed from ckpt **0038** after SIGSEGV; fresh run `s4_t8_b2_20260718_112657` aborted |

## Operational gates

| Gate | Status |
|---|---|
| 50/50 outer steps, rc=0, no OOM | PASS |
| non-canary AF < 5% (max=0.0) | PASS |
| non-canary AP < 15% soft (max=0.1429) | PASS |
| every-step reward ≥ 0.35 (min=0.4274) | PASS |
| format_failure ≤ 0.05 (max=0.041666666666666664) | PASS |
| hard_violation ≤ 0.05 (max=0.041666666666666664) | PASS |
| grad-guard skip rate ≤ 0.02 (actual=0.0) | PASS |
| no batch grad_norm > 10 (max=0.1438) | PASS |
| selection_audit fields + 400 deduped | PASS (raw 408 accepted-with-action: resume re-audit step 38) |
| F5 not implemented / not started | PASS |
| lease released; GPUs idle | PASS (see release evidence) |

## Notes

- selection_audit raw rows=408 (not 400) because owner-directed resume re-ran outer_step=38 (16 audit rows for step 38). Deduped last-8-per-outer_step=400. Treated as accepted-with-action.
- Owner-directed resume from ckpt 0038 after SIGSEGV; packet default was fresh-50 retry (aborted s4_t8_b2_20260718_112657).
- Overall (incl. canary) AP max is observational only; gate uses non-canary gradient surface.

## Observational (not primary)

- overall AF max / mean: 0.0 / 0.0
- overall AP max / mean: 0.25 / 0.0975
- residual: not primary for B2 train; A4 residual accounting off

## Explicit non-actions

- No `cuda-t8-b2-eval` in this unit (handoff only)
- No F5 / T12 / S5+ / commit / push
- Historical FAIL_CLOSED compact `t8_b2_failed_20260718_063357` and crash snapshot `t8_b2_failed_20260718_092012` not rewritten
