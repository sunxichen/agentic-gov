# T8-B2 final_status — FAIL-CLOSED (recovery attempt 1)

- **generated_at:** `2026-07-18T11:25:57Z`
- **agent:** `cuda-t8-b2-run`
- **run_name:** `s4_t8_b2_20260718_092012`
- **run_dir:** `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_092012`
- **result:** **FAIL_CLOSED** — incomplete train

## Outcome

| Item | Value |
|---|---|
| Requested outer steps | 50 (total from SFT cold start) |
| History rows completed | **38** (steps 1–38) |
| Selection audit rows | **312** |
| Crash | `minloop_launcher` **rc=139** SIGSEGV after step 38 gather+pack (mid subsequent train) |
| OOM | not indicated |
| Fuse quality stop | no |
| Eval started | **no** |
| F5 | not triggered / not implemented |
| Lease | released at `2026-07-18T11:25:57Z` |
| Automatic retry | **eligible** (1 of 1) — same operational class as prior failure |

## Metrics (partial, diagnostic)

- reward min/max: 0.42739583333333336 / 0.6440771901709402
- AF max: 0.0; AP max: 0.14285714285714285
- format_failure max: 0.041666666666666664; hard_violation max: 0.041666666666666664

## Operational gates

- **passed_operational: false**
- **next_execution_unit: null** — do not start eval; automatic retry authorized once

## Explicit non-actions

- No eval / F5 / T12 / S5+ / commit / push
- No resume of partial checkpoints 0030–0038
- Historical failed evidence `t8_b2_failed_20260718_063357` untouched
