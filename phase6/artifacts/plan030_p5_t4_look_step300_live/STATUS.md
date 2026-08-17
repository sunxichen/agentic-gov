# P5-T4 step-300 look — paired and verified

Official pair is complete. No T5 / holdout / 301+ / R3 / R4 (next audit due at 400). Host `/usr/bin/shutdown` at 2026-08-17T03:00Z after evidence sync. Trajectories stay local (`gitignore`); pair / analysis / raw are tracked.

## Arms

| arm | valid |
|---|---|
| ckpt720 | 2400 / 2400 |
| 0300 | 2400 / 2400 |

First 0300 pass had judge-infra holes (149 + 2 on ckpt720) after DeepSeek arrears. Same-seed GPU refill after recharge: 0300 2400 valid / 0 invalid; ckpt720 2 holes filled. Pair: 300 rows. `analyze-looks` (looks 100+200+300) + `verify` = `PASS_VERIFY`. `atomic_hash_bound=true`, lineage verified.

`r3_r4_jra_clean` remains **false**. That is the T5 selector bit (R3∧R4∧JRA), not an audit stamp. This look did not run R3/R4 or reattest JRA.

## Analysis (descriptive; not T5)

- `mean_delta` +0.279 (p 0.558 → 0.837), family-clustered U99 +0.334
- R2: no red events; `hard_pause=false`; futility does not apply at step 300
- `PROMOTION_INELIGIBLE`: HV rate 0.05 (L99 0.023 > 1%); format rate 0.05 (L99 0.021, no longer format-ineligible)
- FWR still drove most of the lift (`mean_delta` +0.640); Escalate +0.061; Finish +0.136

Synced to `phase6/artifacts/plan030_p5_t4_look_step300_live/` (host/local SHA match):

- `looks/look_step300.jsonl` (300 rows, file sha `9aa4d5cb…`)
- `analysis/analysis.json` (`3ba5d996…`, verify PASS)
- `raw_episodes/arm_{ckpt720,0300}_episodes.jsonl` (2400+2400 valid)
- `0300_lineage.json` (`f770870c…`)
- `trajectories/arm_{0300,ckpt720}_shard{0,1}_trajectories.jsonl` (sidecar; extra lines are pre-refill invalid rows; **gitignored**, local-only)
- `progress/arm_*.shard*.progress.json`
