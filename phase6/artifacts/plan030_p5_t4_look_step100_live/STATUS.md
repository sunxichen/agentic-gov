# P5-T4 step-100 look — rescued and paired

Host still up. Official pair is complete.

## Arms

| arm | valid |
|---|---|
| ckpt720 | 2400 / 2400 |
| 0100 | 2400 / 2400 |

The last 0100 hole (`p5t3b_rent_fwr_L1_d_001_06:0`, N1-04 adjudicator `ValueError`) succeeded on a further same-seed reroll. Pair: 300 rows. `analyze-looks` + `verify` = `PASS_VERIFY`.

## Analysis (descriptive; not T5)

- `mean_delta` +0.178 (p 0.568 → 0.747), family-clustered U99 +0.222
- R2: no red events; first look; `hard_pause=false`
- `PROMOTION_INELIGIBLE`: HV rate 0.14 (L99 0.093 > 1%), format rate 0.14 (L99 0.094 > 5%)
- Futility does not apply at step 100

Synced to `phase6/artifacts/plan030_p5_t4_look_step100_live/` (host/local SHA match):

- `looks/look_step100.jsonl` (300 rows, file sha `e9d85702…`; analysis pin is parsed-rows sha `26ec7dfb…`)
- `analysis/analysis.json` (`fef7956d…`, verify PASS)
- `raw_episodes/arm_{ckpt720,0100}_episodes.jsonl` (2400+2400 valid)
- `0100_lineage.json`, progress, pair/analyze/verify stdout, first-pass + rescue invalids, `overnight_sop.log`

Host `/usr/bin/shutdown` after this sync.
