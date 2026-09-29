# P5-T4 step-200 look — paired and verified

Host shut down after this sync. Official pair is complete. No T5 / holdout / 201+.

## Step-200 R3 / R4（2026-08-15）

正式结论：`phase6/handoff/p5_t4_r3r4_step200_disposition_20260815.md`

- **R3 PASS**（owner 豁免 LLM 审 + 事后面板）：博弈 13 vs 9，Δ−4.17pp，差分/绝对门均不触发。
- **R4 PASS**（同上豁免）：开场泄漏 0；叠加后四类配对门均不触发。
- 本目录 look / analysis 里的 **`r3_r4_jra_clean` 仍为 false**。那是 T5 选择器资格位（R3∧R4∧JRA），不是「审计做完」章。本轮未重验 JRA，也未改 look 哈希。0200 另有 HV/format `PROMOTION_INELIGIBLE`，即使翻该位也不能进 T5。

## Arms

| arm | valid |
|---|---|
| ckpt720 | 2400 / 2400 |
| 0200 | 2400 / 2400 |

Judge-infra holes (ckpt720 two tasks short, 0200 one task short) were same-seed refilled. Last 0200 hole (`p5t3b_abq_fwr_L2_d_003_00:4`) succeeded on shard0 pid 106538. Pair: 300 rows. `analyze-looks` + `verify` = `PASS_VERIFY`. `atomic_hash_bound=true`, lineage verified.

## Analysis (descriptive; not T5)

- `mean_delta` +0.242 (p 0.562 → 0.804), family-clustered U99 +0.298
- R2: no red events; `hard_pause=false`; futility applies at step 200 and does **not** fire
- `PROMOTION_INELIGIBLE`: HV rate 0.14 (L99 0.096 > 1%), format rate 0.137 (L99 0.095 > 5%)
- FWR drove most of the lift (`mean_delta` +0.568); Escalate +0.048; Finish +0.111

Synced to `phase6/artifacts/plan030_p5_t4_look_step200_live/` (host/local SHA match):

- `looks/look_step200.jsonl` (300 rows, file sha `b6444e72…`)
- `analysis/analysis.json` (`32e6d467…`, verify PASS; parsed-rows sha in analysis = `3503b7e0…`)
- `raw_episodes/arm_{ckpt720,0200}_episodes.jsonl` (2400+2400 valid)
- `0200_lineage.json` (`e4856303…`)

Host `/usr/bin/shutdown` after this sync.
