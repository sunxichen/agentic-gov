# P5-T4 step-400 96-task steering look — paired and verified

`STRATIFIED_96_STEERING_CHECK` (96 × K8 × 2 arms = 1536). **Not** a full-dev look.
`PASS_STEERING_96`. Full-300 `PASS_VERIFY` / R2 / selector were **not** updated.
No T5 / holdout / 401+ / R3 / R4. `r3_r4_jra_clean` remains **false**.

## Arms

| arm | valid |
|---|---|
| ckpt720 | 768 / 768 |
| 0400 | 768 / 768 |

Both arms fresh. No 300-look baseline reuse. Pair: 96 rows. `atomic_hash_bound=true`.
Full-panel pair and `load_looks_from_dir(..., require_full_panel=True)` still **reject** this 96 look.

Host supervisor `LOOK_BOTH_ARMS_DONE` 2026-08-17T13:24:41Z. GPU empty after.

## Analysis (96-panel advisory only; not T5)

- `mean_delta` +0.266 (p 0.576 → 0.841), family-clustered U99 +0.353
- Terminals: Esc +0.023 / FWR +0.684 / Finish +0.090 (cell n=8 descriptive)
- R2-like: no red events; `hard_pause=false` — **advisory tripwire only**, not frozen full-panel R2
- Futility does not apply at step 400
- `PROMOTION_INELIGIBLE`: HV rate 0.0625 (L99 0.0104 > 1%)
- Format L99 0.0104, not format-ineligible

96-basis series (do **not** join to full-300 100/200/300):
100 +0.188 → 200 +0.258 → 300 +0.280 → 400 +0.266

## Evidence

- `looks/look_step400.jsonl` file sha `6011523e4d126e4e5a54db3c132aae0d1036703b627e23e713dede60aeda17ce`
- `analysis/analysis.json` `a632df73ed9e6f8ff06bebc9f85b5dc979486b583c223c4607443e56524a4c01`
- merged raw `arm_ckpt720_episodes.jsonl` `03c77684…` / `arm_0400_episodes.jsonl` `1e46701c…`
- 96-steer analysis `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json` `b6a14144…`
- trajectories remain on the host (`look-step400/trajectories/`); gitignored if copied

**Next (not authorized by this closeout):** R3/R4@400 extract 192 from persist; owner sign separately. No auto E5 / T5.
