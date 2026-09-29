# P5-T4 step-500 96-task steering look — paired and verified

`STRATIFIED_96_STEERING_CHECK` (96 × K8 × 2 arms = 1536). **Not** a full-dev look.
`PASS_STEERING_96`. Full-300 `PASS_VERIFY` / R2 / selector were **not** updated.
No T5 / holdout / 501+ / R3 / R4. `r3_r4_jra_clean` remains **false**.

## Arms

| arm | valid |
|---|---|
| ckpt720 | 768 / 768 |
| 0500 | 768 / 768 |

Both arms fresh (ckpt720 re-run in this window; **not** reused from step-400 look). No 400-look
baseline reuse. Pair: 96 rows. `atomic_hash_bound=true`. Full-panel pair and
`load_looks_from_dir(..., require_full_panel=True)` still **reject** this 96 look.

Host supervisor `LOOK_BOTH_ARMS_DONE` 2026-08-18T05:06Z (0500 shard1 22:58Z / shard0 23:05Z
2026-08-17). GPU empty after. Checkpoints: E5 train reached ART **0500** clean
(`summary.e5.json` `status=train_completed`), 0500 LoRA backed up before merge-to-dense.

## Analysis (96-panel advisory only; not T5)

- `mean_delta` **+0.301** (p 0.543 → 0.844), family-clustered U99 +0.392
- Terminals (cell n=8 descriptive): Esc +0.047 / FWR +0.719 / Finish +0.137
- R2-like: no red events; `hard_pause=false` — **advisory tripwire only**, not frozen full-panel R2
- Futility does not apply at step 500 (sole due point was 200)
- HV rate 0.0208 (L99 0.0) — **steering advisory only**; the formal full-300 selector/dev-safety
  gate is unchanged and a separate object
- Format L99 0.0, not format-ineligible

96-basis series (do **not** join to full-300 100/200/300):
100 +0.188 → 200 +0.258 → 300 +0.280 → 400 +0.266 → 500 +0.301

## Evidence

- `looks/look_step500.jsonl` file sha `210a392d618239027b9d23957f4266f51b44b37f56d4f5503abc06f33c879fcc`
- `analysis/analysis.json` `96f7d31bc9f93ce1446814c85eb52bb91078ca85ea4a400b2be7e3012e47c2f4`
- merged raw `arm_ckpt720_episodes.jsonl` / `arm_0500_episodes.jsonl` (768 rows each, valid 768/0)
- 96-steer analysis `phase6/artifacts/plan030_p5_t4_look_96_steering_v1/analysis/analysis_96.json`
  `1f4fbcf1e84d7eb3445b4754e1403a55149fc003299a51165e8c4ebbf64c5b9a` (100–500)
- signed receipt `owner_phase_e5_look_step500_receipt.STEERING96.json`
  `088917087e52c738772cb91bd53c24400270c0be2b34700845a618d4fb15e24e`
- 0500 lineage `…/preflight/e5/0500_lineage.json`: adapter `30f331bb…` / dense `3806cffc…` /
  base `259e038a…` (atomic_hash_bound=true)
- trajectories remain on the host (`look-step500/trajectories/`); gitignored if copied

**Next (stop-and-confirm, owner decision):** whether to sign a full-300 confirm look, R3/R4@500,
or proceed to T5. No auto E6 / T5 / holdout. Per P5-T4 handoff, after E5+E5 look the host is to
be shut down pending owner review.
