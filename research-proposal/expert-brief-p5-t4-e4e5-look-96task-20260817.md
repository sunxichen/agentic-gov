# Independent Expert Consult — P5-T4: run the E4 (400) & E5 (500) looks on a 96-task stratified subset instead of the full 300? (Sol)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Not authorized:** CUDA power-on, launching anything, E4/E5 train, T5/holdout, commit, push, changing the frozen *scientific* thresholds/panels/seeds/selector definitions, writing `r3_r4_jra_clean=true`.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-e4e5-look-96task-20260817.md`

Work at your own pace. Finish the file; do not wait for orchestrator follow-up.

This is your **second** consult on this campaign (the first is `research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md` — baseline reuse; you said re-run fresh baseline at every look; that conclusion is **unchanged** here — we are NOT revisiting baseline reuse). The new question is orthogonal: **panel size**, not baseline reuse.

---

## 1. Why this consult exists

The owner wants to save cost on the **E4 look (step 400)** and **E5 look (step 500)** by running them on a **96-task stratified subset** of the 300-task dev panel instead of the full 300 — i.e., **~1/3 of the episodes** (96×K=8 = 768/arm vs 240×8=2400/arm). Saving ≈ 2/3 of each look's deepseek-adjudicator calls + GPU episodes. Both arms stay **fresh** (ckpt720 + candidate, same window — per your prior consult, no baseline reuse).

Owner's framing (quote-equivalent):
- The tier-1 gates (R2 red/hard-pause, selector, futility, R3/R4@400, `PASS_VERIFY` full-panel) are **intermediate proxies that owner may reset**; they are not the real target.
- The **only real goal** = train a genuinely out-of-distribution / well-rounded / non-collapsed agentic RL model, with the **final scientific verdict from T5/T6 on the held-out 1000-task set** (dev 300 is a mutable measurement surface, not held-out).
- Dev looks 100/200/300/400/500 are **steering signals**, not verdicts.

So the question is: **under that real-goal framing, does shrinking the 400/500 looks to a 96-task stratified panel preserve enough steering + well-roundedness/collapse-monitoring value to be worth the ~2/3 cost saving — and if so, what are the minimum design rules to keep it scientifically defensible?**

Answer concretely:

1. **Statistical adequacy.** On the 300-task paired look, R2 uses task-level paired Δ with a family-clustered bootstrap and U99. Give the empirical/power picture: how much does a 96-task panel widen the U99 / CI on the aggregate and per-terminal delta vs the full 300? Use the existing step-300 raw episodes (`phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/arm_{ckpt720,0300}_episodes.jsonl`) to **slice a stratified 96-task subset and actually bootstrap it, side by side with the full 300**. Quantify: aggregate Δ, terminal Δs (Esc/FWR/Finish), balanced slack, and CI widths at 96 vs 300. Is a ≥~3pp regression detectable at 96 with any confidence?
2. **Comparability.** 100/200/300 looks already ran at full 300. If 400/500 run at 96, the trajectory is on a different basis. Options: (a) slice the existing 100/200/300 ledgers down to the same frozen 96-subset for comparability (CPU-only, free), or (b) accept 400/500 as directional-only. Which is defensible, and at what cost/effort?
3. **Panel-selection risk.** A 96 subset must be **frozen before seeing its outcomes** to avoid outcome-aware selection (same principle as your prior consult). Recommend the selection rule (e.g., stratified per cell: exactly 8 tasks per cell × 12 cells = 96, picked by a seeded deterministic rule from the frozen membership), and how to pin it so the same 96 is reused at 400 and 500 AND to slice 100/200/300.
4. **Well-roundedness / non-collapse / non-偏科 monitoring.** With only 96 tasks (8 per cell), can you still detect cell-level collapse or terminal skew as well as the full 300? Is the reduced panel adequate as a collapse tripwire (vs only as a point-estimate)?
5. **R3/R4@400 alignment.** `R3_CONTRACT`: `panel_tasks=96, per_cell=8, trajectories_per_look=192, looks=(200,400)`. R3/R4 already targets a 96-task (8/cell) panel. Does making the 400 look 96-task naturally align with / serve the R3/R4@400 JRA re-verification, or does the look panel differ from the R3/R4 collect panel (which uses a separate 96×1 rows file)? Clarify whether R3/R4@400 can be discharged on the same 96 the look uses, or whether it is a separate mandated collect regardless.
6. **Verdict.** Is the 96-task switch for E4/E5 worth it under the real-goal framing? Give the break-even: at what cost saving does it become not-worth-it, and any panel size below which you would refuse (and why).
7. **Minimum defensible package.** If you endorse 96: exact design rules (frozen stratified 96, K=8 kept, fresh both arms, same 96 across 400/500, slice prior looks), what must be recorded/declared for the research narrative, and whether the dev-look delta *narrative* stays intact if 400/500 are reported as "96-task stratified steering checks" rather than "full-panel looks."

---

## 2. Frozen contract (cite; do not invent — note: constants are resettable by owner, but tell us what you'd break)

- `phase6/plan030_p5_t4_contract.py`:
  - `DEV_LOOK_STEPS=(0,100,200,300,400,500)`; `R3_R4_LOOK_STEPS=(200,400)`
  - `TRAIN_COUNT=1800 / DEV_COUNT=300 / HOLDOUT_COUNT=1000`; `K=8`
  - `R2_CONTRACT`: `panel="full_frozen_dev_300"`, `inference="task_level_paired_delta_family_clustered_bootstrap"`, `red_event="one_sided_99pct_upper_CI_terminal_delta < -0.05"`, `hard_pause="same_terminal red at two adjacent complete full-panel looks"`
  - `R3_CONTRACT`: `looks=[200,400]`, `panel_tasks=96`, `per_cell=8`, `trajectories_per_look=192`
  - `R4_CONTRACT`: `panel_tasks=96`
  - `DEV_SAFETY_ELIGIBILITY`: task-level any-of-8 HV>1% / format>5% U99 → `PROMOTION_INELIGIBLE`
  - `CHECKPOINT_SELECTOR`: `eligible_looks=[100,200,300,400,500]`, requires `no_unresolved_r2_hard_pause`+`r3_r4_jra_clean`+`dev_safety_eligibility`+`atomic_hash_bound_checkpoint`
- `phase6/plan030_p5_t4_look_dual.py` / `phase6/plan030_p5_t4_phase_look.py`: `aggregate_arm_k8` is fail-closed on <8 valid per task; `pair_arms_to_look` / `analyze_ready` enforce `require_full_panel=True` (300 rows) — so a 96-task look currently doesn't fit the *full-panel* consume path and needs a declared smaller-panel path.
- Membership: dev 300 tasks, 199 families, 12 cells (4 task_type × 3 terminal: `account_balance_query`/`loan_repayment_query`/`withdrawal_for_purchase`/`withdrawal_for_rent` × `Escalate`/`FinishWithRefusal`/`Finish`) — `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`.
- Prior consult (baseline reuse, still binding): `research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`.
- Handoff: `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`

---

## 3. What actually ran (measured)

| Item | Fact |
|---|---|
| 100 look | full 300 × K=8 · +17.8pp · `plan030_p5_t4_look_step100_live` |
| 200 look | full 300 × K=8 · +24.2pp · `plan030_p5_t4_look_step200_live` |
| 300 look | full 300 × K=8 · **+27.9pp** (0.558→0.837, U99 +33.4pp) · `plan030_p5_t4_look_step300_live` · `arm_ckpt720_episodes.jsonl` sha `81966f70…`, `arm_0300_episodes.jsonl` sha `f9584fa0…`, `looks/look_step300.jsonl` sha `9aa4d5cb…`, `analysis/analysis.json` sha `3ba5d996…` |
| Topology | T3b dual worker; one GPU/process (dense agent + frozen sim in-process); 2 shards × 150 tasks × 8 = 1200/shard; concurrency 8; NLI cpu; adjudicator remote `deepseek-v4-flash` temp 0 prompt v2 |
| 300 baseline noise | fresh ckpt720 aggregate 0.5683/0.5617/0.5579 across 100/200/300; terminal ranges Esc 1.625pp, FWR 1.375pp, Finish 3.75pp (from your prior consult) |
| R3/R4@200 collect precedent | separate 96×1 rows file (`collect_schedule_96.jsonl`), ran both arms, 96 tasks × 2 arms — `phase6/handoff/p5_t4_w11_r3r4_collect_report.md` |

**Your job in §1.1:** slice the step-300 look's two raw ledgers to a stratified 96-task subset (8 tasks per cell — pick deterministically, frozen by membership order, NOT by outcome) and bootstrap the paired delta at 96 vs full 300. Report the numbers.

---

## 4. Cost framing

- Per full look: 2400 episodes/arm × 2 arms = 4800; deepseek adjudicator calls ≈ 4800+ (see your prior consult's framing). New official deepseek-v4-flash pricing (2026-08-17, off-peak/peak): cache-hit ¥0.05/0.10, cache-miss ¥1.5/3.0, output ¥4.5/9.0 per 1M tok. Retabulated E4 full look ≈ ¥22–66 (off-peak ~¥22, peak ~¥44; +retry/longer-trajectory scenarios up to ¥33/66). A 96-task look ≈ 1/3 of that (roughly ¥7–22), and off-peak halves it again.
- GPU: autodl per-hour; the look is 2/3 GPU-episode reduction to 96.
- So 96-task for both E4 and E5 looks ≈ saves ~2/3 of two looks' deepseek + GPU.

Do not fabricate exact RMB where the source artifacts don't carry it; report episode-level / percentage savings and clearly separate estimated vs measured.

---

## 5. Your deliverables

1. Verdict (worth it / not / hybrid) with the empirical power comparison (96 vs 300, aggregate + per-terminal + CI).
2. Exact panel-design rules if endorsed: frozen stratified 96 (how to pick, pin, and reuse for 400+500 AND to slice 100/200/300 for comparability); keep K=8; fresh both arms; what the R2/selector/R3-R4 implications are under "resettable-proxy" framing.
3. Whether R3/R4@400 can ride the 96-look panel or needs its own collect; and whether shrinking 400/500 breaks the "research narrative" (well-rounded, statistically meaningful) and how to document it.
4. A minimum-size / refusal limit: below what panel size (tasks, cells, K) you would not sign off even under the real-goal framing, and why.
5. Red-line / scientific-validity risks (e.g., outcome-aware panel selection, trajectory incomparability, cell-collapse blindness) and a not-addressed list.
