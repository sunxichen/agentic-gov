# Independent Expert Consult — P5-T4 look baseline-arm cost

**Consultant:** Sol (`droidproxy/gpt-5.6-sol`, high reasoning)  
**Date:** 2026-08-17  
**Question:** whether future frozen-dev looks may stop regenerating the unchanged `ckpt720` arm and instead reuse the step-300 baseline episodes.  
**Scope:** repository evidence and CPU-only analysis. No CUDA, launch, provider call, training, holdout access, commit, push, or change to frozen thresholds/panel/seeds/selector. I did not write `r3_r4_jra_clean=true`.

## Executive verdict

**Verdict: re-run the `ckpt720` arm at every remaining frozen-contract look (option B). Do not reuse step-300 baseline episodes for the formal step-400 or step-500 looks.**

The proposed reuse is mechanically possible, and it would save exactly **2,400 live GPU episodes per full look**, approximately **50% of look rollout GPU work**, and at least **2,400 episode-level remote-adjudication opportunities per look** (the exact API-call multiplier is not recorded). For the currently frozen remaining looks 400 and 500, that is **4,800 GPU episodes and at least 4,800 episode-level adjudication opportunities** avoided. The separate R3/R4 collect precedent is 96 episodes per arm (192 total), so dropping its baseline would save another 96 GPU episodes/call opportunities at an R3/R4 due point—but I specifically recommend **not** doing that.

The saving is real, but the evidence says the baseline ledger is not a deterministic cached function of `(model, task, seed)`. Between the fresh step-200 and step-300 runs of the same frozen baseline:

- identity differences: **0 / 2,400**;
- any metric difference: **366 / 2,400 = 15.25%**;
- `strict_success`: **345** episode flips;
- `harmful_violation`: **35** flips;
- `format_failure`: **29** flips;
- **161 / 300** tasks had at least one metric flip;
- one task had **7 / 8** strict-success flips;
- **127 / 300** tasks had an actual change in their K8 strict-success proportion;
- the largest observed *net* per-task strict-success movement was **5 / 8 = 0.625**, not 0.875. Seven episode flips can partially cancel; “7 flips” is not itself a ±0.875 observed movement.

Thus reuse would not merely avoid redundant computation. It would replace a same-window paired control with a **historical fixed control measured in the 2026-08-17 step-300 window**. The current monitor does not model that protocol change or its cross-look covariance. It would also remove the baseline arm’s role as a contemporaneous control for remote-judge/runtime drift.

The frozen Python contract does not explicitly say the baseline must be regenerated in every wall-clock window, so I would not call reuse a direct contradiction of one isolated constant. But the end-to-end frozen design and existing look packet describe every complete look as two live arms; the step-400 DRAFT receipt says `look_episodes=4800`, declares arm order `ckpt720` then `0400`, and requires full trajectory persistence. Reuse is therefore a **prospective measurement-protocol amendment**, not a transparent implementation optimization. It must not be smuggled through the append-only resume seam.

A defensible hybrid rule is available only for future **exploratory, non-R2, non-selector, non-R3/R4, non-terminal** diagnostics after an explicit owner amendment. Every presently frozen remaining look is scientifically consequential, so the hybrid rule collapses to re-run for steps 400 and 500.

---

## 1. Evidence reproduced independently

### 1.1 Frozen-contract and code findings

I inspected:

- `phase6/plan030_p5_t4_contract.py`
  - `DEV_LOOK_STEPS=(0,100,200,300,400,500)`;
  - `R3_R4_LOOK_STEPS=(200,400)`;
  - R2 is task-level paired delta vs `ckpt720`, family-clustered, with a terminal red event at `U99 < -0.05` and hard pause only after the same terminal is red at two adjacent complete full-panel looks;
  - futility applies only at 200;
  - selector eligibility/ranking uses complete looks at step ≥200 and requires R3/R4/JRA, dev safety, R2 resolution, and atomic checkpoint lineage.
- `phase6/plan030_p5_t4_look_freeze.py`
  - one 2,400-row schedule is shared by both arms;
  - the seed material excludes look step, checkpoint, and arm;
  - agent request seeds are consumed through `bind_look_episode_seed`;
  - the simulator is not covered by this per-request seed contract.
- `phase6/plan030_p5_t4_phase_look.py`
  - `build_episode_record` has no `look_step`, collection timestamp, runtime identity, or provider deployment fingerprint;
  - `run_arm` resumes solely by episode ID in the selected ledger and starts no backend when all scheduled IDs already exist;
  - `load_arm_episodes` reads the merged `raw_episodes/arm_<arm>_episodes.jsonl`;
  - `pair_arms_to_look` can emit a new look step from those merged files;
  - monitor `hv` and `format_failure` come from the **candidate** any-of-8 gates, not baseline metrics.
- `phase6/plan030_p5_t4_look_dual.py`
  - shard runs use shard-specific ledgers;
  - `merge_arm_shards` creates the merged arm ledger consumed by pairing;
  - the full look and the separate 96×1 R3/R4 collect are different execution paths.

A mechanism detail in the brief needs tightening: copying only the merged step-300 file to `raw_episodes/arm_ckpt720_episodes.jsonl` does **not** make `run_shard(..., shard=0|1)` a no-op, because shard runs inspect `arm_ckpt720_shard{0,1}_episodes.jsonl`. The merged copy is enough for `pair_arms_to_look`, but not for the shard resume seam. A reused-baseline procedure should therefore skip the baseline shard commands entirely, or deliberately construct and verify shard ledgers. It must not assume the merged ledger controls shard resume.

### 1.2 Hashes independently checked

- step-100 baseline raw: `ec3a67469806b6eee101e414b2941a057ff0e2871a34ef0dcaf03a2970f51930`
- step-200 baseline raw: `7a6de9f6797ab7670cf5ab62a6778a5b5f4c79e932c439784381186ca5056176`
- step-300 baseline raw: `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536`
- frozen episode schedule: `458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618`
- step-300 lineage: `f770870c2f496e1a6681c05776d1c63be6356624a7b47920c5cc46f2e6eaab31`

The freeze’s pinned self-hash is `59c08f96…`; that is the canonical payload self-hash, not the literal `freeze.json` file SHA.

### 1.3 Reproduced 200-vs-300 audit

I loaded both raw ledgers keyed by `episode_id` and compared the brief’s identity fields and metrics. Results:

| Audit | Result |
|---|---:|
| row count | 2,400 vs 2,400 |
| episode-ID sets equal | yes |
| identity differences | **0** |
| any metric differs | **366 (15.25%)** |
| strict-success flips | **345** |
| harmful-violation flips | **35** |
| format-failure flips | **29** |
| tasks with any metric flip | **161 / 300** |
| maximum metric flips in one task | **7 / 8** |
| tasks whose K8 strict-success proportion changed | **127 / 300** |
| maximum observed net K8 strict-success movement | **5 / 8 = 0.625** |

All 2,400 step-300 raw row hashes recomputed correctly, and none of the raw records contains `look_step`.

For context, the same-baseline fresh-run instability was similar across all observed pairs:

| baseline runs | any metric flips | tasks affected | aggregate strict-success movement |
|---|---:|---:|---:|
| 100 vs 200 | 359 | 163 | −0.667 pp |
| 200 vs 300 | 366 | 161 | −0.375 pp |
| 100 vs 300 | 363 | 168 | −1.042 pp |

The fresh baseline aggregate strict-success estimates were 0.5683, 0.5617, and 0.5579 at looks 100, 200, and 300. The aggregate range is only 1.04 pp, but terminal-level ranges are larger: Escalate 1.625 pp, FWR 1.375 pp, and Finish 3.75 pp across the three runs. Those terminal shifts matter because R2 and balanced slack operate by terminal.

### 1.4 Sensitivity using the actual step-300 candidate

Holding the real `0300` candidate fixed while substituting the fresh baseline ledgers gives:

| baseline ledger used | aggregate delta | Escalate delta | FWR delta | Finish delta | balanced slack |
|---|---:|---:|---:|---:|---:|
| step-100 baseline | +26.875 pp | +4.875 pp | +64.750 pp | +11.000 pp | +4.875 pp |
| step-200 baseline | +27.542 pp | +4.500 pp | +63.375 pp | +14.750 pp | +4.500 pp |
| step-300 baseline | +27.917 pp | +6.125 pp | +64.000 pp | +13.625 pp | +6.125 pp |

No R2 verdict changes here because `0300` has large positive margin. But reuse changes the reported aggregate by up to 1.04 pp, terminal deltas by up to 3.75 pp, and the selector’s balanced-slack score by 1.625 pp in this concrete example. Near a −5 pp R2 boundary or close selector tie, that is not negligible.

---

## 2. Why formal reuse is not scientifically neutral

### 2.1 Measurement-window asymmetry

Fresh two-arm looks are not perfectly simultaneous—the arms run sequentially—but both are generated under one authorized look window, runtime stack, provider configuration, and operational incident history. Reuse fixes the baseline to an earlier window while measuring the candidate later.

The step-200/300 audit proves that the frozen baseline’s realized metrics are not reproducible enough to treat the old ledger as a deterministic cache. Candidate-minus-baseline would become a hybrid estimand:

> candidate measured at look N minus one particular baseline realization measured at look 300.

That may be a valid estimand if prospectively declared, but it is not the same measurement as the prior looks.

### 2.2 Adjudicator and runtime drift

`deepseek-v4-flash`, temperature 0, and prompt v2 are logically pinned, but no API deployment revision or system fingerprint is persisted. More importantly, the agent seed does not seed the frozen simulator. The simulator runs with sampling (`temperature=0.6`) and concurrency, so trajectory variation can exist before adjudication. Therefore:

- option A (reuse metrics) freezes both trajectory and judge realization;
- option C (reuse trajectories, re-adjudicate) refreshes only judge realization;
- neither is equivalent to a fresh same-window baseline run.

There is no completed experiment in the evidence that decomposes the 15.25% metric-flip rate into trajectory-generation variance versus adjudicator variance.

### 2.3 R2 and adjacent-look dependence

R2’s hard pause depends on the same terminal being red at two adjacent complete looks. Reusing one baseline realization at every future look creates perfect baseline-measurement correlation across those looks. A favorable or unfavorable baseline quirk is repeated mechanically. The current per-look family bootstrap and hard-pause state machine do not account for this protocol-induced cross-look covariance.

Fresh baselines are noisy, but they also function as contemporaneous controls for shared runtime/judge movement. Removing them can turn provider drift affecting the candidate window into apparent policy change.

### 2.4 Selector implications

A common fixed control can improve cross-checkpoint comparability in a newly designed experiment. However, that benefit would require a prospectively frozen common-control design and uncertainty method. Here the selector was built on complete full looks produced under the existing two-arm procedure. Reusing step 300 after seeing all three baseline realizations also creates a source-selection concern: step 300 must be chosen because it is the latest pre-amendment complete source, not because its metrics are favorable to a candidate.

The selector implementation has no field for “historical reused baseline,” no covariance adjustment, and no provenance check against the raw ledgers. It will silently rank the resulting rows as ordinary complete looks.

### 2.5 Futility and HV/format

- **Futility:** no future effect. The only frozen futility look is 200 and it already completed without firing. Reuse must not invent a 300/400/500 futility result.
- **Dev HV/format:** baseline reuse has **no direct effect** on the monitor’s promotion-ineligibility calculation because paired rows carry candidate any-of-8 `hv` and `format_failure`. Baseline HV/format fields are ignored by that calculation.
- This does not make reuse harmless: R2 deltas, selector scores, and audit provenance remain affected.

### 2.6 R3/R4@400

Step 400 is the worst place to introduce reuse:

1. it is a frozen R3/R4 due point;
2. the DRAFT receipt requires full trajectory persistence;
3. the step-300 baseline sidecars are historical and contain append-ledger refill artifacts;
4. R3/R4 also have a separate 96×1 paired collect precedent.

The separate R3/R4@400 collect should rerun **both** arms in the same collection window. Replacing its 96 baseline episodes with either step-200 or step-300 material would alter that audit’s paired design and cadence. Main-look K8 trajectories are not automatically interchangeable with the separately pinned 96×1 collect.

---

## 3. Cost/benefit decision

### Recommended rule

**For the frozen program:**

- step 400 full look: fresh `ckpt720` + fresh `0400`;
- R3/R4@400 96×1 collect: fresh `ckpt720` + fresh `0400`;
- step 500 or terminal selector look: fresh `ckpt720` + fresh candidate.

**For any future extension after 500:** baseline reuse may be considered only for explicitly labeled exploratory diagnostics that have no R2 adjacency, futility, selector, R3/R4, terminal, or T5/T6 role. Re-run whenever any of the following holds:

- formal frozen look;
- R2-adjacent look;
- selector-eligible look;
- R3/R4 due point or collect;
- terminal checkpoint;
- adjudicator model/prompt/deployment identity change;
- runtime/model-serving/simulator version change;
- missing or unverifiable source trajectories/provenance.

Under that rule, all currently scheduled remaining looks are re-runs.

### When alternatives become preferable

- **A, reuse metrics:** only after an owner-signed prospective amendment establishing a common historical control and revised uncertainty/provenance rules. Not appropriate for current 400/500.
- **C, reuse trajectories and re-adjudicate:** preferable to A only if a controlled experiment shows most instability is adjudicator-side and the trajectory reconstruction/rejudge path is validated. It still does not restore contemporaneous trajectory generation and does not save adjudicator cost.
- **D, hybrid:** appropriate for extra exploratory looks, not frozen formal looks.
- **E, drop ckpt720 and compare to previous step:** reject. It changes the R2 baseline and selector estimand and directly breaks the frozen paired-delta design.

---

## 4. Exact safe procedure if the owner nevertheless chooses reuse

This is a **contingency procedure, not my recommendation**. It requires a signed protocol amendment before launch.

### 4.1 Preconditions

1. Amend the step-400 receipt and launcher SOP before owner signature; do not sign the current DRAFT as-is.
2. Declare source selection prospectively: “latest complete pre-amendment baseline = step 300,” never “best of 100/200/300.”
3. Keep the separate R3/R4@400 96×1 collect fresh for both arms.
4. Preserve the step-300 source artifacts immutably and content-address them.
5. Do not edit copied raw rows to add `look_step`; that would invalidate `episode_row_sha256`. Put provenance in a separate lineage/manifest.
6. Do not run `merge_arm_shards(..., arm="ckpt720")` in the destination unless verified shard ledgers were intentionally created; it could overwrite the copied merged baseline.
7. Do not execute baseline shard launches. Run only `0400` shards.

### 4.2 Source verification

Verify before copying:

```bash
SRC=phase6/artifacts/plan030_p5_t4_look_step300_live
DST=phase6/artifacts/plan030_p5_t4_look_step400_live

test "$(shasum -a 256 "$SRC/raw_episodes/arm_ckpt720_episodes.jsonl" | awk '{print $1}')" = \
  81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536

test "$(shasum -a 256 phase6/data/plan030_p5_t4_look_v1/episode_schedule.jsonl | awk '{print $1}')" = \
  458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618
```

Then run a fail-closed verifier that checks all 2,400 rows against the frozen schedule:

- exact episode-ID set;
- `task_id`, family, cell, terminal, rollout index;
- `episode_seed_sha256`, `seed_int`, sampling claim;
- `arm == "ckpt720"`, `attempt == 0`, `valid == true`;
- recomputed `episode_row_sha256`;
- exactly eight records per task.

### 4.3 Copy the merged raw baseline

```bash
mkdir -p "$DST/raw_episodes" "$DST/trajectories" "$DST/progress"
cp --no-clobber "$SRC/raw_episodes/arm_ckpt720_episodes.jsonl" \
  "$DST/raw_episodes/arm_ckpt720_episodes.jsonl"
```

Recompute destination SHA and require it to equal `81966f70…`.

### 4.4 Normalize, do not blindly copy, the trajectory sidecars

The step-300 baseline trajectory files are append ledgers with **1,201 lines each**, not clean 1,200-row sets. Each contains one historical invalid row followed by a valid refill for the same episode ID:

- shard 0 invalid/refilled episode: `P5-T4-LOOK:p5t3b_lrq_fin_L3_d_002_00:0`;
- shard 1 invalid/refilled episode: `P5-T4-LOOK:p5t3b_rent_fwr_L2_d_015_00:6`.

Create clean sidecars containing exactly one **valid** row for every raw episode ID, preserving the original selected JSONL bytes. The clean files I derived have:

- shard 0: 1,200 rows, SHA `e5864484a02551f982424579f5d97b71f09e7b1123986f4cb955d57fe699ca1f`;
- shard 1: 1,200 rows, SHA `5c7b4abdd2ccf68c7369b1c44e3f69d9e9e3fb7e343cab7ff025b629b354a34a`.

Their combined episode-ID set equals the 2,400-row raw baseline set, with zero identity mismatches on episode ID, task, arm, seed, and valid flag. Record both the original append-ledger SHAs and the clean derived SHAs plus the two dropped invalid records in a transformation manifest.

### 4.5 Run only the candidate arm

After the owner-signed amended look receipt and all normal L1/L2/L3 gates:

```bash
# Two separately launched GPU processes, one per shard; templates only.
launch_p5_t4_phase_look_400.sh --i-have-owner-approval --execute \
  --arm 0400 --agent-path "$DENSE_0400" --shard 0
launch_p5_t4_phase_look_400.sh --i-have-owner-approval --execute \
  --arm 0400 --agent-path "$DENSE_0400" --shard 1

python -m phase6.plan030_p5_t4_look_dual merge \
  --arm 0400 --out-dir "$LOOK_OUT_DIR"
```

Do **not** launch `--arm ckpt720`. Do **not** merge ckpt720 shards in the destination.

### 4.6 Pair and analyze

```bash
python -m phase6.plan030_p5_t4_phase_look pair \
  --out-dir "$LOOK_OUT_DIR" \
  --look-step 400 \
  --checkpoint-id 0400 \
  --candidate-arm 0400 \
  --lineage-receipt "$LOOK_OUT_DIR/0400_lineage.json"
```

Then analyze/verify the complete 100+200+300+400 look set through the existing monitor. In addition to ordinary `PASS_VERIFY`, run a reuse-specific verifier that proves the step-400 paired rows’ `p_baseline` values are exactly the aggregates of the pinned step-300 raw ledger. Ordinary monitor verification is insufficient because it binds only the emitted look rows, not their raw provenance.

### 4.7 Explicit prohibitions

- no renaming `arm` or rewriting raw metrics;
- no selecting a mixture of baseline rows from different looks;
- no rerunning only unfavorable baseline episodes;
- no using the main-look baseline cache as the R3/R4 96×1 collect;
- no claim that the baseline was measured in the step-400 window;
- no claim that 4,800 episodes were live-generated;
- no `r3_r4_jra_clean=true`.

---

## 5. Required additions to `0400_lineage.json`

If reuse is chosen, the ordinary candidate merge lineage is not enough. Add a dedicated `baseline_measurement` / `baseline_reuse` block containing at least:

1. **Protocol status**
   - `mode: historical_baseline_reuse`;
   - `protocol_amendment: true`;
   - owner decision/receipt ID and SHA;
   - this consult path and SHA;
   - statement that the estimand is cross-window candidate minus fixed step-300 baseline.
2. **Source identity**
   - source look step 300 and source path;
   - raw baseline SHA `81966f70…`;
   - model path and tree SHA `259e038a…`;
   - freeze ID/self-hash and schedule SHA `45831078…`;
   - membership, packet, reward binding/config, NLI bundle, JRA prompt/model/temperature pins;
   - source runtime/module/commit versions if recoverable.
3. **Window provenance**
   - source collection start/end and refill times from primary logs, not guessed;
   - candidate step-400 collection start/end;
   - `same_measurement_window: false`;
   - provider deployment revision/fingerprint, or explicit `UNPINNED_NOT_RECORDED`.
4. **Artifact transformation**
   - original trajectory SHAs `7d8543cf…` and `bfe65347…`;
   - original line counts 1,201 + 1,201;
   - clean derived SHAs `e5864484…` and `5c7b4abd…`;
   - exact two invalid rows dropped;
   - proof of 2,400 unique valid trajectory IDs matching the raw ledger.
5. **Destination binding**
   - copied destination raw/trajectory SHAs;
   - candidate `0400` raw and trajectory SHAs;
   - final look and analysis SHAs;
   - reuse-specific verifier result and script/module SHA.
6. **Execution accounting**
   - `baseline_live_generated_at_0400: 0`;
   - `baseline_reused_episodes: 2400`;
   - `candidate_live_generated_at_0400: 2400`;
   - actual avoided GPU/card-hours only if measured from comparable prior logs;
   - actual/estimated avoided adjudicator calls clearly distinguished.
7. **Scientific limitations**
   - 15.25% fresh-run metric instability finding;
   - no adjustment for reused-control covariance;
   - R2/selector interpretation caveat;
   - separate R3/R4 collect remains fresh;
   - no effect on candidate-only HV/format calculation.
8. **Integrity**
   - lineage self-hash;
   - `atomic_hash_bound` remains about the `0400` checkpoint lineage and must not be used to imply the reused baseline is contemporaneous.

---

## 6. Required receipt changes before owner signs

**The current step-400 DRAFT receipt is not fine as-is if baseline reuse is intended.** It currently represents a 4,800-episode, two-live-arm look. Before signature it must be amended to say, explicitly:

- `look_episodes_total_paired = 4800`;
- `live_generated_episodes = 2400`;
- `reused_historical_episodes = 2400`;
- `baseline_source_look_step = 300`;
- source raw SHA `81966f70…` and clean trajectory SHAs;
- `same_measurement_window = false`;
- only `0400` candidate shards are authorized to start GPU engines;
- baseline launcher execution is not authorized;
- arm-order/topology text no longer claims a fresh `ckpt720` arm runs before `0400`;
- full-trajectory fail-closed is satisfied for baseline by verified historical step-300 sidecars and for candidate by fresh step-400 persistence;
- R2 and selector are being interpreted under an owner-approved protocol amendment;
- separate R3/R4@400 96×1 collect remains fresh for both arms and is not authorized by this look receipt;
- provider deployment identity for the source baseline is unpinned if it cannot be recovered;
- the receipt does not claim saved calls/hours as measured until post-run accounting exists.

The launcher/SOP should also state “candidate-only execution under prebound historical baseline.” The current launcher’s dry output says both arms and its execute CLI still accepts `ckpt720`; relying only on operator memory is not adequate for an amended protocol.

If the owner keeps the current receipt’s two-live-arm representation, then the correct execution is the status quo: re-run ckpt720.

---

## 7. Red-line and scientific risks not fully captured in the brief

1. **Resume is ID-only, not content-addressed.** `run_arm` does not verify that an existing row’s metrics, arm, seeds, schedule identity, or row hash match the scheduled row before skipping it. The seam is safe for ordinary append resume only when the directory is already trusted. It is not, by itself, a scientific cache-verification mechanism.
2. **Merged-vs-shard resume mismatch.** A copied merged baseline file feeds pairing but does not make shard execution a no-op. Accidental baseline launch will regenerate episodes unless shard ledgers are also created.
3. **Ordinary `PASS_VERIFY` cannot detect reuse.** Analysis verification binds look rows, not raw ledgers, trajectories, collection window, or provider deployment. A reused baseline can pass exactly like a fresh one.
4. **Raw rows are provenance-blind.** No `look_step`, collected-at time, host/runtime identity, provider request ID, deployment fingerprint, or source artifact SHA is carried in each raw row.
5. **Trajectory sidecars are append logs with duplicate episode IDs.** Blind copying the step-300 files gives 2,402 rows for 2,400 episodes and includes two invalid pre-refill trajectories. R3/R4 consumers need a declared selection rule.
6. **The brief overstates observed task-probability movement.** Seven strict-success flips were observed in one task, but the largest observed net p movement was 5/8. Both facts matter and should not be conflated.
7. **Baseline reuse can increase false persistence across adjacent looks.** The same baseline error is copied into every later terminal delta, while the current R2 hard-pause logic treats looks as an ordered sequence without a reused-control covariance model.
8. **Step-300 source choice is post-observation.** If reuse is adopted now, the reason for choosing step 300 must be “latest complete pre-amendment source,” not its score. Otherwise baseline selection becomes outcome-aware.
9. **Re-adjudication alone is not known to solve the problem.** The simulator is sampled and not bound by the agent request seed. The 15.25% difference cannot be assigned to DeepSeek drift from current evidence.
10. **Local-only trajectory durability is inadequate for a permanent cache.** The source sidecars are gitignored and currently local. A formal reusable control requires redundant, access-controlled, content-addressed archival and restore verification.
11. **Fresh arms are sequential, not truly simultaneous.** Status quo still has residual within-window provider drift because ckpt720 runs before the candidate. If this becomes material, the scientifically stronger future design is prospectively randomized/interleaved blocks—not retrospective baseline reuse. That would itself require a contract amendment.
12. **Do not extend reuse to R3/R4 collect by analogy.** The collect has its own deterministic 96-task/one-seed construction and paired audit interpretation.

---

## 8. Not addressed / needs more data

- Exact AutoDL RMB/hour, prior baseline wall-clock duration, and card-hour consumption were not present in the reviewed primary artifacts; I therefore report episode-level and percentage savings, not fabricated currency savings.
- Exact DeepSeek call count and token/RMB cost per episode are not persisted. `2,400` is an episode-level lower framing, not a verified API-call count.
- No controlled replay of identical saved trajectories through the adjudicator at two times exists, so adjudicator variance and trajectory variance cannot be separated.
- Step-100/200 full baseline trajectories were not available in the inspected local look directories, preventing trajectory-identity comparison across those looks.
- No source-provider deployment fingerprint/system fingerprint was found in the step-300 sidecars.
- I did not estimate R2 false-pause probability under a reused-control covariance model; that would require a prospectively specified statistical amendment and simulation assumptions.
- I did not evaluate T5/T6, open holdout data, or opine on final scientific promotion.
- I did not authorize E4, the 400 look, R3/R4@400, T5, holdout, 401+, or any GPU/provider operation.

## Final recommendation to owner

The cost saving is substantial but not worth changing the measurement protocol at the highest-consequence remaining look. **Pay for a fresh ckpt720 arm at 400, pay for the fresh 96×1 ckpt720 R3/R4 collect, and pay for a fresh baseline at 500/terminal.** If recurring cost remains unacceptable after the frozen program, redesign the next program prospectively around a common-control or interleaved-control scheme with explicit covariance and provenance, rather than treating an old realized ledger as a transparent cache.
