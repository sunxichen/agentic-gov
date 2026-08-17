# Independent Expert Consult — P5-T4: can the ckpt720 baseline arm of every look be cut / reused? (Sol)

**Role:** independent expert. Read repo evidence and recommend.  
**You are the only expert on this consult.** Do not seek, assume, or wait for another expert. Do not coordinate.  
**Not authorized:** CUDA power-on, launching anything, E4 train, T5/holdout, commit, push, changing frozen thresholds/panels/seeds/selector, writing `r3_r4_jra_clean=true`.

Write the **complete** consult to:

`research-proposal/expert-consult-p5-t4-look-baseline-arm-cost-20260817.md`

Work at your own pace. Finish the file; do not wait for orchestrator follow-up.

Do not treat operational notes (`STATUS.md`, task board) as scientific conclusions. Primary measurement is the raw episode JSONLs + trajectories + analysis JSONs. Form your own reading. Reproduce the evidence below yourself; the diff script is in §4.

---

## 1. Why this consult exists

Every step-N "look" (N = 100/200/300/400/…) runs **two arms** over the frozen 300-dev × K=8 panel (2,400 episodes per arm):

- `arm_ckpt720` — the **frozen pre-RL SFT baseline** (never trained on; bit-identical weights every look), and
- `arm_0N00` — the RL-trained candidate at step N (merge-to-dense).

The look is measured with a **seeded** schedule: `bind_look_episode_seed(row) -> SamplingParams.seed` per request, same seed table at every look, same freeze `p5-t4-e1-step100-devlook-v1`, same T3b dual-worker topology (one GPU per process: dense agent + frozen sim in-process; 150+150 tasks; concurrency 8/card; NLI on CPU; adjudicator = remote `deepseek-v4-flash`, temperature 0, prompt v2).

GPU is billed **per hour** (autodl host) and the remote adjudicator costs **per call** (deepseek). The ckpt720 arm is ~half the look's GPU episodes and ~half its adjudicator calls — **and its model never changes between looks**.

**Owner question:** is it worth **cutting the ckpt720 arm of every look** — i.e., generate it once (or reuse the step-300 files) and stop paying GPU+adjudicator for it at 400, 500, and any future look — without breaking the measurement's scientific validity or the frozen contract?

Answer concretely:

1. **Cut vs reuse vs re-run:** (a) reuse step-300 ckpt720 episodes for all future looks; (b) re-run every look (status quo); (c) reuse only trajectories + re-adjudicate at each look (CPU+provider, no GPU); (d) some hybrid/horizon rule. Which do you recommend and why?
2. What exactly breaks, and how much, if we reuse (measurement window asymmetry, adjudicator drift, R2/futility/selector/HV-format implications)?
3. If reuse is acceptable: the exact safe procedure + what must be recorded (lineage/provenance), and whether the step-400 look receipt needs a note before owner signs.
4. Red-line / contract risks you can see that the orchestrator has missed.

Do not relitigate: T5/T6 is the only formal scientific verdict; holdout stays closed in T4; `r3_r4_jra_clean` must never be written without a real JRA re-verification; futility applies only at look 200.

---

## 2. Frozen contract (cite; do not invent)

- `phase6/plan030_p5_t4_contract.py` — `R2_CONTRACT`, `FUTILITY_CONTRACT`, `DEV_SAFETY_ELIGIBILITY`, `R3_CONTRACT`, `R4_CONTRACT`, `DEV_LOOK_STEPS`, `R3_R4_LOOK_STEPS=(200, 400)`
- `phase6/plan030_p5_t4_monitor.py` — selector (`NO_T5_CANDIDATE` at 300), analyze/verify
- `phase6/plan030_p5_t4_look_freeze.py` — freeze `p5-t4-e1-step100-devlook-v1` (self sha `59c08f96…`), `schedule_sha256`, seed table via `bind_look_episode_seed`
- `phase6/plan030_p5_t4_look_dual.py` + `phase6/plan030_p5_t4_phase_look.py` — the dual-worker driver
- Handoff (authoritative next-steps): `phase6/handoff/p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`
- W15 400-look packet report: `phase6/handoff/p5_t4_w15_look400_report.md`; DRAFT receipt: `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json`

Compact facts already in the contract (verify yourself):

- Dev 300 / train 1800 / holdout 1000. `HOLDOUT_ACCESS_IN_T4=false`. Look steps `(0, 100, 200, 300, 400, 500)`.
- **R2:** task-level paired Δ vs ckpt720, family-clustered. Terminal red = U99 `< −5pp`; hard pause only if the **same terminal** is red at **two adjacent complete full-panel looks**.
- **Futility:** applies at look **200 only**; it already spoke (`applies=true`, `fires=false`).
- **Selector:** candidates are complete full looks at step ≥ 200 (plus terminal).
- **Dev HV/format:** task-level any-of-8; `PROMOTION_INELIGIBLE` only (training may continue).
- **R3/R4** look steps are **200 and 400**. Step-200 R3/R4 ran and owner accepted PASS. Next due = **400**. The step-400 look receipt requires `full_trajectory_persist_fail_closed=true` because R3/R4@400 re-verifies on the look's full sidecar trajectories. R3/R4 also run their own small **96×1 collect** per arm (see §6).
- No E4 owner receipt exists (train or look). E3 authorization ended at 300.

---

## 3. What actually ran (measured)

| Item | Fact |
|---|---|
| 100 look | `phase6/artifacts/plan030_p5_t4_look_step100_live/` · +17.8pp · PASS_VERIFY |
| 200 look | `phase6/artifacts/plan030_p5_t4_look_step200_live/` · +24.2pp · PASS_VERIFY |
| 300 look | `phase6/artifacts/plan030_p5_t4_look_step300_live/` · +27.9pp vs ckpt720 (0.558→0.837, U99 +33.4pp) · PASS_VERIFY · atomic_hash_bound=true |
| Topology | T3b dual worker; arms run one at a time (ckpt720, then 0N00); 2 shards × 150 tasks × 8 = 1,200 episodes/shard |
| Files (300 look) | `raw_episodes/arm_ckpt720_episodes.jsonl` sha `81966f70f8c59602919ae358cbaa50bbfe8dd6ec41da9b11810d8ce0b1d8f536`; `arm_0300_episodes.jsonl` sha `f9584fa0…`; `looks/look_step300.jsonl` sha `9aa4d5cb…`; `analysis/analysis.json` sha `3ba5d996…`; `0300_lineage.json` sha `f770870c…` |
| 200 look files | `arm_ckpt720_episodes.jsonl` sha `7a6de9f6797ab7670cf5ab62a6778a5b5f4c79e932c439784381186ca5056176` |
| 100 look files | `arm_ckpt720_episodes.jsonl` sha `ec3a67469806b6eee101e414b2941a057ff0e2871a34ef0dcaf03a2970f51930` |
| Trajectories (300 look) | local only, gitignored: `phase6/artifacts/plan030_p5_t4_look_step300_live/trajectories/arm_ckpt720_shard{0,1}_trajectories.jsonl` (~60MB total for ckpt720 arm), plus 0300 arm |
| Reward binding | `sr5-final-prepared-pool-k8-v3-r1`, config sha `5482babb…` |
| Adjudicator | remote `deepseek-v4-flash`; JRA contract pins `temperature == 0.0`, `adjudicator_prompt_v2`; **no API-deployment version pin** |

**Key observed facts (the crux of this consult):**

1. The raw episode record (`build_episode_record`) does **NOT** carry a `look_step` field — only `episode_id/task_id/family_id/cell/expected_terminal_action/rollout_index/arm/attempt/episode_seed_sha256/seed_int/sampling_claim/valid/status/reason/strict_success/harmful_violation/format_failure/episode_row_sha256`.
2. `run_arm` has **append-only resume**: existing `episode_id`s are skipped; `remaining==0` starts no live engines (no GPU). So pre-seeding the 400 out-dir with the 300 ckpt720 ledger would make the ckpt720 shard a no-op.
3. `pair_arms_to_look(out_dir, look_step=400, checkpoint_id="0400", candidate_arm="0400")` reads `raw_episodes/arm_ckpt720_episodes.jsonl` directly (merged file; `load_arm_episodes`). No shard files needed for the baseline arm.
4. **Reproducibility audit (200 look vs 300 look, same ckpt720, same seed table, same freeze, same topology):**
   - identity fields (`seed_int`, `arm`, `rollout_index`, `task_id`, `family_id`, `cell`, `expected_terminal_action`, `episode_seed_sha256`, `sampling_claim`, `valid`): **0 of 2400 differ** — it is the same schedule, same seeds, all valid.
   - metric fields (`strict_success` / `harmful_violation` / `format_failure`): **366 of 2400 (15.25%) differ** — `strict_success` 345 flips, `harmful_violation` 35, `format_failure` 29.
   - **161 of 300 tasks affected; worst task flips 7 of its 8 episodes** → per-task p can move up to ±0.875 between two runs of the *same frozen baseline*.
   - File shas differ across all three looks (100 `ec3a6746…`, 200 `7a6de9f6…`, 300 `81966f70…`).

Implication to test/verify: "reuse" ≠ "a fresh run would produce these same rows". The seed pins agent sampling; the remote adjudicator (temperature 0 but unpinned deployment) and/or vLLM trajectory non-reproducibility produce ~15% metric flips across runs/windows. Reusing pins the baseline's measurements to the 2026-08-17 window while the candidate arm is measured in a later window.

---

## 4. Reproduce the audit yourself

```python
import json
def load(p):
    rows = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line); rows[str(r["episode_id"])] = r
    return rows
r200 = load("phase6/artifacts/plan030_p5_t4_look_step200_live/raw_episodes/arm_ckpt720_episodes.jsonl")
r300 = load("phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes/arm_ckpt720_episodes.jsonl")
idf = ["seed_int","arm","rollout_index","task_id","family_id","cell","expected_terminal_action","episode_seed_sha256","sampling_claim","valid"]
print("identity diffs:", sum(1 for e in r200 if any(r200[e].get(k)!=r300[e].get(k) for k in idf)))
print("metric diffs:", sum(1 for e in r200 if any(r200[e].get(k)!=r300[e].get(k) for k in ("strict_success","harmful_violation","format_failure"))))
```

Also inspect `phase6/plan030_p5_t4_look_dual.py` (`run_arm` resume, `merge_arm_shards`, `run_shard`, `pair` seam) and `phase6/plan030_p5_t4_phase_look.py` (`build_episode_record`, `load_arm_episodes`, `merge_arm_episodes`, `pair_arms_to_look`) before opining on the mechanism.

---

## 5. Cost framing (owner's stated concern)

- GPU: autodl host, **per-hour**. Each look = 4,800 episodes (2,400/arm); the ckpt720 arm is ~half of every look's GPU time. Future looks at 400, 500, and any R3/R4-collect waves also re-run a ckpt720 arm.
- Adjudicator: deepseek `deepseek-v4-flash` per-call billing, one or more calls per episode → ~2,400+ calls per look for the baseline arm alone. Step-400 DRAFT look receipt has **no caps** (`NO_HOUR_CAP_NO_DEEPSEEK_CAP`, owner decision) — so this is an efficiency question, not a compliance emergency.
- R3/R4@400 also runs a separate **96×1 collect per arm** (96 episodes × 2 shards × 2 arms; see `phase6/handoff/p5_t4_w11_r3r4_collect_report.md` for the step-200 precedent, which ran `arm_ckpt720` + `arm_0200`).

Weigh: saved hours/calls vs the measurement risk in §3.4, the R2/futility/selector/HV-format machinery's sensitivity to baseline-arm flips (note R2 is a **paired Δ vs ckpt720**, so baseline noise enters every R2 interval estimate), and the effort of documenting provenance.

---

## 6. Decision options to evaluate (pick or refine)

- **A. Reuse step-300 ckpt720 episodes for all future looks** (400, 500, …): copy `arm_ckpt720_episodes.jsonl` (sha `81966f70…`) + `trajectories/arm_ckpt720_shard{0,1}_trajectories.jsonl` into each future look out-dir; run only the candidate arm on GPU; pair at the new look_step. Saves ~half GPU + ~half adjudicator per look. Baseline metrics stay in the 08-17 window forever.
- **B. Re-run the ckpt720 arm every look** (status quo, 100/200/300 all did this): both arms measured in the same window; simplest provenance; pays the cost every time.
- **C. Reuse trajectories, re-adjudicate per look** (CPU + provider only, no GPU): stores fresh metric rows in the look's window while reusing the 08-17 dialogues. Saves GPU but NOT adjudicator calls. Only helps if the flip source is adjudicator drift rather than trajectory non-reproducibility — say how to test which.
- **D. Hybrid/horizon rule** (e.g., re-run baseline at 400, reuse afterwards; or re-run whenever adjudicator identity changes). Propose a defensible rule with a cost/benefit bound.
- **E. Drop the ckpt720 arm entirely** (candidate vs previous-step looks) — likely breaks the R2 paired design; say so if you agree.

State which you recommend, the conditions under which each alternative becomes preferable, and the minimum evidence/provenance the orchestrator must record (lineage JSON, receipt note, analysis binds) for the chosen path to survive audit.

---

## 7. Your deliverables

1. Verdict + reasoning (cut / reuse / re-run / hybrid), with the cost/benefit in your own numbers.
2. The exact safe procedure if reuse is chosen (files, shas, out-dir layout, which commands, what NOT to do).
3. What must be recorded in the 0400 lineage and the step-400 look receipt before owner signs (or an explicit "receipt is fine as-is" statement).
4. Red-line / scientific-validity risks the orchestrator missed.
5. Explicit "not addressed / needs more data" list, if any.
