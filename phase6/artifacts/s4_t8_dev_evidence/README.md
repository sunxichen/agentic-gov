# S4 / T8 Dev freeze evidence

Date: 2026-07-18
Branch: `sunxichen/phase6-rl-exp`

## Two-commit lineage contract (fail-closed)

| Field | Value | Role |
|---|---|---|
| `implementation_base` | `e5fa874` (`e5fa874aa88dfdfce217835e6ff166bd62708b40`) | Reviewed code base at clean HEAD when this freeze content was authored. **Does not** contain uncommitted S4 ticket / packets / this evidence tree. |
| `packet_freeze_commit` | `TO_BE_PINNED_AFTER_FREEZE_COMMIT` | Placeholder for the follow-up commit that will contain executable S4 ticket + T8 packets + this evidence. **CUDA sync HEAD** and **`.dev-lineage`** must equal this value after pin. |

**Do not** claim `e5fa874` is the CUDA rsync HEAD or complete packet freeze lineage.
**CUDA sync / power-on / execution remain blocked** until a lineage-pin commit
replaces `TO_BE_PINNED_AFTER_FREEZE_COMMIT` everywhere with the real freeze
commit hash. Run/eval packets must **abort** if the placeholder remains.

CUDA server is **off** for this freeze. No SSH, sync, lease, or runtime claim
beyond paths already frozen in prior governed packets/evidence.

## Purpose

Dev-side readiness audit + draft executable freeze for owner-approved Phase 6 **S4**:

1. `cuda-t8-b2-run` — 50-step Tier 1 B2 GRPO train
2. archive / handoff
3. `cuda-t8-b2-eval` — hard val + old val dual eval + bootstrap gate

## Artifacts

| File | Role |
|---|---|
| `s4_t8_dev_freeze_lock.json` | Machine-readable freeze: lineage contract, start/step, pool, eval, sequencing |
| `f2_50step_replay.json` | Offline F2 selection replay for **50** steps, seed `20260609` (observational) |
| `t8_hard_val_bootstrap_panel.jsonl` | 180-task hard-val primary panel + family cluster ids |
| `t8_hard_val_bootstrap_panel.shard_gpu0.jsonl` | Sorted `task_id` shard 0..89 |
| `t8_hard_val_bootstrap_panel.shard_gpu1.jsonl` | Sorted `task_id` shard 90..179 |
| `t8_hard_val_bootstrap_panel.summary.json` | Counts, SHAs, T6 baseline pointers |

## Frozen scientific decisions (resolved from governed evidence)

### Start checkpoint = SFT (not T4-R2 final)

- Identity: `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`
- Path: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
- Rationale: Spec **D17** clean attribution; all B1/B1-R/B1-R2 trains started from SFT;
  S3-R3 A4 already measured T4-R2 final vs SFT separately and remains accepted under A4.
  T8 primary claim is **B2 final vs SFT** on hard val, not “continue residual training.”

### Steps = **50 total** outer steps from SFT (not additional)

| Correct | Forbidden |
|---|---|
| `TRAIN_STEPS=50` total on a **fresh** ART model name | 50 additional on top of T4-R2’s 15 |
| Cosine LR over these 50 steps `1e-5 → 3e-6` | Resume ART state / adapter from T4-R2 run |
| New run under `/root/autodl-fs/agentic-gov-runs/` | Overwrite historical T4-R2 dir |

### Pool / train surface = post-R3 + F1 + F2/A3 (T4-R2 surface)

- Pool: `learnability-v2-6dcd1ed7-r3-2af03118`
- Route SHA: `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`
- Overlay SHA: `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`
- F1 `PHASE6_LOSS_NORM_N=2560` (F1-V accepted)
- F2 desat + A3 canary: selected/audited, **not** in gradient, **not** in drop-gate num/den
- Seed `20260609`, K=8, groups_per_step=8, fractions 0.8/0.1/0.1

### 50-step offline AF note (not a Dev blocker)

A3 offline F2 gates are defined on the **15-step** freeze
(`phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json`, accepted).

50-step offline replay (this dir) is **observational preflight only**:

| Metric (50-step) | Value |
|---|---:|
| gradient expected all-pass | 0.04416 |
| gradient expected all-fail | 0.02222 |
| selection core / easy / curriculum | 349 / 51 / 0 |

Runtime drop gates remain **actual** non-canary AF `< 5%` / AP soft `< 15%`.

### Eval = hard val primary (K=8) + old val canary (K=8)

Matches accepted T6 dual-val contract. Primary efficacy (A4-3 style):
family-clustered 95% CI lower bound of mean hard-val task-level
Δ(rollout success B2 − SFT) **> 0**. Hard val has 180 unique families →
family-clustered bootstrap equals task-level bootstrap.

### No F5 / no S5+ / no T12 in B2

F5 triad may be **recorded** post-run; F5 is **not implemented** and must not be
started. D8 / T12 rolling rescreen must not be enabled in B2.

## Code gap audit

**No repository code change required for this freeze.**

- Train path: identical to accepted T4-R2 stack with `TRAIN_STEPS=50`.
- Eval path: `free_rollout_eval` + `dual_val_report` metrics +
  `paired_checkpoint_eval.family_clustered_bootstrap_ci` /
  `evaluate_primary_superiority_gate` (run-local analyzer allowed, T6 pattern).
- `dual_val_report.bootstrap_ci` may remain structural/pending inside the dual-val
  report object; **primary efficacy lives in a separate T8 bootstrap report**.
- Implementation base for that code review: `e5fa874` (not the CUDA sync HEAD).

## Upstream verdicts (immutable)

| Stage | Verdict |
|---|---|
| S3 T4-B1 | rejected |
| S3-R T4-R | rejected |
| S3-R2 T4-R2 residual gate-v1 | **REJECT frozen unchanged** |
| S3-R3 A4 paired-eval | **accepted under A4** |

## Packets / ticket

- Ticket: `phase6/tickets/tickets-phase6-s4-t8-b2-20260718.md`
- Run packet: `phase6/cuda-packets/T8-B2-RUN/task_packet.md`
- Eval packet: `phase6/cuda-packets/T8-B2-EVAL/task_packet.md`

## Next (lineage pin before CUDA)

1. Commit this freeze content (ticket + packets + evidence + stage plan).
2. Replace `TO_BE_PINNED_AFTER_FREEZE_COMMIT` with that commit hash everywhere.
3. Commit the lineage-pin follow-up (or amend only if owner policy allows).
4. Only then: CUDA power-on → rsync **`packet_freeze_commit`** (no `--delete`) →
   `.dev-lineage` must match **`packet_freeze_commit`** → `cuda-t8-b2-run`.
