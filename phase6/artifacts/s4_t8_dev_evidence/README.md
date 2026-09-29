# S4 / T8 Dev freeze evidence

Date: 2026-07-18
Branch: `sunxichen/phase6-rl-exp`
Dev freeze status: **COMPLETE** (scientific freeze parent pinned)
CUDA status: **operational recovery pending** — prior attempt FAIL_CLOSED;
fresh local-disk 50-step run authorized (see recovery note)

## Three-field lineage contract (fail-closed; no self-hash)

A Git commit **cannot** embed its own final hash. Therefore remote
`.dev-lineage` is **not** required to equal `packet_freeze_commit`.

| Field | Value | Role |
|---|---|---|
| `implementation_base` | `e5fa874aa88dfdfce217835e6ff166bd62708b40` (`e5fa874`) | Reviewed **code** base only |
| `packet_freeze_commit` | `52d2667eb0f8693a3363ab215392c72ab7f3b184` (`52d2667`) | Committed **scientific freeze parent** that introduced S4 ticket/packets/evidence |
| `sync_lineage` | `ORCHESTRATOR_SUPPLIED_AT_RSYNC` | Clean Dev HEAD of the recovery/lineage-pin commit; orchestrator sets `EXPECTED_SYNC_LINEAGE` at rsync and writes the **same** value to remote `.dev-lineage` |

### Runtime equality (CUDA)

1. `.dev-lineage` == orchestrator-supplied **`EXPECTED_SYNC_LINEAGE`** (full 40-hex).
2. `EXPECTED_SYNC_LINEAGE` ≠ `implementation_base`.
3. Packet **contents** match `s4_t8_packet_manifest.sha256` (independent of commit self-hash).
4. Freeze lock `packet_freeze_commit` == `52d2667eb0f8693a3363ab215392c72ab7f3b184`.

**Forbidden / impossible:** requiring `.dev-lineage == packet_freeze_commit` for the pin commit itself.

## Operational recovery (2026-07-18) — owner decision

### Immutable failed attempt

| Field | Value |
|---|---|
| Run | `s4_t8_b2_20260718_063357` |
| Remote | `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357` |
| Compact import | `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/` |
| Verdict | **FAIL_CLOSED** (immutable) |
| Crash | `minloop_launcher` rc=139 SIGSEGV after step 11 gather+pack |
| Main frame | `datasets/arrow_dataset.py:2848` `_getitem` |
| History | 11/50; selection_audit 96/400 |
| Checkpoints 0010/0011 | forensic only — **never resume** |
| Eval | **blocked** (not started) |

### Recovery train constraints

1. **Active run root:** `/root/autodl-tmp/agentic-gov-runs` (local disk).
2. **No** network-FS symlink for ART / tensors / checkpoints / W&B / Triton / tmp.
3. **`/root/autodl-fs`:** archive-only after stop (compact evidence + successful
   final adapter hash; adapter payload only if needed for DR). No per-step
   training I/O on network FS.
4. Fresh SFT cold start; **exactly 50 total** outer steps; seed/K/LR/KL/pool/F1/F2/A3/fuses **unchanged**.
5. **One** bounded automatic retry for same operational/runtime class only:
   new `RUN_NAME` + new `ART_MODEL_NAME` from SFT; preserve compact failure
   evidence; release/reclaim lease; never count partial steps. Max 1 automatic
   retry. Second failure / scientific-quality fuse / OOM / hash-lineage-secret /
   ambiguous → fail-closed for owner.
6. **No** source-code change; **no** Arrow dummy-dataset patch in this recovery.
7. **No** eval / F5 / T12 / S5+; **no** historical verdict rewrite.

## Packet content manifest

`s4_t8_packet_manifest.sha256` hashes (paths relative to repo root):

- `phase6/cuda-packets/T8-B2-RUN/task_packet.md`
- `phase6/cuda-packets/T8-B2-EVAL/task_packet.md`
- `phase6/tickets/tickets-phase6-s4-t8-b2-20260718.md`
- `phase6/artifacts/s4_t8_dev_evidence/s4_t8_dev_freeze_lock.json`
- `phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.summary.json`
- `phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.jsonl`
- `phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.shard_gpu0.jsonl`
- `phase6/artifacts/s4_t8_dev_evidence/t8_hard_val_bootstrap_panel.shard_gpu1.jsonl`
- `phase6/artifacts/s4_t8_dev_evidence/f2_50step_replay.json`
- `phase6/artifacts/s4_t8_dev_evidence/README.md`

**Excluded:** the manifest itself; stage plan; failed-run compact import tree
(has its own `artifact_manifest.sha256`).

## Purpose

Dev-side readiness + executable freeze for owner-approved Phase 6 **S4**:

1. `cuda-t8-b2-run` — 50-step Tier 1 B2 GRPO train (fresh local recovery)
2. archive / handoff
3. `cuda-t8-b2-eval` — hard val + old val dual eval + bootstrap gate
   (**blocked** until operational 50/50 handoff)

## Artifacts

| File | Role |
|---|---|
| `s4_t8_dev_freeze_lock.json` | Machine-readable freeze: lineage, start/step, pool, eval, sequencing, operational recovery |
| `s4_t8_packet_manifest.sha256` | Fail-closed content hashes for CUDA preflight |
| `f2_50step_replay.json` | Offline F2 selection replay for **50** steps, seed `20260609` (observational) |
| `t8_hard_val_bootstrap_panel.jsonl` | 180-task hard-val primary panel + family cluster ids |
| `t8_hard_val_bootstrap_panel.shard_gpu0.jsonl` | Sorted `task_id` shard 0..89 |
| `t8_hard_val_bootstrap_panel.shard_gpu1.jsonl` | Sorted `task_id` shard 90..179 |
| `t8_hard_val_bootstrap_panel.summary.json` | Counts, SHAs, T6 baseline pointers |

## Frozen scientific decisions (unchanged)

### Start checkpoint = SFT (not T4-R2 final)

- Identity: `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`
- Path: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`

### Steps = **50 total** outer steps from SFT (not additional)

| Correct | Forbidden |
|---|---|
| `TRAIN_STEPS=50` total on a **fresh** ART model name | 50 additional on top of T4-R2’s 15 |
| Cosine LR over these 50 steps `1e-5 → 3e-6` | Resume ART state / adapter from T4-R2 run |
| Fresh recovery after FAIL_CLOSED attempt | Resume failed-run checkpoints 0010/0011; count partial steps |

### Pool / train surface = post-R3 + F1 + F2/A3

- Pool: `learnability-v2-6dcd1ed7-r3-2af03118`
- Route SHA: `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3`
- Overlay SHA: `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab`
- F1 `PHASE6_LOSS_NORM_N=2560`; F2 desat + A3 canary contract
- Seed `20260609`, K=8, groups_per_step=8, fractions 0.8/0.1/0.1

### 50-step offline reference (observational)

| Metric (50-step) | Value |
|---|---:|
| gradient expected all-pass | 0.04416 |
| gradient expected all-fail | 0.02222 |
| selection core / easy / curriculum | 349 / 51 / 0 |

### Eval = hard val primary (K=8) + old val canary (K=8)

Primary gate: family-clustered 95% CI LB of mean hard-val task-level
Δ(rollout success B2 − SFT) **> 0**.

### No F5 / no S5+ / no T12 in B2

## Code gap audit

**No repository code change required** for the frozen train/eval path on
`implementation_base`. Train/eval stack already supports T8. Operational
recovery does **not** patch source or Arrow datasets.

## Upstream verdicts (immutable)

| Stage | Verdict |
|---|---|
| S3 T4-B1 | rejected |
| S3-R T4-R | rejected |
| S3-R2 T4-R2 residual gate-v1 | **REJECT frozen unchanged** |
| S3-R3 A4 paired-eval | **accepted under A4** |
| S4 first CUDA attempt `s4_t8_b2_20260718_063357` | **FAIL_CLOSED** (operational; not a scientific REJECT rewrite) |

## Packets / ticket

- Ticket: `phase6/tickets/tickets-phase6-s4-t8-b2-20260718.md`
- Run packet: `phase6/cuda-packets/T8-B2-RUN/task_packet.md`
- Eval packet: `phase6/cuda-packets/T8-B2-EVAL/task_packet.md`
- Failed attempt evidence: `phase6/artifacts/s4_cuda_evidence/t8_b2_failed_20260718_063357/`

## Next (CUDA / orchestrator)

1. Commit this operational recovery edit tree → that commit hash becomes **`sync_lineage`**.
2. Orchestrator rsync (no `--delete`) and write remote `.dev-lineage` =
   `EXPECTED_SYNC_LINEAGE` = that clean Dev HEAD.
3. Verify packet manifest → **only** `cuda-t8-b2-run` on **local**
   `/root/autodl-tmp/agentic-gov-runs`, fresh SFT, 50 total steps.
4. Do **not** delete remote failed run until imported evidence is reviewed.
