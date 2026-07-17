# S3-R3 / Amendment A4 Dev evidence

Dev-side freeze for the post-T4-R2 recovery path. CUDA server may be powered
off while these artifacts are prepared; no remote access or CUDA execution is
required to validate them.

## Frozen recovery panel

| Artifact | Role |
|---|---|
| `t4r2_paired_eval_recovery_manifest.jsonl` | Unique selected tasks from imported T4-R2 `selection_audit.jsonl` |
| `t4r2_paired_eval_recovery_manifest.summary.json` | Counts, SHA lineage, cluster-source histogram |
| `t4r2_paired_eval_split_manifest.jsonl` | Free-rollout split manifest (114 rows) |
| `t4r2_paired_eval_split_manifest.shard_gpu0.jsonl` | Frozen GPU0 shard (57 tasks, sorted task_id) |
| `t4r2_paired_eval_split_manifest.shard_gpu1.jsonl` | Frozen GPU1 shard (57 tasks) |
| `t4r2_paired_eval_split_manifest.shards.summary.json` | Shard method + SHA lineage |
| `t4r2_t7_hard_tasks_supplemental.jsonl` | **17** T7 hard canonical tasks (not in Stream1) |
| `t4r2_t7_hard_tasks_supplemental.summary.json` | Supplemental lineage / SHA |

Verified counts (fail-closed):

- **99** unique gradient-eligible non-canary tasks (primary panel)
- **15** unique canary tasks (observational only)
- Core exposures total **105** (= 15 steps × 7 non-canary groups/step)
- Canary exposures total **15** (= 1 canary/step)

Source audit: `phase6/artifacts/s3r2_cuda_evidence/t4r2/selection_audit.jsonl`

Route: `phase6/artifacts/learnability_v2/learnability_v2_route.jsonl`
(SHA `38163fad…0af3`)

Cluster keys prefer `family_id` → `pair_id` → `singleton:{task_id}`. Sparse
family metadata is expected; singletons are the conservative default.

## Checkpoint lineage (from T4-R2 compact evidence)

| Arm | Identity | Hash / path note |
|---|---|---|
| SFT start | `merged_4b_ckpt720` | Pre-RL SFT; same as T4-R2 start |
| T4-R2 final | remote adapter step 0015 | SHA-256 `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98` |

Final weights remain remote-only; compact evidence stores the hash only.

## Historical verdict (immutable)

T4-R2 under frozen residual gate v1:

- **REJECT** (`mean residual(11–15) = -0.108705 ≤ 0`)
- Operational gates: pass
- Efficacy: **INCONCLUSIVE** under A4 prospective reframing
- Do **not** rejudge or rewrite compact residual evidence

## Code seams

- Matched residual telemetry (diagnostic): `phase6/art/train_grpo.py` +
  `PHASE6_A4_RESIDUAL_ACCOUNTING` / `LEARNABILITY_OUTCOME_AUDIT_PATH`
- Paired eval analyzer: `phase6/paired_checkpoint_eval.py`
- Packet: `phase6/cuda-packets/S3-R3-A4-PAIRED-EVAL/task_packet.md`
- Ticket: `phase6/tickets/tickets-phase6-s3r3-a4-recovery-20260717.md`
