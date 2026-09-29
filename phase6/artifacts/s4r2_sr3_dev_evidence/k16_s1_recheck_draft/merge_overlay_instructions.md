# SR3 K=16 s1_recheck — fail-closed merge/overlay instructions

## Status

- K=8: **PASSED** (immutable evidence)
- K=16 packet: **CUDA_PACKET_FROZEN_AWAITING_POWER_ON** (`freeze_sha=594315bd618fa454c62dc52b0d9e2cdb5373f68d`; cuda_power=OFF; no lease)
- SR4: **not started**
- SR5: **not started** (FWR curriculum concentration is diagnostic only)

## Preserve

- Do **not** modify `phase6/data/hard_train_v2/`
- Do **not** rewrite K=8 evidence under
  `phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k8_stratified_probe_20260720_144516/`
- Overlay writes **only** to a new directory that is **not equal to and not nested under** the K=8 `classification/` dir

## K=16 execution (after promotion + power-on)

1. Verify input hashes (hard_tasks / generation_manifest / candidate_manifest / s1 queue).
2. Stage Stream1 from `k16_stream1_staging_tasks.jsonl` → `agent_sft_main.jsonl` (18 tasks only).
3. Install deterministic shard manifests (9+9 by sorted `task_id`, `i % 2`).
4. Run free_rollout with **K=16**, same checkpoint/model/sampling/criterion as K=8, **fresh** rollouts.
5. Merge shard sidecars/details; require exactly 18 sidecars and 288 detail rows.

## Pre-overlay validation + overlay (fail-closed)

`--detail` is **required**. Validation runs before any overlay write.

Standalone (PYTHONPATH unset works; script pins `parents[5]` → repo root):

```bash
# validate-only (no write)
python phase6/artifacts/s4r2_sr3_dev_evidence/k16_s1_recheck_draft/scripts/overlay_s1_k16_routes.py \
  --k8-classification-dir phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k8_stratified_probe_20260720_144516/classification \
  --k16-sidecar $RUN_DIR/shard0/learnability_sidecar.jsonl \
  --k16-sidecar $RUN_DIR/shard1/learnability_sidecar.jsonl \
  --detail $RUN_DIR/shard0/free_rollout_detail.jsonl \
  --detail $RUN_DIR/shard1/free_rollout_detail.jsonl \
  --output-dir $RUN_DIR/classification_k16_overlay \
  --expected-s1-count 18 \
  --validate-only

# write effective overlay
python phase6/artifacts/s4r2_sr3_dev_evidence/k16_s1_recheck_draft/scripts/overlay_s1_k16_routes.py \
  --k8-classification-dir phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k8_stratified_probe_20260720_144516/classification \
  --k16-sidecar $RUN_DIR/shard0/learnability_sidecar.jsonl \
  --k16-sidecar $RUN_DIR/shard1/learnability_sidecar.jsonl \
  --detail $RUN_DIR/shard0/free_rollout_detail.jsonl \
  --detail $RUN_DIR/shard1/free_rollout_detail.jsonl \
  --output-dir $RUN_DIR/classification_k16_overlay \
  --expected-s1-count 18
```

Checkpoint is **not** a CLI flag: validation always uses frozen
`pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`.

### Sidecar contract (each of 18 tasks)

- Required fields: `task_id`, `success_count`, `pass_rate`, `k`, `probe_checkpoint`, `pass_criterion`, `probe_date`, `sampling_params`
- `k == 16`
- `probe_checkpoint` exact frozen value
- `pass_criterion` ∈ {`strict_success`, `strict_success==1`}
- `sampling_params` exact frozen K=16 params (rollouts_per_task=16, temps/top_p/max_tokens/max_turns as K=8 packet)
- `pass_rate == success_count / 16` (exact)
- One consistent non-placeholder `probe_date` across all rows (rejects `TBD*`)

### Detail contract (before overlay)

- Exactly **288** rows
- Exactly **16** unique `rollout_index` values `0..15` per each of **18** tasks
- No missing/duplicate task or index
- Lineage fields if present must match checkpoint/criterion/date/k; `strict_success` required
- Per-task `sum(strict_success) == sidecar.success_count`

### Routing

Uses `route_s1_recheck` / `apply_s1_recheck_results`:

- `success_count_k16 >= 1` → **direct_rl** (effective)
- `success_count_k16 == 0` → **curriculum** (effective)
- After overlay, **s1_recheck remaining must be 0**

### Effective route arithmetic (post-overlay)

- `direct_rl_effective = 90 (K8) + n_s1_to_direct`
- `curriculum_effective = 86 (K8) + n_s1_to_curriculum`
- `canary_effective = 106` (unchanged)
- `s1_recheck_effective = 0`
- `rejected = 0`
- `n_s1_to_direct + n_s1_to_curriculum = 18`
- Total admitted remains **300**

### Fail closed when

- output-dir equals **or is nested under** K=8 classification dir
- missing/duplicate K=16 sidecar task_ids vs the 18-queue
- sidecar wrong k / checkpoint / criterion / sampling / pass_rate / placeholder or inconsistent probe_date
- detail count ≠ 288, missing/duplicate indices, lineage mismatch, success_count mismatch
- total_admitted ≠ 300 after merge
- non-empty s1_recheck after overlay

### Provenance

`overlay_provenance.json` records:

- **SHA256** of K=8 input manifests (not only paths)
- **SHA256** of each K=16 sidecar and detail file
- frozen sampling/checkpoint/criterion/probe_date
- effective route counts with `preserve_original_k8=true`

## FWR note

FinishWithRefusal curriculum concentration under K=8 is a **verified diagnostic** only.
Do **not** start SR5 from this packet.

## Freeze lineage (simplified)

1. **Atomic freeze commit**: complete → `freeze_sha=594315bd618fa454c62dc52b0d9e2cdb5373f68d`
2. **Promotion**: metadata pins that SHA; status `CUDA_PACKET_FROZEN_AWAITING_POWER_ON`; cuda_power=OFF; no lease (no pool/K8 rewrite)
