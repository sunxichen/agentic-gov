# Phase 6 S4-R2 SR3 CUDA Task Packet — K=16 s1_recheck

> **Status: `DRAFT_NOT_CUDA_READY`.**
> Do **not** claim a lease or launch free_rollout until:
> 1. An **atomic freeze commit** exists (K=8 evidence + this corrected K=16 draft), then a
>    **promotion commit** pins that SHA, and
> 2. Orchestrator promotes the packet and grants CUDA power-on + Phase 6 GPU lease.

## Governance

| Item | Status |
|---|---|
| K=8 stratified probe | **PASSED** (immutable evidence) |
| K=16 s1_recheck | **REQUIRED / PENDING** (this draft packet) |
| SR4 | **not started** |
| SR5 | **not started** |
| FWR curriculum concentration | verified diagnostic only (not an SR5 start) |
| hard_train_v2 pool | **immutable** |
| K=8 evidence tree | **immutable** |

## Scope

Execute **only** fresh K=16 free-rollout on the 18-task s1_recheck queue, then
fail-closed overlay onto K=8 classification (new output dir).

Do **not** train, start SR4+, generate final holdout, alter K=8 evidence, or
modify `phase6/data/hard_train_v2/`.

- Ticket: `SR3`
- Execution unit: `S4-R2-SR3-K16-S1-RECHECK`
- `implementation_base`: `fd7eed7d4ef073d58dee2662cf06cf7a9c704abc` (Commit B)
- `commit_a_pool`: `8f020b4dfff40cbd279faeff95a345cd40c76fce`
- `cuda_power`: **OFF**
- `cuda_ready`: **false** (DRAFT)

## Frozen probe contract (same as K=8 except K and N)

- Checkpoint: `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`
- K: **16** (fresh rollouts; no reuse of K=8 trajectories)
- Pass criterion: `strict_success` (`strict_success==1`)
- Candidates: **18**
- Total rollouts: **288** (= 18 × 16)
- Shards: **2 × 9 tasks** (sorted `task_id`, `i % 2`)
- Sampling/models: identical to K=8 packet

## Inputs

| Artifact | Path | SHA256 |
|---|---|---|
| hard_tasks (immutable) | `phase6/data/hard_train_v2/hard_tasks_v2.jsonl` | `b6db8a11fedef31af320a12e2fa66fa3b274ebbd6613d8ea307d25b3425bddbd` |
| generation_manifest | `phase6/data/hard_train_v2/generation_manifest.jsonl` | `cfecf851eae0e468def11f17d4cf1646fd59e208287432ba33e6951e356f8ec6` |
| candidate_manifest | `phase6/data/hard_train_v2/sr3_candidate_manifest.jsonl` | `df5fa088ea4b1be9facd6a2b43a0dad5fdf589099d7d3dd4e499c32a42a712f4` |
| K=8 s1_recheck queue | `.../classification/s1_recheck_queue.jsonl` | `351fb4f9f6f3eba950ac21bdfa9035cbf57f2251ab0619825843d27ac612aaeb` |
| K=16 candidate (joined) | `phase6/artifacts/s4r2_sr3_dev_evidence/k16_s1_recheck_draft/k16_s1_candidate_manifest.jsonl` | (see write_hashes) |
| K=16 staging tasks | `.../k16_stream1_staging_tasks.jsonl` | (see write_hashes) |

## Cell composition (18 s1 tasks)

- `loan_repayment_query|Escalate`: **1**
- `loan_repayment_query|Finish`: **13**
- `withdrawal_for_purchase|Finish`: **1**
- `withdrawal_for_purchase|FinishWithRefusal`: **3**

## Required execution shape (after promotion + power-on + lease)

1. Verify the four input hashes above.
2. Stage Stream1: 18 hard tasks only → `agent_sft_main.jsonl`.
3. Deterministic 2-way shard split (precomputed manifests in draft/shards/).
4. Run free_rollout_eval on GPU0/GPU1 with K=16 contract.
5. Merge sidecars/details; fail closed on missing/duplicate rows (18 / 288).
6. Run `overlay_s1_k16_routes.py` → effective routes; **preserve K=8 originals**.
7. Record effective K=16 outcomes; s1_recheck remaining must be 0.

## Routing (K=16 s1)

- `success_count >= 1` → direct_rl (effective)
- `success_count == 0` → curriculum (effective)

## Stop conditions

- Packet still `DRAFT_NOT_CUDA_READY` / missing freeze commit SHAs
- CUDA still off / no Orchestrator power-on / no lease
- Any input hash mismatch
- Any attempt to modify pool or K=8 evidence
- Any attempt to start SR4/SR5 or train

## Freeze lineage (minimal)

1. **Atomic freeze** — one commit containing K=8 evidence + this corrected K=16 draft → `freeze_sha`
2. **Promotion** — one commit pinning `freeze_sha` and promoting status to `CUDA_PACKET_FROZEN_AWAITING_POWER_ON`

## Overlay (required detail args)

Fail-closed overlay requires `--detail` (288 rows / 16 indices × 18 tasks) plus K=16 sidecars.
`output-dir` must not equal or nest under the immutable K=8 `classification/` directory.
Standalone script uses `parents[5]` repo root; `PYTHONPATH` unset `--help` works.
