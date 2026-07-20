# Phase 6 S4-R2 SR3 CUDA Task Packet — Stratified K=8 Probe

> **Status: `CUDA_PACKET_FROZEN_AWAITING_POWER_ON`.**
> Packet/lineage is execution-ready (`cuda_ready=true`), but **CUDA power remains OFF**.
> Do **not** claim a lease or launch free_rollout until the Orchestrator grants
> explicit power-on + a Phase 6 GPU lease.

## Scope

Execute **only** the frozen SR3 hard-train-v2 stratified K=8 probe and A5
route classification via `merge_and_route_sr3.py`.

Do **not** train, run SR4–SR8, generate final holdout, alter S4/S4-R1 evidence,
or modify `phase6/data/hard_train_v2/` contents.

- Ticket: `SR3`
- Execution unit: `S4-R2-SR3-K8-STRATIFIED-PROBE`
- Dev feasibility: `PASS` (post-generation review ACCEPTED)
- `implementation_base`: `8f020b4dfff40cbd279faeff95a345cd40c76fce` (immutable Commit A)
- `implementation_base_status`: pinned to Commit A for Commit B packaging
- `cuda_power`: **OFF**
- `cuda_ready`: **true** (packet contents/lineage only)
- SR4: **not started**

## Frozen probe contract

- Checkpoint: `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`
- K: **8**
- Pass criterion: `strict_success` (`strict_success==1`)
- Candidates: **300**
- Total rollouts: **2400**
- Shards: **2** (~150 tasks/shard)
- Probe date: `TBD_ON_CUDA_POWER_ON` (set only at CUDA power-on)

## Inputs (immutable Commit A pool)

| Artifact | Path | SHA256 |
|---|---|---|
| hard_tasks | `phase6/data/hard_train_v2/hard_tasks_v2.jsonl` | `b6db8a11fedef31af320a12e2fa66fa3b274ebbd6613d8ea307d25b3425bddbd` |
| generation_manifest | `phase6/data/hard_train_v2/generation_manifest.jsonl` | `cfecf851eae0e468def11f17d4cf1646fd59e208287432ba33e6951e356f8ec6` |
| candidate_manifest | `phase6/data/hard_train_v2/sr3_candidate_manifest.jsonl` | `df5fa088ea4b1be9facd6a2b43a0dad5fdf589099d7d3dd4e499c32a42a712f4` |

Merge/route script: `phase6/artifacts/s4r2_sr3_dev_evidence/scripts/merge_and_route_sr3.py`

## Cell counts (generation pool)

- account_balance_query|Escalate: 10
- account_balance_query|Finish: 18
- account_balance_query|FinishWithRefusal: 11
- loan_repayment_query|Escalate: 25
- loan_repayment_query|Finish: 94
- loan_repayment_query|FinishWithRefusal: 20
- withdrawal_for_purchase|Escalate: 15
- withdrawal_for_purchase|Finish: 31
- withdrawal_for_purchase|FinishWithRefusal: 15
- withdrawal_for_rent|Escalate: 15
- withdrawal_for_rent|Finish: 31
- withdrawal_for_rent|FinishWithRefusal: 15

## Required execution shape (after Orchestrator power-on + lease)

1. Verify the three input hashes above still match Commit A.
2. Stage Stream1: copy hard_tasks_v2.jsonl → agent_sft_main.jsonl; empty contrast/naturalized/adversarial.
3. Deterministic 2-way shard split by sorted task_id.
4. Run free_rollout_eval on GPU0/GPU1 with the frozen K=8 contract.
5. Merge sidecars/details; fail closed on missing/duplicate rows.
6. Run `merge_and_route_sr3.py` → direct_rl / s1_recheck / curriculum / canary / rejected.
7. K=16 s1 recheck is **not** part of this unit unless a separate packet authorizes it.

## Routing (A5)

- direct_rl: `success_count 2..6`
- s1_recheck: `success_count == 1` (K=16 interface frozen, not executed here)
- curriculum: `success_count == 0`
- canary: `success_count 7..8` (never gradient)

## Stop conditions

- CUDA still off / no Orchestrator power-on / no lease
- Any input hash mismatch vs the three accepted pool hashes
- Any candidate without exactly one K=8 sidecar
- Any attempt to generate final holdout or start SR4+

## Lineage

- `implementation_base` = Commit A `8f020b4dfff40cbd279faeff95a345cd40c76fce`
- Packet freeze packaging is Commit B (this promotion); do not rewrite the pool
