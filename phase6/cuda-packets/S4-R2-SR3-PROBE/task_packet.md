# Phase 6 S4-R2 SR3 CUDA Task Packet — Stratified K=8 Probe (DRAFT)

> **Status: `DRAFT_NOT_CUDA_READY`.** Not CUDA-ready. Do not claim a lease.

## Scope

Draft packet for the SR3 hard-train-v2 stratified K=8 probe.
Do not train, run SR4–SR8, generate final holdout, or alter S4/S4-R1.

- Ticket: `SR3`
- Execution unit: `S4-R2-SR3-K8-STRATIFIED-PROBE`
- Dev feasibility: `PASS`
- implementation_base: `None` (uncommitted_until_post_generation_review)

## Frozen probe contract (draft)

- Checkpoint: `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`
- K: **8**
- Pass criterion: `strict_success`
- Candidates: **300**
- Total rollouts: **2400**
- Shards: **2**

## Inputs

- Candidate manifest: `phase6/data/hard_train_v2/sr3_candidate_manifest.jsonl`
- Hard tasks: `phase6/data/hard_train_v2/hard_tasks_v2.jsonl`
- Merge/route: `phase6/artifacts/s4r2_sr3_dev_evidence/scripts/merge_and_route_sr3.py`

### Input hashes

- `candidate_manifest`: `df5fa088ea4b1be9facd6a2b43a0dad5fdf589099d7d3dd4e499c32a42a712f4`
- `generation_manifest`: `cfecf851eae0e468def11f17d4cf1646fd59e208287432ba33e6951e356f8ec6`
- `hard_tasks`: `b6db8a11fedef31af320a12e2fa66fa3b274ebbd6613d8ea307d25b3425bddbd`

## Generation plan (structural-first)

- target_count: 300
- generation_mode: structural_first
- structural_attempts (offline): 600
- Flash calls (paid, accepted structures only): 300
- Pro retry max: 30
- Total provider upper: 330

## Routing (A5)

- direct_rl: `success_count 2..6`
- s1_recheck: `success_count == 1` (K=16)
- curriculum: `success_count == 0`
- canary: `success_count 7..8 (never gradient)`
