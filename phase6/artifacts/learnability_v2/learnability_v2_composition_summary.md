# Learnability-v2 Pool Composition Report

**Pool version:** `learnability-v2-6dcd1ed7-r3-2af03118`
**Amendment:** A1-3
**Ticket:** S3-R/R2

## Inputs (frozen, pre-B1)

| Source | Path | SHA-256 |
|---|---|---|
| T2 sidecar | `phase6/runs/t2_full_pool_probe_20260714_195755/learnability_sidecar_merged.jsonl` | `6dcd1ed7d7ad...` |
| T7 sidecar | `phase6/runs/s3_control/cuda-t7-hard-probe/evidence/merged/learnability_sidecar.jsonl` | `19eb5fb7ca97...` |
| T7 manifest | `phase6/runs/s3_control/cuda-t7-hard-probe/evidence/classification/training_manifest.jsonl` | `b4795a5b1f8d...` |
| Stream1 manifest | `phase3/datasets/stream1_v1.0/splits/train/agent_sft_train.manifest.jsonl` | `7d87a6cb09cb...` |

## v2 Bucket Rules (Amendment A1-3, individual assignment)

- **core**: T2 2<=s<=6 + all 207 T7 learnable, then D6 pair-unit routing
- **easy_canary**: T2 s==7 or s==k, then D6 pair-unit routing
- **r3_queue**: T2 s==1 (exactly 35, pending K=16 reprobe)
- **curriculum**: separately qualified runtime bridge tasks only

**Pair atomicity:** raw individual bucket retained; runtime bucket is resolved once per pair-safe unit (any core keeps the whole unit; all-easy remains easy; all other non-core units are diagnostic)
**Metadata source:** Stream1/T7 manifests (actual pair_id/naturalization_of, not task-id suffix guesses)

## Raw Bucket Counts (individual)

| Bucket | Count |
|---|---|
| core | 832 |
| easy_canary | 1943 |
| r3_queue | 0 |
| curriculum | 0 |
| diagnostic_queue | 17 |

## Runtime Bucket Counts (after pair-unit routing)

| Bucket | Count |
|---|---|
| core | 858 |
| curriculum | 0 |
| diagnostic_queue | 19 |
| easy_canary | 1915 |
| r3_queue | 0 |

## Binomial Expected Drop (15-step deterministic sampler replay)

- **Core count:** 858
- **Expected all-fail drop:** 1.331500%
- **Expected all-pass drop:** 23.822000%
- **Expected total drop:** 25.153400%
- **All-fail <= 6%:** True

## Stratified Weights (task_type x action, all training buckets)

| Stratum | Weight | Training Count |
|---|---|---|
| account_balance_query/Escalate | 0.000361 | 1 |
| account_balance_query/Finish | 0.130184 | 361 |
| account_balance_query/FinishWithRefusal | 0.002524 | 7 |
| loan_repayment_query/Escalate | 0.131987 | 366 |
| loan_repayment_query/Finish | 0.263613 | 731 |
| loan_repayment_query/FinishWithRefusal | 0.005049 | 14 |
| withdrawal_for_purchase/Escalate | 0.062748 | 174 |
| withdrawal_for_purchase/Finish | 0.124775 | 346 |
| withdrawal_for_purchase/FinishWithRefusal | 0.004327 | 12 |
| withdrawal_for_rent/Escalate | 0.098449 | 273 |
| withdrawal_for_rent/Finish | 0.174901 | 485 |
| withdrawal_for_rent/FinishWithRefusal | 0.001082 | 3 |

## Task Lists

- **R3 queue:** 35 tasks (exactly 35)
- **Diagnostic queue:** 19 tasks
- **Raw s=0 evidence:** 15 tasks
- **Core:** 858 tasks
- **Easy canary:** 1915 tasks
- **Curriculum:** 0 tasks

## Pass-Rate Metadata

- **Total pass_rate entries:** 2792
- **T7 pass_rate entries:** 207

## Runtime Artifacts

| Artifact | Path | SHA-256 |
|---|---|---|
| v2 route | `phase6/artifacts/learnability_v2/learnability_v2_route.jsonl` | `38163fad76b2...` |
| R3 queue | `phase6/artifacts/learnability_v2/r3_queue.jsonl` | `485b105139c4...` |
| Core list | `phase6/artifacts/learnability_v2/core_task_list.jsonl` | `eedd312e9a70...` |
| Easy canary list | `phase6/artifacts/learnability_v2/easy_canary_task_list.jsonl` | `7abdd95f7c6e...` |
| Curriculum list | `phase6/artifacts/learnability_v2/curriculum_task_list.jsonl` | `e3b0c44298fc...` |
| Diagnostic queue | `phase6/artifacts/learnability_v2/diagnostic_queue.jsonl` | `09f8376f438a...` |
| Raw s=0 evidence | `phase6/artifacts/learnability_v2/raw_s0_evidence.jsonl` | `bb6b0569707f...` |
| R3 CUDA manifest | `phase6/artifacts/learnability_v2/r3_cuda_manifest.jsonl` | `ed6f0028fb5b...` |
| R3 CUDA contract | `phase6/artifacts/learnability_v2/r3_cuda_contract.json` | `7c81ae695c28...` |
| Composition report | `phase6/artifacts/learnability_v2/learnability_v2_composition_report.json` | `04bdbb933a5c...` |
| Stratified weights | `phase6/artifacts/learnability_v2/stratified_weights.json` | `46e0a3b809c0...` |

## Provenance

- **No B1 result used:** True
- **Report SHA-256:** `04bdbb933a5c967ef9680e70aa74c70671758c0d2ce6f613422079a619a72b05`
- **Checksums:** `phase6/artifacts/learnability_v2/checksums.json`
