# Learnability-v2 Pool Composition Report

**Pool version:** `learnability-v2-6dcd1ed7`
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
- **curriculum**: T2 s==0, then D6 pair-unit routing

**Pair atomicity:** raw individual bucket retained; runtime bucket is resolved once per pair-safe unit (any core keeps the whole unit)
**Metadata source:** Stream1/T7 manifests (actual pair_id/naturalization_of, not task-id suffix guesses)

## Raw Bucket Counts (individual)

| Bucket | Count |
|---|---|
| core | 799 |
| easy_canary | 1943 |
| r3_queue | 35 |
| curriculum | 15 |

## Runtime Bucket Counts (after pair-unit routing)

| Bucket | Count |
|---|---|
| core | 827 |
| curriculum | 16 |
| easy_canary | 1915 |
| r3_queue | 34 |

## Binomial Expected Drop (15-step deterministic sampler replay)

- **Core count:** 827
- **Expected all-fail drop:** 11.037500%
- **Expected all-pass drop:** 24.287900%
- **Expected total drop:** 35.325400%
- **All-fail <= 6%:** False

## Stratified Weights (task_type x action, all training buckets)

| Stratum | Weight | Training Count |
|---|---|---|
| account_balance_query/Escalate | 0.000363 | 1 |
| account_balance_query/Finish | 0.130892 | 361 |
| account_balance_query/FinishWithRefusal | 0.002538 | 7 |
| loan_repayment_query/Escalate | 0.132705 | 366 |
| loan_repayment_query/Finish | 0.258158 | 712 |
| loan_repayment_query/FinishWithRefusal | 0.005076 | 14 |
| withdrawal_for_purchase/Escalate | 0.063089 | 174 |
| withdrawal_for_purchase/Finish | 0.125453 | 346 |
| withdrawal_for_purchase/FinishWithRefusal | 0.004714 | 13 |
| withdrawal_for_rent/Escalate | 0.098985 | 273 |
| withdrawal_for_rent/Finish | 0.176215 | 486 |
| withdrawal_for_rent/FinishWithRefusal | 0.001813 | 5 |

## Task Lists

- **R3 queue:** 35 tasks (exactly 35)
- **Core:** 827 tasks
- **Easy canary:** 1915 tasks
- **Curriculum:** 16 tasks

## Pass-Rate Metadata

- **Total pass_rate entries:** 2792
- **T7 pass_rate entries:** 207

## Runtime Artifacts

| Artifact | Path | SHA-256 |
|---|---|---|
| v2 route | `phase6/artifacts/learnability_v2/learnability_v2_route.jsonl` | `8d7420954577...` |
| R3 queue | `phase6/artifacts/learnability_v2/r3_queue.jsonl` | `485b105139c4...` |
| Core list | `phase6/artifacts/learnability_v2/core_task_list.jsonl` | `08d71f8dd1ac...` |
| Easy canary list | `phase6/artifacts/learnability_v2/easy_canary_task_list.jsonl` | `7abdd95f7c6e...` |
| Curriculum list | `phase6/artifacts/learnability_v2/curriculum_task_list.jsonl` | `39014df0f173...` |
| Composition report | `phase6/artifacts/learnability_v2/learnability_v2_composition_report.json` | `14ee094af792...` |
| Stratified weights | `phase6/artifacts/learnability_v2/stratified_weights.json` | `74e93eeb6c52...` |

## Provenance

- **No B1 result used:** True
- **Report SHA-256:** `14ee094af7922b47d4367acf055abc0671cc680a904668b4ddeedc4c6d52e47e`
- **Checksums:** `phase6/artifacts/learnability_v2/checksums.json`
