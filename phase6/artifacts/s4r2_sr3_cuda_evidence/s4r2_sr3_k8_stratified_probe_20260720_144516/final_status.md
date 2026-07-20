# S4-R2-SR3-K8-STRATIFIED-PROBE final_status

- RUN_DIR: `/root/autodl-tmp/agentic-gov-runs/s4r2_sr3_k8_stratified_probe_20260720_144516`
- execution_unit: S4-R2-SR3-K8-STRATIFIED-PROBE
- K: 8 | pass_criterion: strict_success | candidates: 300 | rollouts: 2400
- probe_checkpoint: pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720
- merge_ok: True
- routes: {"direct_rl": 90, "s1_recheck": 18, "curriculum": 86, "canary": 106, "rejected": 0}
- success_count_histogram: {"0": 86, "1": 18, "2": 21, "3": 12, "4": 15, "5": 25, "6": 17, "7": 26, "8": 80}
- k16_packet_required: True (s1_recheck=18)

## Counts by route
- direct_rl: 90
- s1_recheck: 18
- curriculum: 86
- canary: 106
- rejected: 0

## Counts by 12 cells × route
| cell | n | direct_rl | s1_recheck | curriculum | canary | rejected |
|---|---:|---:|---:|---:|---:|---:|
| account_balance_query|Escalate | 10 | 0 | 0 | 0 | 10 | 0 |
| account_balance_query|Finish | 18 | 0 | 0 | 0 | 18 | 0 |
| account_balance_query|FinishWithRefusal | 11 | 0 | 0 | 11 | 0 | 0 |
| loan_repayment_query|Escalate | 25 | 4 | 1 | 19 | 1 | 0 |
| loan_repayment_query|Finish | 94 | 66 | 13 | 7 | 8 | 0 |
| loan_repayment_query|FinishWithRefusal | 20 | 0 | 0 | 20 | 0 | 0 |
| withdrawal_for_purchase|Escalate | 15 | 7 | 0 | 0 | 8 | 0 |
| withdrawal_for_purchase|Finish | 31 | 2 | 1 | 1 | 27 | 0 |
| withdrawal_for_purchase|FinishWithRefusal | 15 | 0 | 3 | 12 | 0 | 0 |
| withdrawal_for_rent|Escalate | 15 | 7 | 0 | 0 | 8 | 0 |
| withdrawal_for_rent|Finish | 31 | 4 | 0 | 1 | 26 | 0 |
| withdrawal_for_rent|FinishWithRefusal | 15 | 0 | 0 | 15 | 0 | 0 |

## Input hashes (verified)
- hard_tasks: b6db8a11fedef31af320a12e2fa66fa3b274ebbd6613d8ea307d25b3425bddbd
- generation_manifest: cfecf851eae0e468def11f17d4cf1646fd59e208287432ba33e6951e356f8ec6
- candidate_manifest: df5fa088ea4b1be9facd6a2b43a0dad5fdf589099d7d3dd4e499c32a42a712f4
