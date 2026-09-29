# SR5 Final Reward-v3 K=8 CUDA Execution Evidence

Additive evidence for exact 390×K8 Reward-v3 run.

## Run: `sr5_final_reward_v3_k8_20260724_014656`

| Field | Value |
|---|---|
| Freeze SHA | `a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352` |
| Binding | `sr5-final-prepared-pool-k8-v3-r1` |
| Config SHA | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| Completed pairs | 3093 / 3120 |
| Rejected episodes | 27 (no pair; fail-closed evidence) |
| Wallclock | `OWNER_MONITORED_NO_TOTAL_CAP` |
| Provider calls | 0 |
| Training / admission | NOT AUTHORIZED / NOT STARTED |

### Classification (exact complete K8 only)

| Bucket | Count |
|---|---|
| 2–6 GRADIENT_CANDIDATE_ONLY | 175 |
| 7–8 MONITORING_ONLY | 111 |
| 0–1 NON_GRADIENT | 78 |
| UNKNOWN (incomplete K8) | 26 |

Full pair files remain on remote under the run root; local package has report, ledger, receipts, logs, GPU inventories.
