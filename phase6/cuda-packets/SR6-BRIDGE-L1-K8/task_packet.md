# Bridge L1 K8 Difficulty Screen Packet

**Scope:** C15 checkpoint-bound independent K=8 difficulty screen on the exact
24 accepted Bridge L1 live candidates (12 frozen Escalate + 12 identity FWR).  
**Not:** Bridge-32 membership freeze, C15→C20 training, admission, final holdout/eval,
provider calls, or modification of Range-80 / generated-hard.

## Pins

| Item | Value |
| --- | --- |
| Live freeze SHA | `2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5` |
| Live generation | 24/24 accepted, 0 rejects, 24 provider attempts |
| K8 shape | 24 × 8 = **192** episodes; dual GPU **96 + 96** |
| Agent | C15 merged BF16 `c0c15_0724_084538_ckpt0015_merged_bf16` |
| Merged tree SHA | `78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f` |
| C15 content SHA | `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390` |
| Reward-v3 | `sr5-final-prepared-pool-k8-v3-r1` / config `5482babb…` |
| Actions | Escalate12 / FWR12 (Finish0); L1 only; no purchase |
| Data | `phase6/data/sr6_bridge_k8/` |
| Freeze module | `phase6/sr6_bridge_k8_freeze.py` |
| Executor | `phase6/sr6_bridge_k8_executor.py` (thin reuse of C15 re-K8) |
| Analyzer | `phase6/sr6_bridge_k8_analyze.py` |

## Owner GPU guard

Launch scripts refuse unless:

```bash
export BRIDGE_L1_K8_ALLOW_GPU_ROLLOUT=1
export BRIDGE_L1_K8_OWNER_RECEIPT_SHA256=<sha256 of owner receipt file>
# receipt file must exist and match the env sha:
export BRIDGE_L1_K8_OWNER_RECEIPT_PATH=/path/to/owner_k8_cuda_receipt.json
```

CPU freeze alone is **not** CUDA authorization.

## Stop

Hard stop after dual-GPU completion + CPU post-analysis.  
Do **not** freeze Bridge-32, start C15→C20, C30, or final eval from this packet.
