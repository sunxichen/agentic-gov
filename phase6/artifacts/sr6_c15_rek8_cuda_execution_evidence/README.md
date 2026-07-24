# SR6 C15 Re-K8 CUDA Execution Evidence

Additive local package for the owner-authorized C15 checkpoint-bound curriculum re-K8 (merged full BF16 agent).

## Run: `c15rek8_0724_102800`

| Field | Value |
|---|---|
| Remote | `autodl_digitalcnzz:/root/autodl-tmp/agentic-gov-runs/c15rek8_0724_102800` |
| Freeze SHA | `767be5be60c6e25007e1a240175614843ab9527359815a37868e304365c8cda2` |
| Agent | merged full BF16 `.../c0c15_0724_084538_ckpt0015_merged_bf16` tree `78945fab…` |
| `enable_lora_agent` | **false** |
| Reward-v3 | `sr5-final-prepared-pool-k8-v3-r1` / config `5482babb…` |
| Scheduled | 1264 (632+632) |
| Written pairs | **1254** |
| Rejected | **10** (fail-closed incomplete K8 → UNKNOWN) |
| Wallclock | `OWNER_MONITORED_NO_TOTAL_CAP` |
| Provider calls | 0 |
| C30 / training / admission | **NOT STARTED** |

### Classification (exact complete K8 only)

| Bucket | Count |
|---|---|
| HOLD (promotion 0–1) | 68 |
| P1_PROMOTION_CANDIDATE_ONLY (promotion 2–6) | 6 |
| RETAIN_CANDIDATE_ONLY (range80 2–6) | 41 |
| SATURATED_MONITORING (range80 7–8) | 25 |
| REGRESSION_HOLD (range80 0–1) | 8 |
| UNKNOWN (incomplete) | 10 |

### Authorized generated hard (47)

| Metric | Count |
|---|---|
| Total in promotion panel | 47 |
| Promoted to P1 (2–6) | **0** |

### P1 preflight (not training)

| Metric | Count |
|---|---|
| Max range N | 35 |
| Max center N | 29 |
| Selected unique | 35 (Finish18 / Escalate10 / FWR7) |

Full pair JSON payloads remain remote under `merged/pairs/` (1254 files). Local package indexes them via `pair_ledger.jsonl`.

CPU validate: `cpu_validate_report.json` → **CPU_VALIDATE_PASS** (46/46).
