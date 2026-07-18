# T8-B2 run report — FAIL-CLOSED

- **agent:** `cuda-t8-b2-run`
- **run:** `s4_t8_b2_20260718_063357`
- **status:** **FAIL_CLOSED** — did **not** complete 50/50
- **failure:** `minloop_launcher` **rc=139** (**SIGSEGV** / Segmentation fault, core dumped)
- **when:** after step **11** gather+pack (`Packed 56 trajectories`); crash during train update; history has **11** completed steps (0–10)
- **selection_audit:** **96** rows (12 outer steps × 8 groups); expected 400 for full 50-step run
- **do not start** `cuda-t8-b2-eval`

## Lineage

| Field | Value |
|---|---|
| implementation_base | `e5fa874aa88dfdfce217835e6ff166bd62708b40` |
| packet_freeze_commit | `52d2667eb0f8693a3363ab215392c72ab7f3b184` |
| sync_lineage / .dev-lineage | `b266a05937e5c588421ed865bb67710ca5d61268` |
| step_semantics | total_from_sft_cold_start |
| start | SFT `merged_4b_ckpt720` (never T4-R2 weights) |
| ART model | fresh `agent-grpo-s4_t8_b2_20260718_063357` |

## Metrics observed (completed history only)

| Gate | Result |
|---|---|
| 50/50 outer steps | **FAIL** (11 history / 12 gathers) |
| reward ≥ 0.35 every completed step | PASS (min 0.4349553571428571) |
| format/hard ≤ 0.05 | PASS on completed steps |
| grad_norm > 10 without attribution | none observed (max ~0.15) |
| selection_audit 400 rows | **FAIL** (96) |
| non-canary AF/AP drops | not evaluated (incomplete) |

## Checkpoints

- Remaining: `checkpoints/0010`, `checkpoints/0011`
- ART deleted `0000`–`0009` (cleanup looking for `val/strict_success` with `VAL_INTERVAL_STEPS=0`)
- Final adapter path (latest): `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357/.art/agentic-gov-phase6-grpo/models/agent-grpo-s4_t8_b2_20260718_063357/checkpoints/0011/adapter_model.safetensors`
- SHA-256: `dec1c9ea90b42e308b3e06308d165433080950b26c6c6d44dbfe0d811b356fc9`
- Prior 0010 SHA-256: `fac61b8b0ee75fa66177a220f34229f70c6c76f2d18252e7d64bcd2eda08d189`

## F5 triad

- triggered: **false**
- implemented: **false**
- started: **false**

## Next

- `passed_operational`: **false**
- `next_execution_unit`: **null** (do not start T8-eval)
- Orchestrator / owner decision required for retry or diagnosis of SIGSEGV
