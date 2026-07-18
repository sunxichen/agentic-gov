# S3-R3 / A4 Paired Eval — startup_status

- **Agent:** `cuda-s3r3-a4-paired-eval`
- **Ticket / unit:** S3-R3 / A4-paired-eval
- **RUN_DIR:** `/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_130916`
- **RUN_NAME:** `s3r3_a4_paired_eval_20260717_130916`
- **TMP_ROOT:** `/tmp/p6s3r3_20260717_130916` (short /tmp; IPC worst-case len 67 ≤ 107)
- **Claimed at (UTC):** 2026-07-17T13:10:12Z
- **Lease:** GPUs `[0, 1]`, owner `cuda-s3r3-a4-paired-eval`, status **claimed**
- **Dev lineage:** `1ee4c60` (from `.dev-lineage`; CUDA checkout has no `.git`)
- **Scope:** inference-only paired free_rollout; **no** training / F5 / T8 / S4 / commit / push
- **Historical immutable:** `s3r3_a4_paired_eval_20260717_124409` (BLOCKED_PACKET_PATH_MISMATCH; not reused)

## Preflight (fail-closed) — all PASS

| Check | Result |
|---|---|
| Proxy vars (http/https/all → 127.0.0.1:7890) | PASS |
| Dev lineage == 1ee4c60 | PASS |
| Adapter SHA == ef338985…1bc98 | PASS |
| Stream1 flat path `…/stream1_final` | PASS |
| Stream1 four corpus SHAs | PASS (exact frozen table) |
| Paths (agent/sim/stream1/T7/shards) | PASS |
| Panel 114 = 57 + 57, disjoint, union = full | PASS |
| Recovery 99 non-canary + 15 canary | PASS |
| T7 supplemental 17 tasks | PASS |
| Short TMP_ROOT exclusive + IPC budget ≤107 | PASS |
| vLLM env imports (torch/vllm/transformers/agentic_gov/free_rollout/paired_eval) | PASS |
| GPUs idle (0 MiB used, 0% util) | PASS |
| No residual vLLM/ray/torchrun/free_rollout | PASS |
| Secret scan pre-launch | PASS (0 findings) |

## Stack

- Agent model/tokenizer: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
- Arm B LoRA: `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808/.art/agentic-gov-phase6-grpo/models/agent-grpo-s3r2_t4r2_b1r2_20260717_143808/checkpoints/0015`
- Simulator base: `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`
- Simulator LoRA/tokenizer: `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`
- Stream1: `/root/autodl-tmp/data/stream1_v1.0/stream1_final`
- Python: `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python`
- Bootstrap seed (analyzer only): `20260717`
- TMP shards: TMP_A0/A1/B0/B1 under `/tmp/p6s3r3_20260717_130916` (never $RUN_DIR/tmp)

## Execution plan

1. Arm A (SFT start, no agent LoRA) dual-GPU shards concurrent; explicit PID exit codes
2. Hard-validate exactly 1824 clean rows
3. Arm B (SFT + frozen step-0015 LoRA) dual-GPU
4. Hard-validate 1824 clean rows
5. `phase6.paired_checkpoint_eval` + safety/superiority gates
6. Compact evidence + release lease + post-release TMP_ROOT cleanup
