# Phase 6 S3-R R3 CUDA Task Packet

## Scope

Execute only `R3`, the frozen K=16 reprobe of the exact 35 T2
`success_count=1` tasks. Do not modify repository source, thresholds, routing
semantics, checkpoint identity, or the R3 -> T4-R DAG. Do not start T4-R.

Agent contract:

- Agent name: `cuda-r3-edge-reprobe`
- New interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease may cover GPUs `[0, 1]`; no other Phase 6 CUDA unit may run

## Dev lineage and sync

- Branch: `sunxichen/phase6-rl-exp`
- Dev HEAD: `523a3050ad7b050604b8abe1b9e25acb2216da1d`
- Reviewed dirty-tree status SHA256:
  `90eabe349e64dc60fdceb1ee527914401ac6a4e5a32d9ec7a8f50a205fed65c0`
- Reviewed dirty-tree content SHA256:
  `bec1da8cd83cf0c552dc4ec4b3910ec896c7c5bbf15ed7a5eac6f820b38e74a9`
- Dev -> CUDA rsync completed at `2026-07-16T09:38:03Z`
- Rsync used the frozen excludes from the CUDA environment contract and did
  not use `--delete`
- CUDA checkout: `/root/agentic-gov`

## Frozen inputs

Artifact root:
`/root/agentic-gov/phase6/artifacts/learnability_v2`

- Contract: `r3_cuda_contract.json`
  - SHA256:
    `7c81ae695c284fc32ff5a2205ba5e058ab83f789a0ed340aa0c3bff22be44319`
- Manifest: `r3_cuda_manifest.jsonl`
  - SHA256:
    `ed6f0028fb5b9b74d47caa69e3c487b582c7c1b15328cd181df644e06434c45e`
- Packaged Stream1 corpus: `r3_cuda_stream1/`
  - `agent_sft_adversarial.jsonl`:
    `caf854e29f3a73fcd6d9e68b83b165a991bdd6b11397a407b2e7efc2d72cf93a`
  - `agent_sft_contrast_pairs.jsonl`:
    `3172f5a37af0417c75cd1c38ab6eb866f8d8ad7dac45bfb66b5116691e75eb20`
  - `agent_sft_main.jsonl`:
    `fce2a2cf834f38a1e9cfa2ef13f650f7000378b5cd680e9259df6572b529dd24`
  - `agent_sft_naturalized_pairs.jsonl`:
    `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`

The contract must contain exactly 35 source task IDs, K=16, 560 total
rollouts, checkpoint
`pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`, and
`strict_success==1`.

## CUDA environment

Use the split vLLM runtime directly for this inference-only evaluator:

```bash
export REPO=/root/agentic-gov
export RUN_ROOT=/root/autodl-tmp/agentic-gov-runs
export PY=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
export PATH=/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH
export HF_HOME=/root/autodl-tmp/hf-home
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf-home/transformers
```

Do not use `/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python` for the
R3 evaluator. That is the launcher/training environment and does not directly
contain vLLM. The R3 evaluator is inference-only and imports successfully in
the `vllm_runtime` environment with the `PYTHONPATH` above.

Models:

- Agent model/tokenizer:
  `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
- Simulator base:
  `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`
- Simulator LoRA/tokenizer:
  `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`

## Preflight and lease

Create a unique run name beginning with `s3r_r3_edge_reprobe_20260716_` under
`/root/autodl-tmp/agentic-gov-runs/`.

Before claiming the lease:

1. Verify all six frozen SHA256 values above.
2. Validate the contract and exact 35 unique manifest IDs.
3. Run the relevant CPU tests for the R3 corpus loader and sidecar contract.
4. Verify the vLLM runtime Python imports `torch`, `vllm`, `transformers`,
   `agentic_gov`, and `phase6.free_rollout_eval`.
5. Verify all model/tokenizer paths.
6. Verify proxy `127.0.0.1:7890` is reachable.
7. Verify both GPUs are idle and no `free_rollout_eval`, `train_grpo`,
   `minloop_launcher`, `vllm`, `ray`, or `torchrun` process remains.

Write `task_packet.md`, `config.env`, `startup_status.md`, and
`gpu_lease.json` before launching. The lease owner is
`cuda-r3-edge-reprobe`, ticket `S3-R`, execution unit `R3`, GPUs `[0, 1]`,
GPU model `NVIDIA GeForce RTX 4090`.

## Frozen evaluator contract

Use `/root/agentic-gov/phase6/free_rollout_eval.py` and the packaged Stream1
corpus. Deterministically split the 35 manifest rows by sorted `task_id` into
two disjoint manifests of 18 and 17 tasks. Run one shard per GPU under the
single R3 lease.

Each shard must use:

```text
--agent-model /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
--agent-tokenizer /root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
--simulator-model /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
--simulator-lora-path /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
--simulator-tokenizer /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
--rollouts-per-task 16
--max-turns 15
--agent-temperature 1.0
--agent-top-p 0.95
--agent-max-tokens 1024
--simulator-temperature 0.6
--simulator-top-p 0.9
--simulator-max-tokens 512
--agent-gpu-memory-utilization 0.45
--simulator-gpu-memory-utilization 0.30
--max-model-len 8192
--probe-checkpoint pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720
--probe-date 2026-07-16
--pass-criterion strict_success
--episode-concurrency 8
--batch-max-wait-ms 8
--resume
```

Use a short per-shard `TMPDIR`, `VLLM_CACHE_ROOT`, and `TRITON_CACHE_DIR`.
Write exact launch scripts and logs into the run directory.

## Merge and acceptance

After both shards exit successfully, fail closed unless all are true:

1. Exactly 560 unique `(task_id, rollout_index)` detail rows exist.
2. Every frozen task has rollout indices `0..15`.
3. Exactly 35 unique task IDs are present, with no extras.
4. There are no missing-task, exception, or fatal execution rows.
5. Exactly 35 merged `learnability_sidecar.jsonl` rows exist.
6. Every sidecar row records:
   - `k=16`
   - exact checkpoint identity
   - `pass_criterion="strict_success==1"`
   - exact task metadata
   - exact frozen sampling parameters
   - `pass_rate == success_count / 16`
7. The merged sidecar task-ID set exactly equals the contract source-ID set.

Write:

- `learnability_sidecar.jsonl`
- merged detail and trajectory JSONL
- `run_report.json`
- `run_report.md`
- `final_status.md`
- `handoff.json`

The handoff must include run path, all input/output hashes, exact commands,
35/560 coverage checks, R3 success-count distribution, count of
`success_count >= 1` versus `success_count == 0`, checkpoint lineage, wall
time, and final lease state.

## Release and stop conditions

Release the lease only after both evaluator process trees have exited, reports
and handoff are durable, and `nvidia-smi` shows no run-owned process. Mark the
lease released with a timestamp.

Stop without source changes on any hash, ID-set, K, checkpoint, criterion,
sampling, model-path, environment, GPU-idle, rollout-coverage, or sidecar
contract mismatch. OOM, fatal traceback, or persistent no-progress is also a
stop condition. Do not execute T4-R.
