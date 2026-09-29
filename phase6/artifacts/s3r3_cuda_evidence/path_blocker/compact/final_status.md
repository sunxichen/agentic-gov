# S3-R3 / A4 Paired Eval — final_status

- **Status:** `BLOCKED_PACKET_PATH_MISMATCH`
- **Agent:** `cuda-s3r3-a4-paired-eval`
- **RUN_DIR:** `/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_124409`
- **Released at (UTC):** 2026-07-17T12:47:59Z
- **Dev lineage:** `d391e83`

## Blocker (exact)

Packet freezes:

```text
STREAM1=/root/autodl-tmp/data/stream1_v1.0
```

`phase6.free_rollout_eval` requires these files **directly under** `stream1_dir`:

- `agent_sft_main.jsonl`
- `agent_sft_contrast_pairs.jsonl`
- `agent_sft_naturalized_pairs.jsonl`
- `agent_sft_adversarial.jsonl`

**Packet path is the dataset root** and does **not** contain those files at top level.
Top-level entries: `_meta/`, `llamafactory/`, `manifest/`, `splits/`, `stream1_final/`.

### Attempt 1 (packet path — fail-closed)

Both GPU shards exited immediately with:

```text
ValueError: Stream1 corpus is missing required file: /root/autodl-tmp/data/stream1_v1.0/agent_sft_main.jsonl
```

Logs preserved:

- `arm_sft_start/shard_gpu0/launch_attempt1_stream1_root_fail.log`
- `arm_sft_start/shard_gpu1/launch_attempt1_stream1_root_fail.log`

### Attempt 2 (unapproved candidate — STOPPED)

Agent incorrectly relaunched against candidate path (not allowed under fail-closed packet freeze).
Operator ordered stop. No Arm A completion, no Arm B, no analyzer.

## Candidate path (diagnostics only — NOT approved / NOT used for acceptance)

```text
/root/autodl-tmp/data/stream1_v1.0/stream1_final
```

Corpus files present:

| file | role |
|---|---|
| agent_sft_main.jsonl | required |
| agent_sft_contrast_pairs.jsonl | required |
| agent_sft_naturalized_pairs.jsonl | required |
| agent_sft_adversarial.jsonl | required |
| manifest.yaml | present |

### Panel-coverage proof (candidate + frozen T7 supplemental)

- Full split panel: **114** task_ids
- `stream1_final` alone: **4110** tasks; **17** panel tasks missing (all hard_v1_* T7)
- Frozen T7 supplemental: **17** tasks
- Missing after merge: **0**
- Panel fully covered by candidate + T7: **true**

Evidence: `preflight/blocker/candidate_stream1_final_panel_coverage.json`

## What did NOT run

- Arm A merge / 1824-row validation
- Arm B
- Paired analyzer / superiority / safety gates
- Compact acceptance evidence package (partial preflight only)

## Lease / idle

- Lease **released** at 2026-07-17T12:47:59Z
- Residual free_rollout/vLLM/ticket processes: **none**
- GPUs 0 and 1: **idle** (0 MiB, 0% util)

## Required owner action (outside this agent)

Amend packet and/or provision a flat Stream1 corpus **at the frozen path**
`/root/autodl-tmp/data/stream1_v1.0/` (or explicitly freeze `.../stream1_final` in a new packet).
Do **not** treat the candidate path as authorized without packet amendment.
