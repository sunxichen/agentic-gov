# S3-R3 path_blocker — compact CUDA operational evidence

Imported fail-closed blocker evidence for the first CUDA launch of
`cuda-s3r3-a4-paired-eval`. **Not** an acceptance package. **No** paired
rollout, analyzer report, or scientific gate result. Historical run tree on
the CUDA server is **retained** (do not delete).

## Attempt identity

| Field | Value |
|---|---|
| Run name | `s3r3_a4_paired_eval_20260717_124409` |
| Primary status | `BLOCKED_PACKET_PATH_MISMATCH` |
| Ticket / unit | S3-R3 / A4-paired-eval |
| Accepted rollout | none |
| Lease | released 2026-07-17T12:47:59Z; GPUs idle |

## Pre-acceptance executable blockers (two)

### 1. Stream1 packet path mismatch (attempt 1)

Packet froze `STREAM1=/root/autodl-tmp/data/stream1_v1.0` (dataset root).
`phase6.free_rollout_eval` requires the four `agent_sft_*.jsonl` files
**directly under** `--stream1-dir`. Root lacks them; shards exited with
`ValueError` before GPU load.

### 2. ZMQ IPC path too long (attempt 2; unapproved path + operator stop)

Agent incorrectly relaunched against candidate
`…/stream1_final` (not packet-approved at the time). vLLM started but **both**
shards failed at engine ZMQ bind because TMPDIR lived under the long durable
run path:

```text
/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_124409/tmp/armA_gpu0/<uuid>
```

Measured path length **119 > 107** (`sizeof(sockaddr_un.sun_path)`). Same
failure on GPU1. No Arm A completion, no Arm B, no analyzer. Operator ordered
stop; lease released. Source: `preflight/launch_failure_diagnostics.txt`.

**Prospective packet fix:** short run-scoped
`$TMP_ROOT=/tmp/p6s3r3_${RUN_STAMP}` for all four shard launches; durable
outputs stay under `$RUN_DIR`; exclusive claim + IPC budget preflight;
cleanup only after process exit and lease-release evidence.

## Tree

| Path | Role |
|---|---|
| `final_status.md` / `compact/final_status.md` | Human-readable blocker summary |
| `handoff.json` / `compact/handoff.json` | Gate booleans; verdict BLOCKED |
| `gpu_lease.json` | Claim + release; dual-GPU 0/1 |
| `preflight/BLOCKED_PACKET_PATH_MISMATCH.json` | Structured blocker + candidate SHAs |
| `preflight/candidate_stream1_final_panel_coverage.json` | Diagnostics-only `stream1_final` coverage + corpus hashes |
| `preflight/launch_failure_diagnostics.txt` | Attempt1 Stream1 errors + attempt2 ZMQ IPC errors |
| `compact/` | Duplicate compact subset for import convenience |
| `artifact_manifest.sha256` | Checksums of evidence files in this tree (this README excluded from self-hash cycle) |

## Frozen candidate corpus SHAs (diagnostics → packet amendment source)

These hashes were measured on the remote candidate path
`/root/autodl-tmp/data/stream1_v1.0/stream1_final` and are now the
**prospective frozen** Stream1 SHAs in
`phase6/cuda-packets/S3-R3-A4-PAIRED-EVAL/task_packet.md`:

| File | SHA-256 |
|---|---|
| `agent_sft_main.jsonl` | `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724` |
| `agent_sft_contrast_pairs.jsonl` | `9ad7e9987dbb48a468063a80918485d3bd42494fd9015b56224c0c9e655aeb3a` |
| `agent_sft_naturalized_pairs.jsonl` | `c43ba859404bf465de71378ccec60bedb1f6f70c808d9ab6a611639b919260c9` |
| `agent_sft_adversarial.jsonl` | `75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e` |

## Policy

- Do not re-accept or continue this run directory.
- Do not delete this historical run or this evidence tree.
- Fresh CUDA retry requires the amended packet:
  - flat `stream1_final` + four corpus SHA preflights
  - short `/tmp/p6s3r3_${RUN_STAMP}` for all four shard TMPDIR/caches
  - a **new** `RUN_NAME`
- Do not rewrite historical T4-R2 residual REJECT evidence.
