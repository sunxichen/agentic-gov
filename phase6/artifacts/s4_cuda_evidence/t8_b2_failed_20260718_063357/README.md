# S4 / T8-B2 failed attempt — compact CUDA evidence

Date imported: 2026-07-18  
Source (immutable remote, **do not delete from this import**):  
`/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357`

This tree is **forensic / FAIL_CLOSED** evidence only. It is **not** an
acceptance package. Checkpoints 0010/0011 are forensic only and **must not**
be resumed. `cuda-t8-b2-eval` remains blocked.

## Attempt identity

| Field | Value |
|---|---|
| Run name | `s4_t8_b2_20260718_063357` |
| Agent | `cuda-t8-b2-run` |
| Status | **FAIL_CLOSED** |
| Failure class | `runtime_segfault` |
| Detail | `minloop_launcher` **rc=139** SIGSEGV after step 11 gather+pack, during train |
| History rows | **11/50** (steps 0–10 completed in `history.jsonl`) |
| Selection audit | **96/400** rows |
| OOM / kernel error | **not indicated** |
| Eval started | **no** |
| Lease | **released** `2026-07-18T07:34:02Z`; GPUs idle |
| Active run storage used | network FS `/root/autodl-fs/...` (symlink from `/root/autodl-tmp/...`) |

## Crash summary (preserved)

- After `gather done step=11` and `Packed 56 trajectories into 56 sequences of length 6144`, train crashed.
- Main faulthandler frame: `datasets/arrow_dataset.py:2848` `_getitem` (query_table path).
- Shell: `Segmentation fault (core dumped) setsid ... phase6.art.minloop_launcher`.
- Compact stack: `logs/launcher_stderr_sigsegv_excerpt.txt`.
- Full launcher stdout/stderr retained under `logs/` (no W&B / Triton / TMP / weights).

## Lineage at failure (from run handoff)

| Field | Value |
|---|---|
| `implementation_base` | `e5fa874aa88dfdfce217835e6ff166bd62708b40` |
| `packet_freeze_commit` | `52d2667eb0f8693a3363ab215392c72ab7f3b184` |
| `sync_lineage` / `.dev-lineage` | `b266a05937e5c588421ed865bb67710ca5d61268` |
| Start checkpoint | SFT `merged_4b_ckpt720` (no T4-R2 resume) |

## Forensic checkpoints (hashes only; weights not imported)

See `preflight/forensic_checkpoint_hashes.json`.

| Checkpoint | `adapter_model.safetensors` SHA-256 | Note |
|---|---|---|
| `0010` | `fac61b8b0ee75fa66177a220f34229f70c6c76f2d18252e7d64bcd2eda08d189` | forensic only |
| `0011` | `dec1c9ea90b42e308b3e06308d165433080950b26c6c6d44dbfe0d811b356fc9` | forensic only; completeness uncertain after mid-train SIGSEGV |

**Forbidden:** resume either checkpoint; count partial steps toward a new 50-step attempt.

## What is included

Secret-free compact set:

- Task/config/startup/final/report/handoff/lease/F5: `task_packet.md`, `config.env`,
  `startup_status.md`, `final_status.md`, `b2_report.*`, `run_report.*`,
  `handoff.json`, `gpu_lease.json`, `f5_triad_record.json`
- Launch env snapshots: `launch_command.env`, `packet_env_at_launch.txt`,
  `packet_overrides.env`
- Input hash + remote-side manifest copy: `input_hashes.txt`,
  `artifact_manifest.remote_source.sha256`
- `selection_audit.jsonl` (96 rows)
- ART metadata: `art/history.jsonl`, `art/model.json`, `art/state.json`
- Logs: full `logs/launcher.stdout` / `logs/launcher.stderr`, compact crash
  excerpts, `logs/launch.sh` + pid/start metadata
- Preflight: GPU claim/release, process idle, remote secret scans, storage `df`,
  forensic checkpoint hashes, **import secret scan**
- This `README.md` + local `artifact_manifest.sha256`

## What is excluded

- Checkpoints / adapter weights / tokenizer blobs
- ART tensors (`*.pt`), trajectory parquet
- W&B run dir, Triton cache, TMP
- `sim_vllm_server.log`, NLI service log, vLLM runtime log
- Any multi-GB rebuildable artifacts

## Secret scan

- Remote pre/post: PASS (`preflight/secret_scan.txt`, `secret_scan_post.txt`)
- Import-time targeted scan: PASS (`preflight/secret_scan_import.json`)

## Recovery policy (owner decision; see amended T8-B2-RUN packet)

1. This failed attempt is immutable **FAIL_CLOSED**.
2. Fresh recovery uses **local** active root `/root/autodl-tmp/agentic-gov-runs`
   (no network-FS symlink for ART/tensors/checkpoints/W&B/Triton/tmp).
3. Fresh SFT cold start, **exactly 50 total** outer steps; new `RUN_NAME` +
   new `ART_MODEL_NAME`; **never** resume 0010/0011 or T4-R2.
4. One bounded automatic retry only for the same operational/runtime failure
   class; second failure → fail-closed for owner review.
5. Do **not** delete the remote failed run until the orchestrator reviews this
   import and explicitly authorizes cleanup.

## Authoritative checksums

`artifact_manifest.sha256` covers every file in this compact tree **except**
itself (README included). Paths are relative to this directory.
