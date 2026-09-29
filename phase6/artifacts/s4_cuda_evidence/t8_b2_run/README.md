# S4 / T8-B2 train success — compact CUDA evidence

Date imported: 2026-07-18
Agent: `dev-s4-t8-close`
Authoritative remote sources:

| Role | Path |
|---|---|
| Active train run | `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_092012` |
| Success archive | `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_092012_success_archive` |
| Aborted fresh attempt | `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_112657` (no accepted weights) |

This tree is the **compact operational success** import for the resumed B2
artifact. Scientific Tier-1 efficacy is decided by the separate eval import
`../t8_b2_eval/` and the adjudication ledger in the evidence root.

## Attempt identity

| Field | Value |
|---|---|
| Run name | `s4_t8_b2_20260718_092012` |
| Agent | `cuda-t8-b2-run` |
| Operational result | **PASS_WITH_DEVIATION** / accepted-with-action |
| History | **50** unique completed steps **1–50** |
| Final checkpoint | `0050` |
| minloop rc | **0** |
| Final adapter SHA-256 | `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10` |
| Active storage | local `/root/autodl-tmp` (recovery policy) |
| Lease released | `2026-07-18T12:14:53Z`; GPUs idle; residual processes none |

## Owner-directed resume deviation (historical)

Packet default wording authorized a **fresh-from-SFT** retry after operational
failure. After SIGSEGV following step 38, the **owner prospectively directed
in-place resume** from checkpoint **0038** (before any eval outcome):

- Adapter weights, step numbering, and absolute cosine LR schedule **continued**.
- Optimizer moments and process-local fuse/grad-guard rolling state **reset**.
- Recorded as owner override/deviation; does **not** rewrite frozen packet text.
- Eval arm name for this artifact: **`B2-resume38-optimizer-reset`** (never
  uninterrupted/canonical B2).

Abort of packet-default fresh attempt `s4_t8_b2_20260718_112657`: inventory under
`resume/aborted_fresh_run_112657_inventory.txt`. That run contributed **no**
accepted optimizer updates/weights.

## Selection audit

| Projection | Rows | Notes |
|---|---:|---|
| Raw | **408** | step `outer_step=38` gather repeated after resume → 16 rows |
| Analytical last-8-per-step | **400** | all 50 outer steps (`outer_step` 0–49) |

Files: `selection_audit.jsonl` (raw), `selection_audit.last8_per_step.jsonl`
(deterministic projection). Required fields
`gradient_eligible` / `canary` / `sampling_weight` present.

## Lineage

| Field | Value |
|---|---|
| `implementation_base` | `e5fa874aa88dfdfce217835e6ff166bd62708b40` |
| `packet_freeze_commit` | `52d2667eb0f8693a3363ab215392c72ab7f3b184` |
| `sync_lineage` / `dev_lineage` | `c4ccc41772ff17a0eaa4fb7e3e4e3fd2e0bbd304` |
| Start | SFT `merged_4b_ckpt720` (no T4-R2 weight inheritance) |

## Included (compact)

- Status/reports: `final_status.md`, `handoff.json`, `b2_report.*`, `run_report.*`,
  `summary.json`, `f5_triad_record.json`, `gpu_lease.json`
- Launch/config: `config.env`, `launch_command.env`, `packet_overrides.env`,
  `startup_status.md`, `task_packet.md`, `resume_launch.env`, `archive_pointers.json`
- ART: `art/history.jsonl` (50 rows), model/state JSON, final adapter path/SHA/
  config, checkpoint listing, remote hash verify note
- Selection: raw 408 + last-8 projection 400
- Resume/crash boundary: `resume/*`, log excerpts under `logs/` (not multi-MB stderr)
- Preflight/release: GPU claim/release, residual procs, remote secret scans,
  import secret scan
- Hash integrity: `artifact_manifest.sha256` (local; no self-hash),
  `artifact_manifest.remote_source.sha256` (archive-side copy),
  `source_hash_attestation.verified.json`, `independent_validation_report.json`

## Excluded

- Adapter weights / full checkpoints / optimizer blobs
- ART tensors, trajectory parquet, W&B, Triton, TMP
- Multi-MB full `train_stderr` logs (excerpts only)
- Aborted-run bulk artifacts (inventory only)

## Explicit non-claims

- Does **not** claim canonical uninterrupted B2.
- Does **not** claim Tier-1 primary superiority (eval ledger).
- Does **not** enable F5 / T12 / S5+; F5 triad recorded, not triggered.
- Historical FAIL_CLOSED `t8_b2_failed_20260718_063357` remains immutable.
