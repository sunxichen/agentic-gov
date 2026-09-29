# S3-R3 A4 paired-eval — compact Git evidence

Accepted CUDA paired free-rollout eval under Amendment A4.
Raw bulky/duplicate payloads are **not** version-controlled; they remain on
disk in this tree and on the remote CUDA run.

## Identity

| Field | Value |
|---|---|
| Run name | `s3r3_a4_paired_eval_20260717_130916` |
| Remote run dir | `/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_130916` |
| Local tree | `phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/` |
| Dev lineage | `1ee4c60` |
| Verdict | accepted under A4 (T4-R2 residual gate-v1 REJECT unchanged) |

## Tracked (compact Git set)

- Merged arm detail: `arm_*/free_rollout_detail.jsonl`
- Per-shard summary + leak: `arm_*/shard_*/free_rollout_report.json`, `simulator_leak_report.json`
- Exit/PID/timing proofs: `ec*.txt`, `pid*.txt`, `launched_at.txt`, `finished_at.txt`, `shard_*.txt`, poll markers
- Preflight, compact reports, task packet, config, hashes, lease, status, handoff
- Orchestration command scripts (`orchestrate_remainder.sh`, poll helpers)
- `artifact_manifest.sha256` (authoritative compact checksums for this tree)

## Ignored raw files (local + remote retained)

Gitignored under this tree only (do not delete):

- Per-shard `free_rollout_trajectories.jsonl`
- Per-shard duplicate `free_rollout_detail.jsonl` (merged arm detail stays tracked)
- Per-shard `launch.log`
- Root `orchestrate.log`, `orchestrate.nohup.out`

Authoritative remote copies live under
`/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_130916/`.

## Authoritative hashes / reports

| Path | Role |
|---|---|
| `artifact_manifest.sha256` | Compact tree checksums (README excluded from self-hash cycle) |
| `output_hashes.txt` / `output_hashes.json` | Remote-path output SHA ledger |
| `input_hashes.txt` | Input / lineage hashes |
| `compact/paired_eval_report.json` | Analyzer primary report |
| `compact/paired_eval_report.md` | Human-readable paired-eval report |
| `final_status.md` / `handoff.json` | Gate verdict + status |
| `gpu_lease.json` | Lease claim/release |

Do not rewrite evidence contents. Do not re-accept or reverse historical T4-R2 residual REJECT.
