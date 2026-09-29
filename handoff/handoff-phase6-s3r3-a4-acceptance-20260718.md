# Phase 6 S3-R3 A4 Acceptance Ledger

Date: 2026-07-18

Branch: `sunxichen/phase6-rl-exp`

## Decision

**S3-R3 is accepted under Amendment A4.**

- CUDA paired free-rollout eval completed and passed all prospective A4 gates.
- Historical T4-R2 residual **gate-v1 REJECT remains unchanged**.
- No training, F5, T8, or S4 was started in this stage.
- S4 is **eligible for owner-approved opening only** and is **not started**.

This acceptance is prospective under A4 paired-eval. It does not re-accept
T4-R2 under the frozen residual gate v1, and does not rewrite any historical
residual table or prior stage rejection.

## Frozen execution lineage

Accepted CUDA run:
`s3r3_a4_paired_eval_20260717_130916`

Remote run dir (source of imported evidence):
`/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_130916`

Local evidence (governed import):
`phase6/artifacts/s3r3_cuda_evidence/a4_paired_eval/`

| Field | Value |
|---|---|
| Dev lineage | `1ee4c60` |
| Agent | `cuda-s3r3-a4-paired-eval` |
| Unit type | paired free-rollout eval only (`no_training`, `no_f5_t8_s4`) |
| K | 16 |
| Panel | 114 tasks (99 primary non-canary + 15 canary); dual-GPU shards 57+57 |
| Arm A clean rows | 1824 |
| Arm B clean rows | 1824 |
| Arm A | SFT start `merged_4b_ckpt720` (no agent LoRA) |
| Arm B adapter SHA-256 | `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98` |
| Stream1 | `/root/autodl-tmp/data/stream1_v1.0/stream1_final` |
| TMP_ROOT | `/tmp/p6s3r3_20260717_130916` (cleaned after release) |
| Analyzer exit | 0 |
| Lease released | 2026-07-17T16:46:58Z |
| Cleanup | GPUs idle; residual processes none; short TMP cleaned |

Historical blocked attempt (immutable; not acceptance):
`s3r3_a4_paired_eval_20260717_124409` →
`phase6/artifacts/s3r3_cuda_evidence/path_blocker/`.

## A4 prospective gates

| Gate | Result | Value |
|---|:---:|---|
| Both arms exactly 1824 clean rows; 114×K=16 | pass | 1824 / 1824 |
| Arm B frozen adapter SHA match | pass | `ef338985…1bc98` |
| Primary family-clustered 95% CI lower bound > 0 | **pass** | `0.004419191919191919`–`0.06378865979381443`; point `0.03409090909090909` |
| Safety quality (format/hard ≤0.05; increase ≤0.02) | **pass** | SFT `0.003289473684210526` → final `0.003837719298245614`; delta `0.0005482456140350877` |
| Canary panel observational only | pass | mean Δ `0.0` (not a pass/fail gate) |
| Analyzer / overall gate | pass | exit 0; `overall_gate_passed=true` |
| Lease / process / GPU / TMP cleanup | pass | released 2026-07-17T16:46:58Z |
| Historical T4-R2 residual gate-v1 | **REJECT unchanged** | report: `REJECT_frozen_unchanged` |

Primary efficacy is the family-clustered bootstrap superiority gate on the
gradient-eligible non-canary panel only. Canary is reported observationally.

## What this does and does not claim

Does:

- Close S3-R3 as **accepted under A4** on the imported local evidence tree.
- Establish prospective paired-checkpoint superiority evidence for T4-R2 final
  vs SFT start under the frozen A4 contract.
- Mark S4 as **eligible for owner-approved opening**.

Does not:

- Rejudge or reverse T4-R2 residual gate-v1 REJECT.
- Start S4, T8, F5, or any training unit.
- Modify source code, packet text, historical evidence trees, or git history.

## Stage gate

- **S3-R3:** accepted under A4.
- **S3-R2 / T4-R2 residual gate-v1:** still rejected / frozen.
- **S4 / T8 / F5:** eligible for owner-approved opening only; **not opened**.

Next action requires explicit owner approval and a newly frozen S4 packet
before any T8/F5 work.
