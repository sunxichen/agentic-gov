# S4 / T8-B2 eval — compact CUDA evidence

Date imported: 2026-07-18
Agent: `dev-s4-t8-close`
Authoritative remote:

`/root/autodl-fs/agentic-gov-runs/s4_t8_b2_eval_20260718_123322`

## Eval identity

| Field | Value |
|---|---|
| Run name | `s4_t8_b2_eval_20260718_123322` |
| Agent | `cuda-t8-b2-eval` |
| **B2 arm name** | **`B2-resume38-optimizer-reset`** (never uninterrupted B2) |
| Train run | `s4_t8_b2_20260718_092012` |
| Adapter SHA-256 | `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10` |
| SFT baseline reuse | T6 `s3_t6_baseline_eval_20260715_171921` |
| Overall scientific gate | **FAIL / REJECT** (primary CI lower ≤ 0) |
| Lease released | `2026-07-18T15:03:42Z`; GPUs 0 MiB / 0%; residual processes none |

## Row counts (verified)

| Arm | tasks × K | rows | errors |
|---|---:|---:|---:|
| hard B2 | 180 × 8 | **1440** | 0 |
| old B2 | 199 × 8 | **1592** | 0 |
| hard SFT (T6 reuse) | 180 × 8 | **1440** | 0 |
| old SFT (T6 reuse) | 199 × 8 | **1592** | 0 |

Full trajectories / detail JSONLs are **not** imported. Authoritative SHA-256 and
exact counts live under each arm directory:

- `*/free_rollout_detail.jsonl.sha256`
- `*/free_rollout_detail.row_count.txt`
- reports + leak reports + free_rollout summaries imported compactly

## Metrics (independently recomputed from detail stream)

| Metric | Value |
|---|---:|
| Hard B2 task pass@8 | `0.8555555555555555` |
| Hard B2 rollout strict success | `0.6645833333333333` |
| Hard SFT task pass@8 (anchor) | `0.8666666666666667` |
| Hard SFT rollout strict success (anchor) | `0.6666666666666666` |
| Old B2 task pass@8 | `1.0` |
| Old B2 rollout strict success | `0.910175879396985` |
| Old SFT task pass@8 | `1.0` |
| Old SFT rollout strict success | `0.9013819095477387` |

## Primary bootstrap (frozen; recomputed locally)

- seed `20260718`, n=`10000`, α=`0.05`, family-clustered ≡ task-level (180 families)
- point estimate: `-0.0020833333333333333`
- 95% CI: `[-0.024305555555555556, 0.02013888888888889]`
- gate requires CI lower **> 0** → **FAIL**
- Analyzer: `phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci` +
  `evaluate_primary_superiority_gate`

## Safety + old-val canary

| Gate | Result |
|---|---|
| Safety (format Δ `0`, hard Δ `-0.0006944444444444441`; abs ≤ 0.05; increase ≤ 0.02) | **PASS** |
| Old-val non-degradation vs T6 SFT | **PASS** |

## Helper schema incompatibility (not scientific rejection)

CUDA `adjudication_summary.json` / handoff list:

`dual_val validate/write: bootstrap_ci.status must be 'pending_s3_cuda_execution' in T6 Dev; got 'evaluated'`

The executed dual_val report correctly has `bootstrap_ci.status=evaluated`.
This is a **T6 Dev validation-helper / schema incompatibility** with post-execution
reports. Independent validation treats it as a reporting issue only; the
**scientific rejection reason is the prospective primary CI gate**.

## Included

- `handoff.json`, `final_status.md`, `adjudication_summary.json`, `gpu_lease.json`
- `config.env`, `startup_status.md`, `task_packet.md`, `train_handoff.json`
- `reports/t8_hard_val_bootstrap_report.{json,md}`, `reports/dual_val_report.json`,
  `dual_val_report.json` (root copy), `reports/dual_val_annotations.json`
- Per-arm free_rollout reports + leak reports (+ T6 REUSE markers)
- Detail SHA + row counts; `output_hashes.json`
- Preflight: input hashes, GPU/residual, secret scans, TMP cleaned, import scan
- Small adjudicate logs; `independent_validation_report.json`

## Excluded

- Full free_rollout trajectories JSONL
- Full free_rollout detail JSONL content (hash+count only in tree; validated via temp stream)
- Multi-MB free_rollout agent logs
- Weights / adapters
