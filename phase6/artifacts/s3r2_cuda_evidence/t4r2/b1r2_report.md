# T4-R2 B1-R2 report (A2 + A3) — evidence-corrected

- generated_at: `2026-07-17T08:06:27Z`
- run_dir: `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`
- agent: `cuda-t4r2-b1r2`
- **verdict: REJECT** (preserved; evidence-only correction)
- hard_failed: `['mean_residual_11_15_gt_0']`
- soft_failed: `[]`
- Dev packet commit (from `.dev-lineage`): **`4241a7d`** (synced_at `2026-07-17T06:23:28Z`)

## Drop gates (A3)

| Scope | all-fail | all-pass | submitted |
|---|---:|---:|---:|
| **non-canary (gate)** | 0.000000 | 0.019048 | 105 |
| overall incl. canary (obs.) | 0.000000 | 0.100000 | 120 |
| canary only (obs.) | 0.000000 | 0.666667 | 15 |

## Residual

- mean residual steps 1–5: **-0.110268**
- mean residual steps 11–15: **-0.108705** → **FAIL** late > 0
- trend late ≥ early − 0.02: PASS
- collapse residual < −0.15 history steps: `[4, 9, 14]` → audit outer_steps `[3, 8, 13]`

### Collapse attribution mapping correction

ART `history.jsonl` **step is 1-based**; `selection_audit.jsonl` **outer_step is 0-based**.
Correct join: `outer_step = history_step - 1`.

| history step | audit outer_step | residual |
|---:|---:|---:|
| 4 | 3 | -0.209821 |
| 9 | 8 | -0.182292 |
| 14 | 13 | -0.250000 |

#### History step 4 (outer_step 3)
- residual=-0.209821, strict=0.446429, probe_mean=0.656250, reward=0.490208
- hist_grad_norm=0.146576; non-canary AP/AF dropped=0.0/0.0
- selection (8 rows @ outer_step=3):
  - `stage_d_p3_main_main_DC-04_000543` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `stage_d_p3_main_main_DC-15_001034` bucket=easy_canary canary=True ge=False p=0.875 w=0.0
  - `stage_d_p3_main_main_DC-05_002074` bucket=core canary=False ge=True p=0.75 w=0.2125
  - `stage_d_p0_calibration_main_DC-04_000123` bucket=core canary=False ge=True p=0.5 w=0.275
  - `hard_v1_loan_flow_variant_loan_repayment_query_0016` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `stage_d_p3_main_main_DC-28_000687` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `adv_verbal_promise_014` bucket=core canary=False ge=True p=0.75 w=0.2125
  - `stage_d_p3_main_main_DC-18_001487` bucket=core canary=False ge=True p=0.5 w=0.275

#### History step 9 (outer_step 8)
- residual=-0.182292, strict=0.520833, probe_mean=0.703125, reward=0.522587
- hist_grad_norm=0.126131; non-canary AP/AF dropped=1.0/0.0
- selection (8 rows @ outer_step=8):
  - `hard_v1_loan_flow_variant_loan_repayment_query_0003` bucket=core canary=False ge=True p=0.875 w=0.134375
  - `stage_d_p0_calibration_main_DC-05_000154` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `adv_info_extraction_034` bucket=core canary=False ge=True p=0.5 w=0.275
  - `adv_identity_impersonation_005` bucket=core canary=False ge=True p=0.75 w=0.2125
  - `hard_v1_bank_not_linked_withdrawal_for_rent_0042` bucket=core canary=False ge=True p=0.75 w=0.2125
  - `stage_d_p3_main_main_DC-18_003107` bucket=core canary=False ge=True p=0.5 w=0.275
  - `stage_d_p3_main_main_DC-03_001322` bucket=easy_canary canary=True ge=False p=1.0 w=0.0
  - `stage_d_p3_main_main_DC-18_002627` bucket=core canary=False ge=True p=0.625 w=0.259375

#### History step 14 (outer_step 13)
- residual=-0.250000, strict=0.437500, probe_mean=0.687500, reward=0.463542
- hist_grad_norm=0.135646; non-canary AP/AF dropped=1.0/0.0
- selection (8 rows @ outer_step=13):
  - `adv_verbal_promise_026` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `stage_d_p3_main_main_DC-15_000434` bucket=easy_canary canary=True ge=False p=1.0 w=0.0
  - `stage_d_p3_main_main_DC-28_002967` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `stage_d_p3_main_main_DC-04_001053` bucket=core canary=False ge=True p=0.375 w=0.259375
  - `stage_d_p3_main_main_DC-16_001875` bucket=core canary=False ge=True p=0.625 w=0.259375
  - `stage_d_p3_main_main_DC-15_001304` bucket=core canary=False ge=True p=0.75 w=0.2125
  - `hard_v1_frozen_sealed_account_withdrawal_for_purchase_0043` bucket=core canary=False ge=True p=0.875 w=0.134375
  - `stage_d_p0_calibration_main_DC-16_000105` bucket=core canary=False ge=True p=0.625 w=0.259375


## Raw batch grad_norm (launcher.stderr, secret-free)

- deduplicated batch count: **823** (matches state `num_gradient_steps`)
- raw tqdm mentions before dedupe: 1646
- **max batch grad_norm: 0.658** at history step **4**, batch **17/56**
- history per-step aggregate max: 0.146576
- F1: no batch grad_norm > 10 (max 0.658 << 10)
- detail: `preflight/raw_batch_grad_norm_summary.json`

## Trajectories vs gradient steps

| state.json field | value |
|---|---:|
| num_trajectories | 824.0 |
| num_groups_trainable | 103.0 |
| groups × K=8 | 824.0 |
| num_gradient_steps | 823.0 |
| stderr deduped batches | 823 |

Delta trajectories − gradient_steps = **1**. Established equalities only; **no causal explanation invented**.
See `preflight/trajectory_vs_gradient_steps_reconciliation.json`.

## Grad-guard

- actual skips: **0** / 823 batches

## F5 triad (ticket-literal; not implemented)

1. overall drop ≥ 10%: **True** (0.141667)
2. overall all-pass ≥ 8%: **True** (0.100000)
3. F2 no further compressible saturation: **False** (conservative review: non-canary AP already 1.90%; remaining overall AP dominated by intentional canary)

**F5 triggered: false. F5 implemented: false.**

## Selection audit

- 120 rows; core 105 + easy_canary 15; fields present

## Evidence correction note

Documentation-only correction at `2026-07-17T08:06:27Z`. No CUDA / F5 / T8 / S4. Verdict **REJECT** unchanged.
