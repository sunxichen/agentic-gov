# F1-V final status (control-ratio gate v2 + N=2560)

## Verdict: **ACCEPTED**

## Gate policy (frozen)

- File: `evidence/control_noise_gate_policy_v2.json`
- low_band bypass: **removed**
- Every named control: max_off < 2 AND max_on < 2 **AND** ON/OFF median ratio ∈ [0.5, 2.0]
- Entropy ratio band [0.4, 2.5]; KL stock-denom |Δmedian| ≤ 0.05
- Target ON max < 2.0

## Baseline

- Corrected OFF: `arms/correct_replay_off` (not re-run)
- Method: deterministic stderr order × pack_map (fail-closed)

## Rejected attempt retained

| N | target ON max | control median ratios | status |
|---:|---:|---|---|
| 4096 | 1.24 | 0.423 / 0.324 / 0.397 | **REJECTED_ATTEMPT** (systematic control suppression) |

## Candidate N=2560

| task | family | OFF max | OFF med | ON max | ON med | med ratio | n≥2 ON |
|---|---|---:|---:|---:|---:|---:|---:|
| `adv_identity_impersonation_027` | target | 18.4000 | 3.6250 | 1.5900 | 0.2240 | 0.062 | 0 |
| `stage_d_p3_main_main_DC-28_000177` | control | 0.2930 | 0.1725 | 0.1810 | 0.1175 | 0.681 | 0 |
| `hard_v1_bank_not_linked_loan_repayment_query_0050` | control | 0.5720 | 0.1685 | 0.2570 | 0.0886 | 0.526 | 0 |
| `stage_d_p0_calibration_main_DC-16_000105` | control | 0.6060 | 0.0832 | 0.3760 | 0.0524 | 0.630 | 0 |

## Gates (N=2560)

- `spike_reproduced_off`: `True`
- `target_on_under_floor_2`: `True`
- `controls_low_grad_and_median_ratio`: `True`
- `entropy_not_distorted`: `True`
- `kl_stock_denom_stable`: `True`
- `off_target_max`: `18.4`
- `on_target_max`: `1.59`
- `verdict`: `ACCEPTED`

## Trajectory identity

- Same T4-R step-14 parquet K=8×4 groups for all arms
- Multiset of `(task_id, assistant_tokens)` matches OFF ↔ ON2560 ↔ ON4096
- Within-task pack order may shuffle; gates use per-task aggregates

## Lease

- Single GPU 0 claimed for N=2560; released at 2026-07-17T04:19:30Z
- Both GPUs idle after release
- No T4-R2 started
- All prior attempts retained under `arms/`
