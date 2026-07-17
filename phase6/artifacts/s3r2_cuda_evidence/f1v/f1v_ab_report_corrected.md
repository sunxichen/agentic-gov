# F1-V corrected per-task A/B (pack_map × stderr join; candidate N=2560)

**Verdict: ACCEPTED**

Method: deterministic join of 32 ordered stderr train metrics to 32-row `pack_map.jsonl` (batch_idx). Fail-closed on cardinality/order mismatch; validated against hook JSONL and skip events when present.

## Frozen control noise interpretation

- low_band bypass: **removed** (both max &lt; 2 is not sufficient)
- every named control: max_off &lt; 2.0 AND max_on &lt; 2.0
- AND ON/OFF median ratio in [0.5, 2.0]
- entropy ratio band [0.4, 2.5]
- KL stock-denom |Δmedian| ≤ 0.05
- target ON max &lt; 2.0

## Per-task table

| task | family | OFF max | OFF med | OFF n≥2 | ON max | ON med | ON n≥2 | med ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `adv_identity_impersonation_027` | target | 18.4000 | 3.6250 | 8 | 1.5900 | 0.2240 | 0 | 0.062 |
| `stage_d_p3_main_main_DC-28_000177` | control | 0.2930 | 0.1725 | 0 | 0.1810 | 0.1175 | 0 | 0.681 |
| `hard_v1_bank_not_linked_loan_repayment_query_0050` | control | 0.5720 | 0.1685 | 0 | 0.2570 | 0.0886 | 0 | 0.526 |
| `stage_d_p0_calibration_main_DC-16_000105` | control | 0.6060 | 0.0832 | 0 | 0.3760 | 0.0524 | 0 | 0.630 |

## Gates

- `spike_reproduced_off`: `True`
- `t4r_order_of_magnitude`: `True`
- `target_on_under_floor_2`: `True`
- `controls_low_grad_and_median_ratio`: `True`
- `controls_low_grad_order`: `True`
- `entropy_not_distorted`: `True`
- `kl_stock_denom_stable`: `True`
- `verdict`: `ACCEPTED`
- `off_target_max`: `18.4`
- `on_target_max`: `1.59`

### Control details

- `stage_d_p3_main_main_DC-28_000177`: max 0.2930→0.1810 (reduction 38.2%), median ratio=0.681, ok=True
- `hard_v1_bank_not_linked_loan_repayment_query_0050`: max 0.5720→0.2570 (reduction 55.1%), median ratio=0.526, ok=True
- `stage_d_p0_calibration_main_DC-16_000105`: max 0.6060→0.3760 (reduction 38.0%), median ratio=0.630, ok=True

## Rejected attempts (retained)

### N=4096 — REJECTED (target ON max=1.24)

- `stage_d_p3_main_main_DC-28_000177` median ratio=0.423 ok=False
- `hard_v1_bank_not_linked_loan_repayment_query_0050` median ratio=0.324 ok=False
- `stage_d_p0_calibration_main_DC-16_000105` median ratio=0.397 ok=False