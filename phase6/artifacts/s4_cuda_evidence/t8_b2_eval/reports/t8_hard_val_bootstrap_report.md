# T8 hard-val bootstrap report

- eval_run: `s4_t8_b2_eval_20260718_123322`
- variant: **B2-resume38-optimizer-reset**
- overall_gate_passed: **False**
- primary CI lower: `-0.024305555555555556` (must > 0); passed=False
- point estimate Δ: `-0.0020833333333333333`
- CI upper: `0.02013888888888889`
- hard B2 pass@8 / rollout: `0.8555555555555555` / `0.6645833333333333`
- hard SFT pass@8 / rollout: `0.8666666666666667` / `0.6666666666666666`
- old B2 pass@8 / rollout: `1.0` / `0.910175879396985`
- old non-degradation: `True`
- safety passed: `True`
- validation_failures: `["dual_val validate/write: bootstrap_ci.status must be 'pending_s3_cuda_execution' in T6 Dev; got 'evaluated'"]`

## Mandatory deviation label

Accepted evaluation arm is B2-resume38-optimizer-reset, not uninterrupted B2. After SIGSEGV following step 38, owner prospectively directed in-place resume from checkpoint 0038 before any eval outcome. Adapter weights, step numbering and absolute cosine LR schedule continued; optimizer moments and process-local rolling guard/fuse state reset. Raw selection audit is 408 rows because step 38 gather repeated; deterministic last-8-per-outer-step analytical projection is 400 rows covering all 50 steps. Positive evaluation applies only to this exact resumed artifact; do not claim canonical uninterrupted B2 replication. Aborted fresh run s4_t8_b2_20260718_112657 contributed no accepted weights/updates.

- historical_t4r2_residual_gate_v1: REJECT_frozen_unchanged
