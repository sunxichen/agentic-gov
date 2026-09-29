# final_status — FAIL

- run: `s4_t8_b2_eval_20260718_123322`
- variant: B2-resume38-optimizer-reset
- overall_gate_passed: False
- primary CI lower: -0.024305555555555556
- primary passed: False
- safety passed: True
- old-val non-degradation: True
- lease: released
- residual_processes: none
- gpus: [{'index': 0, 'name': 'NVIDIA GeForce RTX 4090', 'memory_used_mib': 0.0, 'util': 0.0}, {'index': 1, 'name': 'NVIDIA GeForce RTX 4090', 'memory_used_mib': 0.0, 'util': 0.0}]
- validation_failures: ["dual_val validate/write: bootstrap_ci.status must be 'pending_s3_cuda_execution' in T6 Dev; got 'evaluated'"]

## Mandatory deviation label

Accepted evaluation arm is B2-resume38-optimizer-reset, not uninterrupted B2. After SIGSEGV following step 38, owner prospectively directed in-place resume from checkpoint 0038 before any eval outcome. Adapter weights, step numbering and absolute cosine LR schedule continued; optimizer moments and process-local rolling guard/fuse state reset. Raw selection audit is 408 rows because step 38 gather repeated; deterministic last-8-per-outer-step analytical projection is 400 rows covering all 50 steps. Positive evaluation applies only to this exact resumed artifact; do not claim canonical uninterrupted B2 replication. Aborted fresh run s4_t8_b2_20260718_112657 contributed no accepted weights/updates.
