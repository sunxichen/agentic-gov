# T8 B2 dual-val eval startup — `s4_t8_b2_eval_20260718_123322`

- generated_at: `2026-07-18T12:33:30Z`
- agent: `cuda-t8-b2-eval`
- run_dir: `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_eval_20260718_123322`
- tmp_root: `/tmp/p6s4t8e_20260718_123322`
- lease: active on GPUs [0,1]

## Mandatory deviation label

**Accepted evaluation arm: `B2-resume38-optimizer-reset` (not uninterrupted B2).**

After SIGSEGV following step 38, owner prospectively directed in-place resume from
checkpoint 0038 before any eval outcome. Adapter weights, step numbering and absolute
cosine LR schedule continued; optimizer moments and process-local rolling guard/fuse
state reset. Raw selection audit is 408 rows because step 38 gather repeated;
deterministic last-8-per-outer-step analytical projection is 400 rows covering all 50
steps. Positive evaluation applies only to this exact resumed artifact; do not claim
canonical uninterrupted B2 replication. Aborted fresh run `s4_t8_b2_20260718_112657`
contributed no accepted weights/updates.

## Train handoff

- run: `s4_t8_b2_20260718_092012`
- final adapter: `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_092012/.art/agentic-gov-phase6-grpo/models/agent-grpo-s4_t8_b2_20260718_092012/checkpoints/0050/adapter_model.safetensors`
- SHA-256: `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10` (local + archive equal)
- train_steps: 50 unique history steps (1..50)
- selection_audit: 408 raw / 400 dedup
- passed_operational: true
- train lease: released

## Preflight

- EXPECTED_SYNC_LINEAGE / .dev-lineage: match
- packet manifest: pass
- freeze lock packet_freeze_commit: match
- datasets / hard-val / old-val / panel hashes: pass
- GPUs idle; no residual train/eval processes; no active Phase 6 lease
- proxy 127.0.0.1:7890: ok
- secret scan pre: pass
- SFT baseline reuse: T6 `/root/autodl-tmp/agentic-gov-runs/s3_t6_baseline_eval_20260715_171921` (1440/1592 rows; frozen anchors match)

## Plan

1. GPU0: hard val B2 (180×K=8=1440)
2. GPU1: old val B2 (199×K=8=1592)
3. Reuse T6 SFT details (no re-run)
4. dual_val + family-clustered bootstrap (seed 20260718, n=10000, α=0.05)
5. Archive compact evidence; release lease; prove idle
