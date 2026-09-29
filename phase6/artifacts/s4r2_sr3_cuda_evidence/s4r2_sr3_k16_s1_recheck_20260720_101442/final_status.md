# S4-R2-SR3-K16-S1-RECHECK final_status

- RUN_DIR: `/root/autodl-tmp/agentic-gov-runs/s4r2_sr3_k16_s1_recheck_20260720_101442`
- execution_unit: S4-R2-SR3-K16-S1-RECHECK
- promotion_commit: `ad12d5ed1c2db198576b10f5d1bf1688ea9de07d`
- freeze_sha: `594315bd618fa454c62dc52b0d9e2cdb5373f68d`
- K: 16 | pass_criterion: strict_success | candidates: 18 | rollouts: 288
- probe_checkpoint: pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720
- probe_date: 2026-07-20
- shards: concurrent GPU0/GPU1 (9+9 tasks)
- shard_exit_codes: {'shard0': 1, 'shard1': 1}
- detail_rows: 288 | sidecars: 18 | unique_indices_per_task: 0..15
- s1_to_direct_rl: 12 | s1_to_curriculum: 6 | s1_remaining: 0
- effective_routes: {"canary": 106, "curriculum": 92, "direct_rl": 102, "rejected": 0, "s1_recheck": 0}
- K16 success_count histogram: {"0": 6, "1": 2, "2": 1, "3": 3, "4": 2, "5": 1, "6": 2, "8": 1}
- overlay_ok: true | preserve_original_k8: true
- K8 originals: untouched under phase6/artifacts/s4r2_sr3_cuda_evidence/.../classification/
- effective overlay dir: `/root/autodl-tmp/agentic-gov-runs/s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay`

## Warnings
- Shard processes exited non-zero (exit=1) after writing 144 detail rows each: sidecar aggregation failed because draft shard manifests only contained {task_id,task_type}, so detail expected_terminal_action was None. strict_success used task.metadata and is valid.
- Repaired offline: filled expected_terminal_action from stream1 metadata/candidate; re-aggregated 18 sidecars; fail-closed overlay passed. Raw pre-enrich details saved as free_rollout_detail.raw_pre_eta_enrich.jsonl per shard.
- Known non-fatal vLLM plugin error: ModuleNotFoundError art_vllm_runtime (same as K8).

## Input hashes (verified)
- hard_tasks: b6db8a11fedef31af320a12e2fa66fa3b274ebbd6613d8ea307d25b3425bddbd
- generation_manifest: cfecf851eae0e468def11f17d4cf1646fd59e208287432ba33e6951e356f8ec6
- candidate_manifest: df5fa088ea4b1be9facd6a2b43a0dad5fdf589099d7d3dd4e499c32a42a712f4
- s1_recheck_queue: 351fb4f9f6f3eba950ac21bdfa9035cbf57f2251ab0619825843d27ac612aaeb

## Output hashes
See `hashes.json`.
