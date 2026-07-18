# S3-R3 / A4 Paired Eval — final_status

- **RUN_NAME:** `s3r3_a4_paired_eval_20260717_130916`
- **RUN_DIR:** `/root/autodl-fs/agentic-gov-runs/s3r3_a4_paired_eval_20260717_130916`
- **Dev lineage:** `1ee4c60`
- **Released at:** 2026-07-17T16:46:58Z
- **Verdict:** `PASS`
- **overall_gate_passed:** True
- **analyzer_exit_code:** 0

## Arms

- Arm A: both shards exit 0; merged 1824 clean rows
- Arm B: both shards exit 0; merged 1824 clean rows; frozen step-0015 LoRA
- Stream1: `/root/autodl-tmp/data/stream1_v1.0/stream1_final` + frozen SHAs
- TMP_ROOT: `/tmp/p6s3r3_20260717_130916` (short /tmp; not RUN_DIR/tmp)

## Notes

- Historical run `s3r3_a4_paired_eval_20260717_124409` left immutable
- No training / F5 / T8 / S4 / commit / push
- Pairing is task/K/contract identity; bootstrap seed analysis-only

