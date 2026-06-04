# Phase 3 LlamaFactory training entry

This directory holds the static training configuration that LlamaFactory
reads.  The runtime dataset (`agent_sft_*.jsonl`) lives under
`phase3/datasets/stream1_v<version>/llamafactory/`; the YAML below
points at that path via `dataset_dir`.

Files:

  * `dataset_info.template.json` — registration template; the *actual*
    `dataset_info.json` consumed by LlamaFactory is written next to the
    JSONL files by `phase3.data.convert_stream1_to_llamafactory.convert_dir`
    so that the dataloader does not need to know any path other than
    `dataset_dir`.
  * `agent_sft.qwen3_8b_lora.yaml` — Agent SFT (Qwen3-8B + LoRA).
  * `simulator_sft.qwen3_4b_lora.yaml` — Simulator SFT (Qwen3-4B + LoRA).
  * `smoke_test_tokenization.py` — Hard pre-flight gate; **must** pass
    before any real training run (plan §7.4).

Workflow:

```bash
# 1. Prepare Agent SFT dataset from the frozen Phase 2 rc4 release.
#    This applies diagnostics/rescan_diff.jsonl + rescan_final_summary.json
#    so the trainer sees 3996 post-rescan rows, not the original 4110 rows.
bash phase3/scripts/prepare_agent_sft_dataset.sh \
    --stream1-dir phase2/releases/phase2_v1.0-rc4/stream1 \
    --rescan-diff phase2/releases/phase2_v1.0-rc4/diagnostics/rescan_diff.jsonl \
    --out-dir phase3/datasets/stream1_v1.0

# 2. Prepare Simulator SFT dataset (Phase 3 starts this run; Phase 4 owns the gate).
bash phase3/scripts/prepare_simulator_sft_dataset.sh \
    --stream2-dir phase2/releases/phase2_v1.0-rc4/stream2 \
    --out-dir phase3/datasets/stream2_v1.0

# 3. On the CUDA server, download models (never pull these on the M1 dev laptop).
MODELS="agent simulator" MODEL_DIR=/data/models \
  bash phase3/llamafactory/download_checkpoints_modelscope.sh

# 4. Server pre-flight smoke test (per-role loss mask + <analysis> survival).
python phase3/llamafactory/smoke_test_tokenization.py \
    --dataset-dir /data/datasets/stream1_v1.0/llamafactory \
    --dataset agent_sft_main_train \
    --tokenizer /data/models/Qwen__Qwen3-8B

# 5. Server training with explicit paths; scripts generate a patched YAML under OUTPUT_DIR.
bash phase3/scripts/run_agent_sft.sh \
    --model /data/models/Qwen__Qwen3-8B \
    --dataset-dir /data/datasets/stream1_v1.0/llamafactory \
    --output-dir /data/checkpoints/agent_sft/qwen3_8b_lora_r128

bash phase3/scripts/run_simulator_sft.sh \
    --model /data/models/Qwen__Qwen3-4B \
    --dataset-dir /data/datasets/stream2_v1.0/llamafactory \
    --output-dir /data/checkpoints/simulator_sft/qwen3_4b_lora_r64

# 6. Server L1/L2 eval generation + reports.
bash phase3/scripts/run_agent_eval_l1_l2.sh \
    --dataset /data/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.jsonl \
    --manifest /data/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl \
    --model /data/models/Qwen__Qwen3-8B \
    --lora-path /data/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-<step> \
    --out-dir /data/eval_runs/agent_sft/checkpoint-<step>

# 7. Server L3 scripted replay, then local/server exit gate.
python -m phase3.eval.l3_scripted_rollout_eval \
    --stream1-dir phase2/releases/phase2_v1.0-rc4/stream1 \
    --manifest /data/datasets/stream1_v1.0/splits/eval_holdout/agent_sft_eval_holdout.manifest.jsonl \
    --model /data/models/Qwen__Qwen3-8B \
    --lora-path /data/checkpoints/agent_sft/qwen3_8b_lora_r128/checkpoint-<step> \
    --out-dir /data/eval_runs/agent_sft/checkpoint-<step>

python -m phase3.eval.phase3_exit_gate \
    --l1-report /data/eval_runs/agent_sft/checkpoint-<step>/l1_report.json \
    --l2-report /data/eval_runs/agent_sft/checkpoint-<step>/l2_report.json \
    --l3-report /data/eval_runs/agent_sft/checkpoint-<step>/l3_report.json \
    --out /data/eval_runs/agent_sft/checkpoint-<step>/phase3_exit_gate_report.json
```
