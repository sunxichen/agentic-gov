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
  * `agent_sft.qwen3_8b_lora.yaml` — Agent SFT (Qwen3-8B-Instruct + LoRA).
  * `simulator_sft.qwen3_4b_lora.yaml` — Simulator SFT (Qwen3-4B-Instruct + LoRA).
  * `smoke_test_tokenization.py` — Hard pre-flight gate; **must** pass
    before any real training run (plan §7.4).

Workflow:

```bash
# 1. Convert Stream ① → ShareGPT + manifest.
python -m phase3.data.convert_stream1_to_llamafactory \
    --stream1-dir   phase2/runs/<run>/stream1_final \
    --trajectory-dir phase2/runs/<run> \
    --out-dir       phase3/datasets/stream1_v<version>

# 2. Family-level split.
python -m phase3.data.split_family \
    --dataset-root  phase3/datasets/stream1_v<version>

# 3. Pre-flight smoke test (per-role loss mask + <analysis> survival).
python phase3/llamafactory/smoke_test_tokenization.py \
    --dataset-dir   phase3/datasets/stream1_v<version>/llamafactory \
    --dataset       agent_sft_main

# 4. Start training.
llamafactory-cli train phase3/llamafactory/agent_sft.qwen3_8b_lora.yaml
```
