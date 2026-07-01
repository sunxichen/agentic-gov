# Phase 6 server-side requirements pin (2026-06-22, updated 2026-06-29)

CUDA server `/root/autodl-tmp/src/OpenPipe-ART-main` split-venv.
Formal GRPO training must use these exact versions.

## Training stack: `OpenPipe-ART-main/.venv`

| package | version |
|---|---|
| openpipe-art | 0.5.18 |
| trl | 0.20.0 |
| transformers | 5.2.0 |
| unsloth | 2026.3.3 |
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 (must match torch; lockfile may pull 0.27.0 from PyPI which is incompatible) |
| peft | 0.19.1 |
| accelerate | 1.7.0 |
| wandb | 0.25.0 |
| openai | 2.38.0 |
| agentic-gov | 0.1.0 (editable, `--no-deps` to avoid polluting training venv) |

## vLLM runtime: `OpenPipe-ART-main/vllm_runtime/.venv`

| package | version |
|---|---|
| vllm | 0.20.2rc1.dev168+gecd0b60aa.cu129 |
| torch | 2.11.0+cu128 |
| transformers | 5.6.2 |
| flashinfer-python | 0.6.8.post1 |
| ninja | installed in venv bin (FlashInfer JIT requires it on PATH) |

## ART source pin

- Repo: `https://github.com/OpenPipe/ART.git`
- Commit: `e7606bf92e109981d9793c6e592d2c261253f11e` (2026-06-18, pre-vLLM-0.23.0 upgrade)
- Do NOT use `main` (uses vllm 0.23.0) or commit `927be75a` (vLLM upgrade point).
- Do NOT use commit `2e519894` (CUDA13/cu13 migration branch).

## System

### Original AutoDL server (pre-2026-06-22)

- CUDA driver: 580.105.08
- GPUs: 3x NVIDIA RTX 4090 (48G each)
- Python: 3.12.13

### New server (2026-06-29 rebuild)

- CUDA driver: 580.126.20
- GPUs: 2x NVIDIA RTX A6000 (48G each)
- Python: 3.12.13 (via `uv python install`)
- Container mount: `-v ~/sunxichen:/root`
- Proxy: mihomo on `127.0.0.1:7890` (required for git clone and PyPI downloads)

## Required path layout under `/root/autodl-tmp`

| path | purpose |
|---|---|
| `src/OpenPipe-ART-main/` | ART source + split venvs |
| `src/OpenPipe-ART-main/.venv/` | Training venv (torch, trl, art, unsloth) |
| `src/OpenPipe-ART-main/vllm_runtime/.venv/` | vLLM runtime venv (vllm, flashinfer) |
| `checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212/` | Agent seed (merged full model) |
| `models/modelscope/Qwen__Qwen3-4B/` | Simulator base model |
| `checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070/` | Simulator LoRA adapter |
| `data/stream1_v1.0/` | Agent SFT / GRPO training data |
| `data/stream2_v1.0/` | Simulator SFT data (not needed for GRPO but transferred) |
| `hf-home/` | HuggingFace cache (empty dir, populated at runtime) |

Additional paths in `/root/agentic-gov` (already in repo, no transfer needed):

| path | purpose |
|---|---|
| `models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli/` | NLI verifier local model |
| `phase2/verifier_config/nli_hypotheses.frozen_v2.yaml` | Frozen NLI threshold config |
| `.env` | DeepSeek API key, WANDB config |

## Environment recovery procedure (from scratch)

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
```

### 2. Clone ART and checkout pinned commit

```bash
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
mkdir -p /root/autodl-tmp/src
cd /root/autodl-tmp/src
git clone --depth 1 https://github.com/OpenPipe/ART.git OpenPipe-ART-main
cd OpenPipe-ART-main
git fetch --depth 1 origin e7606bf92e109981d9793c6e592d2c261253f11e
git checkout e7606bf92e109981d9793c6e592d2c261253f11e
```

### 3. Build training venv

```bash
uv python install 3.12.13
uv sync --frozen --extra backend --python 3.12.13
```

Fix torchvision compatibility (lockfile may pull 0.27.0 from PyPI which is incompatible with torch 2.11.0+cu128):

```bash
uv pip install --python .venv/bin/python "torchvision==0.26.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
```

Install agentic-gov without dependencies (avoid polluting training venv):

```bash
uv pip install --python .venv/bin/python --no-deps -e /root/agentic-gov
```

### 4. Build vLLM runtime venv

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime
uv sync --frozen --python 3.12.13
```

### 5. Restore model / data / checkpoint artifacts

Copy from transfer bundle or download:

- `models/modelscope/Qwen__Qwen3-4B/` (simulator base, ~7.5 GiB)
- `checkpoints/agent_sft/qwen3_8b_lora_r128/merged_artenv_peft_20260614_180212/` (agent seed, ~16 GiB)
- `checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070/` (simulator LoRA, ~500 MiB)
- `data/stream1_v1.0/` (training data)

### 6. Fix chat template on simulator base model

The base model `Qwen__Qwen3-4B` ships with Qwen3 native template (contains `enable_thinking`).
SFT used `template: qwen` (pure ChatML, no thinking tokens). The `HttpSimulatorBackend` renders
prompts locally using `SIM_TOKENIZER` (base model path), so the base model's `tokenizer_config.json`
must carry the corrected template. See ADR: `adr-phase3-chat-template-qwen-not-qwen3.md`.

```bash
# Copy corrected chat_template.jinja from LoRA checkpoint to base model dir
cp /root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070/chat_template.jinja \
   /root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B/chat_template.jinja

# Sync tokenizer_config.json (minloop_launcher.normalize_tokenizer_dirs does this at runtime,
# but doing it now ensures correctness even if that step is skipped)
/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python -c "
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir
r = normalize_tokenizer_dir('/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B')
print(f'changed={r.changed} actions={r.actions}')
"
```

### 7. vLLM sim server PATH fix

FlashInfer JIT compilation needs `ninja` on PATH. The `ninja` binary is in
`vllm_runtime/.venv/bin/` but vLLM subprocesses don't inherit that path.
When starting the sim server manually or via `sim_server.py`, ensure:

```bash
export PATH="/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin:$PATH"
```

Note: `phase6_full_grpo.sh` and `minloop_launcher.py` start vLLM via `sim_server.py` which
uses `subprocess.Popen` with `env=os.environ.copy()`. The PATH must be set in the launcher
shell environment before running the GRPO script.

## Smoke test checklist

After environment recovery, verify each component before launching formal training:

1. **Path verification**: all paths in the table above exist.
2. **Training venv imports**: `torch`, `transformers`, `trl`, `art`, `peft`, `unsloth`, `agentic_gov` all import OK; `torch.cuda.is_available()` returns True.
3. **vLLM runtime imports**: `vllm`, `torch` import OK; `vllm.__version__` matches pin.
4. **NLI service**: starts on GPU 0, `/health` returns 200, `/infer` returns correct entailment scores.
5. **Sim server**: vLLM starts with Qwen3-4B + LoRA, `/health` returns 200, `/v1/models` lists both base and `simulator_sft`, completions API returns coherent Chinese text.
6. **Chat template**: rendered prompt ends with `<|im_start|>assistant\n` (no ` AppModule` thinking block).
7. **minloop_launcher import**: `phase6.art.minloop_launcher` imports without error.

## Constraints

- Do NOT set `ART_ALLOW_OPTIONAL_IMPORT_SHIMS=1` for formal training (seed-verify only; installs fake Megatron symbols).
- Before upgrading any version, re-verify `model_config.py` shims still apply:
  - `_install_vllm_trl_compat_shim` (GuidedDecodingParams alias for TRL 0.20 on newer vLLM)
  - `register_model_with_backend` `engine_args.max_lora_rank` propagation to the dedicated vLLM runtime
- This ART/TRL version does NOT expose `kl/approx_kl/policy_loss/clip_ratio`; monitor drift via `loss/entropy`, `loss/grad_norm`, and val metrics.
- 2-GPU topology: trainer + simulator + NLI on GPU0, agent inference on GPU1 (see `launch_phase6_varmix_rewardv2_diag.sh`).
- `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set by `phase6_full_grpo.sh`; all models must be available locally.
