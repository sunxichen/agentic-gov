# PLAN030 P3 GPU-A — C15 → C15-FWRP Patch Train + Same-Policy Eval Packet

**Status:** CPU-ready packet only. `execution_authorized=false` until the owner issues an exact receipt. This packet does not authorize CUDA, model load, SFT, K8, GRPO, Bridge, C20/C25, or provider calls by itself.

## Frozen scientific scope

| Item | Value |
| --- | --- |
| Task | P3-T6 / GPU-A (P3-T8 execution under separate owner gate) |
| Starting checkpoint | `C15` (`c0c15_0724_084538` / `0015`) |
| Output checkpoint label | `C15-FWRP` |
| Out of scope labels | `C20-FWRP`, `C25-FWRP` (T10–T14) |
| Training rows | exact **288** = 144 FWR (T3) + 144 retention (T4) |
| Epochs | exact **1** |
| ART `train_sft` batch size | exact **2** (owner pin; not free positive-int choice) |
| Gradient accumulation | **none** (`gradient_accumulation_steps=1`) |
| Optimizer steps | exact **144** = 288 rows / batch 2 / 1 epoch / no accumulation |
| Learning rate | constant `5e-6` (cap `<= 5e-6`; no warmup) |
| Sample order | `stable_source_order_fwr_then_retention_v1` / seed `PLAN030_P3_T6_TRAINING_ORDER_V1` |
| Provider budget | **0** during train/eval; fallback **0** |

### Same-policy C15 reuse audit (D-P3-5)

| Panel | Verdict | New C15 episodes |
| --- | --- | ---: |
| Corrected capability probe 32×K8 | **REUSE** P2 C15 arm (policy identity `fea82a0b…` exact match) | 0 |
| `hard_val_v1_prime` 176×K8 | **REFRESH** | 1408 |
| Surface diagnostic 12×K8 | **REFRESH** | 96 |
| Absent-delegation 16×K8 | **REFRESH** | 128 |

- **C15-FWRP** executes all four panels: **1888** episodes.
- **Current-policy C15** executes hard_val + surface + absent: **1632** episodes.
- **Frozen new-episode ceiling: 3520** (max 3776 only if probe reuse failed; it did not).

Surface panel measurement label (mandatory):

```text
WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT
```

Surface results may never support a semantic-family-generalization claim.

## Bound identities (must match freeze + receipt)

Pinned by `phase6/data/plan030_p3_t6_packet_v1/packet_freeze.json` and `identity_manifest.json`:

- T3 accepted trajectories SHA-256: `57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814`
- T3 request freeze: `1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6`
- T3 generation manifest: `8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908`
- T4 freeze: `52ce279b002826c06c4dd790f52b4dca602baa6add2982dd4421d9233de97072`
- T4 membership: `0f0d862481a797a1f0cf37461634489d92c23fc043f3747a57968c0ccbcc32dd`
- T4 nested retention source (gitignored; sync must transfer + pin-verify): `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl` SHA-256 `14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724` (62081946 bytes)
- T5C accepted task freeze: `61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912`
- T5C K8 schedule freeze: `1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087`
- T5C style policy identity: `e42dd3658bb9274a0c61521b2622984135b07d4ec9c2af48144d54aae1803897`
- P2 corrected live policy identity: `fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16`
- P2 probe schedule: `df4e53de510d6d9b79e85b43bf4c773ebf4ad41116d1e62311a2b9ef7494af99`
- `hard_val_v1_prime` panel: `166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539`
- Reward-v3: `sr5-final-prepared-pool-k8-v3-r1` / `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`
- C15 adapter content: `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390`
- C15 served merged tree (reference): `2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b`
- Simulator base: `/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B`
- Simulator LoRA: `/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070`
- Train interpreter (ART 0.5.18): `/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python`
- Eval interpreter (vLLM runtime): `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python`
- SFT backend: **ART native `TrainableModel.train_sft`** (not LLaMAFactory, not direct HF Trainer)
- LoRA lineage: r=128, alpha=64, dropout=0.05, bias=none, targets q/k/v/o/gate/up/down, `load_in_4bit=false`
- Train order: frozen `sample_order_index` 0..287, one epoch, **batch_size=2**, no gradient accumulation, **144 optimizer steps**, constant LR 5e-6, no shuffle/warmup
- Assistant-only masking: delegated to ART `response_only_labels` (receipt-bound ART source identity)
- Corrected C15 tokenizer identity: `bfeb2cd7…` / chat template: `72b15a81…`
- Simulator base/lora trees: `d44bf03b…` / `cc12e71e…`

## Resource gates

| Gate | Cap |
| --- | --- |
| Hardware | up to 2× NVIDIA GeForce RTX 4090 |
| Training wall-clock | ≤ 1.5 h |
| Evaluation wall-clock | ≤ 4.0 h |
| Total wall-clock | ≤ 5.5 h |
| New episodes | ≤ 3520 |

## Required owner inputs

1. Exact clean full 40-char commit (working tree clean including untracked).
2. Canonical owner receipt (`OWNER_APPROVED`, `owner_compute_approved=true`, `execution_authorized=true`) built from the template produced by:

   ```text
   PYTHONPATH=src:. python -m phase6.plan030_p3_t6_executor receipt-template --output /secure/OWNER_RECEIPT.json
   ```

   Receipt must bind: packet SHA-256, freeze contract SHA-256, reuse audit SHA-256, composition SHA-256, episode ceiling 3520, C15 tokenizer/chat digests, simulator tree digests, **dual** `train_interpreter_identity` + `eval_interpreter_identity` (path + binary + pyvenv_cfg + package fingerprint), `art_runtime_identity` (git HEAD + critical SFT source hashes), `training.backend=art_native_train_sft`, exact `training.batch_size=2` (owner pin), LoRA pins, exact run root. Legacy single-interpreter-only receipts fail closed. Batch sizes 1/16/auto/missing fail closed.

3. New empty run root (absolute path). Resume only when receipt SHA, run root, freeze, composition, and schedule hashes match exactly; no overwrite/mixed resume.

4. Two idle RTX 4090-class GPUs (or owner-declared equivalent recorded in the receipt).

## CPU modules (no execution by this packet alone)

| Role | Module |
| --- | --- |
| Freeze / schedules / composition | `phase6.plan030_p3_t6_freeze` |
| Receipt + CPU preflight | `phase6.plan030_p3_t6_executor` |
| ART-native train driver | `phase6.plan030_p3_t8_train_driver` + `plan030_p3_t8_art_adapter` |
| Dual runtime / host asset gates | `phase6.plan030_p3_t8_runtime_identity` |
| K8 eval driver (vLLM process) | `phase6.plan030_p3_t8_eval_driver` |
| Split finalizer | `phase6.plan030_p3_t8_pipeline --finalize-split` |
| Patch-gate report scaffolding | `phase6.plan030_p3_t6_report` |
| Packet data | `phase6/data/plan030_p3_t6_packet_v1/` |
| CPU evidence | `phase6/artifacts/plan030_p3_t6_evidence/` |

Live launch is **process-split**: ART venv train → mechanical `checkpoint_tree_sha256` handoff → vLLM venv eval → CPU finalizer. In-process single-interpreter live pipeline is refused.

## Launch sequence (owner-gated only)

```bash
# 1) CPU preflight (no backend import)
PLAN030_P3_GPUA_OWNER_APPROVAL=1 \
OWNER_RECEIPT=/secure/OWNER_RECEIPT.json \
OWNER_RECEIPT_SHA256=<64-hex> \
RUN_ROOT=/root/autodl-tmp/agentic-gov-runs/plan030-p3-gpua-<owner> \
bash phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/sync_and_preflight.sh --remote-preflight --i-have-owner-approval

# 2) Launch only after separate owner launch acknowledgment
PLAN030_P3_GPUA_OWNER_APPROVAL=1 \
PLAN030_P3_GPUA_LAUNCH_APPROVAL=1 \
OWNER_RECEIPT=... OWNER_RECEIPT_SHA256=... RUN_ROOT=... \
bash phase6/cuda-packets/PLAN030-P3-GPUA-FWRP/sync_and_preflight.sh \
  --remote-launch --i-have-owner-approval --i-have-owner-launch-approval
```

Pre-launch: GPU idle check. Post-exit: zero residual GPU compute processes. Both fail closed.

## Hard-stop conditions

Stop immediately if any of:

- policy / checkpoint / tokenizer / task membership / seeds / simulator / reward / report-contract drift
- eval tasks intersect any gradient path
- surface diagnostic labeled as semantic-heldout
- provider call or fallback
- GPU not idle before launch or residual process after exit
- wall-clock or episode ceiling exceeded
- attempt to start Bridge / GRPO / C20 / C25 under this receipt

## Result interpretation

Training success and lower loss never authorize Bridge-32. Only P3-T9 mechanical application of D-P3-6 on the exact eval outputs may emit:

- `PATCH_GATE_PASS_BRIDGE_ELIGIBLE`
- `PATCH_GATE_PASS_CAPABILITY_SATURATED_L2_TOPUP_REQUIRED`
- `PATCH_GATE_NARROW_MISS_ONE_RETRY_ELIGIBLE`
- `PATCH_GATE_FAIL_PHASE6_NOT_PROVEN`

All decisions keep `downstream_authorization=false` until a new owner gate.

## Explicitly not authorized

Bridge-32 rebuild, GRPO canary, C20/C25, provider generation, full `hard_val_v2`, hyperparameter search, second patch epoch without a new exact receipt, commit, or push.
