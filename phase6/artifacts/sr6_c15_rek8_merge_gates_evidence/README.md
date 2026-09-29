# C15 re-K8 merge gates evidence

**ADR:** D3 strict/static single-version merged serving (no vLLM non-zero LoRA).

| Gate | Result |
| --- | --- |
| Offline BF16 merge | PASS — `merge_and_unload` full safetensors under `/root/autodl-tmp/...` |
| Original C15 `0015` | Untouched |
| Equivalence smoke | PASS top-1 all prompts; structured completion match; free-text prompt1 completion drift recorded (max abs logit 0.5625) |
| Merged vLLM smoke | PASS — no `enable_lora`; ~450 tok/s batch-8 greedy; dense load OK |
| System disk | No large writes to 30G root |

## Pins

| Item | Value |
| --- | --- |
| Merged path | `/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16` |
| Merged tree SHA | `78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f` |
| SFT base tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| Adapter model SHA | `41b1fccad6f74844d5187fa1697d47d30bdf439ce945e875a4e57195f9a773c6` |
| Adapter tree_v1 | `f905323bb7789656c13d5c10139894480f64f1156bb81be38dac36c30666f123` |
| Formal content pin (lineage) | `b8de4fa4…fb390` (algorithm not recovered; bound as formal receipt lineage) |

## Not started by this packet alone

C30. 1264 dual-GPU rollout is a separate launch after freeze identity amendment.
