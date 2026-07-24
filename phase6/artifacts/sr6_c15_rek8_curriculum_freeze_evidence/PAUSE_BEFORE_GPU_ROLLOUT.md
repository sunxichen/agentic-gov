# PAUSE — before C15 re-K8 GPU rollout (1264 episodes)

**Status:** HARD STOP before dual-GPU workload.  
**Owner:** pause for ADR on C15 adapter serving path (merge-into-base vs unmerged LoRA).  
**Date:** 2026-07-24

## What is frozen and must not be discarded

| Item | Location / value |
| --- | --- |
| CPU freeze | `phase6/data/sr6_c15_rek8_curriculum/` |
| Freeze SHA | `1437a33b1f968f231d1a488895f5a32cc0953752672cb8cbae85f2b43212d1dd` |
| Skeleton / schedule | `c90bb90f…` / `28d0f7e2…` |
| CPU receipt | this directory (`cpu_freeze_receipt.json`, `hashes.json`) |
| Code (synced remote) | `/root/agentic-gov/phase6/sr6_c15_rek8_*.py` |
| Remote freeze | `/root/agentic-gov/phase6/data/sr6_c15_rek8_curriculum/` |
| C15 adapter path | `/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538/.art/agentic-gov-phase6-grpo/models/agent-grpo-c0c15_0724_084538/checkpoints/0015` |
| C15 content pin (receipt) | `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390` |
| GPU | remote idle at pause; **no** `c15rek8_*` run dir; **no** 1264 episodes started |

## Explicitly not done

- Dual-GPU 1264-episode rollout
- Merge artifact materialization (pending ADR)
- C30 / admission / training / final holdout/eval
- Commit / push

## Why paused (serving path)

Current draft executor loads:

```text
agent = VllmAgentBackend(
  model = merged_4b_ckpt720 (SFT dense),
  lora_path = C15 checkpoint0015 adapter,  # enable_lora=True
)
```

Historical phase6 evidence (exp-025 / ART discussion) shows **unmerged LoRA serving** on this stack is often **~10–20× slower** than dense/merged serving. Formal C0→C15 training itself used `ART_ROLLOUT_WEIGHTS_MODE=merged` for train-time rollouts.

For a **static** C15 re-K8 (one policy, 1264 episodes, dual GPU), merge-once-then-serve-dense is the natural default candidate — but **identity hashing, equivalence, and ownership of a merged tree** need an ADR before paid workload.

## ADR questions (not decided here)

1. **Serving mode for C15 re-K8 agent:**  
   A) one-shot PEFT merge of C15 adapter into SFT base, vLLM **without** `enable_lora`;  
   B) keep unmerged LoRA (`enable_lora=True`) as currently coded;  
   C) other (e.g. ART merged export already on disk).
2. **Identity pin:** what SHA binds the executed agent weights (adapter content SHA vs merged tree SHA vs both)?
3. **Equivalence claim:** does merge-once claim weight-level equivalence to unmerged LoRA at temp=1.0 sampling, or only “intended policy” operational equivalence?
4. **Disk path / cleanup:** where the merged tree lives; whether it is disposable after re-K8; fail-closed if merge drifts from pin.
5. **Simulator path unchanged?** (still frozen simulator base + simulator LoRA — independent of agent merge decision.)

## Resume rule

Do **not** start 1264 episodes until Owner records an ADR answer covering questions 1–3 at minimum.  
CPU freeze + remote sync remain valid inputs; only the agent materialization / preflight identity block may change under ADR.
