# Phase 6 CUDA 2-GPU launch defaults (promoted from smoke s4bsmoke_130246)

> Date: 2026-07-10  
> Smoke: `s4bsmoke_130246` — full `VAL_GROUPS_PER_STEP=199` validation stable  
> Scripts: `scripts/phase6_full_grpo.sh`, `scripts/launch_phase6_strict_4b_tier0.sh`, `scripts/launch_phase6_strict_4b_tier0_autoshutdown.sh`

## Promoted defaults

| Env | Old (3-GPU / legacy) | New default (2× RTX A6000) |
|-----|----------------------|------------------------------|
| `REWARD_MAX_CONCURRENCY` | unset (unlimited reward path) | `16` |
| `AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON` | unset (vLLM ~0.92 OOM on GPU1) | `{"gpu_memory_utilization":0.70}` |
| `NLI_DEVICE` | `cuda` with `NLI_GPU_ID=2` | `cuda` with `NLI_GPU_ID=1` |
| `NLI_GPU_ID` empty | fell back to invalid GPU 2 on 2-GPU box | explicit `1` (agent inference card) |
| `SIM_GPU_ID` | `2` | `0` (trainer + simulator) |
| `SIM_GPU_UTIL` | `0.6` | `0.3` |

## Unchanged (smoke-confirmed)

- `VAL_GROUPS_PER_STEP=199`
- `ADJUDICATOR_MAX_CONCURRENCY=8`
- `AGENT_MAX_CONCURRENT_REQUESTS=64`
- `SIM_GPU_UTIL=0.3` (simulator memory cap)

## Config dump

`phase6_full_grpo.sh` now records `REWARD_MAX_CONCURRENCY` and always sets agent vLLM extra args default in `config.env` + launch banner when using script defaults.

## 3-GPU override

On boxes with GPU2 dedicated to NLI/sim, override at launch:

```bash
export SIM_GPU_ID=2 SIM_GPU_UTIL=0.6 NLI_GPU_ID=2
```

## ADR cross-reference

See addendum in `research-proposal/adr-phase6-rollout-throughput-4b-adoption-and-stop-infra-optimization.md` (§2-GPU validated launch defaults, 2026-07-10).