# PLAN030 P5-T4 — Long-Horizon GRPO GPU-E Request Packet

**Status:** CPU packet frozen. `execution_authorized=false` until an exact owner
GPU-E receipt binds this packet self-hash and a phase ceiling.

**Does not authorize:** CUDA, model load, GRPO training, provider calls, T5
holdout, commit, or push.

## Frozen identities

| Pin | Value |
|---|---|
| Contract | `plan030_p5_t4_contract_v1` (`phase6/data/plan030_p5_t4_contract_v1/contract.json`) |
| Request packet | `phase6/data/plan030_p5_t4_packet_v1/request_packet.json` |
| Schedule | `phase6/data/plan030_p5_t4_schedule_v1/` (500 steps × 8 groups) |
| Membership | tasks sha `8fbc21c1…` · manifest self `576ed447…` |
| Start | pre-RL SFT **ckpt720** only (never C15-FWRP2) |
| Reward | `5482babb…` / v3 terminal-gated |
| Judge | JRA hybrid, adjudicator **on** (deepseek-v4-flash) |
| Shape | K=8, 8 groups/step, 500-step anchor, **32,000** base rollouts (+1,600 optional reserve) |
| Hypers | LR cosine 1e-5→3e-6 absolute step; KL 0.08; seed root 20260609 |

Recompute digests with:

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
```

## Expert audit trail (full text in-repo)

1. `research-proposal/expert-consult-p5-t4-planning-20260812.md`
2. `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md`
3. `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`

## Hard-stop short list (owner-adopted)

See contract `hard_stop_registry`. Summary:

- **AUTO HARD-STOP:** identity/JRA/receipt break; silent judge fallback into gradient; NaN/Inf; split contamination; simulator opening leak; schedule/anchor mismatch; budget ceiling.
- **HARD PAUSE + OWNER:** R2 `U99 < −5pp` same terminal ×2 consecutive full-300 looks; futility@200; quality probe L99>5%; judge infra burst/sustained; R3/R4 confirmed fails; rare-cell replacement exhaustion; `prob_ratio_max>4`.
- **Not hard:** Finish −1.64 point estimate; train-batch 5% format one-shot; cell n=25 R2; entropy alone.
- **Formal science:** T5/T6 only.

## Phase ladder (receipt-gated)

| Phase | Scope | Episodes |
|---|---|---:|
| A | CPU packet (this freeze) | 0 |
| B | Env exploration | ≤16 |
| C | Rule-15 episode-path smoke | ≤64 |
| D | Disposable 10-step GRPO smoke | 640 |
| E1–E5 | 100-step waves to 500 | 6,400 each |
| F | Candidate freeze | 0 |

## Modules

| Role | Module |
|---|---|
| Contract | `phase6.plan030_p5_t4_contract` |
| Schedule | `phase6.plan030_p5_t4_schedule` |
| Packet | `phase6.plan030_p5_t4_packet` |
| Evidence | `phase6/artifacts/plan030_p5_t4_packet_evidence/` |

Train driver / live launchers are **not** in this CPU freeze; they require a
separate implementation wave after owner GPU-E authorization.
