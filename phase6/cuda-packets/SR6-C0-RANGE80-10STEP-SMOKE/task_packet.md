# SR6 C0 Range-80 10-step Mechanical Smoke

**Scope:** independent C0-based 10-step mechanical validation only.  
**Not:** C0→C15 efficacy prefix, admission, final holdout/eval, re-K8, provider redesign, commit/push.

## Identity pins

| Item | Value |
| --- | --- |
| Dataset | `phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/range80_unique_candidate_skeleton.jsonl` |
| Manifest SHA256 | `ac4f21e7ab1fad10ec4960d1504b6d903772b6942a3c7b656f41c9f4fbce6191` |
| Actions | Finish40 / Escalate24 / FinishWithRefusal16 |
| K8 | scores 2..6; exact K=8 |
| ABF | account_balance_query×Finish direct-gradient = 0 |
| Reward-v3 binding | `sr5-final-prepared-pool-k8-v3-r1` |
| Config SHA256 | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| Freeze SHA256 | `a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352` |
| Start | fresh SFT `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720` |
| Mechanical | `train_steps=10`, `groups_per_step=8`, `group_size_k=8` → 80 unique / 640 rollouts |

## Accepted scientific surface (recovered, not guessed)

Recovered from accepted T8-B2 / Tier-0 Phase6 training identity:

- `LR=1e-5`, `LR_SCHEDULE=cosine_decay`, `LR_START=1e-5`, `LR_END=3e-6`
- `KL_PENALTY_COEF=0.08`
- `SEED=20260609`
- Grad guard + tiered train fuse (T8 defaults)
- `ART_ROLLOUT_WEIGHTS_MODE=merged`
- No learnability pool / variance-aware / ART weighting prototype
- No hard wallclock cap (owner-monitored)

## Stop conditions

- Exactly 10 outer steps; do **not** train step 11
- Do **not** auto-start C0→C15
- Mechanical gates only (not hard-dev lift / residual sign)
