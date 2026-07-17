# Phase 6 S3-R2 F1-V CUDA Task Packet

## Scope

Execute only `F1-V` (`cuda-f1v-gradnorm-ab`): controlled A/B grad-norm
validation of the Phase 6 **policy-only** loss-norm floor patch on the
`adv_identity_impersonation` family vs normal families.

Do **not** start T4-R2 until F1-V is accepted. Do not train a 15-step
run here. Do not modify historical T4-R evidence. Do not commit.

Agent contract:

- Agent name: `cuda-f1v-gradnorm-ab`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- Single GPU lease (one card)

## Dev lineage (fill at packet freeze)

- Branch: `sunxichen/phase6-rl-exp`
- Dev HEAD: _(fill before CUDA launch)_
- CUDA checkout: `/root/agentic-gov`
- ART checkout: `/root/autodl-tmp/src/OpenPipe-ART-main`

## Patch (F1)

1. Apply **only**:
   `/root/agentic-gov/patches/art/phase6-s3r2-loss-norm-floor.patch`
2. `git apply --check` then `git apply` on the ART checkout.
3. Confirm the patch floors **policy loss only** (`_phase6_policy_denominator`);
   entropy still divides by stock `denominator`; KL/`masked_mean` and
   grad-guard are unchanged.

## Flags

```bash
# OFF arm
unset PHASE6_LOSS_NORM_FLOOR
# or PHASE6_LOSS_NORM_FLOOR=0

# ON arm
export PHASE6_LOSS_NORM_FLOOR=1
export PHASE6_LOSS_NORM_N=512   # F1-V candidate starting point, NOT proven P50
```

`N_norm=512` is an **F1-V candidate** only. It is not the observed T4-R
assistant-token P50 (~160). If the 16.4-class outlier remains above the
guard floor, retune `PHASE6_LOSS_NORM_N` **within F1-V only** and re-record.

Grad-guard remains enabled as backstop (`PHASE6_GRAD_GUARD_ENABLED=1`).

## Scientific contract

- Checkpoint: `merged_4b_ckpt720` (same as T4-R)
- K=8 rollouts per task, single gradient pass per arm
- Tasks: at least `adv_identity_impersonation_027` plus 2–3 normal-family
  control tasks under the same sampling/serving contract as T4-R
- Record per batch: pre-clip `grad_norm`, `seq_len`, `assistant_tokens`,
  group id, arm (off/on)

## Acceptance (all required)

- [ ] Patch off: adv family grad_norm spike reappears (order of magnitude
      consistent with T4-R step-14 skips; rolling median context logged)
- [ ] Patch on: adv family grad_norm back to control family order of
      magnitude and **under** guard abs floor 2.0; control family change
      is noise-range
- [ ] Entropy/KL telemetry scale not distorted by the floor (stock denom)
- [ ] Single GPU lease; run dir complete; lease released; GPU idle
- [ ] Report table written for T4-R2 packet citation

## Evidence pointers (Dev)

- Offline scale table:
  `phase6/artifacts/s3r2_dev_evidence/f1_loss_norm_diagnostic.json`
- Patch:
  `patches/art/phase6-s3r2-loss-norm-floor.patch`
- Mirror + tests:
  `phase6/art/loss_norm_floor.py`, `tests/phase6/test_loss_norm_floor.py`

## Explicit non-goals

- No T4-R2 train
- No pool/sampler changes in this unit
- No historical T4-R re-judgment
