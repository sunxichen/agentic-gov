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
- Dev implementation HEAD: `9496f7f7f62fc69c3e9ebc69596a43037177f2f9`
- CUDA checkout: `/root/agentic-gov`
- ART checkout: `/root/autodl-tmp/src/OpenPipe-ART-main`

## Frozen ART baseline

- Upstream repo: `https://github.com/OpenPipe/ART.git`
- Exact CUDA ART commit:
  `e7606bf92e109981d9793c6e592d2c261253f11e`
- Package version: `openpipe-art==0.5.18`
- Base `src/art/loss.py` blob:
  `99719be19909ec49f6d8f916e68f24443fa15bd8`
- Source of truth:
  `docs/server-requirements-pin-20260622.md`

The S3-R2 patch was validated from an export of this exact commit, including
the CUDA stack order `phase6-cispo-drift-telemetry.patch` →
`phase6-tier0-grad-guard.patch` → `phase6-s3r2-loss-norm-floor.patch`.
The Dev reference checkout is at `e363d432...`, but its `loss.py` blob is
identical to the pinned CUDA base. Do not substitute Dev HEAD for the CUDA pin.

Before applying F1, record and enforce:

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
test "$(git rev-parse HEAD)" = \
  e7606bf92e109981d9793c6e592d2c261253f11e
test "$(git rev-parse HEAD:src/art/loss.py)" = \
  99719be19909ec49f6d8f916e68f24443fa15bd8
.venv/bin/python -c \
  'from importlib.metadata import version; assert version("openpipe-art") == "0.5.18"'
git status --short
git apply --reverse --check \
  /root/agentic-gov/patches/art/phase6-cispo-drift-telemetry.patch
git apply --reverse --check \
  /root/agentic-gov/patches/art/phase6-tier0-grad-guard.patch
test "$(git hash-object src/art/loss.py)" = \
  7096a656f19f4cfd934af98d4b4df05f8be0476b
test "$(git hash-object src/art/unsloth/train.py)" = \
  6b06d93ee340c2bd29fd89928f06ea4997ff3cf5
```

Abort F1-V if the commit, base blob, package version, or prerequisite patch
state differs. A dirty ART tree is expected only from the two prerequisite
Phase 6 patches.

## Patch (F1)

1. Apply **only**:
   `/root/agentic-gov/patches/art/phase6-s3r2-loss-norm-floor.patch`
2. `git apply --check` then `git apply` on the ART checkout.
3. Confirm the patch floors **policy loss only** (`_phase6_policy_denominator`);
   entropy still divides by stock `denominator`; KL/`masked_mean` and
   grad-guard are unchanged.
4. Confirm patched `src/art/loss.py` hashes to
   `935b2787be23af6e213a459b3ae509a0157bf9ca`.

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
