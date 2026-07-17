# Phase 6 S3-R2 T4-R2 CUDA Task Packet

## Scope

Execute only `T4-R2` (`cuda-t4r2-b1r2`): frozen 15-step B1-R2 GRPO run with
**(a)** F1 policy-only loss-norm floor enabled and **(b)** F2 gradient
sampling surface + **Amendment A3** canary semantics.

Do not start T8/S4. Do not modify historical T4-R evidence. Do not commit
from the CUDA agent unless owner packet says otherwise.

Agent contract:

- Agent name: `cuda-t4r2-b1r2`
- Brand-new interactive Grok session
- Model: `grok-4.5`
- Reasoning effort: `high`
- Subagents: disabled
- One Phase 6 lease covering GPUs `[0, 1]`

## Blocked by

- F1-V accepted (`cuda-f1v-gradnorm-ab` report)
- F2 Dev accepted under A3 (offline replay)
- F3 A2 + A3 in spec
- This packet frozen with explicit A3 declaration below

## Dev lineage (fill at packet freeze)

- Branch: `sunxichen/phase6-rl-exp`
- Dev HEAD: _(fill before CUDA launch)_
- CUDA checkout: `/root/agentic-gov`
- ART: apply `patches/art/phase6-s3r2-loss-norm-floor.patch`

## Frozen ART baseline and patch stack

- Exact CUDA ART commit:
  `e7606bf92e109981d9793c6e592d2c261253f11e`
- Package version: `openpipe-art==0.5.18`
- Base `src/art/loss.py` blob:
  `99719be19909ec49f6d8f916e68f24443fa15bd8`
- Source of truth:
  `docs/server-requirements-pin-20260622.md`
- Required stack order:
  `phase6-cispo-drift-telemetry.patch` →
  `phase6-tier0-grad-guard.patch` →
  `phase6-s3r2-loss-norm-floor.patch`
- Expected fully patched blobs:
  - `src/art/loss.py`:
    `935b2787be23af6e213a459b3ae509a0157bf9ca`
  - `src/art/unsloth/train.py`:
    `6b06d93ee340c2bd29fd89928f06ea4997ff3cf5`

Before T4-R2, record and enforce:

```bash
cd /root/autodl-tmp/src/OpenPipe-ART-main
test "$(git rev-parse HEAD)" = \
  e7606bf92e109981d9793c6e592d2c261253f11e
test "$(git rev-parse HEAD:src/art/loss.py)" = \
  99719be19909ec49f6d8f916e68f24443fa15bd8
.venv/bin/python -c \
  'from importlib.metadata import version; assert version("openpipe-art") == "0.5.18"'
test "$(git hash-object src/art/loss.py)" = \
  935b2787be23af6e213a459b3ae509a0157bf9ca
test "$(git hash-object src/art/unsloth/train.py)" = \
  6b06d93ee340c2bd29fd89928f06ea4997ff3cf5
git status --short
```

Abort T4-R2 on any mismatch. Do not regenerate or fuzz-apply the patch against
another ART revision.

## Frozen post-R3 pool (immutable)

Artifact root: `/root/agentic-gov/phase6/artifacts/learnability_v2`

| Artifact | SHA256 |
|---|---|
| `learnability_v2_route.jsonl` | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` |
| `r3_overlay_sidecar.jsonl` | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` |

- Pool version: `learnability-v2-6dcd1ed7-r3-2af03118`
- Runtime core/easy/curriculum/diagnostic = `858/1915/0/19`
- Checkpoint: `merged_4b_ckpt720`
- K=8, groups_per_step=8, train_steps=15, seed=20260609
- Fractions 0.8/0.1/0.1 (curriculum underflow uses existing fill)

### D6 erratum (descriptive, not a pool rewrite)

- D6-promoted **total** = **26** (`v2_bucket=core` ∧ `individual≠core`)
- Rule-hit p≥7/8 **excluded** = **25**
- Sole exception (promoted but still gradient-eligible):
  **`BD-N2-007_A`** — `individual_bucket=diagnostic_queue`, effective
  `k=8 s=0 p=0.0`, pair `pair_BD-N2-007`

Dev lock file:
`phase6/artifacts/s3r2_dev_evidence/a3_d6_verification_lock.json`

## Explicit Amendment A3 declaration (required)

This packet **explicitly** declares:

1. **F2 offline gates** (already satisfied on Dev): expected all-pass < 8%
   and all-fail < 2% are over **gradient-eligible non-canary** selections.
   Overall AP/AF are observational only.
2. **Runtime canary**: easy canary is selected every step and audited with
   `canary=true`, **does not enter gradient**, and is **excluded from
   drop-gate numerator and denominator**. Canary pass/drop polarity is
   reported separately (`dynamic_filter/canary_*`).
3. **T4-R2 drop acceptance** uses **non-canary** submitted groups as the
   A2 denominators for all-fail hard / all-pass soft gates. Overall
   (including canary) is still logged for observation.

Env (process must export; do not rely on tee-only dumps):

```bash
export PHASE6_LOSS_NORM_FLOOR=1
export PHASE6_LOSS_NORM_N=512          # F1-V accepted value, or retuned value from F1-V report
export PHASE6_F2_DESAT_SURFACE=1
export LEARNABILITY_POOL_ENABLED=1
export LEARNABILITY_V2_ROUTE_PATH=/root/agentic-gov/phase6/artifacts/learnability_v2/learnability_v2_route.jsonl
export LEARNABILITY_SELECTION_AUDIT_PATH=$RUN_DIR/selection_audit.jsonl
# … Tier 0 fuse/grad-guard same as T4-R …
```

## Dev offline reference (must match composition)

From frozen replay seed 20260609 (A3):

| Metric | Value |
|---|---|
| gradient expected all-pass | 5.730% |
| gradient expected all-fail | 1.504% |
| overall expected all-pass (obs.) | 15.873% |
| overall expected all-fail (obs.) | 1.316% |
| selection 15×8 | core 105 + easy_canary 15 |

Artifact: `phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json`

## Frozen acceptance (A2 + A3)

- [ ] 15/15 outer steps; no OOM / fatal hang
- [ ] **all-fail drop < 5%** on **non-canary** submitted groups
- [ ] **all-pass drop < 15% soft** on **non-canary** (over → accepted-with-action + D8)
- [ ] overall (incl. canary) reported, not a hard gate
- [ ] residual trend gates unchanged (A1-4 / T4-R2 ticket)
- [ ] reward / format / hard quality gates unchanged
- [ ] grad-guard A2-2 (distinct groups ≤1 per step, etc.)
- [ ] F1: no batch `grad_norm > 10` without dedicated attribution section
- [ ] selection_audit exactly 120 rows with `gradient_eligible` / `canary` /
      `sampling_weight`; composition matches F2 offline replay lineage
- [ ] run dir complete; lease released; GPU idle

## CUDA environment

Same split env as T4-R (train `.venv` + vLLM runtime on PATH). See
`phase6/tickets/cuda-server-environment-phase6-tier1-tier2-20260713.md`.

## Explicit non-goals

- No pool row edits / bucket rewrites
- No silent reintroduction of canary into drop gates
- No T4-R re-judgment
- F5 DAPO-lite only if post-run gate triggers
