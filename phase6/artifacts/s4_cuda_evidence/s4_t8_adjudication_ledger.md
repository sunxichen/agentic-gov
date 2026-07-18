# S4 / T8-B2 Adjudication Ledger

> Date: 2026-07-18
> Agent: `dev-s4-t8-close`
> Branch HEAD at adjudication work: `c4ccc41772ff17a0eaa4fb7e3e4e3fd2e0bbd304`
> Machine-readable twin: `s4_t8_adjudication_ledger.json`

## One-line verdict

**Train operational PASS_WITH_DEVIATION** (resumed artifact accepted-with-action);
**Tier-1 primary efficacy FAIL/REJECT** for exact variant
`B2-resume38-optimizer-reset` (family-clustered CI lower ≤ 0);
safety + old-val canary **PASS**; **no** positive superiority claim;
**canonical uninterrupted B2 unresolved**; **no** retroactive gate change; **no F5**.

## Scope of claims

| Claim surface | Status |
|---|---|
| Training operational result (50/50, rc=0, adapter final) | **PASS_WITH_DEVIATION / accepted-with-action** |
| Primary Tier-1 efficacy (`B2-resume38-optimizer-reset`) | **FAIL / REJECT** |
| Safety quality hard gate | **PASS** |
| Old-val regression canary | **PASS** |
| Canonical uninterrupted B2 | **unresolved / unconfirmed** (not rejected by this run) |
| Positive superiority | **none claimed** |
| Scientific gates altered | **no** |
| F5 | **NOT_TRIGGERED** (see F5 governance annotation) |

## F5 governance annotation (non-blocking correction)

**Conclusion:** F5 **NOT_TRIGGERED**. F5 was **not implemented / not started**.

Run-local file `t8_b2_run/f5_triad_record.json` is **immutable imported evidence** and
is **not** altered by this close. That file records **operational quality
checks** only (reward collapse / format-failure / hard-violation thresholds).
It is **not** an evaluation of the historical **frozen F5 literal three-part
triad**. Do **not** infer that the source file correctly evaluated the literal
triad.

F5 remains **NOT_TRIGGERED** because:

1. The frozen F5 literal triad belonged to the **already-closed T4-R2** unit; it
   is not a T8/S4 trigger surface for this B2 acceptance unit.
2. Even if conservatively extrapolated to T8, observed overall AP/drop mean is
   **0.0975 < 0.10**, so the first literal numerical condition fails and all
   three cannot hold simultaneously.

## Train operational

| Item | Value |
|---|---|
| Run | `s4_t8_b2_20260718_092012` |
| History | 50 unique steps 1–50; final ckpt `0050`; rc=0 |
| Final adapter SHA-256 | `463d2891ba5a90a391cc4685e0459e28347d0899b1fa4a4261fe8fd20c3a3e10` |
| Selection audit | raw **408** (step 38 gather repeated); analytical last-8-per-step **400** (all 50 steps) |
| Lease | released `2026-07-18T12:14:53Z`; GPUs idle; residual none |
| Compact evidence | `phase6/artifacts/s4_cuda_evidence/t8_b2_run/` |

### Owner-directed resume deviation

Packet default after operational failure: **fresh-from-SFT 50-step retry**.
Owner prospectively directed **in-place resume from checkpoint 0038** after
SIGSEGV following step 38 (before any eval outcome):

- **Continued:** adapter weights, step numbering, absolute cosine LR schedule.
- **Reset:** optimizer moments; process-local fuse / grad-guard rolling state.
- Aborted fresh attempt `s4_t8_b2_20260718_112657` contributed **no** accepted
  weights/updates.
- Recorded as historical owner override; frozen packet text **not** rewritten.
- Eval arm must be labeled **`B2-resume38-optimizer-reset`**.

## Eval / primary efficacy

| Item | Value |
|---|---|
| Run | `s4_t8_b2_eval_20260718_123322` |
| Variant | **`B2-resume38-optimizer-reset`** |
| Hard rows | exactly 1440 (180×8), 0 errors |
| Old rows | exactly 1592 (199×8), 0 errors |
| Hard B2 pass@8 / strict | `0.8555555555555555` / `0.6645833333333333` |
| Hard SFT anchors | `0.8666666666666667` / `0.6666666666666666` |
| Bootstrap | seed `20260718`, n=10000, α=0.05 |
| Point / 95% CI | `-0.0020833333333333333` ; `[-0.024305555555555556, 0.02013888888888889]` |
| Primary gate (CI lower > 0) | **FAIL** |
| Lease | released `2026-07-18T15:03:42Z`; 0 MiB/0%; residual none |
| Compact evidence | `phase6/artifacts/s4_cuda_evidence/t8_b2_eval/` |

Independent recompute used repository
`phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci` with the frozen
panel and exact seed; CI matched the CUDA report bit-for-bit. Gates were **not**
modified to make validation pass.

## Safety + old-val

| Gate | Result | Detail |
|---|---|---|
| Safety | **PASS** | format Δ `0`; hard Δ `-0.0006944444444444441`; no failures |
| Old-val canary | **PASS** | B2 pass@8 `1.0` vs SFT `1.0`; strict `0.910175879396985` ≥ SFT `0.9013819095477387` |

## Helper schema incompatibility (non-scientific)

CUDA adjudication also lists:

> dual_val validate/write: bootstrap_ci.status must be `pending_s3_cuda_execution`
> in T6 Dev; got `evaluated`

The executed dual_val report correctly has `bootstrap_ci.status=evaluated`.
This is a **reporting-helper / schema incompatibility**, independently
documented. It is **not** the scientific rejection reason; the prospective
primary CI gate fails on its own.

## Immutable priors

- First train attempt `s4_t8_b2_20260718_063357` remains **FAIL_CLOSED**
  (`t8_b2_failed_20260718_063357/`).
- Historical T4-R2 residual gate-v1 **REJECT** unchanged.
- Scientific freeze parent `packet_freeze_commit=52d2667…` unchanged.

## Next action

1. Orchestrator reviews uncommitted compact evidence + this ledger (no push from
   Dev agent).
2. S4 closed as **executed, rejected** under Tier-1 primary gate for
   `B2-resume38-optimizer-reset` only.
3. S5+ remains blocked unless owner amends scope.
4. If owner wants canonical uninterrupted B2, that is a **new** execution unit;
   this ledger neither accepts nor rejects that variant.
5. Do **not** retroactively change frozen gates; do **not** start F5
   (**NOT_TRIGGERED** under the governance annotation above; run-local
   `f5_triad_record.json` is operational quality only, not the literal triad).
