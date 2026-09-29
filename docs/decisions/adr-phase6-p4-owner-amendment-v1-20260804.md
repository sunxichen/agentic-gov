# ADR: Phase 6 P4 owner amendment v1 — admit a bounded repair canary without promoting the SFT seed

- **Date:** 2026-08-04
- **Status:** owner-approved for documentation amendment and CPU-only T5 preparation
- **Decision ID:** `plan030_p4_owner_amendment_v1`
- **Owner approval:** `批准文档更新 + T5 CPU（推荐）`
- **Machine record:** `phase6/artifacts/plan030_p4_owner_amendment_v1_evidence/owner_amendment_v1.json`

## Context

P4-T4 completed the exact C15 versus C15-FWRP2 dual-GPU evaluation. The SFT patch produced two powered promotion failures:

- hard-val hard-violation delta: `+1.704545pp`, 95% CI `[+0.639205,+2.911932]`;
- format-compliance delta: `−1.5625pp`, 95% CI `[−2.769886,−0.426136]`.

C15-FWRP2 is therefore not an acceptable promoted checkpoint. However, no P4 GRPO has run. Of the 24 excess hard-violation events, 22 are the same format/action-contract failures counted by the format gate; format-ok hard violations changed from 1 to 3. The frozen reward assigns hard-zero reward to these failures, so a bounded group-comparison experiment has a plausible, but unproven, repair channel.

An uncommitted worker draft applied the frozen cycle-2 direct-stop branch at this pre-GRPO point and emitted `PHASE6_EXIT_NOT_PROVEN_FINAL`. It was never committed, pushed, independently accepted, or owner-approved. Its bytes are retained only through the supersession record; it is not an accepted terminal.

## Decision

### 1. Separate three gates

- **Training admission:** C15-FWRP2 may seed a bounded repair canary only after T5 proves eligible group supply and an independent review returns GO.
- **Checkpoint promotion:** C15-FWRP2 is blocked. A later checkpoint must improve against C15-FWRP2 and repair safety against C15.
- **Deployment:** not authorized.

No accepted Phase 6 terminal is emitted at pre-GRPO T4.

### 2. Preserve the frozen contract and add scoped precedence

The amendment pins, but does not mutate, `phase6/data/plan030_p4_contract_v1/gate_contract.json` and `cycle2_branches.json`. Original Tier-1 thresholds remain unchanged and remain promotion blockers. The amendment applies only to T4→T5/T6 training admission. P5 remains forbidden; held-out/eval rows remain forbidden from gradient.

### 3. Use a staged maximum-15-step repair protocol

| Block | Lineage | Steps | Rollouts | Checkpoint role |
|---|---|---:|---:|---|
| 1 | C15-FWRP2 → C20-FWRP2 | 5 | 320 | Mandatory checkpoint and first formal comparison |
| 2 | C20-FWRP2 → C25-FWRP2 | 5 | 320 | Train-safe intermediate diagnostic only |
| 3 | C25-FWRP2 → C30-FWRP2 | 5 | 320 | Hard maximum; second formal comparison only if extension entered |

The total hard cap is 15 outer steps / 960 rollouts / C30. C35 and blind always-15 training are forbidden. If C20 already passes the causal and C15-reanchored promotion gates, training stops successfully at C20.

Continuation beyond C20 requires all of the following: no safety worsening versus the parent; HV/format movement toward C15; positive but insufficient or narrow FWR effect; intact required-group reward variance; and no stop condition. Every segment ends in an explicit recorded `STOP`/`CONTINUE` gate; `STOP` is the default, a receipt cannot override a machine stop, and C30 is a mandatory stop. The eventual exact owner receipt may cover the staged maximum, but machine stop/continuation rules remain binding.

### 4. Bind stop and promotion conditions

Stop and publish no promoted checkpoint if any of these occurs:

1. For the cumulative canary format/HV stop boundary, the future owner-admitted C15-FWRP2 Bridge-L1 diagnostic K8 supplies the baseline: use a one-sided exact-binomial 95% Clopper–Pearson UCB for the baseline and a one-sided exact-binomial LCB for the canary, at predeclared cumulative looks after outer steps 2..15 with per-look α = 0.01/14; stop only when `LCB_canary > min(1, 2 * UCB_baseline)`. No numeric threshold is frozen before the diagnostic artifact is owner-admitted and hash-bound;
2. one outer step contains at least three format-ok sandbox hard violations;
3. mean group reward declines monotonically for three consecutive steps or otherwise collapses;
4. required FWR groups lose reward variance or produce all-zero advantages;
5. runtime, identity, or budget validation fails.

Final interpretation requires:

- **primary causal comparison:** C20/C30 versus C15-FWRP2;
- **safety re-anchor:** C20/C30 versus C15.

PASS cannot be obtained by merely improving relative to the regressed parent. It retains the original capability requirements and additionally requires C15-reanchored HV delta ≤0.5pp and no format decline.

## T5 disposition

T5 CPU audit found that all T4 probe rows are eval-only. The eight C15-FWRP2 strict-in-band probe tasks therefore cannot be used for training. Existing Bridge-L1 K8 evidence covers the exact 24 gradient candidates only under C15 and found zero strict 2–6/8 candidates; it does not establish C15-FWRP2 supply.

T5 status is:

`T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`

The existing 24 Bridge-L1 task definitions are the gradient-authorized candidate class; that authorization does not fabricate current C15-FWRP2 group supply or admission. Historical exact K8 evidence is C15-only and has zero strict 2–6/8 supply, so it cannot prove C15-FWRP2 supply. A separate deterministic CPU-only diagnostic request is frozen over the exact 24 task IDs, construction seeds, and schedule hash, re-bound to merged C15-FWRP2 tree `a3079a2100…`; it also pins the frozen simulator, reward-v3 implementation, and evaluator identities. It has not been executed. Bridge-32 remains unfrozen. Selection after a future diagnostic requires at least eight FWR candidates and four new Escalate candidates with actual frozen-reward variance. The strict FWR target remains 2–6/8; if fewer than eight tasks meet it but at least eight have reward variance, owner decision is required rather than automatic admission.

## Consequences

- T4 measurements remain valid and visible.
- C15-FWRP2 remains non-promotable.
- The provisional direct-final draft is superseded, not accepted.
- T5 can prepare evidence and a diagnostic packet, but cannot run K8 or freeze Bridge-32 from current evidence.
- No CUDA, model load, K8 execution, GRPO, SFT, merge, formal eval, provider call, commit, or push is authorized by this decision.
- Before any CUDA start, the owner must approve the exact receipt and scope.
- Future workers use `company/glm-5.2`.

## Independent review remediation record — CPU-only

The Luna xhigh remediation worker mechanically closed the eight independent-review findings without changing frozen scientific inputs or live evidence. T4 now pins the exact local ledger digest, complete admitted file/digest set, symlink-free scope, formal-transfer tar SHA, strict row identities, and exact formal-subset row equality. The amendment consumes the exact self-hashed T4 report and branch bytes; raw facts are derived from that report rather than hardcoded. T5 pins exact Bridge candidate/K8/classification input digests and constructs the unsigned diagnostic receipt only after hashing the diagnostic packet, binding both hashes and all task/seed/schedule/runtime/authorization fields.

The active machine disposition remains `PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION` plus `OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA`, with `accepted_terminal=null`, Bridge-32 unfrozen, and all compute/provider/training/formal-eval/promotion/commit/push authorizations false. The train-side stop boundary is now explicitly owner-admitted C15-FWRP2 Bridge-L1 diagnostic K8 over 24×8=192 train-safe rollouts, using exact Clopper–Pearson bounds and 14 predeclared looks at outer steps 2..15; the formal 38/1408 baseline and raw 2× point estimate are forbidden. This is a family-wise sequential boundary for those 14 looks, not an unrestricted optional-stopping claim.
