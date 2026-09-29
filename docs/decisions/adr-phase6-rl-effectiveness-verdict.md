# Phase 6 P3 closure: FWR supply not proven, GRPO not evaluated

**Status:** accepted for Stage P3 closure; Stage P4 remains the only active Phase 6 board.

Stage P3 closes as `PHASE6_EXIT_NOT_PROVEN`. This means the exact 144-row FWR SFT patch did not meet the preregistered capability and safety gate needed to admit Bridge-32: under matched conditions C15 scored 14/192 strict FWR episodes with 3 in-band tasks, while C15-FWRP scored 26/192 with 7 in-band tasks; the mechanical T9 verdict was `PATCH_GATE_FAIL_PHASE6_NOT_PROVEN` (`b9ec413e56080dc9f13c10239cac39cca8a2af574fce2664d1472591cfc390e4`). P3 did not execute Bridge-32, GRPO, C20, or C25, so this closure is not evidence that GRPO failed. The independent post-T9 review recorded in `phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md` (section “Post-T9 independent review and recommended path”, 2026-08-02) confirms the patch effect was real, attributes the held-out Escalate regression to an Escalate→FWR terminal-prior shift, and identifies the baseline-attainability and probe-power defects that P4-T1 must address.

The episode accounting is T8 = 3520 episodes and T8R = 256 matched-condition probe episodes, for 3776 cumulative episodes. The S1 held-out Escalate result remains positive and immutable: SFT 0.6974 to C15 0.7895, delta +9.21pp, family-clustered bootstrap 95% CI [+3.29pp, +15.13pp]. The same S1 report (`916c0917...`) gives descriptive aggregate hard violations of 3/1408 (0.2131%) for SFT and 7/1408 (0.4972%) for C15, an increase of 4/1408 or +0.2841pp; therefore S1 does not establish the Phase 6 requirement that hard violations did not rise.

P4 is the only authorized continuation path and must end in exactly `PHASE6_EXIT_PASS` or `PHASE6_EXIT_NOT_PROVEN_FINAL`. This decision authorizes no provider generation, CUDA, model load, K8, eval execution, Bridge-32, GRPO, S7, Phase 7 work, commit, or push.

## Addendum 2026-08-04 — P4-T4 measurement and owner amendment v1

The completed dual-GPU T4 evaluation remains valid: 2144 episodes per arm, 4288 total, C15 control versus C15-FWRP2 treatment, exact frozen schedules, and task-clustered paired bootstrap with 10,000 resamples. It found powered promotion failures on hard-val HV (+1.704545pp, CI [+0.639205, +2.911932]) and format compliance (−1.5625pp, CI [−2.769886, −0.426136]). C15-FWRP2 is therefore **not promotable**.

An uncommitted worker draft mechanically applied `C2_DIRECT_FINAL_STOP` before any P4 GRPO and emitted `PHASE6_EXIT_NOT_PROVEN_FINAL`. That draft was never committed, pushed, independently accepted, or owner-approved. Owner approval **“批准文档更新 + T5 CPU（推荐）”** supersedes it. Its exact bytes remain listed in `phase6/artifacts/plan030_p4_t9_closure_evidence/supersession_record.json` as `UNCOMMITTED_UNACCEPTED_DRAFT_SUPERSEDED_BY_OWNER_AMENDMENT`; they are not the accepted Phase 6 terminal.

The active pre-GRPO decision is now:

- **Training admission:** C15-FWRP2 may conditionally seed a bounded repair canary only after T5 proves gradient-eligible group supply and passes review.
- **Checkpoint promotion:** blocked until a GRPO checkpoint clears both the causal comparison against C15-FWRP2 and the safety re-anchor against C15.
- **Deployment:** not authorized.
- **Accepted terminal:** none at T4.

The additive machine amendment is `phase6/plan030_p4_owner_amendment_v1.py`, with evidence under `phase6/artifacts/plan030_p4_owner_amendment_v1_evidence/`; the dedicated decision record is `docs/decisions/adr-phase6-p4-owner-amendment-v1-20260804.md`. It pins but does not mutate the original `gate_contract.json` or `cycle2_branches.json`, changes no frozen scientific bytes, rewrites no committed P1/P2/P3 history, and silently changes no threshold.

The repair protocol is capped at 15 outer steps / 960 rollouts and staged 5+5+5: C20 after the first 5 steps is mandatory and receives the first formal comparison; C25 is a train-safe intermediate diagnostic; C30 is the hard maximum and receives a second formal comparison only if the extension conditions are met. A full PASS at C20 stops training early. Binding stop conditions use the baseline supplied by the future owner-admitted C15-FWRP2 Bridge-L1 diagnostic K8: the baseline is a one-sided exact-binomial 95% Clopper-Pearson UCB, the canary uses a one-sided exact-binomial LCB, predeclared cumulative looks occur after steps 2..15 with per-look alpha=0.01/14, stopping occurs only if `LCB_canary > min(1, 2 * UCB_baseline)`, and no numerical threshold is frozen before the diagnostic artifact is owner-admitted and hash-bound; the independent hard-stop list also covers a burst of true format-ok sandbox violations, reward collapse, required-group variance collapse/all-zero advantages, and runtime/identity/budget failure.

T5 CPU audit status is `T5_BRIDGE32_NOT_YET_FREEZABLE_C15_FWRP2_DIAGNOSTIC_K8_REQUIRED`. The eight T4 FWR in-band probe tasks are eval-only and may not enter gradient. Existing Bridge-L1 K8 evidence is C15-bound and proved zero strict 2–6/8 supply under C15, so it cannot prove supply under C15-FWRP2. T5 has frozen—but not executed—a paired diagnostic request over the exact existing 24 Bridge-L1 tasks/seeds, re-bound to C15-FWRP2. Bridge-32 remains unfrozen. A future owner-approved diagnostic must prove at least eight FWR candidates and four new Escalate candidates with actual frozen-reward variance; fewer than eight strict-in-band FWR tasks requires a separate owner decision even if reward variance exists.

This amendment authorizes no CUDA, model load, diagnostic K8 execution, GRPO, SFT, merge, formal eval, provider call, commit, or push. Before any CUDA start, owner approval remains mandatory. The S1 held-out Escalate result (+9.21pp, CI [+3.29, +15.13]) remains positive and immutable; P4 still has no GRPO result, positive or negative. `independent_acceptance_claimed=false`; independent amendment/T5 review, broader tests, and the owner commit gate remain pending.
