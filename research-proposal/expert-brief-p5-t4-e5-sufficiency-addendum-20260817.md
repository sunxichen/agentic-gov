# Addendum — P5-T4: will E5 be enough, or is E6 likely?

This is a **follow-up to your own already-written consult**. You are still the only expert. Do not coordinate. Do not change your E5 yes/no unless this question forces a revision — if it does, say so.

**Not authorized:** CUDA, E5/E6 launch, 401+, T5/holdout, commit, push, writing `r3_r4_jra_clean=true`, changing frozen thresholds.

## What to write

**Sol:** append a new section `## Addendum Q6 — P(E5 suffices; no E6)` to  
`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-sol-20260817.md`

**Flash:** append the same section title to  
`research-proposal/expert-consult-p5-t4-e4-look400-e5-gate-flash-20260817.md`

Do not rewrite the earlier consult. Finish the file; then stop.

## Owner's question (verbatim intent)

E5 is the **last wave in the original packet ladder** (401–500, 6400 episodes). Owner wants to know: **how likely is it that E5 will meet the need so we do not have to run E6 (501+)?**

## How to interpret “需求 / 不用再 E6”

Separate these; do not collapse them into one fake number:

1. **Training-stop sufficiency:** after 500, is another 100-step train wave (E6) scientifically *needed*, vs optional?
2. **T5-readiness:** will some checkpoint in {0300, 0400, 0500} become a *plausible T5 nominee* without more GRPO? (Remember: HV `PROMOTION_INELIGIBLE` and `r3_r4_jra_clean=false` still block the frozen selector even if 0500 looks great on 96.)
3. **Real goal:** well-rounded / non-collapsed / OOD agentic RL, with **formal verdict only at T5/T6 holdout**. Dev looks are steering.

Give **calibrated probability ranges** (e.g. 15–35%), not 73%. State the event you are scoring. If the honest answer is “too unidentified to put a tight number,” give a wide range and say why.

## Evidence you already have (do not invent new measurements)

- E1→E3 full-300 Δ: +17.8 → +24.2 → +27.9pp (gains shrinking).
- 96-series Δ: +18.8 → +25.8 → +28.0 → +26.6pp (E4 plateau).
- 0400 vs 0300 on same 96 tasks: candidate absolute **+1.3pp**; baseline **+2.7pp**; Δ **−1.4pp**; your own intervals already said this is unresolved.
- FWR still dominates; Escalates stays weak.
- HV still ineligible at 0400 (rate 6.25%, L99 just over 1%).
- R3/R4@200 and @400 both PASS; contract has **no** R3/R4@500.
- Packet ladder ends at E5; steps are authorization anchors, not a science ceiling (`AUTHORIZATION_CONTRACT`).
- 96 cannot reliably detect ≤3pp change.

## Answer these

**Q6.1** P(after E5 + 500 96-look, owner can reasonably **stop training** and not authorize E6), given current plateau. Give a range and the main reasons it would still fail (HV not improving, Escalates/Finish flattening, collapse on unseen cells, judge-gaming rebound, etc.).

**Q6.2** P(some ckpt ≤500 becomes **selector-eligible** without E6). This is *stricter* than 6.1 because of HV + JRA + (today) no full-300 look after 300.

**Q6.3** If E5 is a plateau or a small drop on 96, does that **increase** the case for E6, or does diminishing-return + underpowered 96 argue for **stop-and-confirm** (full-300 on the best of 0300/0400/0500) instead of more steps?

**Q6.4** One sentence the owner can act on: “I would budget E5 as the last train wave with probability ~X–Y; the residual risk of wanting E6 is mostly ___.”

Do not launch anything. Do not write `r3_r4_jra_clean=true`.
