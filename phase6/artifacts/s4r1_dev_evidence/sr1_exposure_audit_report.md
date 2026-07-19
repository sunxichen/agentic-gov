# SR1 Exposure and Concentration Audit

## Status: ACCEPT_WITH_ACTION

All frozen count checks pass. SR3 is authorized only as future S4-R2 feasibility/data generation.

## Exact reproduction

- selected=400; gradient-eligible non-canary=349
- loan=294/349; T7 hard=60/349; Finish/Escalate/FWR=322/20/7
- seven prefixes=206/349; route core=858; seven-prefix core=437/858; hard_v1 core=207/858

## Prefix denominators

- top-prefix share among all 349 gradient groups: 0.1347
- top-prefix share conditional on 212 prefix-bearing groups: 0.2217
- Both reported; SR2 freezes the all-gradient denominator for prospective hard prefix gates.

## R3 effective probe assertion

- For r3-overlay tasks, effective probe uses r3 K=16 outcome, not original K=8 evidence. pass=True

## Interpretation

- verified: S4 exposure is 294/349 loan and 322/349 Finish.
- verified: Seven concept/template prefixes contribute 206/349 gradient groups; formal family ids remain manifest-derived.
- plausible: Pool composition plus non-target-stratified learnability sampling plausibly drove loan/Finish dominance.
- unresolved: The audit cannot separate pool composition from sampler-weight effects without a counterfactual replay.

Reproduce: `python -m phase6.s4r1_exposure_audit --write-evidence phase6/artifacts/s4r1_dev_evidence`.
