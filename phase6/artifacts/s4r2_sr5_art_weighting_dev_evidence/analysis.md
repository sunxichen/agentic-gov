# SR5 ART heterogeneous-K weighting — Dev reference analysis

**Status:** `PROPOSED_PENDING_OWNER_ACCEPTANCE`

**Owner decision:** `OWNER_DECISION_REQUIRED`

**Runtime:** `BLOCKED_PENDING_ACCEPTED_ART_GROUP_LOSS_WEIGHTING_CONTRACT`

This is a reference prototype, not trainer code. It is not imported by
`phase6/art/train_grpo.py`, does not modify ART, and does not authorize SR5 K=16.
No owner-choice semantic below is accepted or recommended.

## Source-derived whole-packed condition

ART tokenization assigns raw `1/(T_total_i + 1e-6)`, where `T_total_i` includes
pre-filter primary **and all additional-history** assistant tokens. The policy
loss uses only post-filter retained aligned masks `M_retained_i`. Therefore a
whole `PackedTensors` trajectory mass is proportional to the exact source
coefficient `M_retained_i/(T_total_i+1e-6)`, not `M_i/T_i`.

For actual retained K16/K8 groups, exact K16/K8=2 requires actual retained
counts 16/8 **and** `sum(c_k16)=2*sum(c_k8)`, equivalently equal mean `c`.
If group means are equal but retained counts are 14/8, exact source mass is
14/8=1.75: 2x is inapplicable and must not be inferred from requested K.
Uniform retained per-trajectory `c_i` is a convenient **sufficient
simplification**, not a necessary condition. Equal `M/T` is also not enough
when T differs: `(T,M)=(10000,5000)` and `(10,5)` have equal 0.5 ratios but
unequal exact source coefficients because of `+1e-6`; their 2x result is
**approximate**. An accepted implementation must measure actual group source
sums/means and assert the relevant source-sum relation before an exact 2x claim.

| Whole-packed synthetic case | Actual group source-sum condition | Actual unrounded K16 / K8 mass |
|---|---|---:|
| Equal lengths, `M=T` | equal group means; uniform c is sufficient | 2.0 |
| Unequal lengths (K8=10000, K16=10), `M=T` | not satisfied; **approximate** 2x | 1.9999998002000203 |
| Unequal lengths, both `M/T=0.5` | not satisfied; **approximate** 2x | 1.9999998002000203 |
| Equal lengths, K8 `M/T=0.5`, K16 `M/T=1` | not satisfied | 4.0 |
| Heterogeneous c within each group, equal means | retained counts 16/8 satisfied; uniform c is false | 2.0 |
| Partial K16: retained counts 14/8, equal means | 2x inapplicable; exact ratio is 14/8 | 1.75 |

The heterogeneous case intentionally uses two different c values per group but
repeats their composition at K8 and K16. Its JSON records the source sums and
means used by the actual-group guard; it demonstrates that uniform c is not a
necessary condition for exact 2x. The 14/8 case separately proves that equal
means alone do not authorize a 2x statement without the actual retained 16/8 counts.

The inspected LocalBackend disables result packing and current Unsloth sends
singletons. Its stock coefficient is proportional to `w'_i * M_i/D_i`; the
optional F1 floor changes `D_i`. Thus current execution does not itself provide
any of the owner-choice objectives below.

## Owner decision required: three unaccepted semantics

The partial-retention synthetic case records K8=8/8 retained trajectories and
K16=14/16 retained trajectories. Two K16 trajectories are wholly removed for
`zero_advantage_removed` and `long_result_tokenization_removed`. A third K16
trajectory remains eligible: its primary result is retained while one long
additional-history result is dropped. It records
`additional_history_partial_retention`, total/retained result counts 2/1,
`T_total=9100`, and `M_retained=100`; it is **not** modeled as a removed
trajectory.

That retained mixed trajectory's exact source coefficient is
`0.010989010987803405`, versus the
complete one-result coefficient
`0.9999999900000002`. Its source
mass is `0.010989011097693515` of
that complete trajectory's mass. This is the recorded quality/mass effect of
retaining a primary result while a long additional history is filtered.

| Unaccepted semantic | Estimator meaning | Selection / retention bias | Cost | Group mass | Homogeneous-K8 compatibility |
|---|---|---|---|---|---|
| A retained-K equal-survivor-group | Equal mean over groups with survivors | Renormalizes survivors; conditional on retention | Lowest discard; audit survivors | Every survivor group `1/G_survivor` | Only when complete, or owner accepts conditioning |
| B requested-K partial-mass | Requested-group mean; missing paths carry no mass | No survivor renormalization, but missingness changes estimand | Keeps partial data; audit requested K/reasons | `retained_k/requested_k` of complete mass | Complete K8 yes; partial K8 changes mass |
| C requested-K strict-complete/fail-closed | Equal mean over complete requested groups | Complete-group exclusion selects data | Highest discard/retry burden | Complete groups `1/G_complete`; partial=0 | Complete K8 yes; incomplete K8 rejected |

Synthetic partial-case owner-choice K16/K8 mass ratios are A=
0.9999999999999997,
B=0.875,
and C=0.0
(the C result records K16 as `partial_retention_rejected_fail_closed`). Current
whole-packed ART source mass for this same mixed-history case is
`1.6263736263872117`, which
shows the source-coefficient quality effect is distinct from each owner-choice
estimator. These are comparisons for owner review, not an accepted objective.

## Boundaries preserved

- Runtime remains `BLOCKED_PENDING_ACCEPTED_ART_GROUP_LOSS_WEIGHTING_CONTRACT`.
- No ART patch, `train_grpo` integration, provider/CUDA/probe/training/SFT, or
  final-holdout action occurred.
- An accepted implementation would still need an atomic reduction scope; extra
  sequential optimizer updates are not equivalent to a batch objective.
- Synthetic history means are M-weighted over retained results. Actual ART per-history loss aggregation and optimizer reduction remain explicit owner-acceptance items; this prototype does not claim they are runtime-quantified.

## Provenance and limitation

Local reference: `ART` at
`e363d4322e808914bec93eef5045fb7fbb53965b`, clean=True.
Its relevant base files are identical to historical CUDA base
`e7606bf92e109981d9793c6e592d2c261253f11e`. Historical CUDA evidence records openpipe-art
0.5.18, F1 enabled at N=2560, and final loss blob
`935b2787be23af6e213a459b3ae509a0157bf9ca`.

**Limitation:** The agentic-gov development venv has no importable art package and the CUDA checkout is not mounted here. Historical CUDA records, not this host, establish the executed patched checkout. No CUDA checkout/import was executed here.
