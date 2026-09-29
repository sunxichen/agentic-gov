# SR2 Target Capability and Final-Evaluation Contract

## Status: ACCEPTED_WITH_ACTION

Owner approved 2026-07-19; prospective only.
SR3 is authorized only as feasibility/data-generation under this frozen contract; it is not started by this record.

## Approved final power contract

- alpha=0.05, power>=0.8, MDE<=0.015, K=8
- one task per formal family, minimum 808 family-disjoint final tasks
- paired two-arm evaluation volume: 12928 rollouts
- diagnostic current 180-task MDE: 3.1765pp
- limitation: Normal approximation from percentile CI width, not an exact bootstrap SE.
- Approved future capacity contract only; no final tasks are asserted to exist.

## Approved sampling contract

- 12 target cells plus task-type and terminal-action marginal ranges are frozen exactly in JSON.
- Cells require learnable direct-RL or curriculum routing, never easy-task filling.
- source ranges: {"curriculum": [0.05, 0.15], "hard_train_v2": [0.4, 0.6], "historical_t2": [0.2, 0.4], "historical_t7_hard_v1": [0.1, 0.2]}
- One selected mix must sum to 1.0; no silent normalization or core replacement. Curriculum 0.05-0.15 only when claimed, else exactly 0.
- concentration hard gates: {"max_family_repeat_exposure": 3, "max_single_concept_prefix_share": {"denominator": "all_gradient_eligible_noncanary", "max": 0.12}, "max_top7_concept_prefix_share": {"denominator": "all_gradient_eligible_noncanary", "max": 0.4}}
- concentration observational metrics: single_formal_family_share, effective_formal_family_count

## Preconditions retained

- Current hard-val is development-only; no final contents generated.
- SR5C baselines: final_vs_post_booster, final_vs_original_sft, post_booster_vs_original_sft

Reproduce: `python -m phase6.s4r2_final_eval_contract --write-evidence phase6/artifacts/s4r1_dev_evidence`.
