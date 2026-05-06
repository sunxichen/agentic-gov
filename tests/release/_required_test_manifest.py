"""Frozen Step 7 / U16 + U17 required-test manifest (HC-66).

Single source of truth for the meta-test ``test_canonical_required_test_manifest_contains_every_t_hc_name``.
Each entry maps the contract test ID (T-HC-*) to the canonical pytest
function name from §6 of the implementation brief. Adding/removing
entries must be synchronized with the brief.
"""

from __future__ import annotations

REQUIRED_TESTS: dict[str, str] = {
    # Stream① split & invariants
    "T-HC-1a": "test_stream1_outputs_exactly_four_files",
    "T-HC-1b": "test_stream1_no_overlap_across_files",
    "T-HC-2": "test_main_rejects_pair_or_adversarial",
    "T-HC-3a": "test_contrast_pair_count_and_balance",
    "T-HC-3b": "test_contrast_pair_rejects_naturalized_suffix",
    "T-HC-4a": "test_naturalized_ab_balance_and_back_reference",
    "T-HC-4b": "test_naturalized_orphan_back_reference_raises",
    "T-HC-5a": "test_adversarial_count_150_and_flag_required",
    "T-HC-5b": "test_adversarial_with_pair_id_raises",
    "T-HC-6": "test_assert_stream1_corpus_invariants_called_after_write",
    "T-HC-7": "test_stream1_rejects_bootstrap_stage",
    "T-HC-8": "test_data_version_v1_0_blocked_until_audit_report_present",
    # Stream②
    "T-HC-9": "test_stream2_main_only_consumes_frozen_accepted_trajectories",
    "T-HC-10": "test_stream2_exit_criteria_filtering",
    "T-HC-11a": "test_stream2_supplement_files_split",
    "T-HC-11b": "test_topic_drift_chitchat_routed_to_supplement_d",
    "T-HC-12": "test_stream2_source_back_reference",
    "T-HC-13": "test_stream2_supplement_no_stub_generation",
    # Stream③
    "T-HC-14a": "test_stream3_total_2400_and_no_train_split",
    "T-HC-14b": "test_stream3_blocked_when_nli_stage_not_frozen",
    "T-HC-15": "test_stream3_hypothesis_enum_and_split_balance",
    "T-HC-16": "test_stream3_directory_layout_and_metadata",
    # Stream④ / U16
    "T-HC-17": "test_build_rpcr_eval_task_only_entry",
    "T-HC-18a": "test_override_regenerates_opening",
    "T-HC-18b": "test_override_validation_failure_retries_then_failfast_without_partial_publish",
    "T-HC-19": "test_total_count_formula_derives_from_revealable_paths_and_phase_d_registry",
    "T-HC-20": "test_phase_d_only_runs_for_registered_task_types",
    "T-HC-21": "test_rpcr_eval_metadata_tag_and_no_prompt_override",
    "T-HC-22": "test_rpcr_eval_disjoint_with_streams_1_5",
    "T-HC-23": "test_phase_d_uses_real_fields_not_placeholders",
    "T-HC-24": "test_all_revealable_field_paths_derived_from_revealable_slots_registry",
    # Stream⑤
    "T-HC-25": "test_stream5_size_in_range",
    "T-HC-26": "test_family_id_disjoint_train_eval",
    "T-HC-27": "test_unseen_phrasing_template_hash_not_in_train",
    "T-HC-28": "test_stream5_base_demographic_quotas",
    "T-HC-29a": "test_validate_agent_fixed_eval_split_blocks_overlap",
    "T-HC-29b": "test_validate_agent_fixed_eval_split_blocks_loan_flow_variant_missing",
    "T-HC-29c": "test_validate_agent_fixed_eval_split_blocks_terminal_mismatch",
    "T-HC-30": "test_stream5_frozen_no_inplace_rewrite",
    # Coverage expansion
    "T-HC-31": "test_expansion_runs_only_after_verifier",
    "T-HC-32": "test_expansion_density_uses_concept_primary",
    "T-HC-33": "test_chitchat_vent_not_compressed_in_stream1",
    "T-HC-34a": "test_expansion_uses_real_factory_only",
    "T-HC-34b": "test_expansion_caps_at_two_rounds_and_blocks_remaining_deficit",
    # version.yaml
    "T-HC-35": "test_version_yaml_full_snapshot_required",
    "T-HC-36": "test_reveal_triggers_hash_computed_from_canonical_path",
    "T-HC-37": "test_v1_0_blocked_when_nli_stage_bootstrap",
    "T-HC-38": "test_data_version_bump_blocked_until_release_gate_passes",
    # L6
    "T-HC-39": "test_l6_sampling_frame_covers_required_strata",
    "T-HC-40a": "test_l6_pass_rate_below_95_blocks_release",
    "T-HC-40b": "test_l6_resampling_to_inflate_pass_rate_rejected",
    "T-HC-41": "test_l6_no_self_pass_in_release_path",
    # Release gate
    "T-HC-42": "test_release_gate_blocks_on_each_failure_mode",
    "T-HC-43": "test_release_gate_does_not_warn_pass",
    "T-HC-44": "test_release_report_structured_artifact",
    # Anti-degradation
    "T-HC-45": "test_no_silent_offline_or_stub_in_production_paths",
    "T-HC-46": "test_family_id_and_template_hash_cross_check",
    "T-HC-47": "test_rpcr_eval_taskid_disjoint_with_train_and_fixed_eval",
    "T-HC-48": "test_u17_does_not_mutate_verifier_results",
    "T-HC-49": "test_denominator_explicit_in_reports",
    "T-HC-50": "test_resume_reruns_corpus_invariants",
    # Spec review v2
    "T-HC-51": "test_stream1_rejects_unpassed_verifier_layer",
    "T-HC-52a": "test_contrast_pair_each_pair_id_exactly_two_sides",
    "T-HC-52b": "test_naturalized_nonzero_count_and_exact_two_way_groups",
    "T-HC-52c": "test_stream1_rejects_conflicting_pair_and_adversarial_metadata",
    "T-HC-53a": "test_u16_phase_counts_and_per_field_coverage",
    "T-HC-53b": "test_u16_validation_failures_do_not_publish_undercount",
    "T-HC-54a": "test_stream2_main_vs_supplement_source_manifest_rules",
    "T-HC-54b": "test_stream2_bootstrap_source_always_hard_errors",
    "T-HC-55": "test_release_gate_blocks_remaining_concept_primary_deficit_after_two_expansion_rounds",
    "T-HC-56": "test_audit_report_schema_required_and_physical_recovery_checked",
    "T-HC-57": "test_release_override_cannot_mark_v1_0_passed",
    "T-HC-58": "test_l6_manifest_denominator_count_and_hash_immutable",
    "T-HC-59": "test_stream3_consumes_u10_frozen_artifacts_without_recalibrating",
    "T-HC-60": "test_stream5_eval_bucket_exact_frozen_enum_and_aliases_rejected",
    "T-HC-61": "test_release_gates_survive_python_optimized_mode",
    "T-HC-62": "test_all_revealable_paths_are_two_segment_and_applicable",
    "T-HC-63a": "test_required_tests_are_not_skipped_or_xfailed",
    "T-HC-63b": "test_canonical_required_test_manifest_contains_every_t_hc_name",
    "T-HC-64": "test_stream5_eval_bucket_enum_is_exactly_ten_values",
    "T-HC-65": "test_version_yaml_teacher_components_require_model_and_prompt_template",
    "T-HC-66": "test_u16_scope_formula_does_not_hardcode_phase_d",
}

# Frozen §7A.3 eval_bucket enum (HC-28, HC-60, HC-64) — case-sensitive.
FROZEN_EVAL_BUCKET_ENUM: tuple[str, ...] = (
    "happy",
    "missing-info",
    "ambiguous",
    "API-failure",
    "expected-terminal=Escalate",
    "FinishWithRefusal",
    "boundary",
    "adversarial",
    "unseen-phrasing",
    "vulnerable-persona",
)
