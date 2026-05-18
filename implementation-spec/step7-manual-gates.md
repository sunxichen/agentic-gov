# Step 7 Manual Gates (M-DR-1..3)

These gates cannot be expressed as pytest assertions — per §6 of the
Step 7 / U16 + U17 implementation brief they live as a manual checklist
and **must not** be faked with `pytest.mark.skip`. CI does not run these.

## M-DR-1 — 100-task synthesis dry-run review (Reviewer signoff)
- Trigger: after the Coding Agent finishes Step 7 implementation and
  produces `phase2_data/<dry-run-version>/_meta/release_report.{yaml,jsonl}`.
- Reviewer checks:
  - L6 audit pass rate ≥ 95% on the dry-run sample.
  - Stream① four files mutually exclusive (visual + diff against
    `release_report.yaml`).
  - Stream⑤ family-level split holds (`validate_agent_fixed_eval_split`
    return is `pass`).
  - `version.yaml` contains every required component, all teacher_*
    nested fields non-empty, `nli_stage == "frozen"` if data_version
    targeted v1.0.
- Contract: HC-39 / HC-40 / HC-42.

## M-DR-2 — Pre-release rerun before 5520 v1.0 publish (Step 8 QA agent)
- Trigger: before bumping `data_version` to v1.0 on the full 5520-task
  corpus.
- Actions:
  - Re-execute U10 frozen NLI rescan; re-validate `audit_report.yaml`
    schema (HC-56).
  - Re-run U17 release gate on the full corpus.
  - Confirm subgroup drop-rate max/min ≤ 2× and bootstrap→frozen flip
    rate ≤ 30%.
- Owner: Step 8 / Preflight Agent (not Step 7 DoD).
- Contract: HC-8 / HC-42.

## M-DR-3 — L6 reviewer human writeback
- Trigger: after L6 sampling frame is published.
- Actions:
  - Reviewer fills `metadata.l6_audit = {reviewer_id, score, note,
    passed}` for every sampled task.
  - Each writeback row carries the immutable `sample_manifest_hash`
    bound by `build_l6_sampling_frame`.
  - No bulk script auto-fills `passed=True`.
- Contract: HC-41 / HC-58.
