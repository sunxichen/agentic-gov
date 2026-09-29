# Phase 6 S2 Acceptance Ledger

Date: 2026-07-15

Branch: `sunxichen/phase6-rl-exp`

Frozen execution boundary: Wave 2 in `phase6/phase6-tier1-tier2-herdr-agent-orchestration.md`

## Decision

**S2 is accepted.**

- T2 is fully accepted.
- T3, T6, and T7 have completed and passed their S2 Dev deliverables.
- Full ticket acceptance for T3, T6, and T7 remains blocked on the frozen Wave 3 CUDA units:
  - `cuda-t3-smoke`
  - `cuda-t7-hard-probe`
  - `cuda-t6-baseline-eval`
- No Wave 3 unit was started during S2.

The boundary is explicit in the orchestration plan: Wave 2 is T2 plus Dev work for T3/T6/T7, while Wave 3 is T3 smoke, T7 probe, T6 baseline evaluation, then T4 B1.

## T2: Full-pool pass@8 probe and Escalate K=32 triage

Status: **fully accepted, 4/4 ticket checkboxes**

Evidence root: `phase6/runs/t2_full_pool_probe_20260714_195755/`

| Acceptance checkbox | Status | Evidence |
|---|---|---|
| Sidecar covers all target buckets; rent/Finish sampling ratio and seed recorded | Accepted | `source_population_report.json`: 2,585 tasks, 2,133 non-rent/Finish at 100% coverage, 452/1,508 rent/Finish sampled with seed `20260714` and ratio `0.2997347480`. `learnability_sidecar_merged.jsonl` has exactly 2,585 rows. |
| Pre-filter pass@8 distribution by task type and expected action | Accepted | `pass8_distribution.json`: 20,680 detail rows, exact rollout indices 0–7 for every task, bucket totals easy 1,757, learnable 813, too-hard 15, plus task-type/action breakdown. |
| Every Escalate bucket has an explicit three-way conclusion with pass@8/pass@32 evidence | Accepted | `escalate_triage.json`: all 751 Escalate tasks classified `direct_rl`; no Escalate task had pass@8=0, so the frozen K=32 trigger did not fire. |
| Probe checkpoint, date, and criterion recorded | Accepted | `handoff.json`: checkpoint `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`, date `2026-07-14`, criterion `strict_success==1`. |

Independent integrity evidence:

- `acceptance_report.json`: `passed=true`, 19/19 checks passed.
- 20,680 unique `(task_id, rollout_index)` pairs; no missing tasks, duplicate keys, missing rows, or rollout exceptions.
- `run_report.json`: both RTX 4090 GPUs idle at release and lease status `released`.
- Batching/concurrency implementation integrated in commit `d03fec8`.

## T3: Training loop consumes learnability pool

S2 status: **Dev deliverable accepted, 5/5 ticket checkboxes implemented and tested**

Full ticket status: **Wave 3 pending**, because the required real one-step CUDA smoke has not run.

Integrated commits: `eb872e1`, `31e04b6`

| Acceptance checkbox | S2 status | Evidence |
|---|---|---|
| Sidecar join, bucket filtering, 80/10/10 composition, explicit failure or downgrade | Accepted | `phase6/art/learnability_pool.py` and `phase6/art/train_grpo.py` enforce strict sidecar schema/semantic joins, full-coverage failure, covered-only filtering, or explicit whole-pool legacy fallback. Tests cover missing and partial coverage, fallback, metadata consistency, sampling parameters, and 80/10/10 allocation. |
| Pair units remain atomic when either side is learnable | Accepted | Pair-aware unit bucketing and composition in `learnability_pool.py`; tests cover pair retention, sampler integrity, and duplicate-unit prevention. |
| Escalate quota active and learnability selected metrics visible | Accepted | `phase6/art/scenario_sampler.py` gives Escalate buckets formal weights and allocates per-bucket budgets; `selected_learnability_metrics` and sampler bucket metrics are emitted. |
| Pool version and probe metadata appear in training logs/run output | Accepted | `phase6/art/train_grpo.py` logs pool version, sidecar hash, probe checkpoint/date, pass criterion, and pool metrics. |
| Unit tests cover loading and sampler behavior | Accepted | `tests/phase6/test_learnability_pool.py` and `tests/phase6/test_scenario_sampler.py` passed in the 150-test focused S2 suite and the full 1,710-test suite. |

Wave 3 completion condition: run `cuda-t3-smoke` and attach a real one-step smoke report showing the filtered pool and bucket metrics at runtime.

## T6: Hard-val slice and old-val canary

S2 status: **Dev deliverable accepted; 3/4 ticket checkboxes accepted**

Full ticket status: **Wave 3 pending**

Integrated commits: `accb686`, `ad5a6c9`, `5fe699d`

| Acceptance checkbox | Status | Evidence |
|---|---|---|
| 150–200 hard-val tasks, disjoint from training and old val/eval holdout | Accepted | `phase6/data/hard_val_v1/generation_summary.json`: 180 accepted tasks, zero accepted fallback. `family_disjoint_proof.json`: 180 new families, 712 reserved families (400 hard-train + 312 old val/eval holdout), overlap 0. |
| SFT baseline reading on hard val completed | **S3 pending** | The report contract represents this as pending and rejects fabricated metrics. The real checkpoint evaluation belongs to `cuda-t6-baseline-eval`. |
| Report template contains hard-val primary metrics and old-val canary metrics | Accepted | `phase6/dual_val_report.py` supports both datasets, task-level evaluator-detail aggregation, lineage, and strict pending/evaluated states. |
| Bucket coverage satisfies existing val assertions, including loan/Escalate | Accepted | `count_table.json` covers all task types and includes loan/Escalate. `tests/phase6/test_hard_val_v1.py` validates count, schema, golden execution, coverage, family proof, and path hygiene. |

Wave 3 completion condition: run `cuda-t6-baseline-eval` on the frozen SFT checkpoint and populate both hard-val and old-val readings.

## T7: New-instance admission probe gate

S2 status: **Dev deliverable accepted**

Ticket checkbox status: **0/3 runtime-output checkboxes complete; all belong to Wave 3**

Integrated commits: `3282e21`, `9aeefce`, `1e0c3e9`

Dev evidence:

- `phase6/data/hard_instances_v1/t7_candidate_manifest.jsonl`: 400 unique candidates.
- `t7_candidate_manifest.summary.json`: 400 unique task IDs and families, 312 reserved Stream1 families, overlap 0.
- `src/agentic_gov/t7_probe_gate.py`: strict complete sidecar join, fail-closed admission, duplicate/missing/extra/malformed/inconsistent row rejection, pair-unit atomicity, and train/curriculum/canary routing.
- `tests/phase6/test_t7_probe_gate.py`: routing, count table, family proof, strict/diagnostic modes, sidecar contract, and no-unprobed-admission coverage.

| Acceptance checkbox | Status | Required Wave 3 evidence |
|---|---|---|
| Every new instance has a sidecar row and bucket conclusion | **S3 pending** | Real pass@8 sidecar for all 400 candidates from `cuda-t7-hard-probe`. |
| Too-hard instances enter curriculum queue, not training pool | **S3 pending** | Probe-derived `curriculum_queue` and training manifest proving disjoint routing. |
| Post-admission count table updated by task type, expected action, and learnability bucket | **S3 pending** | Classifier output count table from the complete real sidecar. |

## Integrated quality gates

All gates passed on the integration branch:

- `uv run ruff check .`
- `uv run ruff format --check .` (307 files)
- `MYPYPATH=src uv run mypy` (234 source files)
- `uv run pytest --cov=agentic_gov --cov-report=term-missing` (1,710 passed, 7 warnings)
- Focused T3/T6/T7 suite: 150 passed
- All eight changed JSON/JSONL artifacts parsed successfully.
- Full S2 diff scan found no credential material or machine-specific absolute paths.

## S3 gate

S3 must not begin without explicit approval. The frozen order is:

1. `cuda-t3-smoke`
2. `cuda-t7-hard-probe`
3. `cuda-t6-baseline-eval`
4. `cuda-t4-b1`
