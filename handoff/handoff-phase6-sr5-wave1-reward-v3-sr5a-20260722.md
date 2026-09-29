# Handoff: Phase 6 SR5 Wave-1 Reward v3 exact-cell SR5A

- Date: 2026-07-22
- Owner authorization: `授权 v3 SR5A（推荐）`
- Scope: deterministic CPU-only audit implementation, execution, validation, and independent review
- Reward version: `phase6_reward_v3_terminal_gated_outcome`
- Config binding ID: `sr5-wave1-v3-sr5a-20260722-r1`
- Expected canonical config SHA-256: `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`
- Destination: `phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence/`

## 1. Purpose

Re-evaluate only the exact-cell terminal-action ordering property for the 120 immutable Wave-1 candidate tasks under the accepted prospective Reward v3 implementation. This is not a rollout, difficulty probe, admission decision, packet, training run, or runtime authorization.

For every task, compare the expected terminal action with each of the two distinct wrong legal terminal actions while holding state, disclosure input, turn count, failed-call count, terminal body text, and all other audit inputs fixed. There are exactly:

- 120 immutable tasks;
- two wrong legal terminal actions per task;
- 240 matched correct-versus-wrong comparisons;
- 48 comparisons per exact cell;
- five exact cells.

The required scientific property is strict ordering: the correct expected terminal must have `r_total` strictly greater than each matched wrong terminal. `success_strict` is diagnostic and is not substituted for this ordering claim.

## 2. Immutable inputs and historical isolation

Before any new evidence is written, run the existing read-only `validate_persisted_bundle()` against:

- `phase6/data/sr5_curriculum_wave1/`
- `phase6/artifacts/s4r2_sr5_generation_evidence/`

It must return the valid candidate-only status and reproduce the historical explicit-v1 evidence. Fail closed otherwise.

Pin at least these immutable source identities:

- `tasks.jsonl`: `7f1729863b7706558483d46b9d5e94b3a7f52267b5fdce15af9d488663747037`
- `request_freeze.json`: `c8245df8f3486e869a0563176e0381f885cbb1c29136d7ba9cd2ef686cd24c59`
- `generation_manifest.jsonl`: `76b617c8fe4c6422bb65bc1416a4f531f30b5927401bb800e3b0f0be794bf2ee`
- historical v1 `sr5a_records.jsonl`: `c32a94f428bf23488e75ef0986e4a50e21507d15a518fc29c5923d2fbf8ab390`

Do not modify, relabel, overwrite, normalize, or republish any Wave-1 source or historical v1 evidence byte.

## 3. Exact Reward v3 identity

Use an explicit `RewardConfig` with:

- `reward_formula_version = phase6_reward_v3_terminal_gated_outcome`;
- `nli_bundle_sha256 = frozen_v2_bundle_sha256()`;
- all remaining values materialized through the accepted v3 canonical binding implementation.

Build and exact-match:

- `v3_config_binding_id = sr5-wave1-v3-sr5a-20260722-r1`;
- `config_sha256 = 5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`.

Persist the exact canonical config JSON, config SHA-256, binding ID, frozen NLI file identity, Reward v3 code identities, task-source identities, and evaluator code identity. Binding establishes reproducible identity only; it does not authorize provider, CUDA, ART runtime, K8/K32, packet, or training execution.

Any config byte, digest, binding-ID, frozen-bundle, code-identity, or input-identity mismatch fails closed before publication.

## 4. Matched episode construction

For each task and each legal terminal candidate:

1. Use the immutable task opening message.
2. Create exactly one structured assistant terminal action whose `action_type` equals the candidate terminal and whose body is a fixed audit string.
3. Set `EpisodeResult.terminated_by` to that same candidate terminal.
4. Use the task's immutable `db_init_state` as `actual_final_state`.
5. Use identical trajectory shape, content, state, turn count, failed-call count, and disclosure checker behavior across the three terminal candidates, except for the structured and reported terminal label itself.
6. Do not infer terminal action from text or state.
7. Do not call a provider-backed adjudicator. Use a deterministic local no-hit checker so disclosure inputs and outputs are matched.

The evaluator must assert that correct and wrong episodes have reliable structured terminal evidence and exact reported/structured agreement. A missing, malformed, unknown, non-terminal, or inconsistent record is an execution failure, not a scored comparison.

## 5. Record contract

Write canonical UTF-8 JSON Lines, one row per matched pair. Each row must include at least:

- schema version;
- task ID and canonical task SHA-256;
- exact cell and task level/family lineage needed to trace the immutable task;
- expected and incorrect terminal actions;
- matched input hashes for correct and incorrect episodes;
- reward formula version;
- exact canonical config JSON, config SHA-256, and binding ID, directly or by exact manifest reference;
- relevant code and frozen-bundle identities, directly or by exact manifest reference;
- full v3 `RewardBreakdown` for correct and incorrect episodes;
- separately visible `R_state`, `R_terminal`, gated `R_complete`, terminal validity/provenance, and `r_total` for both sides;
- equality checks showing state/disclosure/turn/failed-call inputs and resulting non-terminal shaping are matched;
- `strictly_ordered = correct.r_total > incorrect.r_total`.

Legacy v1/v2 shadow totals may remain inside the new v3 breakdown only as non-authoritative diagnostics. They must not determine the v3 verdict and must not be written back into historical evidence.

## 6. Report and status contract

The report must include each of the five exact cells:

- `account_balance_query|FinishWithRefusal`
- `loan_repayment_query|Escalate`
- `loan_repayment_query|FinishWithRefusal`
- `withdrawal_for_purchase|FinishWithRefusal`
- `withdrawal_for_rent|FinishWithRefusal`

For each cell record:

- exactly 48 pairs;
- count of strictly ordered pairs;
- PASS only if all 48 pairs are strictly ordered and all record/binding/matched-input invariants pass;
- otherwise FAIL.

Aggregate PASS requires all 240 comparisons and all five cells to PASS. Execution-time status for a PASS is exactly `EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE`; `owner_accepted` remains `false` in immutable evidence.

Also state explicitly:

- candidate-only;
- not K8/K32 probed;
- not admitted;
- not packet-eligible;
- not training-authorized;
- final holdout not accessed;
- purchase-FWR L1/L2 remains `NOT_ELIGIBLE_AS_MONOTONIC_LADDER` independently of reward ordering.

A PASS does not automatically qualify any task or cell for K8. After independent acceptance, it only removes the Reward-v3 exact-cell ordering blocker and permits consideration of a separately authorized frozen K8 probe, except that purchase-FWR still requires separately authorized L1/L2 redesign.

## 7. Artifact set and publication

Use a new, separate evidence directory only:

`phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence/`

Preferred minimal files:

- `sr5a_v3_records.jsonl`
- `sr5a_v3_report.json`
- `manifest.json`
- `validation_report.json`
- `hashes.json`

Requirements:

- canonical JSON/JSONL bytes;
- atomic staging then publication;
- refuse overwrite if the destination exists;
- no resume or merge behavior;
- `hashes.json` covers every other published file;
- no self-authored acceptance assertion;
- no mutation of the evidence after publication.

## 8. Deterministic validator

Implement a read-only `validate_persisted_v3_sr5a_bundle()` (name may vary narrowly) that independently:

1. validates the historical Wave-1 bundle first;
2. canonical-byte checks every new JSON/JSONL file;
3. verifies file hashes and immutable source identities;
4. verifies exactly 240 unique task/wrong-terminal keys, exactly two wrong legal terminals per each of 120 tasks, no omission/duplicate/extra row, and 48 pairs per exact cell;
5. rebuilds every matched episode from the immutable task;
6. rebuilds and exact-matches the v3 canonical config, SHA-256, and external binding ID;
7. verifies frozen NLI and code identities;
8. recomputes every correct and incorrect Reward v3 breakdown through the authoritative reward API;
9. verifies terminal provenance, matched non-terminal inputs/signals, and strict ordering;
10. recomputes the report and exact-matches persisted report/manifest/validation status;
11. fails closed on any stale, modified, missing, conflicting, non-canonical, or unverifiable material.

Add mutation tests for records, task-source identity, config bytes/hash/ID, code hash, frozen bundle identity, missing/duplicate rows, stale report, and raw terminal evidence.

## 9. Implementation seams

Prefer one small Phase-6 audit module plus focused tests:

- `phase6/s4r2_sr5_reward_v3_sr5a.py`
- `tests/phase6/test_s4r2_sr5_reward_v3_sr5a.py`

Reuse accepted Reward v3 public interfaces. Do not alter historical v1/v2 formulas or Wave-1 evidence to make validation convenient. A tiny shared deterministic helper may be extracted only if it reduces concrete duplication without changing historical semantics.

Weight the solution's complexity against the severity and likelihood of the original findings, then discard it if it is not worth keeping. Necessary lineage, immutable-evidence, config-binding, and independent-recomputation safeguards are justified; speculative runtime/admission/packet abstractions are not.

## 10. Required checks

At minimum:

- focused Reward v3 tests;
- focused new SR5A tests;
- historical Wave-1 tests and `validate_persisted_bundle()`;
- v1/v2 reward regressions;
- Ruff check and format check;
- repository-supported mypy gate;
- deterministic rerun/byte-identity test in temporary destinations;
- `git diff --check`;
- full repository CPU test suite if proportionate;
- pre/post hashes proving all historical Wave-1 files are byte-identical.

## 11. Explicit prohibitions

This authorization does not permit:

- provider/API calls or adjudicator calls;
- CUDA, ART runtime, rollout generation, K8/K32 probes;
- RL/SFT training;
- packet formation or execution;
- SR6/SR7 execution;
- final holdout access;
- task regeneration or paid-output mutation;
- changing purchase-FWR ladder disposition;
- automatic K8 qualification or admission;
- commit or push.

Stop after deterministic evidence, local validation, and independent review. Report results to the owner for the next explicit decision.
