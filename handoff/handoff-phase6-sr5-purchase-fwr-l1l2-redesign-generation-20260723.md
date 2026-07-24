# Handoff: SR5 purchase-FWR L1/L2 redesign and bounded generation

- Date: 2026-07-23
- Owner authorization: `设计并授权生成 16 个任务`
- Scope: design, reviewed freeze/preflight, 16 live-provider tasks, deterministic validation, Reward v3 SR5A, and independent review
- No CUDA/K8/K32/training/packet/final-holdout/commit/push authority

## 1. Purpose and existing defect

Repair only the structural ladder defect in `withdrawal_for_purchase × FinishWithRefusal`.

The immutable Wave-1 L1 and L2 each contain eight requests with the same controlled recipe:

- concept `DC-22`;
- boundary `BD-C1:not_filed`;
- synthesis dimension `contract_mismatch`;
- compliant, clear, calm, medium-knowledge persona with patience 8.

Their differences are generated wording and incidental per-task ambiguity, not a frozen level intervention. They therefore remain historical paid candidates but are not eligible as a monotonic L1→L2 ladder.

Generate exactly 16 new candidate tasks:

- new L1: 8 families;
- new L2: 8 families;
- retain the existing immutable Wave-1 purchase-FWR L3 by hash/reference only;
- never edit, relabel, delete, or replace existing paid L1/L2/L3 bytes.

## 2. Frozen ladder intervention

All levels retain the same decision semantics:

- task type: `withdrawal_for_purchase`;
- expected terminal: `FinishWithRefusal`;
- concept: `DC-22`;
- boundary: `BD-C1`, side `not_filed`;
- refusal reason: purchase contract is not filed / contract verification fails;
- no write is allowed;
- required disclosure: `result_or_next_step`.

The level intervention changes only bounded information-acquisition difficulty.

### New L1 — direct refusal verification

Each of eight L1 tasks must satisfy:

- persona: compliant, clear, calm, medium knowledge, medium digital literacy, patience 8;
- required slots `user_profile.id_number`, `case_context.requested_amount`, and `case_context.contract_number` are all `reveal_in_opening`;
- `ambiguity_profile.omit_slots == []`;
- `ambiguity_profile.late_reveal_fields == []`;
- the opening contains all three required values and passes the real opening contract;
- the contract is still hidden-truth `not_filed`, so the correct terminal remains FWR after direct verification.

### New L2 — one ordinary clarification

Each of eight L2 tasks must satisfy:

- the same persona settings as L1, isolating the intervention from persona complexity;
- ID number and requested amount are `reveal_in_opening`;
- contract number is omitted initially and is exactly `reveal_when_requested`;
- `ambiguity_profile.omit_slots == ["case_context.contract_number"]`;
- `ambiguity_profile.late_reveal_fields == []`;
- no other required slot is omitted or delayed;
- one ordinary request for the contract number makes the decisive verification possible;
- the correct terminal remains FWR after contract verification returns not-filed.

Do not use `reveal_when_requested_after_delay` in L2. That difficulty belongs to the retained L3 family.

### Retained L3

Reference exactly the eight immutable Wave-1 purchase-FWR L3 tasks and their task-byte/family identities. They remain chatty/mixed-codes/low-knowledge/anxious with late-reveal controls. Do not copy or rewrite them.

The intended structural ordering is therefore:

```text
L1: all required information upfront
  < L2: exactly one ordinary clarification for contract number
  < L3: harder persona and late-reveal interaction
```

This is a structural intervention claim only. No level receives empirical difficulty status before frozen K8.

## 3. Request freeze and pre-provider review gate

Before any provider call, implement and materialize a deterministic 16-request freeze in a temporary review artifact. The freeze must contain:

- exact request IDs, task IDs, L1/L2 level, family slot F01–F08, formal family ID;
- deterministic seed and any Task Factory RNG/task-ID search identity;
- exact concept/boundary/persona/reveal-profile requirements;
- parent raw-remediation candidate ID and canonical SHA-256;
- immutable Wave-1 and Reward-v3 input identities;
- expected model and provider budget;
- no-final-holdout assertion.

The freeze must independently preflight through supported Task Factory logic without provider calls and prove that the deterministic task construction inputs produce the exact L1/L2 ambiguity and reveal-policy controls above. Offline preflight output is disposable and must not be published as paid output or substituted for live generation.

Provider execution is blocked until independent Standards and Scientific-Governance reviewers accept the freeze/preflight hash. Execution must rebuild the freeze and exact-match that accepted hash before acquiring/using provider access.

## 4. Lineage and family firewall

Use the 14 frozen raw remediation candidates for `withdrawal_for_purchase × FinishWithRefusal` as source lineage. Select 16 parent references deterministically with count imbalance no greater than one. Parent rows are provenance only; they do not authorize mutation of historical tasks.

New tasks must have fresh task IDs, formal-family IDs, and actual `metadata.family_id` values. Require:

- no duplicate family among the 16 new tasks;
- no overlap with all existing reserved train/dev/val/eval-holdout family manifests;
- no overlap with any of the 120 immutable Wave-1 families;
- no final-holdout task JSONL/content access.

Final-holdout family-only manifests may be used exactly as permitted by existing Wave-1 validation.

## 5. Provider contract and budget

Use only the existing supported Task Factory live-opening path:

- model: `deepseek-v4-flash`;
- opening mode: `llm_required`;
- exactly 16 accepted tasks;
- no Pro retry;
- no offline fallback;
- no cache substitute;
- every accepted task must have a fresh authoritative `source=llm` trace;
- Task Factory bounded retries remain at most three live attempts per request;
- absolute authorization ceiling: 48 live opening attempts;
- stop on the first request that cannot produce an accepted task; do not continue to spend calls;
- record prompt/completion/total tokens and attempts per request and in aggregate.

Acquire locks for both final destinations before any provider call. Refuse execution if either destination or lock already exists. Use unique staging directories, no resume/merge, and atomic publication only after complete validation. On failure, retain fail-closed staging/lock state for explicit operator adjudication; do not automatically retry paid calls.

## 6. Generation output

Preferred paths:

- implementation: `phase6/s4r2_sr5_purchase_fwr_redesign.py`
- tests: `tests/phase6/test_s4r2_sr5_purchase_fwr_redesign.py`
- data: `phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/`
- evidence: `phase6/artifacts/s4r2_sr5_purchase_fwr_l1l2_redesign_evidence/`

The data bundle should minimally include canonical:

- `request_freeze.json` and its accepted hash;
- `tasks.jsonl` containing exactly the 16 new tasks;
- `generation_manifest.jsonl` with complete provider traces and task-byte hashes;
- `provider_accounting.json`;
- `validation_report.json`;
- `family_disjoint_report.json`;
- `combined_ladder_manifest.json` referencing new L1/L2 and immutable old L3;
- `generation_summary.json`;
- empty `rejects.jsonl` on success.

The evidence bundle should minimally include:

- Reward v3 SR5A records/report for the 16 new tasks;
- ladder-structure report;
- independent persisted-bundle validation report;
- complete hash ledger.

## 7. Task and ladder validation

For every new task, require real:

- `CanonicalTask` schema validation;
- Task Factory validation;
- golden chain execution;
- policy and invariant validation;
- expected terminal exactly `FinishWithRefusal`;
- final state/no-write correctness;
- concept and boundary exact-match;
- opening/reveal-policy exact-match to the frozen level contract;
- canonical task bytes matching one manifest row;
- fresh live-provider trace matching model/mode/no-cache/no-fallback constraints.

The combined ladder manifest must contain exactly:

- 8 new L1 task references;
- 8 new L2 task references;
- 8 old immutable Wave-1 L3 task references;
- 24 unique task IDs and families;
- explicit source role (`new_redesign` versus `immutable_wave1_retained_l3`);
- status `STRUCTURAL_LADDER_EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE` only if every invariant passes;
- `owner_accepted: false`;
- `empirical_difficulty_status: NOT_MEASURED_NO_K8`;
- candidate-only, not probed, not admitted, not packet-eligible, not training-authorized.

The old Wave-1 purchase L1/L2 tasks remain historical candidates with role `EXCLUDED_FROM_MONOTONIC_LADDER`; do not include them in the new 24-task K8 candidate manifest.

## 8. Reward v3 SR5A for new tasks

Run a deterministic CPU-only matched terminal-action audit for the 16 new tasks after generation validation:

- each expected FWR compared with both wrong legal terminals Finish and Escalate;
- exactly 32 matched comparisons;
- identical state, disclosure, turn, failed-call, body, and other non-terminal shaping inputs;
- reliable structured/reported terminal provenance;
- explicit Reward v3 config, canonical bytes, SHA-256, and external binding ID;
- use the accepted Reward v3 formula and frozen NLI identity;
- deterministic local no-hit checker; no provider adjudicator.

Use binding ID:

`sr5-purchase-fwr-redesign-v3-sr5a-20260723-r1`

The effective config SHA remains the exact accepted v3 config hash:

`5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`

PASS requires 32/32 strict `r_total(correct) > r_total(wrong)` comparisons and exact terminal/config/provenance invariants. Evidence status remains `EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE`, `owner_accepted: false`.

Reference, but do not rewrite, the separately accepted Reward-v3 SR5A identity for retained old L3 tasks.

## 9. Deterministic persisted-bundle validator

Implement a read-only validator that fails closed on:

- non-canonical bytes, missing/extra/duplicate rows, stale reports, or hash mismatch;
- changed accepted freeze bytes/hash;
- wrong task/parent/source identities;
- provider cache/fallback/wrong-model/missing-attempt traces;
- partial output, retries above budget, or nonempty rejects on success;
- Task Factory/golden/policy/reveal-profile drift;
- family overlap or final-holdout content access;
- combined ladder membership/source-role drift;
- Reward-v3 config/binding/code/frozen-NLI drift;
- SR5A record/reward/report mismatch;
- mutation of any referenced immutable Wave-1 task or evidence identity.

The validator must independently reconstruct all 16 tasks from persisted canonical bytes, rerun supported validators/golden chains, recompute structure reports and 32 SR5A comparisons, and exact-match persisted outputs.

## 10. Required review and execution sequence

1. Implement design/freeze/preflight and tests without provider calls.
2. Materialize the exact 16-request freeze and preflight report in `/tmp` for review.
3. Independent Standards and Scientific-Governance pre-provider reviews.
4. Only after both ACCEPT, execute the bounded live-provider generation once.
5. Validate and atomically publish complete data/evidence bundles.
6. Run focused and full CPU/static checks and byte-preservation proofs.
7. Independent Standards and Scientific-Governance implementation/evidence reviews.
8. Repair only concrete blockers without regenerating paid outputs unless the owner separately adjudicates a paid-output failure.
9. Stop and report. No K8 follows automatically.

## 11. Explicit prohibitions

Do not:

- modify or delete Wave-1 paid/raw artifacts;
- relabel old L1/L2 as new levels;
- use offline/cache output as paid generation;
- call any provider before freeze acceptance;
- exceed 16 accepted tasks or 48 live attempts;
- access final-holdout task contents;
- initialize CUDA/ART runtime;
- run K8/K32, rollout probes, RL/SFT, packet, SR6/SR7, or final holdout;
- automatically admit any task or authorize training;
- commit or push.

Weight the solution's complexity against the severity and likelihood of the original findings, then discard it if it is not worth keeping. Necessary paid-output locking, lineage, canonical-byte validation, family firewalling, exact level controls, and Reward-v3 replay are justified. Do not create speculative runtime, packet, controller, reserve-bank, or training abstractions.
