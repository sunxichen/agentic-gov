# Post-generation Scientific-Governance review — purchase-FWR L1/L2 redesign

## Verdict: **ACCEPT**

This acceptance is bound to the generated candidate evidence only:

| Bound artifact | SHA-256 | Independent result |
|---|---|---|
| New tasks | `500b058a4433df661e87126880872861319171d481d650a966d7e45fa2312dcb` | exact |
| Provider accounting | `63241c0be8c8f54f62493b4bc24b0562a80fda9701192c98097b4b447c50caa3` | exact |
| Combined ladder / structure report | `61aff4f84d70113f3b29a562b48ac4aec6d5390799aa4204311c0b66b1c75b89` | exact |
| SR5A Reward-v3 records | `fa97308a625ea952a015bef9c0caf15e88fa1f3de84d60345bc401d761a9232d` | exact |
| Evidence hash ledger | `0a8297cbb493d1c4ecc423a9cb22e06798576993322623e35b75074facc4eca7` | exact |

The implementation and repaired focused test also match their prior reviewed identities:

- `phase6/s4r2_sr5_purchase_fwr_redesign.py`: `76cdb35c1b06e0b764fc06f5d224185ccbec42924183d2db2da4028e8d1c421c`
- `tests/phase6/test_s4r2_sr5_purchase_fwr_redesign.py`: `c561dbd636db5715a869851d83de6e7a3fe1372a5d5341ac9565ff6cffaab09c`

## Independent findings

### 1. Controlled structural ladder — PASS

I parsed all 16 canonical task rows, all 16 generation-manifest rows, the freeze, the combined ladder, and the eight referenced immutable Wave-1 L3 rows.

- Exactly **8 new L1** tasks have no omitted slots, no late-reveal fields, and `id_number`, `requested_amount`, and `contract_number` all `reveal_in_opening`. Every one has an opening containing the required information and passes the real Task Factory validation replay.
- Exactly **8 new L2** tasks have only `case_context.contract_number` omitted, no late-reveal fields, and that sole missing field is `reveal_when_requested`—not `reveal_when_requested_after_delay`. ID and amount are in every opening.
- All 16 new tasks share the stipulated controlled persona: compliant, clear, calm, medium knowledge/digital literacy, patience 8. They also exactly retain `withdrawal_for_purchase`, `DC-22`, `BD-C1:not_filed`, `FinishWithRefusal`, policy binding, and no-write golden final state. Thus no level-dependent persona or decision-semantic intervention leaked in.
- The 24-entry ladder contains exactly 8 L1, 8 L2, and 8 L3 entries with 24 distinct task IDs and family IDs. All old paid L1/L2 IDs `072`–`087` are explicitly excluded.
- Each retained L3 entry exactly matches the immutable source-task line hash, family, ID, task type, concept, boundary, and FWR terminal. The retained members remain chatty, mixed-codes, low-knowledge, low-digital-literacy, anxious personas with their original omitted/late-reveal controls; none was copied or rewritten.

This validates the intended **structural** information-acquisition ordering only: direct all-information opening (L1) → one ordinary contract clarification (L2) → retained harder interaction/persona controls (L3). It does **not** establish empirical relative difficulty.

### 2. Lineage, family firewall, and holdout boundary — PASS

- The 16 requests reference all **14** permitted raw-remediation parents; the allocation imbalance is one or less.
- The deterministic replay validator reconstructs the freeze, verifies every exact parent canonical SHA, reruns Task Factory/schema/golden/policy checks, and recomputes family disjointness.
- The persisted family report records 16 unique new families, no internal duplication or reserved overlap, no overlap with all 120 immutable Wave-1 families, and 892 reserved families checked.
- The reserved-family implementation explicitly reads only family manifests (including permitted eval-holdout manifests), never final-holdout task JSONL/content. The freeze, family report, and summary consistently record `final_holdout_task_contents_read: false`.
- Protected Wave-1 task/freeze and retained Reward-v3 source evidence identities match the pre-/post-rerun preservation maps exactly.

### 3. Provider provenance and accounting — PASS

For every one of the 16 accepted tasks, I checked the persisted trace directly:

- model `deepseek-v4-flash`; mode `llm_required`; `source=llm`;
- no cache hit, fallback, or Pro retry;
- exactly one fresh LLM attempt per accepted request (16 total), each with internally summed token accounting;
- 16 accepted, zero rejected, 16 total attempts—within the ceilings of 16 accepted tasks, three attempts/request, and 48 live attempts.

The successful final data/evidence directories exist and both generation locks are absent. The documented preceding stopped invocation had zero attempts/tokens, and the authorized fresh rerun removed only that zero-attempt staging/lock state before this one-shot publication.

### 4. Reward-v3 SR5A and deterministic replay — PASS

The persisted SR5A audit has exactly **32** unique `(task_id, wrong_terminal)` comparisons: each of the 16 FWR tasks against both `Finish` and `Escalate`. All 32 are strict (`r_total(correct) > r_total(wrong)`).

The read-only persisted-bundle validator reran the audit and returned:

```text
VALID_PERSISTED_PURCHASE_FWR_REDESIGN_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED
```

The replay validates canonical task bytes, task-to-manifest identity, traces/accounting, task factory/golden/policy/family facts, exact combined ladder, all SR5A records, matched non-terminal inputs, structured terminal provenance, report, manifest, and the complete 15-artifact ledger. The audit uses the required binding ID `sr5-purchase-fwr-redesign-v3-sr5a-20260723-r1`, config SHA `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`, and frozen-NLI identity `sha256:b702ce71b39f6188dbce3b297ec25c5394a4254b0c38b602ba57d93a06b11def`.

### 5. Scientific scope boundary — PASS

The ladder, generation summary, SR5A report, and bundle-validation report consistently say candidate-only, owner-unaccepted, not probed, not admitted, not packet-eligible, and not training-authorized. The empirical-difficulty field is exactly `NOT_MEASURED_NO_K8`. No K8/K32 result, admission claim, packet authority, training authority, or empirical difficulty claim appears in the reviewed new bundle.

## Checks run in this review

- Direct canonical-byte and complete-ledger verification of all 15 ledger entries: PASS.
- Direct inspection of every generated task/opening and every accepted trace: PASS.
- Exact immutable retained-L3 byte/reference and semantic-identity check: PASS.
- `validate_persisted_purchase_bundle()` exact replay, including all 32 comparisons: PASS.
- `PYTHONPATH=src .venv/bin/python -m pytest -q tests/phase6/test_s4r2_sr5_purchase_fwr_redesign.py tests/phase6/test_s4r2_sr5_reward_v3_sr5a.py tests/phase6/test_s4r2_sr5_generation.py`: **44 passed**.
- Targeted Ruff lint, targeted format check, and `git diff --check`: PASS.

No provider/adjudicator call, CUDA/ART initialization, K8/K32 probe, rollout/training, packet activity, final-holdout content access, commit, or push was performed in this review.

## Complexity disposition

**Keep it.** The module is substantial, but the complexity is narrowly tied to high-severity, irreversible risks: paid-call receipt/locking, atomic/no-resume publication, fresh-provider trace accounting, immutable lineage and family firewalling, canonical persisted replay, and a bounded 32-comparison terminal-ordering audit. Those controls directly address the original scientific/evidence risks. I found no speculative runtime, packet, controller, reserve-bank, admission, or training abstraction to discard.

## Blockers / smallest fix

**None.**

This ACCEPT is not owner acceptance and does not authorize K8, empirical-difficulty claims, admission, packets, or training.
