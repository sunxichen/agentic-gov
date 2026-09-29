# Post-generation Standards review — purchase-FWR L1/L2 redesign

## Verdict: **ACCEPT**

This is acceptance of the reviewed **candidate evidence only**. It is not owner acceptance and grants **no K8/K32, empirical-difficulty, admission, packet, or training authority**.

## Exact bound bytes — all match

| Artifact | Required SHA-256 | Independently computed result |
|---|---|---|
| `phase6/s4r2_sr5_purchase_fwr_redesign.py` | `76cdb35c1b06e0b764fc06f5d224185ccbec42924183d2db2da4028e8d1c421c` | exact |
| `tests/phase6/test_s4r2_sr5_purchase_fwr_redesign.py` | `c561dbd636db5715a869851d83de6e7a3fe1372a5d5341ac9565ff6cffaab09c` | exact |
| `data/.../tasks.jsonl` | `500b058a4433df661e87126880872861319171d481d650a966d7e45fa2312dcb` | exact |
| `data/.../provider_accounting.json` | `63241c0be8c8f54f62493b4bc24b0562a80fda9701192c98097b4b447c50caa3` | exact |
| `data/.../combined_ladder_manifest.json` | `61aff4f84d70113f3b29a562b48ac4aec6d5390799aa4204311c0b66b1c75b89` | exact |
| `evidence/.../sr5a_v3_records.jsonl` | `fa97308a625ea952a015bef9c0caf15e88fa1f3de84d60345bc401d761a9232d` | exact |
| `evidence/.../hashes.json` | `0a8297cbb493d1c4ecc423a9cb22e06798576993322623e35b75074facc4eca7` | exact |

The complete 15-entry ledger exactly hashes the canonical data/evidence inventory; there are no missing or extra bundle artifacts. `rejects.jsonl` is empty. Both successful-publication destinations are present, and no redesign staging directory or generation lock remains.

## Authorization, execution, and preservation

- I read and independently hash-checked both pre-provider closure ACCEPT reports, the canonical dual-ACCEPT receipt, receipt-pin result, stopped zero-attempt report, successful rerun report, preflight, and protected before/after maps.
- The receipt SHA is `d423be167e3269e05976146faa6d4df6601216b75b56daddcaa8d4dfb71b0ec4`, exactly matching the immutable source pin. It binds the exact freeze (`798d...1a7c73`) and preflight (`107e...141f1d`) plus the two ACCEPT-result hashes.
- The successful fresh run has exactly 16 accepted traces: 8 L1 and 8 L2; all are `deepseek-v4-flash`, `llm_required`, fresh `source=llm`, non-cache, non-fallback, and one attempt each. Accounting is 16 attempts (≤48), 12,661 prompt, 421 completion, and 13,082 total tokens; no Pro retry.
- The earlier stopped execution consumed zero provider attempts/tokens; the fresh run removed only its retained zero-attempt staging/locks before atomic publication.
- Current SHA-256 values exactly match the protected before/after maps for Wave-1 tasks/freeze, retained Reward-v3 evidence, and raw remediation candidates. The eight retained L3 byte hashes and all other historical identities replay exactly.

## Independent persisted replay and invariants

`validate_persisted_purchase_bundle()` passed and returned `VALID_PERSISTED_PURCHASE_FWR_REDESIGN_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED`. This reconstructed the freeze; replayed schema, Task Factory, golden, policy, final-state/no-write, lineage, family-firewall, ladder, accounting, and Reward-v3 checks against persisted canonical bytes.

Direct review of every generated task/trace and all 32 SR5A rows confirms:

- L1 has all three required values in its opening; L2 omits only contract number with ordinary `reveal_when_requested`; neither has late reveal.
- All 16 have the controlled persona, `withdrawal_for_purchase`, `DC-22`, `BD-C1:not_filed`, and `FinishWithRefusal`; 16 new families are distinct from 892 reserved and all 120 Wave-1 families.
- The ladder contains exactly 8 new L1, 8 new L2, and 8 immutable retained L3 entries with 24 unique task/family identities. Old L1/L2 IDs 072–087 remain excluded.
- All 32 unique `(task_id, wrong_terminal)` pairs are strict: FWR beats both `Finish` and `Escalate`; the smallest observed margin is 0.65. The binding ID/config SHA/frozen-NLI identity match the frozen Reward-v3 contract.
- Candidate-only/not-probed/not-admitted/not-packet-eligible/not-training-authorized fields remain consistent throughout.

Representative isolated mutations (provider model, ladder source role, SR5A reward record, hash ledger, and request freeze) were each rejected by the read-only validator. This supplements the focused canonical-mutation regression test.

## Checks

- Focused redesign test: **7 passed**.
- Full CPU suite: **2130 passed**, 7 existing Torch JIT deprecation warnings.
- Repository Ruff lint and format checks: passed (`351 files already formatted`).
- Repository configured mypy gate: **Success — no issues in 257 source files**.
- `git diff --check`: passed.

## Complexity disposition

**Keep.** The substantial but narrow implementation directly protects irreversible paid generation and its evidentiary chain: receipt and dual-lock gating, bounded live trace/accounting, fail-closed no-resume staging, lineage/family firewalling, canonical-byte persisted replay, and the fixed 32-pair terminal audit. It adds no speculative runtime, controller, packet, reserve-bank, admission, or training abstraction.

## Blockers and smallest fixes

**None.** No repair or regeneration is required.

No provider/adjudicator call, CUDA/ART initialization, K8/K32, rollout/training, packet activity, final-holdout task-content access, commit, or push was performed during this review.
