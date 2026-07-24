# CPU-only K8 post-run audit

**Scope:** `sr5_final_reward_v3_k8_20260724_014656` only.  This directory is additive: no original evidence, dirty-worktree file, or remote pair was changed.

## Result

- Local receipt/ledger/freeze checks pass; the run remains **incomplete and fail-closed**.
- `3093 / 3120` locally indexed hash-bound pairs reconcile exactly with `27` unique rejected episode keys.
- The 27 rejections span 26 candidates: one candidate has 6 valid episodes (two missing) and 25 have 7 valid episodes (one missing each).  All 26 remain `UNKNOWN_FAIL_CLOSED`.
- The exact complete-K8 classifications are **175 gradient-candidate-only**, **111 monitoring-only**, and **78 non-gradient**: 364 classified candidates total.
- `account_balance_query × Finish` is directly comparable from skeleton `task_type` + `expected_terminal_action` fields and has **0 / 175 = 0.00** gradient-candidate-only exposure.

`audit.json` is canonical JSON. It records every input path/digest, all hard check results, all 71 nonzero metadata cross-table cells, the complete 0…8 histogram, and all 26 UNKNOWN candidates with their 27 missing episode keys and rejection reasons.

## Local-only audit boundary

No full remote pairs were fetched. The audit reads the local `pair_ledger.jsonl` (episode/candidate/replicate, `R_complete`, file hash and pair hash), the two local rejection files, the freeze/skeleton/schedule, and the hash-pinned report/receipt artifacts. It therefore verifies ledger identity, uniqueness, count reconciliation, and report mechanics locally, but does **not** claim per-pair trajectory/detail payload recomputation from the remote 3093-file store.

## Recommended owner decision: A

Freeze this result: retain the 364 classifications; hold 26 `UNKNOWN_FAIL_CLOSED`; permit only a later **training preflight** based on the 175 gradient-candidate-only candidates. This does **not** permit training or admission. The 111 monitoring-only, 78 non-gradient, and 26 UNKNOWN candidates must not enter gradients.

A targeted retry is **not recommended under the existing freeze**. It would graft outcomes for observed failures into original K=8 aggregates; moreover the execution-matching executor records an episode seed but discards it before backend generation, so “same seed” is not replay-equivalence. Option B requires an owner-authorized *new* protocol, then a later new CPU freeze and separate CUDA authorization. Option C is stop.

## Reproduction / checks

All input digests and deterministic derivations are in `audit.json`; the following existing CPU-only tests validate the shipped freeze/runtime gates without CUDA, providers, training, or remote-pair retrieval:

```bash
.venv/bin/python -m pytest -q \
  tests/phase6/test_sr5_final_reward_v3_k8_runtime.py \
  tests/phase6/test_sr5_final_reward_v3_k8_identity_preflight.py \
  tests/phase6/test_s4r2_sr5_final_prepared_pool_k8_preflight.py
```

No new executable script or test was needed: the audit is a data-only, reproducible derivation over the pinned local artifacts listed above.
