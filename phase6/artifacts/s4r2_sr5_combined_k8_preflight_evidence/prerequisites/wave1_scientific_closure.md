# Reward v3 SR5A — Scientific-Governance Closure

## Verdict: ACCEPT

The sole reproducibility blocker from the initial scientific and standards reviews is closed. The stale, one-time pre-publication assertion is absent from the focused SR5A suite, and the required post-publication command now reproducibly passes:

```text
uv run pytest -q tests/unit/test_reward_v3_terminal_gated_outcome.py \
  tests/phase6/test_s4r2_sr5_reward_v3_sr5a.py
# 47 passed
```

The reduction from the earlier reported 48 tests is correct: the deleted test asserted a condition that necessarily becomes false after the authorized publication. Durable post-publication safeguards remain covered by the existing-destination/no-overwrite and persisted-bundle validation tests. No evaluator code or published evidence byte was changed by that repair.

## Exact acceptance scope

This acceptance is **only** for the following scientific claim:

> Under the exact prospective Reward v3 binding
> `phase6_reward_v3_terminal_gated_outcome` / `sr5-wave1-v3-sr5a-20260722-r1` /
> `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`,
> the 120 immutable Wave-1 candidate tasks yield 240 matched correct-versus-legal-wrong terminal-action comparisons, with strict `r_total(correct) > r_total(wrong)` ordering in every comparison: 48 in each of the five specified exact cells.

Accepted cells:

| Exact cell | Pairs | Strictly ordered |
|---|---:|---:|
| `account_balance_query|FinishWithRefusal` | 48 | 48 |
| `loan_repayment_query|Escalate` | 48 | 48 |
| `loan_repayment_query|FinishWithRefusal` | 48 | 48 |
| `withdrawal_for_purchase|FinishWithRefusal` | 48 | 48 |
| `withdrawal_for_rent|FinishWithRefusal` | 48 | 48 |
| **Total** | **240** | **240** |

It accepts no broader efficacy, learnability, runtime, training, or route/admission claim.

## Independent closure checks

- **Focused reproducibility:** the repaired focused Reward-v3/SR5A suite passed: **47 passed**.
- **Full persisted replay:**
  ```text
  uv run python -m phase6.s4r2_sr5_reward_v3_sr5a --validate-existing \
    --evidence-dir phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence
  ```
  returned `VALID_PERSISTED_REWARD_V3_SR5A_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED`, with 120 tasks, 240 unique task/wrong-terminal keys, 240 strict orderings, and all five cell counts equal to 48. The validator first replayed the historical bundle.
- **Raw evidence audit:** all 240 canonical JSONL rows were independently parsed. The four-file hash ledger matched actual bytes; every pair was strictly ordered; every matched pair had `R_state=1` on both sides, correct `(R_terminal, R_complete)=(1,1)`, wrong `(0,0)`, correct provenance `matched`, wrong provenance `mismatched_legal_action`, and matched non-terminal input/shaping invariants.
- **Binding and authoritative replay:** the validator exact-matched the persisted canonical config, binding ID, frozen NLI identity, source identities, Reward-v3 code identities, reconstructed episodes, authoritative reward breakdowns, report, and validation report. The current public reward seam verifies reported `terminated_by` against the final structured terminal action and fails closed rather than inferring from text or state.
- **Historical isolation:** the historical validator passed with `VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED` and reproduced the explicit-v1 aggregate `FAIL`. The four pinned historical identities match:
  - `tasks.jsonl`: `7f1729863b7706558483d46b9d5e94b3a7f52267b5fdce15af9d488663747037`
  - `request_freeze.json`: `c8245df8f3486e869a0563176e0381f885cbb1c29136d7ba9cd2ef686cd24c59`
  - `generation_manifest.jsonl`: `76b617c8fe4c6422bb65bc1416a4f531f30b5927401bb800e3b0f0be794bf2ee`
  - historical `sr5a_records.jsonl`: `c32a94f428bf23488e75ef0986e4a50e21507d15a518fc29c5923d2fbf8ab390`
- **Published evidence immutability:** all five current hashes match the repair proof and persisted evidence:
  - `sr5a_v3_records.jsonl`: `8f24ff60875793ead98aa1ebceaa1f14071e6ed9d4f37d2757fb1eef844b25f0`
  - `sr5a_v3_report.json`: `a8138323dcf024405e3733cf3f60230166a8237298d45fecb49555a5c6fd648a`
  - `manifest.json`: `3ac05b6b0d820e4db9f1554a89744f939fdc0b18ebc698a0631075446ccd0568`
  - `validation_report.json`: `aca200a42aeb4eef337b1d1eb07cc93584a09fcb14ed1b557c0977559ecb3528`
  - `hashes.json`: `9adec8cf88c786c0ab8b884bd8ed854cfada560ab44be21d9bbbcbdb46220a37`
- **Regression/static boundaries:** historical-generation tests passed (**24 passed**); v1/v2/v3 reward regressions passed (**49 passed**); targeted Ruff and format checks passed; `git diff --check` passed.

## Governance boundaries retained

The accepted evidence remains `candidate_only: true` and `owner_accepted: false` in immutable evidence. This closure does **not** authorize or establish K8/K32 probing, admission, packet eligibility or execution, provider/adjudicator calls, CUDA/ART runtime, rollout generation, RL/SFT training, SR6/SR7, final-holdout access, commit, or push.

`withdrawal_for_purchase|FinishWithRefusal` remains `NOT_ELIGIBLE_AS_MONOTONIC_LADDER`, independently of this accepted Reward-v3 ordering claim. Its L1/L2 ladder blocker is not removed.

## Complexity decision

The original state-equal/no-write terminal-action tie is a shared, high-likelihood correctness defect with material consequences for the reward signal. The retained deterministic terminal gate, exact config binding, immutable lineage, terminal provenance, replay validator, and focused durable tests are proportionate to that risk. The repair removed—not added—unjustified lifecycle complexity. No speculative runtime, admission, packet, provider, controller, or training abstraction is accepted or needed.
