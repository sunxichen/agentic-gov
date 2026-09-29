# Reward v3 SR5A standards closure review

## ACCEPT

The sole blocker from the initial standards and scientific reviews is closed. The stale, one-time pre-publication assertion and its now-unused `DEFAULT_EVIDENCE_DIR` import are absent from `tests/phase6/test_s4r2_sr5_reward_v3_sr5a.py`. This is the smallest sufficient repair: it restores repeatable post-publication validation without altering evaluator logic, published evidence, or adding speculative replacement coverage. The durable post-publication protections remain covered by the existing no-overwrite and read-only replay tests.

## Reproduced checks

- `uv run pytest -q tests/unit/test_reward_v3_terminal_gated_outcome.py tests/phase6/test_s4r2_sr5_reward_v3_sr5a.py`: **47 passed**.
- `uv run python -m phase6.s4r2_sr5_reward_v3_sr5a --validate-existing --evidence-dir phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence`: passed with `VALID_PERSISTED_REWARD_V3_SR5A_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED`; **240** unique pairs, all strictly ordered, **48** pairs in each required exact cell, historical bundle valid candidate-only.
- Direct historical `validate_persisted_bundle()` replay: `VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED`.
- Historical generation and reward-pipeline regressions: `37 passed`.
- Focused Ruff check and format check: passed. `git diff --check`: passed.

## Immutable-byte verification

The five published v3 artifact hashes still match the pinned post-publication values:

- `sr5a_v3_records.jsonl`: `8f24ff60875793ead98aa1ebceaa1f14071e6ed9d4f37d2757fb1eef844b25f0`
- `sr5a_v3_report.json`: `a8138323dcf024405e3733cf3f60230166a8237298d45fecb49555a5c6fd648a`
- `manifest.json`: `3ac05b6b0d820e4db9f1554a89744f939fdc0b18ebc698a0631075446ccd0568`
- `validation_report.json`: `aca200a42aeb4eef337b1d1eb07cc93584a09fcb14ed1b557c0977559ecb3528`
- `hashes.json`: `9adec8cf88c786c0ab8b884bd8ed854cfada560ab44be21d9bbbcbdb46220a37`

The four historical pinned inputs also still match exactly:

- `tasks.jsonl`: `7f1729863b7706558483d46b9d5e94b3a7f52267b5fdce15af9d488663747037`
- `request_freeze.json`: `c8245df8f3486e869a0563176e0381f885cbb1c29136d7ba9cd2ef686cd24c59`
- `generation_manifest.jsonl`: `76b617c8fe4c6422bb65bc1416a4f531f30b5927401bb800e3b0f0be794bf2ee`
- historical `sr5a_records.jsonl`: `c32a94f428bf23488e75ef0986e4a50e21507d15a518fc29c5923d2fbf8ab390`

The persisted validator also exact-matched the current evaluator/reward code identities, canonical v3 binding/config, frozen NLI identity, reconstructed episodes and rewards, report, and validation report. Therefore the test-only repair did not change any evidence-bound implementation byte.

## Standards and complexity assessment

No new standards blocker was found. The implementation remains appropriately bounded: its lineage, canonical-byte, immutable-identity, atomic-publication, and independent-authoritative-recomputation safeguards are warranted by the risk of false prospective reward evidence. It contains no speculative runtime, admission, packet, provider, CUDA, K8/K32, training, or holdout abstraction/path. Applying the handoff instruction to weight complexity against finding severity and likelihood: retain these necessary integrity safeguards; discard the stale pre-publication test because it imposed a recurring CI failure after its own authorized publication event.

This acceptance is limited to closing the focused-suite lifecycle blocker and confirming the deterministic evidence remains valid candidate-only evidence. It does not change `owner_accepted: false`, authorize K8/K32, admission, packets, training, providers, CUDA, runtime execution, SR6/SR7, or final-holdout access. The purchase-FWR monotonic-ladder disposition remains `NOT_ELIGIBLE_AS_MONOTONIC_LADDER`.
