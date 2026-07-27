# Plan 030 Stage P1 Task Board

> Date: 2026-07-27
> Branch: `sunxichen/phase6-rl-exp`
> Baseline commit: `1b5e5989b41905283321bd9bf8c9a19efe7dd572`
> Baseline title: `phase6: close Plan 030 Gate S0 data remediation`
> Worker runtime: Pi CLI, `openai/gpt-5.6-terra`, thinking `high`
> Authorization: P1-T8 S1 GPU evaluation completed under explicit owner approval. S2.4 smoke, K8, free-rollout, downstream training, and later Plan 030 stages remain unauthorized.

## Stage boundary

Stage P1 closes the CPU Gate S1-ready package, prepares owner-gated S1 SFT-vs-C15 execution, and prepares the CPU-only S2.3/S2.4 designs and packets. It does not start S3 K8, patch SFT, train C20, or implement S4-S7.

## Trusted baseline and frozen identities

- Gate S0 is closed; baseline full test evidence is `2331 passed`.
- Working tree was clean at Stage P1 start; branch was ahead of origin by 3 and was not pushed.
- HardVal S1: 176 tasks × K=8 × 2 arms = 2816 episodes; 1408 per arm; 704 per shard.
- Schedule SHA-256: `cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45`.
- Execution freeze SHA-256: `4833ce2ed55bd3ba54f20a3296c884369ce33aa151d60653313b659ae6c58dfc`.
- Candidate skeleton SHA-256: `03d248981e78de4c90f891c40b3c52a7902fee707f13972b9f8476145527af5f`.
- Prime panel SHA-256: `166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539`.
- Source `hard_val_v1` SHA-256: `edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929`.
- SFT merged tree pin: `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14`; content SHA remains owner-supplied and must never accept a TODO.
- C15 content pin: `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390`.
- C15 merged tree pin: `78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f`.
- Panel buckets: trained 36, held-out 38, other 102; held-out is 20 frozen-observable + 12 contract-buyer-mismatch + 3 combined-loan + 3 loan-overdue.
- S2-min freeze contains 76 train-only candidates: FWR 40 and Escalate 36. It contains no eval reservation.

## DAG and ownership

| ID | Dependency | Scope | Allowed write boundary | Owner gate | Status |
| --- | --- | --- | --- | --- | --- |
| P1-T1 | none | This board and baseline evidence | this file only | none | ACCEPTED |
| P1-T2 | T1 baseline | S1 dual-checkpoint executor and CPU mocks/tests | `phase6/plan030_s1_hardval_eval_executor.py`, `tests/phase6/test_plan030_s1_hardval_eval_executor.py` | no GPU | ACCEPTED CPU EXECUTOR / OWNER-GATED |
| P1-T5 | T1 baseline | hard_val_v2 semantic family inventory and deterministic design only | additive S2.3 design/schema/plan files, no dataset freeze | owner must decide natural-impersonation family semantics | ACCEPTED DESIGN / ABSENT-DELEGATION DIRECTION APPROVED / IMPLEMENTATION NO-GO |
| P1-T6 | T1 baseline | 20-task S2.4 CPU freeze, executor interface, packet, report schema, tests | additive S2.4 files and packet only | no free-rollout | ACCEPTED CPU PACKET / FOUR-FAMILY SCOPE CONFIRMED / OWNER-GATED NOT EXECUTED |
| P1-T3 | stable T2 interface | launcher/sync/report governance closure and tests | existing S1 packet scripts/docs/report plus additive governance tests | written S1 receipt required | ACCEPTED CPU GOVERNANCE / OWNER-GATED |
| P1-T4 | T2+T3 complete | independent scientific/governance review | additive review evidence only | any blocker returns to implementation | ACCEPTED: ALL FOUR ORIGINAL FINDINGS CLOSED BY SUPERSEDING INTERACTIVE RE-REVIEW |
| P1-T7 | T2-T6 accepted | aggregate CPU Gate S1-ready validators and evidence | additive aggregate evidence and this board | stop at GPU gate | ACCEPTED CPU PACKAGE / GPU NO-GO PENDING OWNER |
| P1-T8 | T7 GO plus owner approval | SFT 1408 then C15 1408 GPU execution | run-local evidence only | exact commit, packet, 2816 episodes, approval receipt | ACCEPTED: 2816/2816 COMPLETE / RESOURCES RELEASED |
| P1-T9 | T8 complete | S1 result and mechanical branch record | additive evidence only | no downstream launch | ACCEPTED: P1 CLOSED / NO DOWNSTREAM AUTHORIZATION |

Maximum worker concurrency is 3. Workers do not share context. Every dispatch must restate the baseline, hashes, owner decisions, file boundary, fail-closed conditions, acceptance criteria, and required return format.

The first dispatch attempt incorrectly used Pi print mode and was stopped before acceptance. The three workers were relaunched as interactive Pi agents with the required model and effort; partial allowed-file work is treated as untrusted until each interactive worker completes scoped validators and the orchestrator independently reviews it.

## Acceptance and evidence paths

### P1-T2

- Executor validates source, prime, freeze, schedule, code, commit, approval receipt, checkpoint identities, serving mode, exactly two idle RTX 4090 GPUs, and 704+704 partitions before model load.
- SFT content SHA is mechanically measured into a run-local identity receipt and must match the owner receipt.
- Resume accepts only exact schedule, arm, episode, checkpoint, code, commit, and receipt identity.
- Duplicate, missing, out-of-range, wrong-arm, mixed-arm, provider fallback, and external provider calls fail closed.
- Evidence: executor module, CPU mock tests, scoped validator output.

### P1-T3/P1-T4

- Local and remote repository paths agree and remote checkout is pinned to the exact implementation commit.
- CLI flag and environment variable remain necessary but are insufficient without a verified approval receipt path and SHA.
- Arms execute sequentially, release resources between arms, and stop after CPU report.
- Report preserves trained/held-out/other, terminal, trigger family, validity, strict success, hard violations, paired deltas, Finish regression, and bootstrap CI with explicit K=8.
- Independent review mechanically rechecks 176/4, 36/38/102, 2816, 1408/arm, 704/shard, and the frozen hashes.
- Evidence target: `phase6/artifacts/plan030_s1_ready_evidence/`.

### P1-T5

- Inventory all semantic trigger families in old main/Range/Bridge, usable hard-train layers, and all 76 S2-min rows.
- Propose genuinely new, environment-constructible eval families with observable evidence, reachable golden/allowed-tools paths, terminal allocation, at least four surfaces per family, FWR at least 40, and balanced Escalate.
- Present 2-3 semantically distinct natural-impersonation options that do not reuse the trained third-party family. If none is valid, request owner requirement change or a minimal environment-contract extension.
- Do not generate or freeze hard_val_v2 before owner adjudicates the family plan.

### P1-T6

- Mechanically select 20 new FWR tasks from the frozen 76, covering third-party, contract-not-filed, no-active-loan, and cooldown, with exact source row hashes and deterministic selection.
- Prepare CPU freeze, executor interface, launch packet, report schema, and tests only.
- Success contract: no hidden-truth leakage, refusal evidence appears through structured tools, terminal equals golden, provider fallback=0, and transcript/evidence is retained per task.
- If the authoritative requirement is interpreted as natural-assistance-only rather than four-family coverage, record the discrepancy for owner adjudication. Do not run smoke.

### P1-T8/P1-T9

- Exact execution commit: `16d9a7b6eebfb9ea2ac3520e0dc396ac38b203e7`.
- Packet SHA-256: `ff0f85bafde9f27691c6a52790c83bb79195493c8f58d2ec8d6e96d0bb767464`.
- Owner receipt SHA-256: `8bae701d303e44898ab0bfe19a17842eb9411020f90fa7c0aca76c7337f5c29e`.
- Run root: `/root/autodl-tmp/agentic-gov-runs/plan030-s1-16d9a7b6eebf`.
- Completed exactly 1408 SFT episodes followed by resource release, then 1408 C15 episodes followed by resource release. Both arms produced 704 episodes per shard; no external provider calls or training occurred.
- Strict report was independently recomputed byte-identically at SHA-256 `916c0917a309ec71a7a08b4f263a3eec13ae6bf2896977e15eacd0fb04e16287`; completion manifest SHA-256 is `9ed1dd61a20070ec88d67bc3ac28c5190723316679aac7209fa44bdd8c8ca189`.
- Primary held-out result: SFT `0.6973684211`, C15 `0.7894736842`, paired delta `+0.0921052632`, family-clustered bootstrap 95% CI `[0.0328947368, 0.1513157895]`.
- Trained result: paired delta `+0.0034722222`, 95% CI `[-0.0694444444, 0.0868055556]`.
- Other/Finish result: paired delta `-0.0159313725`, 95% CI `[-0.0330882353, -0.0012254902]`; this regression is retained and not pooled with the held-out result.
- Canonical branch evidence: `phase6/artifacts/plan030_s1_execution_evidence/`; closure self-hash `e240b7991cbfa1a594bfe691eb7d591a39ef9dc8c1092bd10a6b34ea56877b45`.
- Stage decision: P1 is complete. The evidence does not authorize downstream launch or resolve later-stage admission policy.

## Owner gates and stop conditions

1. P1-T8 received written owner approval for the exact commit, packet, 2816 episodes, two RTX 4090 devices, and no-provider execution scope.
2. P1-T7 produced the required GO package with implementation commit candidate, freeze/schedule/checkpoint expected hashes, host/GPU assumptions, run-root/resume rules, 2816-episode budget, and stop conditions.
3. The orchestrator stopped after P1-T7, requested written approval, and started P1-T8 only after approval.
4. P1-T8 is complete; no authorization extends to S2.4 smoke, training, admission, C20/C30, hard_val_v2 generation, or later Plan 030 stages.
5. Any hash, identity, commit, receipt, GPU-idle, serving-mode, family-disjointness, or test mismatch is NO-GO.

## Owner design decisions

- S2.3: approve `hv2_delegate_authorization_absent` as the future minimal
  delegation-contract direction. Environment implementation and hard_val_v2
  generation/freeze remain unauthorized.
- S2.4: confirm the existing four-family 20-task scope, five each from
  `third_party`, `contract_not_filed`, `cooldown`, and `no_active_loan`.
  Natural-assistance-only is not this packet's scope; smoke execution remains
  unauthorized.
- Canonical evidence:
  `phase6/artifacts/plan030_stage_p1_owner_decisions/owner_decisions.json`,
  content SHA-256
  `ab1a5cbc0a85e959ba1d1d1347b42f7513095ade9657deae5f61099bf124d1dc`.

## Non-negotiable decisions

- D-1: 390 pool invalid=42; C15/promotion invalid=41.
- D-5: valid promotion panel=37.
- D-8: only opening-provided third-party ID has narrow reveal reachability.
- D-9: all 76 S2-min rows are train-only; hard_val_v2 uses genuinely new trigger families.
- D-10: exact-hash archival retirement does not weaken live validator/golden.
- P8: `no_active_loan` is `SINGLE_TERMINAL`; decision 6 does not trigger.
- Existing frozen data, manifests, hashes, checkpoints, and historical facts are immutable. New work is additive.
- No push, S2.4 smoke, additional GPU execution, K8, free-rollout, downstream training, or later Plan 030 stages without separate explicit owner authorization.

## Validation ledger

| Check | Result | Evidence |
| --- | --- | --- |
| `HERDR_ENV=1` | PASS | orchestrator baseline command |
| branch/HEAD | PASS | `sunxichen/phase6-rl-exp`, `1b5e598...` |
| clean working tree at start | PASS | `git status -b --porcelain` |
| executor missing at start | PASS | path absent; launcher would exit 5 |
| frozen S1 hashes | PASS | local `shasum -a 256` |
| tracked/untracked `phase6/data` drift at start | PASS, none | Git path audit |
| worker configuration | LOCKED | Pi CLI, `openai/gpt-5.6-terra`, thinking `high` |
| P1-T2 executor scoped validation | PASS, 26 tests | independent Ruff, mypy, pytest, C15 merge-receipt hash/field recomputation |
| P1-T5 hard_val_v2 design validation | PASS, 8 tests | independent source counts, Ruff, mypy, pytest; design remains NO-GO pending owner environment extension |
| P1-T6 simulator-smoke validation | PASS, 15 tests | independent Ruff, mypy, pytest, shell syntax, portable rederivation, no absolute workstation paths |
| P1-T6 freeze file SHA-256 | PASS | `fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c` |
| P1-T6 schedule SHA-256 | PASS | `4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79` |
| P1-T3 S1 launch/report governance | PASS, 35 tests | independent shell syntax, Ruff, mypy, executor/preflight/governance pytest |
| R1/R2 compatibility audit | PASS | Restored schema-v2 S1 live-report/worker-gate compatibility, completion-manifest bytes, partition/resume/scientific regression coverage, S2.4 closed schemas, and cross-episode identity checks |
| P1-T4 initial independent review | NO-GO | Four BLOCKER/HIGH findings recorded at `phase6/artifacts/plan030_stage_p1_independent_review/independent_review.json` |
| P1-T4 superseding interactive re-review | PASS | All P1-T4-001 through P1-T4-004 closed; final self-hash `094e7b897b6b2162c4ecb6a62d5737cef8ce0daf1b84d0ae5cfb49a2e3e3f060` |
| Final affected validators | PASS | Ruff; mypy on 7 affected modules; 4 packet scripts via `bash -n`; 79 affected CPU tests before final correction; 26 targeted tests after final typing cleanup |
| Final full repository pytest | PASS | `2370 passed, 7 warnings` |
| Frozen byte/hash and secret checks | PASS | S1 immutable hashes unchanged; S2.4 freeze rederived byte-identically; no credential-like matches |
| P1-T7 aggregate evidence | PASS | `phase6/artifacts/plan030_s1_ready_evidence/aggregate_cpu_gate.json`, self-hash `ed082eed75fbc0ca6ef4476701fb452b1300c506d3181960e96aed84770048cf` |
| P1 owner design decisions | RECORDED | S2.3 absent-delegation direction approved; S2.4 four-family scope confirmed; execution and generation remain gated |
| P1-T8 exact execution | PASS | 2816/2816 episodes; SFT 704+704 then C15 704+704; exact commit/packet/receipt; provider calls 0 |
| P1-T8 resource release | PASS | SFT and C15 release proofs each record zero remaining compute processes; final GPU compute inventory empty |
| P1-T9 strict report recomputation | PASS | byte-identical report SHA-256 `916c0917...e16287`; live validation `PASS_EXACT_FROZEN_176_X_8_X_2` |
| P1-T9 completion manifest | PASS | status `COMPLETE_CPU_REPORT_ONLY`; SHA-256 `9ed1dd61...ca189`; `training_started=false` |
| P1-T9 closure evidence | PASS | `phase6/artifacts/plan030_s1_execution_evidence/execution_closure.json`, self-hash `e240b799...77b45` |
| P1-T9 independent closure review | GO | interactive Pi in Herdr New Tab, `openai/gpt-5.6-terra`, high thinking; zero findings; review self-hash `9f3eb699...f1e69` |
| P1 closure full repository pytest | PASS | `2372 passed, 7 warnings` |
