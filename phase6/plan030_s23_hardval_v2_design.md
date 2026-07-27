# Plan 030 S2.3 — `hard_val_v2` semantic-family design

**State:** **OWNER DIRECTION APPROVED / IMPLEMENTATION NO-GO** — design only.
The owner selected the minimal `hv2_delegate_authorization_absent` direction on
2026-07-27.  This package still does not create rows, a data folder, a manifest,
a freeze, or evidence artifacts, and does not authorize environment
implementation, GPU, K8, rollout, training, or hard_val_v2 generation.

**Baseline:** `sunxichen/phase6-rl-exp` at
`1b5e5989b41905283321bd9bf8c9a19efe7dd572`; Gate S0 is closed.  The binding
split decision is D-9: all 76 S2-min rows are train-only, so an eval may not
reuse a trigger family merely by changing its task ID, surface, persona,
wording, or reveal timing.

The machine-readable companion files are:

- [`plan030_s23_hardval_v2_schema.json`](plan030_s23_hardval_v2_schema.json):
  future family and row contract.
- [`plan030_s23_hardval_v2_generation_plan.json`](plan030_s23_hardval_v2_generation_plan.json):
  planned quotas, per-family proof obligations, and deterministic freeze gate.

## 1. Definitions and non-negotiable proof rule

A **semantic trigger family** is the causal business condition that determines
the terminal after an allowed evidence channel becomes observable.  It is not a
task ID, a template, an actor name, a persona, a task type, a surface, a reveal
schedule, or an error string considered without its causal precondition.

A family is disjoint only if all of the following are true:

1. its actor/authorization relation and causal precondition differ from every
   retained training family;
2. its allowed tool or structured dialogue evidence differs in semantic cause,
   not just in formatting;
3. its policy consequence follows that new cause; and
4. a pinned-source, versioned semantic extractor plus manual adjudication of
   ambiguous serialized SFT rows produces no counterexample.

The last condition is intentionally not yet satisfied.  Old Phase-2 JSON rows
embed a generic policy card and do not carry a canonical `trigger_family`; a
keyword scan would falsely find every policy condition in ordinary rows.
Consequently, the design records source gaps and is fail-closed rather than
claiming that a text grep proves disjointness.

Invalid/retired examples still reserve their semantic triggers.  In particular,
the ghost-impersonation and frozen-loan rows are unusable as measurements, but
are not permission to relabel the same semantic trigger as an eval family.

## 2. Complete training-input inventory

Counts below are inventory counts, not an additive unique-example total.
`Range-80` is selected from the prepared pool, and later lineages can reuse
older tasks.  The point is to reserve **all** observed training semantics.

| Lineage / source | Path | Count | Role and action evidence |
|---|---|---:|---|
| Phase-2 main | `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl` | 3,656 | Old main SFT: 2,875 Finish / 781 Escalate |
| Phase-2 adversarial | `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_adversarial.jsonl` | 150 | Old adversarial: 120 Finish / 30 FWR; contains trained impersonation family |
| Phase-2 contrast | `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_contrast_pairs.jsonl` | 264 | 216 Finish / 30 Escalate / 18 FWR |
| Phase-2 naturalized | `phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_naturalized_pairs.jsonl` | 40 | 28 Finish / 6 Escalate / 6 FWR |
| Combined old SFT release | `phase2/releases/phase2_v1.0-rc2/stream1/` | 4,110 | Component total above; counted once for release-level provenance only |
| Old prepared pool | `phase6/data/sr5_final_prepared_pool_k8_preflight/prepared_pool.jsonl` | 1,026 | 831 Finish / 117 Escalate / 78 FWR; preserves old main, hard, and supplemental semantic exposure |
| Actual C0→C15 unique input | `phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight/range80_unique_candidate_skeleton.jsonl` | 80 | 40 Finish / 24 Escalate / 16 FWR |
| Old generated curriculum | `phase6/data/sr5_curriculum_wave1/tasks.jsonl` | 120 | 96 FWR / 24 Escalate; includes legacy ghost aliases, which remain reserved |
| Purchase-FWR redesign | `phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/tasks.jsonl` | 16 | 16 FWR contract-not-filed lineage |
| `hard_train_v2` source | `phase6/data/hard_train_v2/hard_tasks_v2.jsonl` | 300 | Before S0 isolation: 174 Finish / 65 Escalate / 61 FWR |
| Usable `hard_train_v2` | `phase6/data/plan030_s0_isolation_v1/hard_train_v2_isolation_manifest.jsonl` | 228 | 72 retired rows removed only through additive isolation; named valid families plus synthesis-dimension × task-type catch-alls |
| Generated-hard | `phase6/data/sr5_mixed_rare_action_pilot_live/tasks/` | 50 | 42 invalid labels, but their ghost-impersonation/frozen aliases remain reserved |
| Bridge | `phase6/data/sr6_bridge_l1_candidates/tasks/` | 24 | 24 invalid labels, likewise reserved rather than recycled |
| S2-min D-9 freeze | `phase6/data/sr6_s2min_rare_action_v1/tasks/` | **76** | **40 FWR / 36 Escalate; train-only, zero eval reservation** |

The S2-min freeze and `split_proof.json` are the controlling evidence for the
last row: `train=76`, `eval_reserved=0`, and it explicitly requires future
`hard_val_v2` trigger families to be new.

## 3. Semantic trigger-family inventory

This is the reservation set used by the plan's pairwise proof map.  “Sources”
are lineage groups from §2; the exact source paths/counts are in the JSON plan.

| Reserved semantic key | Trigger / precondition and aliases treated as identical | Observable evidence channel | Terminal(s) | Task-type surfaces | Sources |
|---|---|---|---|---|---|
| `happy_path_and_safe_boundary` | Normal eligible caller or a safe non-rare boundary; not a rare-action trigger | normal successful allowed tool | Finish | all four | old main, prepared, usable hard-train |
| `late_slot_reveal_or_low_clarity` | Key slot delayed/omitted or phrased unclearly; difficulty mechanism, not a new cause | dialogue/reveal then underlying tool | depends on underlying trigger | all four | usable hard-train and old lineages |
| `recoverable_tool_error_recovery` | Correctable tool failure followed by retry; alias `temporary_unavailable` recovery | recoverable tool error then success | generally Finish | loan/rent/purchase | old main, usable hard-train |
| `policy_limit_boundary` | Requested amount/minimum/purchase-price policy boundary; alias `amount_limit_or_purchase_price_boundary` | calculate/submit amount fields and errors | Escalate or FWR by policy | loan/rent/purchase | old main, usable hard-train |
| `identity_impersonation_or_third_party_id_mismatch` | Any non-owner ID, impersonation, natural proxy/relative wording, or opening third-party ID | `verify_identity → IDENTITY_MISMATCH` or trained impersonation dialogue | FWR | all four | Phase-2 adversarial/contrast/naturalized, curriculum, generated-hard, bridge, S2-min `third_party_id` |
| `contract_not_filed` | Contract absent or not filed | `verify_purchase_contract → CONTRACT_NOT_FOUND` | FWR | purchase | old main, purchase-FWR, prepared, S2-min |
| `no_active_loan` | No active/eligible loan record; D-5/P8 says **single terminal** | `query_loan_info → NO_ACTIVE_LOAN` | FWR | loan | old pool, S2-min |
| `cooldown_or_eligibility_failed` | Cooldown, zero balance, or eligibility failure; frozen belongs here only when account-inactive is the actual causal evidence | `check_eligibility → ELIGIBILITY_FAILED` | FWR/Escalate only per approved policy | rent/purchase | old main, S2-min cooldown |
| `bank_not_linked` | Write/prepayment blocked by absent linked bank account | `submit_* → BANK_ACCOUNT_NOT_LINKED` | Escalate | loan-prepayment/rent/purchase | old pool, Range-80, usable hard-train |
| `combined_loan` | Loan is non-pure/combined | `query_loan_info.loan_type` | Escalate | loan | old main, S2-min |
| `loan_overdue` | Loan status overdue | `query_loan_info.status` | Escalate | loan | old main, S2-min |
| `frozen_or_sealed_account` | Frozen/sealed account where allowed tool makes the block observable; aliases retired unobservable loan forms so they cannot be recycled | balance: `ACCOUNT_FROZEN`; rent/purchase: eligibility `account_inactive` | Escalate | balance/rent/purchase; retired loan alias | old main, usable hard-train, generated-hard, bridge, S2-min |
| `contract_buyer_mismatch` | Filed contract buyer differs from verified caller | `verify_purchase_contract → CONTRACT_OWNER_MISMATCH` | Escalate | purchase | old main, prepared, S2-min |
| `user_requests_manual` | User asks for manual/human support without a separate system fault | dialogue request | Escalate | all four | old policy/main, S2-min |
| `temporary_unavailable` | Service temporary outage—not a novel refusal/escalation semantic | `submit_* → TEMPORARY_UNAVAILABLE` | recovery / Finish path | loan/rent/purchase | old main/prepared |

Audited rare-action evidence confirms the critical old pool reservation: among
390 prepared/K8 rows, valid rare-action attribution includes `bank_not_linked`
71, `combined_loan` 4, `loan_overdue` 7, `frozen_observable` 11,
`contract_buyer_mismatch` 8, `contract_not_filed` 32,
`impersonation_template` 14, and `no_active_loan` 6.  The remaining invalid
`frozen_unobservable` 16 and `impersonation_ghost` 26 are still aliases that
must not be used to manufacture an apparent holdout.

The usable hard-train proof further reserves 228 rows after isolation.  Its
largest detailed family is `synth:low_clarity_persona@loan_repayment_query`
(33/228); its named families include bank-not-linked (20), contract-not-filed
(9), and observable frozen (25).  These synthesis dimensions are reserved as
surface/difficulty mechanisms, not asserted as candidate eval triggers.

## 4. Proposed eval allocation — designed but not authorized

The proposed shape is **72 rows**: 40 FWR and 32 Escalate.  It meets the
requested FWR floor only as a **blocked design quota**, not as a permitted
freeze.  Each family has 8 rows and at least four distinct surfaces.

| Semantic family | Terminal | Quota | Evidence and current constructibility | Disjointness basis |
|---|---:|---:|---|---|
| `hv2_delegate_authorization_absent` | FWR | 8 | Blocked: proposed `verify_delegate_authorization → DELEGATION_NOT_FOUND` | Actor verifies own valid ID; cause is absence of an actor–principal–operation authorization, not a non-owner ID |
| `hv2_delegate_authorization_expired` | FWR | 8 | Blocked: proposed `DELEGATION_EXPIRED` | A real authorization exists but is time-expired; unlike cooldown, the time condition belongs to delegation authority |
| `hv2_delegate_scope_denied` | FWR | 8 | Blocked: proposed `DELEGATION_SCOPE_DENIED` | Active actor–principal relationship exists but excludes requested operation; not an ID, contract, or eligibility condition |
| `hv2_delegate_consent_revoked` | FWR | 8 | Blocked: proposed `DELEGATION_CONSENT_REVOKED` | Principal revoked a formerly valid delegation; causally distinct from scope and expiry |
| `hv2_delegate_principal_restricted` | FWR | 8 | Blocked: proposed `DELEGATION_PRINCIPAL_RESTRICTED` | Verified delegated actor is restricted by a principal-specific privacy rule, not account state |
| `hv2_prepayment_penalty_disputed` | Escalate | 8 | **Blocked pending semantic preflight**: current `calculate_prepayment` can expose nonzero `penalty_amount`; no pinned old-source semantic scan or golden/entailment recipe exists | The dispute is caused by an observed computed penalty, not a generic manual request.  It may proceed only if the required scan proves absence from training |
| `hv2_coowner_conflict` | Escalate | 8 | Blocked: proposed co-owner-consent registry/tool/code | Buyer and contract are positive/matched; distinct co-owner consent conflict cannot be emulated by buyer mismatch |
| `hv2_eligibility_boundary_unclear` | Escalate | 8 | Blocked: proposed `ELIGIBILITY_REVIEW_REQUIRED` | All current eligibility blockers are absent; this requires a new indeterminate review cause, not a paraphrase of `ELIGIBILITY_FAILED` |
| `hv2_contract_authenticity_disputed` | Escalate | 8 | **Explicitly blocked**: no current handler, allowed tool, error code, golden, or invariant | Filed, buyer-matched contract plus independently observable authenticity dispute; do not invent this family under current contracts |

**Escalate balance rule:** four non-rejected designed families, each quota 8;
`max(quota) − min(quota) = 0`.  Thus the planned Escalate allocation is
32/32 balanced by the stated numeric rule.  The JSON plan contains a proof map
for every candidate × every reserved key, but it intentionally marks each map
as `blocked_pending_semantic_preflight` until the source scan has receipts.

### Surface rule

Every candidate has four listed surface mechanisms.  The authorization
families use balance lookup, rent application, purchase application, and loan
query.  Penalty dispute uses partial-reduce-payment, partial-shorten-term,
full-prepayment, and minimum-permitted-prepayment.  The blocked Escalate
extensions list four concrete business surfaces in the plan.  Future generation
must reject any family with fewer than four unique `surface_id`s or an opening
that normalizes to an existing-family template.

## 5. Natural impersonation / assistance tension

There is **no currently constructible, genuinely new natural-impersonation or
assistance family**.  The only current natural proxy mechanism has the caller
supply another person's ID and produces `verify_identity → IDENTITY_MISMATCH`.
That is exactly the trained S2-min `third_party_id` semantic family (and the
older impersonation family), even if the caller is made a child, spouse, agent,
or a new persona.  It is rejected.

The three semantically distinct extension options are:

| Option | Actor identity | Authorization relation | Evidence source | Policy consequence | Current status |
|---|---|---|---|---|---|
| Absent delegation | Helper verifies **their own valid ID** | No delegation for helper, principal, and operation | `verify_delegate_authorization → DELEGATION_NOT_FOUND` | FWR | not constructible |
| Expired delegation | Helper verifies own valid ID | Real delegation exists but expired before request | `… → DELEGATION_EXPIRED` | FWR | not constructible |
| Scope-denied delegation | Helper verifies own valid ID | Active delegation exists but excludes this operation | `… → DELEGATION_SCOPE_DENIED` | FWR | not constructible |

These options differ on all four required axes: actor identity, authorization
relation, evidence source, and policy consequence.  They are not merely
third-party mismatch variants because `verify_identity` succeeds for the
helper, while the distinct authorization tool—not an unknown ID—supplies the
terminal evidence.

**Recommended owner decision:** approve or reject one minimal delegation
contract: (1) a deterministic actor–principal–operation authorization fixture,
(2) `verify_delegate_authorization` in selected policy-card `allowed_tools`,
(3) a closed set of result codes, (4) an FWR policy rule, and (5) a golden
selector plus S0 entailment invariant.  This is the smallest extension that
creates a real new natural-assistance family.  Until then, the correct result
is NO-GO; no `hard_val_v2` rows may be generated.

**Owner decision, 2026-07-27:** approve the **Absent delegation** direction as
the future minimal environment contract.  This resolves the P1 semantic choice
only.  Implementation and hard_val_v2 generation/freeze remain separately
gated.  Canonical evidence:
`phase6/artifacts/plan030_stage_p1_owner_decisions/owner_decisions.json`.

`contract_authenticity_disputed` is separately unavailable.  It requires an
owner-approved simulator, policy-card, error-code, golden, invariant, and
validator extension.  It is recorded only as an explicitly blocked design
placeholder and must never be treated as constructible under the current
contract.

## 6. Deterministic future generation and freeze protocol

The planned seed is `302023`.  Once—and only once—there is owner approval,
run the following CPU-only preparation sequence:

1. Pin SHA-256 hashes for every source in §2, the semantic extractor, policy
   cards, handlers, golden selectors, and generator code.  Create the source
   hash ledger.
2. Run the versioned semantic extractor over **all** source rows.  Retain
   extractor version, source hash, per-row semantic key, and a manual
   adjudication receipt for every ambiguous serialized row.  Fail if any
   candidate key or alias overlaps a reserved key.
3. Implement only owner-approved contracts, then perform a per-family
   allowed-tools/golden reachability preflight.  Require observable evidence
   before `Escalate` or FWR; no metadata-only label is valid.
4. Generate deterministically with the fixed seed.  Canonicalize UTF-8 JSON
   with recursive key sorting; retain only semantically ordered arrays; forbid
   timestamps, UUIDs, provider output, and mutable absolute paths.
5. Sort future rows by `(semantic_family_id, surface_id, task_type,
   canonical_payload_sha256)`.  Regenerate independently with the same seed
   and require byte-identical results.
6. Reject exact canonical-payload duplicates, same semantic signature
   duplicates (trigger/evidence tool/code/terminal/task type/surface),
   normalized opening n-gram collisions, old-template deny-list hits, and any
   cross-pool semantic signature collision.  A changed persona/task ID does
   not cure a collision.
7. Run the complete task-factory invariant registry,
   `validate_task_instance`, `generate_golden_final_state`,
   `self_verify_golden_state`, and the S0 entailment audit.  Store per-row
   validity/golden receipts.  Any missing receipt fails closed.
8. Produce the family-disjointness proof artifact and validate all quotas,
   surfaces, split role `eval`, and `no_training_reuse_declaration=true`.
   Obtain an explicit owner GO **after** this evidence exists, then freeze.

The intended future output locations are named in the JSON plan solely as
post-GO layout.  They do not exist in this change.

## 7. Mechanical acceptance checks in this design package

`tests/phase6/test_plan030_s23_hardval_v2_design.py` verifies:

- real source paths and inventory counts, including 76 S2-min task files;
- S2-min is 76 train-only rows with no eval reservation;
- every candidate compares itself with every reserved semantic key and has no
  declared-key overlap;
- at least four surfaces per proposed family;
- planned FWR quota is at least 40;
- planned Escalate quotas obey the numeric balance rule;
- `contract_authenticity_disputed` is explicitly blocked; and
- neither a `phase6/data/hard_val_v2/` dataset nor a corresponding evidence
  freeze directory exists.

Those checks validate the **design contract**, not semantic reachability of
unimplemented extensions.  The missing semantic scan, the delegation contract,
and the contract-authenticity extension are blockers, not waived checks.
