# W7 report — P5-T4 E2 continuation receipt DRAFT (CPU only)

**Worker:** W7
**Worktree:** `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w7-e2-receipt`
**Local branch:** `p5-t4-w7-e2-receipt` @ `39cdf453787a2819345d975aee9bc19cc1c4742a` (HEAD, matches brief pin)
**Brief:** `phase6/handoff/p5_t4_brief_w7_e2_receipt.md`
**Date (UTC):** 2026-08-14
**Scope executed:** CPU only. No GPU, no power-on, no SSH, no provider, no training, no eval, no commit, no push.

## 1. Deliverables

| File | SHA-256 (file bytes) | Status |
|---|---|---|
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.DRAFT.json` | `4770ee4cfd887fa73449fcf32bd2aae653503edbd1742cd34c51325f28c789cf` | written, validated |
| `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.DRAFT.json.sha256` | — | written (sidecar) |
| `phase6/handoff/p5_t4_step200_attribution_sidecar_spec.md` | — | written (spec only) |
| `phase6/handoff/p5_t4_w7_e2_receipt_report.md` | — | this file |

`SIDECAR_SPEC: DONE` (spec-only at `phase6/handoff/p5_t4_step200_attribution_sidecar_spec.md`; deliberately not implemented).

## 2. Acceptance checklist (brief §6)

| # | Criterion | Result |
|---|---|---|
| 1 | DRAFT JSON valid, `sort_keys` / stable diff | ✅ valid; `roundtrip(sort_keys=True, indent=2)` byte-identical |
| 2 | `execution_authorized` is not true | ✅ `false`; `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`; `owner_signature=NOT_PRESENT_NOT_FORGED` |
| 3 | Required authorization boundaries present, correct direction | ✅ 15/15 (`REQUIRED_BOUNDARIES_OK=True`, see §4) |
| 4 | Binding-table shas recomputed against disk (`shasum -a 256`) | ✅ see §5 |
| 5 | Field mapping table brief → JSON path | ✅ see §3 |
| 6 | No launch script; draft not wired into `launch_p5_t4.sh` | ✅ launch scripts untouched (git status shows no modification); no new `.py` anywhere |

## 3. Field mapping table (brief requirement → DRAFT JSON path)

| Brief item | JSON path in `owner_phase_e2_wave_receipt.DRAFT.json` |
|---|---|
| document_type `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E2_WAVE_RECEIPT_DRAFT` | `document_type` |
| status `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED` | `status` |
| `execution_authorized: false` | `execution_authorized` |
| `owner_signature: NOT_PRESENT_NOT_FORGED` | `owner_signature` |
| HEAD `39cdf453787a2819345d975aee9bc19cc1c4742a` | `implementation_base_commit` |
| branch `sunxichen/phase6-rl-exp` | `identities.branch` |
| E1 run root `2e3d16996f38-20260812T161331Z` | `identities.e1_run`, `training_continuation_constraints.run_root` |
| E1 receipt `2e3d1699…` | `identities.e1_receipt` |
| ART 0100 adapter tree `419908fe…` | `identities.source_adapter_0100_tree_sha256` |
| ART 0100 path (lineage `source_adapter_path`) | `identities.source_adapter_0100_path` |
| base ckpt720 tree `259e038a…` | `identities.base_ckpt720_tree_sha256` |
| 0100 dense (eval derivative only) `1190ed48…` | `identities.dense_derivative_tree_sha256`, `identities.dense_derivative_only` |
| membership tasks sha `8fbc21c1…` | `identities.membership_tasks_sha256` |
| reward binding `sr5-final-prepared-pool-k8-v3-r1` | `identities.reward_binding_id` |
| reward config sha `5482babb…` | `identities.reward_config_sha256` |
| look freeze sha `59c08f96…` | `identities.look_freeze_self_sha256`, `identities.look_freeze_id` |
| look analysis sha `fef7956d…` | `identities.look_step100_analysis_sha256`, `look_binding` (bound via analysis) |
| look file sha `e9d85702…` | `identities.look_step100_file_sha256` |
| lineage file sha `1f8d4649…` | `identities.look_step100_lineage_sha256` |
| packet_id `plan030_p5_t4_gpu_e_request_packet_v1` | `packet_id` |
| packet_self_sha256 `ec9342e4…` | `packet_self_sha256` |
| Science state (p_baseline/candidate/Δ, U99, R2, futility, 0100 ineligible) | `look_binding.*` (descriptive; `this_is_descriptive_not_t5_verdict=true`) |
| “看完 100 后没有改门” | `look_binding.gate_status_0100.gates_unchanged_after_look100=true` |
| Fuse semantics re-authorized by name | `fuse_authorized_semantics` (env values + `A_CLASS_QUALITY_CONTRACT.consecutive_train_breach` reference) |
| E2 train rollouts 6400 (100×8×K8) | `authorization_boundaries.phase_E2_episodes=6400`, `budget.train_rollouts=6400` |
| Replacement reserve (frozen packet/DAPO line) | `budget.replacement_reserve` (rollouts=1600, contract ref; wave scope `NEEDS_ORCHESTRATOR`) |
| step-200 look 4800 ep (300-dev×K8×2) | `budget.step200_look_episodes=4800` (+ note: same freeze/seeds) |
| R3 @ 200 (192), R4 @ 200 (192) | `budget.r3_at_200_trajectories=192`, `budget.r4_at_200_trajectories=192`, `obligations_at_200` |
| T5/holdout 0; `HOLDOUT_ACCESS_IN_T4=false` | `budget.t5_holdout=0`, `budget.holdout_access_in_t4=false`, `authorization_boundaries.{t5_holdout,holdout_access}=false` |
| 调停/墙钟 ceiling + smoke recalibration (Rule 5) | `budget.adjudicator`, `budget.wall_clock` |
| Resume ART 0100 train state; forbid dense merge | `training_continuation_constraints` (+ `authorization_boundaries.train_from_dense_merge=false`) |
| Topology (train E2 ART dedicated; look@200 eval dedicated) | `topology.train_e2`, `topology.look_200` |
| 200 obligations (look, futility gate, R3/R4, selector floor, R2 first-red rule) | `obligations_at_200` |
| not_authorized list (T5, holdout, 201+, dense train, change gates, 0100→T5, launch under draft, …) | `not_authorized` |
| executed_module_digests pending | `executed_module_digests=PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING` |
| 0100 must not enter T5 selector | `authorization_boundaries.promote_0100_to_t5=false`, `obligations_at_200.selector_first_enable` |
| ckpt 0059/0060 main look | `authorization_boundaries.ckpt_0059_0060_main_look=false` |

## 4. Authorization boundaries in the DRAFT (validation result)

All 15 required entries present with correct direction (`REQUIRED_BOUNDARIES_OK=True`):
`phase_E2=true`, `steps_101_200=true`, `phase_E2_and_beyond=false`, `steps_201_plus=false`,
`training=true` (only 101–200), `cuda=true` (effective only after signature — the block carries an explicit
note that no boundary is executable while status is DRAFT), `t5_holdout=false`, `holdout_access=false`,
`train_from_dense_merge=false`, `promote_0100_to_t5=false`, `change_frozen_gates_after_look100=false`,
`look_step200=true` (E2-window obligation, not now), `r3_r4_at_200=true`, `futility_at_200=true`,
`ckpt_0059_0060_main_look=false`.
Extras mirroring the E1 wave schema: `phase_E2_episodes=6400`, `phase_E2_train_steps=100`,
`phase_E2_groups_per_step=8`, `phase_E2_k=8`, `provider_generation=false`, `probe_episodes_beyond_6400=false`,
`art_dedicated_topology=true`, `art_rollout_weights_mode="merged"`.

## 5. SHA recomputation against disk (brief §2 binding table → `shasum -a 256`)

| Pin | Expected | Recomputed on disk | Match |
|---|---|---|---|
| membership tasks (`phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl`) | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` | same | ✅ |
| look file (`…/look_step100_live/looks/look_step100.jsonl`) | `e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86` | same | ✅ |
| look analysis (`…/analysis/analysis.json`) | `fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469` | same | ✅ |
| lineage (`…/0100_lineage.json`) | `1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1` | same | ✅ |
| E1 wave receipt (`owner_phase_e1_wave_receipt.json`) | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` | same (run root `2e3d16996f38-…` is named after it) | ✅ |
| E1 look receipt (`owner_phase_e1_look_step100_receipt.json`) | `f2a05dcd…` (handoff) | `f2a05dcdd60910bc77739efdf028848f9ba910f76b77250b715458bff7dae5c1` | ✅ |
| raw episodes ckpt720 / 0100 | `ec3a6746…` / `bffc0b6a…` | same | ✅ |
| look freeze (`phase6/data/plan030_p5_t4_look_v1/freeze.json`) | `59c08f96…` | embedded `self_sha256=59c08f96…` recomputed from canonical body (trailing-newline form, as `plan030_p5_t4_look_freeze.py` does) — ✅; note: raw file bytes sha is `138a6055…` (different by design; the receipt convention binds the embedded self_sha256, same as step-100 look receipt `freeze_self_sha256`) | ✅ |
| packet (`phase6/data/plan030_p5_t4_packet_v1/request_packet.json`) | `ec9342e4…` (packet_self_sha256) | embedded `self_sha256=ec9342e4…` ✅; raw bytes = `f6122fde…` (matches look receipt `packet_file_sha256`) | ✅ |
| reward config `5482babb…` | pinned | embedded as `config_sha256`/`canonical_config_sha256` in `phase6/data/sr5_final_prepared_pool_k8_preflight/reward_v3_k8_execution_freeze.json` and `contract.json` `scientific_pins.reward_config_sha256` — ✅; the raw config payload file is not in this worktree (host-side artifact), consistent with prior receipts, which also pin the hash only | ✅ (pin) |
| contract (`phase6/data/plan030_p5_t4_contract_v1/contract.json`) | `a3343a6d…` (self) | embedded `self_sha256=a3343a6d…`; matches `hashes.json`/`contract_freeze_summary.json` | ✅ (reference) |
| ART 0100 adapter tree `419908fe…` / base ckpt720 `259e038a…` / dense `1190ed48…` | from lineage | carried inside `0100_lineage.json` (file bytes verified `1f8d4649…`); tree hashes were host-measured at look time and are not re-measurable locally (host off). Bound via the verified lineage file sha. | ✅ (bound via lineage) |

No pin mismatch was found; per brief §7 (red line), none was papered over.

## 6. Open issues / NEEDS_ORCHESTRATOR

1. **Replacement reserve wave scope.** Contract/packet give an exact integer
   `replacement_reserve_rollouts=1600` for the full 500-step base (`DAPO_CONTRACT` /
   packet `train_shape`). Whether E2 (101–200) draws against that shared reserve or needs
   a per-wave line is not pinned anywhere → recorded as `budget.replacement_reserve.wave_scope:
   NEEDS_ORCHESTRATOR`. No fabricated number was invented.
2. **E2 train-window wall ceiling.** E1 wave receipt recorded no wall ceiling; the only
   recorded ceiling is the step-100 look window (6 h / 4800 ep). E2 = train 6400 rollouts +
   look 4800 + R3/R4 384 + smoke; `budget.wall_clock` states smoke must recalibrate and
   launch must be refused if the projection does not fit (Rule 5). Exact train-window
   ceiling → NEEDS_ORCHESTRATOR. This draft claims no measurement.
3. **`executed_module_digests`** = `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`; orchestrator
   fills at signing per Rule 2 (draft does not pretend to freeze the to-be-launched modules).
4. **Atomic-hash bookkeeping gap (known).** Step-100 look row `atomic_hash_bound=false` while
   lineage = true. Recorded in `look_binding.atomic_hash_bookkeeping_note`; the wiring fix
   belongs to the pre-200 CPU work (out of scope here; look artifacts untouched).
5. **Lineage `merge_api` stale string.** `0100_lineage.json` still carries
   `fake_merge_dense (CPU lineage smoke…)` while `merge.log` shows a real merge. Recorded in
   the handoff and reflected via `look_binding`; fixing the string is pre-200 CPU work, not
   this brief (no look artifacts were modified).
6. **`owner_decision_id`** carries a `-DRAFT` suffix (`…101-200-20260814-DRAFT`); final ID is
   assigned at signing.

## 7. What this worker did NOT do (red lines honored)

- No signature, no forged `owner_signature` (`NOT_PRESENT_NOT_FORGED`), draft never marked AUTHORIZED.
- No power-on, no SSH, no training, no eval, no provider call, no holdout access.
- No gate change, no rerun of the 44 flagged episodes, `+17.8pp` not written as D-P5-2.
- No commit / push. No `.py` written or modified. No look/lineage/contract/monitor/task-board file touched.
- `launch_p5_t4.sh` and all launchers untouched; draft not wired to any launcher.

## 8. Final status

All acceptance items pass. DRAFT receipt is the new-owner authorization document for E2
(steps 101–200 only) **pending owner signature**; it binds the step-100 look outcome
(`+17.8pp`, R2 clean, futility N/A, 0100 `PROMOTION_INELIGIBLE`, gates unchanged), the
fuse semantics re-authorized by name, resume of ART 0100 training state (never dense), the
separated budgets (6400 train / 4800 look / 192+192 R3/R4 / 0 holdout), the 200 obligations
(look + futility owner gate + R3 + R4 + selector floor), and both topologies.

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w7-e2-receipt/phase6/handoff/p5_t4_w7_e2_receipt_report.md
STATUS: PASS
