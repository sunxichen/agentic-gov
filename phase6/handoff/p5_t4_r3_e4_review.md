# P5-T4 R3 — E4 train packet + 400-look packet review (CPU)

**Reviewer:** independent (brief `p5_t4_brief_r3_e4.md`). Read-only review: no implementation edits, no commits, CPU only.
**Tree reviewed:** main tree `/Users/sunxichen/Projects/agentic-gov` @ HEAD `93710836d0077bf66277550b0766461ae1317604` (merged working-tree state of W14 E4 + W15 400-look lanes).

**Worker reports read in full:** `phase6/handoff/p5_t4_w14_e4_receipt_report.md` and `phase6/handoff/p5_t4_w15_look400_report.md` (both STATUS: PASS). Field claims in both reports were re-verified against the merged files, not just the report tails.

**Authority cross-checked:** `p5_t4_brief_w14_e4.md`, `p5_t4_brief_w15_look400.md`, `p5_t4_handoff_e3_look300_complete_to_e4_20260817.md`, plus E3 sources (`phase_e3.py`, `launch_p5_t4_phase_e3.sh`, E3 tests, signed E3 receipts).

---

## 1. Hard points — verification results

| # | Hard point | Verdict | Evidence (independently re-checked) |
|---|---|---|---|
| 1 | Lifetime `TRAIN_STEPS=400`; range 301–400 only; resume ART 0300, not dense | ✅ | `PHASE_E4_ART_TRAIN_STEPS=400`, `FIRST/LAST=301/400` in `phase_e4.py`; `print-env` exports `TRAIN_STEPS='400'`; meta `resume_from=ART_0300`, `prior_phase=E3`; receipt `training_continuation_constraints` forbids `train_from_dense_164313fe` and requires resume of weights+optimizer+LR+RNG+sampler/ledger on run root `2e3d16996f38-…` |
| 2 | `HANG_DUMP_SECS=0` in print-env + fail-closed after sourcing | ✅ | `print-env` emits `export HANG_DUMP_SECS='0'`; launcher L1 refuses without owner approval; after sourcing, `[[ "${HANG_DUMP_SECS:-}" != "0" ]] && refuse` (line 193–194) |
| 3 | No auto look / auto E5 / `r3_r4_jra_clean=true` | ✅ | `ops_sop.stop_at_400` = hard stop, "do NOT auto-start the look"; `not_authorized` includes `auto_launch_look_step400_from_train_receipt`, `auto_start_e5`; grep for `jra_clean=true` finds only the `write_r3_r4_jra_clean_true_without_jra_reattest=false` key in both receipts and a `False` assertion in a test |
| 4 | No E3 "re-evaluate futility at 300" copy; futility only at 200 | ✅ | `futility_at_300=false` + note "E3 receipt's stale 're-evaluate at 300' language is NOT copied forward"; `futility_at_400=false`; look_binding futility `evaluated_at_step=200`, `applies=true`, `fires=false`, "no 300/400 futility gate is invented" |
| 5 | `r3_r4_at_400=true` obligation; neither receipt emits R3/R4 | ✅ | Train receipt `r3_r4_at_300=false`, `r3_r4_at_400=true`, `not_authorized` includes `backfill_r3_r4_at_300`; look receipt `r3_r4_at_400=true` with `r3_r4_executed_by_this_receipt=false`, `not_authorized` includes emitting R3/R4 review |
| 6 | No hour / DeepSeek / RMB caps (must be null, not 10000/10) | ✅ | Train receipt: `budget.adjudicator.ceiling_live_calls=null`, `ceiling_rmb=null`, `wall_clock.hardcoded_train_hours=null`, `hardcoded_look_hours=null`, both `owner_decision=NO_HOUR_CAP_NO_DEEPSEEK_CAP`, note explicitly says "Do not copy E2/E3 ceiling_live_calls=10000 / ceiling_rmb=10" and keeps Rule 5 observable only. Look receipt: all three budget cap fields `null` with same owner_decision |
| 7 | DRAFT: `execution_authorized=false`, `owner_signature=NOT_PRESENT_NOT_FORGED` | ✅ | Both receipts: `status=DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`, `execution_authorized: False`, `owner_signature: NOT_PRESENT_NOT_FORGED`; `host.hostname=TO_BE_VERIFIED_AT_POWER_ON`; sidecar shas match file shas (`f6d308a2…`, `3e9e001b…`) |
| 8 | 0400 tree hash must be to-be-measured placeholder, not 0300's | ✅ | Look receipt `identities.source_adapter_0400_tree_sha256` / `dense_0400_tree_sha256` = `TO_BE_MEASURED_AFTER_E4_TRAIN`; 0300 hashes (`dffb111d…`, `164313fe…`) only under `_historical` labels; topology `missing_0400_dense_fallback=NO_FALLBACK_TO_CKPT720_ALLOWED`; `e4_train_receipt_sha256=PENDING_E4_SIGNED_RECEIPT` (not forged) |
| 9 | E3 behavior unchanged; old tests still green | ✅ | E3 tests green (below); diffs of `train_grpo.py`/`minloop_launcher.py`/`preflight.py`/`sync_and_preflight.sh` are additive only — the only `-` lines are single-line mode-set literals reformatted to multi-line sets that include `t4_phase_e4`; `phase_look.py`/`look_dual.py` diffs only extend arms/choices/error text/look_flag, no 200/300 default changed |
| 10 | Rule 2: `executed_module_digests` pending in DRAFT | ✅ | Both receipts use `PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING` / `PENDING_E4_SIGNED_RECEIPT`; regenerated `executed_module_manifest.json` includes both E4 files |

Additional spot-checks passed: E4 manifest build sha `e75df8da0214f7718ebd7b4f4982eb8e073e86cffa0ba93560401523f4ba2860` matches the pinned `PHASE_E4_MANIFEST_SHA256` and `EXACT_CANDIDATE_MANIFEST_SHA256` in print-env; `load-check` → PASS; launcher L2 rejects the unsigned E4 DRAFT (`NOT_AUTHORIZED: receipt does not authorize E4 steps 301-400`, because it requires `execution_authorized is True`); 400-look launcher dry-run prints `look_step400=1 (receipt-bound) t5_holdout=0 holdout_access=0 no_step300_flag_required no_training_false_required`, preflight PASS, `0 CUDA`, `dry_run=1 execute=0`; 400-look launcher has no 200/300 usage residue (grep clean); `bash -n` OK on all three shell scripts; both DRAFT receipts' not_authorized lists cover the brief minima (20 and 10 items).

---

## 2. Tests re-run (reviewer, on merged main tree)

```
$ env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_e4.py tests/unit/test_plan030_p5_t4_phase_e3.py -q
16 passed in 1.84s        # 8 E4 + 8 E3 — E3 untouched and green
```

```
$ env -u PYTHONPATH uv run pytest tests/unit/test_plan030_p5_t4_phase_look_400.py tests/unit/test_plan030_p5_t4_look_dual.py -q
50 passed in 2.56s        # 13 new 400 + 37 existing dual — 200/300 look paths unchanged
```

Matches the worker-reported results exactly.

---

## 3. Findings

### Blocker

None.

### Should-fix

None. Both packets are spec-complete and fail-closed at every gate the brief required.

### Nit

1. **Look-400 launcher L2 accepts an unsigned DRAFT for dry-run** (`launch_p5_t4_phase_look_400.sh` checks `look_step400` etc. but not `execution_authorized`; the brief explicitly spec'd "draft or signed", and the W15 test suite requires DRAFT preflight PASS). The E4 *train* launcher, by contrast, rejects the DRAFT at L2. This asymmetry is per-spec and safe (the look execute path is gated at L3 by `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`, which the orchestrator must only export after the signed non-draft receipt exists). Flagged only so the signing-time checklist does not accidentally run the look `--execute` before signature.
2. **Report/file cosmetic drift:** W14 report says `not_authorized` has 17 items; the merged JSON has 20 (a superset — fine). W14 report §4 lists `gates_unchanged_after_look300=true`; in the file it lives under `look_binding.gate_status_0300` (value `true`, confirmed). No content discrepancy.
3. **Pinned-manifest hygiene:** `PHASE_E4_MANIFEST_SHA256` is a real pinned hash (verified against an independent build), not `"0"*64` — no issue, noted as confirmed since the brief called it out.

---

## 4. Verdict

Both packets implement exactly the additive E3/look-300 copies the briefs requested: new E4 adapter (301–400, TRAIN_STEPS=400, resume ART 0300, HANG_DUMP_SECS=0), new E4 launcher (fail-closed L1/L2/L3, resume gate [300,400), summary.e4 protection, `39d364ef3412` env candidate, vllm venv PATH), additive `t4_phase_e4` wiring, unsigned E4 train DRAFT receipt with all boundary/futility/budget fields per the Owner 2026-08-17 pins (all caps null), 400-look additive pins + launcher + unsigned look DRAFT receipt with `TO_BE_MEASURED_AFTER_E4_TRAIN` placeholders. No over-design: no shared base class, no N-wave framework, no invented caps or replacement integers. No red-line violations found; no implementation files were touched during this review.

**APPROVE_WITH_NITS**

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov/phase6/handoff/p5_t4_r3_e4_review.md
STATUS: APPROVE_WITH_NITS
