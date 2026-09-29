# P5-T4 W6 report — lineage `merge_api` producer + additive attestation (CPU only)

Worker: W6 · worktree: `/Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w6-merge-api`
Branch: `p5-t4-w6-merge-api` · HEAD: `39cdf453787a2819345d975aee9bc19cc1c4742a`
Brief: `phase6/handoff/p5_t4_brief_w6_merge_api.md`
Executed: CPU only. No commit, no push, no SSH, no CUDA, no provider call, no 4B load, no eval, no train.

## 1. Producer fix — `merge_api` now describes the hook that actually ran

File: `phase6/plan030_p5_t4_look_serve.py` (only this file changed in `phase6/`).

### What changed

1. Added two module constants next to `FAKE_DENSE_MARKER`:
   - `FAKE_MERGE_API = "fake_merge_dense (CPU lineage smoke; fake dense marker; never loads 4B)"` — byte-identical to the old hard-coded sentence.
   - `REAL_MERGE_API = "peft.PeftModel.merge_and_unload (safe_serialization=True); offline; exact base ckpt720"` — byte-identical to the existing `write_lineage_receipt` default description.
2. `write_lineage_receipt`'s `merge_api` default now references `REAL_MERGE_API` (same bytes as before; no behavioral change).
3. Added `_merge_api_for_hook(hook)` and `execute_merge` now passes `merge_api=_merge_api_for_hook(hook)` into `write_lineage_receipt`, replacing the unconditional smoke sentence (was at ≈L504–513).

### Branching rule implemented (brief §3.1 table)

| Actual hook | `merge_api` written |
|---|---|
| `fake_merge_dense` (CPU default) | `FAKE_MERGE_API` — smoke sentence preserved (tests rely on it to state "no 4B load") |
| `peft_merge_dense` or `PLAN030_P5_T4_LOOK_REAL_MERGE=1` | `REAL_MERGE_API` — real PEFT description, no `fake_merge_dense` / `never loads 4B` |
| caller-supplied `merge_hook` | matched by identity, then by `__name__` (so aliased/wrapped stand-ins named `fake_merge_dense` / `peft_merge_dense` are recognized and mapped to the matching string); anything else gets `f"{hook.__name__} (custom merge hook)"` — never blanket-labelled fake |

Decision notes:
- Identity check (`hook is fake_merge_dense`) is the primary branch, as the brief suggested.
- Name-based recognition was added so a caller-supplied hook that *is* the real merge (e.g. an import alias or a monkeypatched stand-in named `peft_merge_dense`) is not mislabelled.
- `verify_lineage` was **not** touched — the problem is the string, not the gate (brief §3.3). The published `0100_lineage.json` still verifies PASS unchanged.

## 2. Additive attestation (published file untouched)

New file (the only new file in the live dir; all other live files read-only):

```
phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json
```

- `document_type`: `P5_T4_LINEAGE_MERGE_API_ATTESTATION`
- `amends_field`: `merge_api`
- `original_merge_api`: quoted verbatim from the published file
- `attested_merge_api`: `peft.PeftModel.merge_and_unload (safe_serialization=True); offline; exact base ckpt720`
- `reason`: `stale CPU-smoke template left in after real GPU merge`
- `bound_tree_shas`: three tree shas quoted verbatim from `0100_lineage.json`
- `does_not_change`: lists the untouched measurement fields (three tree shas, `atomic_hash_bound`, the three paths, `freeze_id`, `e1_receipt`, `fallback_to_ckpt720`, `derivative_only`, `not_a_trained_checkpoint`, `measured_at_utc`, `receipt_id`, `schema_version`, `task_id`)
- `not_a_trained_checkpoint: true`, `derivative_only: true`, `dense_remains_eval_derivative: true`
- `schema_version: 1` + `attested_at_utc: 2026-08-14T02:57:00Z`
- `attestation_scope` + `context.source_note` explicitly state: no merge re-run, no host directory re-hash, no log lines quoted; facts are the handoff-verified ones only.

### Original file sha recomputation (recomputed by me, not copied blindly)

```
$ sha256sum phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage.json
1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1
```

Matches the pinned sha from the brief (`1f8d4649…`). The attestation references exactly this sha. `0100_lineage.json` bytes are unchanged (see `git status` below — no modification).

### Standalone verification evidence (optional deliverable, brief §3.2 / §4)

```
phase6/artifacts/plan030_p5_t4_look_evidence/0100_lineage_merge_api_attestation_verify.json
```

Read-only cross-check produced by an inline script: recomputed lineage sha, attestation-reference equality, original-string verbatim equality, three tree shas equal the original file's, attested string free of fake markers and mentioning PEFT `merge_and_unload`, measurement fields declared unchanged. Result: `PASS`.

## 3. Tests — red → green (CPU only)

New tests appended to `tests/unit/test_plan030_p5_t4_look_serve.py` (only test file changed):

1. `test_merge_api_reflects_fake_hook_default` — default `execute_merge` keeps the smoke sentence.
2. `test_merge_api_reflects_peft_hook_via_merge_hook_param` — `merge_hook=peft_merge_dense` (monkeypatched with a CPU-safe deterministic stand-in, never loads 4B) → no fake markers, mentions `merge_and_unload`/PEFT.
3. `test_merge_api_reflects_peft_hook_via_real_merge_env` — same via `PLAN030_P5_T4_LOOK_REAL_MERGE=1`.
4. `test_merge_api_reflects_custom_hook_recognized_by_name` — named stand-in `peft_merge_dense` → real PEFT description.
5. `test_merge_api_reflects_arbitrary_hook_by_name` — arbitrary named hook → described by its own name, never blanket-fake.
6. `test_published_lineage_sha_is_pinned` + `test_lineage_merge_api_attestation_consistent_with_published_file` — attestation exists, `sha256(0100_lineage.json) == 1f8d4649…`, attestation references that sha, three tree shas match, original string quoted verbatim, measurement fields listed as unchanged.

Red run (before the producer fix): `6 failed, 14 passed`. Green run (after): `20 passed`.

Command (brief §5, the only suite run):
```
$ uv run pytest tests/unit/test_plan030_p5_t4_look_serve.py -q
20 passed in 0.05s
```

Existing execute / verify / plan tests remain green (13 original tests all still pass). CLI smoke:
- `python -m phase6.plan030_p5_t4_look_serve plan` → `verify_lineage.status = PASS`
- `python -m phase6.plan030_p5_t4_look_serve verify --receipt-path …/0100_lineage.json` → `status: PASS`

Lint: `uv run ruff check phase6/plan030_p5_t4_look_serve.py tests/unit/test_plan030_p5_t4_look_serve.py` → `All checks passed!`

## 4. Change inventory (git status)

```
 M phase6/plan030_p5_t4_look_serve.py
 M tests/unit/test_plan030_p5_t4_look_serve.py
?? phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json
?? phase6/artifacts/plan030_p5_t4_look_evidence/0100_lineage_merge_api_attestation_verify.json
?? phase6/handoff/p5_t4_brief_w6_merge_api.md   (brief itself, pre-existing untracked)
```

`0100_lineage.json`, all other live-dir files, freeze/phase_look/look_live/monitor, contracts/receipts/membership/holdout/task board/E2 receipt, and `src/agentic_gov/**` were **not** touched. No commit, no push.

## 5. Factual discrepancy found (brief §6 red line: stop and record)

The brief states the host `merge.log` is 不在本仓 ("not in this repo"). However,
`phase6/artifacts/plan030_p5_t4_look_step100_live/merge.log` **is tracked in this repo**
(114,716 bytes, sha256 `dafcdc82f433d498227707a6f0a9a13895e03f4f0540d923f534deab4f05fa30`,
first tracked in commit `d7ea2da` "phase6: close E1 step-100 look and hand off to E2").

Handling: per the brief I treated the host-side original as not available to me, did **not**
quote any lines from the repo copy, and cited only the brief's verified facts (real merge,
398 params landed, shards written, `MERGE_EXECUTE`/`MERGE_DONE`/`MERGE_OK`, ~65 s,
2026-08-13T11:00–11:01Z, adapter/base shas consistent). The Fable expert consult
(`research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-fable-20260814.md`, in-repo)
corroborates those facts (398 params materialized, shards written, `MERGE_OK`, ~65 s). I
flag the file-location claim as inconsistent so the coordinator can reconcile it; it did
not affect the deliverable.

## 6. Not done (per brief §3.3 / §6)

- Did not modify `0100_lineage.json` or any other existing file in the live dir.
- Did not touch `verify_lineage` (gate unchanged), `look_freeze.py` / `phase_look.py` / `monitor.py` (W5 territory).
- Did not implement a new real 4B merge, did not re-run the merge, did not re-hash host directories, did not load the 4B model, no CUDA.
- Did not change look rows / analysis / freeze data; no contract / receipt / membership / holdout / task board / E2 receipt work (W7).
- Did not authorize E2/T5.
- Did not commit or push; no SSH.
- Did not quote `merge.log` lines (see §5).
- Did not run the full test suite (brief §5 says only the one test file).

## 7. Deliverables

1. Producer fix in `phase6/plan030_p5_t4_look_serve.py`.
2. Tests in `tests/unit/test_plan030_p5_t4_look_serve.py` (20 passed).
3. Attestation `phase6/artifacts/plan030_p5_t4_look_step100_live/0100_lineage_merge_api_attestation.json`.
4. Verify evidence `phase6/artifacts/plan030_p5_t4_look_evidence/0100_lineage_merge_api_attestation_verify.json`.
5. This report.

Stopping here, idle. No commit, no push, no close.

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov-wt-p5-t4-w6-merge-api/phase6/handoff/p5_t4_w6_merge_api_report.md
STATUS: PASS
