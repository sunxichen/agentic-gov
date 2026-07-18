# T8-B2 final_status — FAIL-CLOSED

- **generated_at:** `2026-07-18T07:34:02Z`
- **agent:** `cuda-t8-b2-run`
- **run_name:** `s4_t8_b2_20260718_063357`
- **run_dir:** `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357`
- **result:** **FAIL_CLOSED** (incomplete train)

## Outcome

| Item | Value |
|---|---|
| Requested outer steps | 50 (total from SFT cold start) |
| History rows completed | **11** (steps 0–10) |
| Selection audit rows | **96** (outer steps 0–11 gathers) |
| Crash | `minloop_launcher` **rc=139** SIGSEGV after step 11 pack |
| OOM | not indicated (segfault, not OOM killer evidence) |
| Fuse quality stop | no (crash, not fuse) |
| Eval started | **no** |
| F5 | not triggered / not implemented / not started |
| Lease | **released** at `2026-07-18T07:34:02Z` |
| GPUs post-cleanup | idle (see `preflight/nvidia_smi_release.csv`) |

## Crash evidence (preserve)

- stdout: `[phase6] minloop exited with rc=139; cleaning process group -4131`
- stderr: `Segmentation fault (core dumped) setsid ... phase6.art.minloop_launcher`
- Last successful pattern: step 11 gather done → packed 56 trajectories → segfault in train
- Checkpoints remaining: `0010`, `0011` (0000–0009 deleted earlier by ART cleanup lacking val metric)

## Operational gates

- **passed_operational: false**
- **next_execution_unit: null** — do **not** start `cuda-t8-b2-eval`

## Artifacts

- `b2_report.{json,md}`, `run_report.{json,md}`
- `handoff.json`, `f5_triad_record.json`
- `selection_audit.jsonl` sha256=`d410feb6a8aa2e40298fdd26050e9b907cf730287e0a054d08964b93687ebe53`
- history: `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357/.art/agentic-gov-phase6-grpo/models/agent-grpo-s4_t8_b2_20260718_063357/history.jsonl` sha256=`ac5b3a5ae69d6cd553f2ca8c58f0cb653b1da9a99d1cef93cc7ab25b27745750`
- adapter 0011 sha256=`dec1c9ea90b42e308b3e06308d165433080950b26c6c6d44dbfe0d811b356fc9`
- `input_hashes.txt`, `artifact_manifest.sha256`
- preflight secret scans + GPU idle proofs

## Explicit non-actions (obeyed)

- No eval lease / no `cuda-t8-b2-eval`
- No F5 / T12 / D8 / S5+
- No commit/push
- No historical evidence mutation
- Run dir retained (not deleted)
