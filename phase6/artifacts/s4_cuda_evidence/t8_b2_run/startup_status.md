# T8-B2 startup_status — operational recovery (local disk)

- **generated_at:** `2026-07-18T09:20:12Z`
- **agent:** `cuda-t8-b2-run`
- **run_name:** `s4_t8_b2_20260718_092012`
- **run_dir:** `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_092012`
- **art_model_name:** `agent-grpo-s4_t8_b2_20260718_092012`
- **recovery_attempt:** 1 of max 1 automatic retry
- **prior_failed:** `s4_t8_b2_20260718_063357` (FAIL_CLOSED compact evidence preserved; bulky removed)

## Lineage (three-field)

| Field | Value |
|---|---|
| implementation_base | `e5fa874aa88dfdfce217835e6ff166bd62708b40` |
| packet_freeze_commit | `52d2667eb0f8693a3363ab215392c72ab7f3b184` |
| sync_lineage / .dev-lineage | `c4ccc41772ff17a0eaa4fb7e3e4e3fd2e0bbd304` |

## Preflight

- Packet manifest: **PASS**
- ART commit/blob/patched hashes: **PASS**
- Route/overlay/T7 hashes: **PASS**
- SFT start merged_4b_ckpt720: **PASS**
- Stream1 + T7 training manifest: **PASS**
- Secret scan: **PASS**
- GPUs idle (0 MiB / 0%): **PASS**
- Residual Phase 6 procs: **none**
- Active leases: **none**
- Proxy 127.0.0.1:7890: **open**
- Active I/O root: `/root/autodl-tmp/agentic-gov-runs` (local; no autodl-fs symlink)
- Disk: autodl-tmp ~146 GB free; autodl-fs ~189 GB free (archive-only after stop)

## Training contract

- **TRAIN_STEPS=50** total outer steps from SFT cold start
- Fresh ART_MODEL_NAME; never resume T4-R2 or failed 0010/0011
- Seed/K/LR/KL/pool/F1/F2/A3/fuses unchanged
- No source-code / Arrow patch
- No backup or high-I/O archive work during training
- No eval / F5 / T12 / S5+ / commit / push

## GPU lease

- Claimed GPUs **[0,1]** at `2026-07-18T09:20:12Z` for `cuda-t8-b2-run`

## Owner-directed RESUME 2026-07-18T11:30:35Z

- Prior SIGSEGV at ~38/50; compact fail evidence already preserved
- Fresh auto-retry run `s4_t8_b2_20260718_112657` **aborted** per owner: resume this run instead
- Resume same RUN_NAME/ART_MODEL/local ART_DIR; TRAIN_STEPS=50 (loop is range(get_step(), 50))
- Latest checkpoint: **0038**; history rows at resume start: **38**
- Do not count as second independent scientific attempt; operational resume of incomplete train
