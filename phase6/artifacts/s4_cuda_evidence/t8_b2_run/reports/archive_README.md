# T8-B2 run evidence (SUCCESS, owner-directed resume)

- **run_name:** `s4_t8_b2_20260718_092012`
- **result:** operational PASS; `next_execution_unit=T8-eval`
- **note:** First pass SIGSEGV ~step 38; owner ordered resume from ckpt 0038 (not packet fresh-50). Aborted fresh run `s4_t8_b2_20260718_112657`.
- **selection_audit:** raw 408 rows (step 38 re-audited on resume); deduped 400.
- Compact tree excludes multi-GB weights; see `art/final_adapter.sha256` and persistent FS archive for adapter payload.
- Crash-time compact snapshot (pre-success): `t8_b2_failed_20260718_092012/` (not rewritten).
- Historical FAIL_CLOSED: `t8_b2_failed_20260718_063357/` (immutable).
