# Stage 0 status — SR5 combined five-cell K=8 probe

- **Status:** `STAGE0_COMPLETE_AWAITING_LOCAL_REVIEW_AND_SOURCE_PIN`
- **Probe ID:** `sr5-combined-five-cell-k8-probe-20260723-r1`
- **Run directory:** `/root/autodl-tmp/agentic-gov-runs/s4r2_sr5_combined_k8_probe_stage0_20260723_063456`
- **Finalized (UTC):** 2026-07-23T06:43:26Z
- **Remote host:** `autodl-container-1sjfww9jxt-da9d609e`
- **Remote account:** `root`
- **Python:** `/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python`
- **Producer:** detached `scripts/stage0_sha256_tree_hash.py` (setsid/nohup)
- **Hasher PID:** `6263` (dead)
- **Hasher result exit_code:** `0`
- **remote_identity_manifest.json SHA-256:** `e8859abbac4cbe36224320aef16bb09c94724d2de90afa5fc781a895056464aa`

## What was done (Stage 0 only)

1. Local frozen-panel preflight validation: **PASS**.
2. Stream1 four-file SHA-256 verification against freeze: **PASS**.
3. All freeze-listed panel/shard/input/code hashes verified on disk: **PASS**.
4. Fresh `sha256-tree-v1` identities for every freeze `remote_paths` entry (detached hasher).
5. Clean secret scan and GPU/process idle evidence (`nvidia-smi` CLI only).
6. Owner authorization + `.sr5-k8-dev-sync-manifest.json` present.
7. Prior timeout interruption preserved under `preserved_pre_detached_rehash_20260723/`.
8. **Finalization ordering fix:** status/handoff frozen first; root `hashes.json` written last after hasher fully exited; no ledgered file modified after ledger write.

## Explicit non-actions

- No GPU lease
- No CUDA / torch.cuda / vLLM / ART import or initialization
- No provider / adjudicator calls
- No K=8 / K=32 rollout
- No training, admission, packet formation, commit, or push
- **Stage 1 not entered**

## Sync

- `sync_lineage`: `dev-sync-manifest:/root/agentic-gov/.sr5-k8-dev-sync-manifest.json|git_head=9c86e12b70d1c52818f9d7467b6be1bd70cb77c3|file_count=199|dirty_sync=True|manifest_sha256=081553c0c2d3889c38577e2f13be9a4be8b962af223eabca9c6fd5d3ab178225`
- `sync_tree_sha256`: `081553c0c2d3889c38577e2f13be9a4be8b962af223eabca9c6fd5d3ab178225`

**STOP.** Awaiting local review and source pin.
