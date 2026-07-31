# GPU-A Runtime Environment Findings (2026-07-31)

First authorized GPU-A execution on `autodl_digitalcnzz` (2× RTX 4090). Every stop below was
a genuine environment or API mismatch, each caught fail-closed before it could produce a
misleading artifact. Recorded here so the packet carries the knowledge instead of the next
operator rediscovering it.

Train commit: `cae1fec3c0bcc69e8aa7802b91cae5403d11dd54`.
Trained artifact: `C15-FWRP`, checkpoint tree `bdd777fe390fbf9af37f34b2603d52c05773e0d5d40eb16e84565bf20cb42b40`.

## Fail-closed stops, in the order they occurred

| # | Symptom | Root cause | Fix | Where the fix now lives |
|---|---------|-----------|-----|-------------------------|
| 1 | Live tokenizer measurement `b3cfa04d…` ≠ frozen pin `bfeb2cd7…` | `measure_c15_assets` hashed the aggregate with bare `json.dumps`, omitting the canonical trailing newline | Use `sha256_bytes(canonical({...}))` | `phase6/plan030_p3_t8_runtime_identity.py` (commit `e7213de`) |
| 2 | `python3: command not found`; official preflight died before `cpu-preflight` | Packet script extracted `run_root` with bare remote `python3`, absent from that host's PATH | Bind extraction to `$REMOTE_PYTHON_BIN` with an executable check | `sync_and_preflight.sh` (commit `fca719b`) |
| 3 | `P3T6Error: retention source missing: …/phase2/releases/…/agent_sft_main.jsonl` | All 144 retention rows resolve into a gitignored file (`.gitignore`: `phase2/releases/*`), which an exact-commit git bundle cannot carry | Pin path/size/SHA `14d29a85…`, transfer during sync with digest verification, gate presence in preflight | `plan030_p3_t6_common.py`, `sync_and_preflight.sh`, `plan030_p3_t6_executor.py` (commit `68096a4`) |
| 4 | `ART LoRAConfig does not expose bias` | ART 0.5.18 exposes `LoRAConfig` / `InternalModelConfig` / `InitArgs` as `TypedDict`s, so attribute-based read-back gates could never pass | Make config construction and read-back mapping-aware, still failing closed on wrong values | `plan030_p3_t8_art_adapter.py` (commit `bee8e2b`) |
| 5 | `TimeoutError: HuggingFace seems to be down after trying for 120 seconds` | Unsloth calls `get_model_name()`, which reaches the hub and cannot resolve an absolute local path; outbound link is throttled | Pin `InitArgs.use_exact_model_name=True`; export `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `plan030_p3_t8_art_adapter.py` (commit `b2f4e3c`), `launch_gpua_fwrp.sh` |
| 6 | `FileNotFoundError: 'ninja'` inside vLLM engine init | torch inductor needs `ninja`, which ships only in `vllm_runtime/.venv/bin` and is not on PATH | Append that bin dir to PATH (never prepend — absolute interpreter paths stay authoritative) and require the binary | `launch_gpua_fwrp.sh` |
| 7 | `ValueError: LoRA rank 128 is greater than max_lora_rank 16` | ART's engine defaults cap `max_lora_rank` at 16, rejecting the rank-128 C15 lineage adapter | Bind `engine_args.max_lora_rank=128` with read-back | `plan030_p3_t8_art_adapter.py` (commit `cae1fec`) |
| 8 | `OSError: [Errno 24] Too many open files` during engine init | Soft `ulimit -n` was 1024; vLLM V1 opens many fds per engine/worker | Raise the soft limit to 65535 (hard limit) before launch | `launch_gpua_fwrp.sh` |
| 9 | `RuntimeError: Cannot re-initialize CUDA in forked subprocess` at eval start | The eval driver imports torch before vLLM spawns workers, so the default fork method is unusable | `VLLM_WORKER_MULTIPROC_METHOD=spawn` | `launch_gpua_fwrp.sh` |

Items 5, 6, 8 and 9 previously lived only in a throwaway runner script; they are now part of
the packet launcher, so `launch_gpua_fwrp.sh` is self-sufficient on this host class.

## Throughput and serving-form findings (eval)

- The sequential eval loop submitted one prompt at a time (`Processed prompts: 1/1`). Measured
  ~1.6 generations/s with `max_turns=15` (~19 generations/episode) projects **~11h** for 3520
  episodes against a 4h cap — a guaranteed fail-closed abort. Historical S1 avoided this by
  sharding 2816 episodes across 4 workers; the T8 path had lost that parallelism.
- Only GPU0 was used: agent (22344 MiB) and simulator (15232 MiB) engines were co-resident at
  `gpu_memory_utilization` 0.45/0.30 while GPU1 sat at 0 MiB.
- The two arms were served through **different paths**: C15-FWRP as base C15 merged + rank-128
  LoRA (`enable_lora=True`), the C15 refresh as a pure merged tree. Historical S1 evidence
  records `enable_lora_agent=false`, i.e. merged-only. A LoRA-vs-merged asymmetry injects a
  kernel/floating-point confound into exactly the FWR delta the patch gate measures.

Owner decision: merge C15-FWRP into a full bf16 tree and serve **both** arms merged with
`enable_lora=False`, add panel-level episode concurrency, and split the two arms across the two
GPUs. Consistent with the pre-existing ADR D3 static merged-serving stance referenced by
`phase6/sr6_c15_rek8_merge_checkpoint.py`.

## Semantic changes this introduces (recorded deliberately)

1. **Batched sampling.** Concurrent episodes are coalesced into shared vLLM batches, so results
   are not bit-identical to sequential execution. Both arms run under identical conditions, so
   the comparison stays fair, but this is a different numerical regime than historical
   sequential S1 evidence.
2. **Per-request seeding.** Episode seeds now bind to `SamplingParams.seed` through a
   `contextvars` per-request seed instead of a process-global `torch.manual_seed`, which is the
   only correct choice under concurrency. Mechanism differs from S1 even where the seed
   material (`episode_seed_sha256`) is unchanged.
3. **Merged-form serving for C15-FWRP.** The evaluated artifact is a merged bf16 tree derived
   from the trained adapter, not the adapter served over a base. The adapter remains the
   provenance root and its tree hash stays pinned.

## Provenance of the executed code

`executed_tree_provenance.json` records per-file SHA-256 of every executed `.py` under `phase6/`
and `src/` at two epochs. At the training epoch all 247 files are byte-identical to commit
`cae1fec`; the remote git HEAD was `68096a4` with post-commit modules rsynced in under the
owner-approved fast path, so this manifest — not the commit pointer alone — is what binds the
trained weights to reviewed code. The only tree deviation at training time was a test module
that no driver imports. The six deviations at the eval epoch are exactly the eval rework modules
and postdate training.
