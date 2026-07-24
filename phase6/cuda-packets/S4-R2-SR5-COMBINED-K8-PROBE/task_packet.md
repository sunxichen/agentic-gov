# S4-R2 SR5 combined five-cell K=8 probe — future task packet

> **Status: `CUDA_NOT_AUTHORIZED_PREP_ONLY`.** This is a preparation contract,
> not a power-on, lease, rollout, provider, ART/vLLM, training, admission, or
> final-holdout authorization. `ACCEPTED_EXECUTION_RECEIPT_SHA256` is currently
> `None` in `phase6/s4r2_sr5_combined_k8_probe.py`; production result validation
> must fail closed. The historical Stage 0 root
> `stage0_20260723_063456/` remains byte-valid historical CPU/disk evidence, but
> is rejected as transition-insufficient and is not a receipt predecessor.

- Probe ID: `sr5-combined-five-cell-k8-probe-20260723-r1`
- Frozen shape: five cells × `L1/L2/L3` × 8 = 120 tasks; two balanced 60-task
  shards; K=8; 480 rows/shard; 960 rows total.
- Candidate-only outcome: `2–6/8` is
  `GRADIENT_ELIGIBLE_CANDIDATE_ONLY`, `7–8/8` monitoring-only, `0–1/8`
  non-gradient. Nothing here admits tasks, forms a packet, starts K32, or trains.
- Purchase uses redesigned L1/L2 plus immutable Wave-1 L3. Historical IDs
  `sr5w1_sr5w1-072`–`087` are excluded. Purchase empirical monotonicity remains
  `NOT_MEASURED_NO_K8` until a separately authorized empirical probe completes.

## Frozen preparation inputs

The authoritative local package is:

```text
phase6/data/sr5_combined_five_cell_k8_probe/freeze.json
phase6/data/sr5_combined_five_cell_k8_probe/panel_manifest.jsonl
phase6/data/sr5_combined_five_cell_k8_probe/combined_supplemental_tasks.jsonl
phase6/data/sr5_combined_five_cell_k8_probe/shards/shard{0,1}_manifest.jsonl
phase6/artifacts/s4r2_sr5_combined_k8_preflight_evidence/preflight_report.json
phase6/artifacts/s4r2_sr5_combined_k8_preflight_evidence/prerequisites/
phase6/artifacts/s4r2_sr5_combined_k8_preflight_evidence/hashes.json
```

`prerequisites/attestation.json` and its four copied accepted review bytes are a
new prospective, portable prerequisite attestation. They do **not** modify the
historical `owner_accepted:false` source reports. Validate the freeze before any
remote Stage 0 work:

```bash
PYTHONPATH="$REPO/src:$REPO" "$PY" -m phase6.s4r2_sr5_combined_k8_probe \
  --validate-preflight --data-dir "$DATA" --evidence-dir "$EVIDENCE"
```

## Stage 0 — identity-only CPU/disk preflight (the only possible future action today)

A **new** CPU/disk-only Stage 0 must first be collected against these repaired,
pre-pin (`None`) bytes, then receive fresh independent Standards and
Scientific-Governance reviews. Do not overwrite the historical Stage 0 root.
The new manifest and its root `hashes.json` are the immutable reviewed baseline
for every later artifact in this section.

Stage 0 must be produced only by the independently reviewable, standard-library
CLI `phase6/s4r2_sr5_combined_k8_stage0.py` in a fresh run directory (never by
or inside the immutable historical evidence root). It is explicitly **not** a GPU
lease and must not import/initialize CUDA, torch CUDA, vLLM, ART, a provider, or
a backend. It uses only CPU/disk reads and `nvidia-smi` CLI inventory/process
queries. It must use the `sha256-tree-v1` algorithm in
`freeze.json.remote_identity_contract`:
lexicographically ordered regular-file records, no symlinks, one SHA-256 tree
identity per required path. The producer itself is a frozen source/remote identity.
For a file root, its tree digest is exactly
`SHA256(basename + NUL + file_sha256 + newline)`; this is enforced for the
pre-pin and successor combined-probe files.

The CLI takes an exact canonical sync manifest and owner conditional authorization,
binds both path+SHA, verifies frozen inputs and Stream1, rejects symlinks, writes
canonical progress and artifacts atomically, records a clean generated-artifact
secret scan and `nvidia-smi` evidence, then writes root `hashes.json` **last**.
No artifact may change after that ledger publication.

Persist a canonical, secret-free `remote_identity_manifest.json` in a new durable
future run directory. It must record remote host/account, sync lineage/tree,
algorithm, and tree identities for these exact paths:

```text
/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720
/root/autodl-tmp/models/modelscope/Qwen__Qwen3-4B
/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070
# explicit effective agent and simulator tokenizer paths are the first and third paths
/root/autodl-tmp/data/stream1_v1.0/stream1_final
/root/agentic-gov/phase6/data/sr5_combined_five_cell_k8_probe/{panel_manifest.jsonl,combined_supplemental_tasks.jsonl}
/root/agentic-gov/phase6/data/sr5_combined_five_cell_k8_probe/shards/shard{0,1}_manifest.jsonl
/root/agentic-gov/phase6/{s4r2_sr5_combined_k8_probe.py,s4r2_sr5_combined_k8_stage0.py,free_rollout_eval.py}
```

Verify the four frozen Stream1 hashes from the freeze contract and all frozen
input/code/panel/shard hashes after sync. Persist the local preflight result,
input-hash inventory, CPU/disk identity manifest, and clean secret scan. **Stop.**
Do not create a lease or launch anything in Stage 0.

## Interlock between stages

After fresh dual reviews, a canonical owner receipt may be created. It must bind:
this probe ID; `STAGE_1_K8_ROLLOUT_ONLY` scope; the **reviewed baseline** Stage 0
manifest SHA and root-ledger SHA; exact frozen input hashes; complete
`freeze.runtime`; execution date; exact host/account; pre-pin sync lineage/tree;
and source-pin transition-contract version. It deliberately does not bind a
post-pin manifest (that would be an impossible receipt self-reference).

Only then create canonical `source_pin_transition.json` with
`create_source_pin_transition_artifact`. It binds the receipt's exact UTF-8
canonical bytes/SHA, baseline manifest+ledger SHAs, pre-pin source SHA and exact
`ACCEPTED_EXECUTION_RECEIPT_SHA256: str | None = None` line, the sole permitted
lowercase-64-hex replacement, and deterministic post-pin source SHA. Source-pin
that exact one line, then use `validate_source_pin_transition`; byte reconstruction
must prove no other source byte changed. No environment variable, command-line
digest, local metadata, packet edit, AST check, or runtime constant substitute is
permitted.

Perform a fresh CPU/disk-only post-pin sync and persist the versioned
`post_pin_remote_identity_manifest.json`. It must bind the same baseline,
transition digest/version, host/account, fresh sync lineage/tree, complete path
set, and Stream1/frozen hashes. Every non-module identity record must exactly
equal baseline; the combined-probe record must carry the transition post-pin
module SHA. Missing, extra, malformed, symlinked, or drifting artifacts reject.
Only after a fresh independent review of all these artifacts may a separate owner
authorize Stage 1.

## Stage 1 — later separate authorization only

Use a new durable run directory; never resume a failed run. Failure requires owner
adjudication. The runner-native report must contain the full frozen configuration
and exact-match `freeze.runtime.runner_native_config`; `run_metadata.json` is
redundant only.

The two launch commands must be recorded with argv, allowlisted environment,
command ID, PID/exit evidence, and zero exit status. Their native reports must
show the exact following controls (no omitted tokenizer/max-token/sampling/memory
fields):

```text
stream1=/root/autodl-tmp/data/stream1_v1.0/stream1_final
agent=merged_4b_ckpt720; agent_lora=None; agent tokenizer=merged_4b_ckpt720
simulator=Qwen3-4B; simulator LoRA/tokenizer=checkpoint-2070
supplemental=combined_supplemental_tasks.jsonl; manifest required
K=8; max_turns=15; max_samples=None; task filter=None; resume=False
agent=temperature 1.0, top_p .95, max_tokens 1024, memory .45
simulator=temperature .6, top_p .9, max_tokens 512, memory .30
max_model_len=8192; concurrency=8; batch_wait_ms=8; leak_warn=.05
pass_criterion=strict_success; reward_threshold=None; no learnability sidecar
checkpoint=pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720
```

After both shard exits are zero, merge in shard order and run the CPU-only
Reward-v3 terminal-gated analyzer. It ignores legacy `strict_success` and
replays state completion plus exact reported/structured terminal agreement.

Persist all required secret-free evidence: source-pinned receipt; exact
`source_pin_transition.json`; copied reviewed baseline Stage 0 manifest and root
ledger; post-pin remote identity manifest; Stage 0 preflight/input hashes;
runner-native shard reports/details/trajectories,
leak reports and launcher logs; command records/output hashes; GPU/process
before/after; lease acquire/release timestamps; pre/post clean secret scans;
temp-root owner/IPC and post-release cleanup; merged analyzer files; and a
recursive relative-path `hashes.json` ledger. Symlinks, missing artifacts,
unledgered bytes, nonzero exits, non-idle processes, residual temporary paths,
or any drift must reject validation.

The honest successful validator status is
`VALID_REPLAY_CONSISTENT_PERSISTED_COMBINED_K8_RESULT_CANDIDATE_ONLY`: without an
external attestation authority it proves local artifact replay consistency, **not**
cryptographic proof that remote CUDA execution occurred.
