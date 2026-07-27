# PLAN030-S1 HardVal: SFT vs C15 launch packet

> **需 owner 批准后方可执行。**
>
> **This packet, an environment variable, and a CLI flag are not authorization.**
> No CUDA/model process may start until a human supplies the canonical approval
> receipt and all hash-bound inputs below pass the final executor preflight.

## Frozen scientific scope

- Read-only source: `phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl`
  - SHA-256: `edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929`
- Panel: **176** valid tasks, `K=8`, arms `sft` then `c15`: **2816** episodes.
- Schedule SHA-256:
  `cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45`
- Each arm is exactly 1408 episodes; each GPU shard is exactly 704.
- Primary report strata preserve **trained**, **held_out**, **other**, action,
  trigger family, and validity. Invalid rows are never in the primary pool.
- Reward-v3 binding: `sr5-final-prepared-pool-k8-v3-r1` /
  `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`.

Not authorized: free rollout, provider fallback/external provider calls, training,
admission, C20/C30, `hard_val_v2` generation, or changes to frozen source/data.

## Final executor

The real executor is `phase6.plan030_s1_hardval_eval_executor` (not a future
TODO). Its only commands are:

```text
host-preflight --output-dir --data-dir --sft-agent-path --c15-agent-path \
  --implementation-commit --owner-receipt --owner-receipt-sha256 \
  --packet-path --packet-sha256 --interpreter-sha256
worker --arm {sft,c15} --agent-path --output-dir --identity --shard {0,1} \
  --assigned-gpu {0,1} --implementation-commit --owner-receipt \
  --owner-receipt-sha256 --packet-path --packet-sha256 --data-dir --episode-concurrency
merge-pairs --arm {sft,c15} --shard0 --shard1 --merged-dir --identity --data-dir
```

`host-preflight` runs before the model-import seam. It independently requires:
exact clean commit (including no untracked files), exact receipt and packet bytes,
frozen 176×8×2 schedule, SFT digest algorithm/content/tree, C15 original adapter
and merge lineage, frozen simulator identity, idle physical RTX 4090 GPUs 0/1,
and Reward-v3 evidence. It writes `execution_identity.json`,
`partition_manifest.json`, and `preflight_report.json` into the supplied run root.

## Owner receipt schema and required inputs

The receipt is one canonical JSON object, SHA-256 supplied by the owner. Its
schema is validated exactly by the executor; relevant required values are:

```text
schema_version: 1
document_type/status: OWNER_AUTHORIZED_PLAN030_S1_HARDVAL_DUAL_CHECKPOINT_CUDA_EXECUTION
program: plan030_s1_hardval_eval
implementation_commit: exact 40-char commit SHA
fixed_interpreter_path: /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
fixed_interpreter_sha256: caller-supplied exact SHA-256 of that fixed executable
packet_sha256, freeze_sha256, schedule_sha256, skeleton_sha256,
prime_panel_sha256, source_sha256
arms: [sft, c15]; episode_count: 2816; episodes_per_arm: 1408; worker_episodes: 704
external_provider_call_budget: 0; provider_fallback: 0
authorization_scope: PLAN030_S1_HARDVAL_SFT_VS_C15_176X8X2_ONLY
checkpoint_identities.sft:
  expected_tree_sha256: 259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14
  content_digest_algorithm: sha256_content_bag_v1_sorted_file_sha256_lf
  content_digest_sha256: owner-measured, non-TODO 64-char SHA-256
checkpoint_identities.c15:
  served_merged_tree_sha256: 2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b
  formal_adapter_receipt_sha256: b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390
  adapter_tree_v1_sha256, adapter_model_safetensors_sha256, merge_receipt_file_sha256
serving_modes: merged SFT/no agent LoRA and offline merged C15/no enable_lora
tokenizer_identities: exact measured {sft,c15,simulator} objects, each binding path,
  `sha256_tokenizer_files_v1_path_nul_file_sha256_lf`, file ledger/count, and digest
```

The executor never normalizes a served tokenizer/checkpoint directory. It rejects a
list-valued `extra_special_tokens`, a `chat_template.jinja` that differs byte-for-text
from `tokenizer_config.json`, and any tokenizer symlink. Stage an immutable already
normalized copy separately, then obtain a receipt binding its exact identity.

The C15 merge receipt binds the pre-normalization tree `78945fab…cab0f`; the
immutable serving tree is `2cae82a5…9927b`, where only
`tokenizer_config.json` follows the already-recorded normalization transition.
The `b8de…` pin is the formal source-adapter receipt, not either folder digest.
The currently unknown SFT content digest remains an owner TODO; the scripts
deliberately refuse its TODO marker or any absent/malformed value.

The launch command requires all of these owner-supplied bindings:

```bash
PLAN030_S1_HARDVAL_OWNER_APPROVAL=1 bash launch_hardval_eval.sh \
  --i-have-owner-approval \
  --implementation-commit <EXACT_COMMIT> \
  --owner-receipt /secure/OWNER_RECEIPT.json \
  --owner-receipt-sha256 <RECEIPT_SHA256> \
  --packet-sha256 <THIS_PACKET_SHA256> \
  --interpreter-sha256 <OWNER_MEASURED_FIXED_INTERPRETER_SHA256> \
  --sft-content-digest-algorithm sha256_content_bag_v1_sorted_file_sha256_lf \
  --sft-content-digest-sha256 <OWNER_MEASURED_SFT_CONTENT_SHA256> \
  --run-root /root/autodl-tmp/agentic-gov-runs/plan030-s1-owner-chosen-root
```

`--run-root` is mandatory and deterministic. A non-empty root without an identity,
or with a different commit/receipt/packet/root binding, is refused. An existing
same-identity root may safely resume exactly under the executor’s pair-ledger
contract; no timestamped substitute root is created.

## One checkout and sync procedure

`sync_and_launch_local.sh` defaults to receipt transfer only. It verifies local
receipt and packet hashes before transfer, transfers the receipt without printing
its contents, and **does not rsync source code for authorization**. A launch needs
both human gates plus `--sft-content-digest-sha256` and the receipt-bound
`--interpreter-sha256`. The only permitted interpreter is
`/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python`; both the sync route and
launcher hash it before its first invocation, and module/interpreter overrides fail.

For an authorized launch, the remote side verifies the transferred receipt and the
packet again, then uses one dedicated checkout path:

```text
<REMOTE_REPO>-plan030-s1-<EXACT_COMMIT>
```

It must be an exact clean detached `git worktree` at `<EXACT_COMMIT>`. Existing
remote work is not overwritten; dirty/mismatched worktrees fail. The launcher is
called only from that checkout, never from rsynced dirty code.

## Sequential resource rule and evidence layout

Arms are non-concurrent and use the same two GPUs:

1. SFT shard 0 on GPU 0 and shard 1 on GPU 1; wait for both.
2. Merge the two exact 704-row ledgers.
3. Prove both recorded worker PIDs exited and no process still advertises that arm
   output root or model path. A failure or lingering process stops the run.
4. Only then repeat for C15.

Layout under the owner root:

```text
execution_identity.json                 # exact T2 runtime identity
partition_manifest.json, preflight_report.json
sft/{shard0,shard1,merged/{pairs,detail.jsonl}}
c15/{shard0,shard1,merged/{pairs,detail.jsonl}}
logs/{arm}_shard{0,1}.{log,pid}, {arm}_release_proof.txt
evidence/hardval_sft_vs_c15_report.json
evidence/completion_manifest.json
```

Each fresh worker invocation rereads the exact receipt/packet, requires the clean
commit, remeasures both served agents, C15 adapter/merge receipt, simulator and all
three tokenizer ledgers, and proves only its assigned physical GPU is idle (activity
on the concurrently running sibling shard GPU is permitted). It hash-binds this
canonical pre-import gate to every newly written pair; resume/merge reject missing or
tampered gate evidence. A worker failure stops before the next arm. `merge-pairs`
itself requires all 1408 schedule rows for that arm, so partial output cannot be
reported.

## Finish and hard stop

The launcher invokes the identity-bound CPU report exactly as:

```bash
python -m phase6.plan030_s1_hardval_eval_report \
  --sft-detail "$RUN_ROOT/sft/merged/detail.jsonl" \
  --c15-detail "$RUN_ROOT/c15/merged/detail.jsonl" \
  --identity "$RUN_ROOT/execution_identity.json" \
  --data-dir "$REPO_ROOT/phase6/data/plan030_s1_hardval_eval" --k 8 \
  --output "$RUN_ROOT/evidence/hardval_sft_vs_c15_report.json"
```

The report independently rejects missing/duplicate/extra/cross-arm or
metadata-drifted schedule rows; wrong identity, receipt, freeze, schedule, or
checkpoint binding; non-finite Reward-v3 evidence; provider calls/fallback; and
invalid primary-pool rows. It requires exactly 1408 valid rows per arm.

Finally the launcher writes `evidence/completion_manifest.json` with identity and
input/output hashes, report SHA, exact episode counts, and
`training_started=false`. It then **stops**: do not start training, admission,
C20/C30, or `hard_val_v2` generation.
