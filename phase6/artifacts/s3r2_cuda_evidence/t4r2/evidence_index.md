# T4-R2 compact CUDA evidence

Source run:
`/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`

- Agent: `cuda-t4r2-b1r2`
- Dev packet commit: `4241a7d`
- ART HEAD: `e7606bf92e109981d9793c6e592d2c261253f11e`
- Verdict: **REJECT**
- Failed hard gate: `mean residual(11-15) > 0`
- Evidence-only correction: `2026-07-17T08:06:27Z`

Tracked evidence includes the corrected canonical report, released lease,
secret-free launch configuration, 120-row selection audit, ART
history/state/model metadata, corrected collapse attribution, batch-gradient
summary, F5 gate review, lineage proofs, and GPU/process idle evidence.
`artifact_manifest.sha256` is authoritative for this local compact tree;
self-referential handoff/manifest hashes are intentionally excluded.

The final checkpoint remains on CUDA storage. Its SHA-256 is recorded in
`preflight/final_checkpoint_hash.json`; the weight file is not copied.
Raw launcher logs, W&B data, adjudicator cache, and checkpoint weights remain
remote-only. Raw logs contain credential-status/account-identity output and
are replaced here by the secret-free
`preflight/raw_batch_grad_norm_summary.json`.

Known unresolved observation:
ART reports 824 trainable trajectories and 823 gradient steps. The compact
record establishes the counts but does not assign an unsupported cause.
