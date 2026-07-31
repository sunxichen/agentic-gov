# Option C part 2 — amendment is historical; live pin restored

**Status:** additive historical note only. Does not rewrite amendment G1 evidence,
T8/T9 run evidence, or frozen `phase6/data/**` packets.

## What happened

Amendment generation
`P2_CORRECTED_LIVE_POLICY_IDENTITY_V2_PER_REQUEST_SEED`
(`91619783e1c47b00cffdd75752bd7c01eda8d43ad91b24a22eb6260977f9c178`) recorded
that two P2-pinned runtime sources gained in-tree per-request seed plumbing:

| Runtime source key | Path | Pre-amendment (original pin) | Amendment G1 (new) |
| --- | --- | --- | --- |
| `vllm_prompt_renderer` | `src/agentic_gov/runtime/vllm_backend.py` | `794a88d9…` | `963f725c…` |
| `frozen_simulator_runtime` | `src/agentic_gov/runtime/frozen_simulator_backend.py` | `c8b8fa1c…` | `bbe079f5…` |

The original P2 same-live-policy pin remains
`fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16`.

## Runs that executed under the amended bytes

These runs genuinely executed the amended runtime digests. Their evidence and
per-file provenance manifests stay as written; history is not rewritten:

- P3-T8 train (C15-FWRP LoRA epoch under the contemporaneous live tree)
- The 3520-episode dual-arm live K8 eval
- The 256-episode T9 C15 probe refresh
- The T9 gate built on the above

## Live-tree restore (this change)

As of Option C part 2, the working tree restores both pinned files to their
`cae1fec` bytes (original digests above). Future identity rounds measure the
**original pin** again.

The T8/T9 **sampling contract** is preserved without re-amending the pin:

- per-request seed derived from `episode_seed_sha256`
- applied as `SamplingParams.seed`
- per-prompt when a batch carries several episodes
- no process-global `torch.manual_seed`

Implementation is phase6-owned:

- `phase6/plan030_p3_seeded_runtime.py` — contextvars + `SeededVllmAgentBackend` /
  `SeededFrozenSimulatorBackend` wrappers over the pinned backends
- `phase6/plan030_p3_t8_live_eval_factory.py` constructs those wrappers

## Acceptance rules after restore

- Live measurement must match the original pin **or** an accepted amendment
  generation (fail-closed otherwise) and report which matched.
- Amendment G1 remains an **accepted historical generation** for evidence that
  already claimed `91619783…`; it is not the current live tree.
- Amendment module, `amendment_g1_record.json`, and T8/T9 evidence are kept.
