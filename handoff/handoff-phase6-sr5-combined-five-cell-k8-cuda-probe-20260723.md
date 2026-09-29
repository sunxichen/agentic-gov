# Handoff: SR5 combined five-cell K=8 probe — repaired preflight

- Execution unit: `S4-R2-SR5-COMBINED-K8-PROBE`
- Probe binding: `sr5-combined-five-cell-k8-probe-20260723-r1`
- Status: **`CUDA_NOT_AUTHORIZED_PREP_ONLY`**

## Delivered CPU-only preparation

- Builder/analyzer/replay validator:
  `phase6/s4r2_sr5_combined_k8_probe.py`
- Runner-native configuration record:
  `phase6/free_rollout_eval.py`
- Focused regression suite:
  `tests/phase6/test_s4r2_sr5_combined_k8_probe.py`
- Frozen panel/data:
  `phase6/data/sr5_combined_five_cell_k8_probe/`
- Preflight and portable prerequisite evidence:
  `phase6/artifacts/s4r2_sr5_combined_k8_preflight_evidence/`
- Future staged packet:
  `phase6/cuda-packets/S4-R2-SR5-COMBINED-K8-PROBE/task_packet.md`

The deterministic panel remains exactly 120 tasks: five cells × 24, each
`L1/L2/L3 × 8`. GPU shards are 60/60 and contain four tasks from each cell-level
stratum. K=8 means 480 rows/shard and 960 total. Four non-purchase cells and
purchase L3 preserve immutable Wave-1 source bytes; purchase L1/L2 preserve the
reviewed redesign source bytes. Old purchase IDs `072`–`087` are excluded.

The portable evidence now copies the supplied prospective prerequisite attestation
and four exact accepted review documents under `prerequisites/`, binds them in the
recursive preflight ledger, validates their source report/manifest/config/NLI/ladder
identities, and retains historical `owner_accepted:false` unchanged. The purchase
claim is narrowly candidate-only empirical K8 eligibility; its difficulty remains
`NOT_MEASURED_NO_K8`.

## Runtime and result-evidence contract

`free_rollout_report.json.run_config` now records every control consumed by the
runner, including requested/effective tokenizer paths, both max-token values,
sampling, memory, selection/filter/max-sample/resume state, sidecar state,
supplemental inputs, manifest requirement, leak threshold, date/checkpoint, and
all existing controls. The combined validator uses that runner-native record as
truth and exact-matches the frozen contract; `run_metadata.json` is only redundant
consistency data. This probe fixes `resume=False`; failed execution has no automatic
resume path.

The freeze defines `sha256-tree-v1`, required remote model/checkpoint/tokenizer,
Stream1, synchronized data, code identities (including the new Stage0 producer),
and a versioned pre-pin→post-pin source-transition contract. It deliberately does **not** invent remote weight
digests. The historical Stage 0 root
`phase6/artifacts/s4r2_sr5_combined_k8_stage0_evidence/stage0_20260723_063456/`
remains byte-valid historical CPU/disk evidence, but the two rejection reviews
found it transition-insufficient; it must never be overwritten or used as the
receipt predecessor.

A new CPU/disk-only Stage 0 against the repaired pre-pin (`None`) bytes and fresh
independent dual reviews are required before any receipt creation. The authoritative
non-historical producer is `phase6/s4r2_sr5_combined_k8_stage0.py`: standard
library only, fresh-directory only, canonical/atomic publication, exact sync and
owner-authorization binding, symlink-rejecting `sha256-tree-v1`, Stream1/frozen
input checks, `nvidia-smi`-only GPU/process records, clean secret scan, and a root
recursive ledger written last after every other artifact is final. It never imports
or initializes torch/CUDA/vLLM/ART/provider code and never acquires a lease. The receipt
must bind that new reviewed baseline manifest SHA/root-ledger SHA, frozen input
hashes, runtime, date, host/account, pre-pin sync lineage/tree, and transition
version. `source_pin_transition.json` then binds exact receipt bytes/SHA, baseline
bytes by SHA, canonical one-line replacement, and deterministic successor module
SHA. After that one-line pin, a fresh post-pin CPU/disk sync manifest must bind the
same full path set; every non-module record equals baseline and the probe module
records the successor digest. For either combined-probe file identity,
`tree_sha256` must exactly be `SHA256(basename + NUL + module_sha256 + newline)`;
validators reconstruct source bytes and reject arbitrary, retained-baseline, or
mismatched successor trees, any other mutation, stale predecessor, missing/extra
identity, symlink, or drift.

`ACCEPTED_EXECUTION_RECEIPT_SHA256 = None` today. Consequently production
`--validate-results` fails closed; tests use copied source bytes, never a runtime
constant override.

A later result bundle must contain canonical, secret-free receipt, transition,
baseline Stage 0 manifest/root ledger, post-pin identity/preflight,
command/exit/output-hash, runner, GPU/process, lease, secret-scan, temp-cleanup,
analysis, and recursive-ledger evidence. The result status is deliberately honest:
`VALID_REPLAY_CONSISTENT_PERSISTED_COMBINED_K8_RESULT_CANDIDATE_ONLY`; it does not
independently prove remote execution.

## Not performed

No CUDA, torch CUDA, ART, vLLM, provider/adjudicator, K8/K32 rollout, training,
final-holdout access, commit, or push occurred. Nothing in this handoff authorizes
Stage 0 or Stage 1 by itself, and no result automatically admits tasks, forms a
packet, or starts training.
