# S3-R R5: B1 Step-7 Gradient-Spike RCA

Date: 2026-07-16

## Evidence boundary

This analysis was read-only against:

- Remote run: `/root/autodl-tmp/agentic-gov-runs/s3_t4_b1_20260715_203639/`
- Skip log: `logs/launcher.stdout`, lines 113-126
- Step trajectory snapshot:
  `.art/agentic-gov-phase6-grpo/models/agent-grpo-s3-t4-b1-20260715-203639/trajectories/train/0007.parquet`
- Frozen dataset manifest:
  `/root/autodl-tmp/data/stream1_v1.0/manifest/agent_sft_adversarial.manifest.jsonl`

No remote file was modified and no GPU lease was acquired.

## Identification

The five consecutive skip events reported before the outer step-7 warning had
`seq_len=6144`, `batch_size=1`, and assistant-token counts
`206, 224, 219, 251, 219`.

The preceding gather selected eight groups. Re-tokenizing the retained
`0007.parquet` trajectories with the frozen checkpoint tokenizer and matching
the skip-event token-count multiset to retained trajectory metadata identifies
all five batches as one group:

| Field | Value |
|---|---|
| Parquet `group_index` | `6` |
| Task ID | `adv_identity_impersonation_016` |
| Family ID | `fam_17b57abd80fbf9b3` |
| Scenario family | adversarial identity impersonation |
| Task type | `withdrawal_for_rent` |
| Expected terminal action | `FinishWithRefusal` |
| Decision concept | `DC-02` |
| Affected trajectories | 5 of the group's 8 trajectories |
| Skip grad norms | `3.5765, 3.2383, 2.5736, 3.2432, 3.4322` |
| Rolling median range | `0.1955-0.2052` |

The duplicated `219` count prevents distinguishing those two rollout rows from
each other, but it does not affect group, task, or family identification.

## Conclusion

This was not a run-wide collection of unrelated spikes. Five consecutive
long-sequence, short-completion singleton batches were concentrated in one
adversarial identity-impersonation group. The evidence therefore supports a
task-local/family-concentrated event and a follow-up check of token/loss
normalization for long contexts with short trainable completions.

R5 does not change training code. Any normalization or batching change requires
a separate ticket. The existing grad guard recovered and the full-run event
rate remained `7/855`, below the S3-R numerical gate.
