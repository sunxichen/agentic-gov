# PLAN030-S1 HardVal SFT vs C15 Dual-Checkpoint Eval Packet

> **需 owner 批准后方可执行。**
>
> **GPU / CUDA / K8 rollout is NOT authorized by the existence of this packet.**
>
> CPU freeze + preflight only until owner issues an explicit written approval receipt.

## Goal

Answer whether **C15** generalizes beyond the training distribution relative to the
**SFT** merged base on the held-out panel:

- Source: `phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl` (180 rows, **read-only**)
- Prime panel: exclude 4 invalid `loan_repayment_query × frozen_sealed_account` tasks
- Eval shape: **176 tasks × K=8 × 2 arms = 2816 episodes**
- Primary scientific split: **trained families** vs **held-out families**

This packet does **not** authorize training, admission, C20/C30, or any mutation of
`hard_val_v1`.

## Owner gate (hard)

Before any GPU process:

1. Written owner approval (ticket / chat / receipt path + sha256).
2. Launch scripts require **`--i-have-owner-approval`** **and**
   `PLAN030_S1_HARDVAL_OWNER_APPROVAL=1`.
3. Re-validate checkpoint identity hashes (see TODO list below).
4. Confirm CPU freeze hashes match the receipt in
   `phase6/artifacts/plan030_s1_hardval_eval_freeze_evidence/`.

If any check fails → **exit non-zero, do not start vLLM**.

## Inputs (read-only)

| Artifact | Path | Notes |
| --- | --- | --- |
| hard_val_v1 tasks | `phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl` | fail-closed; never rewrite |
| Prime exclusion | `phase6/data/plan030_hard_val_v1_prime/` | 4 excluded + 176 skeleton |
| Eval freeze | `phase6/data/plan030_s1_hardval_eval/hardval_eval_execution_freeze.json` | schedule 2816 |
| Reward-v3 | binding `sr5-final-prepared-pool-k8-v3-r1` / config sha from runtime module | same as C15 re-K8 |

Record actual sha256 values from the CPU freeze receipt after `--write`.

### Exclusion rule (frozen)

- `task_type == loan_repayment_query`
- `metadata.synthesis_hints` contains `synthesis_dimension:frozen_sealed_account`
- Cross-check: `expected_terminal_action == Escalate`
- Action: **exclude only, do not relabel** (owner decision; v1 purity)
- Fail-closed counts: excluded **4**, panel **176**

## Checkpoint identity

### Arm `sft`

| Field | Value | Status |
| --- | --- | --- |
| Path | `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` | known path |
| Merged tree sha256 | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` | pinned (merge base) |
| Content sha256 | `TODO_OWNER_MUST_SUPPLY_SFT_MERGED_CONTENT_SHA256` | **owner must fill** |
| Serving | merged SFT base, **no** agent LoRA | required |

### Arm `c15`

| Field | Value | Status |
| --- | --- | --- |
| Path | `/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16` | known path |
| Checkpoint content sha256 | `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390` | pinned |
| Merged tree sha256 | `78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f` | pinned |
| Run | `c0c15_0724_084538` / `0015` | pinned |
| Serving | offline merged full BF16, **no** `enable_lora` | required |

Any identity mismatch at execute time → refuse.

## Family bucketing (report required)

**Trained families** (C15 training distribution):

- `bank_not_linked`
- `contract_not_filed`
- `impersonation_template` (if present; hard_val_v1 may be empty)

**Held-out families** (generalization face):

- `frozen_observable`
- `contract_buyer_mismatch`
- `combined_loan`
- `loan_overdue`

Report must also keep **other** (mostly Finish) separate.

### Actual held-out counts on 176 panel (verified from data)

Documented 030 note said 19+12+3+3=37; **live hard_val_v1 yields**:

| Family | Count (after exclude-4) |
| --- | ---: |
| `frozen_observable` | **20** |
| `contract_buyer_mismatch` | **12** |
| `combined_loan` | **3** |
| `loan_overdue` | **3** |
| **Total held-out** | **38** |

Use the live counts in all S1 reports (do not force 37).

## Execution shape (2816 episodes)

Recommended (mirrors C15 re-K8 dual-GPU pattern, arms sequential):

1. **Arm SFT**: 176 × 8 = 1408 episodes
   - GPU0 shard: 88 candidates × 8 = 704
   - GPU1 shard: 88 candidates × 8 = 704
2. **Arm C15**: same panel / K / contract, 1408 episodes, same partition
3. Merge pairs per arm → detail JSONL with `checkpoint_arm`, `strict_success`,
   `trigger_family`, `family_bucket`, `validity=valid`
4. CPU report: `python -m phase6.plan030_s1_hardval_eval_report`

**Pairing meaning:** same tasks, K, reward, simulator, and rollout contract across arms.
Not free_rollout RNG-seed identity.

**Do not** pool valid/invalid into one 0/N. Invalid tasks are already excluded from
the 176 panel; if any invalid rows reappear in detail inputs, the report fail-closes.

## Success / failure criteria

### Success (scientific)

- Full 2816 episodes complete with identity receipts
- Report produced with trained vs held-out buckets
- Per-stratum tables: action × family × validity
- Bootstrap CI via `paired_checkpoint_eval.family_clustered_bootstrap_ci` (k=8)

### Fail-closed (operational)

- Missing owner approval flag/env
- hard_val_v1 bytes drifted from freeze input sha
- Schedule length ≠ 2816 or arm counts ≠ 1408+1408
- Checkpoint tree/content sha mismatch
- Report attempts to mix invalid into primary pool

### Not in scope

- Relabeling the 4 excluded tasks
- hard_val_v2 generation
- Training / C20 / admission

## Scripts

| Script | Role |
| --- | --- |
| `phase6/plan030_s1_hardval_eval_freeze.py` | CPU prime + freeze |
| `phase6/plan030_s1_hardval_eval_report.py` | CPU stratified report |
| `launch_hardval_eval.sh` | remote GPU launcher (**owner gate**) |
| `sync_and_launch_local.sh` | laptop sync; launch only with approval |

## Owner TODO checklist (must complete before GPU)

- [ ] Written approval path + sha256
- [ ] Fill `SFT checkpoint_content_sha256` and re-verify tree sha
- [ ] Re-verify C15 content + merged tree sha on the CUDA host
- [ ] Confirm dual-GPU free and no concurrent training job
- [ ] Confirm freeze receipt hashes match repo
- [ ] Decide sequential arms vs two hosts (weights must never mix mid-process)

## Zero-GPU preparation status

This packet and the freeze/report modules are prepared under a **zero GPU** rule.
Preparation scripts import only stdlib + phase6 CPU helpers (canonical JSON / sha /
paired metric builders). They do **not** import torch, vLLM, or ART on the execute path
of freeze/report.

## Stop

After dual-arm K8 + CPU report: **stop**. Do not start C20/C30/training.
