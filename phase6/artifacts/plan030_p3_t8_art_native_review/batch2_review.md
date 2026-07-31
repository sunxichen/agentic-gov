# PLAN030 P3-T8 — Owner Batch=2 Pin Mechanical Review

**Verdict: `BATCH2_PIN_READY`**

| Field | Value |
| --- | --- |
| Report ID | `PLAN030-P3-T8-ART-NATIVE-BATCH2-OWNER-PIN-REVIEW` |
| Generated (UTC) | 2026-07-31T04:55:24Z |
| Reviewer | Grok 4.5 high independent (CPU-only, read-only) |
| HEAD | `2dfff0e8b3aa4e8ab3f7d4305e2791fea467cfea` |
| Parent verdict | `ART_NATIVE_REMEDIATION_READY` |
| Packet SHA-256 | `ea93743295b483e62bf7b6eb7e8face1ee671b3508002d8eedad14da51a5b95f` |

## Authorization boundary

Read-only mechanical review of the owner-selected **exact `train_sft` batch_size=2** pin delta after remediation. Writes **only**:

- `phase6/artifacts/plan030_p3_t8_art_native_review/batch2_review.json`
- `phase6/artifacts/plan030_p3_t8_art_native_review/batch2_review.md`

No code, remote, receipt approval, CUDA/model/SFT/K8/provider, or commit/push.

## Mechanical checklist

| Check | Result |
| --- | --- |
| Exact constant `ART_TRAIN_SFT_BATCH_SIZE = 2` | **PASS** |
| Receipt template emits `batch_size=2` (+ accum=1, steps=144) | **PASS** |
| Live validation rejects missing / auto / 1 / 16 (and 0) | **PASS** |
| ART `TrainSFTConfig` receives `{lr: 5e-6, batch_size: 2}` only | **PASS** |
| No gradient accumulation (`steps=1`; no accum field passed) | **PASS** |
| Optimizer steps mechanical `288 / 2 = 144` | **PASS** |
| LR / epoch / sample order unchanged | **PASS** |
| `task_packet.md` ↔ worker evidence agree | **PASS** |
| Frozen 14 packet-data digests | **MATCH** (composition `6aeb5299…`) |
| Prior independent review artifacts untouched | **PASS** |
| Architecture non-regression (single `train_sft`, no HF live path) | **PASS** |
| Focused tests | **76 passed** |
| Ruff (patched modules + focused tests) | **PASS** |

## Batch-pin surface (code)

- `phase6/plan030_p3_t6_common.py`: `ART_TRAIN_SFT_BATCH_SIZE=2`, `ART_TRAIN_SFT_GRADIENT_ACCUMULATION_STEPS=1`, `ART_TRAIN_SFT_OPTIMIZER_STEPS = 288//2 = 144`
- Receipt template (`build_owner_receipt_template`) emits those three fields
- `validate_owner_receipt` + `require_positive_batch_size` require exact pin 2
- Adapter: `build_train_sft_config_kwargs` / `assert_train_sft_config_bindings` / `run_art_native_train_sft` all fail-closed on non-2; kwargs surface has no accumulation field; read-back refuses non-1 if exposed
- Train driver plan + result + identity JSON all record batch=2 / steps=144 / accum=1

## Packet / evidence

- **Packet bundle SHA-256:** `ea93743295b483e62bf7b6eb7e8face1ee671b3508002d8eedad14da51a5b95f` (remeasured = worker evidence)
- **task_packet.md:** exact batch **2**, no accumulation, **144** optimizer steps, LR 5e-6, order 0..287
- Worker report `PLAN030-P3-T8-ART-NATIVE-BATCH2-OWNER-PIN`: `EXACT_ART_TRAIN_SFT_BATCH_SIZE_2`, rejects `[1,16,0,auto,null]`
- Module file hashes: **exact match** to worker evidence `hashes.json`

## Frozen 14 digests

All 14 `REQUIRED_PACKET_DIGEST_RELS` match evidence ledger under `phase6/data/plan030_p3_t6_packet_v1/`. Composition pin unchanged: `6aeb5299c7cb8eea8d430047d1603f53e3c9d94028ac5291ee077e1c275b4132`.

## Prior reviews (untouched)

| Artifact | SHA-256 |
| --- | --- |
| `review_report.json` | `d83255528f933f9ade9b5ae0135c98bc037506c8c0ec7bec55fed70af2793a90` (= `hashes.json`) |
| `review_report.md` | `caa67b58f25d9a5d44199d927196859db01ddc43d1ee81ca0aeb408c469c0c49` (= `hashes.json`) |
| `remediation_review.json` | `286a57bc93fc23fbdadef8eaab71a567263e5dfc2dda883f6ae682406ec4deb5` |
| `remediation_review.md` | `27015031074c48155298f7b2bf3942c6d4c377a1627904fbbd5207ff9b82df9c` |

## Remaining owner gates (exact)

| ID | Status | Item |
| --- | --- | --- |
| **OG-01** | **CLOSED_IN_CODE_AND_TEMPLATE** | `training.batch_size` exact **2** |
| **OG-02** | REMAINING | Measure train interpreter fingerprints under ART `.venv` |
| **OG-03** | REMAINING | Measure eval interpreter fingerprints under `vllm_runtime` `.venv` |
| **OG-04** | REMAINING | Confirm host ART dirty tree critical SFT source hashes |
| **OG-05** | REMAINING | Confirm corrected C15 / tokenizer / chat / simulator tree pins on host |
| **OG-06** | REMAINING | Empty absolute `RUN_ROOT` + owner receipt SHA + clean implementation commit |
| **OG-07** | REMAINING | `PLAN030_P3_GPUA_OWNER_APPROVAL=1` then `LAUNCH_APPROVAL=1` only after OG-01..06; no CUDA/SFT/K8 before |
| **OG-08** | optional ack | Dynamics: batch=2 ⇒ **144** optimizer steps (≠ historical LF effective-16 ≈18 steps) |

## Verdict rationale

Owner pin batch=2 is fully bound in constant, receipt template, multi-layer live validation, ART `TrainSFTConfig` kwargs/read-back, and mechanical optimizer-step derivation. Packet and evidence agree; frozen 14 digests match; prior independent reviews are intact; focused suite 76/76 + ruff PASS. **No blocker** → `BATCH2_PIN_READY`.

Execution remains unauthorized until remaining owner gates OG-02..07 (and optional OG-08 ack).
