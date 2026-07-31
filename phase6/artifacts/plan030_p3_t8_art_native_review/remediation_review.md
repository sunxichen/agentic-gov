# P3-T8 ART-native F-ART-01..05 remediation re-review

**Verdict:** `ART_NATIVE_REMEDIATION_READY`  
**Reviewer:** Grok 4.5 high independent (CPU-only / read-only)  
**Generated UTC:** 2026-07-31T04:40:49Z  
**HEAD:** `2dfff0e8b3aa4e8ab3f7d4305e2791fea467cfea` (dirty worktree with ART-native remediation)  
**Parent:** `review_report.json` → `READY_WITH_LOW_FINDINGS`  
**Worker claim:** `f_art_01_05_remediation_report.json` → `CLOSED_ON_CPU`

## Authorization boundary

- Read-only independent re-review.
- Writes **only** additive `remediation_review.json` + this markdown.
- No code edits, remote mutation, receipt approval, CUDA/model/SFT/K8/provider, or commit/push.

## Verdict rationale

All five parent findings **F-ART-01..05 are closed** on actual bytes with fail-closed unit tests. Core scientific contract is reconfirmed (ART native only, one `train_sft`, 288-row order, LR `5e-6`, split runtimes, frozen 14 digests, packet `06dfef40…`, no ART source/env mutation). Focused suite **73 passed**; ruff/mypy scoped **PASS**. No material residual finding; batch size remains an **owner pin** (recommend **2**), not a code blocker.

`BLOCKED` rejected: no silent HF/`labels=input_ids` path, dual-runtime bypass, unbound corrected chat template, or digest drift.  
`READY_WITH_LOW_FINDINGS` rejected: parent lows are remediated; no new process findings invented.

## Resolution table

| ID | Parent sev | Status | What closed it |
|----|------------|--------|----------------|
| **F-ART-01** | medium | **CLOSED** | `cpu_preflight` live-calls `gate_runtime_before_phase` for train+eval (`measure_interpreter` + assets; ART on train) **before** launch approval; later phase gates remain |
| **F-ART-02** | low | **CLOSED** | No empty `InitArgs()` fallback; `load_in_4bit=False` + C15 chat template path/content required with mechanical read-back before register |
| **F-ART-03** | low | **CLOSED** | `bias='none'` explicit on LoRAConfig ctor/dict; read-back; missing bias fails closed |
| **F-ART-04** | low | **CLOSED** | `validate_owner_receipt` requires exact seven `target_modules` + full 11-key `ART_CRITICAL_SOURCE_HASHES` map |
| **F-ART-05** | low | **CLOSED** | Measured `tokenizer_identity_sha256` must equal `bfeb2cd7…` under `require_constants=True` |

### F-ART-01 evidence

- `plan030_p3_t6_executor.cpu_preflight` → dual `gate_runtime_before_phase(..., measure_assets=True, measure_interpreter=True, measure_art=(phase=="train"))`, requires `RUNTIME_GATE_PASS`, records `dual_runtime_preflight`.
- When interpreter path exists: live `measure_interpreter_identity` + compare (binary / pyvenv.cfg / package fingerprint). Path absent → receipt-pinned (laptop-safe).
- `launch_gpua_fwrp.sh` runs `cpu-preflight` **before** `PLAN030_P3_GPUA_LAUNCH_APPROVAL`.
- Tests: `test_f_art_01_cpu_preflight_dual_runtime_fields_present`, `test_f_art_01_cpu_preflight_interpreter_fingerprint_tamper_fails`.

### F-ART-02 evidence

- `build_internal_model_config`: `InitArgs(load_in_4bit=False)` TypeError → `P3T8Error` (no empty InitArgs).
- `assert_internal_config_bindings`: `load_in_4bit is False` + chat template content **or** path must match C15 binding.
- Live train requires `InternalModelConfig`; attaches `_internal_config` before register.
- Test: `test_f_art_02_internal_config_readback_fail_closed`.

### F-ART-03 evidence

- Mapping always has `bias: "none"`.
- `build_lora_config_for_art` passes/setattrs bias and read-backs; dict fallback includes bias.
- Test: `test_f_art_03_lora_bias_explicit_and_readback`.

### F-ART-04 evidence

- Receipt validate: `targets == EXPECTED_LORA_TARGET_MODULES` (7 modules).
- Receipt validate: every `ART_CRITICAL_SOURCE_HASHES` key/value required.
- Defense-in-depth still at train gate (`require_art_native_training_block` / `verify_art_runtime_identity`).
- Test: `test_f_art_04_validate_requires_target_modules_and_art_hashes`.

### F-ART-05 evidence

- `verify_host_assets`: measured `c15.tokenizer_identity_sha256 == EXPECTED_TOKENIZER_IDENTITY_SHA256` (`bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f`).
- Test: `test_f_art_05_measured_tokenizer_identity_constant_pin`.

## Core packet reconfirmation

| Check | Result |
|-------|--------|
| ART native only / no live HF Trainer | PASS |
| Exactly one `await model.train_sft(...)` | PASS |
| Forbidden helpers absent | PASS |
| 288 rows, order 0..287 | PASS |
| LR `5e-6`, 1 epoch, shuffle false, constant schedule | PASS |
| Dual runtimes (ART train / vLLM eval) + split shell timeouts 5400 / 14400 / 19800 | PASS |
| Frozen 14 digests | **MATCH** (composition `6aeb5299…`) |
| Packet bundle SHA | `06dfef40d24a4ce4ffb1915ca37e35314e6c3be57b595b70dc30034c2d500abf` |
| Corrected C15 tokenizer/chat/tree + simulator pins | PASS |
| ART dirty-tree hash bind (e7606bf, 11 critical sources); no source mutation | PASS |
| LoRA rank/alpha/dropout/bias/targets/load_in_4bit | PASS |
| Worker module file SHAs vs worktree | **all MATCH** |

## Batch size recommendation

**Recommend owner pin `training.batch_size = 2`.**

- Matches ART 0.5.18 audited auto/default.
- No accumulation in this `train_sft` binding.
- Dynamics note (not a blocker): batch 2 ⇒ ~144 steps vs historical LF effective-16 ~18 steps.
- Code already refuses silent default; receipt must carry explicit positive int.

## Tests / lint (this re-review)

```
pytest tests/phase6/test_plan030_p3_t8_art_native.py \
       tests/phase6/test_plan030_p3_t8_driver.py \
       tests/phase6/test_plan030_p3_t6_packet.py -q
→ 73 passed in 42.87s

ruff check <patched modules + focused tests> → All checks passed
mypy --follow-imports=silent <patched T8/T6 modules> → PASS
```

Phase6 full suite not re-run (worker: 1235 passed).

## Owner gate items (exact)

1. **OG-01** (required): Pin `training.batch_size` positive int — **recommend 2**.
2. **OG-02** (required): Live-fill `train_interpreter_identity` under ART `.venv` (path + binary + pyvenv.cfg + package fingerprint).
3. **OG-03** (required): Live-fill `eval_interpreter_identity` under `vllm_runtime` `.venv`.
4. **OG-04** (required): Confirm ART dirty-tree critical source hashes; do not clean/edit ART.
5. **OG-05** (required): Confirm corrected C15/simulator host measures.
6. **OG-06** (required): New empty `RUN_ROOT`; set `OWNER_RECEIPT` + SHA; clean implementation commit when ready.
7. **OG-07** (required): Separate `OWNER_APPROVAL` + `LAUNCH_APPROVAL` only after OG-01..06; no CUDA/SFT/K8 before.
8. **OG-08** (optional): Acknowledge batch=2 step-count dynamics vs LF effective-16.

## Governance red lines observed

- Additive review artifacts only; frozen packet data untouched.
- No CUDA / model / SFT / K8 / provider / remote / commit.
- Generalization floor / same-policy / bounded recovery not reopened (3520 ceiling; no C15 probe rerun; no Bridge/GRPO/C20/C25).

## New findings

None material.
