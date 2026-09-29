# P3-T8 Driver Wiring Independent Review

**Verdict:** `READY_WITH_LOW_FINDINGS`  
**Self-hash:** `aae4064a9049cbb80268ceee8f79aa1994447af77e3f19b2ebf56e645df376ad`  
**Mode:** CPU-only, read-only (additive review artifact only)  
**HEAD:** `a7154aa006de6704e2c07baf3202027d83203a73`

## Summary

CPU-side P3-T8 train/eval driver wiring is scientifically faithful to the frozen 288-row composition, 3520-episode same-policy schedule contract, LoRA lineage pin 128/64, fail-closed owner gates, and exit-4 pre-launch behavior. Live K8 remains an honest fail-closed stub pending factory injection; wall-clock cannot interrupt HF Trainer.train() mid-call. No blocker/high. Frozen 14 digests byte-identical; packet bundle updated only via allowed script edits.

## Findings

| ID | Severity | Summary |
| --- | --- | --- |
| F-T8-01 | medium | Train wall-clock does not interrupt `Trainer.train()` mid-call |
| F-T8-02 | medium | Live K8 backend is a pure fail-closed stub (no silent fakes) |
| F-T8-03 | low | Silent chat-template fallback in live PEFT path |
| F-T8-04 | low | Pipeline sft/k8 flags follow dry-run boolean, not execution facts |
| F-T8-05 | low | `_live_train_fail_closed_stub` name misleading (real PEFT path) |
| F-T8-06 | low | Packet bundle SHA updated to `6f6ff27d0bf8bce3…` (scripts only; task_packet unchanged) |

## LoRA 128/64 assessment

**PASS.** Lineage pin rank=128 / alpha=64 is correct against `Phase6ModelConfig`, `qwen3_4b_lora_r128` path naming, and historical `adapter_config.json` (`r=128`, `lora_alpha=64`). Resolution order: owner receipt → adapter_config → lineage pin → fail-closed. Receipt override slot works. Closes F-T7-04 for rank/alpha.

## Eval-factory recommendation

**Dedicated T8 factory reusing shared primitives — do not wholesale reuse** `plan030_s1_hardval_eval_executor`.

Must match for legitimacy: checkpoint trees (C15 + C15-FWRP), tokenizer/chat-template, live policy `fea82a0b…`, verbatim P3 schedule task/K/seeds, simulator trees, Reward-v3 `5482babb…`, T9 report fields, fixed interpreter, provider budget 0.

## Packet bundle / frozen integrity

- **packet_sha256:** `6f6ff27d0bf8bce3f8414508313b498c4775fa0c9caf26406e2910857395b0a5`
- **task_packet.md:** unchanged vs HEAD (`0630c9c1fc332dd553db08ce4ded356b750b79d6488fa95c6ffca488402e795d`)
- **14 packet data digests:** ALL MATCH (independent recompute)

## Checks run

Focused pytest **22 passed**; ruff/format PASS; plain mypy PASS; no full `tests/phase6` suite; no CUDA/SFT/K8/provider.

## Paths written

- `phase6/artifacts/plan030_p3_t8_driver_review/review_report.json`
- `phase6/artifacts/plan030_p3_t8_driver_review/review_report.md`
