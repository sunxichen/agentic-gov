# Phase 3 SFT Monitoring / Release Checklist

## Agent SFT training signals

Track these per run/checkpoint:

1. **train_loss**: should decline smoothly; sharp oscillation usually means LR too high or bad packing/masking.
2. **eval_loss / eval_runtime** on `agent_sft_val`: diagnostic only; do not use as release gate.
3. **format compliance (L1)** on generated eval_holdout next turns: hard gate `>= 0.95`.
4. **action_type distribution**: watch collapse to a single action type (commonly over-asking `Ask_User`).
5. **Call_API tool correctness**: `tool_name_accuracy`, `tool_args_exact_match`, `tool_args_field_f1`.
6. **contrast/naturalized behavior**: `pair_divergence_rate`, `pair_correctness_alignment`, `naturalized_consistency`.
7. **qualitative samples**: inspect `<analysis>` for real reasoning, correct refusal/escalation boundaries, and amount/id formatting.
8. **L3 scripted replay**: hard gate `strict_success_rate >= 0.55`, `hard_violation_rate <= 0.05`.

## Required artifacts per checkpoint

```text
<eval_run>/
├── generated.jsonl                 # vLLM next-action generations
├── gold.jsonl                      # gold next assistant turns
├── manifest.jsonl                  # per-case metadata for pivots
├── l1_report.json
├── l2_report.json
├── l3_scripted_detail.jsonl
├── l3_report.json
└── phase3_exit_gate_report.json
```

## Phase 3 Agent release gate

Run:

```bash
python -m phase3.eval.phase3_exit_gate \
  --l1-report <eval_run>/l1_report.json \
  --l2-report <eval_run>/l2_report.json \
  --l3-report <eval_run>/l3_report.json \
  --out <eval_run>/phase3_exit_gate_report.json
```

Hard pass criteria:

| Metric | Gate |
|---|---:|
| `L1.format_compliance_rate` | `>= 0.95` |
| `L2.next_action_generation.action_type_accuracy` | `>= 0.85` |
| `L3.scripted_replay.strict_success_rate` | `>= 0.55` |
| `L3.scripted_replay.hard_violation_rate` | `<= 0.05` |

## Simulator SFT in Phase 3

Phase 3 starts Simulator SFT and should produce a usable Qwen3-4B LoRA checkpoint.
Simulator quality gate (RPCR/persona consistency/naturalness) belongs to Phase 4, not the Agent Phase 3 exit gate.
