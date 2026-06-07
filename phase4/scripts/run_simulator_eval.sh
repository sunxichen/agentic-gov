#!/usr/bin/env bash
set -euo pipefail

# Aggregate Phase 4 simulator component reports and run exit gate.
# Full GPU rollout jobs should produce the four component reports first:
#   rpcr_report.json, instruction_report.json, persona_report.json, termination_report.json

RPCR_REPORT=${RPCR_REPORT:-phase4/eval_result/rpcr_report.json}
INSTRUCTION_REPORT=${INSTRUCTION_REPORT:-phase4/eval_result/instruction_report.json}
PERSONA_REPORT=${PERSONA_REPORT:-phase4/eval_result/persona_report.json}
TERMINATION_REPORT=${TERMINATION_REPORT:-phase4/eval_result/termination_report.json}
OUT_DIR=${OUT_DIR:-phase4/eval_result}

python -m phase4.eval.simulator_eval_harness \
  --rpcr-report "$RPCR_REPORT" \
  --instruction-report "$INSTRUCTION_REPORT" \
  --persona-report "$PERSONA_REPORT" \
  --termination-report "$TERMINATION_REPORT" \
  --out-dir "$OUT_DIR"
