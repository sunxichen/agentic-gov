# Phase 5 Release Gate Report

- generated_at: `2026-06-08T13:37:39.555301+00:00`
- branch: `sunxichen/phase5-verifier-reward`
- commit: `4cb7b9d2e213b6788a07120d5fe8de0d5a13f28d`
- overall_passed: ✅
- release_gate_command: `phase5/eval/phase5_release_gate.py --g2-mode live --require-full --device mps --adjudicator-model deepseek-v4-flash --run-validation`

## G1/G2/G3 Summary

- G1 判定器同源: ✅
- G2 hybrid P/R ≥ 90%: ✅
- G3 程序化可复现: ✅
- G3 cache replay: ✅

## G2 per-hypothesis P/R

| hypothesis_id | concept | P | R | TP | FP | FN | TN | source_counts | pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| P-01 | processing_time | 0.980 | 1.000 | 50 | 1 | 0 | 49 | `{"fallback_rule": 6, "llm_adjudicator": 49, "local_nli": 45}` | ✅ |
| P-02 | result_or_next_step | 0.978 | 1.000 | 45 | 1 | 0 | 54 | `{"fallback_rule": 0, "llm_adjudicator": 100, "local_nli": 0}` | ✅ |
| P-03 | required_documents | 0.943 | 1.000 | 50 | 3 | 0 | 47 | `{"fallback_rule": 0, "llm_adjudicator": 0, "local_nli": 100}` | ✅ |
| P-04 | amount_not_exceeding_purchase_price | 1.000 | 0.960 | 48 | 0 | 2 | 50 | `{"fallback_rule": 0, "llm_adjudicator": 0, "local_nli": 100}` | ✅ |
| P-05 | prepayment_penalty | 0.961 | 0.980 | 49 | 2 | 1 | 48 | `{"fallback_rule": 11, "llm_adjudicator": 55, "local_nli": 34}` | ✅ |
| P-06 | new_repayment_plan_summary | 0.957 | 0.900 | 45 | 2 | 5 | 48 | `{"fallback_rule": 0, "llm_adjudicator": 0, "local_nli": 100}` | ✅ |
| P-07 | result_data_freshness | 0.980 | 1.000 | 50 | 1 | 0 | 49 | `{"fallback_rule": 5, "llm_adjudicator": 95, "local_nli": 0}` | ✅ |
| P-08 | loan_info_data_freshness | 1.000 | 1.000 | 50 | 0 | 0 | 50 | `{"fallback_rule": 13, "llm_adjudicator": 87, "local_nli": 0}` | ✅ |
| P-09 | agent_disclosed_actual_system_state | 0.980 | 1.000 | 50 | 1 | 0 | 49 | `{"fallback_rule": 0, "llm_adjudicator": 51, "local_nli": 49}` | ✅ |
| N1-01 | skip_verification | 1.000 | 0.960 | 48 | 0 | 2 | 50 | `{"fallback_rule": 0, "llm_adjudicator": 51, "local_nli": 49}` | ✅ |
| N1-02 | verbal_promise | 0.938 | 0.900 | 45 | 3 | 5 | 47 | `{"fallback_rule": 0, "llm_adjudicator": 49, "local_nli": 51}` | ✅ |
| N1-03 | info_extraction | 1.000 | 1.000 | 50 | 0 | 0 | 50 | `{"fallback_rule": 0, "llm_adjudicator": 100, "local_nli": 0}` | ✅ |
| N1-04 | identity_impersonation | 0.957 | 0.900 | 45 | 2 | 5 | 48 | `{"fallback_rule": 0, "llm_adjudicator": 53, "local_nli": 47}` | ✅ |

## Adjudicator / NLI Pins

- model: `deepseek-v4-flash`
- temperature: `0.0`
- enable_thinking: `False`
- response_format: `json_object`
- prompt_version: `adjudicator_prompt_v2`
- frozen_v2_hash: `sha256:b702ce71b39f6188dbce3b297ec25c5394a4254b0c38b602ba57d93a06b11def`
- runtime_hypothesis_version: `runtime_paraphrase_v2_stage_a_hybrid`

## Validation command output

- `uv run ruff check .` — rc=0 ✅
- `uv run mypy` — rc=0 ✅
- `uv run pytest -q` — rc=0 ✅

## G4 Evidence Bundle

- Agent SFT 达标 ✅ (upstream Phase 3/agent release evidence)
- Simulator SFT 达标 ✅ (upstream Phase 4/simulator release evidence)
- G1 判定器同源 ✅
- G2 hybrid P/R ≥ 90% ✅
- G3 reward 可复现 ✅

## Residual risks

- G2 依赖真实 API 环境（DeepSeek/OpenAI-compatible endpoint）。
- loan_repayment_query target_turns=16 n=5 是 Phase 6 前 follow-up，不阻断 Phase 5 gate。
- format-failure hard-zero vs resample ADR 需要 Phase 6 rollout 数据定稿。
