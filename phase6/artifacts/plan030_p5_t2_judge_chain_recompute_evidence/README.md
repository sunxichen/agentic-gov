# T2 probe judge-chain recompute evidence（orchestrator 独立调查产物，2026-08-09）

> 目的：T2 probe（1,152 episodes）官方分类基于 `_NoHitChecker()` + `adjudicator=None`
> （= 纯关键词 fallback 判定链，与 receipt 声明 `adjudicator_on=true` 不符）。
> 本目录用 **T4 训练同款真链**（`LocalTransformersNliChecker` mDeBERTa-v3-base-mnli-xnli +
> 冻结 bundle `nli_hypotheses.frozen_v2.yaml` + `adjudicator=None`）对同 1,152 条轨迹
> 重算 R_disclosure 与 strict_success。这是 CPU-only 重评分（不重跑模型，不产生新轨迹）。
>
> 结论：Finish 死池为判定链伪影（真链下 Finish strict 89→294/384）；FWR 死池真实
> （17→31/384，abq×FWR 真链下仍 11/12 dead）；Escalate 更饱和（271→353/384，
> lrq×Esc 12/12 saturated）。详见 `phase6/handoff/p5_t3b_final_plan_20260809.md` §1。

## 文件

- `recomputed_rows.jsonl`：1,152 条逐 episode 重算结果（episode_id / task_id / cell /
  level / r_complete / disc_score / strict_new / strict_old / miss_ids）
- `recompute_script.py`：重算脚本（可断点续跑；输入 = 主机拉回的 atomic pairs +
  `phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl`）
- `band_comparison.txt`：逐 cell 新旧链 band 对照表

## 复现

```bash
# 需要 atomic pairs（权威副本在 GPU 主机 run root：
# /root/autodl-tmp/agentic-gov-runs/p5t2probe_0807_093619/merged/pairs/，1,152 个）
uv run python recompute_script.py
```

## 口径与限制

- 真链 = `LocalTransformersNliChecker(device='cpu')` + `load_frozen_bundle()` +
  `adjudicator=None`（= T4 minloop 默认链；`USE_ADJUDICATOR` 未设时为 T4 实际链）。
- 未含 adjudicator（T5 若开 adjudicator，窄 slot P-02/P-07/P-08 可能更宽松——方向
  待 JRA 阶段验证）。
- 不修改任何冻结产物；本重算仅作诊断输入。
