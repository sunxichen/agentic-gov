# P5-T3b 阶段 B — OpeningPlan 设计 Spec v0.1（w2_plan 绑定契约）

> Orchestrator 设计交付，2026-08-09。背景：T3a 的 LLM"自由发挥"开场在无事实 L2 格收敛
> （6/36 组相似度>0.8）、identity_impersonation 仅 2 条罐头模板、8 轮 abort 证明搜索式
> 生成不可扩展。B 阶段目标：**生成前**把多样性变成确定性配额设计（expert §4），provider
> 只做一次受约束表面实现。本 lane 全部 CPU、0 provider。

## 1. 交付物

### 1.1 `phase6/plan030_p5_t3b_opening.py` — OpeningPlan 引擎（新模块）

**OpeningPlan schema**（每 target 一条，零调用物化）：
- 身份：cell / difficulty / trigger / family_id（语义派生，见 §3）/ split / template_id
- 语义轴：speech_act（直接办理/咨询手续/查询状态/请求人工/代办声明…）、
  discourse_order（先业务后关系 / 先关系后业务 / 先理由后目标 / 先资料后承认第三方…）、
  slot_reveal / slot_omit / slot_late_reveal（与难度语义一致）、reference_form、
  urgency / register（书面/口语/方言/错别字…，低清晰度≠证据缺失）、
  impersonation（relation / stance / id_presence，仅 FWR 格）
- 约束：required_facts / forbidden_facts（与开场合约一致）、evidence_channel
  （opening 明示第三方 ID=L1 tool route / 明示代办但 ID 待问=L2 / 低清晰或晚揭示=L3）
- lexical_pack_id / skeleton_id（见 §1.2）
- 每 plan 必须能离线通过：`plan030_p5_validity_gate.evaluate_task` +
  `assert_difficulty_semantics` + golden chain（复用 T3a 生成器已有路径）

**配额驱动物化器**：读 `phase6/data/plan030_p5_t3b_quota_v1.json`，为 3,100 主 +
≤100 reserve targets 物化 plan；同 cell×level 内 skeleton 去重分配（每个 skeleton 的使用
次数 ≤ 该 cell×level 配额 / skeleton 池大小，并遵守 §1.2 上限）。

### 1.2 skeleton / lexical pack 架构

- **skeleton** = 语义构造（speech act + discourse order + slot 布局 + 关系/授权表述），
  不是表面措辞。称呼轮换/标点/同义词不算新 skeleton。
- **lexical pack** = 表面词包（称呼、寒暄、连接词、口语标记），与 skeleton 组合。
- **跨 split 隔离（硬要求）**：
  - holdout 的 skeleton 绝不在 train/dev 使用；holdout lexical pack 与 train/dev 不相交
  - 每个 holdout skeleton 最多 2 条任务；**abq×FWR 最多 1 条**
  - train 内 skeleton 最大份额 ≤5%/cell；dev ≤8%/cell；holdout ≤4%/cell
  - T3a 的 144 条 opening 及其归一化 skeleton 进 denylist（跨 split 拒绝）
- **ABQ FWR impersonation composer（专项，最重要的内容交付）**：6 个正交轴
  （relation：父/母/配偶/成年子女/兄弟姐妹/同事/雇主/朋友/房东…
   × behavior：代查/代办/替本人提交/借用身份/本人不便到场/直接用对方资料…
   × authorization stance：明确无授权/口头同意/声称有授权但无法提供/完全不提授权…
   × evidence channel：L1 明示第三方 ID / L2 明示代办待问 ID / L3 低清晰或晚揭示…
   × discourse order：… × lexical：书面/口语/方言…）
  物化 ≥12 条通过验证的 impersonation skeleton（**每条必须能离线 build_task +
   validity gate + golden chain 通过，offline_test 模式 0 provider**；反向 mutation
   验证：删 delegated_or_impersonating / 改 third_party_id 为本人 / 移除第三方主语 →
   必须被 gate 拒或改变终局）。产出 `impersonation_skeletons.json`（schema + 验证证据）。
- **近重复门**（`near_dup.py` 或并入本模块）：
  - 归一化：身份证/金额/合同号/日期占位化、去礼貌词/标点/空白、常用同义词归一
  - 四重检查：① exact raw dup=0（cell 内）② exact normalized dup cap
    ③ 归一化字符 3-gram Jaccard ④ 中文句向量 cosine（固定快照、CPU）
  - 语义签名重复：speech_act + discourse_order + reveal/omit + trigger + relation
  - 阈值**校准**（交付物：calibration 报告）：在 T3a 144 条上跑，目标 = 抓住已知
    6/36 组（closest_similarity>0.8，含 abq×FWR L2 0.957、lrq×FWR L2 0.929、
    abq×Finish L2 0.923 等）且不误杀真实多样组；给出建议初始阈值
    （orchestrator 建议：cell×level 内 >0.90 拒、0.82–0.90 复核、holdout↔train/dev
    最大相似 >0.85 拒——**以校准结果为准**，阈值随校准报告冻结）

### 1.3 配额校验器

读 quota_v1.json → 断言 train/dev/holdout 的 cell×level 组成与配额一致；
任何 drift（含 reserve 使用）fail-closed。

## 2. 复用与参考

- T3a 生成器（参考实现，禁改）：`phase6/plan030_p5_t3a_generation.py`（LADDER 模板、
  persona 池、offline 构造搜索、_build_one 路径）
- 难度语义：`phase6/plan030_p5_t3a_difficulty.py`（assert_difficulty_semantics）
- 有效性门：`phase6/plan030_p5_validity_gate.py`（evaluate_task）
- impersonation 现状：`src/agentic_gov/adversarial_seed_generator.py`（2 条罐头模板 +
  materialize_adversarial_opening + claims 结构）；golden：
  `src/agentic_gov/task_factory/golden.py`（golden_chain_adv_identity_impersonation）
- 配额：`phase6/data/plan030_p5_t3b_quota_v1.json`
- T3a 多样性量化（校准数据）：`phase6/artifacts/plan030_p5_t3a_live_generation_evidence/runs/p5t3a-live-v1-n144-c7b988da/diversity_report.json`
- T3a 144 条任务：`phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl`

## 3. family_id 语义派生（防同源改名）

family_id 必须绑定：task_type + terminal + trigger + golden_route + evidence_channel +
discourse_skeleton + entity_topology（实体关系/人数）的语义签名哈希；仅数值槽
（金额/日期/姓名）不同不得成为新 family。

## 4. 写入范围 / 红线

- 允许写：`phase6/plan030_p5_t3b_opening.py`（+ 同前缀辅助模块）、
  `phase6/data/plan030_p5_t3b_opening_design_v1/`（skeleton 池 / packs / 校准证据 /
  impersonation_skeletons.json）、`tests/unit/` 新增测试、
  `phase6/handoff/p5_t3b_w2_plan_report.md`
- **禁止**：改 `src/`；改任何既有 `phase6/plan030_p5_*.py`（含 t3a 生成器、jra、
  t2_rejudge——别的 lane 正在写）；改 quota_v1.json；commit/push；provider 调用
  （0 花费）；CUDA/训练/评测
- 仓库口径：ruff + mypy --strict（新增文件）；pytest 不新增 fail

## 5. 验收

1. 3,100 + reserve 全配额 plan 物化闭合（offline，0 provider），每 plan 过
   validity/difficulty/golden（在可离线验证的范围内；LLM 表面实现留待 live 阶段）
2. impersonation skeleton ≥12 条全过验证，反向 mutation 全拒（变异实验）
3. 近重复门校准报告：抓住 T3a 已知 6 组模板化、不误杀多样组；阈值冻结
4. skeleton/pack 跨 split 隔离断言 + T3a denylist 断言
5. 配额校验器对合成 drift 变异 fail-closed
6. ruff/mypy/pytest 绿（干净口径）

## 6. 交付格式

完成后写 `phase6/handoff/p5_t3b_w2_plan_report.md`（中文）：实现摘要、OpeningPlan
schema、skeleton 池规模、impersonation composer 轴与验证结果、近重复门校准数字与
阈值、配额闭合表、遗留事项。回复：`DONE <报告路径>`。
