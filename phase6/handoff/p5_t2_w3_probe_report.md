# P5-T2 lane 3 报告 — `w3_probe`：probe packet + headroom 分析 + SD/DEFF 重估 + 再定 n 执行器

- 任务：`phase6/plan030_p5_t2_probe_spec.py`（packet/preflight/receipt/verify）+ `phase6/plan030_p5_t2_headroom.py`（headroom/SD/DEFF/再定 n/自检/预注册预测）
- worktree：`agentic-gov-wt/p5-t2-probe`（分支 `p5-t2-probe`），仅写入 brief §5 授权路径
- 交付状态：**CPU-only 全绿**；0 GPU / 0 模型加载 / 0 provider / 0 训练 / 0 评测；未 commit / 未 push；未改任何既有文件
- 上游事实增量：已并入 **addendum A（2026-08-07，训练侧覆盖矩阵）** 的只读事实与报告要求

---

## 1. Packet 关键 pin 清单（`probe_request_packet.json`）

**硬 pin（固定值，写在 packet 里）**

| 组 | 字段 | 值 | 来源 |
|---|---|---|---|
| 臂 | `arm.checkpoint_identity` | `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720` | 见下 "ckpt720 标识符" |
| K | `k` | 8 | `contract.K_EPISODES`（只读 import） |
| 采样 | `agent_temperature / agent_top_p / agent_max_tokens` | 1.0 / 0.95 / 1024 | `sr6_c15_rek8_executor.py` 冻结后端配置（生成 precision 证据所用 arm-A K8 的同一家族） |
| 采样 | `simulator_temperature / top_p / max_tokens` | 0.6 / 0.9 / 512 | 同上 |
| 采样 | `max_turns / episode_concurrency / pass_criterion` | 15 / 8 / `strict_success` | 同上 |
| 采样 | `seed_strategy` | `seeds_recorded_in_pair_never_consumed_by_backends` | 同上（历史 `sampling_claim` 一致：独立采样，非 seed-paired，非 replay 等价） |
| judge | `reward_formula_version / weights` | `phase6_reward_v3_terminal_gated_outcome`；R_complete 0.65 / R_disclosure 0.35 | v3 config binding（`v3_config_binding.py` 的 `_V3_WEIGHTS`） |
| judge | `adjudicator_on` | **True（事故护栏）** | 历史 `no_adjudicator_configured` → R_disclosure 恒 0；packet 显式 pin True 并要求训练侧一致 |
| judge | `adjudicator_model / temperature / enable_thinking / response_format / prompt_version / premise_strategy` | `deepseek-v4-flash` / 0.0 / False / `json_object` / `adjudicator_prompt_v1` / `per_assistant_message_max` | `agentic_gov.reward.schemas.RewardConfig` v3 默认字段 |
| judge | `judge_config_sha256` | `5482babb…c9669aba9` | `c15rek8_0724_102800/classification_report.json` 的 `config_sha256`（binding id `sr5-final-prepared-pool-k8-v3-r1`）；发射前必须与训练侧 binding 复核（parity assertion，不匹配即 fail-closed） |
| 覆盖 | `cell_coverage.min_per_cell` | 15（`--min-per-cell` 可调） | board B1（12×15 ≈ 150–180 pilot 任务） |
| 预算 | `budget_projection` | episodes = n_tasks × 8；sessions = ceil(episodes/6000)；caps = 2,000 episodes / 1 session | 算式+上限；超限即拒绝出 packet |
| 清单 | `task_manifest.source_sha256 / manifest_sha256 / rows` | 逐字节 pin | 输入文件内容 pin（非活体 digest） |

**约束而非固定值（Rule 3）**：`run_root_constraint = {prefix: "PLAN030-P5-T2-PROBE-", directory_must_be_empty: True}` —— 不 pin 具体 run root、不 pin 时间戳；`arm.remote_path_pinned = False`（远程 checkpoint 路径是 launcher 时绑定，不写入 packet）。

**parity_assertions（17 条）**：采样字段（agent/simulator/max_turns/pass_criterion/rollouts_per_task/seed_strategy）必须训练侧=评测侧、双臂一致；judge 字段（formula/weights/adjudicator_on/adjudicator_model/temperature/prompt_version/judge_config_sha256）必须训练侧=评测侧、双臂一致。本 probe 单臂，字段结构已为 T5 双臂预留。

**ckpt720 标识符 —— 已找到权威来源（不是待确认项）**：
1. 契约内 pin：`contract.start_termination.grpo_start_checkpoint == "pre-RL SFT ckpt720"`（D-P5-OWNER-3，GRPO 起点，禁用 C15-FWRP2）；
2. S4-R2 时代冻结 probe 身份：`phase6/cuda-packets/S4-R2-SR3-K16-S1-RECHECK` 与 `S4-R2-SR5-COMBINED-K8-PROBE` 均 pin `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720`，且正是 precision 证据所读 sr5/sr6 K8 分类报告的 arm A（SFT ckpt720）。
packet 内 `identity_sources` 字段记录了以上两条来源。远程路径 `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720` 只作为 launcher 绑定，不进 packet。

**fail-closed 演示**：缺 1 格（12 格不全）→ `ProbeSpecError`；清单含 1 条无效任务（ghost impersonation）→ 拒绝；缺 owner receipt → 任何可发射路径 `BLOCKED_FAIL_CLOSED`；run root 非空 → 拒绝。

**owner receipt 语义**（参照 `plan030_p4_t5_diagnostic_k8_preflight.py`）：receipt 是 orchestrator 记录、绑定 packet self-hash 的独立工件；`owner_signature = "NOT_PRESENT_NOT_FORGED"`，禁止伪造签名与时间戳；`probe_owner_receipt.template.json` 是未签名模板（`TEMPLATE_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`），永不可当 receipt 用。单元测试用结构合法的合成 receipt 验证 READY 路径（测试专用，绝不落盘为授权）。

---

## 2. Headroom 分类与 kill-point 判据（冻结定义）

**K=8 带（闭区间边界，`classify_count`）**：
- `dead_pool` = 0/8（死池）
- `one_of_eight` = 1/8
- `learnable_band` = 2–6/8（可学带）
- `saturated` = 7–8/8（饱和，如 identity-FWR ~85.7%）

**逐 cell 输出**：成功数分布、band 计数、`pass_at_8`（= 平均(count_i)/k，K8 strict-success 概率）、headroom verdict、难度建议。

**headroom verdict 规则**（冻结）：learnable==0 → `DEAD_POOL`（dead≥saturated 时）否则 `SATURATED`；learnable>0 → `TRAINABLE`（learnable > dead+saturated）否则 `MIXED`。

**难度建议（只允许证据可达性，C2 红线随每条建议输出）**：dead 份额主导 → `L1`（判别证据第一步工具报错即暴露）；saturated 份额主导 → `L3`（证据晚出现/低清晰度）；1/8 份额主导 → `L2`（一次正确追问触发）；否则 `KEEP`。**绝不建议删证据或降判据。**

**kill-point（owner 开工门，机械输出）**：8 个非 Finish cell（Escalate/FWR × 4 task_type）中 ≥ `min_signal_cells`(=8) 个 cell 各有 ≥ `min_learnable_tasks`(=1，可配) 条任务落在 2–6/8 带 → `pass=true`。7 格有信号 → false；8 格 → true（单测锁定）。

**addendum A 联动字段**（kill-point 输出内，诊断性质，不改任何 gate 阈值）：
- `b4_dead_nonfinish_cells`：无可学带任务的非 Finish cell 清单；
- `g5_slack_cells` = 8 − dead_nonfinish − G5_REQUIRED(6)（从 `contract.RARE_ACTION_CELL_BREADTH_REQUIRED` 读）。死 2 格 → slack=0（剩余 6 格必须全清 LB>0）；死 1 格 → slack=1；死 0 格 → slack=2。slack ≤ 0 即 G5 无余量。
- 附注：这是 probe 校准信号，不是 G5 判决本身（verdict 在 holdout 上由 `plan030_p5_verdict` 算）；阈值变更属 owner 决策，本模块不触碰。

---

## 3. 再定 n 执行器（接受 v2 §5，floor-governs）

逐层调用 `plan030_p5_precision` 的 `n_for_superiority` / `n_for_collapse_detect` / `n_for_ni`，z/power/delta/floor 全部从 `contract.RESIZE_LAYERS` 读取（禁止写死），并输出与 `contract.resolve_layer_n` 的逐层 cross-check（全部一致）。

**规划 SD（契约值）下的执行结果**：

| 层 | gate | formula_n | floor | final=max | 实际功效 |
|---|---|---|---:|---:|---:|
| escalate_cell | superiority @+9pp 双侧95% | 25 | 50 | **50** | 0.981 |
| fwr_cell | superiority @+9pp 悲观 SD | 99 | 100 | **100** | 0.805 |
| finish_cell | G6 塌方检出 @10pp 95% | 83 | 100 | **100** | 0.978 |
| finish_terminal | NI @δ=0 单侧95% | 275 | 400 | **400** | 0.990 |

→ **holdout = 1,000；T5 = 16,000 episodes**。回归测试精确回到 owner 配额（Esc 50 / FWR 100 / Finish 100 → 1000 / 16000），并复现接受侧验证事实（0.978 / 0.990，±5e-3 内）。`requires_owner_decision = false`。

**抬高 SD 测试**：人为把 fwr SD 抬到 0.5 → formula 243 > floor 100 → `final_n > floor` 且 `requires_owner_decision = true`、holdout > 1,000、T5 > 16,000。任何 sd override 必须带 `caliber`+`source`（无标签即报错，防 v1 口径混用事故重演）。

**敏感性网格**（Finish NI，δ_assumed × DEFF）：δ=0/DEFF1.0 → 275；δ=0/DEFF1.25 → 344；δ=−1.64pp/DEFF1.0 → 609；δ=−1.64pp/DEFF1.25 → 762（tripwire 档；接受侧记录的 435/cell 是按 80% power z 算的，已注明为参考不重算）。

**自检基线（`resize_rule_execution.json`，明确标注 `SELF_CHECK_NOT_PROBE_RESULTS`）**：用历史 148 对双臂数据跑：规划 SD 列精确回到 1000/16000；历史经验双臂 SD_Δ 列（Esc 0.158 / FWR 0.156 / Finish 0.232）也全部落到 floor 之下 → 1000/16000、无抬高。含义：**契约规划 SD（尤其 FWR 0.319 悲观值）比历史观测保守**，当前配额由地板主导。

---

## 4. SD_Δ 假设（诚实声明，`probe_sd_delta_position`）

- **单臂 probe 能给**：每层 `SD_A`（per-task 率 SD）+ 基线率 + mid-band（2–6/8）口径，均标注 caliber 与 n。历史自检路径给出的对照：总体 SD_A=0.285、Escalate 0.304、FWR 0.204、Finish 0.246；mid-band 0.164。
- **单臂 probe 不能给**：`SD_Δ`（= SD(rate_B − rate_A)）需要臂 B 方差 + 双臂相关（共享任务难度）。**已作废的 `SD_Δ ≤ √2·SD_A` 上界被显式禁用**（`voided_bound` 字段声明了 SD_B=0.363 > SD_A=0.285 的作废理由）。
- **采用口径**：主定尺寸沿用契约分层规划 SD（0.158 / 0.319 / 0.252，110 行有效池，D-P5-OWNER-10），直到双臂数据（T5 或双臂 probe）重估；probe 的 SD_A 仅用于监控，**不替代 SD_Δ**。若某层 probe SD_A 与规划 SD 大幅偏离 → 报告/owner 决策，不静默重定尺寸。敏感性网格（§3）已按要求给出 δ=0 / −1.64pp × DEFF 1.0/1.25。
- 诚实结论原文：probe 无法定 SD_Δ，需要双臂数据或沿用既有规划值 —— 采用后者，并保留前者在 T5 重估的入口。

---

## 5. addendum A 交付：预注册预测（`pre_probe_predictions.json`）

训练行数直接从 `phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix.json` 的 `matrix_full` 逐 cell 汇总（base+booster），并与 addendum A2 参考值逐 cell 交叉核对 —— **12/12 全部一致**（crosscheck_match 字段）。

**预注册映射规则**（选以复现 addendum A5 措辞）：训练行 0–9 → `dead_or_rare`；10–49 → `rare_1_3_of_8`；50–199 → `learnable_2_6_of_8`；200–500 → `learnable_high`；>500 → `saturated_7_8_of_8`。

| cell | 训练行 | 预测带 |
|---|---:|---|
| abq×Escalate | 0 | **dead_or_rare**（死池/极稀） |
| abq×FWR | 7 | **dead_or_rare**（死池/极稀） |
| rent×FWR | 31 | rare_1_3_of_8 |
| lrq×FWR | 86 | learnable_2_6_of_8 |
| purchase×FWR | 103 | learnable_2_6_of_8 |
| purchase×Escalate | 230 | learnable_high |
| rent×Escalate | 306 | learnable_high |
| lrq×Escalate | 407 | learnable_high |
| abq×Finish | 385 | learnable_high |
| purchase×Finish | 356 | learnable_high |
| lrq×Finish | 678 | saturated_7_8_of_8 |
| rent×Finish | 1532 | saturated_7_8_of_8 |

**后果预览（pre-registered，非判决）**：预测死池非 Finish 格 = `abq×Escalate` + `abq×FWR` → **G5 slack = 0**（剩余 6 格必须全清 LB>0）、**B4 kill point 直接 FAIL**（8−2=6 < 8）。headroom 分析器在真实 probe 结果上输出逐 cell `prediction_comparison`（预测带 vs 实测主导带，match/mismatch，描述性、不改门）。

**难度配比建议表**（默认实现仍按 L1/L2/L3 均分，不自行改默认；调整由 orchestrator 看到 probe 数据后决定）：
- 偏 **L1**（训练供给 <50 行，证据第一步暴露才可能进 2–6/8）：abq×Escalate、abq×FWR、rent×FWR；
- 偏 **L3**（训练供给 >500 行，极易饱和，L1 无信息量）：lrq×Finish、rent×Finish；
- 其余均衡。

**先验风险显式标注（报告义务）**：abq×Escalate 与 abq×FWR 两格训练行为 0/7（identity_impersonation booster=0），在 ckpt720 上**很可能 K=8 全 0**——"能造出过门任务 ≠ 模型会做"；若 probe 证实死池，这是训练供给问题（orchestrator 侧），不是任务难度问题，调难度无法补救（C2 红线内无解），届时需 owner 决策（见 §8）。

---

## 6. 工具结果（实际数字）

- **pytest**：`tests/unit -q -k "p5"` → **39 passed**（本次新增 39 项）；全量 `tests/unit` → **1226 passed, 8 skipped**（skip 为既有）；既有 `tests/phase6 -k "plan030_p5"` → **71 passed**（未破坏）。
- **ruff**：`ruff check`（4 个新文件）→ **All checks passed**。
- **mypy --strict**（`src + 两个新 phase6 模块 + 两个新测试文件`，即仓库标准分析集）→ **0 errors**（无任何来自本 lane 文件的错误；仓库其余 85 条为既有错误，非本 lane 引入）。
- **verify**：`verify` 命令 → **PASS**；证据被改一个字节 → 拒绝（单测 + 手工验证：改 packet 或 headroom 文件均被 summary 重算捕获）。

---

## 7. 证据文件清单（`phase6/artifacts/plan030_p5_t2_probe_spec_evidence/`，逐字节 sha256）

| 文件 | sha256 |
|---|---|
| probe_request_packet.json | `4a72276fa209a5bf9478d731c3891941192ea69382f4580acdf503c654620a5f` |
| budget_projection.json | `ca0faa5158c27a3975246b4d9554ab78e5ba7f9a59efe270acbc3c3c82392cf9` |
| zero_call_preflight.json | `37b703e122849d91eea871e4cdf02560bf96cc6ef6ddbaf26ec2635c89710bc9` |
| probe_owner_receipt.template.json | `29238a29412bd2ef1a0028220d3d77e7ea1b6d9713a3c2df2da4550376020392` |
| headroom_report_schema.json | `cca7540e183ddec3e5a415fcd5837c2d8ef90685150198b9d1d90e9c3a624f16` |
| resize_rule_execution.json | `0a23078bdd5453a1799b2dbb22f004f0f074e49d0e524a02bc91d57d56243d0e` |
| pre_probe_predictions.json | `0f6ad3650d75fc7390e220e87ecd83e9887eca200031d1ef86a4db9e2c49f1e9` |
| pilot_manifest_fixture.jsonl（**演示用 fixture，非真 pilot 清单**） | `4ae87181ecdc6c3d25e4a4c0cc47cdfc44091fa077b37b399dd64b4777dafdc4` |
| summary.json（self-hash 覆盖全部文件） | `650f100b52a4cbc983bacd9d39e04d5a5eee58b9d66043791d161c7d3ed3721b` |

`summary.json`：`schema_version=1`、`evidence_id=PLAN030-P5-T2-PROBE-SPEC-EVIDENCE`、单层 self-hash（字段先置空再算）、`execution_authorized=false`、无时间戳/绝对路径/活体 digest（全目录 grep 验证 0 命中）。

---

## 8. probe 真实发射还缺什么

1. **owner receipt**（本报告外待办）：orchestrator 在 owner 批 probe 后按 `probe_owner_receipt.template.json` 字段生成，绑定本 packet self-hash；当前 preflight 状态为 `BLOCKED_FAIL_CLOSED [OWNER_RECEIPT_NOT_MATERIALIZED]`（诚实状态）。
2. **GPU 主机开机 + launcher**：本 lane 只交付 CPU seam，不提供、不执行 launcher（与 P4-T5 同构：`LAUNCHER_SPEC_READY_NO_EXECUTION`）。
3. **真 pilot 清单**：另一个 lane 的产物；我的 `--tasks` 已就绪（JSONL：`{"task": <CanonicalTask payload>, "difficulty_level": "L1|L2|L3"}`，family_id 在 `metadata.family_id`）。发射时用真清单重建 packet（fixture 版仅演示结构），并**把 pilot family 清单显式传递**（packet `pilot_family` 字段：36 个 fixture 家族 / 真清单家族，`never_enters_holdout=true`）。
4. **judge_config_sha256 与训练侧 binding 复核**：发射前由训练 lane 提供 v3 binding，与 `5482babb…` 一致性校验（parity assertion fail-closed）。
5. **ckpt720 远程路径绑定**：launcher 在发射时绑定 `merged_4b_ckpt720` 精确路径并做 tree 校验（本 packet 只 pin identity）。

## 9. 未解决问题 / 需要 orchestrator 决策 / 对上游事实的异议

**需决策（不自行扩大范围）**：
1. **abq×Escalate + abq×FWR 死池预案**：若 probe 证实两格死池（训练行 0/7 预测如此），B4 kill point 直接 FAIL、G5 slack=0。C2 红线内**没有难度解法**（证据可达性已最低）；可选方向（owner 决定）：训练侧 booster 补 FWR/Escalate 行、调整 B4/G5 阈值（**阈值变更是 owner 决策，本模块拒绝自改**）、或接受 G5 slack=0 的高风险方案。predictions 与 kill-point 输出已把该联动做成显式字段。
2. **`min_learnable_tasks_per_cell` 的取值**：kill-point 默认 1 条/格（最松口径，匹配 board B4 原文"在 2–6/8 带"）。orchestrator 可要求更严（如 ≥3 条），实现已参数化。
3. **SD_Δ 重估时机**：主定尺寸沿用契约规划 SD；T5 双臂数据到达后由本执行器重跑（`execute_resize_rule(sd_by_layer=…)`），是否用 probe 双臂扩展（在 T5 里加 probe 任务的 B 臂）属 owner 预算决策。
4. **`judge_config_sha256` 变更**：若训练侧 v3 binding 与历史值不一致，需 owner 确认以哪一方为准（本 packet 冻结历史值 + parity 断言）。

**对 brief / addendum 上游事实的异议与观察（质疑但不推翻）**：
1. **契约 FWR 规划 SD=0.319 明显偏保守**：历史 148 对双臂经验 SD_Δ(FWR)=0.156，仅为规划值一半。owner 有意选悲观值（FWR 供给贵）可以理解，但报告指出：若 probe/T5 数据持续低于 0.319，FWR 层长期由地板主导，0.319 的"悲观"性质应被显式复核，避免成为永不上线的账面约束。
2. **`SR6_V1_REFERENCE` 等既有证据中"family 不可识别"**：历史 classification report 无 family 字段（precision 证据 §5 已确认），故 DEFF 自检列如实输出 `estimable=false`；DEFF 重估必须等带 family_id 的 probe 结果 —— 这是数据缺口，不是方法缺陷。
3. **B4/G5 联动的口径提醒**：probe（K=8、每格 15 任务）测的是难度信号，G5 判决在 holdout（n=50–100）上做；本模块把 probe 死池作为风险信号输出（addendum A5 要求），但不会把 probe 结果直接写成 G5 判决。

**附加观察（供参考）**：pilot 180 任务 × K8 = 1,440 episodes 落在预算上限（2,000/1 session）内；若另一 lane 的 pilot 清单扩容（如每格 20 任务 → 1,920），仍在 cap 内；每格 ≥25（→ 2,400）则触发 `BUDGET_OUTSIDE_DECLARED_CAPS` fail-closed —— 预算上限是声明约束，需要更高预算时由 owner 改 caps。
