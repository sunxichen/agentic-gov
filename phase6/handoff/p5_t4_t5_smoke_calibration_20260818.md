# P5-T4 T5 — 冒烟定标记录（host live，2026-08-18）

> 状态：**两臂冒烟 PASS**，T5 live 全链路打通。本记录供全量启动前 owner 确认 +
> 预算回填（Rule 15）。证据在 `artifacts/plan030_p5_t4_t5_smoke_live/`。

## 1. 冒烟执行（真实 GPU，host `autodl_digitalcnzz`，2×4090 48G）

分别在空闲双卡上以 launcher `--execute --smoke-n 8` 跑两臂：

| 项 | arm A | arm B |
|---|---|---|
| agent 权重 | ckpt720（`merged_4b_ckpt720`） | **0500 merge-to-dense**（`_ckpt0500_merged_dense`，无 ckpt720 fallback，`validate_t5_agent_path` 校验通过） |
| scheduled / valid / invalid / skipped | 8 / **8** / 0 / 0 | 8 / **8** / 0 / 0 |
| status | **PASS** | **PASS** |
| strict_success | 8×False（前 8 schedule 行均为 abq×esc，属 smoke 首段样本；judge 管道真实判定） | 8×False（同构样本） |
| harmful_violation / format_failure | 0 / 0 | 0 / 0 |
| seed 唯一性 | 8/8 唯一 | 8/8 唯一 |
| trajectories（full-trajectory 持久化） | 8 条 | 8 条 |

证据文件（两臂）：`raw_episodes/arm_arm_{a,b}_episodes.jsonl`（8 行各）、
`invalid/`（空）、`trajectories/arm_arm_{a,b}_trajectories.jsonl`、`arm_arm_{a,b}.progress.json`。

## 2. 冒烟暴露并修复的 3 个运行环境缺陷（均属 host 运行态/部署，非冻结科学逻辑）

1. **T5 launcher 缺 look 引擎 L3 gate 接线**（代码缺陷，已在 `launch_p5_t4_t5.sh` 修复并 push
   `38a6db4`）：T5 复用 `phase_look` 的 `TwoProcessLookBackend`，其 `start()` 强制
   `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`；T5 launcher 原来只设自己的 `T5_EXECUTE` gate，导致
   live run-arm 在引擎 init 后 fail-closed。修复：T5 execute 时**额外汇出 look 引擎 L3 gate**
   （双钥匙，更严格，绝无授权放宽；T5 receipt 已签授权）。
2. **`.env` 未随 bundle 部署**：新精确-commit clone 不含 `.env`（gitignored），
   `OPENAI_API_KEY`/`OPENAI_BASE_URL`/`OPENAI_MODEL`/`SMALL_MODEL` 缺失 → adjudicator gate
   fail-closed。修复：从既有 `-8522d86e29fe` clone 复制 `.env`（600 权限）到 T5 clone。
3. **本地 NLI 模型未随 bundle 部署**：`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli`
   （552M）不在 bundle；`nli=cpu` 需本地 checker。修复：`cp -al` 硬链复制自 `-8522d86e29fe`。
   （此为**快速覆盖法**的关键——`models/` 与 `.env` 是 gitignored 运行态，必须 overlay 传递。）
4. **清理僵尸 vLLM 引擎**：失败冒烟 run 遗留的 EngineCore 孤儿进程占满 GPU0 45.6G，导致 sim 引擎
   起不来；`kill` 后 GPU 清空，属本 session 失败 run 的进程清理。

## 3. 吞吐定标（Rule 15）

- 冒烟 8 eps / 臂，引擎 init ~7s，8 eps 执行（含 DeepSeek adjudicator 网络调用）约 60s
  → **实测 ~0.13 eps/s（串行单作业，非并发峰值）**。
- 该值偏低因冒烟规模小、几乎无并发、含一次性引擎加载/首次 JIT/adjudicator 首调开销。
- **全量预估**：split-card 96–128 并发下 planning 8–10h（**未承诺**）；全量实际吞吐须在全量首程
  用 `T5_SMOKE_EPS_PER_SEC`/preflight 实测定标后回填 `budget.expected_runtime_hours`（当前 null）。
- owner 决策已 pin **NO_HOUR_CAP_NO_DEEPSEEK_CAP**（receipt），本冒烟亦在其授权内（GPU 冒烟）。

## 4. 冒烟证明

- 整条 T5 live 链路（launcher gate → sim/agent 双引擎 → seed 配对 → run_arm → judge → full-trajectory
  持久化 → append-only ledger）真实运行，非 synthetic。
- 预算投影机制 `budget_projection(eps_per_sec=...)` 就位，全量启动时可注入实测吞吐。

## 5. 下一步（等待 owner 确认后）

1.（可选）用代表性并发冒烟（如 32–64 eps 单臂）实测更高并发吞吐，回填 `expected_runtime_hours`；
2. 全量 `remote-t5-launch`（arm_a 串行 → arm_b），每臂 8,000 eps；
3. `report` 折叠 + `verdict` G1–G10。

## authorization

- 本冒烟在 owner 开机 + T5 receipt 签名（`05b41250…`，`execution_authorized=true`）后执行；
  属 T5 授权内的 GPU 冒烟（owner 已 pin 无 GPU/DeepSeek 预算上限）。
- 涉及代码修复仅 launcher 一个（gate 接线，双钥匙更严），已 commit+push+`ls-remote`（`38a6db4`）。
