# Worker brief — P5-T4 W9: diagnose recurring E2 minloop `rc=139`

你是这个 lane 的唯一排查者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。

**只做诊断。** 可以读本地代码、SSH 只读主机日志/ckpt/history。
禁止：杀训练进程、改 launch/receipt、commit/push、开 look/T5/201+、
改 train 代码并声称已修、实现 hang detector、往 GPU 上再发射一轮。

交付：`phase6/handoff/p5_t4_w9_e2_segfault139_report.md`
报告末尾必须有 `REPORT_PATH: <绝对路径>` 和 `STATUS: PASS|FAIL`。
`STATUS: PASS` = 诊断闭环（有结论），不是“训练没问题”。

## 0. 一句话任务

E2 今天已经三次 minloop **Segmentation fault / `rc=139`**。
判断这是不是**严重问题**（会污染权重/账本、不可续、或会在 200 前系统性打穿），
还是 E1 同类的可续训 native 崩。给出证据，不要只复述日志最后一行。

## 1. 项目背景（最小集）

中文电子政务 agentic RL。P5-T4 长程 GRPO。
E1 steps 1–100 已完成；E2 是同一 ART run 续训 lifetime `TRAIN_STEPS=200`
（steps 101–200），topology = ART dedicated：GPU0 trainer+sim，GPU1 agent，
NLI=CPU，`USE_ADJUDICATOR=1`，reward v3。

E1 在约 step 5 也炸过同款 `rc=139`，当时 resume 后续训到 100。
所以“又一次 139”本身不自动等于新科学事故。你要判断**这次有没有变得更糟**。

## 2. 已核实的三次 E2 139（不要推翻；可质疑并报告）

主机：`ssh autodl_digitalcnzz`（hostname `autodl-container-5l8crzl3la-2a89d049`）
Run root：`/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z`
ART model：`agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z`
Receipt file sha：`831bd0432c089487fe5e65eb3cfff5dafb7ceb8717b97244c870271f9c5d1270`
（旧首发 receipt `b492e44e…` 已被 Rule-2 重绑，授权边界未改）

| # | 大约时间 UTC | 死在 | 留下 ckpt | 日志 |
|---|---|---|---|---|
| 1 | 05:45 | ~step 121 train 窗 | 0121 | `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e2-execute-b492e44e19c9289ad8bf6e4e2b2abc2c93a923f1ed4b99ad3636dfb6c83eb8ed.log.segfault139-20260814T054818Z` |
| 2 | 06:37 | gather 134 完成后 `train 0/40`，先 `Timeout (0:10:00)!` 再 139 | 0134 | `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e2-execute-831bd0432c089487fe5e65eb3cfff5dafb7ceb8717b97244c870271f9c5d1270.log.segfault139-20260814T064236Z` |
| 3 | 07:04 | step 141 附近；history 已写 step 141；再 timeout+139 | 0141 | `/root/autodl-tmp/agentic-gov-p5t4-inputs/phase-e2-execute-831bd0432c089487fe5e65eb3cfff5dafb7ceb8717b97244c870271f9c5d1270.log.segfault139-20260814T070726Z` |

共同现象（orchestrator 已见，请独立复核）：

- `scripts/phase6_full_grpo.sh`：`minloop exited with rc=139`
- 每次死后 GPU0 留下孤儿 sim vLLM（agent GPU1 被清掉）
- gather 本身能跑完，reward_v3 / `call_api_count` 在动（hybrid 不是空转）
- ART cleanup 只留最新 numeric ckpt
- 从留下的 ckpt resume 后，**能继续写出后续 step**（0121→0134，0134→0141）

当前（你开工时可能已变，以现场为准）：orchestrator 已从 **0141** 再 resume。
进程可能是 `29500` / source `…/agentic-gov-p5t4-source-04d66bcae1e1`。
**不要动它。** 只读。

## 3. 必须回答的问题

1. 三次 139 是不是同一条失败模式？死在 gather、pack、还是 Unsloth/train 反传？
2. 日志里的 `Timeout (0:10:00)!` 是谁设的、卡在哪条栈（faulthandler？wandb？torch custom op）？
   它是 139 的原因、伴随物、还是无关？
3. 留下的 ckpt（0121/0134/0141）能不能当作干净 resume 点？
   看 history.jsonl 是否在 crash 前写完该 step；adapter/opt 目录是否残缺。
4. 有没有**严重**迹象：
   - 权重/opt 写到一半
   - ledger / exact exposure 重复或跳号
   - 同 step 被不同权重训了两次且无法对账
   - GPU 内存损坏后静默继续
   - 比 E1 的 139 频率高到 200 前会打穿墙钟/预算
5. `phase6/art/minloop_launcher.py` + `train_grpo.py` + `scripts/phase6_full_grpo.sh`
   里有没有我们自己的明显 bug（错误的 process group 清理、错误的 seq len、
   错误的 CUDA device 重叠）会**稳定触发** 139？还是更像 Unsloth/torch 原生崩？
6. 结论必须三选一，并写清证据：
   - `SERIOUS`：不能再盲 resume，需要停训/改代码/owner 决策
   - `KNOWN_FLAKY_RESUMABLE`：和 E1 同类，resume 可接受，列出残余风险
   - `UNCLEAR`：缺哪块证据、下一步该取什么

## 4. 建议取证路径

- 三次 archived execute log 的 crash 前 80 行 + `Timeout`/`Segmentation`/`Packed`/`train:`
- `history.jsonl` 最后若干行的 `step` / `recorded_at` / `loss/train`
- 当前 `checkpoints/` 是否只有 0141（或更新），目录是否有 `adapter_model.safetensors` 一类完整文件
- 本地：`phase6/art/minloop_launcher.py` 里 setsid/cleanup；`scripts/phase6_full_grpo.sh` 358 附近
- 搜 `Timeout (0:10:00)` / `faulthandler` / `dump_traceback` 的来源
- Packed `4096` vs `6144` 是否和崩的那一步相关
- **不要**在主机上跑新的 CUDA/train

## 5. 禁止

- 不要 `kill` 任何 live train/vLLM/NLI（除非你能证明它已经是死孤儿且不是当前 resume 树；
  默认一律不动）
- 不要改 receipt / launcher / executed_module_manifest
- 不要开 look
- 不要把“进程活着没报错”写成健康；你这次看的是**已经发生的崩**
- 不要实现监控器或自动重启器

## 6. 报告结构

1. 结论（三选一 + 一句话）
2. 三次 139 对照表（死在哪、ckpt、timeout 有无、栈）
3. 是否严重（权重/账本/可续性）
4. 我们代码里有没有稳定触发点
5. 建议（只诊断建议：继续 resume / 停下来改 X / 问 owner Y）
6. 你没查的东西
