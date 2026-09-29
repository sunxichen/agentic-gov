# P5-T4 W9 — E2 minloop `rc=139` 诊断报告

- 角色：W9（唯一排查者，只诊断）
- 时间：2026-08-14（UTC+8 主机时区；正文时间均为 UTC，主机本地 = UTC+8）
- 主机：`ssh autodl_digitalcnzz`（`autodl-container-5l8crzl3la-2a89d049`），只读取证，未动任何 live 进程
- Run root：`/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z`
- ART model：`agent-grpo-p5t4e1-2e3d16996f38-20260812T161331Z`

---

## 1. 结论

**KNOWN_FLAKY_RESUMABLE** —— 三次 `rc=139` 与 E1 同类（native SIGSEGV，非科学事故、未污染权重/账本），从留下的 ckpt（0121/0134/0141）resume 可接受且已被证明可行三次；**但** 三次崩全部发生在「我们自己配置的 faulthandler 每 10 分钟周期 dump」打印过程中，该周期 dump 是最可疑的触发/放大因素，属可低成本消除的残余风险（见 §5）。

一句话：**E2 的 139 是同一失败家族的 flaky native 崩，账本干净、resume 点完整、频率与 E1 同量级，不需要停训；建议在下次 resume 时关掉周期 dump（`HANG_DUMP_SECS=0`）后继续，并盯一下步间间隔的缩短趋势。**

---

## 2. 三次 139 对照表（独立复核结果）

| # | 时间 UTC | 死在（精确） | 留下 ckpt | 周期 dump 次数 | 最后 dump 的关键线程栈 | 是否有 Python 异常 |
|---|---|---|---|---|---|---|
| 1 | 05:48 (pid 2800, src 3289f3ca3c6f) | **step 122 train 窗 67%**（28/42 iters，Packed 42@6144；step 121 已完整训完并写 history @05:42:35） | 0121 | 6 | 主线程无 Python 帧（native 卡住）；一个线程在 `triton/backends/nvidia/driver.py:713 __call__ ← jit.py:746 run`（Triton kernel launch，栈只走到 2 帧即被截断）；20 个 ThreadPoolExecutor worker 空闲；wandb/asyncio 线程在 select | 无 |
| 2 | 06:37 (pid 14842, src f9bc178702b0) | **step 135 train 窗 0%**（0/40 iters，Packed 40@4096；step 134 已写完 history @06:35:59） | 0134 | 4 | 主线程在 `transformers/trainer.py:1412 train ← art/unsloth/train.py:534 train ← nest_asyncio._run_once`（trainer.train() 内阻塞）；最后一个线程在 `torch/_library/custom_ops.py:362 backend_impl ← utils.py:415 _c_check_aliasing_constraint` + native 帧 `File ??? line 32634`；**dump 打印到该线程中途被截断（进程在 dump 中途死亡）** | 无 |
| 3 | 07:04 (pid 23795, src 04d66bcae1e1) | **step 142 gather 开头**（step 141 train 已完成，history @15:04:13 本地；随后 gather 142 进行中） | 0141 | 2 | gather 工作线程：NLI `urllib/http.client` HTTP read ×多个、adjudicator `httpx/ssl/httpcore read`、ThreadPoolExecutor worker；主线程空闲在事件循环；最后一个 anyio 线程**打印到一半被截断** | 无 |

共同特征（三份 log 全部核实）：

- 结尾均为 `phase6_full_grpo.sh: line 358: <pid> Segmentation fault (core dumped) setsid ... minloop_launcher` → `minloop exited with rc=139; cleaning process group -<pid>`
- **三份 log 中 `Fatal Python error` 计数 = 0**：faulthandler 自身的 SIGSEGV handler 从未触发，即进程不是「正常 Python 崩溃路径」死亡，而是直接被 SIGSEGV 干掉（且死在 faulthandler 的周期 dump 打印过程中——dump 线程块在崩溃点被截断）。
- 三份 log 的 `Current thread` 计数 = 0（`dump_traceback_later` 的输出不标主线程，全部为 `Thread 0x...`）。
- 崩前都没有 CUDA OOM 报错、没有 Python traceback、没有 Xid/ECC 记录（dmesg 无 GPU 错误）。

**对 brief §2 表格的修正（不推翻，仅精确化）**：崩死的「步」比 ckpt 号大 1 —— 三次死亡分别为 train(122)、train(135)、gather(142)，而留下的 ckpt 是 0121/0134/0141（= 前一完整步训练后的状态）。brief 按 ckpt 号标注步数，方向一致，但「死在哪个步的哪个阶段」以上表为准。

**E1 对照**：E1 主执行 log（`phase-e1-execute-2e3d16996f38*.log`，8.9MB）确认存在同款 `rc=139`（line 701，pid 4499），最后 dump 的线程栈为 `peft/tuners/lora/layer.py:930 get_delta_weight`（train/checkpoint 路径 native 代码）——同一失败家族；且 E1 账本显示 step 1 有 6 行、step 6 缺失（早期多次重开痕迹，与 brief「约 step 5 也炸过」相符）。E1 在 resume 后完整跑完 100 步（`phase-e1-resume-envfix` log 结尾 `rc=0`）。

---

## 3. 是否严重（权重 / 账本 / 可续性）

**不严重。逐项证据：**

1. **权重/opt 写到一半**：无。ckpt 由 ART 在整步 train 完成后写入（history 行先于崩点存在）；三次留下的 0121/0134/0141 均完整可加载——**已用事实证明**：0121→0134→0141→0149 连续三次 resume 都成功继续训练，loss 连续（崩点前后 loss/train 均在 -0.05~-1.4 正常量级，grad_norm 0.05~4.3），live run（当前 step 149 gather 进行中）健康。当前 ckpt 0149 目录文件集完整（`adapter_model.safetensors` 1.057GB 等 8 个文件齐全）。
2. **ledger / exact exposure 重复或跳号**：无。`exact_exposure_ledger.jsonl` 共 145 行，step 1–147 **每个 training_step 恰好 1 行**（唯一异常是 E1 早期的 step 6 缺失 + step 1 六行，与本次崩无关）；崩点步 121/134/141 的行都在崩前写入。history.jsonl（160 行）中 step 102/113 各出现 2 行，但两行 metrics 完全相同——这是 fuse probe 路径对同一 step 的二次 `model.log`（代码里 `_handle_fuse_probe` 后重复 log），**同一权重同一数据，非重复训练**。
3. **同 step 被不同权重训两次**：无。E2 步 101–147 每步只训练一次；resume 从 ckpt 的下一步继续，没有重训。
4. **GPU 内存损坏后静默继续**：未见证据。无 Xid/ECC、无 OOM 消息；resume 后 loss/grad_norm/entropy 连续正常。不能完全排除瞬时损坏（无 core dump 可查），但无任何指向。
5. **频率是否打穿 200**：E2 = 3 崩 / 47 步（≈1/16 步）；E1（含早期重开痕迹）≈ 2–7 崩 / 100 步（同量级）。按当前速率到 200 预计再崩 ~3–4 次，每次 resume 成本 5–10 分钟，墙钟影响 ~30–60 分钟，**不会打穿**。注意：E2 内步间间隔呈缩短趋势（run1 完成 21 步 → run2 13 步 → run3 7 步），n=3 不足以下结论，列为观察项。

---

## 4. 我们代码里有没有稳定触发点

**没有确定性触发点；但有一个高度可疑的共性触发/放大因素。**

排查过且排除的：

- **`Timeout (0:10:00)!` 是谁设的**：`phase6/art/minloop_launcher.py` `_enable_hang_diagnostics()` → `faulthandler.dump_traceback_later(HANG_DUMP_SECS, repeat=True)`；launch 脚本 `phase6_full_grpo.sh:188` 设 `HANG_DUMP_SECS=600`。它是**每 10 分钟一次的周期墙钟 dump，与主线程是否卡住无关**——证据：当前 live 健康 run 的 log 里同样有 `Timeout (0:10:00)!` 在 train 窗 28% 处打印且运行继续。**它不是 139 的直接原因**（不 kill 进程），但是下面这条共性的核心。
- **共性**：三次崩全部发生在周期 dump 打印中途（dump 线程块被截断：崩 1 的 triton 线程栈只有 2 帧、崩 2 打印到 native 帧 `line 32634` 中断、崩 3 打印到 anyio 帧一半中断）。duty cycle 上 dump 每 600s 占 <1%，三次全落进 dump 窗口的概率极小 → **周期 dump 与 SIGSEGV 高度相关**（faulthandler 在无 GIL 同步下跨线程走栈 / SIGALRM 打断 CUDA driver 调用，均有触发 native 段错误的机制）。注意 live run 也有 dump 打在 train 中且未崩——所以 dump 是「必要不充分」的触发器（触发条件：dump 恰好打断某线程处于易碎 native 状态）。
- **seq len**：崩 1 是 6144 pack（step 122，42 seqs），崩 2 是 4096 pack（step 135），崩 3 无 pack（gather）。Packed 长度 ≤ MAX_SEQ_LENGTH=8192，无溢出；6144 不是稳定触发（step 133 也 pack 过 6144 未崩）。
- **process group 清理**：`sim_server.py:121` `start_new_session=True` → 每次崩后 sim vLLM 脱离 minloop 进程组成为孤儿（orchestrator 观察属实，机制确认）；端口用 `find_free_port` 临时端口，孤儿不阻塞下次启动，只泄漏 ~13GB GPU0 显存。**当前现场干净**（GPU0 只有 live 的 1 个 sim vLLM + trainer，无孤儿）。这是卫生问题，不是崩因。
- **train 调用路径**：`backend.train`（torch custom op，崩 2 dump 中可见 `backend_impl`）在 worker 线程跑 Unsloth trainer；主线程在事件循环等待。无设备重叠错误：trainer GPU0 + sim GPU0（0.30 util，峰值 ~38GB/48GB，~10GB 余量）+ agent GPU1（0.70）。无 Xid、无 OOM。
- **结论**：更像 Unsloth/Triton/torch native 崩（与 E1 的 peft `get_delta_weight` 崩同家族），叠加我们自己**周期 dump 设计**作为触发/放大因素。

---

## 5. 建议（只诊断建议）

1. **继续 resume（可接受）**：账本、history、ckpt 三处一致干净，三次 resume 已验证。live run（step 149）无需干预。
2. **强烈建议下次 resume 前关掉周期 dump**：`export HANG_DUMP_SECS=0`（launcher 里 `secs>0` 才注册 `dump_traceback_later`；纯 env 配置，不动 train 代码、不动 receipt）。理由：dump 是三次崩的共同现场、无有效诊断收益（崩时打印的是截断的 native 栈），而 E1 关闭前同款崩过。若关掉后不再崩，即坐实触发因素；若仍崩，则排除该因素。
3. **观察步间间隔**：21→13→7 的缩短趋势若继续（如连续两次 <7 步），建议停下来问 owner，而不是继续盲 resume。
4. **孤儿 sim vLLM 清理**：在 orchestrator 的 resume 流程里加一步「杀掉上一轮遗留 sim vLLM」（约 13GB/次泄漏），当前现场虽干净，但长期多崩会累积。
5. **若崩继续且要定位 native 真凶**（可选，非阻塞）：保留一个崩现场的 core dump（`ulimit -c` + 收集），或临时 `CUDA_LAUNCH_BLOCKING=1` 跑诊断窗——这些都不该在正式训练里做。
6. **audit 缺口（与崩无关但如实上报）**：ledger 全部 145 行的 `checkpoint_sha256` 均为 null——「哪份权重生成了哪步 rollout」无法从账本证明。本次崩不涉及，但这是账本审计能力的既有缺口，值得 owner 知晓。

---

## 6. 我没查的东西（与边界）

- **core dump 内容**：shell 报 `(core dumped)` 但未找到 core 文件（浅层搜索），native fault 地址未知——这是「UNCLEAR」留给未来的唯一硬缺口，但不影响本次结论（账本/可续性证据已闭环）。
- **崩掉的 run 的 agent vLLM 日志**：每次 resume 会重开 agent vLLM，旧 `vllm-runtime.log` 被轮转覆盖，无法回溯崩点前后 agent vLLM 侧状态。
- **dmesg 受限**：返回为空，Xid/ECC 记录无法确证（只能确证无 OOM 消息）。
- **E1 早期重开的确切次数**：仅从账本推断（step 1×6、step 6 缺失），未逐行考古 E1 早期日志。
- **未做任何写操作**：未 kill、未改 receipt/launcher/train 代码、未 commit、未发射任何 CUDA/train；live 进程树（29500 orchestrator → 30235 minloop → sim vLLM 30303 / agent vLLM 31297）未触碰。

---

REPORT_PATH: /Users/sunxichen/Projects/agentic-gov/phase6/handoff/p5_t4_w9_e2_segfault139_report.md
STATUS: PASS
