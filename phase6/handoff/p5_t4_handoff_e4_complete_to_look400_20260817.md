# P5-T4 Handoff — E4 训完 + 400 look 已签，等下次开机

> 2026-08-17。E4 `train_completed` @ ART **0400**。Owner 已签 400 look。**主机已关机。**
> 下次开机后：先完成 0400 merge-to-dense（关机时很可能被打断），量 hash，再发 400 look。不要开 T5 / holdout / 401+ / 自动 R3/R4。

## 冻结事实

| 项 | 值 |
|---|---|
| 分支 tip（本 handoff publish 前） | 以 `git ls-remote` 为准 |
| E4 训收据 | `d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b` |
| 400 look 收据 | `owner_phase_e4_look_step400_receipt.json` sha **`2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d`** |
| `execution_authorized` | true |
| 0400 adapter / dense tree | **`TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON`**（主机关了，未测） |
| ART 0400 path | `…/checkpoints/0400` on run `2e3d16996f38-20260812T161331Z` |
| 预期 dense path | `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0400_merged_dense` |
| 源码上次 | `/root/autodl-tmp/agentic-gov-p5t4-source-d896d85c8595` @ `d896d85`（开机后按新 tip 重同步） |
| SSH | `ssh autodl_digitalcnzz`（hostname 会变，不卡） |

## 下次开机顺序

1. SSH 核 GPU 空、ART **0400** 仍在同一 run、无残留进程。
2. 同步刚 push 的 commit 到 `/root/autodl-tmp/agentic-gov-p5t4-source-<short>`。
3. 若 dense 目录不存在或不完整：用 `PLAN030_P5_T4_LOOK_MERGE_EXECUTE=1` + `PLAN030_P5_T4_LOOK_REAL_MERGE=1` 跑 `phase6.plan030_p5_t4_look_serve execute --allow-real-weights`（adapter=0400，base=ckpt720，out=`…_ckpt0400_merged_dense`）。禁止 overwrite 半成品时先确认再清 staging。
4. 量 adapter / base / dense tree sha；记进 lineage。不要发明 hash。
5. 发 400 look（T3b 双 worker，先 `ckpt720` 再 `0400`，`--agent-path` = 刚 merge 的 dense，禁止 fallback ckpt720）。`full_trajectory` fail-closed。
6. pair + verify（100+200+300+400）。选择器更新。
7. **停。** R3/R4@400 另签另做。

Look 收据 L2 不要求 `execution_authorized`，但正式发射只用这份已签文件 + sha `2ded3dbc…`。

## DeepSeek 费用预估（400 look）

不是 cap。按 E4 训刚测到的同一 flash 价表外推：

- E4 训：6400 rollouts → 6566 live calls → **¥15.19**
- 400 look：4800 episodes（两臂都要重跑 ckpt720；不要复用 300 look baseline）
- 中央估计：`4800/6400 × 15.19` ≈ **¥11.4**（约 4925 live calls）
- 含 10% 补抽/judge-infra 重试：约 **¥12.5**
- 若 look 轨迹明显长于训：约 **¥14–17**

R3/R4@400 的审稿费用不在此列。
