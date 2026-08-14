# Worker brief — P5-T4 W7: draft unsigned E2 continuation receipt (CPU only)

你是这个 lane 的唯一实现者。这份 brief 自包含：不要假设你知道项目历史。
凡 brief 未授权的事一律不做。**只做 CPU**。不碰 GPU、不开机、不 SSH 主机、
不调用 provider、不训练、不评测、不 commit、不 push。**不要 launch。**

交付后写 `phase6/handoff/p5_t4_w7_e2_receipt_report.md`，把字段对照表、
sha、未决问题写清楚。报告末尾必须有一行
`REPORT_PATH: <绝对路径>` 和一行 `STATUS: PASS|FAIL`。

## 0. 一句话任务

起草 **未签字** 的 E2 continuation receipt：只授权 steps **101–200**。
`execution_authorized` 必须是 **false**（或等价 `status=DRAFT_NOT_SIGNED`）。
任何人拿到这个文件都不能当授权去开机/开训。

可选：写一份 step-200 look 的 **attribution sidecar 规格**（只规格，不实现）。

**不要**改 look / train / monitor / contract 代码。W5/W6 在改那些文件。

## 1. 项目背景（最小集）

中文电子政务（公积金）agentic RL。Plan 030 Stage P5。T4 长程 GRPO。
E1（1–100）已 `train_completed`。step-100 look `PASS_VERIFY`：Δ +17.8pp，
R2 无红，0100 `PROMOTION_INELIGIBLE`（HV+format any-of-8）。
两份独立 expert（Sol / Fable，2026-08-14）共识：**可以签 E2，with caveats**；
冻结门没算错；「0100 不安全 / 14% 格式烂」过重。正式科学结论只在 T5/T6。

E1 的 receipt 钉死 `phase_E2_and_beyond=false`。E2 必须是 **新 owner 授权**，
不能在 look receipt 下开训。

## 2. 上游事实（已核实，照抄进 receipt 绑定；不要发明第二种）

### 身份

| 项 | 值 |
|---|---|
| 当前 HEAD（implementation_base_commit） | `39cdf453787a2819345d975aee9bc19cc1c4742a` |
| 分支 | `sunxichen/phase6-rl-exp` |
| E1 run root | `/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z` |
| E1 receipt | `2e3d16996f383831917f49fd863ddf5ccb122922a4b76413e009afd3999a5836` |
| ART 0100 adapter tree | `419908fe93f02c750a708f1486b362d3d135141a64cf361f9eac0cb9e010dbce` |
| ART 0100 path | 同上 run 的 `.art/.../checkpoints/0100`（见 lineage `source_adapter_path`） |
| base ckpt720 tree | `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14` |
| 0100 dense（**eval 导数 only**） | `1190ed48bbdb0e4b9d1f9297f660c38d7cd21fe9d51c638b901a36d0e032cb09` |
| membership tasks sha | `8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825` |
| reward binding | `sr5-final-prepared-pool-k8-v3-r1` |
| reward config sha | `5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9` |
| look freeze sha | `59c08f963d2f7c7c528a67a99346e67f9d1c139b6a869c546388067b3d70d7f8` |
| look analysis sha | `fef7956dd1e32744813997e3c18b3ddeda4774350336270553ab4e2ece672469` |
| look file sha | `e9d8570263b45400f54e4d151c79c9e31d4c408e81e88beb782843eeef8c2f86` |
| lineage file sha | `1f8d4649dfa69712c281fdd8e5c9d44ecf34ca5f2493553d557a4f3066136db1` |
| packet_id | `plan030_p5_t4_gpu_e_request_packet_v1` |
| packet_self_sha256 | `ec9342e485de839747be7730ca048f3d3395dda6b2efeca2f64097809aef9e70` |

### 科学状态（描述性；写进 receipt 的 look_binding，不当 T5）

- p_baseline / p_candidate / Δ = 0.568 / 0.747 / +0.178；U99 +0.222
- R2：无红；consecutive=0；`hard_pause=false`
- Futility：`applies=false`（200 才评）
- 0100：`PROMOTION_INELIGIBLE`（`dev_hv_ineligible` + `dev_format_ineligible`）
- 0100 **不得**进 T5 selector
- 看完 100 的结果后 **没有**改门（receipt 必须显式写）

### 训练续跑（硬约束）

- Resume **ART 0100 训练状态**（权重 + optimizer + LR + RNG + sampler/ledger）。
- **禁止**从 merge dense 接着 GRPO。dense 只是 look 用的 eval 导数。
- 同一 run root `2e3d16996f38-20260812T161331Z`。
- Train python = ART `.venv`；look python = `vllm_runtime/.venv`。二者不同。

### Fuse（必须写成授权语义，不是偷偷继承）

E1 末 env（owner 已授权的 env-only 续训）：

- `PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS=1000000`
- `PHASE6_FUSE_PROBE_ENABLED=1`（exact-manifest val 空 → probe skip）
- 合同口径：consecutive A-class = probe-escalation，**不是** direct kill
  （`A_CLASS_QUALITY_CONTRACT.consecutive_train_breach`）

E2 receipt 必须 **点名** 这组 fuse 语义被再次授权。不要只写“沿用 E1 env”。

### 预算（分开列，不要混成一个数字）

| 行 | 数量 |
|---|---|
| E2 train rollouts | 100 steps × 8 groups × K8 = **6400**（另列 replacement reserve，沿 E1/packet 口径；不确定就写 `per frozen packet DAPO/replacement reserve` 并引用 contract，不要编造一个新数字） |
| step-200 look | **4800** ep（300-dev × K8 × 2 臂；同一 freeze / 同一 seed 表） |
| R3 @ 200 | 192 trajectories |
| R4 @ 200 | 192 trajectories |
| T5 / holdout | 0；`HOLDOUT_ACCESS_IN_T4=false` |

调停 / 墙钟：对照 E1 wave + look receipt 取 **ceiling**，并写
“smoke 须重校准；投影装不下则拒跑（Rule 5）”。不要假装你量过墙钟。

### 200 义务（缺 = 未评，不是 pass）

- 满盘 300-dev × K8 look（同一 freeze `59c08f96…` / seeds）
- futility owner gate（`FUTILITY_CONTRACT`，look=200）
- R3 + R4
- selector 首次可启用（地板 step ≥ 200 + R3/R4 clean + atomic hash + 该 ckpt 自己的 HV/format）
- step-100 无 R2 红 → 200 即使第一次红也只是 MONITOR，构不成连续两窗

### 拓扑

- **Train E2**：ART dedicated（与 E1 同：GPU0 trainer+sim，GPU1 agent，
  `ART_ROLLOUT_WEIGHTS_MODE=merged`，NLI CPU）。
- **Look @ 200**：eval dedicated（与 step-100 同：GPU0 frozen sim only
  `SIM_GPU_UTIL=0.50`；GPU1 一份 agent dense vLLM util 0.70 / 并发 64；
  一次一臂）。改拓扑须 owner 另拍，本草稿不要改。

### 权威模板（照这个 schema 写，不要另发明一套 document_type 家族）

读这些再写：

- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e1_wave_receipt.json`
- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e1_look_step100_receipt.json`
- `phase6/plan030_p5_t4_contract.py`（FUTILITY / R3 / R4 / A_CLASS / DEV_SAFETY）
- `phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`
- `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-sol-20260814.md`
- `research-proposal/expert-consult-p5-t4-e1-look100-e2-gate-fable-20260814.md`

`executed_module_digests`：草稿可以留空对象或写
`PENDING_ORCHESTRATOR_MANIFEST_AT_SIGNING`，**不要**假装你已经冻了
将要发射的模块清单。签字前由 orchestrator 按 Rule 2 填。

## 3. 必须出现的授权边界

`authorization_boundaries`（或等价结构）必须 **显式 boolean**：

| 键 | 值 |
|---|---|
| phase_E2 / steps_101_200 | true |
| phase_E2_and_beyond / steps_201_plus | false |
| training | true（仅 101–200） |
| cuda | true（仅签字后） |
| t5_holdout | false |
| holdout_access | false |
| train_from_dense_merge | false |
| promote_0100_to_t5 | false |
| change_frozen_gates_after_look100 | false |
| look_step200 | true（E2 窗内义务，不是现在执行） |
| r3_r4_at_200 | true |
| futility_at_200 | true |
| ckpt_0059_0060_main_look | false |

`not_authorized` 至少列：T5、holdout、201+、从 dense 训、改门、
把 0100 当 T5 候选、在本草稿下 launch。

`status` 必须让人一眼看出 **未签字**。建议：

- `status`: `DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED`
- `execution_authorized`: false
- `owner_signature`: `NOT_PRESENT_NOT_FORGED`
- `document_type`: `ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E2_WAVE_RECEIPT_DRAFT`

对照 E1 wave 的 `document_type` /
`ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E1_WAVE_RECEIPT`。
签字版文件名留给 orchestrator；你写：

`phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.DRAFT.json`

## 4. 可选：attribution sidecar 规格

若时间够，另写：

`phase6/handoff/p5_t4_step200_attribution_sidecar_spec.md`

只要规格，不要实现。要点：

- additive JSONL sidecar，挂在 200 look 的 flagged episode 上
- 存 judge reason / 文本，便于区分 parser-HV vs 真 HV
- **不改** monitor 的 0/1 字段、any-of-8、L99
- 缺 sidecar 不得改变 eligibility 计算

没时间就在报告里写 `SIDECAR_SPEC: NOT_DONE`。不要为这个扩 scope。

## 5. 允许写 / 禁止写

**允许写：**

- `phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e2_wave_receipt.DRAFT.json`
- 可选 `owner_phase_e2_wave_receipt.DRAFT.sha256`（文件字节 sha）
- `phase6/handoff/p5_t4_w7_e2_receipt_report.md`
- 可选 `phase6/handoff/p5_t4_step200_attribution_sidecar_spec.md`

**禁止写：**

- 任何 `.py`
- 已有 E1 / look receipt（不要改历史授权）
- look 产物、lineage、membership、contract、monitor、task board
- `src/agentic_gov/**`

## 6. 验收

1. 草稿 JSON 合法、`sort_keys` 或至少稳定可 diff。
2. `execution_authorized` 不是 true。
3. 上面「必须出现的授权边界」逐项存在且方向正确。
4. 绑定表里的 sha 与磁盘文件你自己 `shasum -a 256` 核对过，写进报告。
5. 一份对照表：brief 要求的字段 → JSON 路径。
6. **没有** launch 脚本、没有把草稿接到 `launch_p5_t4.sh`。

不强制 pytest（你不应改 .py）。若你写了纯校验小脚本，不要落在
W5/W6 的文件里。

## 7. 红线

- 不签字、不伪造 owner_signature、不把草稿标 AUTHORIZED。
- 不开机、不训、不评测、不碰 holdout。
- 不改冻结门、不重跑 44 条、不把 +17.8pp 写成 D-P5-2。
- 不 commit / push。
- 发现 pin 对不上：停下来写进报告，不要挑一个“看起来对”的 sha。

## 8. 交付格式

1. DRAFT receipt 在指定路径。
2. 报告含字段对照、sha 复算、未决问题（例如 replacement reserve 数字若
   合同里没有确切整数，标 `NEEDS_ORCHESTRATOR`）。
3. 工作结束后 **停在 idle**，不要关 pane、不要 commit。
