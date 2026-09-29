# CUDA Server Environment: Phase 6 Tier 1 / Tier 2

> 日期：2026-07-13
> 状态：environment contract
> 适用范围：`tickets-phase6-tier1-tier2-20260709.md` 的 CUDA 执行单元
> 编排依据：`phase6/phase6-tier1-tier2-herdr-agent-orchestration.md`

## 1. 连接与角色

CUDA server 通过 SSH alias 连接：

```bash
ssh autodl_digitalcnzz
```

该 server 是模型执行环境，只负责 probe、eval、GRPO、SFT patch 等 CUDA 工作。Dev machine 仍是代码真源；代码变更先在 Dev 完成 review、测试与 integration，再同步到 CUDA。CUDA Agent 不自行修改 sidecar schema、Task Factory 接口、reward、sampler 或验收阈值。

远程主机当前探测结果：

| 项目 | 当前值 |
|---|---|
| SSH alias | `autodl_digitalcnzz` |
| Hostname | `autodl-container-ba1a42beae-4f7c0e70` |
| User | `root` |
| Shell | `/bin/bash` |
| GPU | `2 × NVIDIA GeForce RTX 4090` |
| 单卡显存 | `49140 MiB` |
| Herdr | `/root/.local/bin/herdr`, `0.7.3` |
| Grok CLI | `/root/.grok/bin/grok`, `0.2.93` |

> 当前机器是 2× RTX 4090，不是旧编排文档中记录的 2× RTX A6000。所有新 task packet、GPU lease 和运行报告必须记录实际探测到的 GPU 型号，不得沿用旧值。

## 2. 目录约定

```bash
export REPO=/root/agentic-gov
export DATA_ROOT=/root/autodl-tmp/agentic-gov-runs
export STREAM1=/root/autodl-tmp/data/stream1_v1.0
export ART_SRC=/root/autodl-tmp/src/OpenPipe-ART-main
export PYTHON_BIN=/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
```

约束：

- 大型 run、history、checkpoint 和日志写入 `/root/autodl-tmp`。
- `/root/agentic-gov/phase6/runs/` 最多保存指向真实 run dir 的 symlink。
- 不把 checkpoint、模型 cache 或 `.env` 同步回 Dev。
- `config.env`、task packet、handoff 和日志不得包含 token、cookie 或其他 secret。

## 3. Dev → CUDA 代码同步

当前 2× RTX 4090 server 可通过 SSH 访问，代码同步直接使用 `rsync`。仓库中的 `.sync` offline-sync 机制保留给无法 SSH 访问的 2× RTX A6000 环境，不用于本 server。

先执行只读 dry-run：

```bash
cd /Users/sunxichen/Projects/agentic-gov

rsync -rlptzn --itemize-changes \
  --exclude-from=.syncignore.common \
  --exclude-from=.syncignore.cuda \
  --exclude='**/.l3_cache/' \
  --exclude='phase3/eval_result/' \
  --exclude='phase4/eval_result/' \
  --exclude='phase6/runs/' \
  --exclude='wandb/' \
  ./ autodl_digitalcnzz:/root/agentic-gov/
```

审核变更列表后执行同步：

```bash
rsync -rlptz --itemize-changes \
  --exclude-from=.syncignore.common \
  --exclude-from=.syncignore.cuda \
  --exclude='**/.l3_cache/' \
  --exclude='phase3/eval_result/' \
  --exclude='phase4/eval_result/' \
  --exclude='phase6/runs/' \
  --exclude='wandb/' \
  ./ autodl_digitalcnzz:/root/agentic-gov/
```

规则：

- 不使用 `--delete`，不得清理 CUDA server 上的 run、checkpoint、cache、secret 或未同步产物。
- `.git/`、`.env`、`.sync*`、本地 cache、历史 eval、模型、`phase6/runs/` 和 W&B artifacts 由 exclude 规则保护。
- 正式同步前必须先 review dry-run 输出。
- CUDA checkout 不含 `.git`；task packet 必须记录 Dev commit SHA、同步时间和 rsync 摘要。
- CUDA → Dev 的 compact report/handoff 可用反向 rsync 指定精确路径；checkpoint 与大模型文件默认不回传。

## 4. Proxy 环境

Grok CLI 访问外部服务前必须在 CUDA server 的 Agent 进程环境中设置 proxy。Proxy 只作用于该进程及其子进程，不写入仓库：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export ALL_PROXY=socks5h://127.0.0.1:7890

export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
export all_proxy="$ALL_PROXY"

export NO_PROXY=localhost,127.0.0.1
export no_proxy="$NO_PROXY"
```

说明：

- HTTP/HTTPS 使用 `http://127.0.0.1:7890`。
- SOCKS 使用 `socks5h://127.0.0.1:7890`，由 proxy 端解析域名。
- `127.0.0.1` 指 CUDA server 自身，必须确认该端口上的 proxy 服务正在运行。
- 不在 task packet、handoff 或 Git 文件中记录认证凭据。

## 5. Grok CLI Agent 契约

所有由远程 Herdr 创建的 CUDA ticket-scoped Agent 使用：

```text
model: grok-4.5
reasoning effort: high
```

标准启动形态：

```bash
herdr agent start <agent-name> \
  --cwd /root/agentic-gov \
  --env HTTP_PROXY=http://127.0.0.1:7890 \
  --env HTTPS_PROXY=http://127.0.0.1:7890 \
  --env ALL_PROXY=socks5h://127.0.0.1:7890 \
  --env http_proxy=http://127.0.0.1:7890 \
  --env https_proxy=http://127.0.0.1:7890 \
  --env all_proxy=socks5h://127.0.0.1:7890 \
  --env NO_PROXY=localhost,127.0.0.1 \
  --env no_proxy=localhost,127.0.0.1 \
  --no-focus \
  -- grok --model grok-4.5 --reasoning-effort high --no-subagents
```

使用 `--no-subagents`，确保 orchestrator 控制 Agent 数量、ticket DAG 和 GPU lease，CUDA Agent 不再递归拉起未编排的 Agent。

启动后只发送当前执行单元的 packet 路径：

```bash
herdr agent send <agent-name> \
  $'读取 /root/agentic-gov/phase6/cuda-packets/<ticket>/task_packet.md；仅执行 packet 指定阶段，未获 GPU lease 前不得启动 CUDA 主任务。\n'
```

每个 CUDA Agent 必须满足：

1. 一个 Agent 只执行一个 ticket 内的一个执行单元。
2. 不依赖前一个 Agent 的聊天上下文。
3. 连续性只通过 commit、task packet、manifest、artifact、checkpoint lineage 和 `handoff.json` 传递。
4. 同一执行单元的瞬时失败可在原 Agent 重试；目标、checkpoint 或验收口径变化时必须创建新 Agent。
5. 写完 `final_status.md` 与 `handoff.json`、释放 lease 后 stop/archive，不承接下一 ticket。

## 6. Herdr 远程控制

从 Dev machine 连接远程 Herdr session：

```bash
herdr --remote autodl_digitalcnzz --session phase6-cuda
```

远程 session 中只让 control workspace 与监控 shell 常驻。执行 Agent 到达对应 ticket frontier 后才创建：

```text
p6-cuda-control
├── queue / packet / lease state
├── nvidia-smi monitor
├── process and log monitor
└── ticket-scoped Grok Agents
```

禁止在阶段开始时一次性预创建后续 CUDA Agent。T10/T11 只有 probe 证据触发后才允许创建。

## 7. GPU 单租约

虽然 server 有两张 GPU，同一时间仍只允许一个 Phase 6 CUDA 主执行单元持有 lease。Agent 数量与 GPU 并发无关。

每个 CUDA run dir 必须写入：

```text
$RUN_DIR/gpu_lease.json
```

最小内容：

```json
{
  "ticket": "T4",
  "execution_unit": "T4-B1",
  "run_name": "phase6_tier1_b1_...",
  "owner": "cuda-t4-b1",
  "gpus": [0, 1],
  "gpu_model": "NVIDIA GeForce RTX 4090",
  "started_at": "2026-07-13T00:00:00Z"
}
```

释放 lease 前必须确认：

- 主进程与子进程已经退出；
- run history 与 final status 已落盘；
- checkpoint 写入完成且 lineage 可追溯；
- `nvidia-smi` 中没有属于当前执行单元的残留进程。

Agent 回到 `idle` 不等于 CUDA 进程已结束。

## 8. 标准 Preflight

### 8.1 连接与工具

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 autodl_digitalcnzz \
  'bash -lic '\''
    command -v herdr
    herdr --version
    command -v grok
    grok --version
  '\'''
```

### 8.2 Proxy 与 Grok

```bash
ssh autodl_digitalcnzz 'bash -lic '\''
  python3 - <<\"PY\"
import socket
with socket.create_connection(("127.0.0.1", 7890), timeout=3):
    print("proxy ready: 127.0.0.1:7890")
PY

  export HTTP_PROXY=http://127.0.0.1:7890
  export HTTPS_PROXY=http://127.0.0.1:7890
  export ALL_PROXY=socks5h://127.0.0.1:7890
  export http_proxy="$HTTP_PROXY"
  export https_proxy="$HTTPS_PROXY"
  export all_proxy="$ALL_PROXY"
  grok models
'\'''
```

期望至少看到：

```text
grok-4.5
```

若输出 `You are not authenticated.`，不得创建正式 Grok CUDA Agent。先在 CUDA server 上完成 Grok CLI 登录或凭据配置，再重新执行 preflight。

### 8.3 Repo、Python 与 GPU

```bash
ssh autodl_digitalcnzz 'bash -lic '\''
  test -d /root/agentic-gov
  test -d /root/autodl-tmp/agentic-gov-runs
  test -x /root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
'\'''
```

### 8.4 GPU 空闲与残留进程

```bash
ssh autodl_digitalcnzz 'bash -lic '\''
  nvidia-smi
  ps -ef | grep -E "train_grpo|free_rollout_eval|vllm|ray|torchrun" | grep -v grep || true
'\'''
```

未完成 GPU 进程检查前不得发放 lease。

## 9. 当前已知状态

2026-07-13 的只读 preflight 结果：

- SSH alias 可用。
- Dev orchestrator 运行在 Herdr managed pane 中，`HERDR_ENV=1`。
- Herdr `0.7.3` 已安装。
- Mihomo proxy 正在运行，`127.0.0.1:7890` TCP 连接通过。
- Grok CLI `0.2.93` 已安装且已登录，默认模型列表包含 `grok-4.5`。
- `/root/agentic-gov`、run root 与 ART Python 环境存在。
- CUDA repo 是 rsync checkout，不含 `.git`；血缘由 Dev commit、rsync 摘要与 task packet 记录。
- 实际 GPU 为 2× RTX 4090。
- 远程 Herdr named session `phase6-cuda` 已启动，protocol `16` 与 Herdr `0.7.3` 兼容。
- 当前两张 GPU 均为 `0 MiB` used、`0%` utilization，没有 Phase 6 CUDA 主进程或 lease owner。
- 安全 rsync dry-run 已通过，protected paths 未出现；当前有 38 行目录/文件差异，尚未执行正式同步。
- S0 开始时的 Dev base 为 branch `sunxichen/phase6-rl-exp`、commit `99f6fd430c3733a5edc59000f681653c95bbfc1f`。
- Owner 已批准提交编排文档与本环境文档；包含这两份文档的 commit 是 S1 integration base。
- Repository tests 通过：`1546 passed`。
- Repository lint/typecheck 存在与本 Markdown 变更无关的 baseline failures：Ruff 1 条，mypy 7 条。

因此 CUDA 环境目前处于：

```text
基础工具与路径：ready
Proxy：ready
Grok CLI authentication：ready
远程 Herdr phase6-cuda session：running
正式 Grok CUDA Agent：尚未启动
GPU 主任务：尚未申请 lease
Dev → CUDA rsync：dry-run ready，正式同步未执行
Dev integration base：由本环境文档所在 commit 冻结
Repository tests：passed
Repository lint/typecheck：baseline failures
```

## 10. S0 退出门

进入 S1 前，orchestrator 必须确认：

- [x] Dev integration base 与 Git 状态冻结；
- [x] Dev 与 CUDA 的 Herdr `0.7.3` 可用；
- [x] `herdr --remote autodl_digitalcnzz --session phase6-cuda` 可连接；
- [x] CUDA repo、run root、ART Python 和数据路径可用；
- [x] Dev → CUDA rsync dry-run 已 review，且未使用 `--delete`；
- [x] proxy `127.0.0.1:7890` 可达；
- [x] Grok CLI 已认证，`grok-4.5` 可用；
- [x] Grok Agent 启动参数固定为 `--model grok-4.5 --reasoning-effort high --no-subagents`；
- [x] GPU inventory 与旧文档差异已进入后续 packet；
- [x] 单 GPU lease、packet、handoff 与 stop/archive 规则已冻结。
