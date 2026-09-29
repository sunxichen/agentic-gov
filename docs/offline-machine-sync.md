# 离线代码库同步机制

本文档记录本项目在 **dev machine / cuda server / dev-machine-2** 之间做离线同步的流程，方便以后自己或 Agent 执行。

适用背景：

- 机器之间不能直接 SSH / rsync；
- 大多数时候 `dev1` 是正确来源；
- `cuda` 可能在训练时有少量临时修补；
- `dev2` 是备份或偶尔开发机器；
- 同步范围不完全等同于 Git：有些非 Git 文件要同步，有些 Git tracked 文件也可能不想上 CUDA。

---

## 核心模型

每台机器各自生成一个文件清单：

```text
manifest = path + size + mtime + sha256
```

然后手动把 manifest 文件传到负责比对的机器，执行三方比较：

```text
base:  last-sync manifest，上次确认同步完成后的状态
left:  当前本机 manifest
right: 另一台机器 manifest
```

判断规则：

```text
left == right                         => 已一致
left == base, right != base           => right 改了，right -> left
right == base, left != base           => left 改了，left -> right
left != base, right != base, 不相同   => 冲突，人工处理
```

`last-sync` 是关键状态文件。它的含义是：

> 上一次我确认这个同步 pair 在这个同步 profile 下已经完成同步的快照。

它不能手写，不能提前更新。只能在文件传输、删除、冲突处理全部完成后重新生成。

---

## 当前推荐拓扑

采用 hub 模式：

```text
dev2 <--> dev1 <--> cuda
```

不要默认做：

```text
dev2 <--> cuda
```

除非确实有必要。

当前建议 pair：

```text
dev1-cuda
  profile: cuda
  base: .sync-state/last-sync-dev1-cuda.jsonl

dev1-dev2
  profile: dev2
  base: .sync-state/last-sync-dev1-dev2.jsonl
```

---

## 文件说明

```text
Makefile
scripts/offline_sync_manifest.py
scripts/offline_sync_compare.py
.syncignore.common
.syncignore.cuda
.syncignore.cuda-run
.syncignore.dev2
```

生成物默认不进 Git：

```text
.sync/              本机当前 manifest
.sync-inbox/        手动放入的另一台机器 manifest
.sync-diff/         比对结果文件列表
.sync-packages/     tar 包
.sync-state/        last-sync base
```

---

## Ignore profile

同步范围由 ignore 文件控制。

### 通用忽略

`.syncignore.common`：所有 pair 都排除的内容，例如：

- `.git/`
- Python cache
- `.venv/`
- `.env`
- IDE / agent 本地目录
- `.sync*` 生成物
- `tmp/`
- `docs/experiment-notes/`，只保留在当前 dev 机器，不同步到其他机器
- 大压缩包

### CUDA 源码同步忽略

`.syncignore.cuda`：`dev1 <-> cuda` 常规源码/文档同步时额外排除。

当前默认偏保守，排除：

- 本地模型/cache：`.hf-cache/`, `models/`
- raw training runs / 大型运行产物
- agent 本地 scratch：`context.md`, `progress.md`

### 重要 CUDA run 回传 profile

`.syncignore.cuda-run`：用于把某个重要 run 的结果从 CUDA 回传到 dev 分析。

策略：

- 只扫描你指定的 run 目录；
- 同步该 run 里的 logs、configs、reports、metrics、JSON/JSONL、`wandb/` 等分析材料；
- 不同步 checkpoints / model weights；
- checkpoints 如有需要，单独手动传。

使用时一定要指定 `INCLUDE_PATHS`：

```bash
make sync PROFILE=cuda-run PAIR=cuda-run-20260629 ROLE=dev1 OTHER=cuda \
  INCLUDE_PATHS=phase6/runs/<important-run> \
  REMOTE_MANIFEST=.sync-inbox/cuda.cuda-run.manifest.jsonl
```

### dev2 同步忽略

`.syncignore.dev2`：`dev1 <-> dev2` 额外排除。

当前初稿比 CUDA 轻，但仍排除：

- `.hf-cache/`, `models/`
- 大型训练 raw runs
- agent 本地 scratch

如果希望 dev2 做完整备份，可以放宽 `.syncignore.dev2`。

---

## 一键命令速查

查看帮助：

```bash
make help
# 或
make sync-help
```

查看当前变量：

```bash
make sync-show
```

变量约定：

```bash
PROFILE=cuda      # 使用 .syncignore.common + .syncignore.cuda
PAIR=dev1-cuda    # base/diff/package 的命名
ROLE=dev1         # 当前机器名字
OTHER=cuda        # 另一台机器名字
INCLUDE_PATHS=    # 可选；只扫描指定路径，常用于重要 run 回传
```

---

## dev1 与 cuda 同步流程

### 0. 在 cuda 上生成 manifest

在 cuda repo 根目录执行：

```bash
make sync-manifest PROFILE=cuda PAIR=dev1-cuda ROLE=cuda OTHER=dev1
```

生成文件类似：

```text
.sync/cuda.cuda.manifest.jsonl
```

把它手动下载到 dev1，放到：

```text
.sync-inbox/cuda.cuda.manifest.jsonl
```

也可以放任意路径，后续用 `REMOTE_MANIFEST=...` 指定。

### 1. 在 dev1 上一键生成本机 manifest 并比对

```bash
make sync PROFILE=cuda PAIR=dev1-cuda ROLE=dev1 OTHER=cuda \
  REMOTE_MANIFEST=.sync-inbox/cuda.cuda.manifest.jsonl
```

输出目录：

```text
.sync-diff/dev1-cuda/
```

重点看：

```text
copy_dev1_to_cuda.txt
copy_cuda_to_dev1.txt
delete_on_cuda.txt
delete_on_dev1.txt
conflicts.txt
```

### 2. dev1 -> cuda 打包

如果 `copy_dev1_to_cuda.txt` 非空：

```bash
make sync-pack-to-other PROFILE=cuda PAIR=dev1-cuda ROLE=dev1 OTHER=cuda
```

生成：

```text
.sync-packages/dev1-cuda/dev1-to-cuda.tgz
```

手动上传到 cuda，在 cuda repo 根目录解包：

```bash
make sync-apply-package PKG=/path/to/dev1-to-cuda.tgz
```

### 3. cuda -> dev1 打包

如果 `copy_cuda_to_dev1.txt` 非空：

1. 把 `.sync-diff/dev1-cuda/copy_cuda_to_dev1.txt` 手动上传到 cuda；
2. 在 cuda repo 根目录执行：

```bash
make sync-pack-from-list \
  LIST=/path/to/copy_cuda_to_dev1.txt \
  PKG=.sync-packages/dev1-cuda/cuda-to-dev1.tgz
```

3. 把 `cuda-to-dev1.tgz` 手动下载到 dev1；
4. 在 dev1 repo 根目录解包：

```bash
make sync-apply-package PKG=/path/to/cuda-to-dev1.tgz
```

### 4. 删除文件

先预览：

```bash
make sync-delete-preview PAIR=dev1-cuda
```

删除建议手动执行，不默认自动删。

在 macOS/Linux 都可用的安全写法：

```bash
while IFS= read -r f; do rm -f "$f"; done < .sync-diff/dev1-cuda/delete_on_dev1.txt
```

在 cuda 上同理，使用 `delete_on_cuda.txt`。

### 5. 冲突

如果 `conflicts.txt` 非空，不要 `mark-synced`。

先把冲突文件从另一台机器打包回来，人工 diff / merge。合并完成、重新应用到两边后，再继续。

### 6. 标记同步完成

确认：

- `copy_*` 都已应用；
- `delete_*` 都已处理；
- `conflicts.txt` 已人工解决；
- 两边在该 profile 下应该一致。

然后在 dev1 执行：

```bash
make sync-mark-synced PROFILE=cuda PAIR=dev1-cuda
```

生成/更新：

```text
.sync-state/last-sync-dev1-cuda.jsonl
```

把这个 base 文件也手动复制到 cuda 的同一路径。

---

## 重要 CUDA run 回传流程

当你判断某次 CUDA run 值得分析，希望同步除了 checkpoints 之外的内容时，使用 `cuda-run` profile。

假设重要 run 是：

```text
phase6/runs/phase6_grpo_xxx_20260629_120000
```

### 0. 在 cuda 上生成该 run 的 manifest

```bash
make sync-manifest PROFILE=cuda-run PAIR=cuda-run-phase6-grpo-20260629 \
  ROLE=cuda OTHER=dev1 \
  INCLUDE_PATHS=phase6/runs/phase6_grpo_xxx_20260629_120000
```

生成：

```text
.sync/cuda.cuda-run.manifest.jsonl
```

下载到 dev1：

```text
.sync-inbox/cuda.cuda-run.manifest.jsonl
```

### 1. 在 dev1 上比对

```bash
make sync PROFILE=cuda-run PAIR=cuda-run-phase6-grpo-20260629 \
  ROLE=dev1 OTHER=cuda \
  INCLUDE_PATHS=phase6/runs/phase6_grpo_xxx_20260629_120000 \
  REMOTE_MANIFEST=.sync-inbox/cuda.cuda-run.manifest.jsonl
```

通常你会关心：

```text
.sync-diff/cuda-run-phase6-grpo-20260629/copy_cuda_to_dev1.txt
```

把这个 list 上传到 cuda，在 cuda 上打包：

```bash
make sync-pack-from-list \
  LIST=/path/to/copy_cuda_to_dev1.txt \
  PKG=.sync-packages/cuda-run-phase6-grpo-20260629/cuda-run-to-dev1.tgz
```

下载 package 到 dev1 后解包：

```bash
make sync-apply-package PKG=/path/to/cuda-run-to-dev1.tgz
```

### 2. 标记该 run 同步完成

确认该 run 已回传且不含 checkpoints 后：

```bash
make sync-mark-synced PROFILE=cuda-run PAIR=cuda-run-phase6-grpo-20260629 \
  INCLUDE_PATHS=phase6/runs/phase6_grpo_xxx_20260629_120000
```

这个 pair 的 base 会是：

```text
.sync-state/last-sync-cuda-run-phase6-grpo-20260629.jsonl
```

如果以后同一个 run 又补了新日志，可复用同一个 `PAIR` 和 `INCLUDE_PATHS`。

---

## dev1 与 dev2 同步流程

和 cuda 类似，只是变量换成：

```bash
PROFILE=dev2 PAIR=dev1-dev2 ROLE=dev1 OTHER=dev2
```

在 dev2 上生成 manifest：

```bash
make sync-manifest PROFILE=dev2 PAIR=dev1-dev2 ROLE=dev2 OTHER=dev1
```

把 dev2 manifest 放到 dev1：

```text
.sync-inbox/dev2.dev2.manifest.jsonl
```

在 dev1 上比对：

```bash
make sync PROFILE=dev2 PAIR=dev1-dev2 ROLE=dev1 OTHER=dev2 \
  REMOTE_MANIFEST=.sync-inbox/dev2.dev2.manifest.jsonl
```

同步完成后：

```bash
make sync-mark-synced PROFILE=dev2 PAIR=dev1-dev2
```

复制 base：

```text
.sync-state/last-sync-dev1-dev2.jsonl
```

到 dev2。

---

## 第一次初始化

第一次没有 base 时，`make sync` 会警告：

```text
BASE not found ... comparing without base
```

这时只能得到：

```text
only_dev1.txt
only_cuda.txt
modified_without_base.txt
```

第一次需要人工决定同步方向。把两台机器整理到你认可的一致状态后，再执行：

```bash
make sync-mark-synced PROFILE=cuda PAIR=dev1-cuda
# 或
make sync-mark-synced PROFILE=dev2 PAIR=dev1-dev2
```

之后就可以使用三方比较自动推断方向。

---

## Agent 执行原则

Agent 在执行同步时必须遵守：

1. 不要自动删除文件，除非用户明确确认；
2. `conflicts.txt` 非空时，不要执行 `sync-mark-synced`；
3. `last-sync-*` 只能在用户确认同步完成后更新；
4. 不要修改 `.sync-state/last-sync-*.jsonl` 内容，只能重新生成；
5. 如果 `BASE` 缺失，只能报告差异，不能声称已可靠判断方向；
6. 如果同步范围变化，必须使用新的 profile 或重建 base；
7. 任何 `.env`、密钥、token、私有配置默认不上传 CUDA。

---

## 常见问题

### last-sync 维护困难吗？

不困难。它是自动生成的，只要记住：

> 同步完成后才更新。

### 忘了更新 last-sync 会怎样？

通常只是下次误报冲突增多，不一定丢数据。

### 提前更新 last-sync 会怎样？

危险。可能把未同步状态当成基线，导致后续方向判断错误。

### tar 解包时出现 LIBARCHIVE.xattr.com.apple.provenance warning 正常吗？

正常。那是 macOS tar 写入的扩展属性，Linux tar 不认识时会提示：

```text
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
```

一般不影响文件内容。Makefile 打包命令已设置 `COPYFILE_DISABLE=1`，后续新包会尽量避免带这些 macOS 扩展属性。

如果第一次包已经在 Linux 上解出了大量 `._xxx` AppleDouble 文件，它们不是项目文件。`.syncignore.common` 已忽略 `._*` 和 `__MACOSX/`；也可以在 CUDA repo 根目录清理：

```bash
find . -name '._*' -type f -delete
find . -name '__MACOSX' -type d -prune -exec rm -rf {} +
```

### 可以把 .sync-state 放进 Git 吗？

不建议。它是机器同步状态，不是项目源码。

---

## 当前待讨论

需要进一步确认：

1. `phase6/runs/**/free_rollout_trajectories.jsonl` 对重要 run 是否也要回传，还是有时太大；
2. `models/` 是否永远不同步，还是 dev2 需要备份；
3. `context.md` / `progress.md` 是否应该在 dev1-dev2 之间同步；
4. 是否需要一个专门的 `reports` profile，用于只同步小型训练报告和 handoff 文档。
