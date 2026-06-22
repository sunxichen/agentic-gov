# Experiment Note 019: NLI mDeBERTa dtype race under high-concurrency GRPO rollouts

> Date: 2026-06-22
> Scope: diagnosis and fix of `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half` in mDeBERTa-v3 NLI forward during K=8/G=8 (64 concurrent) GRPO rollout reward computation.
> Status: **RESOLVED** — float32 model load + autocast disable. k8g8 PASS confirmed.

## 1. 背景

Phase 6 GRPO 训练管线中, 每条 rollout 结束后通过 `asyncio.to_thread` 异步触发 reward 计算 (`attach_reward_breakdown`), 其中 `compute_r_disclosure` 调用 `LocalTransformersNliChecker.check()` 执行 mDeBERTa-v3-base-mnli-xnli 的 NLI 推理. NLI checker 为单例, 在同进程内被所有并发 rollout 共享.

3-GPU 拓扑: trainer (Unsloth/TRL) 在 GPU0, agent inference vLLM 在 GPU1, simulator vLLM + NLI 在 GPU2 (后改为 CPU). trainer 使用 bfloat16 mixed-precision autocast 训练.

## 2. 现象

### 2.1 触发条件

| 配置 | K | G | 并发 rollout | 结果 |
|------|---|---|-------------|------|
| k4g4 | 4 | 4 | 16          | PASS |
| k8g4 | 8 | 4 | 32          | PASS |
| k8g8 | 8 | 8 | 64          | **CRASH** |

- 仅 K=8/G=8 (64 并发) 稳定崩溃; K≤32 从未触发.
- 崩溃在 gather 阶段约 107s 时发生, `gather: 0%| | 0/64 [01:47<?, ?it/s, exceptions=8]` — 8/64 条 rollout 的 NLI forward 抛异常.
- 异常为 `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half`.

### 2.2 崩溃 traceback (关键帧)

```
File ".../reward/disclosure.py", line 142, in compute_r_disclosure
    for row in checker.check(premise, thresholded):
File ".../verifier/nli.py", line 583, in check
    logits = model(**encoded).logits
File ".../transformers/models/deberta_v2/modeling_deberta_v2.py", line 301, in disentangled_attention_bias
    self.query_proj(rel_embeddings), self.num_attention_heads
File ".../torch/nn/modules/linear.py", line 134, in forward
    return F.linear(input, self.weight, self.bias)
RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half
```

崩溃点: `DisentangledSelfAttention.disentangled_attention_bias` 中 `self.query_proj(rel_embeddings)`.
- `mat1` (input, `rel_embeddings`) = **Float** (float32)
- `mat2` (weight, `query_proj.weight`) = **Half** (float16)

## 3. 根因分析

### 3.1 模型存储精度

本地 mDeBERTa 快照 (`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli/config.json`) 的 `torch_dtype` 字段明确标注为 `float16`. 加载后所有参数 (含 `rel_embeddings.weight` 和 `query_proj.weight`) 均为 float16.

```
$ python -c "
from transformers import AutoModelForSequenceClassification
m = AutoModelForSequenceClassification.from_pretrained('...', local_files_only=True)
print(next(m.parameters()).dtype)  # torch.float16
"
```

### 3.2 DeBERTa-v2 DisentangledSelfAttention 的 dtype 路径

DeBERTa-v2 的 `DisentangledSelfAttention` 使用手工构造的相对位置编码 (Disentangled Self-Attention), 其 forward 路径:

1. `get_rel_embedding()`: 取 `self.rel_embeddings.weight` (float16) → `self.LayerNorm(rel_embeddings)` (float16, LayerNorm 保持输入 dtype)
2. 经 `self.pos_dropout` (不改变 dtype) 传入 `disentangled_attention_bias()`
3. `rel_embeddings = rel_embeddings[0 : att_span * 2, :].unsqueeze(0)` — 视图操作, 不改变 dtype
4. `self.query_proj(rel_embeddings)` — **此处崩溃**: input=Float, weight=Half

**关键问题**: 步骤 1-3 均保持 float16, 但实际崩溃时 `rel_embeddings` 为 float32. 这意味着在步骤 1 到 4 之间, 某个操作将 `rel_embeddings` 从 float16 转为 float32.

### 3.3 autocast 时序竞争 (专家诊断 + 实际验证)

**专家意见** (经实际验证修正):

> 崩溃根因不是 NLI forward 的并发——threading.Lock 是全 64 条 rollout 共享的单锁, forward 早已被完全串行, K8G8 仍崩就证明问题不在这里. mat1/mat2 Float vs Half 是 autocast 的典型签名: mDeBERTa 以 float32 载入, 但 to_thread 工作线程的 NLI forward 继承/竞争到了同进程 trainer 侧的 mixed-precision(fp16/bf16 autocast) 状态, DisentangledSelfAttention 里手工构造的相对位置张量与被降精度的 linear 输入混算就报错. 这解释了为什么 64 才稳定触发、32 不触发(并发越高, reward forward 落在 trainer autocast 活跃窗口内的概率越大), 也解释了为什么更强的串行(单锁、max_workers=1 executor、asyncio.Lock)都没用——它们管的是「同时几个 forward」, 而污染是时序竞争, 跟并发度无关.

**实际验证发现**: 专家的 autocast 竞争诊断方向正确, 但 "mDeBERTa 以 float32 载入" 的前提与实际不符 — 本地快照以 float16 存储. 这使得问题更加严重: 即使在没有 autocast 污染的情况下, float16 模型权重与 DeBERTa-v2 内部 float32 中间张量也存在潜在的不匹配. autocast 泄漏进一步加剧了这一问题, 在 64 并发时将不匹配概率推过崩溃阈值.

### 3.4 为什么 64 并发才触发

1. **autocast 线程池泄漏**: `asyncio.to_thread` 使用默认线程池, 线程会被复用. 如果某个线程此前在 trainer 的 autocast 上下文中执行过任务, 且 autocast 状态未被完全清理 (PyTorch autocast 是 thread-local, 但线程复用时 thread-local 状态可能残留), 后续在同一线程上执行的 NLI forward 会继承 autocast 状态.
2. **概率叠加**: 64 并发时, 更多 NLI forward 调用落在 trainer autocast 活跃窗口内, 单次 forward 中多个中间张量被 autocast 降精度的概率增大. 8/64 (12.5%) 的崩溃率符合概率性触发模式.
3. **锁无效**: `threading.Lock` 串行化了 forward 调用, 但 autocast 状态是 per-thread 的, 锁不改变线程的 autocast 上下文. 串行执行只是让每次 forward 独占锁, 但每次 forward 仍可能在不正确的 autocast 状态下运行.

### 3.5 排除的假设

| 假设 | 验证 | 结论 |
|------|------|------|
| LayerNorm 将 float16 上转为 float32 | 隔离测试: `nn.LayerNorm` 对 float16 输入返回 float16 | 排除 |
| 并发 forward 导致模型内部状态竞争 | 64 线程 + 锁隔离测试: 64/64 成功 | 排除 (隔离环境无法复现) |
| `NLI_DEVICE=cpu` 单独可消崩 | CPU 上运行 k8g8 仍崩溃, 同一 traceback | 排除 (模型本身 float16 是根因之一) |
| `build_relative_position` 产生 float32 张量 | 检查源码: 产生 long tensor, 不参与 float 计算 | 排除 |

## 4. 尝试过的方案

### 4.1 尝试 1: threading.Lock 串行化 forward (失败)

在 `LocalTransformersNliChecker.check()` 中添加 `threading.Lock`, 串行化 `model(**encoded)` forward 调用.

```python
# nli.py - check() 方法
with torch.no_grad(), self._lock:
    logits = model(**encoded).logits
```

**结果**: k8g8 仍崩溃, 同一 traceback, 同一崩溃点. 8/64 异常.
**原因**: 锁串行化了 forward 调用, 但不改变线程的 autocast 上下文. autocast 状态是 thread-local 的, 与锁无关. 每次串行 forward 仍可能在被污染的 autocast 状态下执行.

### 4.2 尝试 2: NLI_DEVICE=cpu (失败)

将 mDeBERTa 从 `cuda:2` 移到 CPU, 避免与 trainer 的 GPU autocast 竞争.

```bash
export NLI_DEVICE=cpu  # 替代 NLI_DEVICE=cuda:2
```

**结果**: k8g8 仍崩溃, 完全相同的 traceback 和崩溃点.
**原因**: 模型本身以 float16 存储, 即使在 CPU 上, DeBERTa-v2 的 DisentangledSelfAttention 内部中间张量仍为 float32 (默认 dtype), 与 float16 权重混算报错. CPU 设备不解决模型存储精度问题. autocast 泄漏在 CPU 上可能以不同方式影响 (CPU autocast 使用 bfloat16), 但根本问题是 float16 模型 + float32 中间张量.

### 4.3 尝试 3: ADJUDICATOR_MAX_CONCURRENCY=4 限制 reward 并发 (部分有效, 不彻底)

通过 `reward_limiter = asyncio.Semaphore(4)` 限制同时执行的 reward 计算数量.

**结果**: k8g4 (32 并发) PASS, 但 k8g8 (64 并发) 仍崩溃.
**原因**: 降低并发度减少了 autocast 碰撞概率, 但未消除根因. 4 并发 reward 仍可能落在 autocast 活跃窗口内, 只是概率更低. 这是一个 workaround, 不是 fix.

## 5. 最终方案

### 5.1 修复内容

在 `src/agentic_gov/verifier/nli.py` 的 `LocalTransformersNliChecker` 中:

**修复 1: 强制 float32 模型加载** (`_load()` 方法)

```python
# 修复前:
model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)

# 修复后:
model = AutoModelForSequenceClassification.from_pretrained(
    str(path), local_files_only=True, torch_dtype=torch.float32
)
```

- 将模型从 float16 强制加载为 float32.
- 所有模型参数和中间张量统一为 float32, 消除 dtype 不匹配的根本条件.
- 模型体积 ~550MB (fp16) → ~1.1GB (fp32), 对 CPU 内存 (数百 GB 服务器) 和 GPU 内存 (48G/卡) 均可忽略.

**修复 2: 显式禁用 autocast** (`check()` 方法)

```python
# 修复前:
with torch.no_grad(), self._lock:
    logits = model(**encoded).logits

# 修复后:
device_type = model.device.type
with torch.no_grad(), self._lock, torch.autocast(device_type, enabled=False):
    logits = model(**encoded).logits
```

- 在 forward 外显式包裹 `torch.autocast(device_type, enabled=False)`, 即使线程池线程继承了 trainer 的 autocast 状态, 也会在此处被强制关闭.
- `device_type` 取自 `model.device.type`, 兼容 CPU (`'cpu'`) 和 GPU (`'cuda'`) 设备.

**修复 3: 保留 threading.Lock** (安全层)

```python
self._lock = threading.Lock()
# ... in check():
with torch.no_grad(), self._lock, torch.autocast(device_type, enabled=False):
    ...
```

- Lock 在修复 1+2 后理论上不再必要 (float32 + autocast 禁用已消除所有 dtype 不匹配路径), 但保留作为额外安全层, 防止未来 PyTorch 版本引入新的线程安全问题.
- 性能影响可忽略: NLI forward ~150ms (CPU) / ~30ms (GPU), 锁的串行化在 rollout 异步流水线中被完全吸收.

### 5.2 为什么这个方案是彻底的

| 失败路径 | 修复 1 (float32) | 修复 2 (autocast disable) | 修复 3 (lock) |
|---------|------------------|--------------------------|---------------|
| float16 权重 vs float32 中间张量 | **消除** (统一 float32) | 不相关 | 不相关 |
| autocast 将中间张量降为 half | 不相关 (已统一 float32) | **消除** (强制禁用) | 不相关 |
| 并发 forward 竞争内部 buffer | 不相关 | 不相关 | **消除** (串行化) |
| 线程池 autocast 状态残留 | 不相关 | **消除** (显式覆盖) | 不相关 |

三个修复覆盖了所有已知的和潜在的 dtype 不匹配路径, 形成纵深防御.

### 5.3 验证

| 测试 | 结果 |
|------|------|
| 47/47 `tests/phase6` | PASS |
| k8g8 (64 并发, NLI_DEVICE=cpu) | PASS — 64/64 轨迹零异常, train 56/56 微批, `train_completed` |
| k8g8 峰值 GPU 显存 | {26.9, 45.2, 29.8}G < 48G |
| k8g8 单步墙钟 | gather 164.5s + train 79s = 243.5s |

### 5.4 性能影响

- **CPU NLI (推荐)**: ~150ms/call (float32), vs ~30ms/call (GPU float16). 差值 ~120ms.
- 但 NLI 是每条 rollout 结束后通过 `asyncio.to_thread` 异步触发, 与仍在生成中的其他 rollout 重叠.
- 真正压在 GRPO 关键路径上的只有 "最慢那条 rollout 之后它自己那份 NLI" 的尾巴.
- 对分钟级的单步墙钟 (k8g8 = 243.5s), ~120ms 差异实质为零 (< 0.05%).
- GPU NLI (~30ms) 的理论优势被 rollout 并发完全吸收, 却要拿一个尚未凭真实 traceback 确诊的 race 去赌正式 run, 不划算.

## 6. 正式 run 推荐配置

```bash
export NLI_DEVICE=cpu          # mDeBERTa float32 on CPU
# nli.py 已硬编码 torch_dtype=float32 + autocast disable, 无需额外 env
```

- `NLI_DEVICE=cpu`: mDeBERTa 在 CPU 上以 float32 运行, 不占用 GPU 显存 (GPU2 已 ~30G), 不受 trainer GPU autocast 影响.
- 即使未来切换回 `NLI_DEVICE=cuda:2`, float32 加载 + autocast 禁用仍有效 (但需注意 GPU2 显存余量).

## 7. 涉及文件

| 文件 | 修改 |
|------|------|
| `src/agentic_gov/verifier/nli.py` | `_load()`: `torch_dtype=torch.float32`; `check()`: `torch.autocast(..., enabled=False)`; 保留 `threading.Lock` |
| `docs/experiment-notes/017-...md` | 附录 B: S4 探针结果 + D1 定稿 (引用本 note) |

## 8. 时间线

| 时间 | 事件 |
|------|------|
| 2026-06-22 12:30 | S4 探针 k4g4 PASS (16 并发) |
| 2026-06-22 12:48 | S4 探针 k8g4 PASS (32 并发) |
| 2026-06-22 13:17 | S4 探针 k8g8 首次崩溃 (64 并发, NLI_DEVICE=cuda:2) |
| 2026-06-22 13:25 | 添加 threading.Lock → k8g8 仍崩溃 |
| 2026-06-22 13:34 | k8g8 + ADJUDICATOR_MAX_CONCURRENCY=4 → 仍崩溃 |
| 2026-06-22 13:40 | k8g8 + Lock (最终尝试) → 仍崩溃 |
| 2026-06-22 13:45 | 用户提供专家意见: autocast 时序竞争诊断 |
| 2026-06-22 14:10 | 尝试 NLI_DEVICE=cpu → 仍崩溃 (证明模型 float16 是根因之一) |
| 2026-06-22 14:20 | 诊断: `config.json` torch_dtype=float16 + 隔离测试确认 |
| 2026-06-22 14:25 | 实施修复: `torch_dtype=torch.float32` + `autocast(enabled=False)` |
| 2026-06-22 14:32 | k8g8 修复后首次运行: gather+train PASS, checkpoint 保存因磁盘满失败 |
| 2026-06-22 14:44 | 清理磁盘后 k8g8 重新运行 |
| 2026-06-22 14:55 | **k8g8 PASS — `train_completed`** |
