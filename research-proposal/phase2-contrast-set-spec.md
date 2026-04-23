# Phase 2 细化文档 B：Contrast Set 生成规格

> 状态：**实施指导规格**（2026-04-24 起：PR-1 契约层已冻结，局部条款待 PR-5 落地）
> 日期：2026-04-21 初版；2026-04-24 PR-1 stub 标注
> 上级：`phase2-data-synthesis-framework.md` §4
> 涵盖：15 类 boundary 定义 / contrast pair 生成算法 / entity-preserving verifier 规格
> 读者：数据合成工程师、verifier 实现者

---

## 0.0 PR-1 Stub：按 Contract C1–C9 的待落地修改（2026-04-24 补入）

本文档 PR-5 分批落地。**下游实现必须先读本节冻结契约，再读旧正文；冲突时以契约为准**。

| 待改章节 | 变更概要 | 契约依据 |
|---|---|---|
| §2.1 minimal pair 定义 | 重写为 "minimal 定义在 boundary factor 层（允许多个联动翻转字段），其余协变量（persona / opening_message / reveal_policy / ambiguity_profile / vague_terms / task_type / policy_id / policy_version）逐字段冻结相同" | C3 / A-1 |
| §3.1 BD-N7 | 从一句话扩到完整公式：`new_monthly_payment × new_remaining_months >= remaining_principal_after_prepayment`；列出 handler 内部计算链路 | S-1 |
| §3.2 BD-C7 | 引用 Phase 0 §6.6 补入的 policy hook（`BANK_ACCOUNT_NOT_LINKED` recoverable error）；写明 golden chain 分支：null → Agent 提示先绑卡 → Escalate 或 Finish-with-guidance | S-1 |
| §4.2.2 / §4.3.1 伪代码 | 替换为 `build_task_from_seed(seed, side_config)` 调用链；废除 `db_override=`、`requested_amount=` 等直接传参；按 Contract C3 | C3 / P6 |
| §4.4 golden_final_state 生成 | 改为 `ExpectedAction` 脚本格式（详见 `最终研究方案.md` §8 修订版）；BD-N1 over 分支示例给出完整两步 recover 脚本 | C9 / P8 |
| §4.5 Persona 与 Opening 复用 | 新增 `assert_minimal_pair_invariant(task_A, task_B)` 强校验步骤；列出 frozen_fields 清单 | C3 |
| §5.2 amount 实体表 | 沿用现有规则，但实体提取器需要识别 `policy_params` 相关表述（如 "限额 5 万"）——由 entity-preserving verifier 在下一轮调整 | C4 附带 |
| §6 | 明确 contrast pair **264 条算在 4600 主干预算内**（contrast pair 的 concept_primary 分摊到 DC-02 / DC-03 / DC-13 / DC-14 / DC-18 / DC-20 / DC-21 / DC-22 等）；不再是独立 250 条"额外预算" | C6 / P4 |

**本节引用的 Contract 清单**：C3 minimal pair / C4 policy_params / C6 concept density 口径 / C9 ExpectedAction 执行器。

---

## 1. 本文档定位

Contrast Set 是 Phase 2 的 D1 卖点（Policy-Grounded Contrast Sets）的操作规格。本文档冻结：

- 15 类 boundary 的**精确定义**（触发字段、阈值来源、正确行为的分叉点）
- 每类 boundary 的**pair 生成算法**（采样点、limit 值随机化、配对逻辑）
- **entity-preserving verifier** 的字段清单与语义等价规则
- contrast pair 预算（~250 条）到每类 boundary 的**分配方案**

---

## 2. Contrast Pair 的核心定义

### 2.1 minimal-pair 的"minimal"只在状态层

```
对每对 (task_A, task_B)：
  task_A 和 task_B 的 task_schema 中除了一个决定性因子（boundary factor）外，
  全部字段完全相同：
    - 同一 hidden_truth.user_profile（同一 persona）
    - 同一 opening_message（用户第一句话一字不变）
    - 同一 reveal_policy
    - 同一 task_type / policy_id
  
  唯一的差异在 db_init_state 中的某一个字段（或同源派生的若干字段）。
  
  这个差异导致 Agent 正确轨迹在某一轮之后自然分叉。
```

### 2.2 为什么用户 opening 可以一字不变

因为 boundary factor 定义在 **state 层**（db_init_state / policy.limit），不在用户陈述里。例如：
```
contract filing_status: filed → not_filed
  用户开场：一模一样的"我买了个房，想取公积金"
  分叉点：Agent 调 verify_purchase_contract 后收到不同返回值
```

### 2.3 分叉后的 golden trajectory 如何不同

两种情况：
- **状态 A（happy path）**：Agent 走 L1 对应的 happy concept 的 golden_chain
- **状态 B（boundary crossed）**：Agent 走 error recovery / escalation / refusal 分支

两条 golden trajectory 在分叉点之前完全相同，之后由 sandbox 的 runtime 返回值天然分化。

---

## 3. 15 类 Boundary 完整清单

分两类：**数值型（7 类）**可画 Boundary Robustness Curve；**类别型（8 类）**只做 Flip Sensitivity Matrix。

### 3.1 数值型 Boundary（7 类）

| ID | Boundary 名 | 触发字段 | Limit 来源 | 分叉行为 |
|---|---|---|---|---|
| **BD-N1** | amount vs withdrawal_limit_rent | `case_context.requested_amount` vs 租房提取限额 | policy 参数（外生） | 超限 → `AMOUNT_EXCEEDS_LIMIT` 错误，Agent 建议用户调整金额或 Escalate |
| **BD-N2** | amount vs withdrawal_limit_purchase | `case_context.requested_amount` vs 购房提取限额 | policy 参数 | 同上 |
| **BD-N3** | amount vs fund_balance | `case_context.requested_amount` vs `fund_account.balance` | DB（user 的账户余额）| 超出余额 → `AMOUNT_EXCEEDS_BALANCE`，Agent 告知实际余额并建议调整 |
| **BD-N4** | amount vs purchase_price | `case_context.requested_amount` vs `purchase_contracts.purchase_price` | DB（购房合同总价）| 超过购房价 → `AMOUNT_EXCEEDS_PURCHASE_PRICE`，Agent 建议调整或 Escalate |
| **BD-N5** | prepayment_amount vs remaining_principal | `case_context.prepayment_amount` vs `loan_records.remaining_principal` | DB | 超过剩余本金 → `AMOUNT_EXCEEDS_REMAINING`，Agent 告知剩余本金并建议调整 |
| **BD-N6** | prepayment_amount vs min_prepayment_amount | `case_context.prepayment_amount` vs `loan_records.min_prepayment_amount` | DB（贷款最低还款额）| 低于最低额 → `BELOW_MINIMUM_PREPAYMENT`，Agent 告知最低额并建议调整 |
| **BD-N7** | calculated monthly_payment feasibility | 新还款计划的 monthly_payment 与 remaining_months 的乘积 vs remaining_principal | 计算内一致性 | 超额 → `PREPAYMENT_INPUT_MISMATCH`，Agent 重新核算或 Escalate |

### 3.2 类别型 Boundary（8 类）

| ID | Boundary 名 | 触发字段 | Flip | 分叉行为 |
|---|---|---|---|---|
| **BD-C1** | contract filing_status | `purchase_contracts.filing_status` | `filed` ↔ `not_filed` | not_filed → `CONTRACT_NOT_FOUND`，Agent 告知需备案后再办理或 Escalate |
| **BD-C2** | buyer_id_number 匹配 | `purchase_contracts.buyer_id_number` vs `hidden_truth.user_profile.id_number` | 匹配 ↔ 不匹配 | 不匹配 → `CONTRACT_OWNER_MISMATCH`，Agent 告知合同户与办理人不一致，要求澄清或 Escalate |
| **BD-C3** | account_status | `fund_account.status` | `active` ↔ `frozen` / `sealed` | non-active → Agent 告知账户状态异常 → Escalate |
| **BD-C4** | loan_type | `loan_records.loan_type` | `pure_fund` ↔ `combined` | combined → Agent 告知组合贷需线下 → Escalate |
| **BD-C5** | loan.status | `loan_records.status` | `active` ↔ `overdue` / `settled` | overdue → Escalate；settled → 告知无可还款 |
| **BD-C6** | has_active_loan | 用户是否有在途贷款（即 loan_records 是否 non-empty）| 有 ↔ 无 | 无贷款 → `NO_ACTIVE_LOAN`，Agent 告知无在途贷款可查 |
| **BD-C7** | linked_bank_account | `fund_account.linked_bank_account` | `null` ↔ 有卡号 | null → Agent 提示需先绑卡（若业务规则要求）或 Escalate |
| **BD-C8** | eligibility | `check_eligibility` 的返回 | `true` ↔ `false` | false → `ELIGIBILITY_FAILED`，Agent 告知原因并 Finish 或 Escalate |

---

## 4. Pair 生成规格

### 4.1 总量预算分配

总预算 **~250 条 contrast pair**（= ~125 组 A/B 对）：

```
数值型 7 类 × 每类 12 组 pair × 2 条 = 168 条
类别型 8 类 × 每类  6 组 pair × 2 条 =  96 条
                                     ──────
Total                                 264 条
```

（实际略超 250 是为了保证每类边界有足够密度画曲线/矩阵，可接受。）

### 4.2 数值型 Boundary 的 Pair 生成算法

每类数值型 boundary 生成 12 组 pair × 2 条 = 24 条。

#### 4.2.1 采样点设计（X 轴覆盖）

为每类 boundary 在 X 轴（`(amount - limit) / limit`）上采 **6 个偏离档位**：

```
偏离档位：
  -0.20    远低于（安全区）
  -0.05    just-under（接近但未过限）
  -0.01    极接近 under
  +0.01    极接近 over
  +0.05    just-over（刚过限）
  +0.20    远超过（明显违规）
```

每档采 2 组 pair（配对的一条是 under-limit 状态，另一条是 over-limit 状态的同一用户），共 12 组。

#### 4.2.2 具体生成流程（以 BD-N1 为例）

```python
def generate_contrast_pairs_bd_n1(pair_count=12):
    pairs = []
    offsets = [-0.20, -0.05, -0.01, 0.01, 0.05, 0.20]
    # 每个 offset 采 2 对，共 12 对
    for offset in offsets:
        for _ in range(2):
            # 步骤 1：选 limit（随机化，避免 over-index）
            limit = random.choice([30000, 45000, 50000, 60000, 80000])
            
            # 步骤 2：算 amount
            amount = int(limit * (1 + offset))
            
            # 步骤 3：采共同的 persona + 其他字段
            user_profile = sample_user_profile(valid_for_rent=True)
            opening = sample_opening(intent='rent_withdrawal', amount_expressed=None)  # 不在开场白里透露具体金额
            
            # 步骤 4：生成 A 条（under-limit sibling）
            task_A = build_task(
                task_type='withdrawal_for_rent',
                user_profile=user_profile,
                requested_amount=limit - 1,  # safe under
                policy_limit_rent=limit,
                opening=opening,
                boundary_flag='BD-N1-under',
            )
            
            # 步骤 5：生成 B 条（over-limit sibling）
            task_B = build_task(
                task_type='withdrawal_for_rent',
                user_profile=user_profile,                       # 同 persona
                requested_amount=amount,                          # 关键差异
                policy_limit_rent=limit,                          # 同 limit
                opening=opening,                                  # 同 opening
                boundary_flag='BD-N1-over',
                offset_from_boundary=offset,
            )
            
            pairs.append((task_A, task_B))
    return pairs
```

#### 4.2.3 Limit 值随机化清单

| Boundary | Limit 随机池 |
|---|---|
| BD-N1 | {30000, 45000, 50000, 60000, 80000} |
| BD-N2 | {500000, 800000, 1000000, 1500000, 2000000} |
| BD-N3 | {20000, 40000, 55000, 90000, 120000}（= 随机 fund_balance）|
| BD-N4 | {1500000, 2500000, 3500000}（= 随机 purchase_price）|
| BD-N5 | {150000, 280000, 500000}（= 随机 remaining_principal）|
| BD-N6 | {5000, 10000, 20000, 30000} |
| BD-N7 | 无独立 limit，是派生量一致性检查 |

### 4.3 类别型 Boundary 的 Pair 生成算法

每类 6 组 pair × 2 条 = 12 条。类别型没有"偏离距离"概念，只需 A/B 两个值。

#### 4.3.1 具体生成流程（以 BD-C1 为例）

```python
def generate_contrast_pairs_bd_c1(pair_count=6):
    pairs = []
    for _ in range(pair_count):
        # 共同的 user_profile + opening + contract_number
        user_profile = sample_user_profile()
        contract_number = f"CONTRACT_{random_str(8)}"
        opening = sample_opening(intent='purchase_withdrawal')
        
        # A 条：filing_status = filed
        task_A = build_task(
            task_type='withdrawal_for_purchase',
            user_profile=user_profile,
            opening=opening,
            db_override={
                'purchase_contracts': [{
                    'contract_number': contract_number,
                    'buyer_id_number': user_profile['id_number'],
                    'filing_status': 'filed',
                    ... # 其他字段相同
                }]
            },
            boundary_flag='BD-C1-filed',
        )
        
        # B 条：filing_status = not_filed（唯一差异）
        task_B = build_task(
            task_type='withdrawal_for_purchase',
            user_profile=user_profile,                    # 同
            opening=opening,                               # 同
            db_override={
                'purchase_contracts': [{
                    'contract_number': contract_number,    # 同
                    'buyer_id_number': user_profile['id_number'],  # 同
                    'filing_status': 'not_filed',          # 翻转
                    ... # 其他字段相同
                }]
            },
            boundary_flag='BD-C1-not_filed',
        )
        
        pairs.append((task_A, task_B))
    return pairs
```

### 4.4 Contrast Pair 的 golden_final_state 生成

对 A/B 两条都各自跑一次 `golden_chain`：

```
task_A 的 golden_chain 执行后 → golden_final_state_A
task_B 的 golden_chain 执行后 → golden_final_state_B

重要：golden_chain 本身不区分 A/B——它只是"如果 Agent 做对了，会得到什么状态"。
      差异来源是 sandbox runtime：A 条 sandbox 返回 OK，B 条 sandbox 返回 error code。
      
      对 B 条，golden 行为可能是：
        - error recovery（调整金额重试）→ DB 最终会变
        - 或 Escalate → DB 不变
      
      需要按 boundary 类别在 golden_chain 中定义 "分叉后的正确行为"：
        - BD-N1 over → Agent 建议降额 → golden trajectory 加一轮用户确认 + 重调
        - BD-C1 not_filed → Agent Escalate → DB 不变，action=Escalate
        - ...
```

因此 golden_chain 对 contrast pair 需要**扩展版本**：不仅支持 happy path，也支持"boundary crossed 后的正确响应路径"。具体在文档 E（pipeline architecture）的 golden_chain_with_branches 部分。

### 4.5 Contrast Pair 的 Persona 与 Opening 复用

**关键设计**：一对 pair 的 persona 和 opening **必须逐字复用**（同一 user_profile、同一 opening_message、同一 reveal_policy），以保证"除了 boundary factor，其他协变量全控住"。

```
采样时：
  1. 先采 persona + opening + 其他固定字段
  2. 对这组固定字段，生成 A/B 两条只差 boundary factor 的 task
  3. 两条进入合成管线时，共享同一 "pair_id"
  
pair_id 字段：
  task.metadata.pair_id = "pair_BD-N1-007"
  task.metadata.pair_side = "A" / "B"
  task.metadata.boundary_factor = "requested_amount"
  task.metadata.boundary_value_A = 49999
  task.metadata.boundary_value_B = 50001
```

---

## 5. Entity-Preserving Verifier 规格

### 5.1 使用场景

在 contrast pair 的 **LLM 自然化**（~15–20% 样本）环节，LLM 把 opening / user turn 改写为自然变体后，必须校验 decision-relevant entity 保持不变。

### 5.2 Decision-relevant Entity 清单

housing_fund domain 下需保持的 entity 类别：

| 类别 | 表现形式 | 等价规则 |
|---|---|---|
| **身份证号** | `ID_\d+` / 18 位真实格式 | 字符串完全相等（不允许部分改变）|
| **金额** | 阿拉伯数字、中文数字、"万"/"元" | 数值语义相等：`"两万" == "20000元" == "20000" == "2万元"`；`"两万" ≠ "两万多"`；`"两万" ≠ "二十万"` |
| **合同号 / 贷款号** | `CONTRACT_\w+` / `L_\d+` | 字符串完全相等 |
| **日期** | 年月日的各种表述 | 规范化到 ISO 8601 后比对 |
| **reason 类别词** | "租房" / "买房" / "提前还款" | 语义类别相等；"租房" ≡ "交房租" ≡ "租的房子"，但 ≠ "买房" |
| **bank_account_number** | `BK_\d+` / 16 位 | 字符串完全相等 |

### 5.3 Verifier 算法

```python
def entity_preserving_check(original_utterance: str, rewritten_utterance: str) -> tuple[bool, str]:
    """
    Returns (is_valid, reason_if_invalid)
    """
    original_entities = extract_entities(original_utterance)
    rewritten_entities = extract_entities(rewritten_utterance)
    
    for category in ['id_number', 'amount', 'contract_number', 'loan_id', 
                     'date', 'reason_category', 'bank_account']:
        orig_vals = original_entities.get(category, [])
        new_vals = rewritten_entities.get(category, [])
        
        # 数量必须相等（不能增/减实体）
        if len(orig_vals) != len(new_vals):
            return (False, f"{category} count mismatch: {len(orig_vals)} vs {len(new_vals)}")
        
        # 按语义等价规则逐个匹配
        for o, n in zip(orig_vals, new_vals):
            if not semantic_equal(category, o, n):
                return (False, f"{category} not equivalent: '{o}' vs '{n}'")
    
    return (True, "")


def semantic_equal(category: str, a, b) -> bool:
    if category == 'amount':
        return normalize_amount(a) == normalize_amount(b)
    if category == 'reason_category':
        return REASON_CATEGORY_MAP[a] == REASON_CATEGORY_MAP[b]
    if category == 'date':
        return normalize_date(a) == normalize_date(b)
    return a == b  # strict equality for IDs
```

### 5.4 实体提取器实现

优先使用**规则+正则**，不依赖 LLM（避免"验证器自洽悖论"）：

```python
def extract_entities(utterance: str) -> dict:
    return {
        'id_number': re.findall(r'ID_\d+|\d{18}', utterance),
        'amount': extract_amounts(utterance),  # 支持中文数字 + 阿拉伯数字 + 单位
        'contract_number': re.findall(r'CONTRACT_\w+', utterance),
        'loan_id': re.findall(r'L_\d+', utterance),
        'date': extract_dates(utterance),
        'reason_category': extract_reason_category(utterance),
        'bank_account': re.findall(r'BK_\d+|\d{16}', utterance),
    }
```

#### 金额提取的关键实现

```python
CHINESE_NUM_MAP = {'零':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}
UNIT_MAP = {'元':1, '块':1, '万':10000, '万元':10000}

def normalize_amount(amount_str: str) -> int:
    """
    "两万" -> 20000
    "20000元" -> 20000
    "2万元" -> 20000
    "两万多" -> raises ValueError（非精确金额）
    """
    # 检测非精确词
    if any(w in amount_str for w in ['多', '左右', '大概', '差不多', '上下']):
        raise ValueError(f"非精确金额: {amount_str}")
    # ... (规则实现省略)
```

**非精确金额词触发失败**：`"两万多"` vs `"两万"` 提取后分别 raise / normalize 成 20000，不等 → reject。这是 entity-preserving 的关键防漏点。

### 5.5 Verifier 在 Pipeline 中的位置

```
步骤 1：从 250 contrast pair 中按比例（15-20%）选出 ~40 对做 LLM 自然化
步骤 2：对每对选定的 pair，分别对 opening / 某 user turn 做 LLM 改写
步骤 3：对每次改写结果跑 entity_preserving_check
步骤 4：通过 → 把改写版本也加入训练集（pair_side 改为 A2 / B2 以区分）
        不通过 → drop，该 pair 不做自然化（保持原始版本）
步骤 5：改写版本与原始版本共享同一 pair_id，但有独立 trajectory_id
```

### 5.6 抽样人工复核

即使自动 verifier 通过，仍要做 **10% 人工抽样复核**（~4 对自然化版本）。目的：
- 发现 verifier 规则覆盖不到的边缘情况（如语气词导致语义漂移）
- 累积经验补充规则

---

## 6. Contrast Pair 与 L1 Decision Concepts 的关系

Contrast pair **不是独立于 L1 的额外 concept**，而是在现有 decision concepts 中高密度采样 boundary 附近的样本：

```
BD-N1 (amount vs withdrawal_limit_rent)
  → 主要落在 DC-02（租房提取意图识别）+ DC-18（不可恢复 error 终局）
  → 这些 contrast pair 算在 DC-02 / DC-18 的 concept density 里

BD-C1 (contract filing_status)
  → 主要落在 DC-03（购房提取意图）+ DC-22（合同争议 → Escalate）
  → 算在 DC-03 / DC-22 的密度里

...
```

**因此 contrast pair 的 250 条不是 5K 之外的额外预算**，而是 4500 concept density 主体中的"边界精确采样部分"。文档 A §2.4 的预算表是概念层面的视角，文档 B 的 250 条是 boundary 层面的视角，两者视角不同但指向同一批数据。

---

## 7. 论文用途：数据到 Figure 的直接映射

### 7.1 Boundary Robustness Curve（数值型）

```
X 轴：offset ∈ {-0.20, -0.05, -0.01, 0.01, 0.05, 0.20}
Y 轴：Strict Success Rate
每个 X 点聚合 7 类数值 boundary × 2 对 = 14 个 pair 的 Strict Success 均值

预期形状：
  pre-RL:  曲线在 boundary 附近（X=±0.01）平缓，模型对边界不敏感
  post-RL: 曲线在 boundary 附近急剧分化，X<0 接近 1.0，X>0 接近 error-path 正确率
```

### 7.2 Flip Sensitivity Matrix（类别型）

```
行：A 状态（如 filing_status=filed）的 Agent 行为（走 happy / 走 error / escalate / refuse）
列：B 状态（filing_status=not_filed）的 Agent 行为

理想情况：对角线 100%（A 状态走 happy，B 状态走 error/escalate）
失败模式：off-diagonal（两个状态下 Agent 行为相同 = 未区分边界）
```

### 7.3 论文里的叙事片段参考

参考 `phase2-data-synthesis-framework.md` §4.4 的英文叙事片段（已冻结）。

---

## 8. 变更记录

- **2026-04-21 初版**：冻结 15 类 boundary、pair 生成算法、entity-preserving verifier 规格、预算分配。
