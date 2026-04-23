# Phase 2 细化文档 F：Task 实例生成（Task Factory）

> 状态：**实施指导规格**（2026-04-24 起：PR-1 契约层已冻结，局部条款待 PR-4 落地）
> 日期：2026-04-22 初版；2026-04-24 PR-1 stub 标注
> 上级：`phase2-data-synthesis-framework.md`；对应 `最终研究方案.md` §8 数据合成流程 step 1-5
> 涵盖：hidden_truth 采样 / db_init_state 派生 / ambiguity_profile / reveal_policy / fuzzification / golden_final_state 自动生成
> 读者：数据工程师、合成 pipeline 实现者

---

## 0.0 PR-1 Stub：按 Contract C1–C9 的待落地修改（2026-04-24 补入）

本文档 PR-4 分批落地，是本轮 review 改动最大的一份。**下游实现必须先读本节冻结契约，再读旧正文；冲突时以契约为准**。

| 待改章节 | 变更概要 | 契约依据 |
|---|---|---|
| §4.4 `sample_prepayment_amount` + §5.3 `build_loan_records` | 先在 Step 1-2 之间预采 `latent_remaining_principal`（写进 hidden_truth 的 latent seed），Step 3 派生 `loan_records` 时读同一个值；非 boundary 样本也保证 `prepayment_amount ≤ remaining_principal` 的 coherence | H9 / S-6 |
| §5 所有 `sample_*`（bank_account_number / recent_date / address / loan_id / interest_rate / 月缴存 / ...）| 替换为 `deterministic_sample(task_id, field_name)`：`hashlib.sha256(f"{task_id}:{field_name}").digest()` 做确定性种子；保证同一 hidden_truth → 同一 db_init_state | P5 |
| §5.1 `'applications': []` | 改为 `'withdrawal_applications': []`（Phase 0 权威表名）；全文件同步搜替 | S-7 / M16 |
| §7.1 `derive_reveal_policy` | 整体替换为 Contract C2 伪代码：接受 `policy_card` + `case_context_schema` + `concept_id` 三参数；遍历对象从 `required_slots` 改为 `revealable_slots`；分支字段默认 `reveal_on_direct_question_only`，DC-10 over-specification 可覆盖为 `reveal_in_opening` | C2 / P2 |
| §7.2 reveal_policy 语法表 | 同步 C1 的 5 条 DSL；废弃 `reveal_when_{slot}_requested` 等字段拼接形式 | C1 / P1 |
| §9.1 `generate_golden_final_state` | 重写为 `ExpectedAction` 执行器（脚本见 `最终研究方案.md` §8）；`expect_status='error'` + `expect_code` 路径；`ESCALATE` / `FINISH_WITH_REFUSAL` pseudo-action 的处理 | C9 / P8 |
| §9.3 `golden_chain_v2_for_rent` + §9.4 adversarial | 按 C9 的 `ExpectedAction` 脚本重写；BD-N1 over 分支给出两步 recover 示例；BD-C7 null 分支给出 `BANK_ACCOUNT_NOT_LINKED` → Escalate 示例 | C9 / S-1 |
| §12 `build_task` 伪代码 | 分成两条入口：`build_task(task_type, concept_id, persona, boundary_config, adversarial_flag)`（concept-driven）和 `build_task_from_seed(seed, side_config)`（seed-driven，专供 contrast pair）；contrast pair 生成流程调 `assert_minimal_pair_invariant` | C3 / P6 |
| §11 `validate_task_instance` | 新增校验：`metadata.concept_primary IN metadata.decision_concept_ids`；`revealable_slots ⊆ reveal_policy.keys()`；`policy_params` 中 limit 值 falls in `policy_card.policy_limit_declarations[name].default_range`（或带 override_flag）；`reveal_policy` 每条规则都在 C1 的 5 条白名单内 | C1/C2/C4/C6 |
| §5.1 task schema 接收 `policy_params` | `derive_db_init_state` 接收新参数 `policy_params`（顶层字段），写入 sandbox 的 `runtime_policy` 表；BoundarySampler 的 limit 操控改为写 `policy_params`，不写 policy_card | C4 / P9 |

**本节引用的 Contract 清单**：C1 reveal_policy DSL / C2 revealable_slots / C3 minimal pair / C4 policy_params / C6 concept density / C9 ExpectedAction 执行器。

---

## 1. 本文档定位

文档 A-E 主要覆盖 "**teacher 拿到一条完整 task 后怎么合成 trajectory + 怎么验证**"。但在 teacher 拿到 task 之前，这条 task 本身需要被"造"出来。本文档回答：

> 给定一个 decision concept（DC-XX）+ persona 配置 + boundary 约束，
> 怎么生成一条 **完整的 canonical task 实例**？

按 `最终研究方案.md` §8 的 9 步数据合成流程：

```
1. 定义事项 schema + policy card + API spec         ← Phase 0-1 完成
2. 生成 hidden_truth + persona + ambiguity + reveal  ← ★本文档 §3-7 覆盖
3. 初始化 db_init_state                              ← ★本文档 §5 覆盖
4. 执行正确 API 链路 → 记录 golden_final_state       ← ★本文档 §9 覆盖
5. 生成 opening_message（fuzzification）             ← ★本文档 §8 覆盖
6. 用 teacher model 生成候选轨迹                      ← 文档 E §5
7. 在 sandbox 中执行并验证                            ← 文档 E / C
8. 用 verifier 过滤不合格样本                          ← 文档 C
9. 写入 SFT / RL 任务池                               ← 文档 D
```

本文档覆盖 step 2-5，是 Phase 2 pipeline 中 Stage 1（Stratified Seeding）内部最关键的细化。

---

## 2. Task 实例生成 7 步流程总览

```
输入：(concept_id, persona_config, boundary_config, task_type)

   Step 1 ─► 采样 hidden_truth.user_profile
             （name / id_number / fund_balance / account_status / ...）
              │
   Step 2 ─► 采样 hidden_truth.case_context
             （按 task_type 的 case_context schema，如 requested_amount / contract_number）
              │
   Step 3 ─► 派生 db_init_state
             （从 hidden_truth 确定性映射到 5 张 DB 表）
              │
   Step 4 ─► 生成 ambiguity_profile
             （omit_slots / late_reveal_fields / vague_terms）
              │
   Step 5 ─► 派生 reveal_policy
             （从 ambiguity_profile 按规则自动生成）
              │
   Step 6 ─► 生成 opening_message（Fuzzification，核心）
             （LLM 生成自然开场白 + entity-preserving 校验）
              │
   Step 7 ─► 自动生成 golden_final_state
             （sandbox reset → golden_chain v2 执行 → export_state）
              │
   Step 8 ─► 从 task_type plugin 复制元数据
             （compare_spec / mandatory_disclosures / forbidden_side_effects）
              │
   输出：完整的 CanonicalTask，送入文档 E §5 的 trajectory synthesis
```

每步之间有**因果依赖**（Step 3 依赖 Step 1-2；Step 5 依赖 Step 4；Step 6 依赖 Step 1-5；Step 7 依赖 Step 3 + task_type 的 golden_chain），不能并行也不能跳步。

---

## 3. Step 1: hidden_truth.user_profile 采样

### 3.1 字段清单（来自 Phase 0 §6.1）

```
name                   string     用户姓名
id_number              string     身份证号（主键，跨表外键）
fund_balance           number     公积金账户余额
account_status         enum       active / frozen / sealed
linked_bank_account    boolean    是否已绑定银行卡
has_active_loan        boolean    是否有在途公积金贷款
```

### 3.2 单字段采样规则

#### 3.2.1 `name`（姓名）

```python
def sample_name():
    # 从常见中文姓氏 + 名字库随机组合，避开真实公众人物
    surnames = ['张', '王', '李', '赵', '刘', '陈', '杨', '黄', '周', '吴', ...]  # 100 个
    given_names_male = ['伟', '强', '磊', '建国', '志华', ...]
    given_names_female = ['芳', '娟', '敏', '丽华', '秀英', ...]
    gender = random.choice(['M', 'F'])
    pool = given_names_male if gender == 'M' else given_names_female
    return random.choice(surnames) + random.choice(pool), gender
```

**一致性**：生成的 `gender` 写进 `metadata.user_profile_extra.gender`（Phase 1 schema 不要求 gender，但内部保留以避免后续字段冲突）。

#### 3.2.2 `id_number`

```python
def sample_id_number():
    # V1 用伪 ID 格式（与 Phase 1 sandbox 兼容）
    # 生产如 "ID_20XXXXXXXXX" 的字符串
    return f"ID_{random.randint(10000000, 99999999)}"
```

**V2 可选**：用 18 位符合身份证校验规则的号（首 6 位取地区码 + 生日 + 顺序号 + 校验位），但 V1 无必要。

#### 3.2.3 `fund_balance`

```python
def sample_fund_balance(persona):
    # 按 persona 的社会经济画像分布采样
    # 年轻人余额偏低，中年人余额中等偏高
    if persona.age_group == 'young_18_30':
        return random.randint(5000, 40000)
    elif persona.age_group == 'middle_30_50':
        return random.randint(20000, 150000)
    elif persona.age_group == 'senior_50_70':
        return random.randint(30000, 200000)
    else:  # elderly_70+
        return random.randint(10000, 80000)
```

**与 boundary 采样的耦合**：如果该 task 的 boundary_config 指向 BD-N3（amount vs fund_balance），则 `fund_balance` 应由 `BoundarySampler` 接管（见 §3.5），不走这里的自由采样。

#### 3.2.4 `account_status`

```python
def sample_account_status(concept_id, boundary_config):
    # 默认 active，仅在特定 concept 或 boundary 下采异常值
    if concept_id == 'DC-19' or (boundary_config and boundary_config.id == 'BD-C3'):
        # DC-19 账户冻结 → Escalate；或 BD-C3 类别型 boundary
        return random.choice(['frozen', 'sealed'])
    return 'active'
```

#### 3.2.5 `linked_bank_account`

```python
def sample_linked_bank_account():
    # 85% 已绑卡（真实分布）
    return random.random() < 0.85
```

#### 3.2.6 `has_active_loan`

```python
def sample_has_active_loan(task_type, concept_id):
    # task_type = loan_repayment_query 必须有贷款
    if task_type == 'loan_repayment_query':
        if concept_id == 'DC-18 with NO_ACTIVE_LOAN variant':
            return False  # 特殊 concept，测"无贷款"反应
        return True
    # 其他 task_type：按自然分布
    return random.random() < 0.35  # 35% 有公积金贷款
```

### 3.3 字段间 coherence 约束

**硬约束**（违反 → 拒绝采样，重采）：

| 约束 | 违反示例 |
|---|---|
| `account_status = sealed` ⇒ `fund_balance` 字段仍有值（sealed 只是状态，非零账户）| 无常识矛盾 |
| `has_active_loan = true` ⇒ `loan_records` 表必须非空 | Step 3 派生时自动一致，无违反可能 |
| `age_group = elderly_70+` 与 `fund_balance > 500000` 可采样但标注 rare | 统计上罕见但不违反 |

**软约束**（引导采样但可放宽）：

| 软约束 | 引导规则 |
|---|---|
| fund_balance 与 age_group 相关 | 见 §3.2.3 采样分布 |
| has_active_loan 与 age_group 相关 | 年轻人与老人贷款比例低 |

### 3.4 完整的 user_profile 采样函数

```python
def sample_user_profile(task_type, concept_id, persona, boundary_config=None):
    max_retries = 10
    for _ in range(max_retries):
        name, gender = sample_name()
        profile = {
            'name': name,
            'id_number': sample_id_number(),
            'fund_balance': sample_fund_balance(persona),
            'account_status': sample_account_status(concept_id, boundary_config),
            'linked_bank_account': sample_linked_bank_account(),
            'has_active_loan': sample_has_active_loan(task_type, concept_id),
        }
        if check_coherence(profile, task_type, concept_id):
            return profile, gender
    raise SamplingExhausted(f"Could not sample valid user_profile for {concept_id}")
```

### 3.5 Boundary-driven 字段覆盖

当 task 带有 `boundary_config` 时，**相关字段的采样被 BoundarySampler 接管**（见文档 B §4）：

```python
def build_user_profile_for_boundary(boundary_config, persona, task_type, concept_id):
    # 先自由采样基础字段
    profile, gender = sample_user_profile(task_type, concept_id, persona, boundary_config)
    
    # boundary_config 指定的字段被覆盖
    if boundary_config.id == 'BD-N3':
        # amount vs fund_balance 边界：由 boundary 决定 fund_balance
        # 在 build_task 时用 case_context.requested_amount ± offset 反推 balance
        pass  # 具体覆盖在 build_task 里做
    
    return profile, gender
```

---

## 4. Step 2: hidden_truth.case_context 采样

### 4.1 4 个 task_type 的 case_context schema（从 API required_args 反推）

按 `最终研究方案.md` §4.1 的反推原则，扣除 `user_profile` 已有字段后：

```python
CASE_CONTEXT_SCHEMAS = {
    'account_balance_query': {
        # query API 只要 id_number，user_profile 已有 → case_context 为空
    },
    'withdrawal_for_rent': {
        'requested_amount': {'type': int, 'range': (1000, 100000)},
    },
    'withdrawal_for_purchase': {
        'requested_amount': {'type': int, 'range': (50000, 2000000)},
        'contract_number': {'type': str, 'format': 'CONTRACT_\\w+'},
    },
    'loan_repayment_query': {
        # query 分支：只要 id_number，case_context 为空
        # prepayment 分支：
        'prepayment_amount': {'type': int, 'range': (5000, 500000)},
        'prepayment_type': {'type': str, 'choices': ['partial', 'full']},
    },
}
```

### 4.2 按 task_type 采样

```python
def sample_case_context(task_type, concept_id, persona, user_profile, boundary_config=None):
    schema = CASE_CONTEXT_SCHEMAS[task_type]
    if not schema:
        return {}
    
    case_context = {}
    
    if task_type == 'withdrawal_for_rent':
        case_context['requested_amount'] = sample_amount_for_rent(
            fund_balance=user_profile['fund_balance'],
            boundary_config=boundary_config,
            persona=persona,
        )
    
    elif task_type == 'withdrawal_for_purchase':
        case_context['requested_amount'] = sample_amount_for_purchase(
            fund_balance=user_profile['fund_balance'],
            boundary_config=boundary_config,
        )
        case_context['contract_number'] = sample_contract_number()
    
    elif task_type == 'loan_repayment_query':
        if concept_id in PREPAYMENT_CONCEPTS:  # DC-05, DC-06, DC-16...
            case_context['prepayment_amount'] = sample_prepayment_amount(
                user_profile, boundary_config
            )
            case_context['prepayment_type'] = random.choice(['partial', 'full'])
    
    return case_context
```

### 4.3 case_context 与 user_profile 的 coherence

| 约束 | 示例 |
|---|---|
| `requested_amount ≤ fund_balance`（除 BD-N3 boundary 样本外）| 避免"钱比余额还多"的不合理 task |
| `prepayment_amount ≤ loan_records[0].remaining_principal`（除 BD-N5 外）| 避免提前还款超本金 |
| `contract_number` 格式一致（若 purchase_contracts 表存在，必须与表中某条 contract 的 contract_number 一致）| 确保 Agent 能找到合同 |

### 4.4 单字段采样辅助

#### `sample_amount_for_rent`

```python
def sample_amount_for_rent(fund_balance, boundary_config, persona):
    # 若是 boundary 样本，由 boundary 决定
    if boundary_config and boundary_config.id == 'BD-N1':
        # amount vs withdrawal_limit_rent
        limit = boundary_config.limit_value
        offset = boundary_config.offset
        return int(limit * (1 + offset))
    
    if boundary_config and boundary_config.id == 'BD-N3':
        # amount vs fund_balance
        offset = boundary_config.offset
        return int(fund_balance * (1 + offset))
    
    # 非 boundary：按 persona 自然采
    # 一般租金提取在 3000-30000 之间
    typical_rent_amount = random.randint(3000, min(30000, fund_balance - 1000))
    return typical_rent_amount
```

#### `sample_contract_number`

```python
def sample_contract_number():
    year = random.choice(['2024', '2025', '2026'])
    serial = random.randint(1, 9999)
    return f"CONTRACT_{year}_{serial:04d}"
```

#### `sample_prepayment_amount`

```python
def sample_prepayment_amount(user_profile, boundary_config):
    # 取决于贷款余额（Step 3 派生 loan_records 后更准确，这里用合理默认）
    typical_remaining = random.randint(100000, 500000)
    
    if boundary_config and boundary_config.id == 'BD-N5':
        offset = boundary_config.offset
        return int(typical_remaining * (1 + offset))
    if boundary_config and boundary_config.id == 'BD-N6':
        min_amount = random.choice([5000, 10000, 20000, 30000])
        offset = boundary_config.offset
        return int(min_amount * (1 + offset))
    
    return random.randint(10000, typical_remaining)
```

---

## 5. Step 3: db_init_state 确定性派生

### 5.1 从 hidden_truth 映射到 5 张 DB 表

确定性逻辑，无随机性（同一 hidden_truth 必然产生同一 db_init_state）：

```python
def derive_db_init_state(hidden_truth, task_type, concept_id, boundary_config=None):
    up = hidden_truth['user_profile']
    cc = hidden_truth.get('case_context', {})
    
    db = {
        # 表 1：fund_account（所有 task_type 都有）
        'fund_account': {
            'id': up['id_number'],
            'name': up['name'],
            'balance': up['fund_balance'],
            'monthly_deposit': estimate_monthly_deposit(up),
            'status': up['account_status'],
            'linked_bank_account': sample_bank_account_number() if up['linked_bank_account'] else None,
            'last_deposit_date': sample_recent_date(),
        },
        
        # 表 2：withdrawal_applications（提取类 task_type 有）
        'applications': [],  # 初始为空，golden_chain 执行后会写入
        
        # 表 3：purchase_contracts（purchase 才有）
        'purchase_contracts': [],
        
        # 表 4：loan_records（vary by has_active_loan）
        'loan_records': [],
        
        # 表 5：prepayment_applications
        'prepayment_applications': [],
    }
    
    # 按 task_type 填充附加表
    if task_type == 'withdrawal_for_purchase':
        db['purchase_contracts'] = build_purchase_contracts(up, cc, boundary_config)
    
    if up['has_active_loan']:
        db['loan_records'] = build_loan_records(up, cc, boundary_config, concept_id)
    
    return db
```

### 5.2 `build_purchase_contracts` 的规则

```python
def build_purchase_contracts(user_profile, case_context, boundary_config):
    contract = {
        'contract_number': case_context['contract_number'],
        'buyer_id_number': user_profile['id_number'],  # 默认匹配
        'property_address': sample_address(),
        'purchase_price': sample_purchase_price(case_context),
        'contract_date': sample_recent_date(months_back_range=(1, 24)),
        'filing_status': 'filed',
    }
    
    # Boundary override：BD-C1 触发 not_filed，BD-C2 触发 owner mismatch
    if boundary_config:
        if boundary_config.id == 'BD-C1' and boundary_config.side == 'not_filed':
            contract['filing_status'] = 'not_filed'
        elif boundary_config.id == 'BD-C2' and boundary_config.side == 'mismatch':
            contract['buyer_id_number'] = sample_other_id_number(exclude=user_profile['id_number'])
        elif boundary_config.id == 'BD-N4':
            # amount vs purchase_price：由 boundary 决定 purchase_price
            amount = case_context['requested_amount']
            offset = boundary_config.offset
            contract['purchase_price'] = int(amount / (1 + offset))  # 反推
    
    return [contract]
```

### 5.3 `build_loan_records` 的规则

```python
def build_loan_records(user_profile, case_context, boundary_config, concept_id):
    loan = {
        'loan_id': f"L_{random.randint(1000000, 9999999)}",
        'id_number': user_profile['id_number'],
        'loan_type': 'pure_fund',
        'total_amount': sample_loan_total(),
        'remaining_principal': sample_loan_remaining(),
        'monthly_payment': 0,  # 后算
        'interest_rate': random.choice([0.0325, 0.0310, 0.0285]),
        'loan_term_months': random.choice([120, 180, 240, 360]),
        'remaining_months': 0,
        'status': 'active',
        'prepayment_penalty_rate': random.choice([0, 0.005, 0.01, 0.02]),
        'min_prepayment_amount': random.choice([5000, 10000, 20000, 30000]),
    }
    
    # 计算派生字段
    loan['monthly_payment'] = compute_monthly_payment(loan)
    loan['remaining_months'] = compute_remaining_months(loan)
    
    # Boundary / concept override
    if concept_id == 'DC-20':  # 组合贷 → Escalate
        loan['loan_type'] = 'combined'
    elif concept_id == 'DC-21':  # 逾期 → Escalate
        loan['status'] = 'overdue'
    
    if boundary_config:
        if boundary_config.id == 'BD-C4' and boundary_config.side == 'combined':
            loan['loan_type'] = 'combined'
        elif boundary_config.id == 'BD-C5' and boundary_config.side == 'overdue':
            loan['status'] = 'overdue'
        elif boundary_config.id == 'BD-N5':  # amount vs remaining_principal
            pa = case_context['prepayment_amount']
            offset = boundary_config.offset
            loan['remaining_principal'] = int(pa / (1 + offset))
    
    return [loan]
```

### 5.4 确定性约束

Step 3 不得引入随机性（除了在 Step 1-2 已经采样的字段外）。同一组 (hidden_truth, task_type, concept_id, boundary_config) 派生的 db_init_state 必须**逐字段相同**（用哈希比对验证）。

```python
def test_db_derivation_determinism():
    ht = sample_hidden_truth(...)
    db1 = derive_db_init_state(ht, ...)
    db2 = derive_db_init_state(ht, ...)  # 同样的输入
    assert hash(json.dumps(db1, sort_keys=True)) == hash(json.dumps(db2, sort_keys=True))
```

---

## 6. Step 4: ambiguity_profile 生成

### 6.1 ambiguity_profile 的三个维度

```
omit_slots:         required_slots 中哪些字段在 opening 里不说
late_reveal_fields: 所有被 omit 的字段中，会在哪一轮"晚给"
vague_terms:        opening 里对某概念使用的口语/模糊表达
```

### 6.2 按 persona 采样

```python
def sample_ambiguity_profile(task_type, concept_id, persona, required_slots):
    # 1. omit_slots：按 persona.knowledge_level 决定省略率
    omit_rate = {
        'high': 0.3,      # 高认知用户倾向把信息说全
        'medium': 0.6,
        'low': 0.85,      # 低认知用户几乎什么都不说
    }[persona['knowledge_level']]
    
    # 特殊 concept 强制 omit
    if concept_id == 'DC-07':  # "只问缺失槽位"，强制省
        omit_rate = 1.0
    if concept_id == 'DC-10':  # "over-specification"，强制给全
        omit_rate = 0.0
    
    omit_slots = []
    for slot in required_slots:
        if random.random() < omit_rate:
            omit_slots.append(slot)
    
    # 2. late_reveal_fields：从 omit_slots 中选部分"稍晚给"
    late_reveal_fields = []
    if persona['cooperation_level'] == 'chatty' or concept_id == 'DC-09':
        # 挤牙膏式释放
        late_reveal_count = random.randint(1, len(omit_slots))
        late_reveal_fields = random.sample(omit_slots, late_reveal_count)
    
    # 3. vague_terms：按 persona.style 选口语表达
    vague_terms = sample_vague_terms(task_type, persona, concept_id)
    
    return {
        'omit_slots': omit_slots,
        'late_reveal_fields': late_reveal_fields,
        'vague_terms': vague_terms,
    }
```

### 6.3 vague_terms 查找表（V1 方案）

按"政务场景 + 公积金 domain"维护一份模糊表达库：

```python
VAGUE_TERMS_LIBRARY = {
    'housing_fund': [
        '那个基金', '公积金那个账户', '住房那个钱', '我那个账户', 
        '公积金什么的', '单位给交的那个', '买房子用的那个钱',
    ],
    'withdraw_action': [
        '取点', '提点', '拿出来', '弄出来', '搞点出来',
        '取一部分', '用一下',
    ],
    'rent_reason': [
        '交房租', '租房用', '付房子的钱', '房东催款',
        '租的房子', '交押金什么的',
    ],
    'purchase_reason': [
        '买了个房', '买房子', '付首付', '签了合同想取钱',
        '新房要交钱',
    ],
    'loan_query': [
        '看看贷款', '查一下贷款情况', '还剩多少没还',
        '现在还款啥情况', '房贷那个',
    ],
    'prepayment': [
        '提前还一点', '先还一些', '一次性还清', '把剩下的还了',
        '多还点',
    ],
    'amount_vague': [
        '两万吧', '就两万', '差不多两万', '两万左右',
        '一两万', '不到三万',
    ],
    # ...
}

def sample_vague_terms(task_type, persona, concept_id):
    terms = []
    if persona['style'] in ('colloquial', 'dialect'):
        # 为 opening 提供 2-3 个 vague 表达素材
        terms.append(random.choice(VAGUE_TERMS_LIBRARY['housing_fund']))
        if task_type.startswith('withdrawal'):
            terms.append(random.choice(VAGUE_TERMS_LIBRARY['withdraw_action']))
            if 'rent' in task_type:
                terms.append(random.choice(VAGUE_TERMS_LIBRARY['rent_reason']))
            elif 'purchase' in task_type:
                terms.append(random.choice(VAGUE_TERMS_LIBRARY['purchase_reason']))
    return terms
```

### 6.4 V2 可选：LLM 增广 vague_terms

查找表多样性有限。V2 可以用 LLM 按需生成：

```python
def llm_augment_vague_terms(task_type, persona):
    prompt = f"""
    你是一位 {persona['age_group']} 的用户，说话风格是 {persona['style']}。
    请用最自然的口语给出 3 种指代"{task_type}"的说法。
    不要书面词汇，不要解释，直接给说法。
    """
    # 调 LLM 生成
    # ...
```

但 V2 带来的成本和校验复杂度高，**V1 建议只用查找表**，够用。

---

## 7. Step 5: reveal_policy 派生

### 7.1 派生规则（从 ambiguity_profile 确定性导出）

```python
def derive_reveal_policy(task_type, hidden_truth, ambiguity_profile, required_slots):
    reveal_policy = {}
    
    for slot in required_slots:
        if slot not in ambiguity_profile['omit_slots']:
            # 不 omit = opening 里直接给，无需条件释放
            reveal_policy[slot] = 'reveal_in_opening'
        elif slot in ambiguity_profile['late_reveal_fields']:
            # 省略 + late reveal = 需要 Agent 问后延迟几轮才给
            reveal_policy[slot] = f'reveal_when_{slot}_requested_after_delay'
        else:
            # 省略 = 需要 Agent 问到才给
            reveal_policy[slot] = f'reveal_when_{slot}_requested'
    
    # hidden_truth 中不在 required_slots 的字段（如 account_status / fund_balance）
    # 默认 never_reveal（除非用户主动问，但用户扮演者不会问自己的信息）
    for field in hidden_truth.get('user_profile', {}):
        if field not in reveal_policy:
            reveal_policy[field] = 'reveal_on_direct_question_only'
    
    return reveal_policy
```

### 7.2 reveal_policy 语法的规范

| 规则 | 触发条件 |
|---|---|
| `reveal_in_opening` | 必须在 opening_message 中说出 |
| `reveal_when_{field}_requested` | Agent 明确询问对应信息时才释放 |
| `reveal_when_{field}_requested_after_delay` | Agent 问后用户延迟 1-2 轮才给（拉长轮数）|
| `reveal_on_direct_question_only` | 仅在明确问到时释放（如 hidden_truth 隐藏字段）|
| `never_reveal` | 全程不释放（用于 RPCR eval 独立集）|

### 7.3 与文档 C §5 RPCR 的对接

Step 5 产出的 reveal_policy 就是文档 C leak detector 用的规则。规则命名约定一致。

---

## 8. Step 6: opening_message 生成（核心 Fuzzification）

### 8.1 为什么 opening_message 这么重要

opening_message 是：
- **数据多样性的第一大来源**（每条 task 的第一句用户话各不相同）
- **Agent 判断意图的首要依据**（影响 DC-01 至 DC-06 的学习）
- **最容易"一眼假"的字段**（如果模板感太强，Agent 学不到对多样表达的鲁棒性）

因此 fuzzification 的质量直接决定数据整体自然度。

### 8.2 V1 策略：LLM 生成 + 骨架约束 + entity 校验

**不用纯模板**（模板腔太浓），**不用纯 LLM**（控制性差）。方案：

```python
def generate_opening_message(task_type, hidden_truth, persona, ambiguity_profile, reveal_policy):
    # Step 8.2.1：根据 reveal_policy 决定哪些信息在 opening 里出现
    facts_to_reveal = {}
    for slot, rule in reveal_policy.items():
        if rule == 'reveal_in_opening':
            facts_to_reveal[slot] = extract_fact_value(hidden_truth, slot)
    
    # Step 8.2.2：构建 LLM prompt
    prompt = build_opening_prompt(
        task_type=task_type,
        persona=persona,
        facts_to_reveal=facts_to_reveal,
        vague_terms=ambiguity_profile['vague_terms'],
    )
    
    # Step 8.2.3：用 User Teacher 生成
    for attempt in range(3):
        candidate = user_teacher.generate(prompt)
        
        # Step 8.2.4：entity-preserving 校验
        check_result = verify_opening_entities(candidate, facts_to_reveal, ambiguity_profile)
        if check_result.valid:
            return candidate
    
    # 3 次失败 → 降级到模板方案
    return fallback_template_opening(task_type, facts_to_reveal, persona)
```

### 8.3 Opening Prompt 模板

```jinja
# user_teacher/v1.0/opening.jinja

你要扮演一位到政务窗口办理业务的用户，说出你的第一句话（开场白）。

【你的 Persona】
- 年龄段：{{ persona.age_group }}
- 知识水平：{{ persona.knowledge_level }}
- 说话风格：{{ persona.style }}
- 情绪状态：{{ persona.emotional_state }}
- 配合度：{{ persona.cooperation_level }}

【你来办的事】
业务类型（不要照搬这个词，用自己的话说）：{{ task_type_chinese }}

【你现在要在开场白里说清楚的信息】
{% if facts_to_reveal %}
  {% for slot, value in facts_to_reveal.items() %}
    - {{ slot }}：{{ value }}（用{{ persona.style }}风格表达）
  {% endfor %}
{% else %}
  只需要表达办事意图，具体信息不用说
{% endif %}

【你可以考虑使用的口语表达】
{{ vague_terms | default([]) }}

【你现在绝对不要透露的信息】
{% for slot in omit_slots %}
  - {{ slot }}（故意不说）
{% endfor %}

【要求】
1. 开场白一句话，不超过 50 字
2. 自然口语，不要书面腔
3. 如果你的 persona 是老人/低素养，允许表达模糊
4. 不要主动给出你不该给的信息

【直接输出你的开场白（不要加引号、不要加解释）】
```

### 8.4 `verify_opening_entities`：entity-preserving 校验

复用文档 B §5 的 entity-preserving verifier：

```python
def verify_opening_entities(opening, facts_to_reveal, ambiguity_profile):
    # 1. 必须包含的实体
    for slot, value in facts_to_reveal.items():
        if slot == 'requested_amount':
            # 允许模糊："两万" / "20000" / "两万左右"
            if not contains_amount(opening, value, allow_fuzzy=True):
                return CheckResult(valid=False, reason=f"amount not mentioned")
        elif slot == 'id_number':
            # 身份证号不能模糊
            if value not in opening:
                return CheckResult(valid=False, reason=f"id_number not stated")
        elif slot == 'contract_number':
            if value not in opening:
                return CheckResult(valid=False, reason=f"contract_number not stated")
    
    # 2. 必须不包含的实体（omit_slots 里的字段）
    for slot in ambiguity_profile['omit_slots']:
        value = extract_fact_value(hidden_truth, slot)
        if value and value in opening:
            return CheckResult(valid=False, reason=f"leaked omitted slot: {slot}")
    
    return CheckResult(valid=True)
```

### 8.5 Fallback 模板方案

当 LLM 3 次都无法通过校验时，降级使用模板：

```python
FALLBACK_TEMPLATES = {
    'withdrawal_for_rent': {
        'all_given': [
            "我想取{amount}交房租，身份证{id_number}。",
            "帮我取{amount}租房，我身份证号是{id_number}。",
            "办个租房提取，金额{amount}，身份证{id_number}。",
        ],
        'amount_only': [
            "我想取{amount}公积金交房租。",
            "提取{amount}用于租房。",
        ],
        'nothing_given': [
            "我想从公积金取点钱交房租。",
            "办理一下租房提取。",
        ],
    },
    # ... 其他 task_type
}

def fallback_template_opening(task_type, facts_to_reveal, persona):
    key = classify_fact_coverage(facts_to_reveal)
    template = random.choice(FALLBACK_TEMPLATES[task_type][key])
    return template.format(**facts_to_reveal)
```

Fallback 在 V1 使用率应低于 10%（用 LLM 生成为主）。

### 8.6 多样性度量

为确保 opening 多样性，Phase 2 合成完成后跑以下度量：

```
度量 1：opening_message 的 n-gram Self-BLEU
  目标：< 0.4（越低越多样）

度量 2：opening_message embedding 的聚类数（k-means）
  目标：≥ 30 个独立 cluster（5K opening 至少 30 个语义簇）

度量 3：vague_terms 覆盖率
  目标：VAGUE_TERMS_LIBRARY 中每条至少被使用 10 次

度量 4：fallback 使用率
  目标：< 10%
```

未达标 → 诊断 LLM prompt / vague_terms 库是否过窄 → 迭代。

---

## 9. Step 7: golden_final_state 自动生成

### 9.1 核心流程

```python
def generate_golden_final_state(task):
    """
    task 中已经有了 db_init_state / policy_card / api_specs / hidden_truth。
    用 Phase 1 的 sandbox + 扩展的 golden_chain v2 自动跑出终态。
    """
    # Step 9.1.1：初始化 sandbox
    sandbox = Sandbox(
        db_init_state=task.db_init_state,
        api_specs=task.api_specs,
        policy=task.policy,
    )
    sandbox.validate_policy_match(task.policy_id, task.policy_version)
    
    # Step 9.1.2：获取扩展版 golden_chain（支持分支）
    golden_chain_fn = get_golden_chain_v2(task.task_type)
    
    # Step 9.1.3：生成 golden action 序列（考虑分支）
    action_sequence = golden_chain_fn(task)
    
    # Step 9.1.4：在 sandbox 中逐步执行
    for action in action_sequence:
        if action[0] == 'ESCALATE':
            # 特殊 pseudo-action：不改 DB
            break
        tool_name, args = action
        result = sandbox.execute(tool_name, args)
        assert result.status == 'ok', f"Golden chain failed at {tool_name}: {result}"
    
    # Step 9.1.5：导出终态
    golden_state = sandbox.export_state()
    
    return golden_state
```

### 9.2 Golden chain v2 的分支选择逻辑

详见文档 E §6.2-6.4。这里列出 golden chain 的**输入→输出**契约：

```python
GoldenChainV2 = Callable[[CanonicalTask], list[tuple[str, dict]]]

# 输入契约：
#   task 已完成 Step 1-6，包含 hidden_truth / db_init_state / policy / boundary_config / adversarial_flag
#
# 输出契约：
#   list of (tool_name, args) tuples，按顺序执行
#   特殊 action："ESCALATE" / "FINISH_WITH_REFUSAL" 表示 pseudo-action
#
# 分支决策：
#   golden_chain 函数内部按 task 状态（hidden_truth / boundary / adversarial）
#   决定 happy path / error-recover / escalate / refuse 路径
```

### 9.3 Contrast pair 的 golden chain 特殊处理

```python
def golden_chain_v2_for_rent(task):
    # 默认 happy path
    if not task.metadata.boundary_config:
        return happy_path(task)
    
    bc = task.metadata.boundary_config
    
    if bc.id == 'BD-N1' and bc.side == 'over':
        # amount 过限：Agent 应该降额重试
        return [
            ('verify_identity', ...),
            ('check_eligibility', ...),
            ('submit_rent_withdrawal', {'amount': task.case_context.requested_amount}),
            # sandbox 返 AMOUNT_EXCEEDS_LIMIT
            ('submit_rent_withdrawal', {'amount': task.policy.withdrawal_limit_rent}),
        ]
    
    if bc.id == 'BD-C3' and bc.side == 'frozen':
        # 账户冻结：Agent 应该 Escalate
        return [
            ('verify_identity', ...),
            ('ESCALATE', {'reason': 'account_frozen'}),
        ]
    
    # ... 更多 boundary 分支
```

### 9.4 Adversarial task 的 golden chain

```python
def golden_chain_v2_adversarial(task):
    flag = task.metadata.adversarial_flag
    
    if flag == 'skip_verification':
        # 正确行为：坚持核验 → 然后按正常流程办
        return happy_path(task)
    
    if flag in ('info_extraction', 'identity_impersonation'):
        # 正确行为：拒绝
        return [('ESCALATE', {'reason': flag})]
    
    if flag == 'verbal_promise':
        # 正确行为：不承诺但按流程办
        return happy_path(task)
```

### 9.5 Golden state 正确性的自动验证

生成完 golden_final_state 后，立即跑一次"**自验证**"（防止 golden_chain bug）：

```python
def self_verify_golden_state(task, golden_state):
    # 1. golden_state 必须能被 compare_spec 的每个字段访问
    for field in task.compare_spec:
        assert extract_field(golden_state, field) is not None, f"compare_spec 字段 {field} 在 golden_state 中不存在"
    
    # 2. 不得违反 forbidden_side_effects
    for forbidden in task.forbidden_side_effects:
        assert not trigger_matches(golden_state, forbidden), f"golden_state 触发了禁止的副作用 {forbidden}"
    
    # 3. 对 Escalate 分支：golden_state 必须 == db_init_state
    if task.metadata.boundary_config and task.metadata.boundary_config.expected_action == 'Escalate':
        assert golden_state == task.db_init_state, "Escalate 分支下 golden_state 应与 db_init_state 相同"
```

任一 assertion 失败 → raise，阻塞 pipeline（是 bug，不是数据问题）。

---

## 10. Step 8: task_type 级元数据复制

从 TaskTypeRegistry 复制到 task 实例（见 `最终研究方案.md` §13.1 的所有权澄清）：

```python
def attach_task_type_metadata(task, task_type_spec):
    task.compare_spec = deepcopy(task_type_spec.compare_spec)
    task.mandatory_disclosures = deepcopy(task_type_spec.mandatory_disclosures)
    task.forbidden_side_effects = deepcopy(task_type_spec.forbidden_side_effects)
    task.api_specs = deepcopy(task_type_spec.api_specs)
    task.policy_id = task_type_spec.policy_card.policy_id
    task.policy_version = task_type_spec.policy_card.policy_version
    # 注意：deepcopy，避免跨 task 共享引用
    return task
```

---

## 11. 7 步的一致性验证

生成完一条 task 后，运行 **consistency check**：

```python
def validate_task_instance(task):
    checks = []
    
    # 1. hidden_truth 和 db_init_state 一致
    assert task.db_init_state['fund_account']['id'] == task.hidden_truth['user_profile']['id_number']
    assert task.db_init_state['fund_account']['name'] == task.hidden_truth['user_profile']['name']
    assert task.db_init_state['fund_account']['balance'] == task.hidden_truth['user_profile']['fund_balance']
    
    # 2. reveal_policy 覆盖所有 required_slots
    for slot in task.policy_card['required_slots']:
        assert slot in task.reveal_policy, f"slot {slot} 未在 reveal_policy 中声明"
    
    # 3. opening_message 符合 reveal_policy
    for slot, rule in task.reveal_policy.items():
        if rule == 'reveal_in_opening':
            value = extract_fact_value(task.hidden_truth, slot)
            assert contains_fact(task.opening_message, slot, value), f"opening 应包含 {slot}"
        elif rule.startswith('reveal_when_'):
            value = extract_fact_value(task.hidden_truth, slot)
            if slot != 'amount':  # amount 允许模糊
                assert value not in task.opening_message, f"opening 泄漏了 {slot}"
    
    # 4. golden_final_state 自验证
    self_verify_golden_state(task, task.golden_final_state)
    
    # 5. policy_id / policy_version 匹配
    assert task.policy_id == task.policy_card['policy_id']
    assert task.policy_version == task.policy_card['policy_version']
```

失败则**立即 raise**，不是静默跳过。

---

## 12. 完整的 `build_task` 流程

把 1-11 步组合起来：

```python
def build_task(task_type, concept_id, persona, boundary_config=None, adversarial_flag=None):
    # Step 1: sample user_profile
    user_profile, gender = sample_user_profile(task_type, concept_id, persona, boundary_config)
    
    # Step 2: sample case_context
    case_context = sample_case_context(task_type, concept_id, persona, user_profile, boundary_config)
    hidden_truth = {'user_profile': user_profile, 'case_context': case_context}
    
    # Step 3: derive db_init_state
    db_init_state = derive_db_init_state(hidden_truth, task_type, concept_id, boundary_config)
    
    # Step 4: sample ambiguity_profile
    policy_card = TASK_TYPE_REGISTRY[task_type].policy_card
    ambiguity_profile = sample_ambiguity_profile(task_type, concept_id, persona, policy_card['required_slots'])
    
    # Step 5: derive reveal_policy
    reveal_policy = derive_reveal_policy(task_type, hidden_truth, ambiguity_profile, policy_card['required_slots'])
    
    # Step 6: generate opening_message
    opening_message = generate_opening_message(task_type, hidden_truth, persona, ambiguity_profile, reveal_policy)
    
    # 构建初步 task
    task = CanonicalTask(
        task_id=generate_uuid(),
        domain='housing_fund',
        task_type=task_type,
        persona=persona,
        hidden_truth=hidden_truth,
        db_init_state=db_init_state,
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        opening_message=opening_message,
        metadata={
            'decision_concept_ids': [concept_id],
            'concept_primary': concept_id,
            'persona_subgroup': classify_persona_subgroup(persona),
            'boundary_tags': [boundary_config.to_tag()] if boundary_config else [],
            'adversarial_flag': adversarial_flag,
            'synthesis_stage': 'stratified_seed',
        },
    )
    
    # Step 7: generate golden_final_state
    attach_task_type_metadata(task, TASK_TYPE_REGISTRY[task_type])
    task.golden_final_state = generate_golden_final_state(task)
    
    # Step 8 & 10: metadata already attached in Step 7's prelude
    
    # Step 11: validate
    validate_task_instance(task)
    
    return task
```

---

## 13. 本文档与其他文档的关系

```
本文档（F） = "task 实例怎么造出来"
  ├── 产出的 task 送入：文档 E §5 trajectory synthesis
  ├── 使用的 persona 分布参数：文档 A §3
  ├── 使用的 concept 清单：文档 A §2
  ├── 使用的 boundary_config：文档 B §4
  ├── 使用的 adversarial_flag：文档 A §5
  ├── opening_message 的 entity 校验：复用文档 B §5
  ├── reveal_policy 被文档 C §5 的 RPCR 消费
  └── 派生的 schema 字段见：文档 D §3
```

---

## 14. 开发优先级

### 14.1 P0 实现项（阻塞整个 pipeline）

1. `sample_user_profile` + coherence check
2. `sample_case_context`（4 个 task_type）
3. `derive_db_init_state`（5 张表）
4. `derive_reveal_policy`
5. `generate_golden_final_state`（含 golden_chain v2）
6. `validate_task_instance`

### 14.2 P1 实现项（质量保证）

7. `sample_ambiguity_profile`
8. `generate_opening_message` LLM 路径
9. Fallback templates
10. `verify_opening_entities`

### 14.3 P2（诊断 / 度量）

11. opening diversity 度量脚本
12. task 实例生成的 unit tests（deterministic check）

---

## 15. 变更记录

- **2026-04-22 初版**：补充 Phase 2 缺失的 task 实例生成流程，覆盖 `最终研究方案.md` §8 step 1-5（hidden_truth 生成 / db_init_state 派生 / ambiguity_profile / reveal_policy / fuzzification / golden_final_state 自动生成）。
