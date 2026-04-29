残留观察（非阻断，仅作记录给后续 U7）

BOUNDARY_FACTOR_BY_ID / BOUNDARY_ALLOWED_SIDES_BY_ID 是新引入的"事实权威表"——文档没有等价的 frozen 表，是从 §3.1 / §6.1 反推的。U7（15 类 boundary 专属字段）正式落地时需要回头核对这两张表与新 boundary spec 一致；目前作为 Step 1 的 transitional truth source 是合理的。
loan_repayment_query 强制要求 {min_prepayment_amount, prepayment_penalty_rate} 两个 policy_param（无论 flow_variant 是 query_only 还是 with_prepayment）。这比文档严——doc §3.2 只说 prepayment 分支必填——但所有 fixture（含 hf_loan_query_only）都按这个口径填了。runtime_policy 表统一加载是合理的工程选择，留作 U6 verifier 落地时再 review 一致性。
compare_spec 现在不再接受 legacy single-level form（pre-Phase 2 fixtures 直接 raise）。Phase 1 的旧 sample 如果还有未迁移的会爆——但 11 个仓内 fixture 已全部升级，这条不会立刻引发回归。