  ---
  3) 非阻塞但值得在小批合成期重点看的项

  这些不该阻塞开发，但属于"小批跑出来要重点看"的 watch list：

  1. NLI bootstrap 0.75 阈值在 vulnerable subgroup 上的 silent drop 倾斜——dropped_index + subgroup release gate 已兜底，但建议在 dry-run 100 条后立刻先看一眼 elderly_70+ /
  language_clarity ∈ {typo_heavy, mixed_codes} 的 drop 率，不要等 frozen 才发现。
  2. extract_amounts / normalize_amount 的中文金额边缘情况——unit fixtures 7 条在 verifier-pipeline §5.4 已写死，但"五万左右"/"两万出头"/"两万整"/"五千多块"等还需补。L_3
  entity_preserving 的 10% 人工抽样会兜底。
  3. reveal_triggers.yaml 同义词覆盖度——10 个 revealable 字段每个的 direct/context synonym 表是否覆盖真实用户表达，靠小批 trajectory 跑出来后看 RPCR 字段级 leak rate
  诊断。reveal_triggers_hash 绑定保证 verifier 与 Task Factory 同步。
  4. generate_opening_message 的 fallback 模板池多样性——开场白的 3-gram Self-BLEU 容易高，§8.6 已列 diversity 度量，但实际情况需小批跑出来调 LLM prompt + fallback。
  5. L_5 LLM-as-judge 评分稳定性——同模型对同 trajectory 多次评分的 variance；小批 50 条评两遍即可定。
  6. attach_task_type_metadata 必须 deepcopy mandatory_disclosures 三键 dict——文档已说明，实现期注意 deepcopy 即可（防止跨 task 引用污染）。
  7. field_exists_in_task_type / _revealable_paths_for_task_type 等 helper 在 data-streams §7.3 Stream ④ 代码中被调用但未定义——属于实现细节缺口，不是阻塞。

  ---