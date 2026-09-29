# Reviewer brief — P5-T4 E1 step-100 look CPU packet (read-only)

你是独立 reviewer。max effort。只读。不改代码、不 commit、不 push、不 SSH、不 GPU、不 provider。

把完整审查写到：`phase6/handoff/p5_t4_r1_look_cpu_review.md`

## 范围

审查刚合入主树的 step-100 look CPU 面，对照冻结合同与三份 worker brief：

- W1 freeze：`phase6/plan030_p5_t4_look_freeze.py` + `phase6/data/plan030_p5_t4_look_v1/` + tests
- W2 driver：`phase6/plan030_p5_t4_phase_look.py` + `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh` + tests
- W3 serve：`phase6/plan030_p5_t4_look_serve.py` + tests
- 上游：`phase6/plan030_p5_t4_contract.py`、`phase6/plan030_p5_t4_monitor.py`
- briefs：`phase6/handoff/p5_t4_brief_w{1,2,3}_*.md`
- 拓扑（owner 已拍）：GPU0 sim only util 0.50；GPU1 agent dense 0.70/conc 64；一次一臂；0100 merge-to-dense；无 trainer

## 你必须亲自跑

```
python -m phase6.plan030_p5_t4_look_freeze verify
pytest -q tests/unit/test_plan030_p5_t4_look_freeze.py \
         tests/unit/test_plan030_p5_t4_phase_look.py \
         tests/unit/test_plan030_p5_t4_look_serve.py
```

并抽查：seed 材料不含 look_step/ckpt；`bind_look_episode_seed` 进入 mock generate；
0100 path == ckpt720 被拒；launcher 无 env exit 2；monitor 吃 `synthetic_look100.jsonl`。

## 要判的问题

1. Spec：是否满足 W1/W2/W3 brief 与 contract（配对、K8、HV any-of-8、holdout/梯度隔离、atomic_hash_bound 默认 false）
2. 发射阻断：GPU 窗上会不会静默 fallback、拆 K8、不消费 seed、把 invalid 写成 0
3. 过度设计：标出可以不修的复杂度（NIT / 可推迟）
4. 不要发明新科学门

## 分级

- S：发射前必须修
- I：应修但不挡 CPU 收口
- NIT：可推迟

结论用 `REQUEST_CHANGES` 或 `APPROVE_WITH_NITS`。不要改文件。
