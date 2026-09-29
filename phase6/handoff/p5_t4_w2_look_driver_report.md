# P5-T4 W2 — step-100 look driver + launcher (CPU-testable) — report

```
STATUS: DONE
PYTEST: 27 passed
LAUNCHER_NO_ENV: exit 2
SEED_CONSUMED_IN_TEST: yes
```

The W2 look driver + launcher seam is implemented and green on CPU: one-arm-at-a-time
driver over the W1 frozen episode schedule with per-request seed consumption, W1
aggregation/pairing (never re-implemented), a monitor-consumable
`looks/look_step100.jsonl`, the owner-gated launcher, and a full CPU test chain
(synthetic episodes + mock backend). No GPU, SSH, provider, commit or push was
touched. W1 freeze files were not modified.

## 1. Commands run (worktree root)

```
pytest -q tests/unit/test_plan030_p5_t4_phase_look.py          # 27 passed
ruff check phase6/plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_t4_phase_look.py
bash -n phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh
bash phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh --i-have-owner-approval --dry-run   # (no env) exit 2, NOT_AUTHORIZED
mypy --strict phase6/plan030_p5_t4_phase_look.py tests/unit/test_plan030_p5_t4_phase_look.py
# end-to-end CPU proof (driver CLI -> frozen monitor):
python -m phase6.plan030_p5_t4_phase_look run-arm --arm ckpt720 --out-dir <tmp> --backend synthetic   # 2400 valid, seed consumed
python -m phase6.plan030_p5_t4_phase_look run-arm --arm 0100    --out-dir <tmp> --backend synthetic   # 2400 valid, seed consumed
python -m phase6.plan030_p5_t4_phase_look pair --out-dir <tmp>                                       # 300 rows -> looks/look_step100.jsonl
python -m phase6.plan030_p5_t4_monitor analyze-looks --looks-dir <tmp>/looks --no-write              # ANALYZED, looks: 1 (full step-100 panel)
python -m phase6.plan030_p5_t4_phase_look preflight                                                  # PASS, all W1 pins verified
python -m phase6.plan030_p5_t4_phase_look smoke-plan --n-tasks 2                                     # SMOKE_PASS (16-ep/arm), evidence written
```

## 2. Files written (all new paths; W1 freeze products untouched)

- `phase6/plan030_p5_t4_phase_look.py` — the look driver module (CLI: `preflight | run-arm | pair | smoke-plan | analyze-ready`)
- `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh` — owner-gated launcher
- `tests/unit/test_plan030_p5_t4_phase_look.py` — 27 CPU unit tests
- `phase6/artifacts/plan030_p5_t4_look_evidence/driver_cpu_smoke.json` — 16-ep/arm smoke evidence (sha256 `10c05d59cc296e6a136876e244a8ef5c9f0bc4493d73b1010db2ab0d90aa14f3`)
- `phase6/artifacts/plan030_p5_t4_look_driver_v1/smoke/…` — smoke raw episodes (`arm_<arm>_episodes.jsonl`), `looks/look_step100.jsonl`, empty invalid ledgers
- this report

## 3. What the driver does (seams per brief §3.1)

| seam | behaviour |
|---|---|
| `verify_look_freeze_pins()` | fail-closed recompute of freeze `self_sha256` (= FREEZE_SHA `59c08f96…`), schedule file sha (= `45831078…`), packet file sha (= `f6122fde…`), membership tasks sha (`8fbc21c1…`), manifest `self_sha256` (`576ed447…`), reward-v3 binding `sr5-final-prepared-pool-k8-v3-r1` / config `5482babb…` |
| `verify_look_receipt(receipt)` | L2 boundary: `phase_E1_look_step100=true` AND `t5_holdout=false` / `E2=false` / `training=false`, else raise |
| `verify_look_env_gates(env, execute=)` | L1 (`PLAN030_P5_T4_OWNER_APPROVAL=1` + `PLAN030_P5_T4_LAUNCH_APPROVAL=1`) + L3 (`PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`) |
| `load_arm_schedule(arm, smoke_n=)` | reads the shared 2,400-row schedule; smoke subsets take whole K8 groups only (`smoke_n` must be a multiple of 8; a group is never split) |
| `run_arm(arm, out_dir, backend, …)` | per row: `seed = bind_look_episode_seed(row)` **passed into** `backend.run_episode(row, seed=…)` (seed consumed, not recorded); each episode persisted immediately (Rule 8); invalid episodes → `invalid/` bucket, never scored 0 |
| merge → aggregate → pair | `merge_arm_episodes` → W1 `aggregate_arm_k8` → `pair_arms_to_look_delta` (no re-implementation) → `looks/look_step100.jsonl` |
| `analyze_ready(looks_dir)` | calls monitor `load_looks_from_dir` (300-row full panel by default; partial readable via `require_full_panel=False`) |
| backend protocol/factory | `LookEpisodeBackend` Protocol + `SyntheticLookBackend` (CPU evidence) + `build_live_backend` → `TwoProcessLookBackend` (design only this round, see §5) |
| judge chain | `build_judge_chain` / `verify_judge_chain_ready` mirror T3b `_judge_chain` (JRA hybrid, reward-v3 binding, assert_runtime + assert_canary before scoring); lazy import via `importlib` so the CPU round stays dependency-free; `free_rollout_eval._strict_success` is never used |

## 4. Launcher gates (brief §2.7)

- L1: `PLAN030_P5_T4_OWNER_APPROVAL=1` + `PLAN030_P5_T4_LAUNCH_APPROVAL=1` + `OWNER_RECEIPT` path + `OWNER_RECEIPT_SHA256` (file sha must match)
- L2: receipt content must authorize `phase_E1_look_step100=true` and keep `t5_holdout=false` / `E2=false` / `training=false` (python heredoc, fail-closed)
- L3: `--execute-look` additionally requires `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1` and `--arm ckpt720|0100` + `--agent-path`
- Without `--execute-look`: full CPU dry preflight, prints `PHASE_LOOK_READY`, never touches CUDA
- Default missing gate: `NOT_AUTHORIZED`, exit 2
- Env pins: `SIM_GPU_ID=0 SIM_GPU_UTIL=0.50 NLI_DEVICE=cpu AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON={"gpu_memory_utilization":0.70} AGENT_MAX_CONCURRENT_REQUESTS=64 VLLM_WORKER_MULTIPROC_METHOD=spawn`, short `TMPDIR=/tmp/p5t4look`; no `DEDICATED` / ART / trainer vars; `PYTHON_BIN` prefers `vllm_runtime/.venv` (pure-eval hint, brief §2.8) and falls back to `python3`

## 5. Live backend design (documented; NOT instantiated this round)

`TwoProcessLookBackend` (same family as `phase6.art.sim_server`, which pins
`CUDA_VISIBLE_DEVICES` per subprocess — the pinned `VllmAgentBackend` honours
only that and a single process holding two engines is unstable):

- GPU0 = frozen sim ONLY (Qwen3-4B + ckpt-2070 LoRA), `SIM_GPU_UTIL=0.50`, trainer never loaded
- GPU1 = ONE agent dense vLLM, util 0.70, concurrency 64
- order = one arm at a time (`--arm ckpt720` then `--arm 0100`)
- 0100 = offline merge-to-dense (W3 owns the merge recipe); the driver only receives `--agent-path`; failure never falls back to ckpt720 (`validate_agent_path` enforces normalized ≠ ckpt720 path + existence)
- NLI on CPU, adjudicator remote `deepseek-v4-flash`

Construction requires `PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1`; `start()` /
`run_episode()` fail closed on the CPU round (no vLLM import at module level,
no engine built). Topology identity is printed by `preflight` and mirrored in
the launcher env.

## 6. Test coverage (27 tests, brief §3.3)

1. no env / bad receipt → reject (`verify_look_env_gates`, `verify_look_receipt`)
2. receipt missing `phase_E1_look_step100` or `t5_holdout=true` / `training=true` / `E2=true` → reject; valid receipt passes
3. freeze `self_sha256` tampered / schedule bytes tampered → `verify_look_freeze_pins` rejects; real freeze passes
4. mock backend: every `run_episode` call receives `seed == bind_look_episode_seed(row) == seed_int` (16/16)
5. 2-arm × 16-ep smoke → `pair` (partial) → monitor `load_looks_from_dir(require_full_panel=False)` reads 2 rows; then 300-task × 8 × 2 synthetic through W1 `aggregate_arm_k8` + `pair_arms_to_look_delta` → monitor full-panel reads 300 rows (driver output equals direct W1 pairing)
6. 0100 `--agent-path` missing / equals ckpt720 (incl. trailing-slash variant) / absent on host → reject; existing distinct path passes; ckpt720 arm rejects foreign path; preflight with bad 0100 path fails closed
7. invalid judge episode → `invalid/` bucket (`valid=false`, `strict_success=None`, `LOOK_EPISODE_INVALID`), never enters the valid ledger, pairing fails closed via W1 `aggregate_arm_k8` (never scored 0)
8. launcher `--help` works, `bash -n` clean, no-env exit 2, `--execute-look` without the L3 gate exits 2
9. driver import pulls no `phase6.art.train_grpo` / `vllm` / `agentic_gov` (in-process snapshot + fresh-interpreter subprocess with `PYTHONPATH=src`)

## 7. Choices made

- `run_arm` persists each episode incrementally (Rule 8) and refuses to overwrite an existing arm ledger (fail-closed).
- Agent-path *existence* is enforced for arm 0100 by `validate_agent_path(require_exists=True)`, invoked from `preflight` / `build_live_backend` / launcher; the CPU synthetic smoke path does not fabricate a fake weight path.
- The judge chain is reached only through a lazy `importlib` seam (JRA module imports `agentic_gov`), so the CPU worktree stays importable without `src`; mode `eval`, adjudicator on, reward-v3 binding pinned.
- `smoke-plan` writes the §3.4 evidence JSON and refuses to reuse an existing smoke dir (deterministic evidence).

## 8. Not done (out of scope, per brief)

- No 0100 real merge (W3), no live two-process engine execution, no GPU/SSH/provider/commit/push, no T5/holdout, no E2, no `phase6.art.train_grpo`, no W1 file edits.
- Full `analyze-looks` of a *partial* panel is impossible by the frozen monitor's own contract (needs all 12 cells × 25 with all terminals); partial panels are loadable with `require_full_panel=False` — proven.
