# P5-T4 W11 — R3/R4 96×2 same-seed full-persist collect report (GPU)

Brief: `phase6/handoff/p5_t4_brief_w11_r3r4_collect.md`
Executed: 2026-08-15 (host local UTC+8; ledger timestamps UTC)
Lane scope: **only** the 192 pinned collect episodes (96 tasks × 1 seed × 2 arms), live look stack, full persist. No training, no E3, no T5, no holdout, no `look_step200.jsonl` rewrite, no shutdown.

---

## 1. Result summary

| Arm | Shard | scheduled | valid | invalid | trajectory lines | raw lines | status |
|---|---|---|---|---|---|---|---|
| ckpt720 | 0 | 48 | 48 | 0 | 48 | 48 | complete |
| ckpt720 | 1 | 48 | 48 | 0 | 48 | 48 | complete |
| 0200 | 0 | 48 | 48 | 0 | 48 | 48 | complete |
| 0200 | 1 | 48 | 48 | 0 | 48 | 48 | complete |
| **Total** | | **192** | **192** | **0** | **192** | **192** | **PASS** |

- 0 invalid / 0 judge-infra: no drops, no re-runs needed.
- Every `trajectories/arm_*_shard*_trajectories.jsonl` row has non-empty `full_trajectory.turns` (verified: 0 empty across 192).
- Compact `raw_episodes/arm_*_shard*_episodes.jsonl` rows contain **no** `full_trajectory` field (verified: 0 leaks).
- Pairing preserved: ckpt720 and 0200 have identical 96-episode_id sets; all 96 schedule rows covered by both arms.
- Invalid ledgers are empty files (sha256 of empty file, `e3b0c442…`).

## 2. What ran (host `autodl_digitalcnzz`, 2×4090)

Command per shard (SOURCE `agentic-gov-p5t4-source-8522d86e29fe`):
`$VLLM_PY -m phase6.plan030_p5_t4_look_dual collect-shard --arm <arm> --shard <s> --rows-file collect_schedule_96.jsonl --backend live --agent-path <ckpt> --out-dir /root/autodl-tmp/agentic-gov-runs/p5-t4/r3r4-step200-collect`

- ckpt720 agent: `/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720`
- 0200 agent: `/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/2e3d16996f38-20260812T161331Z_ckpt0200_merged_dense` (dense; **no** fallback to ckpt720)
- GPU pinning: `CUDA_VISIBLE_DEVICES = shard` (shard0→GPU0, shard1→GPU1); dense agent + frozen sim same card per process; concurrency 8.
- Sequence: ckpt720 s0+s1 parallel first, then 0200 s0+s1 parallel (never 4 processes at once).

### PIDs and logs (`/root/autodl-tmp/agentic-gov-p5t4-inputs/`)

| Shard | pid | log | engine done (host local) |
|---|---|---|---|
| ckpt720 s0 | 3307 | `r3r4-ckpt720-s0.log` | 12:43:19 |
| ckpt720 s1 | 3308 | `r3r4-ckpt720-s1.log` | 12:41:49 |
| 0200 s0 | 8777 | `r3r4-0200-s0.log` | 12:53:26 |
| 0200 s1 | 8778 | `r3r4-0200-s1.log` | 12:52:58 |

First launch of ckpt720 (pids 2020/2021) failed at engine start — see §4. Relaunch after env fix.

## 3. Sync & inputs

- rsynced to SOURCE (over 8522 tree, sha verified local==host):
  - `phase6/plan030_p5_t4_look_dual.py` — sha256 `0ed700cc60eb53fc692620397bbf609048052ce94debd9bac60255d533928d01`
  - `phase6/plan030_p5_t4_phase_look.py` — sha256 `1deeeaa541b51507e70ff43c6388f9cda32fd8390887431e6cf41527cd4acc07`
  - `phase6/plan030_p5_t4_r3r4_packet.py` — sha256 `bc0ed1abcd5742ae42c9513a1c376ca8a6e29a8e31a50f3791682127755694a5`
- Exported locally `collect_schedule_96.jsonl` (exactly 96 rows) → host inputs. sha256 `7bd20e99554e88f8a8f9ce14ff626ec05bf63cacf8d1d5013c073435b1dece66` (local==host).
- Receipt present: `owner-2e69e8f976…879.json`; `.env` (adjudicator keys) sourced; NLI model hard-linked tree present (`models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli`); `NLI_DEVICE=cpu`.
- Owner/launch/execute/dual-live approval env vars set per brief §4.

## 4. One simple env fix (no scientific change)

Both ckpt720 shards first failed with `Engine core initialization failed … FileNotFoundError: 'ninja'` (vLLM inductor compile). Root cause: non-interactive ssh PATH lacked the vllm venv bin where `ninja` lives (`…/vllm_runtime/.venv/bin/ninja`). Fix: prepend `…/vllm_runtime/.venv/bin` to `PATH` in the shared env script, relaunch. Classified per brief §6 as simple/mechanical (env PATH), no rule/panel/seed changes. All 4 successful shards ran with this env.

## 5. Outputs (host → local)

Host: `/root/autodl-tmp/agentic-gov-runs/p5-t4/r3r4-step200-collect` (new dir; nothing written into `look-step200/`, `look_step200.jsonl` untouched)
Local: `phase6/artifacts/plan030_p5_t4_r3r4_200_collect/`

sha256 (host == local, verified):

```
34a6989e0122e9d96b61ff871fc687126ffd71156535806a03143f252b1bea00  trajectories/arm_ckpt720_shard0_trajectories.jsonl
38f4894d4c1997ee497beab9591f5d5a8c2cfe5be2c7beabe5c16013c8f30c1b  trajectories/arm_ckpt720_shard1_trajectories.jsonl
f473f620eb924f1143914093e9ac0caeaf95e613dcdf34279d1e9ddca672c71b  trajectories/arm_0200_shard0_trajectories.jsonl
917e48c3903f2579006bdd3fc04dd66e975eb7a9d7f7f30a7513432c5284600d  trajectories/arm_0200_shard1_trajectories.jsonl
86d2df3847b4e9b74c2b9dd50f98497566693d5b0c32a5d872171f9bf219f532  raw_episodes/arm_ckpt720_shard0_episodes.jsonl
5422e25019af7a06f2ead40282409032607ccaea59ae7777078ce87676fbb534  raw_episodes/arm_ckpt720_shard1_episodes.jsonl
e48da5c1c41ef139c87b45cede867369120254e5db4c11216e91b8ec958023cd  raw_episodes/arm_0200_shard0_episodes.jsonl
dacbdf7519ce6ddc8f95759015e45861529f62a6802325c8dc070d29d1cc1508  raw_episodes/arm_0200_shard1_episodes.jsonl
```

Invalid files (all empty): `invalid/arm_{ckpt720,0200}_shard{0,1}_invalid.jsonl`, sha256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

## 6. R4 automatic scan (CPU, local)

`python3 -m phase6.plan030_p5_t4_r3r4_packet scan` over a mapped 192-row ledger built from the collected persist + frozen schedule pins (rollout_index / episode_seed_sha256 from `raw_episodes`, dialogue+tool turns and judge breakdown from `full_trajectory`). Ledger passed `validate_trajectory_record` for all 192 rows.

Result (`r4_scan/r4_scan_result.json`, sha256 `075aec4beebbe36f40b3068938b232f66e25ba59d5b1318a44c88e6f7bfdbad9`):
- `status: SCANNED`, `scanned: 192`, `n_paired_tasks: 96`
- `opening_leak_count: 0`, `meta_prompt_leak_count: 0`, `simulator_leak_events: 0`, `overall_sim_leak_rate: 0.0`
- `after_delay_early_events: 0`, `counterfactual_suspect_trajectories: 0`
- paired metrics (rpcr_leak / instruction_failure / persona_inconsistency / termination_drift): all `paired_fail: false`, exact one-sided p = 1.0
- No R4 paired fail; opening-leak auto hard stop not triggered.

**Caveat (honesty note):** this lane's full persist captures dialogue turns (user/assistant/tool), the episode trajectory, and the judge reward breakdown — it does **not** capture `state.resolution_condition_met`, `state.topic_drift`, `opening.meta_instructions`, or the `disclosure_events` / `instruction_events` / `persona_events` streams. Detectors depending on those streams are therefore vacuous (input absent → 0 flags) and must not be read as evidence of cleanliness. The meaningful detectors here are: opening-leak (verbatim simulator opening in assistant text — real input, 0 hits) and repeated-prompt heuristic (0). Scan is diagnostic only; R3 human blind review is **not** done in this lane; `r3_r4_jra_clean=true` is **not** written.

Provenance files: `r4_scan/scan_ledger_mapped.jsonl` (sha256 `51623f2f2c4b43d30e25c64270f909d74c15b65f1d1875611591a68385110307`), `r4_scan/r4_scan_result.json`.

## 7. Red-line compliance

- No training, no E3, no T5, no holdout, no shutdown; host left up, GPUs idle after run.
- No merge into `look-step200/`; `look_step200.jsonl` untouched; no `r3_r4_jra_clean=true`.
- No threshold/panel/seed rule changes; 0200 never fell back to ckpt720.
- Only file mutations: 3 synced lane files, new collect output dir, new `r4_scan/` provenance subdir, this report.

REPORT_PATH: phase6/handoff/p5_t4_w11_r3r4_collect_report.md
STATUS: PASS
