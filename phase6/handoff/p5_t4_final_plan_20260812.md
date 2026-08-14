# P5-T4 Final Plan — GPU-E Packet (CPU freeze) · 2026-08-12

## Owner decisions recorded

1. **Master hard-stop table adopted** (R2 expert + non-R2 expert + orchestrator synthesis).
2. **Implement T4 CPU packet** (this delivery).
3. **Three expert consults landed in-repo** for audit trail.

## Expert sources (authoritative narrative)

| ID | Path |
|---|---|
| Planning | `research-proposal/expert-consult-p5-t4-planning-20260812.md` |
| R2 | `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md` |
| Non-R2 stops | `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md` |

Machine digests bound in `phase6/data/plan030_p5_t4_contract_v1/contract.json` → `expert_source_digests`.

## Frozen packet artifacts

| Artifact | Path / pin |
|---|---|
| Contract | `phase6/data/plan030_p5_t4_contract_v1/contract.json` · self `a3343a6d…` |
| Schedule groups | `phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl` (4,000 rows) |
| Schedule meta | `phase6/data/plan030_p5_t4_schedule_v1/schedule_meta.json` · sha `4a333760…` |
| Request packet | `phase6/data/plan030_p5_t4_packet_v1/request_packet.json` · self `ec9342e4…` |
| Evidence | `phase6/artifacts/plan030_p5_t4_packet_evidence/` |
| CUDA shell | `phase6/cuda-packets/P5-T4-GRPO/task_packet.md` |

Verify:

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
uv run pytest tests/unit/test_plan030_p5_t4_packet.py -q
```

## Scientific pins (summary)

- Start: **ckpt720** only  
- Pool: train 1,800 / dev 300 / holdout 1,000 (holdout never in T4)  
- Gradient predicate: `split==train AND may_enter_gradient==true` (split wins over source metadata)  
- K=8, 8 groups/step, 500-step / 32k rollout **authorization anchor**  
- LR cosine 1e-5→3e-6 (absolute step); KL 0.08; seed 20260609  
- JRA hybrid adjudicator on  

## Hard stops (summary)

See contract `hard_stop_registry`. R2: `U99 < −5pp` ×2 consecutive full-300 looks → hard pause + owner. Futility@200: owner gate. Quality 5%: probe-confirm only. Formal verdict: T5/T6 only.

## Schedule design

Each step: 4 rare-action core (2 Esc + 2 FWR, one task_type each) + 2 Finish anchors + 2 breadth. Global task/family appearance caps enforced (16 / 40). Rolling-block design targets may WARN; full-schedule hard caps must PASS.

## Authorization

`execution_authorized=false`. No CUDA/train until owner phase receipts bind packet `self_sha256`.

## Not in this freeze

- Live train driver / GPU launcher wiring  
- Owner GPU-E receipt  
- Actual training waves  
- T5  

## Next approval points

Historical (this freeze, 2026-08-12): B/C smoke → D micro → E1 receipts.

**As of 2026-08-14:** Phase D + E1 + step-100 look are done (`PASS_VERIFY`). Current gate is the **E2 continuation receipt** (steps 101–200). See `phase6/handoff/p5_t4_handoff_look100_complete_to_e2_20260814.md`. T5/holdout still unauthorized.  

## CPU runtime stack (post-packet, 2026-08-12)

| Module | Role | Tests |
|---|---|---:|
| `plan030_p5_t4_train_driver.py` | schedule consume, step commit/resume, LR | 21 |
| `plan030_p5_t4_monitor.py` | R2 / futility / selector | 48 |
| `plan030_p5_t4_preflight.py` | Rule 2 manifest, refuse launch | 18 |

Integrated: 94 unit tests green. Launcher refuses without dual env + receipt. Still no GPU authorization.

## Host inventory (2026-08-12 power-on)

| Pin | Value |
|---|---|
| SSH | `autodl_digitalcnzz` |
| Hostname | `autodl-container-97da5x9ggp-052a8ea1` (container replaced; was `…7a464891ed-4ec95147`) |
| Source tree | `/root/autodl-tmp/agentic-gov-p5-source-t4` @ `07bcf39` |
| Code sync | git bundle `sunxichen/phase6-rl-exp` |
| GPUs | 2× RTX 4090 |
| Python | vllm_runtime `.venv` torch 2.11.0+cu128 / 2 devices |
| ckpt720 | present under `…/merged_4b_ckpt720` |
| Packet verify | PASS on host |
| Preflight | PASS on host |
| Smoke receipt | `owner_smoke_authorization_receipt.json` (B/C) + `owner_t4_episode_path_smoke_receipt.json` (16-ep path smoke) |
| Launch | `LAUNCH_AUTHORIZED_PREFLIGHT_ONLY` with dual env + receipt |

## Phase C — Rule15 episode-path smoke (PASS, 2026-08-12)

| Pin | Value |
|---|---|
| Status | **PASS** |
| Run | `/root/autodl-tmp/agentic-gov-runs/p5t4_rule15_smoke16_20260812T102159Z` |
| Code | `07bcf39` |
| Episodes | **16** (2 train candidates × K=8) dual-shard **8+8** → merged **16** |
| Path | agent → sim → JRA judge → pair write |
| Ops flags | `VLLM_WORKER_MULTIPROC_METHOD=spawn` (required; fork hits CUDA init error) |
| NLI | hardlink-copy of MoritzLaurer mDeBERTa into `source-t4/models/huggingface/` (symlink fails `repo_relative`) |
| Members | `phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl` (sha pin `8fbc21c1…`) |
| Result artifact | `phase6/artifacts/plan030_p5_t4_packet_evidence/phase_c_rule15_smoke16_result.json` |

**Lesson:** dual-shard partition keeps candidates whole; a 1-task×K=8 subset cannot split (0+8). Smoke must use even candidate count (here 2 → 16 eps, at `smoke_episodes_per_shard_max=8`).

Still not authorized: Phase D disposable GRPO 10-step, E-wave long train, T5.


## Phase D — GRPO 10-step disposable smoke (PASS, 2026-08-12)

| Pin | Value |
|---|---|
| Status | **PASS** (`train_completed`, minloop rc=0) |
| Run | `/root/autodl-tmp/agentic-gov-runs/p5-t4/09811f9975fd-20260812T145435Z` |
| Receipt | `owner_phase_d_grpo_smoke_receipt` sha `09811f99…` |
| Shape | 10 × 8 × K=8 = 640 base rollouts |
| Topology | ART dedicated: GPU0 trainer+sim, GPU1 agent; `ART_ROLLOUT_WEIGHTS_MODE=merged` |
| Checkpoint | `checkpoints/0010` |
| Adjudicator | 690 live calls, **0 failures**, 0 local fallback; ~¥0.49 |
| Cleanup | `art_close_skipped` (merged NCCL hang avoidance; expected) |
| Wall | ~31 min (22:54→23:26 local) |
| Result artifacts | `phase6/artifacts/plan030_p5_t4_packet_evidence/phase_d_grpo_smoke10_{summary,result}.json` |

Still not authorized: E-wave long train, T5 holdout.
