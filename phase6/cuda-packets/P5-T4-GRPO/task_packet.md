# PLAN030 P5-T4 — Long-Horizon GRPO GPU-E Request Packet

**Status:** CPU packet frozen. `execution_authorized=false` until an exact owner
GPU-E receipt binds this packet self-hash and a phase ceiling.

**Does not authorize:** CUDA, model load, GRPO training, provider calls, T5
holdout, commit, or push.

## Frozen identities

| Pin | Value |
|---|---|
| Contract | `plan030_p5_t4_contract_v1` (`phase6/data/plan030_p5_t4_contract_v1/contract.json`) |
| Request packet | `phase6/data/plan030_p5_t4_packet_v1/request_packet.json` |
| Schedule | `phase6/data/plan030_p5_t4_schedule_v1/` (500 steps × 8 groups) |
| Membership | tasks sha `8fbc21c1…` · manifest self `576ed447…` |
| Start | pre-RL SFT **ckpt720** only (never C15-FWRP2) |
| Reward | `5482babb…` / v3 terminal-gated |
| Judge | JRA hybrid, adjudicator **on** (deepseek-v4-flash) |
| Shape | K=8, 8 groups/step, 500-step anchor, **32,000** base rollouts (+1,600 optional reserve) |
| Hypers | LR cosine 1e-5→3e-6 absolute step; KL 0.08; seed root 20260609 |

Recompute digests with:

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
```

## Expert audit trail (full text in-repo)

1. `research-proposal/expert-consult-p5-t4-planning-20260812.md`
2. `research-proposal/expert-consult-p5-t4-r2-scheme-20260812.md`
3. `research-proposal/expert-consult-p5-t4-nonr2-hardstops-20260812.md`

## Hard-stop short list (owner-adopted)

See contract `hard_stop_registry`. Summary:

- **AUTO HARD-STOP:** identity/JRA/receipt break; silent judge fallback into gradient; NaN/Inf; split contamination; simulator opening leak; schedule/anchor mismatch; budget ceiling.
- **HARD PAUSE + OWNER:** R2 `U99 < −5pp` same terminal ×2 consecutive full-300 looks; futility@200; quality probe L99>5%; judge infra burst/sustained; R3/R4 confirmed fails; rare-cell replacement exhaustion; `prob_ratio_max>4`.
- **Not hard:** Finish −1.64 point estimate; train-batch 5% format one-shot; cell n=25 R2; entropy alone.
- **Formal science:** T5/T6 only.

## Phase ladder (receipt-gated)

| Phase | Scope | Episodes |
|---|---|---:|
| A | CPU packet (this freeze) | 0 |
| B | Env exploration | ≤16 |
| C | Rule-15 episode-path smoke | ≤64 |
| D | Disposable 10-step GRPO smoke | 640 |
| E1–E5 | 100-step waves to 500 | 6,400 each |
| F | Candidate freeze | 0 |

## Modules

| Role | Module |
|---|---|
| Contract | `phase6.plan030_p5_t4_contract` |
| Schedule | `phase6.plan030_p5_t4_schedule` |
| Packet | `phase6.plan030_p5_t4_packet` |
| Train driver (CPU) | `phase6.plan030_p5_t4_train_driver` |
| Monitor (CPU) | `phase6.plan030_p5_t4_monitor` |
| Preflight | `phase6.plan030_p5_t4_preflight` |
| Evidence | `phase6/artifacts/plan030_p5_t4_*_evidence/` |
| Sync | `phase6/cuda-packets/P5-T4-GRPO/sync_and_preflight.sh` |
| Launcher | `phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4.sh` |

Live GPU GRPO still requires owner dual-env gates + receipt. Launcher is
preflight-only until a wave-specific train entrypoint is authorized.

## Preflight / executed modules (Rule 2)

### Executed module set (explicit, no globs)

**29** files in `P5_T4_EXECUTED_MODULE_RELS` (regenerate with `write-manifest`):

- T4 CPU stack: `plan030_p5_t4_contract` / `_schedule` / `_packet` /
  `_train_driver` / `_monitor` / `_preflight`, `plan030_receipt_binding`,
  `plan030_p3_t6_common`;
- runtime enforcement: `plan030_p2_corrected_identity|membership|receipt|runtime`;
- shared runtime train path: `src/agentic_gov/runtime/*` (10),
  `src/agentic_gov/reward/*` (3), `sandbox/__init__.py`, `schemas/task.py`,
  `task_types/registry.py`, `verifier/nli.py`.

Any code change requires regenerating the manifest before owner receipt binding.

### CLI

```bash
uv run python -m phase6.plan030_p5_t4_preflight check        # all CPU checks, exit 0
uv run python -m phase6.plan030_p5_t4_preflight write-manifest
uv run python -m phase6.plan030_p5_t4_preflight verify       # + manifest vs working tree
uv run python -m phase6.plan030_p5_t4_preflight verify \
  --owner-receipt R.json --owner-receipt-sha256 <64hex>      # launch-path gate
```

Exit codes: 0 pass; 1 failed preflight; 2 `NOT_AUTHORIZED` (launch refused).

### Preflight checks (all CPU)

1. request packet `self_sha256` recompute + frozen contract/schedule pins;
2. contract + schedule verify via `plan030_p5_t4_contract`/`_schedule`;
3. membership sha pins: tasks.jsonl, membership manifest `self_sha256`
   (recomputed canonical body), classification_merged.jsonl, b4 report;
4. `execution_authorized` must stay `false` in the packet; every launch path
   requires an owner receipt file + SHA-256 match that binds the packet
   self hash, the executed module manifest, and the run-root prefix;
5. Rule 3: packet `run_root_prefix` must equal
   `/root/autodl-tmp/agentic-gov-runs/p5-t4` (absolute, no `..`, under
   autodl-tmp, no symlink component when present);
6. smoke ceilings: `smoke_episodes_per_shard_max <= 8`; phase C
   (rule15_episode_path_smoke) `episodes_max <= 64`.

### Owner receipt schema (expected by preflight, fail-closed)

Fields a P5-T4 owner receipt must bind before any launch path proceeds:
`schema_version`, `task_id` (`P5-T4`), `packet_id`, `packet_self_sha256`,
`phase`, `implementation_commit` (40-hex), `execution_authorized=true`,
`run_root_prefix` (exactly the contract prefix),
`executed_module_manifest_sha256` + `executed_module_digests` (must match the
working tree). No real receipt exists yet — the launcher refuses without one.

### Launcher gates (`launch_p5_t4.sh`)

- Default: prints `NOT_AUTHORIZED` and exits 2.
- Requires `PLAN030_P5_T4_OWNER_APPROVAL=1` **and**
  `PLAN030_P5_T4_LAUNCH_APPROVAL=1` **and** `--i-have-owner-approval` **and**
  `OWNER_RECEIPT`/`OWNER_RECEIPT_SHA256`.
- Still refuses (exit 2) when the receipt is missing, not a regular file, or
  its SHA-256 does not match, or receipt binding / CPU preflight fails.
- Fully authorized path exits 0 with `LAUNCH_AUTHORIZED_PREFLIGHT_ONLY` and
a Rule-3 resolved run root; no CUDA/training is executed in this CPU wave.

### Recompute digests

```bash
uv run python -m phase6.plan030_p5_t4_packet verify
uv run python -m phase6.plan030_p5_t4_preflight write-manifest
```
