# T4-R2 startup_status

- generated_at: `2026-07-17T06:40:55Z`
- run_name: `s3r2_t4r2_b1r2_20260717_143808`
- run_dir: `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808` (persistent FS `/root/autodl-fs/agentic-gov-runs`)
- symlink: `/root/autodl-tmp/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808` → `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`
- ticket: S3-R2 / execution_unit: T4-R2 / agent: `cuda-t4r2-b1r2`
- packet: `/root/agentic-gov/phase6/cuda-packets/T4-R2/task_packet.md` (copied into run dir)
- model: grok-4.5; reasoning: high; subagents: disabled
- lease: GPUs `[0, 1]`; status **active**; auto_shutdown: no

## Governing configuration (frozen)

| Item | Value |
|---|---|
| Scope | T4-R2 only (`cuda-t4r2-b1r2`); **no T8/S4**; no historical T4-R mutation |
| Branch | `sunxichen/phase6-rl-exp` |
| Packet-freeze F1-V evidence commit | `0cb0946e2973d3106b7e3339f9a1db84cf87ea04` |
| ART HEAD | `e7606bf92e109981d9793c6e592d2c261253f11e` |
| openpipe-art | `0.5.18` |
| Patch stack | CISPO telemetry → Tier-0 grad guard → S3-R2 loss-norm floor |
| loss.py (fully patched) | `935b2787be23af6e213a459b3ae509a0157bf9ca` |
| train.py (fully patched) | `6b06d93ee340c2bd29fd89928f06ea4997ff3cf5` |
| pack.py (stock) | `dec48cbee5274851ba63cdd71ea7253c47b42c04` |
| F1 policy-only loss-norm | `PHASE6_LOSS_NORM_FLOOR=1`, `N=2560` |
| F2/A3 desat surface | `PHASE6_F2_DESAT_SURFACE=1` |
| Pool | `learnability-v2-6dcd1ed7-r3-2af03118` |
| Route SHA | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` |
| Overlay SHA | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` |
| Runtime counts | 858/1915/0/19 |
| Checkpoint | `merged_4b_ckpt720` |
| Contract | K=8, groups_per_step=8, train_steps=15, seed=20260609, fractions 0.8/0.1/0.1 |
| Run root | `/root/autodl-fs/agentic-gov-runs` |
| Amendment A3 | canary every step audited; **not in gradient**; **excluded from drop-gate num/den**; non-canary denominators for A2 all-fail hard / all-pass soft |

## Source / lineage (CUDA checkout has no `.git`)

- CUDA checkout: `/root/agentic-gov`
- Dev → CUDA sync: environment-contract rsync **without `--delete`**
- Packet-freeze F1-V evidence commit: `0cb0946e2973d3106b7e3339f9a1db84cf87ea04`
- Reviewed rsync summary (this session): T4-R2 packet mtime `2026-07-17 14:13:42 +0800`; F1-V report mtime `2026-07-17 12:27:12 +0800`; loss-norm patch mtime `2026-07-17 10:17:11 +0800`; A3 D6 lock mtime `2026-07-17 09:52:50 +0800`. Preflight claim wall time `2026-07-17T06:40:55Z`.
- No project source modifications in this session; ART patches **not** reapplied (already fully patched tree; hashes enforced).
- ART dirty worktree only: `src/art/loss.py`, `src/art/unsloth/train.py`.
- Operational path bridge only (not code): symlink for Dev-relative T7 manifest path used by offline F2 recompute → CUDA T7 run evidence (SHA match).

## Accepted lineage prerequisites

- F1-V accepted: `/root/autodl-tmp/agentic-gov-runs/s3r2_f1v_gradnorm_ab_20260717_030920`
  - report SHA `38e9310483b81a29c32b6ef11d4fb4f3c56d4c6799c157c3359088562551518d`
  - OFF max 18.4; ON N=2560 max 1.59; control medians 0.681/0.526/0.630; N=4096 rejected attempt retained
- F2 offline under A3 (live CUDA recompute): accepted=True; gradient AP=0.05730387313247082; AF=0.015037152031436563; selection={'core': 105, 'easy_canary': 15, 'curriculum': 0}
- A3 D6: promoted total 26; rule-hit excluded 25; exception `BD-N2-007_A`

## ART baseline (enforced PASS)

See `preflight/art_baseline_verification.txt`, `preflight/art_patch_symbols.txt`.

## Frozen post-R3 pool hashes

| Artifact | SHA-256 | match |
|---|---|:---:|
| learnability_v2_route.jsonl | `38163fad76b23f41877b2a092583017e948b66c5de0dce6db61ece68ab9d0af3` | yes |
| r3_overlay_sidecar.jsonl | `2af03118596105829826c466bfd4f08352cc1ba7692039e1a9798a516874dfab` | yes |
| composition_report.json | `04bdbb933a5c967ef9680e70aa74c70671758c0d2ce6f613422079a619a72b05` | yes |
| stratified_weights.json | `46e0a3b809c0c181464c49bb14ae6956e48eff8e08b6197e4f53d8ccd3d58da1` | yes |
| checksums.json | `1556d91fc6d7109bd19393327b74e533822da98316cf2c7f0c83b758446c3941` | yes |

## Required paths

All OK — `preflight/required_paths.txt`.

## Storage

```
=== df -h ===
Filesystem            Size  Used Avail Use% Mounted on
/dev/md0              130G  126G  4.9G  97% /root/autodl-tmp
AutoFS:fswestb245573  200G  141M  200G   1% /autodl-fs/data
AutoFS:fswestb245573  200G  141M  200G   1% /autodl-fs/data
overlay                30G   22G  8.9G  71% /
=== nvidia-smi ===
index, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA GeForce RTX 4090, 1 MiB, 49140 MiB, 0 %
1, NVIDIA GeForce RTX 4090, 1 MiB, 49140 MiB, 0 %
=== compute apps ===
pid, process_name, used_gpu_memory [MiB]
=== residual processes ===
(none)
```

- Primary store under `/root/autodl-fs/agentic-gov-runs` because `/root/autodl-tmp` free space is insufficient for another 15-step checkpoint run.
- No historical run directories deleted or overwritten.

## Proxy / GPU / lease

- proxy `127.0.0.1:7890`: HTTP 200
- both GPUs idle at claim
- residual Phase 6 train/vLLM/ray/torchrun/minloop: **none**
- other leases: **all released**
- `gpu_lease.json` **active** owner `cuda-t4r2-b1r2` GPUs `[0,1]`

## Gate

- preflight_ready_for_cuda: **True**
- will not start T8 or S4
- secrets loaded at launch from `/root/agentic-gov/.env` into process env only; secret-free `config.env` / `packet_overrides.env`

## Launch plan

- `logs/launch.sh` → `scripts/launch_phase6_strict_4b_tier0.sh`
- fail-closed verification of LEARNABILITY_*, PHASE6_LOSS_NORM_*, PHASE6_F2_DESAT_SURFACE, JSON engine args
- packet overrides re-asserted after launcher `config.env` tee (T4-R attempt2 lesson)

## Evidence-only lineage addendum

- Synced Dev packet commit from `/root/agentic-gov/.dev-lineage`: **`4241a7d`**
- `.dev-lineage` contents: `DEV_COMMIT=4241a7d`, `SYNCED_AT=2026-07-17T06:23:28Z`, `RSYNC_FILES=38`
- Recorded post-run in evidence correction; does not alter preflight claim timestamps above.
