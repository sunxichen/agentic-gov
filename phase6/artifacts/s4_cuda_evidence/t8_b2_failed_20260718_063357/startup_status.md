# T8-B2 startup_status (`cuda-t8-b2-run`)

- generated_at: `2026-07-18T06:33:57Z`
- run_name: `s4_t8_b2_20260718_063357`
- run_dir: `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357` (persistent FS `/root/autodl-fs/agentic-gov-runs`)
- symlink: `/root/autodl-tmp/agentic-gov-runs/s4_t8_b2_20260718_063357` → `/root/autodl-fs/agentic-gov-runs/s4_t8_b2_20260718_063357`
- ticket: T8 / execution_unit: T8-run / agent: `cuda-t8-b2-run`
- packet: `/root/agentic-gov/phase6/cuda-packets/T8-B2-RUN/task_packet.md` (copied into run dir)
- model: grok-4.5; reasoning: high; subagents: disabled
- lease: GPUs `[0, 1]`; status **active**; auto_shutdown: no

## Governing configuration (frozen)

| Item | Value |
|---|---|
| Scope | T8-B2 train only (`cuda-t8-b2-run`); **no eval**; no F5/T12/S5+ |
| Branch | `sunxichen/phase6-rl-exp` |
| implementation_base | `e5fa874aa88dfdfce217835e6ff166bd62708b40` |
| packet_freeze_commit | `52d2667eb0f8693a3363ab215392c72ab7f3b184` |
| sync_lineage / .dev-lineage | `b266a05937e5c588421ed865bb67710ca5d61268` |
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
| T7 tasks SHA | `88ab66f5c30519a1114febf31ad353321ded29406aeae1b035369374155daaac` |
| Runtime counts | 858/1915/0/19 |
| **Start checkpoint** | SFT cold start: `merged_4b_ckpt720` |
| **SFT identity** | `pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720` |
| **Step semantics** | `TRAIN_STEPS=50` = **TOTAL** outer steps from SFT (not additional after T4-R2) |
| **ART model** | fresh `agent-grpo-s4_t8_b2_20260718_063357` — **never resume** T4-R2 `s3r2_t4r2_b1r2_20260717_143808` |
| Contract | K=8, groups_per_step=8, train_steps=50, seed=20260609, fractions 0.8/0.1/0.1 |
| Run root | `/root/autodl-fs/agentic-gov-runs` |
| Amendment A3 | canary every step audited; **not in gradient**; **excluded from drop-gate num/den** |

## Fail-closed preflight (all PASS)

- packet manifest: PASS
- `.dev-lineage` == EXPECTED_SYNC_LINEAGE: PASS (`b266a05937e5c588421ed865bb67710ca5d61268`)
- ART commit/blob/patch hashes: PASS
- pool/overlay/T7/data paths + hashes: PASS
- SFT cold-start path exists: PASS
- T7 training manifest exists: PASS
- Stream1 root exists: PASS
- secret scan: PASS
- both GPUs idle at claim: PASS
- residual Phase 6 train/vLLM/ray/torchrun: **none**
- other leases: **all released**

## Storage

```
Filesystem            Size  Used Avail Use% Mounted on
overlay                30G   22G  8.9G  71% /
tmpfs                  64M     0   64M   0% /dev
/dev/md0              150M  4.0K  150M   1% /init
172.30.54.6:/data     7.3T  1.6T  5.3T  24% /autodl-pub
AutoFS:fswestb245573  200G  6.3G  194G   4% /autodl-fs/data
shm                    96G     0   96G   0% /dev/shm
/dev/nvme0n1p2        879G  415G  419G  50% /usr/bin/nvidia-smi
tmpfs                 4.0K  4.0K     0 100% /run/nvidia-ctk-hook
tmpfs                 504G     0  504G   0% /proc/asound
tmpfs                 504G     0  504G   0% /proc/acpi
tmpfs                 504G     0  504G   0% /proc/scsi
tmpfs                 504G     0  504G   0% /sys/firmware
tmpfs                 504G     0  504G   0% /sys/devices/virtual/powercap
```

## GPU at claim

```
index, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA GeForce RTX 4090, 0 MiB, 49140 MiB, 0 %
1, NVIDIA GeForce RTX 4090, 0 MiB, 49140 MiB, 0 %
```

## Explicit non-goals for this unit

- No `cuda-t8-b2-eval`
- No F5 implement/start
- No T12/D8
- No S5+ / T9–T13
- No historical rejudgment
- No commit/push
