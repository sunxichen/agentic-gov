# PLAN030 P4 GPU-C — C15 → C15-FWRP2 Patch-v2 Train + Two-Arm Eval Packet

**Status:** CPU-ready launcher packet only. `execution_authorized=false` until an exact owner GPU-C receipt is present and dual env gates are set. This packet does not authorize CUDA, model load, SFT, K8, GRPO, Bridge, C20/C25, or provider calls by itself.

## Frozen scientific scope

- Composition: exact **480** rows (P3 FWR 144 + T2A 48 + T2B 24 + T2D 264)
- SFT: ART-native `train_sft`, batch **2**, shuffle **false**, **1** epoch, LR **5e-6**, optimizer steps **240**
- Lineage: start **C15** (never C15-FWRP) → output **C15-FWRP2**
- LoRA rank/alpha: **128/64** (C15 lineage) unless exact owner pin
- Eval: **8** schedules, **2144**/arm, **4288** two-arm; formal Escalate-v2-26 is **REPORTING_SUBSET_OF_HARD_VAL**
- C15 probe rerun: intentional under probe48 reuse-invalidation proof

## Modules (P4 only)

| Role | Module |
|------|--------|
| Packet freeze | `phase6.plan030_p4_t3_packet` |
| Row resolve | `phase6.plan030_p4_t3_art_adapter` |
| Live train | `phase6.plan030_p4_t3_live_train` |
| Live eval | `phase6.plan030_p4_t3_live_eval` |
| Pipeline | `phase6.plan030_p4_t3_pipeline` |
| Launcher | `launch_gpuc_fwrp2.sh` |

P3-T8 drivers are **not** invoked. Low-level ART helpers may be imported only inside live train after gates.

## Gates

1. `PLAN030_P4_GPUC_OWNER_APPROVAL=1`
2. `PLAN030_P4_GPUC_LAUNCH_APPROVAL=1`
3. CLI `--i-have-owner-approval`
4. Exact `OWNER_RECEIPT` + out-of-band `OWNER_RECEIPT_SHA256`
5. Packet verify + train/eval preflight before GPU import
6. GPU idle pre/post; train ≤1.5h; eval ≤4h; total ≤5.5h

## Not authorized

Provider calls, GRPO, Bridge-32, C20/C25-FWRP2, P4-T6, LLaMAFactory, HF Trainer.
