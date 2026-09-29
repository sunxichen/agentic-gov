# T4-R2 final_status (evidence-corrected)

- generated_at: `2026-07-17T08:06:27Z`
- run_dir: `/root/autodl-fs/agentic-gov-runs/s3r2_t4r2_b1r2_20260717_143808`
- agent: `cuda-t4r2-b1r2`
- **verdict: REJECT** (unchanged)
- hard_failed_checks: `['mean_residual_11_15_gt_0']`
- soft_failed_checks: `[]`
- evidence_correction: documentation-only; **no CUDA / F5 / T8 / S4**

## Lineage

- Dev packet commit (`.dev-lineage`): **`4241a7d`**
- synced_at: `2026-07-17T06:23:28Z`; rsync_files: `38`
- ART HEAD: `e7606bf92e109981d9793c6e592d2c261253f11e`
- F1 N=2560; F2 desat; A3 canary excluded from drop gates

## Process / GPU

- residual train processes: **none**
- GPUs idle (reconfirmed at correction; lease not re-acquired)
- lease: **released** (scientific summary updated in place)

## Gate evaluation (frozen thresholds)

| Gate | Result | Value |
|---|:---:|---|
| 15/15 steps | PASS | 15 |
| non-canary AF < 5% | PASS | 0.000000 |
| non-canary AP < 15% soft | PASS | 0.019048 |
| overall drop/AP/AF (obs) | n/a | 0.141667 / 0.100000 / 0.000000 |
| mean residual 11–15 > 0 | **FAIL** | -0.108705 |
| residual trend | PASS | late=-0.108705, early=-0.110268 |
| reward / format / hard / fuse | PASS | min_reward=0.4635 |
| grad-guard skips | PASS | 0/823 |
| F1 batch grad_norm > 10 | PASS | max_batch=0.658 |
| selection_audit 120 core105+easy15 | PASS | yes |

## Collapse attribution (corrected mapping)

history step **4/9/14** ↔ audit outer_step **3/8/13**. See `preflight/collapse_attribution.json`.

## Raw batch grad_norm

deduped **823**; max **0.658** @ history step 4 batch 17.

## 824 vs 823

state trajectories=824 (=103×8); gradient_steps=823 (=stderr deduped batches). Delta=1 recorded as **UNRESOLVED_OBSERVATION** without invented cause.

## F5

Ticket-literal triad: overall drop≥10% **yes**; overall AP≥8% **yes**; F2 no further compressible saturation **not established** (conservative). **F5 NOT_TRIGGERED; not implemented.**

## Final checkpoint

Hash only (not copied): `checkpoints/0015/adapter_model.safetensors` SHA256 `ef3389856fbf5e8657e4cb68eae8a7ff0132f6149d5271bc080a282742f1bc98`
