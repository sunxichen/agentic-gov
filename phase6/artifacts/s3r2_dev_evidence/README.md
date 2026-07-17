# S3-R2 Dev evidence (2026-07-17)

Reproducible Dev-side artifacts for owner-approved Amendment A3 + D6 erratum.
No CUDA runs. Historical T4-R evidence is not modified.

## Files

| File | Contents |
|---|---|
| `f2_15step_replay.json` | A3 F2 offline 15-step replay (accepted on gradient surface) |
| `f1_loss_norm_diagnostic.json` | F1 offline skip scale table; N_norm=512 as F1-V candidate |
| `a3_d6_verification_lock.json` | Route/overlay SHAs, D6 26/25, exception `BD-N2-007_A`, replay summary |

## Reproduce

```bash
python3 scripts/phase6_s3r2_f2_sampling_replay.py \
  --out phase6/artifacts/s3r2_dev_evidence/f2_15step_replay.json
python3 scripts/phase6_s3r2_f1_loss_norm_diagnostic.py \
  --out phase6/artifacts/s3r2_dev_evidence/f1_loss_norm_diagnostic.json
```

## Frozen targets (independent verification)

- Route SHA `38163fad…`, overlay SHA `2af03118…`
- D6 promoted total **26**; rule-hit p≥7/8 **25**; exception **`BD-N2-007_A`**
- Overall AP/AF **15.873% / 1.316%** (observational)
- Gradient-only AP/AF **5.730% / 1.504%** (F2 accepted gates)

## CUDA next

1. `phase6/cuda-packets/F1-V/task_packet.md`
2. After F1-V accept: `phase6/cuda-packets/T4-R2/task_packet.md` (A3 explicit)
