# Formal C0→C15 Range-80 Training Packet

**Scope:** exact 15-step formal recovery training under owner Range-80 policy exception.  
**Not:** C30 auto-continue, re-K8, hard-dev gate, final holdout/eval, admission, SR6 smoke resume.

## Pins

| Item | Value |
| --- | --- |
| Manifest SHA | `ac4f21e7ab1fad10ec4960d1504b6d903772b6942a3c7b656f41c9f4fbce6191` |
| Schedule SHA | `337208c3c3921f95a822b17f008a5a2c05726138c2cd50621ed4c270f9983709` |
| Shape | 15 × 8 × 8 → 120 groups / 960 rollouts |
| Actions | Finish58 / Escalate31 / FinishWithRefusal31 |
| Start | fresh SFT `merged_4b_ckpt720` only |
| Forbidden resume | SR6 smoke `0010` |

## Owner policy

See `phase6/artifacts/sr6_c0_c15_cpu_formal_preflight_20260724/owner_policy_receipt_range80_c0_c15.json`.

## Stop

Hard stop after step 15 / C15 checkpoint. Do not start C30.
