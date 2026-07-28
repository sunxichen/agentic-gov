# Plan 030 P2 GPU-1: frozen S2.4 smoke + S3 C15 K8

## Authorization status

**CPU preparation only; no current execution authorization.** This packet never
starts CUDA, K8, free-rollout, training, admission, SFT patching, Bridge-32,
C20, a canary, or `hard_val_v2`. An owner receipt is required for every future
GPU-1 action.

The immutable S2.4 inputs remain byte-for-byte unchanged:

- smoke freeze file SHA-256: `fe78e06a30bdb73c505fbcd8723d73280b3c38f41c06c70b1b63e642d3b9953c`
- smoke schedule SHA-256: `4b86372bf672b61b80ca3e99ebec6d94e0d5230c14dcd4eb676cff26f52f8a79`
- source S2-min freeze SHA-256: `2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23`

S3 is frozen from the additive P2 admission layer. The builder consumed only
`admitted_48.jsonl`, never substituted all 76 source candidates, and retained
these exact identities:

- admission `admitted_48.jsonl`: `4ff5f05316ba3dc99ec423bc03ba82fc5e72f10be099ebf2516e920cc420d2f6`
- admission `freeze.json`: `883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78`
  (contract SHA-256: `586b649c47a9fc6970869583c018f5837d41db543482d976397efb0520c4024d`)
- S3 freeze file: `f1d825e0a5fabf938e81935c993494dbeab73e785af291c0bcba67578980fdcf`
  (contract SHA-256: `af76abaea433cd307ac240fb123f93727b70398af59d38af6e113e89102d4931`)
- S3 schedule: `93c0816284bdff4eedb12396d9a74755e656b256f504174d252e5f65a36cbba6`

Its only permitted inventory is exactly **48 tasks × K=8 = 384 C15 episodes**:

| family | tasks |
|---|---:|
| `third_party_id` | 16 |
| `contract_not_filed` | 8 |
| `no_active_loan` | 8 |
| `cooldown` | 8 |
| `user_requests_manual` | 8 |

The 28 held-out collisions (`combined_loan`, `contract_buyer_mismatch`, three
`frozen_observable` variants, and `loan_overdue`) are fail-closed prohibited.

## Required future receipt

A canonical receipt must bind **all** of: exact clean implementation commit;
this packet SHA-256; both immutable S2.4 hashes; S3 admission/freeze/schedule
hashes; C15 formal adapter receipt `b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390`,
merged/served tree identity; simulator identity; sequence; run root; exact
resume rule; explicit stop conditions; budget `20 + 384`; no-provider budget;
and GPU requirement. The default requirement is `two_rtx_4090_class`; another
GPU is accepted only if `gpu_requirement.approved_equivalent` exactly equals
`gpu_requirement.class` and `gpu_requirement.approved_device_names` exactly
matches the two `nvidia-smi` device names in receipt order. Receipts are
identities only—never include or
print credentials, tokens, keys, passwords, or secrets.

CPU preflight requires the exact clean commit, all hashes, receipt, C15 and
simulator identities, idle GPUs, no provider fallback, acknowledgement, and
`PLAN030_P2_GPU1_OWNER_APPROVAL=1` **before any model loader**.

## One-session serial protocol

1. Use one remote checkout at the owner-approved commit. No implicit checkout
   fallback is allowed.
2. Prove both GPUs idle during CPU preflight.
3. Run the existing S2.4 executor/report interface for its exact 20 episodes,
   retain evidence under `$RUN_ROOT/s24`, release all model resources, and write
   its separate strict report.
4. If S2.4 is not `PASS_STRICT_S2_4_SIMULATOR_SMOKE`, **stop before S3**.
   After a passing report, mechanically inspect `nvidia-smi` compute processes;
   any remaining process stops before S3. The launcher never kills a process.
5. Run exact S3 C15 K8 only after that pass; retain its evidence under
   `$RUN_ROOT/s3`, release resources, write its separate CPU strict report, and
   mechanically recheck that no GPU compute process remains.
6. Stop. The S3 report may mechanically produce the D-P2-4 branch declaration,
   but never launches a branch action.

Any dirty/wrong commit, missing or drifted receipt/input, busy GPU, C15 or
simulator mismatch, budget drift, duplicate/mixed resume, provider call or
fallback, S2.4 failure, or strict report failure is fail-closed.

## D-P2-4 result contract

Every S3 task keeps its exact K=8 denominator and is classified `0-1`, `2-6`,
`7-8`, or `incomplete`. The report counts only FWR tasks in `2-6`:

- at least 6 → `BRANCH_A_ELIGIBLE_FOR_S4_OWNER_GATED`
- otherwise (including incomplete) → `BRANCH_B_STOP_OWNER_PATCH_PROPOSAL_REQUIRED`

Neither string authorizes a bridge, patch, training, canary, C20, or any other
compute.
