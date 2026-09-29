# Final Reward-v3 K8 execution identity and hard-wallclock preflight

**Status: `BLOCKED_PENDING_OWNER_SIGNATURE_AND_EXECUTION_TIME_IDENTITY_PREFLIGHT`.**
This is additive CPU-only evidence. No CUDA command, `nvidia-smi`, provider,
rollout, K8 run, training, final holdout, or final eval was run to create it.

## Inputs and scope boundary

The exact final freeze is `a4d564a69c144c9dfd32f464c75ae9da99d6e58b93af2083b216a49cdd06b352`:
390 candidates × K=8 = 3,120 episodes, max 15 turns, binding
`sr5-final-prepared-pool-k8-v3-r1`, config
`5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9`.

Historical references used only non-final evidence/config/log summaries:

- Stage-0 remote identity manifest:
  `phase6/artifacts/s4r2_sr5_combined_k8_stage0_evidence/stage0_v3_20260723_080323/remote_identity_manifest.json`
  (`042463529f885cbb7ced42ae75d6978e229dbfae4719babddc9042316f5e9574`).
- Historical 960-episode dual-GPU Stage-1 receipt:
  `phase6/artifacts/s4r2_sr5_combined_k8_stage1_evidence/stage1_20260723_0808/owner_execution_receipt.json`
  (`e779b673330bf99c63a32a71a6cea36e38c75c0b04bb42a9504d73680d5a2b38`).
- Historical lease and shard summaries:
  `.../stage1_20260723_0808/gpu_lease.json`,
  `.../shard0/free_rollout_report.json`, and
  `.../shard1/free_rollout_report.json`.

The old 120-task curriculum is **not** reused as a final-panel identity,
classification gate, or analyzer. Its stage-0 tree hashes and stage-1 runtime
configuration are historical deployment facts only.

## Recoverable historical facts vs execution-time facts

The packet records the historical intended path/tree identities:

- agent model and agent tokenizer: merged checkpoint-720 tree
  `259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14`;
- simulator base tree
  `d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a`;
- simulator LoRA/tokenizer tree
  `cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e`;
- two independent single-GPU worker processes, historically GPU 0/1 RTX 4090
  devices (49,140 MiB each), each running agent plus frozen simulator;
- offline vLLM `LLM.generate` microbatching, concurrency/max batch 8 and wait
  8 ms, with zero external provider calls.

These are **not** reusable current execution identities. At execution time,
the owner must rehash all model/tokenizer/LoRA trees and deployed code, and
remeasure visible GPU UUIDs, model, memory, process idleness, and the exact
0/1 worker mapping. The template intentionally leaves its actual receipt
identity fields and cap `UNSET`.

## Conservative wallclock calculation

Historical Stage-1 leased both GPUs from `08:12:56Z` to `08:59:02Z` = 2,766 s
for 960 episodes. Its two shard summaries report weighted mean turns
`13.5614583333`. The conservative max-turn estimate is:

```text
2,766 × (3,120 / 960) × (15 / 13.5614583333)
= 9,943.07 s = 165.72 min
```

Hard-cap owner choices:

| Cap | Disposition |
| --- | --- |
| 10,800 s / 3 h | tight; not recommended |
| **14,400 s / 4 h** | **recommended minimum reasonable safety cap** |
| 18,000 s / 5 h | extra buffer |

The 4-hour recommendation is finite and leaves approximately 44% above the
15-turn scaled estimate. Every completed atomic pair is durable; the packet
sets a 900-second progress checkpoint interval and only permits verified
resume, rather than an unlimited lease.

## Owner receipt and orchestrator requirements

`owner_execution_authorization_receipt_template.json` binds the exact freeze,
schedule/skeleton hashes, model/tokenizer/stream/simulator/GPU/code fields,
checkpoint/resume policy, 3,120/15 ceilings, zero provider calls, and the cap
choices. It also requires the actual execution orchestrator to be **a Herdr
Tab using Grok CLI, `grok-4.5`, medium reasoning**. That constraint is for the
orchestrator agent only; it does not alter the rollout agent checkpoint or the
frozen simulator model.

The template lists the minimal future execution-time preflight commands, but
they were deliberately **not executed** in this CPU-only task.

## Reproduce

```bash
.venv/bin/pytest -q \
  tests/phase6/test_sr5_final_reward_v3_k8_identity_preflight.py \
  tests/phase6/test_sr5_final_reward_v3_k8_runtime.py
ruff check phase6/sr5_final_reward_v3_k8_identity_preflight.py \
  tests/phase6/test_sr5_final_reward_v3_k8_identity_preflight.py
.venv/bin/python -m phase6.sr5_final_reward_v3_k8_identity_preflight \
  --verify-local-freeze-and-receipt-inputs-only \
  --write-packet /tmp/final-k8-owner-template.json
```

The final command is local evidence/freeze validation only; it does not touch
a GPU or provider.
