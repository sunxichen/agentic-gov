# Final prepared-pool Reward-v3 K=8 CPU runtime gates

`runtime_gate_report.json` is additive CPU-only evidence for the immutable
390×8 execution freeze. It records no rollout, provider request, CUDA
initialization, training, admission, final evaluation/holdout access, or
10-step packet.

Reproduce from repository root:

```bash
.venv/bin/pytest -q tests/phase6/test_sr5_final_reward_v3_k8_runtime.py \
  tests/unit/test_reward_v3_terminal_gated_outcome.py \
  tests/phase6/test_s4r2_sr5_final_prepared_pool_k8_preflight.py
ruff check phase6/sr5_final_reward_v3_k8_runtime.py \
  phase6/sr5_final_reward_v3_k8_analyzer.py \
  tests/phase6/test_sr5_final_reward_v3_k8_runtime.py
```

The adapter accepts `CPU_TEST_FAKE_IDENTITY` only when its explicit
`allow_fake_identity=True` test seam is selected. The shipped real identity
template remains `UNSET_BLOCKED_OWNER_AUTHORIZATION_REQUIRED`; therefore this
evidence is a runtime-gate pass, **not** permission to execute K8.

The remaining authorization packet must pin the exact freeze/binding/config,
owner CUDA authorization, a positive hard wallclock cap, remote model and
agent-tokenizer identities, stream protocol, simulator identity, two-GPU
topology, and code hashes. It must not authorize a provider, training,
admission, the 10-step packet, final holdout, or final eval.
