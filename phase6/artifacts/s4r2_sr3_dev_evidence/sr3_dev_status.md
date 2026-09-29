# SR3 Dev Status

- SR3: **complete, `ACCEPT_WITH_DEVIATION`**, not a clean PASS.
- feasibility and hard-train-v2 generation: **ACCEPTED**; pool remains immutable.
- K=8 stratified probe: **PASSED**, immutable evidence at
  `s4r2_sr3_k8_stratified_probe_20260720_144516`.
- K=16 s1_recheck: **accepted with deviation**. Both shards produced 144 raw
  details then exited `1` during sidecar aggregation because frozen shard
  manifests lacked `expected_terminal_action`.
- Offline repair is accepted: it altered only `expected_terminal_action`,
  sourced identically from frozen candidate and staged task metadata. It did
  not rerun CUDA or alter strict-success outcomes.
- Effective K16 overlay is frozen under
  `phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay/`.
- Effective routes: direct_rl=102 / curriculum=92 / canary=106 / rejected=0 /
  s1_recheck=0. K16 resolved 12 direct-RL and 6 curriculum.
- `freeze_sha`: `594315bd618fa454c62dc52b0d9e2cdb5373f68d`;
  promotion commit: `ad12d5ed1c2db198576b10f5d1bf1688ea9de07d`.
- CUDA power: **OFF**. GPU lease: **none / released**.
- SR4: Dev-only sampler-v3 **unblocked, not started**.
- SR5: evidence-triggered/required for effective curriculum target buckets,
  **not started**.
- final holdout: **not generated**.

## Closure evidence

- `phase6/artifacts/s4r2_sr3_dev_evidence/sr3_k16_closure_adjudication.json`
- `phase6/artifacts/s4r2_sr3_dev_evidence/sr3_k16_closure_adjudication.md`
