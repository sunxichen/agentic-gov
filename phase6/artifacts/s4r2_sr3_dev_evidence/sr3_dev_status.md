# SR3 Dev Status

- feasibility: **PASS** (post-generation review **ACCEPTED**)
- packet: **CUDA_PACKET_FROZEN_AWAITING_POWER_ON** (cuda_ready=true; cuda_power=**OFF**)
- generated: `True`
- final_holdout_generated: `false`
- CUDA power: **OFF**
- target_count: 300
- structural mode: `structural_first`
- Flash/Pro paid: 300/0 (total 300 ≤ 400)
- single_prefix_share: 0.02666666666666667
- top7_prefix_share: 0.18666666666666668
- namespaces: `fam_hard_v2_` / `hard_v2_`
- source artifact: `hard_train_v2`
- implementation_base: `8f020b4dfff40cbd279faeff95a345cd40c76fce`
- implementation_base_status: pinned to immutable Commit A for Commit B packet freeze
- accepted pool hashes verified: hard_tasks / generation_manifest / candidate_manifest
- SR4: **not started**

SR3 K=8 packet is frozen and awaiting Orchestrator CUDA power-on + lease.
Do not start SR4. Do not rewrite `phase6/data/hard_train_v2/`.
