# Host inventory — step-200 look full trajectories

Host `autodl-container-5l8crzl3la-2a89d049` inspected 2026-08-15T04:10Z (no-GPU mode).

**Result: no full look trajectories exist on disk.**

Look persist (`build_episode_record` / `_arun`) only wrote compact flags into
`look-step200/raw_episodes/arm_*_episodes.jsonl`. The live runner computed
`episode.trajectory` in memory and discarded it.

Also checked and rejected as R3/R4 material:

- `/tmp/p5t4look200/*` — vLLM AF_UNIX sockets
- ART `…/2e3d16996f38-…/trajectories/train/*.parquet` — train rollouts, not look seeds
- look-step100 raw JSONL — same compact-flag schema
- P2/P3 `transcript.json` trees — different experiment, different tasks

R3/R4 therefore cannot execute from retrieved files. Completing them requires a
same-seed 96×2 live collect with the new `full_trajectory` sidecar
(`trajectories/arm_*_trajectories.jsonl`). That collect needs CUDA.
