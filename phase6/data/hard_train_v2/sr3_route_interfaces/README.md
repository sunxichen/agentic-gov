# SR3 route interfaces (pre-probe)

These manifests are the A5 destination interfaces for the K=8 probe classifier.
They are intentionally empty until CUDA probe + merge_and_route_sr3.py runs.

- direct_rl_manifest.jsonl — success_count 2..6
- s1_recheck_queue.jsonl — success_count == 1 (pending K=16)
- curriculum_manifest.jsonl — success_count == 0
- canary_manifest.jsonl — success_count 7..8
- rejected_manifest.jsonl — join/classification rejects

Do not populate from generation alone. Final holdout is never written here.
