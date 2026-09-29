# Per-arm evidence index

| arm | path | role |
|---|---|---|
| corrected replay OFF | `arms/correct_replay_off/` | floor off; target max 18.4 |
| corrected replay ON N=2560 | `arms/correct_replay_on_n2560/` | **accepted**; target max 1.59 |
| corrected replay ON N=4096 | `arms/correct_replay_on_n4096/` | **rejected attempt**; controls suppressed |

Tracked compact evidence per arm contains `pack_map.jsonl`,
`phase6_grad_norm_batch_joined.jsonl`, and `joined_summary.json`. Raw launcher
streams remain local and are excluded by `.gitignore`; original remote hashes
are retained in `source_remote_hashes.sha256`.

Earlier N=512 and N=2048 candidate attempts remain in the remote run and local
ignored run mirror. Their compact outcomes are recorded in
`exact_commands.md`.
