# PLAN030 P2 Corrected Probe — Owner-Gated CUDA Packet

**Status:** CPU-ready packet only. No model, simulator, CUDA, provider, or training execution is authorized by this packet.

## Frozen scope

- Exactly 32 selected tasks × K8 = **256 episodes**.
- 24 `diagnostic_fwr` tasks and 8 `escalate_anchor` tasks.
- The two R2 proactive simulator-leak tasks (`sr6s2min_008`, `sr6s2min_014`) are quarantined third-party rows and have zero selected intersection.
- R2 audit pin: `57a5297f17e895c5623dfbccdf6fb3499eb8239dbf3a1ca61d885f21b058b30e`.
- Corrective owner decision pin: `f190342f85ed1704de0daf18e825911d57be39004bc9ea5efb8335978ff8b508`.
- Runtime is the P1-proven lazy C15 + frozen simulator seam, opened only after all gates.

## Required owner inputs

1. A canonical owner receipt created from `owner_receipt_template.json`, with `status=OWNER_APPROVED`, `owner_compute_approved=true`, exact clean full commit, run root, packet/freeze/schedule/policy hashes, C15 tokenizer/chat-template identity, simulator identities, and fixed interpreter identity.
2. Two idle RTX 4090-class GPUs, or the exact owner-approved equivalent recorded in that receipt.
3. A new empty run root. Existing evidence is resumable only when every canonical record has the exact execution identity; no overwrite/mixed resume is permitted.

## Absolute limits

- External provider budget: 0; provider fallback: 0.
- 256 episode ceiling. No training, gradient, generation, or downstream launch.
- Check for zero residual GPU compute processes before loading and after release.
- Retain each full structured trajectory, tool calls/results, actual final-state identity, official Reward-v3 dump/components/diagnostics, and prompt reconstruction inputs.

## Result interpretation

Run D-P2-4 only after all 256 canonical records exist. It may emit branch eligibility or non-eligibility for owner review. `downstream_authorization` remains `false` in all cases. The FWR diagnostic threshold remains at least 6 of 24 FWR tasks with per-task 2–6/8 strict-success counts.
