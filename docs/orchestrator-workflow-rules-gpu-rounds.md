# Orchestrator Workflow Rules for GPU Rounds

Status: active. Applies to every future GPU round in this repository (Plan 030 P3 remainder,
Bridge-32, GRPO C20/C25, replays, and anything after). Owner-approved 2026-07-31.

This is a set of standing rules for how the orchestrator drives billed GPU work. It is not a
retrospective; the evidence behind each rule lives in
`phase6/artifacts/plan030_p3_gpua_runtime_environment_findings/`.

## Rule 1 — Keep the exploration loop and the measurement loop separate

Environment exploration and scientific measurement have opposite economics. Exploration faces
unknown unknowns, expects repeated failure, and each iteration should cost seconds. Measurement
has a known contract, must be immutable and auditable, and can afford minutes per iteration.

Never debug an environment inside the measurement loop. Before entering an unfamiliar code path
(a new trainer, a new backend, a new rollout loop), run a throwaway micro-run of the full stack
with no receipt, no commit requirement, and a disposable run root: load the real weights, take
one optimizer step on a couple of rows, start the real inference engine with the real adapter
rank, produce one episode, and assert the environment facts (tool availability, resource limits,
offline flags, worker start method, engine caps).

Corollary — **batch the unknowns**. Do not launch, hit one error, fix it, and launch again. On
first contact with a stack, enumerate everything statically decidable in one pass on the host:
importability, API shapes (class vs `TypedDict`), engine default caps, system limits, tools on
`PATH`, offline flags. Fix the whole set together. One fact per GPU launch is a pathology.

## Rule 2 — Receipts bind executed content, not a commit pointer

A commit pointer describes what is in git, not what ran. The moment code reaches the host by any
path other than a clean checkout, the commit field becomes decorative and the only escape is a
blanket bypass that verifies nothing.

Bind a per-file digest manifest of the declared executed module set instead. It is strictly
stronger than a commit pointer, it is cheap to regenerate, and it survives fast paths. Keep the
commit as provenance metadata. Preflight and drivers must report which authority was used —
manifest, clean git, or unverified — and never let "unverified" pass silently.

Consequence for the workflow: **commit is a publishing act, not a debugging prerequisite.** A
one-line environment fix during a debugging session means resync plus manifest regeneration, not
a new commit, a new packet hash, a new receipt hash, and a new run root. Commit once when the
session's findings are settled.

## Rule 3 — Pin constraints, not incidental values

Never pin, inside an immutable artifact, a value that changes on every retry for reasons
unrelated to the measurement. Pin the constraint the value must satisfy.

Concretely: pin a run-root prefix plus an emptiness requirement and let the launcher derive the
leaf deterministically from the receipt hash and timestamp. Pinning a full absolute run root
forces a receipt re-signature per retry and buys nothing.

Apply the same test to any new receipt field before adding it: if a legitimate retry changes this
value, it is a constraint, not a pin.

## Rule 4 — Treat GPU power as a managed window

Billing runs on wall clock, not on utilisation. The orchestrator decides when the host is on, and
that decision is separate from whether the pipeline is ready.

- Complete all CPU-side work before power-on: receipt preparation, reviews, provenance manifests,
  documentation, test runs.
- Power on only when the next action can consume compute continuously.
- If a stop requires a non-trivial CPU-side fix, power down, fix, then power back up.
- Never let a large transfer or a review cycle run against a powered, idle GPU. Move immutable
  bulk data to a content-addressed cache on the host once, and sync only code thereafter.

## Rule 5 — Gate ordering follows cost, and budgets are gates

Evaluate everything statically decidable before loading a single weight: adapter rank against
engine caps, file-descriptor limits, required binaries on `PATH`, offline flags, worker start
method. A gate that only fires after a multi-gigabyte load is a gate in the wrong place.

Resource budgets belong in preflight as computed gates, not as post-hoc discoveries. Calibrate
throughput on a small sample, project the full run against the wall-clock cap, and refuse to
launch when the projection does not fit.

## Rule 6 — Comparability is asserted mechanically, not trusted

When two arms are compared, every serving and sampling parameter must be asserted equal field by
field, with only the intended difference allowed to vary. A confound that a human notices by
reading configuration is a confound the pipeline should have refused.

Record semantic changes explicitly when they are adopted deliberately — batching that changes
sampling, a seeding mechanism change, a change in served artifact form. A change that is
defensible when written down is indefensible when discovered later in a diff.

## Rule 7 — Frozen-artifact rebuilds are pure functions of pins

A rebuild of a frozen artifact must be a pure function of pinned constants and frozen inputs.
Never embed a live measurement (working-tree file digest, live policy identity, host path) into
bytes that `verify` recomputes for byte-identity. The moment the environment moves, the frozen
artifact becomes silently unreproducible. Present-day checks that accept original pins or
accepted amendment generations belong in a separate explicit gate, not in the rebuilt payload.

## Rule 8 — Long runs are observable and resumable

Persist per-unit results incrementally and maintain a progress signal. If progress is only
visible when a large batch completes, the run cannot be monitored, its throughput cannot be
measured, and a failure forces a full restart instead of a resume.

## Rule 9 — Worker orchestration hygiene

- After dispatching to a worker, confirm its state actually changed. A prompt sent into a
  scrollback or overlay view is silently discarded.
- Wait on agent state transitions, never on fixed sleeps.
- Teardown is verified, not assumed: `pkill` can leave orphaned engine processes holding GPU
  memory. The judgement of a clean teardown is an empty compute-apps list.
- Give each worker a self-contained brief, and when several workers touch the same tree, hand
  each an explicit file-avoidance list.

## Rule 14 — Commit immediately publishes to remote

Every authorized commit must be followed immediately by `git push` to the corresponding remote
branch before any further implementation, worker dispatch, provider call, CUDA action, or context
switch. The post-commit sequence is fixed:

1. capture the commit SHA;
2. push the exact branch;
3. verify the remote ref with `git ls-remote`;
4. record the local/remote SHA in the handoff or board.

If push fails, stop work and preserve the local commit plus a recovery pointer; do not create
additional commits or start compute until the remote ref is confirmed. This rule does not
implicitly authorize commit or push: the existing scope-specific owner gate is still required.

## Rule 15 — Episode-path smoke inside the measurement loop; reviews must exercise runtime paths

P5-T3b learnability probe (2026-08-11) hit **six consecutive episode-path blockers (B1–B6)** in
one launch chain: a `RewardConfig` field that never existed at runtime, a missing runner
signature, a missing import, a missing tools argument, a JSONL-vs-single-array format mismatch,
plus a dual-worker CUDA init failure. Every one was a code path that static review had never
exercised (preflight passed, then the episode layer died). Two consequences:

1. **Smoke before spend**: before a full campaign on a proven-adjacent stack, run a sub-batch
   (≤8 episodes per shard) and verify pairs are actually written (non-reject) — not just that
   engines boot. The smoke in this round caught the import bug before 14,400 episodes burned.
2. **Reviews must execute the episode path**: a review that only reads preflight/CLI wiring will
   miss constructor-argument and format-contract bugs that only appear when one episode is run.
   Require the reviewer (or orchestrator) to run one real episode through the full chain
   (agent → simulator → judge → pair write → merge → analyze) on CPU or 0-episode GPU smoke,
   and to diff the emitted artifact shape against the analyzer's expected input contract.
