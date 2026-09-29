# P5-T4 W4 — per-episode persist + resume (Rule 8) — report

```
STATUS: DONE
PYTEST: 37 passed
CHUNK64: deleted
OVERWRITE_REFUSE: deleted
CONCURRENCY: unchanged (LOOK_EPISODE_CONCURRENCY still env/default 8)
HOST_720: in-flight pid is NOT updated by this worktree
```

Worktree: `/Users/sunxichen/.grok/worktrees/projects-agentic-gov/subagent-019ffb40-b79f-7150-b953-a94560176db9`

Copied live parent files first, then implemented per-episode JSONL persist, append-only resume, and an atomic progress file. No SSH, CUDA, host-process, freeze, monitor, look_serve, launcher, E1/E2/T5, commit, or push.

## 1. Files changed

- `phase6/plan030_p5_t4_phase_look.py` — `run_arm` persist/resume + progress; `TwoProcessLookBackend.run_many(..., on_episode=)`
- `phase6/plan030_p5_t4_look_live.py` — `LiveLookRuntime.run_many` / `_arun_many` call `on_episode` as each task completes, before `asyncio.gather` returns
- `tests/unit/test_plan030_p5_t4_phase_look.py` — persist/resume tests (existing seed / pair / invalid-not-scored / launcher / no-trainer tests kept)
- `phase6/handoff/p5_t4_w4_look_persist_report.md` — this report

`tests/unit/test_plan030_p5_t4_look_live.py` was not in the parent tree and was not created. Live callback is covered by a fake `run_many` backend plus a source-level check that does not import vLLM.

## 2. Test command and result

```
python -m pytest tests/unit/test_plan030_p5_t4_phase_look.py -q
# 37 passed in 2.13s
```

The look_live test file does not exist here, so it was not passed to pytest.

New coverage (brief §4):

1. Crash on episode N → jsonl + progress already show N-1
2. Resume after a 2/4 crash → backend called only for the remaining 2; 4 unique ids, no duplicates
3. Invalid ledger row counts as complete; resume does not rerun that id
4. Fake `run_many` + `on_episode`: later-queued finishes first → jsonl first line is that id, not schedule[0]
5. Full ledger rerun: backend 0 calls, `start()` not invoked, no overwrite error
6. Truncated last line dropped and that id rerun
7. Extra fail-closed: corrupt middle line; same `episode_id` in raw+invalid
8. `LiveLookRuntime._arun_many` source calls `on_episode` before `gather`; `chunk = 64` gone

## 3. Persist semantics

- One finished episode → one JSONL line → `flush` + `os.fsync`.
- Valid → `out_dir/raw_episodes/arm_<arm>_episodes.jsonl`
- Invalid → `out_dir/invalid/arm_<arm>_invalid.jsonl` (still never scored 0)
- Live path: `run_arm` passes `on_episode=persist_one` into `run_many`. `_arun_many` invokes the callback inside the per-task coroutine after `_arun` returns, still before `gather` returns. First-finished writes first.
- Sequential backends without `run_many` still `run_episode` + persist immediately.
- The chunk=64 “run a batch, then write” barrier is gone. Concurrency is not forced to 1.

## 4. Resume semantics

- The old `raw_path.exists() → refuse overwrite` gate is gone.
- Startup scans **both** ledgers. Completed `episode_id`s are skipped. Files are append-only.
- Duplicate `episode_id` inside one file, or the same id in raw **and** invalid → fail-closed.
- Truncated **last** line (crash mid-write) → truncate that line, do not treat the id as done, rerun it.
- Corrupt **middle** line → fail-closed.
- `remaining==0` → do **not** call `backend.start()` (no live engines), return summary with `resumed_from` / `skipped` / `progress_file`.
- Second `run_arm` on the same `out_dir` + schedule only sends leftover rows to the backend; each `episode_id` ends as exactly one line.

## 5. Progress file

Atomic `tmp` + `os.replace` on every successful persist (and once after the ledger scan):

`out_dir/arm_<arm>.progress.json`

Fields: `arm`, `scheduled`, `done`, `valid`, `invalid`, `remaining`, `resumed_from`, `last_episode_id`, `updated_at` (UTC `YYYY-MM-DDTHH:MM:SSZ`).

`run_arm` return dict now also includes `resumed_from`, `skipped`, `progress_file`.

## 6. Known limitation

The in-flight host ckpt720 look (pid 8944 / the 720 process already running `asyncio.gather` over the full arm) **will not pick this up**. It is still the old “write after gather” binary. Progress / resume only apply after that process exits (or is allowed to finish) and a **new** launch uses this worktree. This lane did not kill, resume, or relaunch that process.
