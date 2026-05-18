# Phase 2 Run Artifacts

Use this directory for Phase 2 full synthesis runs and intermediate artifacts.

Recommended layout:

```text
phase2/runs/
  stage_d_full_<date>/
  stage_d_retry_<date>/
  stage_d_preflight_<date>/
```

Everything under this directory is git-ignored by default, except this README
and the local `.gitignore`.

Do not put long-running synthesis outputs under `docs/thoughts/`; keep that
directory for notes and short diagnostic artifacts.
