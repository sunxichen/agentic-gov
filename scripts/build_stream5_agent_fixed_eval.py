"""Build Stream⑤ Agent Fixed Eval for phase2 release.

Features:
- loads .env automatically
- uses production LLM opening mode (llm_required)
- supports resumable BuildProgress via --resume
- validates existing final artifact if already present
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import yaml

from agentic_gov.release import build_agent_fixed_eval_set, validate_agent_fixed_eval_split

STREAM1_FILES = (
    "agent_sft_main.jsonl",
    "agent_sft_contrast_pairs.jsonl",
    "agent_sft_naturalized_pairs.jsonl",
    "agent_sft_adversarial.jsonl",
)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--release-dir",
        type=Path,
        default=Path("phase2/releases/phase2_v1.0-rc4"),
    )
    p.add_argument("--target-count", type=int, default=1200)
    p.add_argument("--eval-version", default="v1")
    p.add_argument("--retry-attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument(
        "--force", action="store_true", help="Delete existing final artifact before rebuild"
    )
    p.add_argument("--status", action="store_true", help="Print current progress and exit")
    return p


def _progress_status(progress_dir: Path) -> dict[str, object]:
    progress_file = progress_dir / "progress.jsonl"
    if not progress_file.exists():
        return {"progress_file": str(progress_file), "exists": False, "completed": 0, "failed": 0}
    completed = 0
    failed = 0
    events = []
    for line in progress_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = row.get("event")
        if event:
            events.append(event)
        if row.get("status") == "ok" or row.get("value") is not None:
            completed += 1
        if row.get("status") == "failed" or row.get("error"):
            failed += 1
    return {
        "progress_file": str(progress_file),
        "exists": True,
        "completed_like_records": completed,
        "failed_like_records": failed,
        "last_events": events[-5:],
        "lines": sum(1 for _ in progress_file.open(encoding="utf-8")),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = Path.cwd()
    _load_dotenv(project_root / ".env")

    # Formal release artifact must use live LLM openings, not offline placeholders.
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "llm_required")
    # DeepSeek v4 thinking is slower and unnecessary for one-sentence openings.
    os.environ.setdefault("AGENTIC_GOV_OPENING_THINKING", "off")

    release_dir = args.release_dir
    out_file = release_dir / "stream5_agent_fixed_eval.jsonl"
    progress_dir = release_dir / ".build_stream5"
    train_files = [release_dir / "stream1" / name for name in STREAM1_FILES]

    if args.status:
        print(json.dumps(_progress_status(progress_dir), ensure_ascii=False, indent=2))
        if out_file.exists():
            print(
                f"final_artifact: {out_file} ({sum(1 for _ in out_file.open(encoding='utf-8'))} rows)"
            )
        return 0

    if args.force and out_file.exists():
        out_file.unlink()
        manifest = out_file.with_suffix(".manifest.yaml")
        if manifest.exists():
            manifest.unlink()

    if out_file.exists():
        validate_agent_fixed_eval_split(train_files=train_files, eval_file=out_file)
        print(f"Stream5 already exists and validates: {out_file}")
        print(json.dumps(_progress_status(progress_dir), ensure_ascii=False, indent=2))
        return 0

    manifest = build_agent_fixed_eval_set(
        out_file=out_file,
        train_files=train_files,
        target_count=args.target_count,
        eval_version=args.eval_version,
        dry_run=False,
        resume_work_dir=progress_dir,
        resume=args.resume,
        retry_attempts=args.retry_attempts,
    )
    print(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
    print(json.dumps(_progress_status(progress_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
