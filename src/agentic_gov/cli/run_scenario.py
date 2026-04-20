"""Manual scenario runner: load a CanonicalTask and execute a scripted call chain.

Usage:
    uv run python -m agentic_gov.cli.run_scenario \
        tests/fixtures/tasks/hf_balance_happy.json \
        --calls path/to/calls.json

`calls.json` is a JSON list of {"tool_name": str, "args": {...}} objects.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_gov.task_loader import build_sandbox, load_task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a scripted scenario against the sandbox.")
    parser.add_argument("task_path", help="Path to a CanonicalTask JSON fixture.")
    parser.add_argument(
        "--calls",
        required=True,
        help="Path to a JSON list of {tool_name, args} objects executed in order.",
    )
    args = parser.parse_args(argv)

    task = load_task(args.task_path)
    sandbox = build_sandbox(task)
    calls = json.loads(Path(args.calls).read_text(encoding="utf-8"))

    for i, call in enumerate(calls):
        result = sandbox.execute(call["tool_name"], call.get("args", {}))
        payload = result.model_dump(exclude_none=True)
        print(f"[{i}] {call['tool_name']} -> {json.dumps(payload, ensure_ascii=False)}")

    final_state = sandbox.finalize()
    print("final_state: " + json.dumps(final_state.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
