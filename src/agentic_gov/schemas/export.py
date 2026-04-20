"""Export Pydantic v1.0 JSON Schemas to `docs/schemas/`.

Run as a module:

    uv run python -m agentic_gov.schemas.export

Downstream phases (teacher-model prompt construction, CI lints) can rely
on the files written by this script.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from agentic_gov.schemas.api_spec import ApiSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory

# docs/schemas/ lives next to src/ in the repo root.
_DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "schemas"

_EXPORTS: dict[str, type[BaseModel]] = {
    "task.v1.json": CanonicalTask,
    "policy.v1.json": PolicyCard,
    "api_spec.v1.json": ApiSpec,
    "sandbox_result.v1.json": SandboxResult,
    "db_snapshot.v1.json": DbSnapshot,
    "trajectory.v1.json": Trajectory,
}


def export(out_dir: Path = _DEFAULT_OUT) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, model in _EXPORTS.items():
        path = out_dir / filename
        schema = model.model_json_schema()
        path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    for path in export():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
