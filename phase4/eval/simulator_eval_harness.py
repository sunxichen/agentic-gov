"""Phase 4 simulator SFT evaluation harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase4.eval.phase4_exit_gate import evaluate_phase4_exit_gate


@dataclass(slots=True)
class SimulatorEvalConfig:
    model_name_or_path: str
    lora_path: str | None = None
    agent_model_path: str = ""
    agent_lora_path: str = ""
    stream4_tasks_path: str = "phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl"
    output_dir: str = "phase4/eval_result"
    max_turns: int = 15
    persona_judge_model: str = "deepseek-v4-flash"
    persona_sample_turns: int = 3


def aggregate_simulator_eval_report(
    *,
    rpcr_report: dict[str, Any],
    instruction_report: dict[str, Any],
    persona_report: dict[str, Any],
    termination_report: dict[str, Any],
) -> dict[str, Any]:
    """Merge S2-S5 reports and run Phase 4 gate logic."""

    metrics = {
        "instruction_following_rate": float(
            instruction_report.get("instruction_following_rate", 0.0)
        ),
        "rpcr_leak_free_rate": float(rpcr_report.get("rpcr_leak_free_rate", 0.0)),
        "persona_consistency_rate": float(persona_report.get("persona_consistency_rate", 0.0)),
        "premature_termination_rate": float(
            termination_report.get("premature_termination_rate", 1.0)
        ),
        "topic_drift_rate": float(termination_report.get("topic_drift_rate", 1.0)),
    }
    breakdown = {
        "rpcr_by_phase": rpcr_report.get("by_phase", {}),
        "persona_by_subgroup": persona_report.get("by_subgroup", {}),
        "instruction_by_task_type": instruction_report.get("by_task_type", {}),
        "termination_by_task_type": termination_report.get("by_task_type", {}),
    }
    decision = evaluate_phase4_exit_gate({"metrics": metrics, "breakdown": breakdown})
    return {
        "passed": decision.passed,
        "metrics": metrics,
        "breakdown": breakdown,
        "fail_reasons": decision.fail_reasons,
        "warnings": decision.warnings,
        "components": {
            "rpcr": _strip_heavy(rpcr_report),
            "instruction_following": _strip_heavy(instruction_report),
            "persona_consistency": _strip_heavy(persona_report),
            "termination_drift": _strip_heavy(termination_report),
        },
    }


def write_eval_report(report: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "phase4_simulator_eval_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gate_path = out / "phase4_exit_gate_report.json"
    gate_payload = {
        "passed": report.get("passed", False),
        "fail_reasons": report.get("fail_reasons", []),
        "warnings": report.get("warnings", []),
        "metrics": report.get("metrics", {}),
    }
    gate_path.write_text(
        json.dumps(gate_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _strip_heavy(report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if key not in {"reports", "judgments"}}


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate Phase 4 simulator SFT evaluation component reports."
    )
    parser.add_argument("--rpcr-report", required=True)
    parser.add_argument("--instruction-report", required=True)
    parser.add_argument("--persona-report", required=True)
    parser.add_argument("--termination-report", required=True)
    parser.add_argument("--out-dir", default="phase4/eval_result")
    args = parser.parse_args()

    report = aggregate_simulator_eval_report(
        rpcr_report=_read_json(args.rpcr_report),
        instruction_report=_read_json(args.instruction_report),
        persona_report=_read_json(args.persona_report),
        termination_report=_read_json(args.termination_report),
    )
    write_eval_report(report, args.out_dir)
    print(
        json.dumps(
            {"passed": report["passed"], "metrics": report["metrics"]},
            ensure_ascii=False,
        )
    )
    return 0 if report["passed"] else 2


def _read_json(path: str) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"report must be JSON object: {path}")
    return loaded


if __name__ == "__main__":
    raise SystemExit(_cli())
