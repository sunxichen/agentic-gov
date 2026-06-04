"""B9 — Phase 3 exit-gate decision logic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class GateDecision:
    passed: bool
    fail_reasons: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "fail_reasons": self.fail_reasons,
            "warnings": self.warnings,
        }


def evaluate_phase3_exit_gate(
    l1_report: dict[str, Any],
    l2_report: dict[str, Any],
    l3_report: dict[str, Any],
) -> GateDecision:
    fail_reasons: list[str] = []
    warnings: list[str] = []

    l1_rate = float(l1_report.get("format_compliance_rate", 0.0))
    if l1_rate < 0.95:
        fail_reasons.append(f"L1 format_compliance_rate {l1_rate:.3f} < 0.950")

    next_action = l2_report.get("next_action_generation", {})
    action_acc = float(next_action.get("action_type_accuracy", 0.0))
    if action_acc < 0.85:
        fail_reasons.append(
            f"L2 next_action_generation.action_type_accuracy {action_acc:.3f} < 0.850"
        )

    scripted = l3_report.get("scripted_replay", {})
    strict_success = float(scripted.get("strict_success_rate", 0.0))
    hard_violation = float(scripted.get("hard_violation_rate", 1.0))
    if strict_success < 0.55:
        fail_reasons.append(f"L3 scripted_replay.strict_success_rate {strict_success:.3f} < 0.550")
    if hard_violation > 0.05:
        fail_reasons.append(f"L3 scripted_replay.hard_violation_rate {hard_violation:.3f} > 0.050")

    mock = l3_report.get("mock_llm_simulator")
    if isinstance(mock, dict):
        mock_success = float(mock.get("strict_success_rate", strict_success))
        if abs(mock_success - strict_success) > 0.15:
            warnings.append(
                "mock_llm_simulator.strict_success_rate differs from scripted_replay by >15pp"
            )

    subgroup = scripted.get("by_persona_subgroup")
    if isinstance(subgroup, dict) and subgroup:
        values = [_success_value(v) for v in subgroup.values()]
        best = max(values)
        for name, raw in subgroup.items():
            value = _success_value(raw)
            if best - value > 0.10:
                warnings.append(f"persona_subgroup {name} strict_success_rate drift >10pp")

    buckets = scripted.get("by_eval_bucket")
    if isinstance(buckets, dict):
        for name, raw in buckets.items():
            value = _success_value(raw)
            if value < 0.35:
                warnings.append(f"eval_bucket {name} strict_success_rate {value:.3f} < 0.350")

    return GateDecision(passed=not fail_reasons, fail_reasons=fail_reasons, warnings=warnings)


def _success_value(raw: Any) -> float:
    return float(raw.get("strict_success_rate", raw)) if isinstance(raw, dict) else float(raw)


def _read_json(path: str) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    return loaded


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 exit gate.")
    parser.add_argument("--l1-report", required=True)
    parser.add_argument("--l2-report", required=True)
    parser.add_argument("--l3-report", required=True)
    parser.add_argument("--out", default="phase3_exit_gate_report.json")
    args = parser.parse_args()

    decision = evaluate_phase3_exit_gate(
        _read_json(args.l1_report),
        _read_json(args.l2_report),
        _read_json(args.l3_report),
    )
    Path(args.out).write_text(
        json.dumps(decision.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(decision.to_dict(), ensure_ascii=False))
    return 0 if decision.passed else 2


if __name__ == "__main__":
    raise SystemExit(_cli())
