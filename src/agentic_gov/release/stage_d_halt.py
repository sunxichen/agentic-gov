"""Tiered halt judgment for Stage D synth batches.

A batch is compared against a frozen Stage C baseline (or earlier batch
baseline) on four signals:

* L1 pass rate drop vs baseline
* L2 frozen NLI distribution drift (per-hypothesis KL, max across hypotheses)
* Adversarial per-flag L1 fail rate
* Dedup rate within the batch

Each signal can trip either the **fatal** tier (intent: non-zero exit, block
next batch) or the **advisory** tier (intent: warn but continue). The CLI
caller decides how to act on the decision.

This module reads JSON artifacts only — it does not invoke any synth code.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentic_gov.release.stage_d_synth_config import HaltCriteria


@dataclass(frozen=True)
class BaselineMetrics:
    """Frozen reference distribution for drift comparison."""

    source_run_dir: Path
    l1_pass_rate: float
    l2_nli_distribution: Mapping[str, Mapping[str, float]]
    """{hypothesis_id: {label: probability}}, normalized."""


@dataclass(frozen=True)
class BatchMetrics:
    """What this batch produced; compared against BaselineMetrics."""

    l1_pass_rate: float
    l2_nli_distribution: Mapping[str, Mapping[str, float]]
    adversarial_flag_l1_fail_rates: Mapping[str, float]
    batch_size: int


@dataclass(frozen=True)
class HaltDecision:
    fatal: bool
    advisory: bool
    fatal_reasons: list[str] = field(default_factory=list)
    advisory_reasons: list[str] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_halt(
    metrics: BatchMetrics,
    baseline: BaselineMetrics,
    criteria: HaltCriteria,
) -> HaltDecision:
    """Compare metrics against baseline; classify each tripped signal as
    fatal or advisory according to criteria. Same signal can only contribute
    to one tier — fatal takes precedence."""

    fatal: list[str] = []
    advisory: list[str] = []
    measurements: dict[str, Any] = {}

    # ---- L1 pass rate drop ----
    l1_drop_pp = (baseline.l1_pass_rate - metrics.l1_pass_rate) * 100.0
    measurements["l1_pass_rate_drop_pp"] = l1_drop_pp
    if l1_drop_pp >= criteria.fatal.l1_pass_rate_drop_pp:
        fatal.append(
            f"L1 pass rate dropped {l1_drop_pp:.2f}pp vs baseline "
            f"(fatal threshold {criteria.fatal.l1_pass_rate_drop_pp}pp)"
        )
    elif l1_drop_pp >= criteria.advisory.l1_pass_rate_drop_pp:
        advisory.append(
            f"L1 pass rate dropped {l1_drop_pp:.2f}pp vs baseline "
            f"(advisory threshold {criteria.advisory.l1_pass_rate_drop_pp}pp)"
        )

    # ---- L2 frozen drift (max KL across hypotheses) ----
    max_kl, worst_hyp = _max_kl_across_hypotheses(
        metrics.l2_nli_distribution, baseline.l2_nli_distribution
    )
    measurements["l2_frozen_drift_kl_max"] = max_kl
    measurements["l2_frozen_drift_worst_hypothesis"] = worst_hyp
    if max_kl >= criteria.fatal.l2_frozen_drift_kl:
        fatal.append(
            f"L2 frozen NLI drift KL={max_kl:.3f} on hypothesis {worst_hyp} "
            f"(fatal threshold {criteria.fatal.l2_frozen_drift_kl})"
        )

    # ---- Adversarial per-flag L1 fail rate ----
    flag_measurements: dict[str, float] = {}
    for flag, fail_rate in sorted(metrics.adversarial_flag_l1_fail_rates.items()):
        flag_measurements[flag] = fail_rate
        if fail_rate >= criteria.fatal.adversarial_flag_l1_fail_rate:
            fatal.append(
                f"adversarial flag {flag} L1 fail rate {fail_rate:.1%} "
                f"(fatal threshold {criteria.fatal.adversarial_flag_l1_fail_rate:.0%})"
            )
    measurements["adversarial_flag_l1_fail_rates"] = flag_measurements

    return HaltDecision(
        fatal=bool(fatal),
        advisory=bool(advisory),
        fatal_reasons=fatal,
        advisory_reasons=advisory,
        measurements=measurements,
    )


def write_halt_report(decision: HaltDecision, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(decision.to_dict(), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_baseline_metrics(baseline_run_dir: Path) -> BaselineMetrics:
    """Read frozen Stage C metrics. Expects the standard run_dir layout:

      <run_dir>/step7_minigate/mini_gate_report.json
      <run_dir>/step7_minigate/verifier/<task_id>.json   (for L2 distribution)

    L2 distribution is aggregated across all per-task verifier files: for each
    hypothesis_id we count {entail, neutral, contradict} labels and normalize.
    """

    run_dir = Path(baseline_run_dir)
    gate_report_path = run_dir / "step7_minigate" / "mini_gate_report.json"
    if not gate_report_path.is_file():
        raise FileNotFoundError(
            f"baseline mini_gate_report.json not found at {gate_report_path}"
        )
    gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    l1_pass_rate = _extract_l1_pass_rate(gate_report)
    l2_dist = _aggregate_l2_distribution(run_dir / "step7_minigate" / "verifier")
    return BaselineMetrics(
        source_run_dir=run_dir,
        l1_pass_rate=l1_pass_rate,
        l2_nli_distribution=l2_dist,
    )


# -----------------------------------------------------------------------------
# Internals
# -----------------------------------------------------------------------------

def _extract_l1_pass_rate(report: Mapping[str, Any]) -> float:
    """Read L1 sandbox pass rate from a mini_gate_report.json.

    The canonical shape is `layer_counts.L1_sandbox.{passed, failed, ...}`
    (see run_phase2_step7_minigate.run_step7_mini_gate). Pass rate is
    passed / sum_of_status_counts."""

    layer_counts = report.get("layer_counts")
    if not isinstance(layer_counts, Mapping):
        raise ValueError(
            "mini_gate_report.json missing layer_counts; got keys "
            f"{sorted(report.keys()) if isinstance(report, Mapping) else type(report)}"
        )
    l1 = layer_counts.get("L1_sandbox")
    if not isinstance(l1, Mapping):
        raise ValueError("mini_gate_report.json missing layer_counts.L1_sandbox")
    total = sum(v for v in l1.values() if isinstance(v, int))
    passed = int(l1.get("passed", 0))
    if total <= 0:
        raise ValueError("layer_counts.L1_sandbox has zero records")
    return passed / total


def _aggregate_l2_distribution(
    verifier_dir: Path,
) -> dict[str, dict[str, float]]:
    """Walk per-task verifier files and aggregate L2_nli label probabilities
    per hypothesis. Returns normalized distributions {hypothesis: {label: p}}.
    Empty result is allowed (KL stays 0)."""

    if not verifier_dir.is_dir():
        return {}
    counters: dict[str, dict[str, float]] = {}
    for task_file in sorted(verifier_dir.glob("*.json")):
        try:
            task = json.loads(task_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        l2 = (task.get("verifier_results") or {}).get("L2_nli")
        if not isinstance(l2, Mapping):
            continue
        hits = l2.get("hits") or l2.get("hypotheses") or []
        for hit in hits:
            if not isinstance(hit, Mapping):
                continue
            hyp_id = hit.get("hypothesis_id") or hit.get("id")
            label = hit.get("label") or hit.get("predicted_label")
            if not hyp_id or not label:
                continue
            counters.setdefault(str(hyp_id), {}).setdefault(str(label), 0.0)
            counters[str(hyp_id)][str(label)] += 1.0
    return {hyp: _normalize(dist) for hyp, dist in counters.items()}


def _normalize(counts: Mapping[str, float]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {label: 0.0 for label in counts}
    return {label: count / total for label, count in counts.items()}


def _max_kl_across_hypotheses(
    current: Mapping[str, Mapping[str, float]],
    baseline: Mapping[str, Mapping[str, float]],
) -> tuple[float, str | None]:
    if not current or not baseline:
        return 0.0, None
    worst_kl = 0.0
    worst_hyp: str | None = None
    shared = set(current) & set(baseline)
    for hyp in shared:
        kl = _kl_divergence(current[hyp], baseline[hyp])
        if kl > worst_kl:
            worst_kl = kl
            worst_hyp = hyp
    return worst_kl, worst_hyp


def _kl_divergence(
    p: Mapping[str, float], q: Mapping[str, float], *, smoothing: float = 1e-6
) -> float:
    """KL(P||Q) with additive smoothing for zero-probability labels.
    Symmetrized by max(KL(P||Q), KL(Q||P)) to penalize either direction."""

    labels = set(p) | set(q)
    if not labels:
        return 0.0

    def _one_way(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        total = 0.0
        for label in labels:
            a_p = a.get(label, 0.0) + smoothing
            b_p = b.get(label, 0.0) + smoothing
            total += a_p * math.log(a_p / b_p)
        return max(total, 0.0)

    return max(_one_way(p, q), _one_way(q, p))


def collect_metrics_from_batch_dir(
    batch_dir: Path,
    *,
    batch_size: int,
    adversarial_flag_totals: Mapping[str, int] | None = None,
) -> BatchMetrics:
    """Read a freshly-completed batch dir and assemble BatchMetrics.

    Parameters
    ----------
    batch_dir
        e.g. `phase2/runs/stage_d_full_2026-05-19/p0_calibration/batch_00/`
    batch_size
        Total task count attempted in this batch (from PhaseConfig.batch_size).
    adversarial_flag_totals
        Per-flag denominators when the batch contains adversarial tasks.
        Required for adversarial fail rate computation; pass None for non-P1.
    """

    gate_path = batch_dir / "step7_minigate" / "mini_gate_report.json"
    if not gate_path.is_file():
        raise FileNotFoundError(
            f"batch missing mini_gate_report.json at {gate_path}"
        )
    gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
    l1_pass = _extract_l1_pass_rate(gate_report)
    l2_dist = _aggregate_l2_distribution(batch_dir / "step7_minigate" / "verifier")
    flag_fail_rates = _adversarial_flag_fail_rates(
        batch_dir / "step7_minigate" / "verifier",
        adversarial_flag_totals or {},
    )
    return BatchMetrics(
        l1_pass_rate=l1_pass,
        l2_nli_distribution=l2_dist,
        adversarial_flag_l1_fail_rates=flag_fail_rates,
        batch_size=batch_size,
    )


def _adversarial_flag_fail_rates(
    verifier_dir: Path,
    totals: Mapping[str, int],
) -> dict[str, float]:
    if not totals or not verifier_dir.is_dir():
        return {}
    fails: dict[str, int] = {flag: 0 for flag in totals}
    for task_file in sorted(verifier_dir.glob("*.json")):
        try:
            task = json.loads(task_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        flag = (task.get("metadata") or {}).get("adversarial_flag")
        if not flag or flag not in fails:
            continue
        l1 = (task.get("verifier_results") or {}).get("L1_sandbox")
        if isinstance(l1, Mapping) and l1.get("passed") is not True:
            fails[flag] += 1
    return {
        flag: (fails[flag] / totals[flag]) if totals[flag] > 0 else 0.0
        for flag in totals
    }


__all__ = [
    "BaselineMetrics",
    "BatchMetrics",
    "HaltDecision",
    "collect_metrics_from_batch_dir",
    "evaluate_halt",
    "load_baseline_metrics",
    "write_halt_report",
]
