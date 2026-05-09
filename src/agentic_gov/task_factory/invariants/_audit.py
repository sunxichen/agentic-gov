"""PR-CFI-2: PlanCoverageAuditWriter — metrics sink for the invariant registry.

Writes to the ``cross_field_audit`` sub-section of ``plan_coverage.json``.
Each method is designed to be called from ``apply_invariants`` in _base.py.

The writer is intentionally lightweight: it accumulates counters in-memory
and the caller is responsible for flushing to disk (via ``flush()``).  This
keeps it testable without filesystem dependencies.

Output JSON shape (see §5 Task 6 spec):

    "cross_field_audit": {
      "invariant_trigger_histogram": {
        "<name>": {
          "triggered": <int>,
          "repaired": <int>,
          "promoted": <int>,
          "dropped_resample": <int>
        }, ...
      },
      "soft_tag_quota": {
        "<name>": {
          "triggered": <int>,
          "actual_pct": <float>,
          "target_max_pct": <float | null>,
          "status": "ok" | "exceeded" | "unbounded"
        }, ...
      },
      "budget_drop_count": <int>,
      "repair_vs_resample_ratio": <float | null>,
      "skew_alerts": [<str>, ...],
      "audit_indicators": {"A-1": {}, "A-2": {}, "A-3": {}, "A-4": {}, "A-5": {}}
    }

The ``repair_vs_resample_ratio`` is:
    total_repairs / (total_repairs + total_resample_required)
and is ``null`` when no hard violations occurred.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class PlanCoverageAuditWriter:
    """Accumulates cross-field audit metrics for a single synthesis batch.

    Parameters
    ----------
    output_path:
        Optional path to a JSON file where ``flush()`` will write the
        ``cross_field_audit`` block.  If ``None``, metrics are only
        kept in memory (useful for unit tests).
    skew_alert_thresholds:
        Mapping of quota_owner → max fraction before a skew alert is
        emitted.  Defaults to an empty dict (no alerts).
    """

    def __init__(
        self,
        output_path: Path | str | None = None,
        skew_alert_thresholds: dict[str, float] | None = None,
    ) -> None:
        self._output_path = Path(output_path) if output_path is not None else None
        self._thresholds = skew_alert_thresholds or {}

        # invariant_trigger_histogram counters
        self._triggered: dict[str, int] = defaultdict(int)
        self._repaired: dict[str, int] = defaultdict(int)
        self._promoted: dict[str, int] = defaultdict(int)
        self._dropped_resample: dict[str, int] = defaultdict(int)

        # soft-tag counters
        self._soft_tags: dict[str, int] = defaultdict(int)
        self._soft_tag_targets: dict[str, float] = {}
        self._quota_total_valid: int | None = None

        # budget drops
        self._budget_drops: int = 0

        # totals for ratio calculation
        self._total_repairs: int = 0
        self._total_resample_required: int = 0

        # ok counter
        self._total_ok: int = 0
        self._total_attempt_sum: int = 0

        # collected skew alerts
        self._skew_alerts: list[str] = []

    # ------------------------------------------------------------------
    # Recording methods called from apply_invariants
    # ------------------------------------------------------------------

    def record_repair(self, invariant_name: str) -> None:
        """Record that ``invariant_name`` triggered and was repaired."""
        self._triggered[invariant_name] += 1
        self._repaired[invariant_name] += 1
        self._total_repairs += 1

    def record_promote(self, invariant_name: str) -> None:
        """Record that ``invariant_name`` triggered and was promoted."""
        self._triggered[invariant_name] += 1
        self._promoted[invariant_name] += 1

    def record_resample_required(self, draft: Any, violations: list[Any]) -> None:
        """Record that violations caused a resample-required outcome."""
        for v in violations:
            self._triggered[v.name] += 1
            self._dropped_resample[v.name] += 1
        self._total_resample_required += 1

    def record_budget_drop(self, draft: Any, violations: list[Any]) -> None:
        """Record budget-tier violations (Phase-1 sampler bugs)."""
        for v in violations:
            self._triggered[v.name] += 1
        self._budget_drops += 1

    def record_soft_tag(
        self, invariant_name: str, *, target_max_pct: float | None = None
    ) -> None:
        """Record that a SOFT invariant tagged the draft."""
        self._triggered[invariant_name] += 1
        self._soft_tags[invariant_name] += 1
        if target_max_pct is not None:
            self._soft_tag_targets[invariant_name] = target_max_pct

    def record_ok(self, draft: Any, attempt: int, trace: list[Any]) -> None:
        """Record a successful (OK / REPAIRED / PROMOTED) outcome."""
        self._total_ok += 1
        self._total_attempt_sum += attempt + 1

    # ------------------------------------------------------------------
    # Names used in the implementation plan pseudocode
    # ------------------------------------------------------------------

    def write_resample_required(self, draft: Any, violations: list[Any]) -> None:
        self.record_resample_required(draft, violations)

    def write_budget_violation(self, draft: Any, violations: list[Any]) -> None:
        self.record_budget_drop(draft, violations)

    def write_soft_tags(self, draft: Any, violations: list[Any]) -> None:
        for violation in violations:
            self.record_soft_tag(violation.name)

    def write_success(self, draft: Any, attempt: int, trace: list[Any]) -> None:
        self.record_ok(draft, attempt, trace)

    # ------------------------------------------------------------------
    # Skew analysis
    # ------------------------------------------------------------------

    def check_skews(self, total_valid: int) -> None:
        """Emit skew alerts based on ``soft_tag`` counts vs ``_thresholds``.

        Call this after all drafts in a batch have been processed,
        passing the total number of valid accepted drafts.
        """
        if total_valid == 0:
            return
        self._quota_total_valid = total_valid
        for soft_tag_name, max_pct in self._thresholds.items():
            actual = self._soft_tags.get(soft_tag_name, 0) / total_valid
            if actual > max_pct:
                alert = (
                    f"SKEW: soft_tag {soft_tag_name!r} actual {actual:.1%} > "
                    f"max {max_pct:.1%}"
                )
                self._skew_alerts.append(alert)
                logger.warning(alert)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return the ``cross_field_audit`` block as a JSON-serialisable dict."""
        # Build trigger histogram
        all_names = (
            set(self._triggered)
            | set(self._repaired)
            | set(self._promoted)
            | set(self._dropped_resample)
        )
        histogram: dict[str, dict[str, int]] = {}
        for name in sorted(all_names):
            histogram[name] = {
                "triggered": self._triggered.get(name, 0),
                "repaired": self._repaired.get(name, 0),
                "promoted": self._promoted.get(name, 0),
                "dropped": self._dropped_resample.get(name, 0),
                "dropped_resample": self._dropped_resample.get(name, 0),
            }

        # repair_vs_resample_ratio
        total_hard_outcomes = self._total_repairs + self._total_resample_required
        ratio: float | None = (
            self._total_repairs / total_hard_outcomes
            if total_hard_outcomes > 0
            else None
        )

        quota_denominator = self._quota_total_valid or self._total_ok
        soft_tag_quota: dict[str, dict[str, float | int | str | None]] = {}
        for name, count in sorted(self._soft_tags.items()):
            target = self._soft_tag_targets.get(name, self._thresholds.get(name))
            actual_pct = count / quota_denominator if quota_denominator > 0 else 0.0
            if target is None:
                status = "unbounded"
            elif actual_pct <= target:
                status = "ok"
            else:
                status = "exceeded"
            soft_tag_quota[name] = {
                "triggered": count,
                "actual_pct": actual_pct,
                "target_max_pct": target,
                "status": status,
            }

        return {
            "invariant_trigger_histogram": histogram,
            "soft_tag_quota": soft_tag_quota,
            "budget_drop_count": self._budget_drops,
            "repair_vs_resample_ratio": ratio,
            "skew_alerts": list(self._skew_alerts),
            "audit_indicators": {
                "A-1": {},
                "A-2": {},
                "A-3": {},
                "A-4": {},
                "A-5": {},
            },
        }

    def flush(self) -> None:
        """Write the current audit snapshot to ``output_path`` (if set).

        The function writes only the ``cross_field_audit`` key.  If the
        target file already exists it is expected to be a JSON object;
        the ``cross_field_audit`` key is upserted while other keys are
        preserved.
        """
        if self._output_path is None:
            return
        data: dict[str, Any] = {}
        if self._output_path.exists():
            try:
                data = json.loads(self._output_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not read existing %s: %s", self._output_path, exc)
        data["cross_field_audit"] = self.to_dict()
        self._output_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Read-only accessors (for testing)
    # ------------------------------------------------------------------

    @property
    def triggered_counts(self) -> dict[str, int]:
        return dict(self._triggered)

    @property
    def repaired_counts(self) -> dict[str, int]:
        return dict(self._repaired)

    @property
    def promoted_counts(self) -> dict[str, int]:
        return dict(self._promoted)

    @property
    def dropped_resample_counts(self) -> dict[str, int]:
        return dict(self._dropped_resample)

    @property
    def soft_tag_counts(self) -> dict[str, int]:
        return dict(self._soft_tags)

    @property
    def budget_drop_count(self) -> int:
        return self._budget_drops

    @property
    def total_ok(self) -> int:
        return self._total_ok

    @property
    def skew_alerts(self) -> list[str]:
        return list(self._skew_alerts)
