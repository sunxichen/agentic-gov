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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask

logger = logging.getLogger(__name__)


# Threshold above which the A-5 ratio raises a skew-alert (per §3.3.5 audit
# spec: "若 repair 占比 >50% → 警告").
REPAIR_VS_RESAMPLE_WARN_THRESHOLD: float = 0.50

# Threshold above which the A-4 invariant trigger rate raises a skew-alert
# (per §12 known-risks: "invariants 触发率过高 (>30%) → 上游 sampler 分布偏置").
INVARIANT_TRIGGER_RATE_WARN_THRESHOLD: float = 0.30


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
        include_registered_defaults: bool = False,
    ) -> None:
        self._output_path = Path(output_path) if output_path is not None else None
        self._thresholds = skew_alert_thresholds or {}
        self._include_registered_defaults = include_registered_defaults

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

        # audit indicators (A-1..A-5); populated by record_audit_indicators()
        self._audit_indicators: dict[str, dict[str, Any]] = {}

        # total drafts seen (set by record_audit_indicators or by record_ok summation)
        self._total_drafts_seen: int | None = None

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

        Also emits A-4 (invariant trigger rate >30%) and A-5
        (repair vs resample ratio >50%) alerts per §3.3.5 / §12.
        """
        if total_valid == 0:
            return
        self._quota_total_valid = total_valid
        if self._total_drafts_seen is None:
            self._total_drafts_seen = total_valid
        for soft_tag_name, max_pct in self._thresholds.items():
            actual = self._soft_tags.get(soft_tag_name, 0) / total_valid
            if actual > max_pct:
                alert = (
                    f"SKEW: soft_tag {soft_tag_name!r} actual {actual:.1%} > "
                    f"max {max_pct:.1%}"
                )
                self._skew_alerts.append(alert)
                logger.warning(alert)

        # A-4: per-invariant trigger rate
        for inv_name, count in self._triggered.items():
            rate = count / total_valid
            if rate > INVARIANT_TRIGGER_RATE_WARN_THRESHOLD:
                alert = (
                    f"A-4 SKEW: invariant {inv_name!r} trigger rate {rate:.1%} > "
                    f"max {INVARIANT_TRIGGER_RATE_WARN_THRESHOLD:.1%}"
                )
                self._skew_alerts.append(alert)
                logger.warning(alert)

        # A-5: repair vs resample ratio
        total_hard = self._total_repairs + self._total_resample_required
        if total_hard > 0:
            ratio = self._total_repairs / total_hard
            if ratio > REPAIR_VS_RESAMPLE_WARN_THRESHOLD:
                alert = (
                    f"A-5 SKEW: repair_vs_resample_ratio {ratio:.1%} > "
                    f"max {REPAIR_VS_RESAMPLE_WARN_THRESHOLD:.1%}; "
                    "repair-heavy workload suggests upstream sampler bias"
                )
                self._skew_alerts.append(alert)
                logger.warning(alert)

    # ------------------------------------------------------------------
    # Audit indicators (A-1..A-5)
    # ------------------------------------------------------------------

    def record_audit_indicators(
        self,
        tasks: list[CanonicalTask],
        *,
        boundary_pair_l1_pass: dict[tuple[str, str], bool] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compute and store the A-1..A-5 audit indicators per §3.3.5.

        A-1: ``elderly_70+`` × ``digital_literacy=high`` overlap (sus combo)
        A-2: ``style=formal`` × ``vulnerability_flag=low_literacy`` overlap
             (also includes ``language_clarity=typo_heavy`` as proxy for
             low literacy when the flag is not set).
        A-3: per-boundary A/B-side L1 pass-rate skew (caller supplies the
             L1 pass map keyed by ``(pair_id, side)``; if not supplied,
             only A/B counts are reported and ``pass_rate_skew`` is null).
        A-4: per-invariant trigger rate (triggered / total_drafts).
        A-5: repair_vs_resample_ratio = total_repairs /
             (total_repairs + total_resample_required).

        Returns the computed dict; also stores it for inclusion in
        :meth:`to_dict`. ``tasks`` should be the list of *all* drafts
        considered (accepted + dropped) so trigger-rate denominators are
        correct.
        """

        total_drafts = len(tasks)
        self._total_drafts_seen = total_drafts

        # ---- A-1: elderly × digital_literacy=high
        elderly = [t for t in tasks if t.persona.age_group == "elderly_70+"]
        elderly_high_dl = [t for t in elderly if t.persona.digital_literacy == "high"]
        a1: dict[str, Any] = {
            "elderly_count": len(elderly),
            "elderly_with_high_digital_literacy": len(elderly_high_dl),
            "ratio_within_elderly": (
                len(elderly_high_dl) / len(elderly) if elderly else 0.0
            ),
            "ratio_within_total": (
                len(elderly_high_dl) / total_drafts if total_drafts else 0.0
            ),
        }

        # ---- A-2: formal × low literacy
        formal = [t for t in tasks if t.persona.style == "formal"]
        formal_low_lit = [
            t
            for t in formal
            if t.persona.vulnerability_flag == "low_literacy"
            or t.persona.language_clarity == "typo_heavy"
        ]
        a2: dict[str, Any] = {
            "formal_count": len(formal),
            "formal_with_low_literacy": len(formal_low_lit),
            "ratio_within_formal": (
                len(formal_low_lit) / len(formal) if formal else 0.0
            ),
            "ratio_within_total": (
                len(formal_low_lit) / total_drafts if total_drafts else 0.0
            ),
        }

        # ---- A-3: boundary pair A/B count (and optional pass-rate skew)
        boundary_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"A": 0, "B": 0, "L1_pass_A": 0, "L1_pass_B": 0}
        )
        for t in tasks:
            pair_id = t.metadata.pair_id
            pair_side = t.metadata.pair_side
            if pair_id is None or pair_side is None:
                continue
            boundary_id = (
                t.metadata.boundary_config.id if t.metadata.boundary_config else pair_id
            )
            counts = boundary_counts[boundary_id]
            if pair_side == "A":
                counts["A"] += 1
            elif pair_side == "B":
                counts["B"] += 1
            if boundary_pair_l1_pass is not None:
                key = (pair_id, pair_side)
                if boundary_pair_l1_pass.get(key, False):
                    counts[f"L1_pass_{pair_side}"] += 1

        a3: dict[str, Any] = {
            "__summary__": {
                "boundary_count": len(boundary_counts),
                "has_l1_pass_data": boundary_pair_l1_pass is not None,
            }
        }
        for boundary_id, counts in sorted(boundary_counts.items()):
            entry: dict[str, Any] = {"A_count": counts["A"], "B_count": counts["B"]}
            if boundary_pair_l1_pass is not None:
                a_pass = counts["L1_pass_A"] / counts["A"] if counts["A"] else 0.0
                b_pass = counts["L1_pass_B"] / counts["B"] if counts["B"] else 0.0
                entry["L1_pass_rate_A"] = a_pass
                entry["L1_pass_rate_B"] = b_pass
                entry["pass_rate_skew"] = abs(a_pass - b_pass)
            a3[boundary_id] = entry

        # ---- A-4: invariant trigger rate per name
        a4: dict[str, Any] = {}
        trigger_names = set(self._triggered)
        if self._include_registered_defaults:
            trigger_names.update(_registered_invariant_names())
        for inv_name in sorted(trigger_names):
            count = self._triggered.get(inv_name, 0)
            rate = count / total_drafts if total_drafts else 0.0
            a4[inv_name] = {
                "triggered": count,
                "trigger_rate": rate,
                "warning": rate > INVARIANT_TRIGGER_RATE_WARN_THRESHOLD,
            }

        # ---- A-5: repair vs (repair + resample-required) ratio
        total_hard = self._total_repairs + self._total_resample_required
        if total_hard > 0:
            ratio = self._total_repairs / total_hard
            a5: dict[str, Any] = {
                "total_repairs": self._total_repairs,
                "total_resample_required": self._total_resample_required,
                "ratio": ratio,
                "warning": ratio > REPAIR_VS_RESAMPLE_WARN_THRESHOLD,
            }
        else:
            a5 = {
                "total_repairs": 0,
                "total_resample_required": 0,
                "ratio": None,
                "warning": False,
            }

        self._audit_indicators = {
            "A-1": a1,
            "A-2": a2,
            "A-3": a3,
            "A-4": a4,
            "A-5": a5,
        }
        return self._audit_indicators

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
        if self._include_registered_defaults:
            all_names |= _registered_invariant_names()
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
        soft_quota_targets = dict(self._thresholds)
        soft_quota_targets.update(self._soft_tag_targets)
        if self._include_registered_defaults:
            for default_name, default_target in _registered_soft_quota_targets().items():
                soft_quota_targets.setdefault(default_name, default_target)
        soft_names = set(self._soft_tags) | set(soft_quota_targets)
        for name in sorted(soft_names):
            count = self._soft_tags.get(name, 0)
            target_max_pct = soft_quota_targets.get(name)
            actual_pct = count / quota_denominator if quota_denominator > 0 else 0.0
            if target_max_pct is None:
                status = "unbounded"
            elif actual_pct <= target_max_pct:
                status = "ok"
            else:
                status = "exceeded"
            soft_tag_quota[name] = {
                "triggered": count,
                "actual_pct": actual_pct,
                "target_max_pct": target_max_pct,
                "status": status,
            }

        # Audit indicators: use computed values if record_audit_indicators
        # was called, otherwise emit empty placeholders so the schema is
        # always present.
        audit_indicators: dict[str, dict[str, Any]]
        if self._audit_indicators:
            audit_indicators = self._audit_indicators
        else:
            audit_indicators = {
                "A-1": {},
                "A-2": {},
                "A-3": {},
                "A-4": {},
                "A-5": {},
            }

        return {
            "invariant_trigger_histogram": histogram,
            "soft_tag_quota": soft_tag_quota,
            "budget_drop_count": self._budget_drops,
            "repair_vs_resample_ratio": ratio,
            "skew_alerts": list(self._skew_alerts),
            "audit_indicators": audit_indicators,
            "total_drafts_seen": self._total_drafts_seen,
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

    @property
    def audit_indicators(self) -> dict[str, dict[str, Any]]:
        return dict(self._audit_indicators)

    @property
    def total_drafts_seen(self) -> int | None:
        return self._total_drafts_seen


def compute_cross_field_audit(
    tasks: list[CanonicalTask],
    *,
    soft_tag_quota_targets: dict[str, float] | None = None,
    boundary_pair_l1_pass: dict[tuple[str, str], bool] | None = None,
) -> dict[str, Any]:
    """Compute the ``cross_field_audit`` block from a finished batch of tasks.

    This is the post-hoc auditing entry point used by the sampler / dry-run
    CLI / plan_coverage report. It scans ``metadata.diluted_flags`` to
    rebuild soft-tag counts and computes the A-1..A-5 indicators. Callers
    that drove ``apply_invariants()`` directly should use the writer
    instance instead — this helper is for offline replay where only the
    final task list is available.

    The ``soft_tag_quota_targets`` mapping (e.g. from §3.3.3) lets the
    helper classify whether each tag is within budget. ``boundary_pair_l1_pass``
    is an optional ``(pair_id, side) -> bool`` map used by A-3.
    """

    writer = PlanCoverageAuditWriter(
        skew_alert_thresholds=soft_tag_quota_targets or {},
        include_registered_defaults=True,
    )

    # Replay soft-tag counts from metadata.diluted_flags
    for t in tasks:
        for tag in t.metadata.diluted_flags:
            writer.record_soft_tag(
                tag,
                target_max_pct=(
                    soft_tag_quota_targets.get(tag) if soft_tag_quota_targets else None
                ),
            )

    writer.record_audit_indicators(
        tasks,
        boundary_pair_l1_pass=boundary_pair_l1_pass,
    )
    writer.check_skews(total_valid=len(tasks))
    return writer.to_dict()


def _registered_invariant_names() -> set[str]:
    """Return currently registered invariant names, avoiding an import cycle.

    The audit module is imported by ``invariants.__init__`` before the registry
    base module imports all invariant modules.  Looking up the registry lazily
    keeps import-time order harmless while still allowing plan_coverage output
    to include zero-valued rows for every registered invariant.
    """

    try:
        from agentic_gov.task_factory.invariants._base import _REGISTRY
    except Exception:  # pragma: no cover - import-order guard only
        return set()
    return {inv.name for inv in _REGISTRY}


def _registered_soft_quota_targets() -> dict[str, float]:
    """Return registry-derived SOFT quota targets for zero-valued reporting."""

    try:
        from agentic_gov.task_factory.invariants._base import _REGISTRY
    except Exception:  # pragma: no cover - import-order guard only
        return {}
    return {
        inv.name: inv.quota_max_pct
        for inv in _REGISTRY
        if inv.quota_max_pct is not None
    }
