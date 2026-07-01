"""Per-stage rollout busy-time accounting for Phase 6 throughput diagnosis.

The runner spends rollout wall time in four stages: agent generation, simulator
response, sandbox/tool execution, and reward attach (NLI + adjudicator).  This
module accumulates per-stage busy-time across all concurrent rollouts of one
train step so we can see *where* the time goes before changing anything.

IMPORTANT interpretation note: rollouts run concurrently on one event loop, so
the summed busy-time across stages will exceed the step wall-clock.  The useful
signal is the *ratio* between stages (which one dominates), not the absolute
total vs wall.  ``add`` is only ever called on the event-loop thread between
awaits, so no lock is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STAGES: tuple[str, ...] = ("agent", "simulator", "sandbox", "reward")


@dataclass(slots=True)
class StageBreakdown:
    """Accumulates busy-seconds and call counts per rollout stage."""

    seconds: dict[str, float] = field(default_factory=lambda: {s: 0.0 for s in STAGES})
    counts: dict[str, int] = field(default_factory=lambda: {s: 0 for s in STAGES})

    def add(self, stage: str, dt: float) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + dt
        self.counts[stage] = self.counts.get(stage, 0) + 1

    @property
    def total(self) -> float:
        return sum(self.seconds.values())

    def metrics(self, prefix: str = "rollout_stage") -> dict[str, float]:
        """Flatten into wandb-friendly metrics (seconds, fraction, call count)."""

        total = self.total or 1.0
        out: dict[str, float] = {}
        for stage in STAGES:
            out[f"{prefix}/{stage}_s"] = self.seconds.get(stage, 0.0)
            out[f"{prefix}/{stage}_frac"] = self.seconds.get(stage, 0.0) / total
            out[f"{prefix}/{stage}_calls"] = float(self.counts.get(stage, 0))
        out[f"{prefix}/total_busy_s"] = self.total
        return out

    def summary_line(self) -> str:
        total = self.total or 1.0
        parts = [
            f"{stage}={self.seconds.get(stage, 0.0):.1f}s"
            f"({self.seconds.get(stage, 0.0) / total * 100:.0f}%)"
            for stage in STAGES
        ]
        return "rollout stage busy-time: " + " ".join(parts) + f" total={self.total:.1f}s"


__all__ = ["STAGES", "StageBreakdown"]
