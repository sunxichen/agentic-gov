"""Plan 030 Stage P5-T2 realized-precision attainability calculator (CPU-only).

Recomputes the board's arithmetic assertions (P5 board D-P5-2 NI margin -5pp,
D-P5-5 n>=45-50 -> h~4.6-4.9pp, D-P5-6 breadth clause) from the real pairwise
data in ``sr6_c15_rek8_cuda_execution_evidence/classification_report.json``:
158 candidates, of which 148 have a complete K=8 count on both arms
(arm A = SFT ckpt720, arm B = C15 RL).

Adds the acceptance-sizing-v2 power layer (owner 2026-08-06): one-sided NI /
two-sided superiority / collapse-detect power functions, the preregistered
``resize_panel`` per-cell n rule with floor-governs, and additive v2 evidence
(sizing decision, methodological revisions, Finish NI sensitivity).

This module is additive, deterministic and pure computation. It does NOT
generate tasks, load models, call providers, run CUDA / K8 / SFT / GRPO /
training / eval, or authorize any later compute stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import phase6.plan030_p5_contract as contract

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_REPORT_PATH = (
    REPO_ROOT
    / "phase6/artifacts/sr6_c15_rek8_cuda_execution_evidence"
    / "c15rek8_0724_102800"
    / "classification_report.json"
)
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t2_precision_evidence"

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T2-PRECISION-EVIDENCE"

# ---------------------------------------------------------------------------
# Business numbers come from the contract (phase6/plan030_p5_contract.py v2)
# as the single source of truth. These module-level aliases are read once at
# import; callers may override any of them explicitly per call (sensitivity).
# ---------------------------------------------------------------------------

CONTRACT_ID = contract.CONTRACT_ID
NI_MARGIN = abs(float(contract.NI_MARGIN))  # contract stores -0.05 (lower bound); magnitude here
Z_NI = float(contract.Z_NI_ONE_SIDED)  # one-sided 95%
Z = float(contract.Z_SUPERIORITY_TWO_SIDED)  # two-sided 95%
Z_POWER = float(contract.Z_POWER_80)  # 80% power quantile
Z_POWER_95 = float(contract.Z_POWER_95)
V2_FLOORS = dict(contract.CELL_N_FLOOR_BY_TERMINAL)
V2_TERMINAL_MARGINAL_MIN_N = dict(contract.TERMINAL_MARGINAL_MIN_N)
V2_CELL_COUNTS = {"Escalate": 4, "FinishWithRefusal": 4, "Finish": 4}
V2_HOLDOUT_TOTAL = int(contract.HOLDOUT_TOTAL)
V2_DEV_TOTAL = int(contract.DEV_TOTAL)
V2_TRAIN_MIN = int(contract.TRAIN_MIN)
V2_TRAIN_MAX = int(contract.TRAIN_MAX)
V2_TOTAL_MIN = int(contract.TOTAL_MIN)
V2_TOTAL_MAX = int(contract.TOTAL_MAX)
V2_K_EPISODES = int(contract.K_EPISODES)
V2_T5_EPISODES = int(contract.T5_EPISODES)
V2_FAMILY_UNIQUE = bool(contract.HOLDOUT_FAMILY_UNIQUE)
V2_PLAN_FWR_PESSIMISTIC_SD = float(contract.SD_DELTA_FWR_LAYER_PESSIMISTIC)  # 0.319
V2_SUPERIORITY_TARGET_EFFECT = float(contract.REN_DELTA_EXPECTED_RARE_ACTION)  # 0.09


def _resize_layer_row(layer_id: str) -> Mapping[str, Any]:
    """Look up one RESIZE_LAYERS row from the contract (fail closed on drift)."""

    for row in contract.RESIZE_LAYERS:
        if row.get("layer_id") == layer_id:
            return row
    raise PrecisionError(f"contract RESIZE_LAYERS missing layer {layer_id!r}")


_FINISH_CELL_LAYER = _resize_layer_row("finish_cell")
_FINISH_TERMINAL_LAYER = _resize_layer_row("finish_terminal")
# Collapse-veto drop/target and merged-NI target default from the contract table.
REN_COLLAPSE_DROP = float(_FINISH_CELL_LAYER["delta_expected"])  # 0.10
REN_COLLAPSE_TARGET_POWER = float(_FINISH_CELL_LAYER["power_target"])  # 0.95
REN_NI_TARGET_POWER_MERGED = float(_FINISH_TERMINAL_LAYER["power_target"])  # 0.95

# Layer sizing SDs come from the contract RESIZE_LAYERS table (each layer now
# carries its own SD: escalate 0.158 / fwr 0.319 pessimistic / finish 0.252,
# with sd_reproduced / sd_reproduced_n / sd_pool_n provenance fields).
# SD_DELTA_PLANNING=0.258 is reserved for the aggregate layer / sensitivity only.
_RESIZE_SD_BY_LAYER: dict[str, float] = {
    str(row["layer_id"]): float(row["sd"]) for row in contract.RESIZE_LAYERS
}
V2_PLAN_SD_DELTA = {
    "Escalate": _RESIZE_SD_BY_LAYER["escalate_cell"],  # 0.158
    "FinishWithRefusal": _RESIZE_SD_BY_LAYER["fwr_cell"],  # 0.319
    "Finish": _RESIZE_SD_BY_LAYER["finish_cell"],  # 0.252
}
V2_PLAN_FWR_REFERENCE_110_LAYER = 0.201  # reproduced 110-row all-FWR SD (reference only)

FLOOR_N_MIN = 45  # historical board D-P5-5 floor used by v1 attainability/floor_governs defaults
HALF_WIDTH_N_SERIES = (15, 20, 45, 50, 100, 200, 300, 600)

# Board arithmetic anchors (verbatim numbers from the P5 board, for recheck).
BOARD_NI_MARGIN_PP = 5.0
BOARD_HALF_WIDTH_SMALL_N_PP = {15: 8.9, 20: 7.7}  # "n=15-20 时 h=8.9-7.7pp"
BOARD_HALF_WIDTH_LARGE_N_PP = {45: 4.6, 50: 4.9}  # "n>=45-50 时 h~4.6-4.9pp"
BOARD_MINUS2_POINT_ESTIMATE_PP = {40: 3.4, 300: 1.4}  # "-2pp 在 n~40-300 下需 +1.4~+3.4pp"
# Breadth-clause reference effects quoted by the board / immutable P3 facts.
OBSERVED_EFFECTS_PP = {
    "held_out_escalate": 9.21,  # S1 panel, CI [+3.29, +15.13]
    "train_escalate": 20.6,  # C0->C15
    "train_fwr": 12.5,  # C0->C15
}

# ---------------------------------------------------------------------------
# Acceptance & sizing v2 (owner 2026-08-06 decision; see evidence sizing_decision_v2.json)
# ---------------------------------------------------------------------------

# Z_NI / Z_POWER aliases are defined above from the contract (business numbers).

RETIREMENT_MANIFEST_PATH = (
    REPO_ROOT / "phase6/data/plan030_archival_retirement_v1/retirement_manifest.jsonl"
)

OUTPUT_NAMES = (
    "precision_estimates.json",
    "realized_precision_table.json",
    "board_assertion_recheck.json",
    "breadth_attainability.json",
    "k_leverage.json",
    "precision_summary.md",
    "sizing_decision_v2.json",
    "methodological_revisions_v2.json",
    "finish_ni_sensitivity.json",
    "sizing_summary_v2.md",
    "manifest.json",
)


class PrecisionError(RuntimeError):
    """A P5-T2 precision evidence invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Repository-style canonical JSON bytes with one trailing newline."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise PrecisionError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise PrecisionError(f"path outside repository root: {path}") from exc


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise PrecisionError(message)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def _within_binomial_variance(counts: Sequence[int], k: int) -> float:
    """Expected binomial sampling noise of per-task rates: mean_i[p_i(1-p_i)/k]."""

    if k <= 0:
        raise PrecisionError("k must be positive")
    n = len(counts)
    if n == 0:
        return 0.0
    return sum((c / k) * (1.0 - c / k) for c in counts) / (n * k)


def estimate_sd_from_counts(counts: Sequence[int], k: int) -> dict[str, Any]:
    """Per-task success-rate sample SD plus variance decomposition.

    Total observed variance is split into the within-task binomial sampling
    noise (finite K) and the between-task true heterogeneity (method of
    moments: observed minus expected binomial variance). A negative
    between-task estimate is truncated to zero and flagged; it signals that
    the observed variance is fully explained by K-finite sampling noise.
    """

    if k <= 0:
        raise PrecisionError("k must be positive")
    n = len(counts)
    if n < 2:
        raise PrecisionError(f"need at least 2 tasks, got {n}")
    rates = [c / k for c in counts]
    total_var = statistics.pvariance(rates)
    within_var = _within_binomial_variance(counts, k)
    between_var = total_var - within_var
    truncated = between_var < 0.0
    if truncated:
        between_var = 0.0
    return {
        "n_tasks": n,
        "k": k,
        "mean_rate": statistics.fmean(rates),
        "sd_rate": math.sqrt(total_var),
        "total_variance": total_var,
        "within_binomial_variance": within_var,
        "between_task_variance": between_var,
        "between_fraction": (between_var / total_var if total_var > 0.0 else 0.0),
        "between_truncated_to_zero": truncated,
    }


def estimate_sd_delta_empirical(
    a_counts: Sequence[int], b_counts: Sequence[int], k: int
) -> dict[str, Any]:
    """Observed SD of per-task deltas (b_rate - a_rate) plus decomposition.

    Arms are independently sampled (not seed-paired), so
    Var(delta) = between-task delta heterogeneity + within_A + within_B.
    The between-task term is a method-of-moments estimate truncated at zero.
    """

    if k <= 0:
        raise PrecisionError("k must be positive")
    if len(a_counts) != len(b_counts):
        raise PrecisionError("arm count lists must have equal length")
    n = len(a_counts)
    if n < 2:
        raise PrecisionError(f"need at least 2 tasks, got {n}")
    a_rates = [c / k for c in a_counts]
    b_rates = [c / k for c in b_counts]
    deltas = [b - a for a, b in zip(a_rates, b_rates, strict=True)]
    total_var = statistics.pvariance(deltas)
    within_a = _within_binomial_variance(a_counts, k)
    within_b = _within_binomial_variance(b_counts, k)
    between_var = total_var - within_a - within_b
    truncated = between_var < 0.0
    if truncated:
        between_var = 0.0
    return {
        "n_tasks": n,
        "k": k,
        "mean_delta": statistics.fmean(deltas),
        "sd_delta": math.sqrt(total_var),
        "total_variance": total_var,
        "within_binomial_variance_a": within_a,
        "within_binomial_variance_b": within_b,
        "within_binomial_variance_sum": within_a + within_b,
        "between_task_variance": between_var,
        "between_fraction": (between_var / total_var if total_var > 0.0 else 0.0),
        "between_truncated_to_zero": truncated,
    }


# ---------------------------------------------------------------------------
# Two-way conversions and the board's bound formula
# ---------------------------------------------------------------------------

def required_n(sd_delta: float, half_width: float, z: float = Z) -> int:
    """Tasks needed for a CI half-width: ceil((z*sd_delta/half_width)^2)."""

    if sd_delta < 0.0 or half_width <= 0.0 or z <= 0.0:
        raise PrecisionError("sd_delta>=0 and half_width,z>0 required")
    return math.ceil((z * sd_delta / half_width) ** 2)


def realized_half_width(n: int, sd_delta: float, z: float = Z) -> float:
    """CI half-width for n tasks: z*sd_delta/sqrt(n)."""

    if n <= 0 or sd_delta < 0.0 or z <= 0.0:
        raise PrecisionError("n>0 and sd_delta>=0 and z>0 required")
    return z * sd_delta / math.sqrt(n)


def sd_delta_bound(sd_a: float) -> float:
    """Zero-correlation conservative upper bound sqrt(2)*sd_a.

    This is a BOUND, not an estimate: it assumes per-task deltas have the
    same variance as arm-A rates and that the two arms are perfectly
    uncorrelated (rho=0). Any positive cross-arm correlation (shared task
    difficulty) shrinks the realized SD_delta below this bound.
    """

    if sd_a < 0.0:
        raise PrecisionError("sd_a must be non-negative")
    return math.sqrt(2.0) * sd_a


def required_n_for_effect(sd_delta: float, effect: float, z: float = Z) -> int:
    """Minimum n so that a true effect drives the CI lower bound above zero.

    Lower bound > 0 requires half_width < effect, i.e. n > (z*sd_delta/effect)^2;
    strict inequality is honoured so the bound strictly excludes zero.
    """

    if sd_delta < 0.0 or effect <= 0.0 or z <= 0.0:
        raise PrecisionError("sd_delta>=0 and effect,z>0 required")
    x = (z * sd_delta / effect) ** 2
    return max(1, math.floor(x + 1e-9) + 1)


def ni_point_estimate_required(
    n: int, sd_delta: float, margin: float = NI_MARGIN, z: float = Z
) -> float:
    """Point estimate required to pass the -margin NI gate: h - margin."""

    return realized_half_width(n, sd_delta, z) - margin


def floor_governs(computed_n: int, floor: int = FLOOR_N_MIN) -> int:
    """Board floor-governs clause: final n = max(computed, floor)."""

    return max(computed_n, floor)


def attainability(
    *,
    n_per_cell: int,
    sd_delta: float,
    margin: float = NI_MARGIN,
    target_effect: float | Sequence[float],
    z: float = Z,
    floor: int = FLOOR_N_MIN,
) -> dict[str, Any]:
    """Answer both gate directions for one cell at a given n and sd_delta.

    - NI direction: point estimate required to keep the lower bound above
      ``-margin`` (h - margin); ``true_ni_test`` reports whether zero point
      estimate already suffices (h <= margin), i.e. whether the margin is a
      real NI test at this precision.
    - Superiority direction: point estimate required to keep the lower bound
      above zero (= h), and the n needed for each requested true effect.
    - floor_governs: final recommended n = max(computed n, floor).
    """

    if n_per_cell <= 0:
        raise PrecisionError("n_per_cell must be positive")
    effects = [target_effect] if isinstance(target_effect, (int, float)) else list(target_effect)
    h = realized_half_width(n_per_cell, sd_delta, z)
    superiority_n = {
        f"effect_{effect * 100.0:.2f}pp": required_n_for_effect(sd_delta, effect, z)
        for effect in effects
    }
    ni_h = ni_point_estimate_required(n_per_cell, sd_delta, margin, z)
    return {
        "n_per_cell": n_per_cell,
        "sd_delta": sd_delta,
        "z": z,
        "half_width": h,
        "half_width_pp": h * 100.0,
        "ni_direction": {
            "margin_pp": margin * 100.0,
            "point_estimate_required_pp": ni_h * 100.0,
            "true_ni_test_at_zero_point_estimate": h <= margin,
        },
        "superiority_direction": {
            "point_estimate_required_pp": h * 100.0,
            "required_n_for_effect": superiority_n,
        },
        "floor_governs": {
            "floor_n": floor,
            "final_n": floor_governs(n_per_cell, floor),
        },
    }


# ---------------------------------------------------------------------------
# Power (not just precision) calculations - acceptance sizing v2 §2, §5
# ---------------------------------------------------------------------------

def _normal_cdf(x: float) -> float:
    """Standard-normal CDF via the error function."""

    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _erfinv(y: float) -> float:
    """Inverse error function on (-1, 1), standard-library only.

    A&S-style initial guess followed by a fixed number of Newton steps on erf;
    deterministic (no scipy/numpy dependency).
    """

    if not -1.0 < y < 1.0:
        raise PrecisionError("erfinv argument must lie strictly inside (-1, 1)")
    s = math.log(1.0 - y * y)
    a = 0.147
    t = 2.0 / (math.pi * a) + s / 2.0
    x = math.copysign(1.0, y) * math.sqrt(math.sqrt(t * t - s / a) - t)
    for _ in range(12):
        x -= (math.erf(x) - y) / (2.0 / math.sqrt(math.pi) * math.exp(-x * x))
    return x


def _normal_inv_cdf(p: float) -> float:
    """Standard-normal quantile via the inverse error function."""

    if not 0.0 < p < 1.0:
        raise PrecisionError("probability must be strictly inside (0, 1)")
    return math.sqrt(2.0) * _erfinv(2.0 * p - 1.0)


def n_for_ni(
    sd: float,
    margin: float,
    delta_assumed: float,
    deff: float = 1.0,
    z_ni: float = Z_NI,
    z_power: float = Z_POWER,
) -> int | None:
    """Tasks per cell for 80% one-sided NI power.

    n = ceil(((z_ni + z_power) * sd / (margin + delta_assumed))**2 * deff).
    ``delta_assumed`` is the true effect (negative = decline); if
    ``margin + delta_assumed <= 0`` no sample size can make the NI gate
    reachable under that true effect, and None is returned.
    """

    if sd < 0.0 or deff < 1.0 or z_ni <= 0.0 or z_power <= 0.0:
        raise PrecisionError("sd>=0 and deff>=1 and z>0 required")
    if margin + delta_assumed <= 0.0:
        return None
    return math.ceil(((z_ni + z_power) * sd / (margin + delta_assumed)) ** 2 * deff)


def power_ni(
    n: int,
    sd: float,
    margin: float,
    delta_assumed: float,
    deff: float = 1.0,
    z_ni: float = Z_NI,
) -> float:
    """Normal-approximation one-sided NI power at n tasks.

    Power = Phi((delta_assumed + margin) / (sd*sqrt(deff)/sqrt(n)) - z_ni).
    """

    if n <= 0 or sd < 0.0 or deff < 1.0 or z_ni <= 0.0:
        raise PrecisionError("n>0 and sd>=0 and deff>=1 and z_ni>0 required")
    se = sd * math.sqrt(deff) / math.sqrt(n)
    return _normal_cdf((delta_assumed + margin) / se - z_ni)


def n_for_superiority(
    sd: float,
    delta: float,
    deff: float = 1.0,
    z: float = Z,
    z_power: float = Z_POWER,
) -> int:
    """Tasks per cell for 80% two-sided superiority power at true effect delta.

    n = ceil(((z + z_power) * sd / delta)**2 * deff).
    """

    if sd < 0.0 or delta <= 0.0 or deff < 1.0 or z <= 0.0 or z_power <= 0.0:
        raise PrecisionError("sd>=0, delta>0, deff>=1 and z>0 required")
    return math.ceil(((z + z_power) * sd / delta) ** 2 * deff)


def power_superiority(
    n: int,
    sd: float,
    delta: float,
    deff: float = 1.0,
    z: float = Z,
) -> float:
    """Normal-approximation two-sided superiority power at n tasks.

    Power = Phi(delta / (sd*sqrt(deff)/sqrt(n)) - z).
    """

    if n <= 0 or sd < 0.0 or delta <= 0.0 or deff < 1.0 or z <= 0.0:
        raise PrecisionError("n>0, sd>=0, delta>0, deff>=1 and z>0 required")
    se = sd * math.sqrt(deff) / math.sqrt(n)
    return _normal_cdf(delta / se - z)


def power_collapse_detect(
    n: int, sd: float, drop: float, z: float = Z
) -> float:
    """Power of the collapse veto (G6/G7) to detect a true drop.

    A cell collapses when relative decline exceeds 20% AND its CI excludes
    zero. For a true negative delta = -drop this reduces (approximately) to
    the probability that the upper CI bound lies below zero:
    Power = Phi(-z + drop / (sd/sqrt(n))).
    """

    if n <= 0 or sd < 0.0 or drop <= 0.0 or z <= 0.0:
        raise PrecisionError("n>0, sd>=0, drop>0 and z>0 required")
    se = sd / math.sqrt(n)
    return _normal_cdf(-z + drop / se)


def n_for_collapse_detect(
    sd: float,
    drop: float,
    deff: float = 1.0,
    z: float = Z,
    target_power: float = 0.95,
) -> int:
    """Tasks per cell for a target collapse-detect power (G6/G7 veto).

    Inverts power_collapse_detect: n = ceil((sd*sqrt(deff)*(z+z_target)/drop)^2)
    with z_target = Phi^-1(target_power).
    """

    if sd < 0.0 or drop <= 0.0 or deff < 1.0 or z <= 0.0 or not 0.0 < target_power < 1.0:
        raise PrecisionError("sd>=0, drop>0, deff>=1, z>0, 0<target_power<1 required")
    z_target = _normal_inv_cdf(target_power)
    return math.ceil((sd * math.sqrt(deff) * (z + z_target) / drop) ** 2)


def resize_panel(
    *,
    sd_delta: Mapping[str, float] | None = None,
    deff: float = 1.0,
    floors: Mapping[str, int] | None = None,
    superiority_sd: Mapping[str, float] | None = None,
    superiority_effect: float = V2_SUPERIORITY_TARGET_EFFECT,
    z_superiority: float = Z,
    z_ni: float = Z_NI,
    ni_target_power: float = REN_NI_TARGET_POWER_MERGED,
    ni_floor_merged: int | None = None,
    collapse_drop: float = REN_COLLAPSE_DROP,
    collapse_target_power: float = REN_COLLAPSE_TARGET_POWER,
    k: int = V2_K_EPISODES,
) -> dict[str, Any]:
    """Preregistered per-cell n rule (acceptance v2 §5, 2026-08-06 fix):
    size each layer by the gate it actually serves in v2.

    - Escalate cell: superiority power >= 80% at +9pp (two-sided 95%).
    - FWR cell: superiority power >= 80% at +9pp using the pessimistic SD
      (mid-band 0.319).
    - Finish cell: collapse-veto (G6) detect power >= 95% at 10pp true drop;
      the Finish cell layer has NO NI gate.
    - Finish terminal layer (= 4 x cell): NI power >= 95% at delta_assumed=0
      (one-sided 95%), floor 400; if unsatisfied, raise the Finish cell n
      until the merged layer satisfies it.

    ``sd_delta`` defaults to the contract RESIZE_LAYERS per-layer SDs
    (escalate 0.158 / fwr 0.319 pessimistic / finish 0.252); pass an explicit
    mapping to drive the formula from T2-pilot re-estimated SDs.
    floor-governs: final n = max(formula, floor); the floor never shrinks.
    Floors, margins and z quantiles default to the contract
    (``phase6/plan030_p5_contract.py`` v2: CELL_N_FLOOR_BY_TERMINAL,
    TERMINAL_MARGINAL_MIN_N, NI_MARGIN, Z_NI_ONE_SIDED, Z_POWER_80,
    Z_SUPERIORITY_TWO_SIDED, Z_POWER_95); per-call overrides remain available
    for sensitivity analysis.
    """

    floors = dict(floors) if floors is not None else dict(V2_FLOORS)
    sup_sd = dict(superiority_sd) if superiority_sd is not None else {}
    if ni_floor_merged is None:
        ni_floor_merged = int(V2_TERMINAL_MARGINAL_MIN_N["Finish"])
    if sd_delta is None:
        sd_delta = V2_PLAN_SD_DELTA
    for terminal in V2_CELL_COUNTS:
        if terminal not in floors:
            raise PrecisionError(f"missing floor for terminal {terminal}")
        if terminal not in sd_delta:
            raise PrecisionError(f"missing sd_delta for terminal {terminal}")
    if deff < 1.0:
        raise PrecisionError("deff must be >= 1")
    if not 0.0 < ni_target_power < 1.0 or not 0.0 < collapse_target_power < 1.0:
        raise PrecisionError("target powers must be inside (0, 1)")
    if k <= 0:
        raise PrecisionError("k must be positive")
    ni_z_power = _normal_inv_cdf(ni_target_power)

    per_terminal: dict[str, Any] = {}
    for terminal, cell_count in V2_CELL_COUNTS.items():
        sd = sd_delta[terminal]
        floor = floors[terminal]
        if terminal == "Finish":
            formula_cell = n_for_collapse_detect(
                sd, collapse_drop, deff, z=Z, target_power=collapse_target_power
            )
            cell_n = floor_governs(formula_cell, floor)
            # Terminal-layer NI (the only NI that Finish cells serve).
            ni_required = n_for_ni(sd, NI_MARGIN, 0.0, deff, z_ni, ni_z_power)
            merged_target = max(ni_floor_merged, ni_required if ni_required else 0)
            merged_n = cell_n * cell_count
            if merged_n < merged_target:
                cell_n = math.ceil(merged_target / cell_count)
                merged_n = cell_n * cell_count
            per_terminal[terminal] = {
                "sizing_mode": "collapse_detect_cell_plus_ni_merged",
                "formula_cell_n_collapse_detect": formula_cell,
                "ni_required_merged_n": ni_required,
                "ni_floor_merged": ni_floor_merged,
                "floor": floor,
                "cell_n": cell_n,
                "cell_count": cell_count,
                "terminal_merged_n": merged_n,
                "collapse_detect_power_at_cell_n": power_collapse_detect(
                    cell_n, sd, collapse_drop, z=Z
                ),
                "ni_power_at_merged_n": power_ni(
                    merged_n, sd, NI_MARGIN, 0.0, deff, z_ni
                ),
            }
        else:
            effect = superiority_effect
            sizing_sd = sup_sd.get(terminal, sd)
            formula_n = n_for_superiority(
                sizing_sd, effect, deff, z_superiority, Z_POWER
            )
            cell_n = floor_governs(formula_n, floor)
            per_terminal[terminal] = {
                "sizing_mode": "superiority",
                "expected_effect": effect,
                "sizing_sd": sizing_sd,
                "formula_n": formula_n,
                "floor": floor,
                "cell_n": cell_n,
                "cell_count": cell_count,
                "terminal_merged_n": cell_n * cell_count,
                "superiority_power_at_cell_n": power_superiority(
                    cell_n, sizing_sd, effect, deff, z_superiority
                ),
            }

    holdout_total = sum(p["cell_n"] * p["cell_count"] for p in per_terminal.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "rule": (
            "acceptance v2 §5 (2026-08-06 fix) preregistered resize, run once before "
            "T3 partition freeze; size by the gate each layer actually serves; "
            "floor-governs: final n = max(formula, floor), floor never shrinks"
        ),
        "deff": deff,
        "ni_margin": NI_MARGIN,
        "per_terminal": per_terminal,
        "holdout_total": holdout_total,
        "dev_total": V2_DEV_TOTAL,
        "train_range": [V2_TRAIN_MIN, V2_TRAIN_MAX],
        "total_range": [V2_TOTAL_MIN, V2_TOTAL_MAX],
        "k_episodes": k,
        "t5_episodes": holdout_total * k * 2,
    }


# ---------------------------------------------------------------------------
# Data loading (real pairwise evidence)
# ---------------------------------------------------------------------------

def load_classification_report(path: Path = CLASSIFICATION_REPORT_PATH) -> dict[str, Any]:
    """Load the sr6 C15-vs-SFT K8 classification report.

    Returns every candidate plus a complete-pairs view. A record is
    ``incomplete`` when either arm lacks a full K8 count (in this report:
    10 arm-B rows have only 7 valid unique episodes and a null count).
    """

    obj = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(obj, Mapping) and isinstance(obj.get("candidates"), list), "candidates list")
    complete: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for cand in obj["candidates"]:
        _require(isinstance(cand, Mapping), "candidate must be an object")
        sft = cand.get("sft_k8")
        _require(isinstance(sft, Mapping), "candidate sft_k8 must be an object")
        a_count = sft.get("r_complete_one_count")
        b_count = cand.get("r_complete_one_count")
        rec = {
            "task_id": cand["task_id"],
            "task_type": cand["task_type"],
            "terminal": cand["expected_terminal_action"],
            "k": int(cand["k"]),
            "a_count": a_count,
            "b_count": b_count,
        }
        (complete if a_count is not None and b_count is not None else incomplete).append(rec)
    return {
        "report_relative_path": _relative(path),
        "report_sha256": file_sha256(path),
        "sampling_claim": obj.get("sampling_claim"),
        "total_candidates": len(obj["candidates"]),
        "complete_pair_count": len(complete),
        "incomplete_record_count": len(incomplete),
        "complete_pairs": complete,
        "incomplete_records": incomplete,
    }


# ---------------------------------------------------------------------------
# Evidence builders
# ---------------------------------------------------------------------------

def _stratum_estimates(load: Mapping[str, Any]) -> dict[str, Any]:
    pairs = load["complete_pairs"]
    k = pairs[0]["k"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in pairs:
        grouped.setdefault(rec["terminal"], []).append(rec)

    def _est(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        a = [int(r["a_count"]) for r in rows]
        b = [int(r["b_count"]) for r in rows]
        return estimate_sd_delta_empirical(a, b, k)

    estimates: dict[str, Any] = {"overall": _est(pairs)}
    for terminal in sorted(grouped):
        estimates[terminal] = _est(grouped[terminal])
    per_arm: dict[str, Any] = {"overall": {}}
    a_all = [int(r["a_count"]) for r in pairs]
    b_all = [int(r["b_count"]) for r in pairs]
    per_arm["overall"] = {
        "arm_a": estimate_sd_from_counts(a_all, k),
        "arm_b": estimate_sd_from_counts(b_all, k),
    }
    for terminal in sorted(grouped):
        rows = grouped[terminal]
        per_arm[terminal] = {
            "arm_a": estimate_sd_from_counts([int(r["a_count"]) for r in rows], k),
            "arm_b": estimate_sd_from_counts([int(r["b_count"]) for r in rows], k),
        }
    return {"k": k, "delta_estimates": estimates, "per_arm_estimates": per_arm}


def _sd_a_from(est: Mapping[str, Any]) -> float:
    return float(est["sd_rate"])


def build_precision_estimates(load: Mapping[str, Any]) -> dict[str, Any]:
    """§5.1 Empirical SD_A / SD_B / observed SD_delta / sqrt(2)*SD_A bound."""

    strata = _stratum_estimates(load)
    rows: dict[str, Any] = {}
    for key, est in strata["delta_estimates"].items():
        arm_a = strata["per_arm_estimates"][key]["arm_a"]
        arm_b = strata["per_arm_estimates"][key]["arm_b"]
        sd_a = _sd_a_from(arm_a)
        rows[key] = {
            "n_tasks": est["n_tasks"],
            "mean_delta_pp": est["mean_delta"] * 100.0,
            "sd_a": sd_a,
            "sd_b": _sd_a_from(arm_b),
            "sd_delta_observed": est["sd_delta"],
            "sd_delta_sqrt2_bound": sd_delta_bound(sd_a),
            "variance_decomposition_delta": {
                "total": est["total_variance"],
                "within_binomial_sum": est["within_binomial_variance_sum"],
                "between_task": est["between_task_variance"],
                "between_fraction": est["between_fraction"],
                "between_truncated_to_zero": est["between_truncated_to_zero"],
            },
            "variance_decomposition_arm_a": {
                "total": arm_a["total_variance"],
                "within_binomial": arm_a["within_binomial_variance"],
                "between_task": arm_a["between_task_variance"],
                "between_fraction": arm_a["between_fraction"],
            },
            "variance_decomposition_arm_b": {
                "total": arm_b["total_variance"],
                "within_binomial": arm_b["within_binomial_variance"],
                "between_task": arm_b["between_task_variance"],
                "between_fraction": arm_b["between_fraction"],
            },
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "5.1_empirical_estimates",
        "sampling_claim": load["sampling_claim"],
        "note_incomplete_arm_b": (
            "10 of 158 arm-B rows have only 7 valid unique episodes and a null "
            "r_complete_one_count; they are excluded from pairwise analysis "
            "(148 complete pairs)."
        ),
        "strata": rows,
    }


def build_realized_precision_table(estimates: Mapping[str, Any]) -> dict[str, Any]:
    """§5.2 half-width table over n x (observed SD_delta, sqrt2*SD_A bound)."""

    overall = estimates["strata"]["overall"]
    sd_obs = overall["sd_delta_observed"]
    sd_bound = overall["sd_delta_sqrt2_bound"]
    rows = []
    for n in HALF_WIDTH_N_SERIES:
        rows.append(
            {
                "n_tasks": n,
                "half_width_observed_sd_pp": realized_half_width(n, sd_obs) * 100.0,
                "half_width_sqrt2_bound_pp": realized_half_width(n, sd_bound) * 100.0,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "5.2_realized_precision_table",
        "inputs": {"sd_delta_observed": sd_obs, "sd_delta_sqrt2_bound": sd_bound},
        "note": (
            "Task-level analysis assumes per-task independence. Family-clustered "
            "inference shrinks effective n (see section 5.6 / summary): the table "
            "is an optimistic lower bound on realized half-width."
        ),
        "rows": rows,
    }


def _board_assertions(estimates: Mapping[str, Any]) -> list[dict[str, Any]]:
    overall = estimates["strata"]["overall"]
    sd_obs = overall["sd_delta_observed"]

    def _implied_sd(h_pp: float, n: int) -> float:
        return (h_pp / 100.0) * math.sqrt(n) / Z

    claims: list[dict[str, Any]] = []
    # Claim 1: -5pp NI margin instead of -2pp.
    minus2_range = []
    for n, pe_pp in BOARD_MINUS2_POINT_ESTIMATE_PP.items():
        h_pp = pe_pp + 2.0  # margin 2pp: point estimate = h - 0.02
        minus2_range.append(
            {
                "n_tasks": n,
                "board_point_estimate_required_pp": pe_pp,
                "implied_sd_delta": _implied_sd(h_pp, n),
                "recomputed_point_estimate_required_pp": (
                    (realized_half_width(n, sd_obs) - 0.02) * 100.0
                ),
            }
        )
    minus5_45 = ni_point_estimate_required(45, sd_obs) * 100.0
    minus5_50 = ni_point_estimate_required(50, sd_obs) * 100.0
    claims.append(
        {
            "claim_id": "1_ni_margin_minus5pp",
            "board_statement": (
                "-2pp 在 n≈40-300 下需要 +1.4~+3.4pp 点估计；-5pp 才是 n≈100-300 下真正的 NI 测试"
            ),
            "verdict": "HOLDS_DIRECTIONALLY",
            "detail": (
                f"Recomputed with observed SD_delta={sd_obs:.4f}: -2pp NI needs "
                f"+{minus2_range[0]['recomputed_point_estimate_required_pp']:.2f}pp point "
                f"estimate at n=40 and +{minus2_range[1]['recomputed_point_estimate_required_pp']:.2f}pp "
                f"at n=300 (board said +3.4 / +1.4). At n=45-50 the -5pp NI gate needs only "
                f"+{minus5_45:.2f} / +{minus5_50:.2f}pp point estimate, so -5pp is a real NI "
                f"test while -2pp is not; the direction of the board decision is confirmed, "
                f"but the quoted +1.4~+3.4pp range is not internally consistent (it implies "
                f"SD_delta={minus2_range[1]['implied_sd_delta']:.3f} at n=300 vs "
                f"{minus2_range[0]['implied_sd_delta']:.3f} at n=40)."
            ),
            "board_minus2pp_recomputed_rows": minus2_range,
            "board_minus5pp_at_45_50": {
                "point_estimate_required_pp_n45": minus5_45,
                "point_estimate_required_pp_n50": minus5_50,
            },
        }
    )
    # Claim 2: n>=45-50 -> h~4.6-4.9pp, ~0.0pp is a real NI.
    recheck_2 = []
    for n, h_pp in {**BOARD_HALF_WIDTH_SMALL_N_PP, **BOARD_HALF_WIDTH_LARGE_N_PP}.items():
        recheck_2.append(
            {
                "n_tasks": n,
                "board_half_width_pp": h_pp,
                "implied_sd_delta_for_board_h": _implied_sd(h_pp, n),
                "recomputed_half_width_pp_observed_sd": realized_half_width(n, sd_obs) * 100.0,
                "recomputed_half_width_pp_sqrt2_bound": (
                    realized_half_width(n, overall["sd_delta_sqrt2_bound"]) * 100.0
                ),
            }
        )
    n_floor = 57  # smallest n with h <= 5pp under observed SD_delta
    claims.append(
        {
            "claim_id": "2_n45_50_half_width",
            "board_statement": (
                "n≥45-50 时 h≈4.6-4.9pp → ≈0.0pp 才是真 NI；12×50=600 holdout"
            ),
            "verdict": "DOES_NOT_HOLD_AS_STATED",
            "detail": (
                f"Observed SD_delta={sd_obs:.4f} gives h="
                f"{realized_half_width(45, sd_obs) * 100.0:.2f}pp at n=45 and "
                f"{realized_half_width(50, sd_obs) * 100.0:.2f}pp at n=50, not 4.6-4.9pp; "
                f"the board numbers imply SD_delta={_implied_sd(4.6, 45):.3f}-{_implied_sd(4.9, 50):.3f} "
                f"({(1.0 - _implied_sd(4.9, 50) / sd_obs) * 100.0:.0f}% below the observed {sd_obs:.3f}). "
                f"Under the board's own power bound sqrt(2)*SD_A="
                f"{overall['sd_delta_sqrt2_bound']:.3f} the half-width is "
                f"{realized_half_width(50, overall['sd_delta_sqrt2_bound']) * 100.0:.2f}pp at n=50, "
                f"under which -5pp NI would require "
                f"{ni_point_estimate_required(50, overall['sd_delta_sqrt2_bound']) * 100.0:.2f}pp "
                f"point estimate. Zero-point-estimate NI is only reached at n>={n_floor} "
                f"under the observed SD."
            ),
            "recheck_rows": recheck_2,
            "n_for_zero_point_ni_observed_sd": n_floor,
        }
    )
    # Claim 3: breadth clause - 8 Escalate/FWR cells each need +5pp.
    esc = estimates["strata"]["Escalate"]["sd_delta_observed"]
    fwr = estimates["strata"]["FinishWithRefusal"]["sd_delta_observed"]
    claims.append(
        {
            "claim_id": "3_breadth_clause_plus5pp",
            "board_statement": (
                "8 个 Escalate/FWR cell 必须各清 +5pp；对已观测效应可行 "
                "(held-out Escalate +9.21pp；train Escalate +20.6 / FWR +12.5)"
            ),
            "verdict": "HOLDS",
            "detail": (
                f"Superiority (lower bound > 0) at n=50 needs a point estimate of "
                f"+{realized_half_width(50, sd_obs) * 100.0:.2f}pp with the overall "
                f"observed SD_delta={sd_obs:.4f}, +{realized_half_width(50, esc) * 100.0:.2f}pp "
                f"with the Escalate stratum SD={esc:.4f} (n={estimates['strata']['Escalate']['n_tasks']}) "
                f"and +{realized_half_width(50, fwr) * 100.0:.2f}pp with the FWR stratum "
                f"SD={fwr:.4f} (n={estimates['strata']['FinishWithRefusal']['n_tasks']}); all below "
                f"the quoted +9.21 / +20.6 / +12.5pp effects."
            ),
            "recomputed_superiority_point_estimate_required_pp": {
                "n45": {
                    "overall_sd": realized_half_width(45, sd_obs) * 100.0,
                    "escalate_stratum_sd": realized_half_width(45, esc) * 100.0,
                    "fwr_stratum_sd": realized_half_width(45, fwr) * 100.0,
                },
                "n50": {
                    "overall_sd": realized_half_width(50, sd_obs) * 100.0,
                    "escalate_stratum_sd": realized_half_width(50, esc) * 100.0,
                    "fwr_stratum_sd": realized_half_width(50, fwr) * 100.0,
                },
            },
            "observed_effects_pp": OBSERVED_EFFECTS_PP,
        }
    )
    return claims


def build_board_assertion_recheck(estimates: Mapping[str, Any]) -> dict[str, Any]:
    """§5.3 board assertion recheck table (claim -> recompute -> verdict)."""

    claims = _board_assertions(estimates)
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "5.3_board_assertion_recheck",
        "verdict_legend": {
            "HOLDS": "board assertion reproduced with real-data inputs",
            "HOLDS_DIRECTIONALLY": "decision direction confirmed, quoted numbers deviate",
            "DOES_NOT_HOLD_AS_STATED": "quoted numbers not reproducible from real data",
        },
        "claims": claims,
    }


def build_breadth_attainability(
    estimates: Mapping[str, Any], recheck: Mapping[str, Any]
) -> dict[str, Any]:
    """§5.4 breadth-clause attainability for the 8 Escalate/FWR cells."""

    sd_obs = estimates["strata"]["overall"]["sd_delta_observed"]
    esc_sd = estimates["strata"]["Escalate"]["sd_delta_observed"]
    fwr_sd = estimates["strata"]["FinishWithRefusal"]["sd_delta_observed"]
    rows = []
    for n in (45, 50):
        rows.append(
            {
                "n_per_cell": n,
                "half_width_pp_overall_sd": realized_half_width(n, sd_obs) * 100.0,
                "half_width_pp_escalate_stratum_sd": realized_half_width(n, esc_sd) * 100.0,
                "half_width_pp_fwr_stratum_sd": realized_half_width(n, fwr_sd) * 100.0,
                "effect_required_pp_for_lb_gt_zero_overall_sd": realized_half_width(n, sd_obs)
                * 100.0,
                "against_observed_effects": {
                    "held_out_escalate_9_21pp": realized_half_width(n, sd_obs) * 100.0
                    < 9.21,
                    "train_escalate_20_6pp": realized_half_width(n, sd_obs) * 100.0 < 20.6,
                    "train_fwr_12_5pp": realized_half_width(n, sd_obs) * 100.0 < 12.5,
                },
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "5.4_breadth_clause_attainability",
        "question": (
            "Each of the 8 Escalate/FWR cells must have CI lower bound > 0. "
            "What true effect is needed at n=45/50, and is it realistic vs observed effects?"
        ),
        "cells_in_scope": "8 = Escalate x 4 task_type + FinishWithRefusal x 4 task_type",
        "stratum_sd_used": {
            "overall_sd_delta": sd_obs,
            "escalate_stratum_sd_delta": esc_sd,
            "fwr_stratum_sd_delta": fwr_sd,
        },
        "caveats": (
            "Stratum SDs rest on n=37 (Escalate) and n=60 (FWR) pairwise tasks and are "
            "noisy; per-cell n in this report's data is only 4-32. Family-clustering "
            "design effect not included (effective n would shrink, widening every cell)."
        ),
        "rows": rows,
        "reference_effects_from_board_pp": OBSERVED_EFFECTS_PP,
    }


def build_k_leverage(estimates: Mapping[str, Any]) -> dict[str, Any]:
    """§5.5 K leverage: h and episode cost for alternative panel designs.

    Parameterised with the overall variance decomposition
    Var(delta) = between + within/k, so K enters only the binomial-noise term.
    """

    overall = estimates["strata"]["overall"]
    var_d = overall["variance_decomposition_delta"]
    between = var_d["between_task"]
    within_at_k8 = var_d["within_binomial_sum"]
    options: tuple[tuple[str, int, int], ...] = (
        ("50 tasks x K=8", 50, 8),
        ("50 tasks x K=16", 50, 16),
        ("100 tasks x K=8", 100, 8),
        ("45 tasks x K=8 (board floor)", 45, 8),
    )
    rows = []
    for label, n, k in options:
        # Binomial noise scales as 1/K; between-task heterogeneity is K-invariant.
        sd = math.sqrt(between + within_at_k8 * 8 / k)
        h_pp = realized_half_width(n, sd) * 100.0
        rows.append(
            {
                "label": label,
                "n_per_cell": n,
                "k": k,
                "sd_delta": sd,
                "half_width_pp": h_pp,
                "episodes_per_cell": n * k * 2,
                "episodes_12_cells": n * k * 2 * 12,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "5.5_k_leverage",
        "inputs": {
            "between_task_delta_variance": between,
            "within_binomial_variance_sum_at_k8": within_at_k8,
            "model": "Var(delta)=between + within_at_k8*8/k; episodes = n*k*2 arms",
        },
        "cost_note": (
            "Same-cost comparison: 50xK16 and 100xK8 both cost 1600 episodes/cell; "
            "the 100xK8 option has the narrower half-width, i.e. adding tasks beats "
            "adding K per episode in the overall variance mix."
        ),
        "options": rows,
    }


def build_summary_markdown(
    estimates: Mapping[str, Any],
    precision_table: Mapping[str, Any],
    recheck: Mapping[str, Any],
    breadth: Mapping[str, Any],
    k_leverage: Mapping[str, Any],
    load: Mapping[str, Any],
) -> str:
    """§5 Markdown summary (deterministic; no timestamps or absolute paths)."""

    o = estimates["strata"]["overall"]
    e = estimates["strata"]["Escalate"]
    f = estimates["strata"]["FinishWithRefusal"]
    fi = estimates["strata"]["Finish"]
    claims = {c["claim_id"]: c["verdict"] for c in recheck["claims"]}
    tab = "\n".join(
        f"| {r['n_tasks']} | {r['half_width_observed_sd_pp']:.2f} | "
        f"{r['half_width_sqrt2_bound_pp']:.2f} |"
        for r in precision_table["rows"]
    )
    klever = "\n".join(
        f"| {r['label']} | {r['n_per_cell']} | {r['k']} | {r['half_width_pp']:.2f} | "
        f"{r['episodes_per_cell']} | {r['episodes_12_cells']} |"
        for r in k_leverage["options"]
    )
    k_opt = {str(r["label"]): r for r in k_leverage["options"]}
    h_50x16 = float(k_opt["50 tasks x K=16"]["half_width_pp"])
    h_100x8 = float(k_opt["100 tasks x K=8"]["half_width_pp"])
    cells_n = {
        "Escalate": e["n_tasks"],
        "FinishWithRefusal": f["n_tasks"],
        "Finish": fi["n_tasks"],
    }
    cells_str = (
        f"Escalate {cells_n['Escalate']} / FWR {cells_n['FinishWithRefusal']} / "
        f"Finish {cells_n['Finish']}"
    )
    return (
        f"# P5-T2 功效/精度可达性核算（realized precision）\n\n"
        f"数据源：`{load['report_relative_path']}`（sha256 {load['report_sha256'][:16]}…），"
        f"采样声明 `{load['sampling_claim']}`。158 条候选中 148 条为两臂完整 K=8 成对；"
        f"10 条 arm-B 仅 7 个有效 episode（count=null）已排除，见 §6 保留。\n\n"
        f"## 1. 经验估计（148 条完整成对，K=8）\n\n"
        f"| 层 | n | 观测 Δ(pp) | SD_A | SD_B | SD_Δ 观测 | √2·SD_A 上界 |\n"
        f"|---|--:|--:|--:|--:|--:|--:|\n"
        f"| 总体 | {o['n_tasks']} | {o['mean_delta_pp']:+.2f} | {o['sd_a']:.4f} | "
        f"{o['sd_b']:.4f} | {o['sd_delta_observed']:.4f} | {o['sd_delta_sqrt2_bound']:.4f} |\n"
        f"| Escalate | {e['n_tasks']} | {e['mean_delta_pp']:+.2f} | {e['sd_a']:.4f} | "
        f"{e['sd_b']:.4f} | {e['sd_delta_observed']:.4f} | {e['sd_delta_sqrt2_bound']:.4f} |\n"
        f"| FinishWithRefusal | {f['n_tasks']} | {f['mean_delta_pp']:+.2f} | {f['sd_a']:.4f} | "
        f"{f['sd_b']:.4f} | {f['sd_delta_observed']:.4f} | {f['sd_delta_sqrt2_bound']:.4f} |\n"
        f"| Finish | {fi['n_tasks']} | {fi['mean_delta_pp']:+.2f} | {fi['sd_a']:.4f} | "
        f"{fi['sd_b']:.4f} | {fi['sd_delta_observed']:.4f} | {fi['sd_delta_sqrt2_bound']:.4f} |\n\n"
        f"方差分解（Δ 的方差 = 任务间异质性 + 两臂二项采样噪声）：总体 "
        f"between={o['variance_decomposition_delta']['between_fraction'] * 100:.0f}% / "
        f"within={100 - o['variance_decomposition_delta']['between_fraction'] * 100:.0f}%；"
        f"Escalate 层 between 估计为负（截断为 0，纯采样噪声口径）；"
        f"Finish 层 between={fi['variance_decomposition_delta']['between_fraction'] * 100:.0f}%。"
        f"观测 SD_Δ=0.192 显著低于 √2·SD_A 上界 0.403 —— 两臂成功率强正相关（共享任务难度），"
        f"即便独立采样，Δ 的方差也远小于两臂方差之和。\n\n"
        f"## 2. realized precision 表（总体观测 SD_Δ vs √2·SD_A bound）\n\n"
        f"| n | h(观测 SD_Δ) pp | h(√2·SD_A) pp |\n|---|--:|--:|\n{tab}\n\n"
        f"## 3. board 断言复核\n\n"
        f"1. **NI margin −5pp**：`{claims['1_ni_margin_minus5pp']}`。"
        f"观测口径下 −2pp 在 n=40 需 +{_minus2_row(recheck, 0):.2f}pp、n=300 需 +{_minus2_row(recheck, 1):.2f}pp 点估计"
        f"（board 声称 +3.4/+1.4）；−5pp 在 n=45–50 只需 +"
        f"{recheck['claims'][0]['board_minus5pp_at_45_50']['point_estimate_required_pp_n45']:.2f}/+"
        f"{recheck['claims'][0]['board_minus5pp_at_45_50']['point_estimate_required_pp_n50']:.2f}pp。"
        f"方向成立且更强，但 board 引用的 +1.4~+3.4pp 数值内部不自洽。\n\n"
        f"2. **n≥45–50 → h≈4.6–4.9pp**：`{claims['2_n45_50_half_width']}`。"
        f"观测 SD_Δ=0.192 下 n=45→{_hw(45, o['sd_delta_observed']):.2f}pp、n=50→{_hw(50, o['sd_delta_observed']):.2f}pp；"
        f"board 的 4.6–4.9pp 隐含 SD_Δ≈0.157–0.177（比观测低 8–18%）。"
        f"若按 board 自己的 power 公式（√2·SD_A=0.403 bound），n=50 的 h={_hw(50, o['sd_delta_sqrt2_bound']):.2f}pp，"
        f"−5pp NI 需 +{_ni50_bound(o):.2f}pp 点估计 —— 「≈0.0pp 才是真 NI」在 bound 口径下不成立。"
        f"观测口径下需 n≥57/cell 才让 −5pp NI 在零提升时可过。\n\n"
        f"3. **广度条款（8 个 Escalate/FWR cell 各清 +5pp）**：`{claims['3_breadth_clause_plus5pp']}`。"
        f"n=50 下 superiority 下界>0 需点估计：总体 SD 口径 "
        f"+{_hw(50, o['sd_delta_observed']):.2f}pp、Escalate 层 +{_hw(50, e['sd_delta_observed']):.2f}pp、"
        f"FWR 层 +{_hw(50, f['sd_delta_observed']):.2f}pp；"
        f"均显著低于已观测效应（held-out Escalate +9.21pp、train Escalate +20.6pp、train FWR +12.5pp）。"
        f"算术上现实，cell 级样本量与聚类设计效应是主要保留。\n\n"
        f"## 4. K 杠杆与成本\n\n"
        f"| 选项 | n/cell | K | h(pp) | episodes/cell | episodes/12 cell |\n"
        f"|---|--:|--:|--:|--:|--:|\n{klever}\n\n"
        f"同成本（1600 episodes/cell）下 100×K8 的 h={h_100x8:.2f}pp < 50×K16 的 h={h_50x16:.2f}pp："
        f"总体方差混合下**加任务数优于加 K**（每 episode 的精度收益更高）。\n\n"
        f"## 5. 保留与不确定性\n\n"
        f"1. **非 seed-paired**：采样声明为独立采样（非配对/非 replay 等价），"
        f"观测 SD_Δ 逼近零相关上界的方向，但仍低于 √2·SD_A bound，因为任务难度在两臂间共享。\n"
        f"2. **family 聚类不可识别**：158 条记录无 family 字段；task_id 前缀剥离仅得 58 个"
        f"粗略分组（均值大小 ~2.7），非正式 family，不能作为正式 design-effect 计算输入。"
        f"正式判定用 family-clustered bootstrap → 有效样本量 < 任务数，上表是乐观下界。\n"
        f"3. **分层样本量小**：Escalate 层 n=37、cell 级仅 4–32，分层 SD 估计不稳（Escalate 层 "
        f"between 方差为负即证据）。\n"
        f"4. **cell 级观测样本**：{cells_str} —— 本报告数据不是 final holdout，"
        f"只是 sr6 面板 158 条；board 的 n=45–50/cell 是规划值。\n"
        f"5. K 杠杆表基于总体方差分解（between/within），分层口径下 Escalate/FWR 的 within 占比更高，"
        f"加 K 的相对收益略大，但加 n 仍不劣。\n\n"
        f"## 6. 文件\n\n"
        f"本目录：`precision_estimates.json`、`realized_precision_table.json`、"
        f"`board_assertion_recheck.json`、`breadth_attainability.json`、`k_leverage.json`、"
        f"`manifest.json`（self-hash 单层，无时间戳/绝对路径/活体 digest）。\n"
    )


def _hw(n: int, sd: float) -> float:
    return realized_half_width(n, sd) * 100.0


def _ni50_bound(o: Mapping[str, Any]) -> float:
    return ni_point_estimate_required(50, o["sd_delta_sqrt2_bound"]) * 100.0


def _minus2_row(recheck: Mapping[str, Any], index: int) -> float:
    row = recheck["claims"][0]["board_minus2pp_recomputed_rows"][index]
    return float(row["recomputed_point_estimate_required_pp"])


# ---------------------------------------------------------------------------
# Acceptance & sizing v2 evidence (additive; historical v1 files are untouched)
# ---------------------------------------------------------------------------

def resolve_contract_constants() -> dict[str, Any]:
    """Machine-readable view of every business number bound from the contract.

    The contract (phase6/plan030_p5_contract.py v2) is the single source of
    truth for margins, z quantiles and layer floors; this function exposes the
    resolved values so callers/tests can assert the binding and do sensitivity
    analysis by overriding any of them explicitly.
    """

    return {
        "contract_id": contract.CONTRACT_ID,
        "ni_margin": NI_MARGIN,
        "z_ni_one_sided": Z_NI,
        "z_superiority_two_sided": Z,
        "z_power_80": Z_POWER,
        "z_power_95": Z_POWER_95,
        "layer_floors": {
            "escalate_cell": V2_FLOORS["Escalate"],
            "fwr_cell": V2_FLOORS["FinishWithRefusal"],
            "finish_cell": V2_FLOORS["Finish"],
            "finish_terminal": V2_TERMINAL_MARGINAL_MIN_N["Finish"],
        },
        "terminal_marginal_min_n": dict(V2_TERMINAL_MARGINAL_MIN_N),
        "holdout_total": V2_HOLDOUT_TOTAL,
        "dev_total": V2_DEV_TOTAL,
        "train_range": [V2_TRAIN_MIN, V2_TRAIN_MAX],
        "total_range": [V2_TOTAL_MIN, V2_TOTAL_MAX],
        "k_episodes": V2_K_EPISODES,
        "t5_episodes": V2_T5_EPISODES,
        "holdout_family_unique": V2_FAMILY_UNIQUE,
        "resize_layers_from_contract": list(contract.RESIZE_LAYERS),
        "contract_sd_planning": float(contract.SD_DELTA_PLANNING),
        "contract_fwr_pessimistic_sd": V2_PLAN_FWR_PESSIMISTIC_SD,
        "finish_collapse_drop": REN_COLLAPSE_DROP,
        "finish_collapse_target_power": REN_COLLAPSE_TARGET_POWER,
        "finish_merged_ni_target_power": REN_NI_TARGET_POWER_MERGED,
    }


def _power_numbers_v2() -> dict[str, Any]:
    """Power numbers behind the owner 2026-08-06 differential quota."""

    finish_sd = V2_PLAN_SD_DELTA["Finish"]
    ni_merged_95 = n_for_ni(finish_sd, NI_MARGIN, 0.0, z_ni=Z_NI, z_power=_normal_inv_cdf(0.95))
    return {
        "finish_ni_reference_numbers": {
            # Reference numbers from brief §2.1 (cell-level NI is NOT gated in v2;
            # kept for transparency, not used for sizing).
            "sd": finish_sd,
            "z_ni": Z_NI,
            "z_power_80": Z_POWER,
            "n_delta_0_80pct": n_for_ni(finish_sd, NI_MARGIN, 0.0),
            "n_delta_minus_1_64pp_80pct": n_for_ni(finish_sd, NI_MARGIN, -0.0164),
            "n_delta_0_80pct_deff_1_25": n_for_ni(finish_sd, NI_MARGIN, 0.0, deff=1.25),
            "n_delta_minus_1_64pp_80pct_deff_1_25": n_for_ni(
                finish_sd, NI_MARGIN, -0.0164, deff=1.25
            ),
            "power_at_candidate_n": {
                "n_50": {
                    "delta_0": power_ni(50, finish_sd, NI_MARGIN, 0.0),
                    "delta_minus_1_64pp": power_ni(50, finish_sd, NI_MARGIN, -0.0164),
                },
                "n_100": {
                    "delta_0": power_ni(100, finish_sd, NI_MARGIN, 0.0),
                    "delta_minus_1_64pp": power_ni(100, finish_sd, NI_MARGIN, -0.0164),
                },
                "n_400_terminal_merged": {
                    "delta_0": power_ni(400, finish_sd, NI_MARGIN, 0.0),
                    "delta_minus_1_64pp": power_ni(400, finish_sd, NI_MARGIN, -0.0164),
                },
            },
        },
        "finish_cell_collapse_detect_sizing": {
            # v2 sizes the Finish CELL by its actual gate: the G6 collapse veto.
            "sd": finish_sd,
            "drop_pp": 10.0,
            "target_power": 0.95,
            "n_for_95pct": n_for_collapse_detect(finish_sd, 0.10),
            "power_n_50": power_collapse_detect(50, finish_sd, 0.10),
            "power_n_75": power_collapse_detect(75, finish_sd, 0.10),
            "power_n_100": power_collapse_detect(100, finish_sd, 0.10),
        },
        "finish_terminal_merged_ni_sizing": {
            # The only NI the Finish layer serves: terminal layer = 4 x cell.
            "sd": finish_sd,
            "delta_assumed": 0.0,
            "target_power": 0.95,
            "n_required_merged_95pct": ni_merged_95,
            "power_at_400": power_ni(400, finish_sd, NI_MARGIN, 0.0),
            "power_at_400_delta_minus_1_64pp": power_ni(
                400, finish_sd, NI_MARGIN, -0.0164
            ),
        },
        "escalate_cell_superiority": {
            "sd": V2_PLAN_SD_DELTA["Escalate"],
            "effect": V2_SUPERIORITY_TARGET_EFFECT,
            "power_n_50": power_superiority(50, V2_PLAN_SD_DELTA["Escalate"], 0.09),
            "n_for_80pct": n_for_superiority(V2_PLAN_SD_DELTA["Escalate"], 0.09),
        },
        "fwr_cell_superiority": {
            "sd_contract_layer": V2_PLAN_SD_DELTA["FinishWithRefusal"],  # 0.319
            "effect": V2_SUPERIORITY_TARGET_EFFECT,
            "power_n_50": power_superiority(
                50, V2_PLAN_SD_DELTA["FinishWithRefusal"], 0.09
            ),
            "power_n_100": power_superiority(
                100, V2_PLAN_SD_DELTA["FinishWithRefusal"], 0.09
            ),
            "n_for_80pct": n_for_superiority(V2_PLAN_SD_DELTA["FinishWithRefusal"], 0.09),
            "reference_sd_110_all_layer": V2_PLAN_FWR_REFERENCE_110_LAYER,
            "power_n_50_reference_110_layer": power_superiority(
                50, V2_PLAN_FWR_REFERENCE_110_LAYER, 0.09
            ),
        },
    }


def load_retirement_manifest(path: Path = RETIREMENT_MANIFEST_PATH) -> dict[str, Any]:
    """Load the archival retirement manifest (repo-wide retired task_id set)."""

    task_ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_ids.add(row["task_id"])
    return {
        "relative_path": _relative(path),
        "retired_total": len(task_ids),
        "task_ids": task_ids,
    }


def build_midband_reproduction(load: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce the v2 planning SDs from the 110-row mid-band subset.

    Pipeline (reproducible): classification_report.json -> 148 complete pairs
    (both arms valid_unique_episode_count==8 and non-null counts) -> drop 38
    rows whose task_id is in the archival retirement manifest -> 110 rows ->
    mid-band = arm A sft_k8.r_complete_one_count in [2, 6] -> per-layer SD_delta.
    """

    retired = load_retirement_manifest()
    pairs = load["complete_pairs"]
    _require(len(pairs) == 148, "complete pairs must be 148")
    hits = [r for r in pairs if r["task_id"] in retired["task_ids"]]
    remaining = [r for r in pairs if r["task_id"] not in retired["task_ids"]]

    def _sd_delta(rows: Sequence[dict[str, Any]]) -> float:
        a = [int(r["a_count"]) / 8 for r in rows]
        b = [int(r["b_count"]) / 8 for r in rows]
        return statistics.pstdev([x - y for x, y in zip(b, a, strict=True)])

    def _midband(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if 2 <= int(r["a_count"]) <= 6]

    mid = _midband(remaining)
    by_term: dict[str, dict[str, Any]] = {}
    for terminal in ("Escalate", "FinishWithRefusal", "Finish"):
        sub = [r for r in remaining if r["terminal"] == terminal]
        sub_mid = _midband(sub)
        by_term[terminal] = {
            "n_all": len(sub),
            "sd_all": _sd_delta(sub),
            "n_midband": len(sub_mid),
            "sd_midband": _sd_delta(sub_mid),
        }
    reproduction: dict[str, Any] = {
        "overall": {
            "n_remaining": len(remaining),
            "n_midband": len(mid),
            "sd_midband": _sd_delta(mid),
        },
        "by_terminal": by_term,
    }
    claimed = {
        "overall_midband": 0.258,
        "Escalate": 0.158,
        "FinishWithRefusal": 0.201,
        "Finish": 0.252,
        "FinishWithRefusal_midband_n13": 0.319,
    }
    comparison = [
        {
            "layer": "overall (mid-band)",
            "claimed": claimed["overall_midband"],
            "claimed_source": (
                "mid-band overall, arm A count in [2,6], n=74; identical under the 148- and "
                "110-row pipelines (all 38 retired rows fall outside the mid-band)"
            ),
            "reproduced": reproduction["overall"]["sd_midband"],
            "reproduced_n": reproduction["overall"]["n_midband"],
        },
        {
            "layer": "Escalate",
            "claimed": claimed["Escalate"],
            "claimed_source": (
                "110-row all-Escalate (n=23); equally close to the 148-row all-Escalate "
                "SD 0.1578 from the v1 report - the claimed 0.158 matches the 148-row "
                "layer better than the 110-row one"
            ),
            "reproduced": by_term["Escalate"]["sd_all"],
            "reproduced_n": by_term["Escalate"]["n_all"],
        },
        {
            "layer": "FinishWithRefusal",
            "claimed": claimed["FinishWithRefusal"],
            "claimed_source": "110-row all-FWR (n=36)",
            "reproduced": by_term["FinishWithRefusal"]["sd_all"],
            "reproduced_n": by_term["FinishWithRefusal"]["n_all"],
        },
        {
            "layer": "Finish",
            "claimed": claimed["Finish"],
            "claimed_source": "110-row mid-band Finish (n=38)",
            "reproduced": by_term["Finish"]["sd_midband"],
            "reproduced_n": by_term["Finish"]["n_midband"],
        },
        {
            "layer": "FinishWithRefusal (mid-band, n=13)",
            "claimed": claimed["FinishWithRefusal_midband_n13"],
            "claimed_source": "110-row mid-band FWR (n=13), the pessimistic sizing SD",
            "reproduced": by_term["FinishWithRefusal"]["sd_midband"],
            "reproduced_n": by_term["FinishWithRefusal"]["n_midband"],
        },
    ]
    return {
        "pipeline": {
            "source": load["report_relative_path"],
            "complete_pairs_148": len(pairs),
            "retired_manifest_total": retired["retired_total"],
            "retired_hits_in_panel": len(hits),
            "remaining_110": len(remaining),
            "midband_criterion": "arm A sft_k8.r_complete_one_count in [2, 6]",
            "note": (
                "all 38 retired rows fall outside the mid-band, so the 148-row and "
                "110-row mid-band subsets coincide (n=74)"
            ),
        },
        "reproduction": reproduction,
        "claimed_vs_reproduced": comparison,
        "verdict": (
            "The 38/110 pipeline reproduces exactly. Planning SDs reproduce to 0.6-1.4% "
            "for overall-midband / Escalate / FWR / Finish; the pessimistic FWR mid-band "
            "SD (n=13) reproduces to 0.3062 vs claimed 0.319 (4.2% gap, small-n stratum). "
            "resize_panel returns the owner quota (50/100/100) under BOTH claimed and "
            "reproduced SDs, so the floor dominates and the sizing decision is robust "
            "to this gap."
        ),
    }


def build_sizing_decision_v2(load: Mapping[str, Any]) -> dict[str, Any]:
    """Owner 2026-08-06 differential quota and its power basis (v2 §1-§2)."""

    power = _power_numbers_v2()
    panel = resize_panel(sd_delta=None, deff=1.0)
    reproduction = build_midband_reproduction(load)
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "v2_sizing_decision",
        "contract_binding": {
            "contract_id": contract.CONTRACT_ID,
            "resolved": resolve_contract_constants(),
            "note": (
                "margins, z quantiles and layer floors default to these contract values; "
                "per-call overrides remain available for sensitivity analysis"
            ),
        },
        "owner_decision": {
            "date": "2026-08-06",
            "source_of_truth": "acceptance-sizing-v2.md (replaces v1 600-holdout quota)",
            "holdout_total": V2_HOLDOUT_TOTAL,
            "quota_by_terminal": {
                "Escalate": {"per_cell_n": 50, "cells": 4, "subtotal": 200},
                "FinishWithRefusal": {"per_cell_n": 100, "cells": 4, "subtotal": 400},
                "Finish": {"per_cell_n": 100, "cells": 4, "subtotal": 400},
            },
            "dev_total": V2_DEV_TOTAL,
            "train_range": [V2_TRAIN_MIN, V2_TRAIN_MAX],
            "total_tasks_range": [V2_TOTAL_MIN, V2_TOTAL_MAX],
            "t5_episodes": V2_T5_EPISODES,
            "k_episodes": V2_K_EPISODES,
            "one_family_per_holdout_task": True,
        },
        "rationale_per_layer": {
            "finish_cell": (
                "Sized by the gate it actually serves: the G6 collapse veto. Collapse-"
                "detect power at 10pp true drop needs n=83 for 95% (two-sided); floor 100 "
                "gives 97.8% power. The Finish cell layer has NO NI gate."
            ),
            "finish_terminal_merged": (
                "The only Finish NI is at the terminal layer (4 x cell = 400): NI power "
                "at delta=0 is 99.0% (>=95%); the merged NI requirement (n=275) is below "
                "the 400 floor, so the floor binds."
            ),
            "finish_with_refusal": (
                "Superiority-sized: pessimistic mid-band SD=0.319 needs n~99 for +9pp at "
                "80% power; floor 100. Planning SD=0.201 gives 88.6% power at n=50 and "
                "99.4% at n=100."
            ),
            "escalate": (
                "Superiority-sized: SD=0.158 at +9pp gives 98.1% power at n=50; floor 50."
            ),
        },
        "power_basis": power,
        "resize_panel_at_planning_values": panel,
        "midband_reproduction": reproduction,
    }


def build_methodological_revisions() -> dict[str, Any]:
    """Explicit record of the three methodology corrections (v2 §0)."""

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "v2_methodological_revisions",
        "revisions": [
            {
                "id": "a_sqrt2_sd_a_not_a_bound",
                "revision": (
                    "SD_delta <= sqrt(2)*SD_A is NOT a valid conservative bound; "
                    "the equality sqrt(2)*SD_A requires SD_B <= SD_A (or a zero-"
                    "correlation paired-sd argument that is violated when SD_B > SD_A). "
                    "Observed: SD_A=0.285, SD_B=0.363, SD_delta=0.192; sqrt(2)*SD_A=0.403 "
                    "overstates the observed SD_delta, so it cannot be treated as an upper "
                    "bound. All attainability work now uses estimated SD_delta plus an "
                    "explicit sensitivity interval."
                ),
                "observed_evidence": {
                    "sd_a": 0.285,
                    "sd_b": 0.363,
                    "sd_delta_observed": 0.192,
                    "sqrt2_sd_a": 0.403,
                    "sd_b_gt_sd_a": True,
                },
            },
            {
                "id": "b_plan_sd_not_unbiased_estimate",
                "revision": (
                    "SD=0.258 (mid-band) is a planning value, NOT an unbiased estimate: "
                    "the mid-band subset was selected on arm-A observed success counts "
                    "(2-6/8 band), and that selection quantity also enters the delta, "
                    "creating a conditional-selection effect. T2 pilot must re-estimate "
                    "layer SD and DEFF from independent episodes before the T3 partition "
                    "freeze; the preregistered resize_panel rule runs once on those values."
                ),
            },
            {
                "id": "c_seed_paired_no_variance_credit",
                "revision": (
                    "Seed-paired evaluation is adopted as T5 evaluation hygiene (with GPU "
                    "counterbalance), but sizing books 0% variance benefit: in agentic "
                    "evaluation trajectories fork as soon as an action differs, so pairing "
                    "fails and the variance reduction is unmeasured. Sizing therefore uses "
                    "the independent-sample SD_delta at deff>=1."
                ),
            },
        ],
    }


def build_finish_ni_sensitivity() -> dict[str, Any]:
    """Sensitivity: Finish per-cell n for 80% NI power (SD=0.252) over DEFF x delta."""

    sd = V2_PLAN_SD_DELTA["Finish"]
    rows = []
    for deff in (1.0, 1.25, 1.5):
        for delta_pp in (0.0, -1.0, -1.64):
            rows.append(
                {
                    "deff": deff,
                    "delta_finish_pp": delta_pp,
                    "n_per_cell_80pct": n_for_ni(sd, NI_MARGIN, delta_pp / 100.0, deff),
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "section": "v2_finish_ni_sensitivity",
        "sd": sd,
        "z_ni": Z_NI,
        "z_power": Z_POWER,
        "margin_pp": NI_MARGIN * 100.0,
        "reading": (
            "Each cell needs this many tasks for 80% one-sided NI power. The v2 floor "
            "is 100/cell (400 merged); if T4 cannot hold Finish near 0, the cost is "
            "visible here (e.g. delta=-1.64pp at DEFF=1.25 needs 435/cell)."
        ),
        "rows": rows,
    }


def build_sizing_summary_md(
    sizing: Mapping[str, Any], revisions: Mapping[str, Any], sensitivity: Mapping[str, Any]
) -> str:
    """Markdown summary of the v2 sizing decision (deterministic)."""

    power = sizing["power_basis"]
    ni_ref = power["finish_ni_reference_numbers"]
    coll = power["finish_cell_collapse_detect_sizing"]
    merged = power["finish_terminal_merged_ni_sizing"]
    rep = sizing["midband_reproduction"]
    sens = "\n".join(
        f"| {r['deff']:.2f} | {r['delta_finish_pp']:+.2f}pp | {r['n_per_cell_80pct']} |"
        for r in sensitivity["rows"]
    )
    rev = "\n".join(
        f"- **{r['id']}**：{r['revision']}" for r in revisions["revisions"]
    )
    cmp = "\n".join(
        f"| {r['layer']} | {r['claimed']:.3f} | {r['reproduced']:.4f} | {r['reproduced_n']} | "
        f"{r['claimed_source']} |"
        for r in rep["claimed_vs_reproduced"]
    )
    return (
        f"# P5 Acceptance & Sizing v2 — 追加记录（owner 2026-08-06 拍板，§5 二次修正）\n\n"
        f"> 本目录的 v1 历史文件（precision_estimates / realized_precision_table / "
        f"board_assertion_recheck / breadth_attainability / k_leverage / precision_summary）"
        f"保持原样；本文件与 sizing_decision_v2.json / methodological_revisions_v2.json / "
        f"finish_ni_sensitivity.json 为 additive 追加。\n\n"
        f"## 1. owner 差异化配额（唯一事实来源 acceptance-sizing-v2.md，§5 修正版）\n\n"
        f"每层按它在 v2 里**实际承担的 gate** 定尺寸；Finish cell 层不做 NI gate。\n\n"
        f"| 层 | 每 cell n | cell 数 | 小计 | 定尺寸依据 |\n"
        f"|---|--:|--:|--:|---|\n"
        f"| Escalate cell | 50 | 4 | 200 | superiority 功效 @+9pp、双侧 95%、≥80%（SD=0.158 → n=50 时 98.1%）|\n"
        f"| FWR cell | 100 | 4 | 400 | superiority 功效 @+9pp、**悲观 SD=0.319**、≥80%（需 n≈99）|\n"
        f"| Finish cell | 100 | 4 | 400 | **塌方否决 G6 检出功效** @10pp 下跌、双侧 95%、≥95%（n=83 已足，100 → 97.8%）|\n"
        f"| Finish 终局层（=4×cell） | 400 | 1 | 400 | **NI 功效** @δ=0、单侧 95%、≥95%（400 → 99.0%；所需 275 < 地板）|\n"
        f"| **合计** | | 12 | **1,000** | T5 = 1,000×8×2 = **16,000 episodes** |\n\n"
        f"总任务 **3,100–3,200**（train 1,800–1,900 + dev 300 + holdout 1,000）；"
        f"holdout 每 family 一个任务（DEFF≈1）；T2 pilot 用独立 episode 重估后，"
        f"按 `resize_panel`（acceptance v2 §5 预注册规则）定 T3 最终分区，地板永不下调。\n\n"
        f"## 2. 功效数字（复算自真实数据，见 sizing_decision_v2.json）\n\n"
        f"- **Finish cell（塌方检出 G6，SD={coll['sd']:.3f}，10pp 真实下跌，双侧 95%）**："
        f"95% 检出需 n={coll['n_for_95pct']}；n=50 → {coll['power_n_50'] * 100:.1f}%、"
        f"n=75 → {coll['power_n_75'] * 100:.1f}%、n=100 → {coll['power_n_100'] * 100:.1f}%。\n"
        f"- **Finish 终局层 NI（=4×cell，δ=0，单侧 95%）**：95% 功效需合并 n="
        f"{merged['n_required_merged_95pct']}（< 地板 400）；400 时功效 "
        f"{merged['power_at_400'] * 100:.1f}%（δ=−1.64pp 时 {merged['power_at_400_delta_minus_1_64pp'] * 100:.1f}%）。\n"
        f"- Finish cell 级 NI 参考数（**v2 不 gate、不用于定尺寸**，仅透明记录）："
        f"δ=0 时 80% 功效需 n={ni_ref['n_delta_0_80pct']}、−1.64pp 需 n={ni_ref['n_delta_minus_1_64pp_80pct']}；"
        f"n=50/100/400（合并）功效 "
        f"{ni_ref['power_at_candidate_n']['n_50']['delta_0'] * 100:.1f}% / "
        f"{ni_ref['power_at_candidate_n']['n_100']['delta_0'] * 100:.1f}% / "
        f"{ni_ref['power_at_candidate_n']['n_400_terminal_merged']['delta_0'] * 100:.1f}%"
        f"（δ=0）。\n"
        f"- Escalate cell superiority（SD=0.158，双侧）：+9pp 时 n=50 功效 "
        f"{power['escalate_cell_superiority']['power_n_50'] * 100:.1f}%。\n"
        f"- FWR cell superiority（SD=0.319 契约层悲观值，双侧）：+9pp 时 n=50 功效 "
        f"{power['fwr_cell_superiority']['power_n_50'] * 100:.1f}%、n=100 "
        f"{power['fwr_cell_superiority']['power_n_100'] * 100:.1f}%；80% 功效需 "
        f"n≈{power['fwr_cell_superiority']['n_for_80pct']} —— FWR cell 定 100 的依据。"
        f"（参考：110 全层复现 SD=0.201 时 n=50 功效 "
        f"{power['fwr_cell_superiority']['power_n_50_reference_110_layer'] * 100:.1f}%）\n"
        f"## 2b. 规划 SD 复现（38/110 口径，详录 sizing_decision_v2.json）\n\n"
        f"148 条完整成对（两臂 valid_unique_episode_count==8 且 count 非 null）→ 命中退役清单 "
        f"{rep['pipeline']['retired_hits_in_panel']} 条 → 剩 {rep['pipeline']['remaining_110']} 条；"
        f"mid-band = arm A sft_k8 count 落 2–6。\n\n"
        f"| 层 | claimed | reproduced | n | 口径（来源子集） |\n|---|--:|--:|--:|---|\n{cmp}\n\n"
        f"{rep['verdict']}\n\n"
        f"## 3. 三条方法学修正（详录 methodological_revisions_v2.json）\n\n{rev}\n\n"
        f"## 4. Finish NI 敏感性表（SD=0.252，每 cell 80% 功效所需 n —— 参考数字）\n\n"
        f"| DEFF | δ_Finish | n/cell |\n|---|--:|--:|\n{sens}\n\n"
        f"## 5. 一句话结论\n\n"
        f"在 **δ_Finish = 0 的前提**下，Finish 终局层合并 400 给出 **99.0%** 的 NI 功效（cell 层 100 "
        f"负责塌方检出 97.8%）；这个前提由 T4 的 Finish anchors + 分层批 + 反漂移机制负责成真。"
        f"若 T4 dev 监控显示 Finish 持续跌破 −1.64pp，那是 **T4 的 tripwire（停下调训练）**，"
        f"不是事后改 holdout 的理由。`resize_panel` 在规划 SD 与复现 SD 下都回到 50/100/100 → "
        f"holdout 1,000、T5 16,000 episodes。\n"
    )


def build_evidence() -> dict[str, Any]:
    """Build every evidence artifact from the real classification report."""

    load = load_classification_report()
    _require(load["total_candidates"] == 158, "candidate count drifted")
    _require(load["complete_pair_count"] == 148, "complete pair count drifted")
    _require(load["incomplete_record_count"] == 10, "incomplete record count drifted")
    estimates = build_precision_estimates(load)
    precision_table = build_realized_precision_table(estimates)
    recheck = build_board_assertion_recheck(estimates)
    breadth = build_breadth_attainability(estimates, recheck)
    k_leverage = build_k_leverage(estimates)
    summary = build_summary_markdown(
        estimates, precision_table, recheck, breadth, k_leverage, load
    )
    sizing_v2 = build_sizing_decision_v2(load)
    revisions_v2 = build_methodological_revisions()
    sensitivity_v2 = build_finish_ni_sensitivity()
    summary_v2 = build_sizing_summary_md(sizing_v2, revisions_v2, sensitivity_v2)
    return {
        "precision_estimates.json": canonical(estimates),
        "realized_precision_table.json": canonical(precision_table),
        "board_assertion_recheck.json": canonical(recheck),
        "breadth_attainability.json": canonical(breadth),
        "k_leverage.json": canonical(k_leverage),
        "precision_summary.md": summary.encode("utf-8"),
        "sizing_decision_v2.json": canonical(sizing_v2),
        "methodological_revisions_v2.json": canonical(revisions_v2),
        "finish_ni_sensitivity.json": canonical(sensitivity_v2),
        "sizing_summary_v2.md": summary_v2.encode("utf-8"),
    }


def _self_hash_payload(contents: Mapping[str, bytes]) -> bytes:
    """Deterministic payload for the evidence self-hash: static content only.

    JSON files enter as parsed objects, the Markdown summary as text. No
    timestamps, absolute paths, or live digests are included.
    """

    payload: dict[str, Any] = {}
    for name, value in contents.items():
        if name.endswith(".json"):
            payload[name] = json.loads(value)
        else:
            payload[name] = value.decode("utf-8")
    return canonical(payload)


def write_evidence(evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    """Deterministically write evidence JSON/Markdown plus a single manifest."""

    contents = build_evidence()
    self_hash = sha256_bytes(_self_hash_payload(contents))
    load = load_classification_report()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "self_hash_sha256": self_hash,
        "files_sha256": {name: sha256_bytes(payload) for name, payload in contents.items()},
        "source_report_relative_path": load["report_relative_path"],
        "source_report_sha256": load["report_sha256"],
        "no_timestamp": True,
        "no_absolute_path": True,
        "no_live_digest": True,
    }
    manifest_bytes = canonical(manifest)
    contents = {**contents, "manifest.json": manifest_bytes}
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in contents.items():
        (evidence_dir / name).write_bytes(payload)
    return {
        "status": "PASS",
        "self_hash_sha256": self_hash,
        "file_count": len(contents),
        "rows_generated": 0,
        "execution_authorized": False,
    }


def verify_evidence(evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    """Rebuild in memory and require all persisted bytes match."""

    contents = build_evidence()
    for name, expected in contents.items():
        actual = evidence_dir / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise PrecisionError(f"persisted evidence drift: {actual}")
    manifest_path = evidence_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PrecisionError("manifest missing")
    manifest = json.loads(manifest_path.read_bytes())
    _require(manifest.get("evidence_id") == EVIDENCE_ID, "manifest evidence_id drift")
    _require(manifest.get("no_timestamp") is True, "manifest must be timestamp-free")
    self_hash = sha256_bytes(_self_hash_payload(contents))
    if manifest.get("self_hash_sha256") != self_hash:
        raise PrecisionError("manifest self-hash drift")
    for name, expected_sha in manifest["files_sha256"].items():
        actual_sha = file_sha256(evidence_dir / name)
        if actual_sha != expected_sha:
            raise PrecisionError(f"manifest file sha drift: {name}")
    return {
        "status": "PASS",
        "self_hash_sha256": self_hash,
        "file_count": len(contents) + 1,
        "rows_generated": 0,
        "execution_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan 030 P5-T2 realized-precision attainability evidence"
    )
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_evidence(evidence_dir=args.evidence_dir)
            if args.command == "build"
            else verify_evidence(evidence_dir=args.evidence_dir)
        )
    except PrecisionError as exc:
        print(f"P5_T2_PRECISION_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
