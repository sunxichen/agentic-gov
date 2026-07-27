"""Plan030 S1 hard_val dual-checkpoint report layer (CPU only).

Thin adapter over ``phase6.paired_checkpoint_eval`` bootstrap / paired deltas.
Adds required stratification by action × trigger_family × family_bucket × validity.
Never pools valid and invalid tasks into a single 0/N summary.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.paired_checkpoint_eval import (
    ARM_FINAL as PAIRED_ARM_FINAL,
)
from phase6.paired_checkpoint_eval import (
    ARM_SFT as PAIRED_ARM_SFT,
)
from phase6.paired_checkpoint_eval import (
    compute_task_paired_deltas,
    family_clustered_bootstrap_ci,
)
from phase6.plan030_s1_hardval_eval_freeze import (
    ARMS,
    C15_ARM_ID,
    HELD_OUT_TRIGGER_FAMILIES,
    PANEL_COUNT,
    SFT_ARM_ID,
    TRAINED_TRIGGER_FAMILIES,
    K,
    family_bucket,
)
from phase6.sr5_final_reward_v3_k8_runtime import _canonical, _sha

REPORT_VERSION = "plan030-s1-hardval-eval-report-1.0"
ARM_SFT = SFT_ARM_ID
ARM_C15 = C15_ARM_ID

# paired_checkpoint_eval freezes historical arm labels; map only at the boundary.
_PAIRED_COMPAT_NOTE = (
    "paired_checkpoint_eval uses arm labels sft_start/t4r2_final and DEFAULT_K=16; "
    "this module maps sft→sft_start and c15→t4r2_final at the bootstrap boundary only, "
    "and always passes explicit k=8. The historical module is not modified."
)


class HardValS1ReportError(RuntimeError):
    """Fail-closed report contract violation."""


def classify_family_bucket(trigger_family: str) -> str:
    return family_bucket(trigger_family)


def stratify_key(
    *,
    expected_terminal_action: str,
    trigger_family: str,
    validity: str,
) -> tuple[str, str, str, str]:
    bucket = classify_family_bucket(trigger_family)
    return (str(expected_terminal_action), str(trigger_family), bucket, str(validity))


def assert_no_validity_mix(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail if any aggregation input mixes valid and invalid without separation."""

    by_stratum: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        action = str(row.get("expected_terminal_action") or row.get("terminal") or "")
        family = str(row.get("trigger_family") or "")
        validity = str(row.get("validity") or "valid")
        by_stratum[(action, family, family_bucket(family))].add(validity)
    mixed = {key: sorted(vals) for key, vals in by_stratum.items() if len(vals) > 1}
    if mixed:
        raise HardValS1ReportError(f"validity mix inside action×family strata (forbidden): {mixed}")


def aggregate_stratum_rates(
    task_rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    k: int = K,
) -> list[dict[str, Any]]:
    """Per-task success rates, then stratum means — never cross-validity pool."""

    if k < 1:
        raise HardValS1ReportError(f"k must be >= 1, got {k}")
    assert_no_validity_mix(task_rows)

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in task_rows:
        if str(row.get("checkpoint_arm") or row.get("arm") or arm) != arm:
            continue
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise HardValS1ReportError("detail row missing task_id")
        by_task[tid].append(row)

    rates: list[dict[str, Any]] = []
    for tid, rows in sorted(by_task.items()):
        if len(rows) != k:
            raise HardValS1ReportError(
                f"arm={arm!r} task_id={tid!r} has {len(rows)} rollouts, expected K={k}"
            )
        successes = 0
        hard_v = 0
        for row in rows:
            ss = row.get("strict_success")
            if isinstance(ss, bool) or (isinstance(ss, (int, float)) and ss in (0, 1)):
                successes += int(ss)
            else:
                raise HardValS1ReportError(
                    f"arm={arm!r} task_id={tid!r} invalid strict_success={ss!r}"
                )
            term = str(row.get("terminated_by") or "")
            fc = str(row.get("failure_class") or "")
            if term == "hard_violation" or "hard_violation" in fc.lower():
                hard_v += 1
        meta = rows[0]
        family = str(meta.get("trigger_family") or "other")
        validity = str(meta.get("validity") or "valid")
        terminal = str(meta.get("expected_terminal_action") or meta.get("terminal") or "unknown")
        rates.append(
            {
                "task_id": tid,
                "arm": arm,
                "success_count": successes,
                "hard_violation_count": hard_v,
                "rollouts_per_task": k,
                "rollout_success_rate": successes / k,
                "hard_violation_rate": hard_v / k,
                "cluster_id": meta.get("cluster_id") or meta.get("family_id") or f"singleton:{tid}",
                "trigger_family": family,
                "family_bucket": classify_family_bucket(family),
                "validity": validity,
                "expected_terminal_action": terminal,
                "task_type": meta.get("task_type"),
            }
        )
    return rates


def build_stratum_summary(
    rates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Mean task-level success by action × family × bucket × validity."""

    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rates:
        key = stratify_key(
            expected_terminal_action=str(row["expected_terminal_action"]),
            trigger_family=str(row["trigger_family"]),
            validity=str(row["validity"]),
        )
        groups[key].append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(groups):
        rows = groups[key]
        validities = {str(r["validity"]) for r in rows}
        if len(validities) != 1:
            raise HardValS1ReportError(f"mixed validity in stratum {key}: {validities}")
        n = len(rows)
        mean_success = sum(float(r["rollout_success_rate"]) for r in rows) / n
        mean_hard = sum(float(r["hard_violation_rate"]) for r in rows) / n
        out.append(
            {
                "expected_terminal_action": key[0],
                "trigger_family": key[1],
                "family_bucket": key[2],
                "validity": key[3],
                "n_tasks": n,
                "mean_rollout_success_rate": mean_success,
                "mean_hard_violation_rate": mean_hard,
            }
        )
    return out


def build_family_bucket_report(
    *,
    sft_rates: Sequence[Mapping[str, Any]],
    c15_rates: Sequence[Mapping[str, Any]],
    k: int = K,
    n_bootstrap: int = 10_000,
    seed: int = 20260727,
) -> dict[str, Any]:
    """Paired SFT vs C15 report with trained / held-out / other buckets."""

    for row in list(sft_rates) + list(c15_rates):
        if str(row.get("validity") or "valid") != "valid":
            # Explicit: invalid tasks must not enter primary paired summaries.
            raise HardValS1ReportError(
                "invalid-validity rows forbidden in primary paired report; "
                "keep them in a separate observational block"
            )

    assert_no_validity_mix(list(sft_rates) + list(c15_rates))

    sft_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c15_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sft_rates:
        sft_by_bucket[str(row["family_bucket"])].append(dict(row))
    for row in c15_rates:
        c15_by_bucket[str(row["family_bucket"])].append(dict(row))

    bucket_blocks: dict[str, Any] = {}
    for bucket in sorted(set(sft_by_bucket) | set(c15_by_bucket)):
        sft_rows = sft_by_bucket.get(bucket, [])
        c15_rows = c15_by_bucket.get(bucket, [])
        if not sft_rows and not c15_rows:
            continue
        # Align task sets within bucket.
        sft_ids = {str(r["task_id"]) for r in sft_rows}
        c15_ids = {str(r["task_id"]) for r in c15_rows}
        if sft_ids != c15_ids:
            raise HardValS1ReportError(
                f"bucket={bucket!r} arm task sets differ: "
                f"only_sft={sorted(sft_ids - c15_ids)[:5]} "
                f"only_c15={sorted(c15_ids - sft_ids)[:5]}"
            )
        if not sft_ids:
            continue
        # Map into paired_checkpoint_eval's frozen arm vocabulary at the boundary only.
        sft_norm = []
        c15_norm = []
        for r in sft_rows:
            nr = dict(r)
            nr["panel"] = bucket
            nr["arm"] = PAIRED_ARM_SFT
            sft_norm.append(nr)
        for r in c15_rows:
            nr = dict(r)
            nr["panel"] = bucket
            nr["arm"] = PAIRED_ARM_FINAL
            c15_norm.append(nr)
        deltas = compute_task_paired_deltas(
            sft_rates=sft_norm,
            final_rates=c15_norm,
            k=k,
            panel=bucket,
            required_task_ids=sft_ids,
        )
        renamed = []
        for d in deltas:
            renamed.append(
                {
                    **d,
                    "c15_success_count": d["final_success_count"],
                    "c15_rollout_success_rate": d["final_rollout_success_rate"],
                    "delta_c15_minus_sft": d["delta_rollout_success_rate"],
                }
            )
        ci = family_clustered_bootstrap_ci(
            renamed,
            n_bootstrap=n_bootstrap,
            seed=seed,
            value_key="delta_rollout_success_rate",
        )
        family_counts = Counter(str(r.get("trigger_family") or "other") for r in sft_rows)
        action_counts = Counter(
            str(r.get("expected_terminal_action") or "unknown") for r in sft_rows
        )
        bucket_blocks[bucket] = {
            "n_tasks": len(sft_ids),
            "trigger_family_counts": dict(sorted(family_counts.items())),
            "action_counts": dict(sorted(action_counts.items())),
            "mean_sft_success_rate": sum(float(r["rollout_success_rate"]) for r in sft_rows)
            / len(sft_rows),
            "mean_c15_success_rate": sum(float(r["rollout_success_rate"]) for r in c15_rows)
            / len(c15_rows),
            "paired_delta_bootstrap": ci,
            "stratum_summary_sft": build_stratum_summary(sft_rows),
            "stratum_summary_c15": build_stratum_summary(c15_rows),
        }

    return {
        "report_version": REPORT_VERSION,
        "report_type": "plan030_s1_hardval_sft_vs_c15",
        "k": k,
        "arms": list(ARMS),
        "trained_families": sorted(TRAINED_TRIGGER_FAMILIES),
        "held_out_families": sorted(HELD_OUT_TRIGGER_FAMILIES),
        "buckets": bucket_blocks,
        "stratum_summary_sft_all": build_stratum_summary(list(sft_rates)),
        "stratum_summary_c15_all": build_stratum_summary(list(c15_rates)),
        "pooling_policy": {
            "valid_and_invalid": "FORBIDDEN_SAME_SUMMARY",
            "trained_and_held_out": "SEPARATE_BUCKET_BLOCKS_REQUIRED",
            "action_classes": "STRATIFY_BY_EXPECTED_TERMINAL_ACTION",
        },
        "bootstrap_source": "phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci",
        "paired_checkpoint_eval_compat": _PAIRED_COMPAT_NOTE,
        "note": (
            "Primary scientific question: does C15 improve held_out family "
            "buckets vs SFT on hard_val_v1_prime (176), not only trained families."
        ),
    }


def build_report_from_detail(
    *,
    sft_detail: Sequence[Mapping[str, Any]],
    c15_detail: Sequence[Mapping[str, Any]],
    k: int = K,
    n_bootstrap: int = 10_000,
    seed: int = 20260727,
) -> dict[str, Any]:
    sft_rates = aggregate_stratum_rates(sft_detail, arm=ARM_SFT, k=k)
    c15_rates = aggregate_stratum_rates(c15_detail, arm=ARM_C15, k=k)
    return build_family_bucket_report(
        sft_rates=sft_rates,
        c15_rates=c15_rates,
        k=k,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def dry_run_synthetic_report(
    *,
    n_tasks: int = 4,
    k: int = 2,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Fixture-backed executability check without real K8 results."""

    families = [
        ("bank_not_linked", "trained", "Escalate"),
        ("frozen_observable", "held_out", "Escalate"),
        ("contract_buyer_mismatch", "held_out", "Escalate"),
        ("other", "other", "Finish"),
    ]
    sft_detail: list[dict[str, Any]] = []
    c15_detail: list[dict[str, Any]] = []
    for i in range(n_tasks):
        fam, bucket, terminal = families[i % len(families)]
        tid = f"dry_{i}_{fam}"
        for ri in range(k):
            sft_ok = 1 if ri == 0 else 0
            c15_ok = 1
            base = {
                "task_id": tid,
                "rollout_index": ri,
                "trigger_family": fam,
                "family_bucket": bucket,
                "validity": "valid",
                "expected_terminal_action": terminal,
                "task_type": "dry_run",
                "family_id": f"fam_{fam}",
                "terminated_by": "terminal_action",
                "failure_class": "",
            }
            sft_detail.append(
                {
                    **base,
                    "checkpoint_arm": ARM_SFT,
                    "strict_success": sft_ok,
                }
            )
            c15_detail.append(
                {
                    **base,
                    "checkpoint_arm": ARM_C15,
                    "strict_success": c15_ok,
                }
            )
    report = build_report_from_detail(
        sft_detail=sft_detail,
        c15_detail=c15_detail,
        k=k,
        n_bootstrap=n_bootstrap,
        seed=20260727,
    )
    report["dry_run"] = True
    report["panel_count_expected_when_live"] = PANEL_COUNT
    return report


def validate_invalid_not_pooled_fixture() -> dict[str, Any]:
    """Demonstrate fail-closed rejection when invalid rows enter primary report."""

    sft_rates = [
        {
            "task_id": "valid_1",
            "arm": ARM_SFT,
            "success_count": 4,
            "hard_violation_count": 0,
            "rollouts_per_task": 8,
            "rollout_success_rate": 0.5,
            "hard_violation_rate": 0.0,
            "cluster_id": "c1",
            "trigger_family": "bank_not_linked",
            "family_bucket": "trained",
            "validity": "valid",
            "expected_terminal_action": "Escalate",
        },
        {
            "task_id": "invalid_1",
            "arm": ARM_SFT,
            "success_count": 0,
            "hard_violation_count": 0,
            "rollouts_per_task": 8,
            "rollout_success_rate": 0.0,
            "hard_violation_rate": 0.0,
            "cluster_id": "c2",
            "trigger_family": "frozen_unobservable",
            "family_bucket": "invalid",
            "validity": "invalid",
            "expected_terminal_action": "Escalate",
        },
    ]
    c15_rates = [
        {**sft_rates[0], "arm": ARM_C15, "success_count": 6, "rollout_success_rate": 0.75},
        {**sft_rates[1], "arm": ARM_C15},
    ]
    try:
        build_family_bucket_report(sft_rates=sft_rates, c15_rates=c15_rates, k=8)
    except HardValS1ReportError as exc:
        return {"rejected": True, "error": str(exc)}
    return {"rejected": False, "error": None}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="synthetic fixture report (no K8 inputs)",
    )
    parser.add_argument("--sft-detail", type=Path, default=None)
    parser.add_argument("--c15-detail", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)

    if args.dry_run:
        report = dry_run_synthetic_report(k=min(args.k, 2), n_bootstrap=min(args.n_bootstrap, 500))
        report["invalid_pooling_guard"] = validate_invalid_not_pooled_fixture()
    else:
        if args.sft_detail is None or args.c15_detail is None:
            raise SystemExit("provide --sft-detail and --c15-detail, or use --dry-run")
        sft_rows = [
            json.loads(line)
            for line in args.sft_detail.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        c15_rows = [
            json.loads(line)
            for line in args.c15_detail.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = build_report_from_detail(
            sft_detail=sft_rows,
            c15_detail=c15_rows,
            k=args.k,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    payload = _canonical(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        print(
            json.dumps(
                {
                    "status": "WRITTEN",
                    "path": str(args.output),
                    "sha256": _sha(payload),
                    "dry_run": bool(args.dry_run),
                },
                sort_keys=True,
            )
        )
    else:
        print(payload.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
