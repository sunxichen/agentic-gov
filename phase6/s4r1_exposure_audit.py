"""S4-R1 deterministic exposure audit for frozen S4/T8 evidence.

Joins exactly the analytical 400 selection rows to frozen manifests, the
learnability-v2 route, and probe sidecars. A task-id DC prefix is reported
only as a concept/template prefix; formal family statistics use manifest
family_id only (A5-3).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

EXPECTED = {
    "selected": 400,
    "gradient": 349,
    "loan": 294,
    "t7_hard": 60,
    "seven_prefix": 206,
    "route_core": 858,
    "route_seven_prefix_core": 437,
    "route_hard_v1_core": 207,
}
SEVEN_PREFIXES = (
    "stage_d_p3_main_main_DC-04",
    "stage_d_p3_main_main_DC-05",
    "stage_d_p3_main_main_DC-06",
    "stage_d_p3_main_main_DC-15",
    "stage_d_p3_main_main_DC-16",
    "stage_d_p3_main_main_DC-18",
    "stage_d_p3_main_main_DC-28",
)

DEFAULT_PATHS: dict[str, str] = {
    "selection": "phase6/artifacts/s4_cuda_evidence/t8_b2_run/selection_audit.last8_per_step.jsonl",
    "stream1_manifest": "phase3/datasets/stream1_v1.0/splits/train/agent_sft_train.manifest.jsonl",
    "t7_manifest": "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/classification/training_manifest.jsonl",
    "route": "phase6/artifacts/learnability_v2/learnability_v2_route.jsonl",
    "t2_sidecar": "phase6/runs/t2_full_pool_probe_20260714_195755/learnability_sidecar_merged.jsonl",
    "t7_sidecar": "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/merged/learnability_sidecar.jsonl",
    "r3_sidecar": "phase6/artifacts/learnability_v2/r3_overlay_sidecar.jsonl",
    "history": "phase6/artifacts/s4_cuda_evidence/t8_b2_run/art/history.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def index_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {row["task_id"]: row for row in read_jsonl(path) if isinstance(row.get("task_id"), str)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix(task_id: str) -> str | None:
    """Return a stage concept/template prefix, never a formal family id."""
    for stem in ("stage_d_p3_main_main_DC-", "stage_b_main_DC-"):
        if task_id.startswith(stem):
            base, sep, suffix = task_id.rpartition("_")
            return base if sep and suffix.isdigit() else None
    return None


def counter(values: Iterable[str | None]) -> Counter[str]:
    return Counter(value for value in values if isinstance(value, str) and value)


def hhi(counts: Mapping[str, int]) -> float:
    total = sum(counts.values())
    return sum(value * value for value in counts.values()) / total**2 if total else 0.0


def top_share(counts: Mapping[str, int], k: int, denominator: int | None = None) -> float:
    total = sum(counts.values()) if denominator is None else denominator
    return sum(sorted(counts.values(), reverse=True)[:k]) / total if total else 0.0


def effective_count(counts: Mapping[str, int]) -> float:
    value = hhi(counts)
    return 1.0 / value if value else 0.0


def join_rows(
    paths: Mapping[str, str] = DEFAULT_PATHS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Join exact audit rows to frozen manifest/route/sidecar provenance."""
    stream1 = index_jsonl(Path(paths["stream1_manifest"]))
    t7_manifest = index_jsonl(Path(paths["t7_manifest"]))
    route = index_jsonl(Path(paths["route"]))
    sidecars = {
        **index_jsonl(Path(paths["t2_sidecar"])),
        **index_jsonl(Path(paths["t7_sidecar"])),
        **index_jsonl(Path(paths["r3_sidecar"])),
    }
    rows: list[dict[str, Any]] = []
    for audit in read_jsonl(Path(paths["selection"])):
        task_id = audit["task_id"]
        manifest = stream1.get(task_id) or t7_manifest.get(task_id)
        source_manifest = "stream1_train_manifest" if task_id in stream1 else "t7_training_manifest"
        route_row = route.get(task_id)
        if manifest is None or route_row is None or task_id not in sidecars:
            raise ValueError(f"incomplete frozen join for {task_id}")
        rows.append(
            {
                **audit,
                "task_type": manifest.get("task_type"),
                "expected_terminal_action": manifest.get("expected_terminal_action"),
                "formal_family_id": manifest.get("family_id"),
                "formal_family_source": source_manifest,
                "concept_template_prefix": prefix(task_id),
                "decision_concept_primary": manifest.get("decision_concept_primary")
                or manifest.get("concept_id"),
                "synthesis_dimension": manifest.get("synthesis_dimension"),
                "pair_id": manifest.get("pair_id"),
                "naturalization_of": manifest.get("naturalization_of"),
                "route_source": route_row.get("source"),
                "route_probe": {
                    "k": route_row.get("k"),
                    "success_count": route_row.get("success_count"),
                    "pass_rate": route_row.get("pass_rate"),
                    "r3_k": route_row.get("r3_k"),
                    "r3_success_count": route_row.get("r3_success_count"),
                    "r3_pass_rate": route_row.get("r3_pass_rate"),
                },
                "provenance": {
                    "manifest": source_manifest,
                    "route": "learnability_v2_route.jsonl",
                    "sidecar": "matched",
                },
            }
        )
    return rows, route, index_jsonl(Path(paths["r3_sidecar"]))


def r3_effective_probe_check(
    rows: Sequence[Mapping[str, Any]],
    route: Mapping[str, Mapping[str, Any]],
    r3: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Assert selected effective probe fields honor r3 overlay semantics."""
    overlay_ids = [task_id for task_id, row in route.items() if row.get("r3_k") is not None]
    route_exact = all(
        task_id in r3
        and route[task_id].get("r3_k") == r3[task_id].get("k")
        and route[task_id].get("r3_success_count") == r3[task_id].get("success_count")
        and route[task_id].get("r3_pass_rate") == r3[task_id].get("pass_rate")
        for task_id in overlay_ids
    )
    selected = [row for row in rows if row["task_id"] in r3]
    selected_exact = all(
        row["effective_probe_k"] == r3[row["task_id"]]["k"]
        and row["effective_probe_success_count"] == r3[row["task_id"]]["success_count"]
        and row["probe_pass_rate"] == r3[row["task_id"]]["pass_rate"]
        for row in selected
    )
    return {
        "overlay_route_rows": len(overlay_ids),
        "selected_overlay_rows": len(selected),
        "route_fields_match_r3_sidecar": route_exact,
        "selected_effective_probe_matches_r3_sidecar": selected_exact,
        "pass": route_exact and selected_exact,
        "note": "For r3-overlay tasks, effective probe uses r3 K=16 outcome, not original K=8 evidence.",
    }


def residual(rows: Sequence[Mapping[str, Any]], history_path: Path) -> dict[str, Any]:
    history = {int(row["step"]) - 1: row for row in read_jsonl(history_path)}
    by_step: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_step[int(row["outer_step"])].append(row)

    def calculate(
        name: str, selected: Callable[[Mapping[str, Any]], bool], weighted: bool
    ) -> dict[str, Any]:
        values: dict[str, float] = {}
        for step, group in by_step.items():
            candidates = [row for row in group if selected(row)]
            if not candidates:
                continue
            weights = [float(row["sampling_weight"]) if weighted else 1.0 for row in candidates]
            baseline = sum(
                float(row["probe_pass_rate"]) * weight
                for row, weight in zip(candidates, weights, strict=True)
            ) / sum(weights)
            values[str(step)] = float(history[step]["train/strict_success"]) - baseline
        early = [values[str(step)] for step in range(5)]
        late = [values[str(step)] for step in range(45, 50)]
        return {
            "name": name,
            "per_step": values,
            "early_mean": sum(early) / len(early),
            "late_mean": sum(late) / len(late),
        }

    primary = calculate(
        "uniform_gradient_noncanary",
        lambda row: not row["canary"] and row["gradient_eligible"],
        False,
    )
    alternatives = [
        calculate(
            "sampling_weight_gradient_noncanary",
            lambda row: not row["canary"] and row["gradient_eligible"],
            True,
        ),
        calculate("uniform_all_selected", lambda row: True, False),
    ]
    return {
        "primary": primary,
        "alternatives": alternatives,
        "status": "observational_only_under_A4_1",
        "difference_reported": any(
            abs(primary["late_mean"] - item["late_mean"]) > 1e-12 for item in alternatives
        ),
    }


def audit(paths: Mapping[str, str] = DEFAULT_PATHS) -> dict[str, Any]:
    rows, route, r3 = join_rows(paths)
    grad = [row for row in rows if not row["canary"] and row["gradient_eligible"]]
    if len(rows) != EXPECTED["selected"] or len(grad) != EXPECTED["gradient"]:
        raise ValueError("frozen selection count mismatch")
    eta = counter(row["expected_terminal_action"] for row in grad)
    task_types = counter(row["task_type"] for row in grad)
    family = counter(row["formal_family_id"] for row in grad)
    prefixes = counter(row["concept_template_prefix"] for row in grad)
    prefix_bearing = sum(prefixes.values())
    route_core = [task_id for task_id, row in route.items() if row.get("v2_bucket") == "core"]
    facts = {
        "total_selected_rows": len(rows),
        "gradient_eligible_noncanary": len(grad),
        "loan": task_types["loan_repayment_query"],
        "t7_hard": sum(row["route_source"] == "t7" for row in grad),
        "finish": eta["Finish"],
        "escalate": eta["Escalate"],
        "finish_with_refusal": eta["FinishWithRefusal"],
        "seven_prefix": sum(prefixes[item] for item in SEVEN_PREFIXES),
        "route_core": len(route_core),
        "route_seven_prefix_core": sum(prefix(task_id) in SEVEN_PREFIXES for task_id in route_core),
        "route_hard_v1_core": sum(task_id.startswith("hard_v1_") for task_id in route_core),
    }
    checks = {
        "selected": facts["total_selected_rows"] == EXPECTED["selected"],
        "gradient": facts["gradient_eligible_noncanary"] == EXPECTED["gradient"],
        "loan": facts["loan"] == EXPECTED["loan"],
        "t7_hard": facts["t7_hard"] == EXPECTED["t7_hard"],
        "seven_prefix": facts["seven_prefix"] == EXPECTED["seven_prefix"],
        "route_core": facts["route_core"] == EXPECTED["route_core"],
        "route_seven_prefix_core": facts["route_seven_prefix_core"]
        == EXPECTED["route_seven_prefix_core"],
        "route_hard_v1_core": facts["route_hard_v1_core"] == EXPECTED["route_hard_v1_core"],
    }
    exposure = counter(row["task_id"] for row in grad)
    r3_check = r3_effective_probe_check(rows, route, r3)
    return {
        "status": "ACCEPT_WITH_ACTION",
        "status_reason": (
            "Frozen counts and joins reproduce; SR2 is owner-approved, and SR3 is authorized "
            "only as future S4-R2 feasibility/data generation, not started."
        ),
        "input_hashes": {name: sha256(Path(value)) for name, value in paths.items()},
        "facts": {
            **facts,
            "fractions": {
                "loan": facts["loan"] / len(grad),
                "t7_hard": facts["t7_hard"] / len(grad),
                "finish": facts["finish"] / len(grad),
                "escalate": facts["escalate"] / len(grad),
                "finish_with_refusal": facts["finish_with_refusal"] / len(grad),
                "seven_prefix": facts["seven_prefix"] / len(grad),
            },
        },
        "checks": {**checks, "all_pass": all(checks.values())},
        "join_coverage": {
            "rows": len(rows),
            "manifest": len(rows),
            "route": len(rows),
            "sidecar": len(rows),
            "formal_family_id": sum(bool(row["formal_family_id"]) for row in rows),
        },
        "r3_effective_probe_check": r3_check,
        "concentration": {
            "task_type": {
                "counts": dict(task_types),
                "hhi": hhi(task_types),
                "effective_count": effective_count(task_types),
                "top1_share": top_share(task_types, 1),
            },
            "terminal_action": {
                "counts": dict(eta),
                "hhi": hhi(eta),
                "effective_count": effective_count(eta),
                "top1_share": top_share(eta, 1),
            },
            "formal_family": {
                "namespace": "manifest_family_id",
                "distinct": len(family),
                "hhi": hhi(family),
                "effective_count": effective_count(family),
                "top1_share": top_share(family, 1),
                "top5_share": top_share(family, 5),
            },
            "concept_prefix": {
                "namespace": "task_id_prefix_not_formal_family",
                "counts": dict(prefixes.most_common()),
                "prefix_bearing_groups": prefix_bearing,
                "top1_share_all_gradient_349": top_share(prefixes, 1, len(grad)),
                "top1_share_conditional_prefix_bearing": top_share(prefixes, 1, prefix_bearing),
                "top7_share_all_gradient_349": top_share(prefixes, 7, len(grad)),
                "top7_share_conditional_prefix_bearing": top_share(prefixes, 7, prefix_bearing),
                "hhi_conditional_prefix_bearing": hhi(prefixes),
                "effective_count_conditional_prefix_bearing": effective_count(prefixes),
                "denominator_status": "Both reported; SR2 freezes the all-gradient denominator for prospective hard prefix gates.",
            },
        },
        "repeated_exposure": {
            "unique_tasks": len(exposure),
            "repeated_tasks": sum(count > 1 for count in exposure.values()),
            "max_task_exposure": max(exposure.values()),
            "task_histogram": dict(Counter(exposure.values())),
        },
        "residual": residual(rows, Path(paths["history"])),
        "interpretation": {
            "verified": [
                "S4 exposure is 294/349 loan and 322/349 Finish.",
                "Seven concept/template prefixes contribute 206/349 gradient groups; formal family ids remain manifest-derived.",
            ],
            "plausible": [
                "Pool composition plus non-target-stratified learnability sampling plausibly drove loan/Finish dominance."
            ],
            "alternatives": [
                "The audit cannot separate pool composition from sampler-weight effects without a counterfactual replay."
            ],
        },
        "unresolved": [
            "No causal counterfactual replay.",
            "SR3 feasibility/data generation must satisfy the owner-approved SR2 contract.",
        ],
        "rows": rows,
    }


def _report(data: Mapping[str, Any]) -> str:
    facts = data["facts"]
    prefix_data = data["concentration"]["concept_prefix"]
    return "\n".join(
        [
            "# SR1 Exposure and Concentration Audit",
            "",
            "## Status: ACCEPT_WITH_ACTION",
            "",
            "All frozen count checks pass. SR3 is authorized only as future S4-R2 feasibility/data generation.",
            "",
            "## Exact reproduction",
            "",
            f"- selected={facts['total_selected_rows']}; gradient-eligible non-canary={facts['gradient_eligible_noncanary']}",
            f"- loan={facts['loan']}/349; T7 hard={facts['t7_hard']}/349; Finish/Escalate/FWR={facts['finish']}/{facts['escalate']}/{facts['finish_with_refusal']}",
            f"- seven prefixes={facts['seven_prefix']}/349; route core={facts['route_core']}; seven-prefix core={facts['route_seven_prefix_core']}/858; hard_v1 core={facts['route_hard_v1_core']}/858",
            "",
            "## Prefix denominators",
            "",
            f"- top-prefix share among all 349 gradient groups: {prefix_data['top1_share_all_gradient_349']:.4f}",
            f"- top-prefix share conditional on {prefix_data['prefix_bearing_groups']} prefix-bearing groups: {prefix_data['top1_share_conditional_prefix_bearing']:.4f}",
            f"- {prefix_data['denominator_status']}",
            "",
            "## R3 effective probe assertion",
            "",
            f"- {data['r3_effective_probe_check']['note']} pass={data['r3_effective_probe_check']['pass']}",
            "",
            "## Interpretation",
            "",
            *[f"- verified: {item}" for item in data["interpretation"]["verified"]],
            *[f"- plausible: {item}" for item in data["interpretation"]["plausible"]],
            *[f"- unresolved: {item}" for item in data["interpretation"]["alternatives"]],
            "",
            "Reproduce: `python -m phase6.s4r1_exposure_audit --write-evidence phase6/artifacts/s4r1_dev_evidence`.",
            "",
        ]
    )


def write_evidence(out_dir: Path, data: dict[str, Any] | None = None) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = audit() if data is None else data
    rows_path = out_dir / "sr1_enriched_selection_rows.jsonl"
    summary_path = out_dir / "sr1_exposure_audit_summary.json"
    report_path = out_dir / "sr1_exposure_audit_report.md"
    rows_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in data["rows"]), encoding="utf-8"
    )
    summary = {key: value for key, value in data.items() if key != "rows"}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(_report(data), encoding="utf-8")
    return {path.name: sha256(path) for path in (rows_path, summary_path, report_path)}


def cli(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="SR1 frozen exposure audit")
    parser.add_argument("--write-evidence")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    data = audit()
    if not data["checks"]["all_pass"] or not data["r3_effective_probe_check"]["pass"]:
        raise RuntimeError("SR1 frozen assertion failed")
    if args.write_evidence:
        write_evidence(Path(args.write_evidence), data)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
