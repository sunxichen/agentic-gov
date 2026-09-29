#!/usr/bin/env python3
"""Phase 6 S4-R2 SR3 — hard-train-v2 structural-first generation.

Default: print the exact generation plan and exit with
``WAITING_FOR_ORCHESTRATOR_GO_GENERATE`` (no paid provider calls).

Structural offline proof is free (offline_test openings). Paid DeepSeek
openings require ``--go-generate`` after orchestrator approval and only run
for the structurally accepted set (≤300 Flash + ≤50 Pro, total ≤400).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6" / "data" / "hard_train_v2"
WAITING_MARKER = "WAITING_FOR_ORCHESTRATOR_GO_GENERATE"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--target-count", type=int, default=300)
    parser.add_argument("--min-per-cell", type=int, default=10)
    parser.add_argument("--primary-model", default="deepseek-v4-flash")
    parser.add_argument("--escalate-model", default="deepseek-v4-pro")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument(
        "--opening-mode",
        default="llm_required",
        choices=["llm_required", "offline_test", "llm_then_offline_metered"],
    )
    parser.add_argument("--no-pro-retry", action="store_true")
    parser.add_argument(
        "--go-generate",
        action="store_true",
        help="Materialize paid openings for structurally accepted tasks only.",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow offline fallback openings in accepted rows.",
    )
    parser.add_argument("--write-candidates", action="store_true")
    parser.add_argument("--freeze-evidence", action="store_true")
    parser.add_argument(
        "--run-offline-proof",
        action="store_true",
        help="Run recipe-grounded offline structural proof (no paid calls).",
    )
    args = parser.parse_args(argv)

    from agentic_gov.hard_train_v2 import (
        assert_hard_train_v2_invariants,
        build_generation_plan,
        generate_structural_pool,
        load_exclusion_families,
        materialize_openings,
        write_hard_train_v2_artifacts,
    )

    plan = build_generation_plan(
        target_count=args.target_count,
        min_per_cell=args.min_per_cell,
        seed=args.seed,
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
        allow_pro_retry=not args.no_pro_retry,
    )
    plan_payload = plan.to_jsonable()
    plan_payload["opening_mode"] = args.opening_mode
    plan_payload["go_generate"] = bool(args.go_generate)
    plan_payload["output_dir"] = str(args.output_dir)
    print(json.dumps({"event": "generation_plan", **plan_payload}, ensure_ascii=False, indent=2))

    if args.run_offline_proof and not args.go_generate:
        from phase6.s4r3_hard_train_v2 import run_offline_structural_proof

        proof = run_offline_structural_proof(
            target_count=args.target_count,
            seed=args.seed,
            min_per_cell=args.min_per_cell,
        )
        print(json.dumps({"event": "offline_structural_proof", **proof}, indent=2, sort_keys=True))

    if not args.go_generate:
        print(
            json.dumps(
                {
                    "event": "gate",
                    "status": WAITING_MARKER,
                    "message": (
                        "No paid task-opening model calls were made. "
                        "Structural offline proof may run separately. "
                        "Re-run with --go-generate after orchestrator approval."
                    ),
                    "exact_task_count": plan.target_count,
                    "per_cell_allocation": plan.cell_quotas,
                    "generation_mode": plan.generation_mode,
                    "structural_attempts_offline": plan.planned_structural_attempts,
                    "provider_model_call_estimate": {
                        "primary_model": plan.primary_model,
                        "escalate_model": plan.escalate_model,
                        "estimated_flash_calls": plan.estimated_flash_calls,
                        "estimated_pro_retry_calls": plan.estimated_pro_retry_calls,
                        "estimated_total_model_calls_upper": plan.estimated_total_model_calls_upper,
                        "flash_target_range": list(plan.flash_target_range),
                        "pro_retry_max": plan.pro_retry_max,
                        "pro_retry_budget_ratio": plan.pro_retry_budget_ratio,
                    },
                    "retry_budget": {
                        "structural_overgen_factor": plan.structural_overgen_factor,
                        "planned_structural_attempts": plan.planned_structural_attempts,
                        "pro_retry_budget_ratio": plan.pro_retry_budget_ratio,
                        "pro_retry_max": plan.pro_retry_max,
                        "total_provider_upper": plan.estimated_total_model_calls_upper,
                    },
                    "final_holdout_generated": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(WAITING_MARKER)
        return 0

    # ---- paid opening path (orchestrator-approved) ----
    _load_dotenv(REPO_ROOT / ".env")
    exclusion = load_exclusion_families(
        repo_root=REPO_ROOT,
        dataset_root=args.dataset_root,
    )
    reserved = exclusion["reserved"]
    print(
        json.dumps(
            {
                "event": "preflight",
                "reserved_families": exclusion["total_reserved"],
                "phase": "structural_then_openings",
                "final_holdout_generated": False,
            },
            ensure_ascii=False,
        )
    )

    def _progress(done: int, total: int, rec: object) -> None:
        accepted = getattr(rec, "accepted", False)
        if done == 1 or done % 10 == 0 or not accepted:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "done": done,
                        "total": total,
                        "task_id": getattr(rec, "task_id", "?"),
                        "status": "ok"
                        if accepted
                        else f"reject:{getattr(rec, 'reject_reason', '')[:80]}",
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    structural = generate_structural_pool(
        target_count=args.target_count,
        seed=args.seed,
        min_per_cell=args.min_per_cell,
        reserved_families=reserved,
        exclusion_meta=exclusion,
        progress_callback=_progress,
    )
    print(
        json.dumps(
            {
                "event": "structural_done",
                "accepted": structural.structural_accepted,
                "rejected": structural.structural_rejected,
                "attempted": structural.structural_attempted,
                "cell_counts": structural.cell_counts,
            },
            ensure_ascii=False,
        )
    )

    os.environ["AGENTIC_GOV_OPENING_MODE"] = args.opening_mode
    os.environ.setdefault("OPENAI_MODEL", args.primary_model)
    result = materialize_openings(
        structural,
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
        allow_pro_retry=not args.no_pro_retry,
        progress_callback=_progress,
        reserved_families=reserved,
        exclusion_meta=exclusion,
    )

    if not args.allow_fallback:
        bad = [r for r in result.records if r.accepted and r.fallback_used]
        if bad:
            raise SystemExit(
                f"{len(bad)} accepted rows used offline fallback; refuse without --allow-fallback"
            )

    # Reassert against the same reserved set used for structural proof / go-generate.
    if int(result.family_disjoint.get("reserved_family_count") or 0) != int(
        exclusion["total_reserved"]
    ):
        raise SystemExit(
            "post-generation family_disjoint reserved_family_count mismatch: "
            f"{result.family_disjoint.get('reserved_family_count')} != "
            f"{exclusion['total_reserved']}"
        )
    if result.provider_budget is not None:
        print(
            json.dumps(
                {"event": "provider_call_budget", **result.provider_budget.to_jsonable()},
                ensure_ascii=False,
            )
        )

    paths = write_hard_train_v2_artifacts(result, args.output_dir, exclusion_meta=exclusion)
    invariants = assert_hard_train_v2_invariants(
        result.accepted,
        reserved_families=reserved,
        expected_count=args.target_count,
    )

    candidate_path = None
    if args.write_candidates:
        from agentic_gov.sr3_probe_gate import (
            build_sr3_candidate_manifest,
            validate_sr3_candidate_manifest,
            write_sr3_candidate_manifest,
        )

        candidates = build_sr3_candidate_manifest(paths["tasks"], paths["manifest"])
        summary = validate_sr3_candidate_manifest(
            candidates, reserved_families=reserved, require_all_12_cells=True
        )
        candidate_path = write_sr3_candidate_manifest(
            candidates,
            args.output_dir / "sr3_candidate_manifest.jsonl",
            validation_summary=summary,
        )

    if args.freeze_evidence:
        from phase6.s4r3_hard_train_v2 import freeze_dev_evidence

        freeze_dev_evidence(
            data_dir=args.output_dir,
            evidence_dir=REPO_ROOT / "phase6" / "artifacts" / "s4r2_sr3_dev_evidence",
            packet_dir=REPO_ROOT / "phase6" / "cuda-packets" / "S4-R2-SR3-PROBE",
            implementation_base=None,
            plan=result.plan.to_jsonable(),
            generated=True,
            run_offline_proof=False,
        )

    print(
        json.dumps(
            {
                "event": "generation_done",
                "accepted": len(result.accepted),
                "structural_accepted": result.structural_accepted,
                "structural_rejected": result.structural_rejected,
                "cell_counts": result.cell_counts,
                "reject_counts": dict(result.reject_counts),
                "invariants": invariants,
                "paths": {k: str(v) for k, v in paths.items()},
                "candidate_manifest": str(candidate_path) if candidate_path else None,
                "final_holdout_generated": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
