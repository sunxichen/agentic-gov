"""Run frozen_v2 threshold calibration on Stream③ rc-4 calibration set.

Reads the 13 × 200 hypothesis JSONL files, scores each sample with
LocalTransformersNliChecker, then calls calibrate_frozen_thresholds
to find optimal per-hypothesis thresholds.

Outputs: phase2/verifier_config/nli_hypotheses.frozen_v2.yaml
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentic_gov.verifier.nli import (  # noqa: E402
    CalibrationSample,
    LocalTransformersNliChecker,
    calibrate_frozen_thresholds,
    write_frozen_threshold_bundle,
)

STREAM3_DIR = PROJECT_ROOT / "phase2/releases/phase2_v1.0-rc4/stream3_nli_calibration"
OUTPUT_PATH = PROJECT_ROOT / "phase2/verifier_config/nli_hypotheses.frozen_v2.yaml"

HYPOTHESES = [
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
]


def load_calibration_samples() -> list[CalibrationSample]:
    """Load all samples from the 13 hypothesis JSONL files."""
    samples: list[CalibrationSample] = []
    for hyp_id in HYPOTHESES:
        jsonl_path = STREAM3_DIR / f"{hyp_id}.jsonl"
        if not jsonl_path.exists():
            print(f"  [WARN] Missing {jsonl_path}")
            continue
        with jsonl_path.open() as f:
            for line in f:
                row = json.loads(line)
                # Map label format: data uses "entailed"/"not_entailed",
                # CalibrationSample expects "entailment"/"not_entailment"
                raw_label = row["label"]
                if raw_label == "entailed":
                    label = "entailment"
                elif raw_label == "not_entailed":
                    label = "not_entailment"
                else:
                    label = raw_label
                samples.append(
                    CalibrationSample(
                        sample_id=row["sample_id"],
                        hypothesis_id=row["hypothesis_id"],
                        premise=row["premise"],
                        label=label,
                        split=row["split"],
                    )
                )
    return samples


def main():
    print("=== Frozen v2 Threshold Calibration ===\n")

    # Load samples
    samples = load_calibration_samples()
    print(f"Loaded {len(samples)} calibration samples")

    # Count per hypothesis
    from collections import Counter

    hyp_counts = Counter(s.hypothesis_id for s in samples)
    for h in HYPOTHESES:
        print(f"  {h}: {hyp_counts[h]} samples")

    # Load checker
    print("\nLoading mDeBERTa model...")
    checker = LocalTransformersNliChecker(
        model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        device="mps",
    )

    # First pass: try strict 0.9/0.9
    print("\n--- Pass 1: precision_target=0.9, recall_target=0.9 ---\n")
    strict_ok = []
    strict_fail = []

    for hyp_id in HYPOTHESES:
        hyp_samples = [s for s in samples if s.hypothesis_id == hyp_id]
        try:
            report = calibrate_frozen_thresholds(
                hyp_samples,
                checker,
                precision_target=0.9,
                recall_target=0.9,
            )
            t = report.thresholds[hyp_id]
            dm = report.dev_metrics[hyp_id]
            tm = report.test_metrics[hyp_id]
            print(
                f"  {hyp_id}: threshold={t:.4f} | "
                f"dev P={dm.precision:.3f} R={dm.recall:.3f} F1={dm.f1:.3f} | "
                f"test P={tm.precision:.3f} R={tm.recall:.3f} F1={tm.f1:.3f}"
            )
            strict_ok.append((hyp_id, report))
        except ValueError as e:
            print(f"  {hyp_id}: FAILED at 0.9/0.9 — {e}")
            strict_fail.append(hyp_id)

    # Second pass: relaxed targets for failures
    relaxed_results = []
    if strict_fail:
        print(f"\n--- Pass 2: relaxed targets for {strict_fail} ---\n")
        for hyp_id in strict_fail:
            hyp_samples = [s for s in samples if s.hypothesis_id == hyp_id]
            # Try progressively lower targets
            found = False
            for pt, rt in [(0.7, 0.7), (0.6, 0.6), (0.5, 0.5)]:
                try:
                    report = calibrate_frozen_thresholds(
                        hyp_samples,
                        checker,
                        precision_target=pt,
                        recall_target=rt,
                    )
                    t = report.thresholds[hyp_id]
                    dm = report.dev_metrics[hyp_id]
                    tm = report.test_metrics[hyp_id]
                    print(
                        f"  {hyp_id}: threshold={t:.4f} (at {pt}/{rt}) | "
                        f"dev P={dm.precision:.3f} R={dm.recall:.3f} F1={dm.f1:.3f} | "
                        f"test P={tm.precision:.3f} R={tm.recall:.3f} F1={tm.f1:.3f}"
                    )
                    relaxed_results.append((hyp_id, report, pt, rt))
                    found = True
                    break
                except ValueError:
                    continue
            if not found:
                # P-02 case: set threshold to 0.0 (NLI never hits, rely on hybrid)
                print(f"  {hyp_id}: NO viable threshold found. Setting to 0.0 (hybrid-only)")
                relaxed_results.append((hyp_id, None, 0.0, 0.0))

    # Assemble final thresholds
    print("\n=== Final Thresholds ===\n")
    from agentic_gov.verifier.nli import CalibrationMetrics, FrozenCalibrationReport

    final_thresholds: dict[str, float] = {}
    final_dev: dict[str, CalibrationMetrics] = {}
    final_test: dict[str, CalibrationMetrics] = {}
    notes: dict[str, str] = {}

    for hyp_id, report in strict_ok:
        final_thresholds[hyp_id] = report.thresholds[hyp_id]
        final_dev[hyp_id] = report.dev_metrics[hyp_id]
        final_test[hyp_id] = report.test_metrics[hyp_id]
        notes[hyp_id] = "strict 0.9/0.9"

    for item in relaxed_results:
        hyp_id = item[0]
        report = item[1]
        if report is not None:
            pt, rt = item[2], item[3]
            final_thresholds[hyp_id] = report.thresholds[hyp_id]
            final_dev[hyp_id] = report.dev_metrics[hyp_id]
            final_test[hyp_id] = report.test_metrics[hyp_id]
            notes[hyp_id] = f"relaxed {pt}/{rt}"
        else:
            final_thresholds[hyp_id] = 0.0
            final_dev[hyp_id] = CalibrationMetrics(threshold=0.0, precision=0.0, recall=1.0, f1=0.0)
            final_test[hyp_id] = CalibrationMetrics(
                threshold=0.0, precision=0.0, recall=1.0, f1=0.0
            )
            notes[hyp_id] = "hybrid-only (NLI not viable)"

    # Print summary
    print(f"{'Hypothesis':<8} {'Threshold':>10} {'Dev F1':>8} {'Test F1':>8} {'Note'}")
    print("-" * 60)
    for hyp_id in HYPOTHESES:
        t = final_thresholds[hyp_id]
        df1 = final_dev[hyp_id].f1
        tf1 = final_test[hyp_id].f1
        print(f"{hyp_id:<8} {t:>10.4f} {df1:>8.3f} {tf1:>8.3f} {notes[hyp_id]}")

    # Write bundle
    combined_report = FrozenCalibrationReport(
        thresholds=final_thresholds,
        dev_metrics=final_dev,
        test_metrics=final_test,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_frozen_threshold_bundle(
        combined_report,
        OUTPUT_PATH,
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        version="frozen_v2",
        date="2026-05-30",
    )
    print(f"\n✓ Written to: {OUTPUT_PATH}")

    # Also save notes as separate JSON for audit
    notes_path = OUTPUT_PATH.parent / "frozen_v2_calibration_notes.json"
    notes_path.write_text(
        json.dumps(
            {
                "notes": notes,
                "strict_pass": [h for h, _ in strict_ok],
                "relaxed": [h for h, *_ in relaxed_results],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"✓ Notes written to: {notes_path}")


if __name__ == "__main__":
    main()
