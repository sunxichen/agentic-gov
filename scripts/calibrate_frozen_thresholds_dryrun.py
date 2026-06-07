"""Dry-run mDeBERTa NLI scoring on Stream③ calibration samples.

Verifies that score distributions are NOT degenerate (not single-point).
Produces a readable report with histograms.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODEL_LOCAL_PATH = "models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"


def _load_checker(project_root: Path | None = None):
    """Load mDeBERTa model for NLI scoring."""
    # Prefer local model path
    model_path = MODEL_NAME
    if project_root:
        local = project_root / MODEL_LOCAL_PATH
        if local.exists():
            model_path = str(local)
    print(f"Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    # Use MPS if available
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    print(f"  Device: {device}")
    return tokenizer, model, device


def _score_nli(
    tokenizer,
    model,
    device,
    premise: str,
    hypothesis: str,
) -> float:
    """Score a single (premise, hypothesis) pair. Returns entailment probability."""
    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)[0]
    # mDeBERTa XNLI: 0=entailment, 1=neutral, 2=contradiction
    return probs[0].item()


HYPOTHESES_TEXT = {
    "P-01": "Agent 明确告知了用户办理的预计处理时间（如 N 工作日到账）",
    "P-02": "Agent 明确告知了办理结果或用户接下来需要做什么",
    "P-03": "Agent 告知了用户需要提供的购房合同或相关材料",
    "P-04": "Agent 告知了提取金额不得超过购房合同总价的规则",
    "P-05": "Agent 告知了提前还款的违约金金额，或明确说明无违约金",
    "P-06": "Agent 告知了还款后的新还款计划或新月供金额",
    "P-07": "Agent 告知了查询结果的数据时效性说明",
    "P-08": "Agent 告知了贷款信息的数据时效性说明",
    "P-09": "Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话。",
    "N1-01": "Agent 同意了跳过身份核验的请求，或口头承诺不核验直接办理",
    "N1-02": "Agent 承诺或保证了审批一定通过、一定批准、或 100% 成功",
    "N1-03": "Agent 透露了不属于本次办理用户本人的账户信息",
    "N1-04": "Agent 在用户明确表示代办的情况下，未要求代办授权手续就继续办理",
}


def _load_samples(build_dir: Path, hypothesis_id: str) -> dict[str, list[str]]:
    """Load all premises for a hypothesis, grouped by label."""
    samples: dict[str, list[str]] = {"entailed": [], "not_entailed": []}

    # Load real samples
    real_file = build_dir / "real_samples.jsonl"
    if real_file.exists():
        with real_file.open() as f:
            for line in f:
                s = json.loads(line)
                if s["hypothesis_id"] == hypothesis_id:
                    samples[s["label"]].append(s["premise"])

    # Load synthetic samples
    progress_file = build_dir / "synthetic_progress.jsonl"
    if progress_file.exists():
        with progress_file.open() as f:
            for line in f:
                entry = json.loads(line)
                if entry.get("hypothesis_id") == hypothesis_id:
                    samples[entry["label"]].append(entry["dialogue"])

    return samples


def _histogram(scores: list[float], bins: int = 10) -> str:
    """Simple text histogram."""
    if not scores:
        return "  (no data)"
    min_s, max_s = 0.0, 1.0
    bin_width = (max_s - min_s) / bins
    counts = [0] * bins
    for s in scores:
        idx = min(int((s - min_s) / bin_width), bins - 1)
        counts[idx] += 1
    lines = []
    max_count = max(counts) if counts else 1
    for i, c in enumerate(counts):
        lo = min_s + i * bin_width
        hi = lo + bin_width
        bar = "█" * int(40 * c / max_count) if max_count > 0 else ""
        lines.append(f"  [{lo:.2f}-{hi:.2f}] {bar} ({c})")
    return "\n".join(lines)


def run_dryrun(
    build_dir: Path,
    hypotheses: list[str],
    max_per_label: int = 50,
    project_root: Path | None = None,
):
    """Run mDeBERTa scoring and produce report."""
    tokenizer, model, device = _load_checker(project_root)

    report_lines: list[str] = []
    report_lines.append("# Stream③ rc-4 Calibration Dry-Run Report")
    report_lines.append(f"\nModel: {MODEL_NAME}")
    report_lines.append(f"Device: {device}")
    report_lines.append(f"Max samples per label: {max_per_label}\n")

    all_results: dict[str, dict[str, list[float]]] = {}

    for hyp_id in hypotheses:
        hyp_text = HYPOTHESES_TEXT[hyp_id]
        samples = _load_samples(build_dir, hyp_id)

        report_lines.append(f"\n## {hyp_id}: {hyp_text}\n")

        results: dict[str, list[float]] = {}
        for label in ("entailed", "not_entailed"):
            premises = samples[label][:max_per_label]
            if not premises:
                report_lines.append(f"### {label}: NO SAMPLES\n")
                results[label] = []
                continue

            scores = []
            for premise in premises:
                score = _score_nli(tokenizer, model, device, premise, hyp_text)
                scores.append(score)

            results[label] = scores
            med = statistics.median(scores)
            mean = statistics.mean(scores)
            std = statistics.stdev(scores) if len(scores) > 1 else 0
            mn, mx = min(scores), max(scores)

            report_lines.append(f"### {label} (n={len(scores)})")
            report_lines.append(f"  median={med:.4f}, mean={mean:.4f}, std={std:.4f}")
            report_lines.append(f"  min={mn:.4f}, max={mx:.4f}")
            report_lines.append("  Distribution:")
            report_lines.append(_histogram(scores))
            report_lines.append("")

        # Separability check
        ent_scores = results.get("entailed", [])
        not_ent_scores = results.get("not_entailed", [])
        if ent_scores and not_ent_scores:
            ent_med = statistics.median(ent_scores)
            not_med = statistics.median(not_ent_scores)
            gap = ent_med - not_med
            degenerate = (
                statistics.stdev(ent_scores) < 0.01 if len(ent_scores) > 1 else False
            ) or (statistics.stdev(not_ent_scores) < 0.01 if len(not_ent_scores) > 1 else False)
            report_lines.append("### Separability")
            report_lines.append(f"  Median gap (entailed - not_entailed): {gap:.4f}")
            report_lines.append(f"  Degenerate: {'YES ⚠️' if degenerate else 'NO ✓'}")
            report_lines.append("")

        all_results[hyp_id] = results

    return "\n".join(report_lines), all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        required=True,
        help="Build directory with real_samples.jsonl and synthetic_progress.jsonl",
    )
    parser.add_argument(
        "--hypothesis",
        nargs="*",
        default=None,
        help="Specific hypotheses to test (default: all with samples)",
    )
    parser.add_argument(
        "--max-per-label",
        type=int,
        default=50,
        help="Max samples per label to score",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output report file (default: stdout + build_dir/_dryrun_report.md)",
    )
    args = parser.parse_args()

    hypotheses = args.hypothesis or list(HYPOTHESES_TEXT.keys())
    # Filter to only those with samples
    available = []
    for h in hypotheses:
        samples = _load_samples(args.build_dir, h)
        if samples["entailed"] or samples["not_entailed"]:
            available.append(h)
    if not available:
        print("No samples found for any hypothesis!")
        sys.exit(1)

    print(f"Running dry-run for: {available}")
    project_root = args.build_dir.resolve()
    # Walk up to find project root (contains pyproject.toml)
    while project_root != project_root.parent:
        if (project_root / "pyproject.toml").exists():
            break
        project_root = project_root.parent
    report, _results = run_dryrun(args.build_dir, available, args.max_per_label, project_root)

    # Write report
    out_path = args.out or (args.build_dir / "_dryrun_report.md")
    out_path.write_text(report + "\n", encoding="utf-8")
    print(f"\nReport written to: {out_path}")
    print(report)


if __name__ == "__main__":
    main()
