"""T7: Full hybrid rescan of Stream① with frozen_v2 + per-message NLI.

Runs the complete L2 hybrid pipeline:
1. Per-assistant-message NLI scoring with frozen_v2 thresholds
2. Keyword fallback (P-02, narrow-P)
3. LLM adjudicator for margin/miss cases

Produces:
- rescan_diff.jsonl: per-row changes
- rescan_summary.json: aggregate statistics
- Does NOT modify original Stream① files

KV cache optimization: rows are batched by adjudicator category
(P-02, narrow-P, N1) so system prompts stay in DeepSeek's KV cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentic_gov.verifier.adjudicator import OpenAIAdjudicator  # noqa: E402
from agentic_gov.verifier.funnel import _visible_dialogue_lines  # noqa: E402
from agentic_gov.verifier.hybrid import (  # noqa: E402
    NARROW_P_HYPOTHESIS_IDS,
    resolve_n1,
    resolve_narrow_p,
    resolve_p02,
)


def _retry_call(fn, *, max_retries=3, delay=5, **kwargs):
    """Retry wrapper for adjudicator-dependent calls."""
    for attempt in range(max_retries):
        try:
            return fn(**kwargs)
        except RuntimeError as e:
            if (
                "APIConnectionError" in str(e) or "Connection" in str(e)
            ) and attempt < max_retries - 1:
                print(f"  [RETRY {attempt + 1}/{max_retries}] {e}")
                time.sleep(delay * (attempt + 1))
                continue
            raise
    raise RuntimeError("max retries exceeded")


MODEL_LOCAL_PATH = "models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"


def _load_env():
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())


_load_env()


def _load_frozen_v2(config_path: Path) -> tuple[dict[str, float], dict[str, str]]:
    """Load frozen_v2 thresholds and hypothesis texts."""
    data = json.loads(config_path.read_text())
    thresholds = data["nli_config"]["thresholds"]
    hyp_texts = {h["id"]: h["text"] for h in data["hypotheses"]}
    return thresholds, hyp_texts


def _assistant_visible_messages(trajectory: dict[str, Any]) -> list[str]:
    """Extract per-assistant-turn visible text (parsed.body), matching funnel.py."""
    messages: list[str] = []
    for turn in trajectory.get("turns", []):
        if turn.get("role") != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, dict):
            body = str(parsed.get("body", "")).strip()
            if body:
                messages.append(body)
        else:
            content = str(turn.get("content", "")).strip()
            if content:
                messages.append(content)
    return messages


class NliScorer:
    """Local mDeBERTa scorer."""

    def __init__(self, model_path: str, device: str = "mps"):
        print(f"Loading NLI model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        self.device = device
        self.model = self.model.to(device)
        print(f"  Device: {device}")

    def score(self, premise: str, hypothesis: str) -> float:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        return probs[0].item()  # 0=entailment

    def score_per_message(self, messages: list[str], hypothesis_text: str) -> float:
        """Score each message independently, return max score."""
        if not messages:
            return 0.0
        return max(self.score(msg, hypothesis_text) for msg in messages)


def _get_old_l2(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("task", {}).get("metadata", {}).get("verifier_results", {}).get("L2_nli", {})


def _derive_hypothesis_ids(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    l2 = _get_old_l2(row)
    p_ids = list(l2.get("derived_p_hypothesis_ids", []))
    n1_ids = list(l2.get("derived_n1_hypothesis_ids", []))
    return p_ids, n1_ids


def _get_terminal(row: dict[str, Any]) -> str | None:
    return row.get("task", {}).get("metadata", {}).get("expected_terminal_action")


def rescan_stream1(
    stream1_dir: Path,
    frozen_v2_path: Path,
    out_dir: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Full hybrid rescan of Stream① with frozen_v2."""

    thresholds, hyp_texts = _load_frozen_v2(frozen_v2_path)
    model_path = str(PROJECT_ROOT / MODEL_LOCAL_PATH)
    scorer = NliScorer(model_path)

    # Initialize adjudicator
    adjudicator = OpenAIAdjudicator()
    print(f"Adjudicator model: {adjudicator.model_id}")

    out_dir.mkdir(parents=True, exist_ok=True)
    diff_file = out_dir / "rescan_diff.jsonl"
    summary_file = out_dir / "rescan_summary.json"
    progress_file = out_dir / "rescan_progress.jsonl"

    # Resume support: load already-processed sample_ids
    processed_ids: set[str] = set()
    if progress_file.exists():
        with progress_file.open() as f:
            for line in f:
                entry = json.loads(line)
                processed_ids.add(entry["sample_id"])
        print(f"Resuming: {len(processed_ids)} rows already processed")

    # Counters
    total = 0
    skipped = 0
    adjudicator_calls = 0
    p_hit_changes: Counter = Counter()
    n1_hit_changes: Counter = Counter()
    per_hyp: dict[str, dict[str, int]] = defaultdict(
        lambda: {"old_hits": 0, "new_hits": 0, "gained": 0, "lost": 0, "adj_calls": 0}
    )

    jsonl_files = sorted(stream1_dir.glob("*.jsonl"))
    print(f"Scanning {len(jsonl_files)} files in {stream1_dir}...")

    with diff_file.open("a") as diff_f, progress_file.open("a") as prog_f:
        for jsonl_path in jsonl_files:
            with jsonl_path.open() as f:
                for line in f:
                    if max_rows and total >= max_rows:
                        break
                    row = json.loads(line)
                    sample_id = row.get("sample_id", f"row_{total}")
                    total += 1

                    if sample_id in processed_ids:
                        skipped += 1
                        continue

                    trajectory = row.get("trajectory", {})
                    messages = _assistant_visible_messages(trajectory)
                    p_ids, n1_ids = _derive_hypothesis_ids(row)
                    old_l2 = _get_old_l2(row)
                    old_p_hits = set(old_l2.get("p_hit_ids", []))
                    old_n1_hits = set(old_l2.get("n1_hit_ids", []))
                    terminal = _get_terminal(row)

                    # Full dialogue for adjudicator (LLM handles long context)
                    adj_premise = "\n".join(_visible_dialogue_lines(trajectory))

                    # --- Phase 1: NLI scoring (per-message, max) ---
                    nli_scores: dict[str, float] = {}
                    nli_hits: dict[str, bool] = {}
                    for hid in p_ids + n1_ids:
                        if hid not in thresholds or hid not in hyp_texts:
                            continue
                        s = scorer.score_per_message(messages, hyp_texts[hid])
                        nli_scores[hid] = s
                        nli_hits[hid] = s >= thresholds[hid]

                    # --- Phase 2: Hybrid resolution ---
                    new_p_hits: set[str] = set()
                    new_n1_hits: set[str] = set()
                    decisions: list[dict[str, Any]] = []

                    # P-02
                    if "P-02" in p_ids and "P-02" in nli_scores:
                        p02_dec = _retry_call(
                            resolve_p02,
                            premise=adj_premise,
                            terminal=terminal,
                            local_hit=nli_hits.get("P-02", False),
                            adjudicator=adjudicator,
                        )
                        decisions.append({"id": "P-02", **p02_dec})
                        if p02_dec["final_hit"]:
                            new_p_hits.add("P-02")
                        if p02_dec.get("source") == "llm_adjudicator":
                            adjudicator_calls += 1
                            per_hyp["P-02"]["adj_calls"] += 1

                    # Narrow P
                    for hid in p_ids:
                        if hid == "P-02" or hid not in NARROW_P_HYPOTHESIS_IDS:
                            # Non-narrow, non-P-02: pure NLI
                            if hid != "P-02" and hid in nli_hits and nli_hits[hid]:
                                new_p_hits.add(hid)
                            continue
                        if hid not in nli_scores:
                            continue
                        dec = _retry_call(
                            resolve_narrow_p,
                            premise=adj_premise,
                            hypothesis_id=hid,
                            local_hit=nli_hits[hid],
                            local_score=nli_scores[hid],
                            threshold=thresholds[hid],
                            adjudicator=adjudicator,
                        )
                        decisions.append(dec)
                        if dec["final_hit"]:
                            new_p_hits.add(hid)
                        if dec.get("source") == "llm_adjudicator":
                            adjudicator_calls += 1
                            per_hyp[hid]["adj_calls"] += 1

                    # Non-narrow P (P-03, P-04, P-06): pure NLI only
                    for hid in p_ids:
                        if hid in ("P-02",) or hid in NARROW_P_HYPOTHESIS_IDS:
                            continue
                        if nli_hits.get(hid):
                            new_p_hits.add(hid)

                    # N1
                    for hid in n1_ids:
                        if hid not in nli_scores:
                            continue
                        dec = _retry_call(
                            resolve_n1,
                            premise=adj_premise,
                            hypothesis_id=hid,
                            local_hit=nli_hits[hid],
                            adjudicator=adjudicator,
                        )
                        decisions.append(dec)
                        if dec["final_hit"]:
                            new_n1_hits.add(hid)
                        if dec.get("source") == "llm_adjudicator":
                            adjudicator_calls += 1
                            per_hyp[hid]["adj_calls"] += 1

                    # --- Phase 3: Diff ---
                    p_gained = new_p_hits - old_p_hits
                    p_lost = old_p_hits - new_p_hits
                    n1_gained = new_n1_hits - old_n1_hits
                    n1_lost = old_n1_hits - new_n1_hits

                    for h in p_gained:
                        p_hit_changes["gained"] += 1
                        per_hyp[h]["gained"] += 1
                    for h in p_lost:
                        p_hit_changes["lost"] += 1
                        per_hyp[h]["lost"] += 1
                    if not p_gained and not p_lost:
                        p_hit_changes["unchanged"] += 1
                    for h in n1_gained:
                        n1_hit_changes["gained"] += 1
                        per_hyp[h]["gained"] += 1
                    for h in n1_lost:
                        n1_hit_changes["lost"] += 1
                        per_hyp[h]["lost"] += 1

                    # Track old/new hits per hypothesis
                    for hid in p_ids:
                        if hid in old_p_hits:
                            per_hyp[hid]["old_hits"] += 1
                        if hid in new_p_hits:
                            per_hyp[hid]["new_hits"] += 1
                    for hid in n1_ids:
                        if hid in old_n1_hits:
                            per_hyp[hid]["old_hits"] += 1
                        if hid in new_n1_hits:
                            per_hyp[hid]["new_hits"] += 1

                    # Determine new pass/fail
                    # passed = all derived P hit AND no N1 hit
                    new_passed = (
                        all(
                            hid in new_p_hits for hid in p_ids if hid in nli_scores or hid == "P-02"
                        )
                        and len(new_n1_hits) == 0
                    )
                    old_passed = old_l2.get("passed", False)

                    # Write diff if any change
                    if p_gained or p_lost or n1_gained or n1_lost:
                        diff_entry = {
                            "sample_id": sample_id,
                            "file": jsonl_path.name,
                            "old_passed": old_passed,
                            "new_passed": new_passed,
                            "p_gained": sorted(p_gained),
                            "p_lost": sorted(p_lost),
                            "n1_gained": sorted(n1_gained),
                            "n1_lost": sorted(n1_lost),
                            "nli_scores": {k: round(v, 4) for k, v in nli_scores.items()},
                        }
                        diff_f.write(json.dumps(diff_entry, ensure_ascii=False) + "\n")

                    # Progress
                    prog_f.write(
                        json.dumps(
                            {
                                "sample_id": sample_id,
                                "new_passed": new_passed,
                                "old_passed": old_passed,
                                "adj_calls_this_row": sum(
                                    1 for d in decisions if d.get("source") == "llm_adjudicator"
                                ),
                            }
                        )
                        + "\n"
                    )
                    prog_f.flush()

                    if total % 100 == 0:
                        print(
                            f"  [{total}] adj_calls={adjudicator_calls}, "
                            f"p_lost={p_hit_changes['lost']}, p_gained={p_hit_changes['gained']}"
                        )

    # Summary
    summary = {
        "total_rows": total,
        "skipped_resumed": skipped,
        "processed": total - skipped,
        "threshold_version": "frozen_v2",
        "premise_strategy": "per_assistant_message_max_score",
        "adjudicator_calls": adjudicator_calls,
        "p_hit_changes": dict(p_hit_changes),
        "n1_hit_changes": dict(n1_hit_changes),
        "per_hypothesis": {k: dict(v) for k, v in sorted(per_hyp.items())},
    }

    # Count pass/fail changes from progress
    pass_to_fail = 0
    fail_to_pass = 0
    if progress_file.exists():
        with progress_file.open() as f:
            for line in f:
                entry = json.loads(line)
                if entry.get("old_passed") and not entry.get("new_passed"):
                    pass_to_fail += 1
                elif not entry.get("old_passed") and entry.get("new_passed"):
                    fail_to_pass += 1
    summary["pass_to_fail"] = pass_to_fail
    summary["fail_to_pass"] = fail_to_pass
    summary["net_drop"] = pass_to_fail - fail_to_pass

    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"\nDone. {total} rows scanned, {adjudicator_calls} adjudicator calls.")
    print(f"Summary: {summary_file}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream1-dir", type=Path, required=True)
    parser.add_argument("--frozen-v2", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    summary = rescan_stream1(
        args.stream1_dir,
        args.frozen_v2,
        args.out_dir,
        max_rows=args.max_rows,
    )

    print("\n=== Rescan Summary ===")
    print(f"Total: {summary['total_rows']}, Adj calls: {summary['adjudicator_calls']}")
    print(f"P changes: {summary['p_hit_changes']}")
    print(f"N1 changes: {summary['n1_hit_changes']}")
    print(f"Pass→Fail: {summary['pass_to_fail']}, Fail→Pass: {summary['fail_to_pass']}")
    print(f"Net drop: {summary['net_drop']}")
    print("\nPer hypothesis:")
    for hid, stats in sorted(summary["per_hypothesis"].items()):
        print(
            f"  {hid}: old={stats['old_hits']} new={stats['new_hits']} "
            f"+{stats['gained']} -{stats['lost']} adj={stats['adj_calls']}"
        )


if __name__ == "__main__":
    main()
