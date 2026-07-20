#!/usr/bin/env python3
"""Merge SR3 K=8 shard sidecars and route under A5 learnability semantics.

Intended to run on CUDA after both probe shards succeed. Fail-closed.
Repo root is phase6/artifacts/s4r2_sr3_dev_evidence/scripts → parents[4].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ -> s4r2_sr3_dev_evidence/ -> artifacts/ -> phase6/ -> REPO
REPO = Path(__file__).resolve().parents[4]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--probe-checkpoint",
        default="pre-rl-sft:qwen3-4b:checkpoint-720:merged_4b_ckpt720",
    )
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    from agentic_gov.sr3_probe_gate import (
        SR3CandidateRow,
        classify_sr3_candidates,
        validate_sr3_candidate_manifest,
        write_sr3_classification_outputs,
    )
    from agentic_gov.t7_probe_gate import _read_jsonl

    rows = _read_jsonl(args.candidate_manifest)
    if not rows:
        raise SystemExit("empty candidate manifest")
    fields = set(SR3CandidateRow.__dataclass_fields__)
    candidates = []
    for r in rows:
        payload = {k: r.get(k) for k in fields}
        candidates.append(SR3CandidateRow(**payload))

    summary = validate_sr3_candidate_manifest(candidates, require_all_12_cells=True)
    sidecars: list[dict] = []
    for path in args.sidecar:
        sidecars.extend(_read_jsonl(path))
    result = classify_sr3_candidates(
        candidates,
        sidecars,
        expected_probe_checkpoint=args.probe_checkpoint,
        expected_k=args.k,
        strict=True,
    )
    paths = write_sr3_classification_outputs(result, args.output_dir)
    print(
        json.dumps(
            {
                "ok": result.ok,
                "repo_root": str(REPO),
                "total_admitted": result.total_admitted,
                "direct_rl": len(result.direct_rl),
                "s1_recheck": len(result.s1_recheck),
                "curriculum": len(result.curriculum),
                "canary": len(result.canary),
                "rejected": len(result.rejected),
                "candidate_validation": summary,
                "outputs": {k: str(v) for k, v in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
