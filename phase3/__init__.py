"""Phase 3 — Agent SFT + Simulator SFT data + eval scaffolding.

This package is the entry point for the work described in
``research-proposal/phase3-engineering-implementation-plan.md``.

Modules:
  * ``phase3.data`` — Stream ① → ShareGPT-LlamaFactory converter
    (``convert_stream1_to_llamafactory``), the family-level splitter
    (``split_family``), the manifest builder (``build_manifest``), and
    the ablation variant generator (``ablation``).
  * ``phase3.llamafactory`` — registered LlamaFactory dataset_info /
    training YAML / tokenization smoke test.
  * ``phase3.eval`` — L1 format eval / L2 static eval / L3 rollout +
    Phase 3 exit gate.

Training metadata (research-side) is kept in ``manifest/*.jsonl`` files
and **never** mixed into the LlamaFactory-consumed ``messages``/``tools``
columns (plan §0 / §11.3).
"""
