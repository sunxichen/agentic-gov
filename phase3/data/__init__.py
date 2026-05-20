"""Phase 3 data pipeline — Stream ① → LlamaFactory ShareGPT + manifest.

See ``research-proposal/phase3-engineering-implementation-plan.md`` §2-§5.

Public entry points:

  * :func:`phase3.data.convert_stream1_to_llamafactory.convert_dir`
  * :func:`phase3.data.split_family.split_family_level`
  * :func:`phase3.data.build_manifest.derive_family_id`
  * :func:`phase3.data.ablation.materialize_variant`
"""
