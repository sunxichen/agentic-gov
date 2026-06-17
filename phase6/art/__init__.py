"""Phase 6 ART integration package.

Submodules intentionally delay heavy training imports (art/torch/vllm) so local
client-side tests can run without the CUDA server environment.
"""

__all__ = []
