"""Project-local Python startup compatibility shims.

Python imports ``sitecustomize`` automatically when this repository is on
``PYTHONPATH``.  Keep this file side-effect free by default; enable individual
shims via explicit environment variables.
"""

from __future__ import annotations

import os


def _disable_peft_torchao_probe() -> None:
    """Force PEFT to skip its optional torchao LoRA dispatcher.

    The ART venv used for Phase 6 currently has torch 2.10.0+cu128 together
    with torchao 0.15.0.  PEFT's optional torchao probe raises ImportError for
    that combination before falling back to ordinary torch Linear modules.  The
    Phase 6 seed verification path does not require torchao, so make PEFT see it
    as unavailable.  This also applies inside vLLM/worker subprocesses because
    they inherit PYTHONPATH and import sitecustomize at interpreter startup.
    """

    try:  # pragma: no cover - environment-specific startup shim
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_torchao_available = lambda: False  # type: ignore[assignment]
        try:
            import peft.tuners.lora.torchao as peft_lora_torchao

            peft_lora_torchao.is_torchao_available = lambda: False  # type: ignore[assignment]
        except Exception:
            pass
    except Exception:
        # Startup shims must never prevent unrelated commands from running.
        pass


if os.environ.get("AGENTIC_GOV_DISABLE_PEFT_TORCHAO") == "1":
    _disable_peft_torchao_probe()
